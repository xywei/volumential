# SPDX-License-Identifier: MIT
"""Compiled C99+OpenMP 2D wideband Helmholtz FMM (low- to high-frequency).

Provides a self-contained, pure-host 2D Helmholtz fast multipole method
(:class:`WidebandHelmholtz2DFMM` and :func:`wideband_helmholtz_2d_fmm`)
spanning seamlessly from deep sub-wavelength clusters (:math:`k D \\ll 1`)
to extreme high-frequency regimes (:math:`k D \\ge 10^5`):

1. **Adaptive 2D Quadtree & Exact Four-List Decomposition**:
   Builds a sparse adaptive quadtree and exact Carrier--Greengard--Rokhlin
   interaction lists (List 1 near-field P2P, List 2 same-level M2L, List 3
   finer-to-coarser M2P, and List 4 coarser-to-finer P2L) directly in
   compiled C99 for both uniform and adaptive point clouds
   (``sources == targets`` and ``sources != targets``).
2. **Low-Frequency Regime (:math:`k h \\lesssim k h_{\\mathrm{switch}}`)**:
   Uses :math:`r_{\\mathrm{scale}}`-normalized cylindrical Bessel/Hankel
   multipole and local expansions with Graf's addition theorem for M2M, M2L,
   and L2L, remaining completely immune to low-frequency diagonal breakdown
   and underflow/overflow down to :math:`k h \\to 0^+`.
3. **High-Frequency Regime (:math:`k h \\gtrsim k h_{\\mathrm{switch}}`)**:
   Uses Rokhlin's diagonalized far-field signature representation sampled on
   5-smooth equispaced angular grids :math:`P(k h, \\epsilon)` with compiled
   C99 mixed-radix 2/3/5 Stockham FFT interpolation/anterpolation for M2M
   and L2L, pure :math:`O(P)` pointwise complex multiply-add M2L using shared
   7-orbit :math:`D_4`-symmetric translation tables, and thread-local signature
   accumulation so peak memory stays minimal even at :math:`k D = 10^6`.
4. **Seamless Exact Crossover**:
   Connects low-frequency Bessel/Hankel levels and high-frequency signature
   levels via the exact Fourier identity
   :math:`\\widehat{S}_n = i^{-n} M_n` and
   :math:`\\widehat{L}_n = i^{-n} L_n` (with :math:`r_{\\mathrm{scale}} = 1`),
   automatically selecting the FP64-safe crossover threshold for any requested
   tolerance :math:`\\epsilon` and real or complex damped wavenumber
   :math:`k` (:math:`\\operatorname{Im} k \\ge 0`).
5. **Fast Compiled Near-Field & Reference Direct Evaluator**:
   Includes a portable C99 + OpenMP Hankel evaluator (:math:`H_0^{(1)}` and
   :math:`H_1^{(1)}`) using piecewise Chebyshev/asymptotic approximations for
   real arguments and power series plus Watson's non-oscillatory integral for
   complex arguments in the upper half-plane, supporting charges, dipoles,
   and potential/gradient outputs (``pg = 1, 2``), with a full pure-NumPy
   fallback.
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
from scipy.special import hankel1, hankel1e, jv, jve


#: Supported 2D Helmholtz kernel normalizations.
Helmholtz2DNormalization = Literal["green", "hankel"]

#: Explicit layout selector for 2D point coordinate arrays.
PointsLayout2D = Literal["auto", "2xN", "Nx2"]


# ---------------------------------------------------------------------------
# 1. Compiled C99 + OpenMP Kernels (Hankel, Mixed-Radix FFT, Tree, FMM)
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

#define TWO_OVER_PI 0.636619772367581343075535053490057448
#define INV_SQRT2   0.707106781186547524400844362104849039
#define EULER_GAMMA 0.577215664901532860606512090082402431

/* -------------------------------------------------------------------------
 * A. Fast Full-FP64 Hankel H_0^(1)(z), H_1^(1)(z) (Real & Upper Half-Plane)
 * ------------------------------------------------------------------------- */

static const double CHEB_R1_J0[13] = {
    5.01270809844694687e-02, -6.65223007764405017e-01,
    2.48983703498281222e-01, -3.32527231700355530e-02,
    2.31141793046930888e-03, -9.91127741993627631e-05,
    2.89167086411912244e-06, -6.12108585762438651e-08,
    9.83864975601100866e-10, -1.24232187037609521e-11,
    1.26398891353574072e-13, -7.14706072102444523e-16,
   -2.42861286636752993e-16
};
static const double CHEB_R1_J1[13] = {
    1.91369292433336086e-01, -2.53615218307906398e-01,
    5.01270809844695103e-02, -4.63151480962496753e-03,
    2.47996229415868574e-04, -8.67894868614854653e-06,
    2.14293916972474463e-07, -3.93609307647313500e-09,
    5.59117873527581466e-11, -6.32535690492375124e-13,
    5.82867087928207184e-15,  1.17961196366422882e-16,
   -1.59594559789866253e-16
};
static const double CHEB_R1_Y0[13] = {
    3.47241443109749415e-01,  1.65198517546482904e-01,
   -2.14248185697088811e-01,  3.83362182506312432e-02,
   -3.11035381228595698e-03,  1.47711066775746414e-04,
   -4.64575823563156964e-06,  1.04304431702839651e-07,
   -1.75912805155942209e-09,  2.31304558839795504e-11,
   -2.43860487358915634e-13,  2.16493489801905525e-15,
    1.38777878078144568e-17
};
static const double CHEB_R1_Y1[13] = {
    3.10422388376929079e-02,  1.69102101343426264e-01,
   -5.17966743481080016e-02,  5.83380933783089056e-03,
   -3.52918238798634321e-04,  1.34641269336835401e-05,
   -3.55108411179833050e-07,  6.87712925669103914e-09,
   -1.02080009375948855e-10,  1.19903566242474113e-12,
   -1.11785580791945449e-14, -1.64798730217796674e-16,
    2.04697370165263237e-16
};

static const double CHEB_R2_P0[14] = {
    9.97929098202655296e-01, -1.78851082679752074e-03,
   -1.94484140878382151e-04,  6.28296841794185396e-06,
    8.02895986427935544e-08, -2.43621770208293609e-08,
    1.62868032785802493e-09, -2.10608132241130811e-11,
   -9.04383757425447901e-12,  1.34432334545288214e-12,
   -1.06594471811363560e-13,  2.69065815379743811e-15,
    1.11022302462515654e-15, -8.48994077654531414e-17
};
static const double CHEB_R2_Q0[14] = {
   -2.04192007682674516e-02, -9.95043613865240900e-03,
    9.92421315840330808e-05,  5.20928954554776511e-06,
   -4.09384303037339881e-07,  9.73664538231333587e-09,
    1.00794869570917368e-09, -1.55196283724616935e-10,
    1.06966862859100357e-11, -9.58030631949840660e-14,
   -8.79649702751763928e-14,  1.46737197556155787e-14,
   -1.38196235500905282e-15,  7.44400456308871081e-17
};
static const double CHEB_R2_P1[14] = {
    1.00349726350845647e+00,  3.04001253774549215e-03,
    3.41553869330755413e-04, -8.43007924016389669e-06,
   -1.41363450187500574e-07,  3.12036470126616563e-08,
   -1.89511632530572103e-09,  1.42556946639495113e-11,
    1.11858888165189073e-11, -1.54462064054260890e-12,
    1.14366032983739643e-13, -1.08410012992809393e-15,
   -7.83686840911875182e-16,  4.04904867804468847e-16
};
static const double CHEB_R2_Q1[14] = {
    6.19118623043957567e-02,  3.05855054862389716e-02,
   -1.43231006023461743e-04, -8.06021813999268130e-06,
    5.30037392965986035e-07, -1.02240728836564806e-08,
   -1.33795049753356938e-09,  1.84746523634871096e-10,
   -1.18319226965055314e-11,  2.74339374746713305e-14,
    1.05811193140681326e-13, -1.65394658753073407e-14,
    1.55288363867147347e-15, -4.95926829014545992e-17
};

static const double CHEB_R3_P0[11] = {
    9.99747292248294506e-01, -2.07350976098637680e-04,
   -2.31022419467337897e-05,  1.04250863482609665e-07,
    5.04015701766983641e-09, -1.08353459538079728e-10,
   -1.89282663617026011e-12,  1.57340807049877190e-13,
   -1.70234197109190676e-15, -3.99680288865056364e-16,
    2.07241631263362557e-16
};
static const double CHEB_R3_Q0[11] = {
   -7.14370063580908096e-03, -3.23585655241900990e-03,
    4.11814578712265522e-06,  2.92557667348180173e-07,
   -3.15364710214149913e-09, -1.00327182961842029e-10,
    4.04859670094515083e-12,  1.35158666666098291e-14,
   -6.09379445052719412e-15,  2.00534033822918890e-16,
   -1.07552855510562043e-17
};
static const double CHEB_R3_P1[11] = {
    1.00042190688008281e+00,  3.46513035003666748e-04,
    3.87819742110995209e-05, -1.34949838992426413e-07,
   -6.61567144769984792e-09,  1.29677453960160476e-10,
    2.37549239538263156e-12, -1.82875936616255790e-13,
    2.16123415460363788e-15, -1.48029736616687537e-17,
    8.88178419700125282e-17
};
static const double CHEB_R3_Q1[11] = {
    2.14594645142419313e-02,  9.73846263699286105e-03,
   -5.79153630177302749e-06, -4.14870716125328065e-07,
    3.89111005846820551e-09,  1.26741938934656539e-10,
   -4.74839149481690989e-12, -2.05805280225253760e-14,
    6.98399671428262536e-15, -2.01343571445041404e-16,
    4.16333634234433687e-18
};

/* Asymptotic series coefficients for x >= 32:
 * P_nu(x) = sum_{m=0}^5 (-1)^m a_{2m}(nu) / x^{2m}
 * Q_nu(x) = (1/x) * sum_{m=0}^5 (-1)^m a_{2m+1}(nu) / x^{2m} */
static const double ASYMP_P0[6] = {
    1.0,
   -7.03125000000000000e-02,
    1.12152099609375000e-01,
   -5.72501420974731445e-01,
    6.07404200127348304e+00,
   -1.10017140269246738e+02
};
static const double ASYMP_Q0[6] = {
   -1.25000000000000000e-01,
    7.32421875000000000e-02,
   -2.27108001708984375e-01,
    1.72772750258445740e+00,
   -2.43805296995560639e+01,
    5.51335896122020585e+02
};
static const double ASYMP_P1[6] = {
    1.0,
    1.17187500000000000e-01,
   -1.44195556640625000e-01,
    6.77519083023071289e-01,
   -6.89029166678905487e+00,
    1.21597891876535907e+02
};
static const double ASYMP_Q1[6] = {
    3.75000000000000000e-01,
   -1.02539062500000000e-01,
    2.77576446533203125e-01,
   -1.99353173375129700e+00,
    2.72488273112685418e+01,
   -6.03844076705070200e+02
};

static inline double cheb_clenshaw(const double *c, int n, double t) {
    double two_t = 2.0 * t;
    double b1 = 0.0, b2 = 0.0;
    for (int k = n - 1; k >= 1; --k) {
        double b0 = two_t * b1 - b2 + c[k];
        b2 = b1;
        b1 = b0;
    }
    return t * b1 - b2 + c[0];
}

static inline void hankel0_real(
    double x,
    double *h0r, double *h0i
) {
    if (x <= 4.0) {
        double s = x * x;
        double t = s * 0.125 - 1.0;
        double j0v = cheb_clenshaw(CHEB_R1_J0, 13, t);
        double y0v = cheb_clenshaw(CHEB_R1_Y0, 13, t) + (TWO_OVER_PI * log(x)) * j0v;
        *h0r = j0v; *h0i = y0v;
        return;
    }
    double inv_x = 1.0 / x;
    double p0, q0;
    if (x <= 12.0) {
        double t = 12.0 * inv_x - 2.0;
        p0 = cheb_clenshaw(CHEB_R2_P0, 14, t);
        q0 = cheb_clenshaw(CHEB_R2_Q0, 14, t);
    } else if (x <= 32.0) {
        double t = (192.0 * inv_x - 11.0) * 0.2;
        p0 = cheb_clenshaw(CHEB_R3_P0, 11, t);
        q0 = cheb_clenshaw(CHEB_R3_Q0, 11, t);
    } else {
        double u2 = inv_x * inv_x;
        p0 = ASYMP_P0[5];
        q0 = ASYMP_Q0[5];
        for (int m = 4; m >= 0; --m) {
            p0 = p0 * u2 + ASYMP_P0[m];
            q0 = q0 * u2 + ASYMP_Q0[m];
        }
        q0 *= inv_x;
    }
    double sc = sqrt(TWO_OVER_PI * inv_x);
    double cx = cos(x);
    double sx = sin(x);
    double ph_r = (cx + sx) * (INV_SQRT2 * sc);
    double ph_i = (sx - cx) * (INV_SQRT2 * sc);
    *h0r = ph_r * p0 - ph_i * q0;
    *h0i = ph_r * q0 + ph_i * p0;
}

static inline void hankel01_real(
    double x,
    double *h0r, double *h0i,
    double *h1r, double *h1i
) {
    if (x <= 4.0) {
        double s = x * x;
        double t = s * 0.125 - 1.0; /* (2*s - 16)/16 */
        double j0v = cheb_clenshaw(CHEB_R1_J0, 13, t);
        double j1v = x * cheb_clenshaw(CHEB_R1_J1, 13, t);
        double lx = log(x);
        double tlx = TWO_OVER_PI * lx;
        double y0v = cheb_clenshaw(CHEB_R1_Y0, 13, t) + tlx * j0v;
        double y1v = (
            x * cheb_clenshaw(CHEB_R1_Y1, 13, t) + tlx * j1v - TWO_OVER_PI / x
        );
        *h0r = j0v; *h0i = y0v;
        *h1r = j1v; *h1i = y1v;
        return;
    }
    double inv_x = 1.0 / x;
    double p0, q0, p1, q1;
    if (x <= 12.0) {
        /* u = 4/x in [1/3, 1], t = (2*u - 4/3)/(2/3) = 3*u - 2 */
        double t = 12.0 * inv_x - 2.0;
        p0 = cheb_clenshaw(CHEB_R2_P0, 14, t);
        q0 = cheb_clenshaw(CHEB_R2_Q0, 14, t);
        p1 = cheb_clenshaw(CHEB_R2_P1, 14, t);
        q1 = cheb_clenshaw(CHEB_R2_Q1, 14, t);
    } else if (x <= 32.0) {
        /* u = 12/x in [3/8, 1], t = (2*u - 11/8)/(5/8) = (16*u - 11)/5 */
        double u = 12.0 * inv_x;
        double t = (16.0 * u - 11.0) * 0.2;
        p0 = cheb_clenshaw(CHEB_R3_P0, 11, t);
        q0 = cheb_clenshaw(CHEB_R3_Q0, 11, t);
        p1 = cheb_clenshaw(CHEB_R3_P1, 11, t);
        q1 = cheb_clenshaw(CHEB_R3_Q1, 11, t);
    } else {
        double u2 = inv_x * inv_x;
        p0 = ASYMP_P0[5];
        q0 = ASYMP_Q0[5];
        p1 = ASYMP_P1[5];
        q1 = ASYMP_Q1[5];
        for (int m = 4; m >= 0; --m) {
            p0 = p0 * u2 + ASYMP_P0[m];
            q0 = q0 * u2 + ASYMP_Q0[m];
            p1 = p1 * u2 + ASYMP_P1[m];
            q1 = q1 * u2 + ASYMP_Q1[m];
        }
        q0 *= inv_x;
        q1 *= inv_x;
    }
    double sc = sqrt(TWO_OVER_PI * inv_x);
    double cx = cos(x);
    double sx = sin(x);
    /* exp(i*(x - pi/4)) = ((cx + sx) + i*(sx - cx)) / sqrt(2) */
    double ph_r = (cx + sx) * (INV_SQRT2 * sc);
    double ph_i = (sx - cx) * (INV_SQRT2 * sc);
    *h0r = ph_r * p0 - ph_i * q0;
    *h0i = ph_r * q0 + ph_i * p0;
    /* -i * exp(i*(x - pi/4)) = ph_i - i*ph_r */
    double p1r = ph_i;
    double p1i = -ph_r;
    *h1r = p1r * p1 - p1i * q1;
    *h1i = p1r * q1 + p1i * p1;
}

/* Complex square root with non-negative real part (principal branch). */
static inline void csqrt_principal(double ar, double ai, double *rr, double *ri) {
    double mag = hypot(ar, ai);
    if (mag == 0.0) {
        *rr = 0.0; *ri = 0.0;
        return;
    }
    if (ar >= 0.0) {
        double u = sqrt(0.5 * (mag + ar));
        *rr = u;
        *ri = (u > 0.0) ? (0.5 * ai / u) : 0.0;
    } else {
        double v = sqrt(0.5 * (mag - ar));
        if (ai < 0.0) v = -v;
        *rr = (v != 0.0) ? (0.5 * ai / v) : 0.0;
        *ri = v;
    }
}

/* Watson trapezoidal weights (h = 0.22, N = 29 -> U = 6.16, exp(-U^2) = 3e-17) */
#define WATSON_N 29
static const double WATSON_U2[WATSON_N] = {
    0.00000000000000000e+00, 4.83999999999999986e-02, 1.93599999999999994e-01,
    4.35600000000000043e-01, 7.74399999999999977e-01, 1.21000000000000019e+00,
    1.74240000000000017e+00, 2.37159999999999993e+00, 3.09759999999999991e+00,
    3.92039999999999988e+00, 4.84000000000000075e+00, 5.85639999999999983e+00,
    6.96960000000000068e+00, 8.17959999999999887e+00, 9.48639999999999972e+00,
    1.08899999999999988e+01, 1.23903999999999996e+01, 1.39876000000000023e+01,
    1.56815999999999995e+01, 1.74723999999999968e+01, 1.93600000000000030e+01,
    2.13444000000000003e+01, 2.34255999999999993e+01, 2.56035999999999966e+01,
    2.78784000000000027e+01, 3.02500000000000000e+01, 3.27183999999999955e+01,
    3.52836000000000070e+01, 3.79455999999999989e+01
};
static const double WATSON_WE[WATSON_N] = {
    1.10000000000000001e-01, 2.09605574156706415e-01, 1.81277235332974712e-01,
    1.42312813447668551e-01, 1.01415662966383394e-01, 6.56034014745752181e-02,
    3.85219244850249359e-02, 2.05328808756615640e-02, 9.93463907146940016e-03,
    4.36329517658067077e-03, 1.73955189135055564e-03, 6.29535864801268326e-04,
    2.06806345279750969e-04, 6.16690895312597747e-05, 1.66928890830831077e-05,
    4.10162331293370698e-06, 9.14829861542665546e-07, 1.85218851005094693e-07,
    3.40400612928693727e-08, 5.67878955958893393e-09, 8.59966455538267007e-10,
    1.18213626683640307e-10, 1.47507419512260377e-11, 1.67078467826266039e-12,
    1.71785853321621344e-13, 1.60329930108033236e-14, 1.35832002751317254e-15,
    1.04459970568909666e-16, 7.29219021026558863e-18
};

static inline void hankel01_complex(
    double zr, double zi,
    double *h0r, double *h0i,
    double *h1r, double *h1i
) {
    if (zi == 0.0 && zr > 0.0) {
        hankel01_real(zr, h0r, h0i, h1r, h1i);
        return;
    }
    if (zi > 700.0) {
        *h0r = 0.0; *h0i = 0.0; *h1r = 0.0; *h1i = 0.0;
        return;
    }
    double zabs = hypot(zr, zi);
    if (zabs < 5.5) {
        /* Exact complex power series for J_0, J_1, Y_0, Y_1 */
        /* w = -z^2 / 4 */
        double wr = -0.25 * (zr * zr - zi * zi);
        double wi = -0.5 * (zr * zi);
        double j0r = 1.0, j0i = 0.0;
        double tr = 1.0, ti = 0.0;
        double s0r = 0.0, s0i = 0.0;
        /* J_1(z) = (z/2) * sum_{k=0} w^k / (k!(k+1)!) */
        double j1_r = 1.0, j1_i = 0.0;
        double t1r = 1.0, t1i = 0.0;
        double s1r = 1.0, s1i = 0.0; /* k=0: harmonic H_0 + H_1 = 1 */
        double Hk = 0.0;
        for (int k = 1; k <= 26; ++k) {
            double inv_k2 = 1.0 / ((double)k * (double)k);
            double ntr = (tr * wr - ti * wi) * inv_k2;
            double nti = (tr * wi + ti * wr) * inv_k2;
            tr = ntr; ti = nti;
            Hk += 1.0 / (double)k;
            j0r += tr; j0i += ti;
            s0r += Hk * tr; s0i += Hk * ti;

            double inv_kk1 = 1.0 / ((double)k * (double)(k + 1));
            double nt1r = (t1r * wr - t1i * wi) * inv_kk1;
            double nt1i = (t1r * wi + t1i * wr) * inv_kk1;
            t1r = nt1r; t1i = nt1i;
            j1_r += t1r; j1_i += t1i;
            double hk_pair = 2.0 * Hk + 1.0 / (double)(k + 1);
            s1r += hk_pair * t1r; s1i += hk_pair * t1i;
            if (fabs(tr) + fabs(ti) < 1e-18 * (fabs(j0r) + fabs(j0i) + 1e-30)) {
                break;
            }
        }
        /* J_1 = (z/2) * j1_ */
        double hz_r = 0.5 * zr, hz_i = 0.5 * zi;
        double J1r = hz_r * j1_r - hz_i * j1_i;
        double J1i = hz_r * j1_i + hz_i * j1_r;
        double S1r = hz_r * s1r - hz_i * s1i;
        double S1i = hz_r * s1i + hz_i * s1r;

        /* ln(z/2) + gamma */
        double lr = log(0.5 * zabs) + EULER_GAMMA;
        double li = atan2(zi, zr);

        /* Y_0(z) = (2/pi) * ((ln(z/2)+gamma)*J_0(z) - s0) */
        double y0r = TWO_OVER_PI * ((lr * j0r - li * j0i) - s0r);
        double y0i = TWO_OVER_PI * ((lr * j0i + li * j0r) - s0i);

        /* Y_1(z) = (2/pi) * ((ln(z/2)+gamma)*J_1(z) - 1/z - 0.5*S1) */
        double inv_z2 = 1.0 / (zr * zr + zi * zi);
        double izr = zr * inv_z2;
        double izi = -zi * inv_z2;
        double y1r = TWO_OVER_PI * ((lr * J1r - li * J1i) - izr - 0.5 * S1r);
        double y1i = TWO_OVER_PI * ((lr * J1i + li * J1r) - izi - 0.5 * S1i);

        /* H = J + i*Y = (Jr - Yi) + i*(Ji + Yr) */
        *h0r = j0r - y0i;
        *h0i = j0i + y0r;
        *h1r = J1r - y1i;
        *h1i = J1i + y1r;
        return;
    }

    /* Watson's integral for |z| >= 5.5, Im(z) >= 0:
     * H_0^(1)(z) = (2/pi)*sqrt(2/z)*exp(i(z-pi/4))
     *              * sum w_j exp(-u_j^2) / sqrt(1 + i*u_j^2/(2z))
     * H_1^(1)(z) = (4/pi)*sqrt(2/z)*(-i)*exp(i(z-pi/4))
     *              * sum w_j exp(-u_j^2) * u_j^2 * sqrt(1 + i*u_j^2/(2z))
     */
    double inv_2z2 = 0.5 / (zr * zr + zi * zi);
    /* i / (2*z) = i*(zr - i*zi)/(2*|z|^2) = (zi + i*zr) / (2*|z|^2) */
    double iz2_r = zi * inv_2z2;
    double iz2_i = zr * inv_2z2;

    double I0r = 0.0, I0i = 0.0;
    double I1r = 0.0, I1i = 0.0;
    for (int j = 0; j < WATSON_N; ++j) {
        double u2 = WATSON_U2[j];
        double we = WATSON_WE[j];
        double fr, fi;
        csqrt_principal(1.0 + u2 * iz2_r, u2 * iz2_i, &fr, &fi);
        double inv_f2 = 1.0 / (fr * fr + fi * fi);
        I0r += we * fr * inv_f2;
        I0i -= we * fi * inv_f2;
        double weu2 = we * u2;
        I1r += weu2 * fr;
        I1i += weu2 * fi;
    }

    /* 2/z = 2*(zr - i*zi)/|z|^2 */
    double two_over_z_r = 4.0 * zr * inv_2z2;
    double two_over_z_i = -4.0 * zi * inv_2z2;
    double sr, si;
    csqrt_principal(two_over_z_r, two_over_z_i, &sr, &si);

    /* exp(i*(zr + i*zi) - i*pi/4) = exp(-zi) * exp(i*(zr - pi/4)) */
    double damp = exp(-zi) * INV_SQRT2;
    double cz = cos(zr), sz = sin(zr);
    double er = damp * (cz + sz);
    double ei = damp * (sz - cz);

    double pr = sr * er - si * ei;
    double pi_ = sr * ei + si * er;

    *h0r = TWO_OVER_PI * (pr * I0r - pi_ * I0i);
    *h0i = TWO_OVER_PI * (pr * I0i + pi_ * I0r);
    /* -i * (pr + i*pi_) = pi_ - i*pr */
    double p1r = 2.0 * TWO_OVER_PI * pi_;
    double p1i = -2.0 * TWO_OVER_PI * pr;
    *h1r = p1r * I1r - p1i * I1i;
    *h1i = p1r * I1i + p1i * I1r;
}

/* -------------------------------------------------------------------------
 * B. Scaled Bessel J_n(z)/rscale^n and Scaled Hankel rscale^n H_n^(1)(z)
 * ------------------------------------------------------------------------- */

static inline int miller_start_order(int p, double zabs) {
    int iz = (int)ceil(zabs);
    int n0 = (p > iz) ? p : iz;
    int delta = (int)ceil(12.5 * cbrt((double)n0 + 1.0) + 26.0);
    if (delta < 34) delta = 34;
    int M = n0 + delta;
    if (M & 1) M += 1;
    return M;
}

/* Computes jout[n] = J_n(x) / rscale^n for n = 0..p (real x >= 0). */
static void bessel_jn_scaled_real(
    int p, double x, double rscale, double *jout, double *work
) {
    if (x == 0.0) {
        jout[0] = 1.0;
        for (int n = 1; n <= p; ++n) jout[n] = 0.0;
        return;
    }
    if (x < 1e-300) {
        /* Exact small-argument limit: J_n(x)/rscale^n = (x/(2*rscale))^n / n! */
        double r = x / (2.0 * rscale);
        jout[0] = 1.0;
        for (int n = 1; n <= p; ++n) jout[n] = jout[n - 1] * r / (double)n;
        return;
    }
    int M = miller_start_order(p, x);

    double inv_x = 1.0 / x;
    double rs2 = rscale * rscale;
    double two_rs_inv_x = 2.0 * rscale * inv_x;

    work[M + 1] = 0.0;
    work[M] = 1.0;
    int hi_nz = M;
    for (int n = M; n >= 1; --n) {
        double v = ((double)n * two_rs_inv_x) * work[n] - rs2 * work[n + 1];
        work[n - 1] = v;
        double av = fabs(v);
        if (av > 1e100) {
            double sc = 1.0 / av;
            for (int k = n - 1; k <= hi_nz; ++k) work[k] *= sc;
            while (hi_nz > n && work[hi_nz] == 0.0) --hi_nz;
        }
    }
    double inv_norm;
    if (rscale == 1.0 && x >= 10.0) {
        /* Exact least-squares normalization against (J_0(x), J_1(x)) avoids
         * O(sqrt(x)) Neumann-sum cancellation at extreme x = 10^5..10^6. */
        double h0r, h0i, h1r, h1i;
        hankel01_real(x, &h0r, &h0i, &h1r, &h1i);
        double w0 = work[0], w1 = work[1];
        inv_norm = (h0r * w0 + h1r * w1) / (w0 * w0 + w1 * w1);
    } else {
        /* Normalize via 1 = j_0 + 2 * sum_{k=1}^{M/2} rscale^{2k} * j_{2k} */
        double norm = work[0];
        double rs_pow = rs2;
        for (int k = 2; k <= hi_nz; k += 2) {
            norm += 2.0 * rs_pow * work[k];
            rs_pow *= rs2;
            if (rs_pow < 1e-300) break;
        }
        inv_norm = 1.0 / norm;
    }
    for (int n = 0; n <= p; ++n) {
        jout[n] = work[n] * inv_norm;
    }
}

/* Computes (jr[n], ji[n]) = J_n(z) / rscale^n for n = 0..p (complex z, Im(z)>=0). */
static void bessel_jn_scaled_complex(
    int p, double zr, double zi, double rscale,
    double *jr, double *ji, double *wr, double *wi
) {
    if (zi == 0.0 && zr >= 0.0) {
        bessel_jn_scaled_real(p, zr, rscale, jr, wr);
        memset(ji, 0, (size_t)(p + 1) * sizeof(double));
        return;
    }
    double zabs = hypot(zr, zi);
    if (zabs == 0.0) {
        jr[0] = 1.0; ji[0] = 0.0;
        for (int n = 1; n <= p; ++n) { jr[n] = 0.0; ji[n] = 0.0; }
        return;
    }
    if (zabs < 1e-300) {
        /* Exact small-argument limit: J_n(z)/rscale^n = (z/(2*rscale))^n / n! */
        double rr = zr / (2.0 * rscale);
        double ri = zi / (2.0 * rscale);
        jr[0] = 1.0; ji[0] = 0.0;
        for (int n = 1; n <= p; ++n) {
            double inv_n = 1.0 / (double)n;
            double pr = jr[n - 1], pi_ = ji[n - 1];
            jr[n] = (pr * rr - pi_ * ri) * inv_n;
            ji[n] = (pr * ri + pi_ * rr) * inv_n;
        }
        return;
    }
    int M = miller_start_order(p, zabs);

    double inv_z2 = 1.0 / (zr * zr + zi * zi);
    double inv_zr = zr * inv_z2;
    double inv_zi = -zi * inv_z2;
    double two_rs = 2.0 * rscale;
    double rs2 = rscale * rscale;

    wr[M + 1] = 0.0; wi[M + 1] = 0.0;
    wr[M] = 1.0;     wi[M] = 0.0;
    int hi_nz = M;
    for (int n = M; n >= 1; --n) {
        double c = (double)n * two_rs;
        double ar = c * inv_zr;
        double ai = c * inv_zi;
        double vr = (ar * wr[n] - ai * wi[n]) - rs2 * wr[n + 1];
        double vi = (ar * wi[n] + ai * wr[n]) - rs2 * wi[n + 1];
        wr[n - 1] = vr;
        wi[n - 1] = vi;
        double av = fabs(vr) + fabs(vi);
        if (av > 1e100) {
            double sc = 1.0 / av;
            for (int k = n - 1; k <= hi_nz; ++k) {
                wr[k] *= sc;
                wi[k] *= sc;
            }
            while (hi_nz > n && wr[hi_nz] == 0.0 && wi[hi_nz] == 0.0) --hi_nz;
        }
    }
    /* Normalize via exp(-i*z) = j_0 + 2 * sum_{k=1}^M (-i * rscale)^k * j_k */
    double nr = wr[0], ni = wi[0];
    double pr = 0.0, pi_ = -rscale; /* (-i * rscale)^1 */
    for (int k = 1; k <= hi_nz; ++k) {
        nr += 2.0 * (pr * wr[k] - pi_ * wi[k]);
        ni += 2.0 * (pr * wi[k] + pi_ * wr[k]);
        /* multiply (pr, pi_) by (-i * rscale): (pi_ * rscale, -pr * rscale) */
        double npr = pi_ * rscale;
        double npi = -pr * rscale;
        pr = npr; pi_ = npi;
        if (fabs(pr) + fabs(pi_) < 1e-300) break;
    }
    /* exp(-i*(zr + i*zi)) = exp(zi) * (cos(zr) - i*sin(zr)) */
    double eg = exp(zi);
    double tr = eg * cos(zr);
    double ti = -eg * sin(zr);
    double inv_n2 = 1.0 / (nr * nr + ni * ni);
    double sr = (tr * nr + ti * ni) * inv_n2;
    double si = (ti * nr - tr * ni) * inv_n2;
    for (int n = 0; n <= p; ++n) {
        jr[n] = wr[n] * sr - wi[n] * si;
        ji[n] = wr[n] * si + wi[n] * sr;
    }
}

/* Computes (hr[n], hi[n]) = rscale^n * H_n^(1)(z) for n = 0..p. */
static void hankel_hn_scaled(
    int p, double zr, double zi, double rscale,
    double *hr, double *hi, double *work
) {
    double h0r, h0i, h1r, h1i;
    hankel01_complex(zr, zi, &h0r, &h0i, &h1r, &h1i);
    hr[0] = h0r; hi[0] = h0i;
    if (p == 0) return;

    if (zi == 0.0 && zr > 0.0) {
        /* Real z > 0: J_n via Miller * rscale^n + Y_n via upward recurrence */
        double rs2 = rscale * rscale;
        double two_rs_inv_x = 2.0 * rscale / zr;
        hi[1] = rscale * h1i;
        for (int n = 1; n < p; ++n) {
            hi[n + 1] = ((double)n * two_rs_inv_x) * hi[n] - rs2 * hi[n - 1];
        }
        /* Compute unscaled J_n(x) via Miller, then multiply by rscale^n */
        bessel_jn_scaled_real(p, zr, 1.0, hr, work);
        double rp = 1.0;
        for (int n = 0; n <= p; ++n) {
            hr[n] *= rp;
            rp *= rscale;
        }
        return;
    }

    /* Complex z (Im(z) > 0): scaled upward recurrence is stable */
    hr[1] = rscale * h1r;
    hi[1] = rscale * h1i;
    double inv_z2 = 1.0 / (zr * zr + zi * zi);
    double two_rs_iz_r = 2.0 * rscale * zr * inv_z2;
    double two_rs_iz_i = -2.0 * rscale * zi * inv_z2;
    double rs2 = rscale * rscale;
    for (int n = 1; n < p; ++n) {
        double ar = (double)n * two_rs_iz_r;
        double ai = (double)n * two_rs_iz_i;
        hr[n + 1] = (ar * hr[n] - ai * hi[n]) - rs2 * hr[n - 1];
        hi[n + 1] = (ar * hi[n] + ai * hr[n]) - rs2 * hi[n - 1];
    }
}

/* -------------------------------------------------------------------------
 * C. Stockham Mixed-Radix 2/3/4/5 Complex 1D FFT (Precomputed Twiddles)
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

/* -------------------------------------------------------------------------
 * D. Compiled C99 Adaptive 2D Quadtree & Exact Four-List Construction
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

/* Partition indices[start..end) into 4 quadrants around (cx, cy).
 * Quadrant bit 0: x >= cx, bit 1: y >= cy. */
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

/* Build adaptive quadtree in level-order (BFS) for contiguous levels.
 * Returns 0 on success, -1 on OOM. */
int build_quadtree_2d_c(
    int32_t n_src, const double *sx, const double *sy,
    int32_t n_tgt, const double *tx, const double *ty,
    int32_t same_src_tgt,
    double root_cx, double root_cy, double root_side,
    int32_t ncrit, int32_t max_level,
    int32_t *src_perm, int32_t *tgt_perm,
    int32_t *out_n_boxes, int32_t *out_max_level,
    int32_t *out_lvl_start, int32_t *out_lvl_end,
    void **out_boxes_ptr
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
    *out_boxes_ptr = (void *)boxes;
    return 0;
}

void free_boxes_2d_c(void *boxes_ptr) {
    free(boxes_ptr);
}

/* Export basic box metadata arrays to NumPy buffers */
void export_boxes_2d_c(
    const void *boxes_ptr, int32_t n_boxes,
    int32_t *level, int32_t *ix, int32_t *iy, int32_t *parent,
    int32_t *children, int32_t *src_start, int32_t *src_end,
    int32_t *tgt_start, int32_t *tgt_end, int32_t *is_leaf,
    double *cx, double *cy, double *side
) {
    const Box2D *boxes = (const Box2D *)boxes_ptr;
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

/* Exact integer-coordinate adjacency test between boxes a and b (any levels):
 * Box at (lvl, ix, iy) spans [ix*2^(L-lvl), (ix+1)*2^(L-lvl)] in level-L units.
 * Two boxes touch/overlap iff their closed intervals intersect in both x and y.
 * Using 64-bit integer arithmetic at common finer level max(la, lb) gives zero
 * floating-point ambiguity. */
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

/* Map relative List-2 offset (dx, dy) in [-3..3]^2 \ [-1..1]^2 to 0..39. */
static inline int list2_offset_id(int32_t dx, int32_t dy) {
    int32_t raw = (dy + 3) * 7 + (dx + 3); /* 0..48 */
    /* Skip the 9 inner entries where dx in {-1,0,1} and dy in {-1,0,1}:
     * dy=-1: 16..18; dy=0: 23..25; dy=1: 30..32 */
    int skip = 0;
    if (raw > 18) skip += 3;
    else if (raw >= 16) return -1;
    if (raw > 25) skip += 3;
    else if (raw >= 23) return -1;
    if (raw > 32) skip += 3;
    else if (raw >= 30) return -1;
    return raw - skip;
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

/* Build all 4 exact interaction lists (List 1, List 2, List 3, List 4) in C99.
 * Returns pointer to opaque handle containing flat pair arrays, or NULL on OOM. */
typedef struct {
    PairVec list1; /* (tgt_leaf, src_leaf) */
    PairVec list2; /* (tgt_box, src_box) at same level */
    PairVec list3; /* (tgt_leaf, src_finer_box) */
    PairVec list4; /* (tgt_finer_box, src_leaf) */
} Lists2D;

void *build_lists_2d_c(const void *boxes_ptr, int32_t n_boxes) {
    const Box2D *boxes = (const Box2D *)boxes_ptr;
    Lists2D *L = (Lists2D *)calloc(1, sizeof(Lists2D));
    if (!L) return NULL;

    int32_t stack_cap = 256;
    int32_t *stack = (int32_t *)malloc((size_t)stack_cap * sizeof(int32_t));
    if (!stack) { free(L); return NULL; }

    for (int32_t b = 0; b < n_boxes; ++b) {
        int32_t b_has_tgt = (boxes[b].tgt_end > boxes[b].tgt_start);
        int32_t b_has_src = (boxes[b].src_end > boxes[b].src_start);

        /* 1. List 2 (same-level well-separated children of parent's colleagues) */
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

        /* 2. For leaf box b: find same-or-finer List 1, List 3, and dual List 4.
         *    Notice: for every leaf b, we traverse b's colleagues c:
         *      - If c == b: add (b, b) to List 1 if b has both src and tgt.
         *      - If c != b is a leaf: add (b, c) to List 1 if active.
         *      - If c is non-leaf: descend into c's descendants d:
         *          * If d is NOT adjacent to b:
         *              - If b has tgt & d has src: (b, d) -> List 3 (M2P: d -> b)
         *              - If b has src & d has tgt: (d, b) -> List 4 (P2L: b -> d)
         *          * If d IS adjacent to b:
         *              - If d is a leaf:
         *                  * If b has tgt & d has src: (b, d) -> List 1
         *                  * If b has src & d has tgt: (d, b) -> List 1 (symmetric!)
         *              - Else: push d's children to stack!
         *    Every unequal-level adjacent leaf pair (coarse leaf b, fine leaf d)
         *    is discovered from the coarse leaf b and BOTH directions (b, d) and
         *    (d, b) are emitted cleanly with zero duplication! */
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
    return (void *)L;

oom:
    free(stack);
    pv_free(&L->list1); pv_free(&L->list2);
    pv_free(&L->list3); pv_free(&L->list4);
    free(L);
    return NULL;
}

void get_list_counts_2d_c(
    const void *lists_ptr,
    int32_t *n1, int32_t *n2, int32_t *n3, int32_t *n4
) {
    const Lists2D *L = (const Lists2D *)lists_ptr;
    *n1 = L->list1.len;
    *n2 = L->list2.len;
    *n3 = L->list3.len;
    *n4 = L->list4.len;
}

void export_lists_2d_c(
    const void *lists_ptr,
    int32_t *l1_t, int32_t *l1_s,
    int32_t *l2_t, int32_t *l2_s,
    int32_t *l3_t, int32_t *l3_s,
    int32_t *l4_t, int32_t *l4_s
) {
    const Lists2D *L = (const Lists2D *)lists_ptr;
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

void free_lists_2d_c(void *lists_ptr) {
    if (!lists_ptr) return;
    Lists2D *L = (Lists2D *)lists_ptr;
    pv_free(&L->list1); pv_free(&L->list2);
    pv_free(&L->list3); pv_free(&L->list4);
    free(L);
}

/* -------------------------------------------------------------------------
 * E. Compiled C99 + OpenMP Near-Field P2P & Direct Summation
 * ------------------------------------------------------------------------- */

/* Pair interaction helper (unscaled H_0^(1) kernel; caller applies alpha). */
static inline void p2p_kernel_add(
    double dx, double dy, double r,
    double kr, double ki, int is_real_k,
    int has_chg, double cr, double ci,
    int has_dip, double pxr, double pxi, double pyr, double pyi,
    int pg,
    double *ur, double *ui,
    double *gxr, double *gxi, double *gyr, double *gyi
) {
    double h0r, h0i, h1r, h1i;
    if (is_real_k) {
        hankel01_real(kr * r, &h0r, &h0i, &h1r, &h1i);
    } else {
        hankel01_complex(kr * r, ki * r, &h0r, &h0i, &h1r, &h1i);
    }
    double inv_r = 1.0 / r;
    double rx = dx * inv_r;
    double ry = dy * inv_r;

    if (has_chg) {
        *ur += cr * h0r - ci * h0i;
        *ui += cr * h0i + ci * h0r;
        if (pg == 2) {
            /* -k * H_1(kr) * c * (dx/r, dy/r) */
            double kh1r = kr * h1r - ki * h1i;
            double kh1i = kr * h1i + ki * h1r;
            double f_r = -(cr * kh1r - ci * kh1i);
            double f_i = -(cr * kh1i + ci * kh1r);
            *gxr += f_r * rx; *gxi += f_i * rx;
            *gyr += f_r * ry; *gyi += f_i * ry;
        }
    }
    if (has_dip) {
        /* u += k * H_1(kr) * (r_hat . p) */
        double kh1r = kr * h1r - ki * h1i;
        double kh1i = kr * h1i + ki * h1r;
        double rdpr = rx * pxr + ry * pyr;
        double rdpi = rx * pxi + ry * pyi;
        *ur += kh1r * rdpr - kh1i * rdpi;
        *ui += kh1r * rdpi + kh1i * rdpr;
        if (pg == 2) {
            /* grad u = (k*H_1/r)*p + (k^2*H_0 - 2*k*H_1/r)*(r_hat . p)*r_hat */
            double a_r = kh1r * inv_r;
            double a_i = kh1i * inv_r;
            double k2r = kr * kr - ki * ki;
            double k2i = 2.0 * kr * ki;
            double b_r = (k2r * h0r - k2i * h0i) - 2.0 * a_r;
            double b_i = (k2r * h0i + k2i * h0r) - 2.0 * a_i;
            double brdp_r = b_r * rdpr - b_i * rdpi;
            double brdp_i = b_r * rdpi + b_i * rdpr;
            *gxr += (a_r * pxr - a_i * pxi) + brdp_r * rx;
            *gxi += (a_r * pxi + a_i * pxr) + brdp_i * rx;
            *gyr += (a_r * pyr - a_i * pyi) + brdp_r * ry;
            *gyi += (a_r * pyi + a_i * pyr) + brdp_i * ry;
        }
    }
}

void eval_p2p_list1_2d_c(
    int32_t n_tgt_leaves,
    const int32_t *tgt_leaf_ids,
    const int32_t *l1_ptr, const int32_t *l1_src_boxes,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const double *sx, const double *sy,
    const double *tx, const double *ty,
    int has_chg, const double *cr, const double *ci,
    int has_dip,
    const double *pxr, const double *pxi,
    const double *pyr, const double *pyi,
    double kr, double ki,
    int same_src_tgt, int pg, int num_threads,
    double *pot_r, double *pot_i,
    double *gx_r, double *gx_i,
    double *gy_r, double *gy_i
) {
    int is_real_k = (ki == 0.0 && kr > 0.0);
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_tgt_leaves; ++li) {
        int32_t tb = tgt_leaf_ids[li];
        int32_t ts = tgt_start[tb], te = tgt_end[tb];
        int32_t p0 = l1_ptr[li], p1 = l1_ptr[li + 1];
        if (ts >= te || p0 >= p1) continue;

        /* Fast path: real k, charges only, pg == 1 */
        if (is_real_k && has_chg && !has_dip && pg == 1) {
            for (int32_t i = ts; i < te; ++i) {
                double xi = tx[i], yi = ty[i];
                double ur = 0.0, ui = 0.0;
                for (int32_t e = p0; e < p1; ++e) {
                    int32_t sb = l1_src_boxes[e];
                    int32_t ss = src_start[sb], se = src_end[sb];
                    int check_self = (same_src_tgt && sb == tb);
                    for (int32_t j = ss; j < se; ++j) {
                        if (check_self && j == i) continue;
                        double dx = xi - sx[j];
                        double dy = yi - sy[j];
                        double r2 = dx * dx + dy * dy;
                        if (r2 == 0.0) continue;
                        double r = sqrt(r2);
                        double h0r, h0i;
                        hankel0_real(kr * r, &h0r, &h0i);
                        double cjr = cr[j], cji = ci[j];
                        ur += cjr * h0r - cji * h0i;
                        ui += cjr * h0i + cji * h0r;
                    }
                }
                pot_r[i] += ur;
                pot_i[i] += ui;
            }
        } else {
            for (int32_t i = ts; i < te; ++i) {
                double xi = tx[i], yi = ty[i];
                double ur = 0.0, ui = 0.0;
                double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0;
                for (int32_t e = p0; e < p1; ++e) {
                    int32_t sb = l1_src_boxes[e];
                    int32_t ss = src_start[sb], se = src_end[sb];
                    int check_self = (same_src_tgt && sb == tb);
                    for (int32_t j = ss; j < se; ++j) {
                        if (check_self && j == i) continue;
                        double dx = xi - sx[j];
                        double dy = yi - sy[j];
                        double r2 = dx * dx + dy * dy;
                        if (r2 == 0.0) continue;
                        double r = sqrt(r2);
                        p2p_kernel_add(
                            dx, dy, r, kr, ki, is_real_k,
                            has_chg, has_chg ? cr[j] : 0.0, has_chg ? ci[j] : 0.0,
                            has_dip,
                            has_dip ? pxr[j] : 0.0, has_dip ? pxi[j] : 0.0,
                            has_dip ? pyr[j] : 0.0, has_dip ? pyi[j] : 0.0,
                            pg, &ur, &ui, &gxr, &gxi, &gyr, &gyi
                        );
                    }
                }
                pot_r[i] += ur;
                pot_i[i] += ui;
                if (pg == 2) {
                    gx_r[i] += gxr; gx_i[i] += gxi;
                    gy_r[i] += gyr; gy_i[i] += gyi;
                }
            }
        }
    }
}

void eval_direct_2d_c(
    int32_t n_src, const double *sx, const double *sy,
    int32_t n_eval, const double *tx, const double *ty,
    const int32_t *self_skip_idx, /* NULL or length n_eval (-1 to not skip) */
    int has_chg, const double *cr, const double *ci,
    int has_dip,
    const double *pxr, const double *pxi,
    const double *pyr, const double *pyi,
    double kr, double ki,
    int pg, int num_threads,
    double *pot_r, double *pot_i,
    double *gx_r, double *gx_i,
    double *gy_r, double *gy_i
) {
    int is_real_k = (ki == 0.0 && kr > 0.0);
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel for schedule(static)
    for (int32_t i = 0; i < n_eval; ++i) {
        double xi = tx[i], yi = ty[i];
        int32_t skip_j = self_skip_idx ? self_skip_idx[i] : -1;
        double ur = 0.0, ui = 0.0;
        double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0;
        if (is_real_k && has_chg && !has_dip && pg == 1) {
            for (int32_t j = 0; j < n_src; ++j) {
                if (j == skip_j) continue;
                double dx = xi - sx[j];
                double dy = yi - sy[j];
                double r2 = dx * dx + dy * dy;
                if (r2 == 0.0) continue;
                double r = sqrt(r2);
                double h0r, h0i;
                hankel0_real(kr * r, &h0r, &h0i);
                double cjr = cr[j], cji = ci[j];
                ur += cjr * h0r - cji * h0i;
                ui += cjr * h0i + cji * h0r;
            }
        } else {
            for (int32_t j = 0; j < n_src; ++j) {
                if (j == skip_j) continue;
                double dx = xi - sx[j];
                double dy = yi - sy[j];
                double r2 = dx * dx + dy * dy;
                if (r2 == 0.0) continue;
                double r = sqrt(r2);
                p2p_kernel_add(
                    dx, dy, r, kr, ki, is_real_k,
                    has_chg, has_chg ? cr[j] : 0.0, has_chg ? ci[j] : 0.0,
                    has_dip,
                    has_dip ? pxr[j] : 0.0, has_dip ? pxi[j] : 0.0,
                    has_dip ? pyr[j] : 0.0, has_dip ? pyi[j] : 0.0,
                    pg, &ur, &ui, &gxr, &gxi, &gyr, &gyi
                );
            }
        }
        pot_r[i] = ur; pot_i[i] = ui;
        if (pg == 2) {
            gx_r[i] = gxr; gx_i[i] = gxi;
            gy_r[i] = gyr; gy_i[i] = gyi;
        }
    }
}

/* -------------------------------------------------------------------------
 * F. Compiled C99 + OpenMP P2M, L2P, List-3 M2P, List-4 P2L
 * ------------------------------------------------------------------------- */

/* P2M for all leaf boxes at one level into compact scaled multipoles M_tilde:
 * Layout: M_r, M_i of shape (n_lvl_boxes, 2*p + 1), mode n in [-p..p] at idx n+p.
 * Formula:
 *   M_tilde[n] = rscale^{-|n|} * (c * psi_n
 *     + (k/2)*((px-i*py)*psi_{n-1} - (px+i*py)*psi_{n+1}))
 * where psi_n(y) = J_n(k*r) * exp(-i*n*theta), J_{-n} = (-1)^n J_n. */
int eval_p2m_level_2d_c(
    int32_t n_leaves, const int32_t *leaf_local_idx,
    const int32_t *src_start, const int32_t *src_end,
    const double *box_cx, const double *box_cy,
    const double *sx, const double *sy,
    int has_chg, const double *cr, const double *ci,
    int has_dip,
    const double *pxr, const double *pxi,
    const double *pyr, const double *pyi,
    double kr, double ki, double rscale, int p, int num_threads,
    double *M_r, double *M_i
) {
    int nterms = 2 * p + 1;
    int p1 = p + 1;
    double kabs = hypot(kr, ki);
    int work_len = p1 + (int)ceil(1.6 * sqrt((double)p1 + kabs * 2.0) + 40.0) + 64;
    int err_flag = 0;

#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel
    {
        /* Per-thread scratch for J_n(kr) and exp(-i*n*theta) */
        int cur_wlen = work_len;
        double *jr = (double *)malloc((size_t)(p1 + 2) * sizeof(double));
        double *ji = (double *)malloc((size_t)(p1 + 2) * sizeof(double));
        double *wr = (double *)malloc((size_t)(cur_wlen + 4) * sizeof(double));
        double *wi = (double *)malloc((size_t)(cur_wlen + 4) * sizeof(double));
        double *psi_r = (double *)malloc((size_t)(2 * p1 + 1) * sizeof(double));
        double *psi_i = (double *)malloc((size_t)(2 * p1 + 1) * sizeof(double));
        double *inv_rs = (double *)malloc((size_t)(p1 + 2) * sizeof(double));
        if (!jr || !ji || !wr || !wi || !psi_r || !psi_i || !inv_rs) {
            #pragma omp atomic write
            err_flag = 1;
        } else {
            double rs_inv = 1.0 / rscale;
            inv_rs[0] = 1.0;
            for (int n = 1; n <= p1; ++n) inv_rs[n] = inv_rs[n - 1] * rs_inv;

            #pragma omp for schedule(dynamic, 4)
            for (int32_t li = 0; li < n_leaves; ++li) {
                int32_t b_loc = leaf_local_idx[li];
                int32_t ss = src_start[li], se = src_end[li];
                if (ss >= se) continue;
                double cx = box_cx[li], cy = box_cy[li];
                double *mr = M_r + (size_t)b_loc * (size_t)nterms;
                double *mi = M_i + (size_t)b_loc * (size_t)nterms;

                for (int32_t j = ss; j < se; ++j) {
                    double dx = sx[j] - cx;
                    double dy = sy[j] - cy;
                    double r = hypot(dx, dy);
                    double zabs = kabs * r;
                    int need_w = miller_start_order(p1, zabs) + 4;
                    if (need_w > cur_wlen) {
                        size_t nw_bytes = (size_t)(need_w + 16) * sizeof(double);
                        double *nwr = (double *)realloc(wr, nw_bytes);
                        double *nwi = (double *)realloc(wi, nw_bytes);
                        if (!nwr || !nwi) {
                            if (nwr) wr = nwr;
                            if (nwi) wi = nwi;
                            #pragma omp atomic write
                            err_flag = 1;
                            continue;
                        }
                        wr = nwr; wi = nwi; cur_wlen = need_w + 16;
                    }
                    bessel_jn_scaled_complex(
                        p1, kr * r, ki * r, rscale, jr, ji, wr, wi
                    );
                    double emr = 1.0, emi = 0.0; /* exp(-i*theta) */
                    if (r > 0.0) {
                        double inv_r = 1.0 / r;
                        emr = dx * inv_r;
                        emi = -dy * inv_r;
                    }
                    /* Scaled psi_tilde[n] = rscale^{-|n|} J_n(kr) exp(-in*th)
                     * for n = -p1..p1 at index n + p1. */
                    psi_r[p1] = jr[0];
                    psi_i[p1] = ji[0];
                    double er = 1.0, ei = 0.0;
                    double sgn = -1.0;
                    for (int n = 1; n <= p1; ++n) {
                        double ner = er * emr - ei * emi;
                        double nei = er * emi + ei * emr;
                        er = ner; ei = nei;
                        /* n > 0: J_n/rscale^n * exp(-i*n*theta) */
                        psi_r[p1 + n] = jr[n] * er - ji[n] * ei;
                        psi_i[p1 + n] = jr[n] * ei + ji[n] * er;
                        /* -n: (-1)^n * J_n/rscale^n * exp(+i*n*theta) */
                        psi_r[p1 - n] = sgn * (jr[n] * er + ji[n] * ei);
                        psi_i[p1 - n] = sgn * (ji[n] * er - jr[n] * ei);
                        sgn = -sgn;
                    }
                    if (has_chg) {
                        double cjr = cr[j], cji = ci[j];
                        for (int n = -p; n <= p; ++n) {
                            double pr = psi_r[p1 + n], pi_ = psi_i[p1 + n];
                            mr[p + n] += cjr * pr - cji * pi_;
                            mi[p + n] += cjr * pi_ + cji * pr;
                        }
                    }
                    if (has_dip) {
                        /* (k/2)*(px - i*py) and (k/2)*(px + i*py) */
                        double pm_r = pxr[j] + pyi[j];
                        double pm_i = pxi[j] - pyr[j];
                        double pp_r = pxr[j] - pyi[j];
                        double pp_i = pxi[j] + pyr[j];
                        double dm_r = 0.5 * (kr * pm_r - ki * pm_i);
                        double dm_i = 0.5 * (kr * pm_i + ki * pm_r);
                        double dp_r = 0.5 * (kr * pp_r - ki * pp_i);
                        double dp_i = 0.5 * (kr * pp_i + ki * pp_r);
                        /* Scale psi_tilde[n+/-1] from rscale^{-|n+/-1|}
                         * to rscale^{-|n|}. */
                        for (int n = -p; n <= p; ++n) {
                            double scale_m = (n > 0) ? rs_inv : rscale;
                            double scale_p = (n < 0) ? rs_inv : rscale;
                            double am_r = psi_r[p1 + n - 1] * scale_m;
                            double am_i = psi_i[p1 + n - 1] * scale_m;
                            double ap_r = psi_r[p1 + n + 1] * scale_p;
                            double ap_i = psi_i[p1 + n + 1] * scale_p;
                            mr[p + n] += (dm_r * am_r - dm_i * am_i)
                                - (dp_r * ap_r - dp_i * ap_i);
                            mi[p + n] += (dm_r * am_i + dm_i * am_r)
                                - (dp_r * ap_i + dp_i * ap_r);
                        }
                    }
                }
            }
        }
        free(jr); free(ji); free(wr); free(wi);
        free(psi_r); free(psi_i); free(inv_rs);
    }
    return err_flag ? -1 : 0;
}

/* L2P for all leaf boxes at one level from scaled local expansions L_tilde. */
int eval_l2p_level_2d_c(
    int32_t n_leaves, const int32_t *leaf_local_idx,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const double *box_cx, const double *box_cy,
    const double *tx, const double *ty,
    double kr, double ki, double rscale, int p, int pg, int num_threads,
    const double *L_r, const double *L_i,
    double *pot_r, double *pot_i,
    double *gx_r, double *gx_i,
    double *gy_r, double *gy_i
) {
    int nterms = 2 * p + 1;
    int p1 = (pg == 2) ? (p + 1) : p;
    double kabs = hypot(kr, ki);
    int work_len = p1 + (int)ceil(1.6 * sqrt((double)p1 + kabs * 2.0) + 40.0) + 64;
    double rs_inv = 1.0 / rscale;
    int err_flag = 0;

#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel
    {
        int cur_wlen = work_len;
        double *jr = (double *)malloc((size_t)(p1 + 2) * sizeof(double));
        double *ji = (double *)malloc((size_t)(p1 + 2) * sizeof(double));
        double *wr = (double *)malloc((size_t)(cur_wlen + 4) * sizeof(double));
        double *wi = (double *)malloc((size_t)(cur_wlen + 4) * sizeof(double));
        double *phi_r = (double *)malloc((size_t)(2 * p1 + 1) * sizeof(double));
        double *phi_i = (double *)malloc((size_t)(2 * p1 + 1) * sizeof(double));
        if (!jr || !ji || !wr || !wi || !phi_r || !phi_i) {
            #pragma omp atomic write
            err_flag = 1;
        } else {
            #pragma omp for schedule(dynamic, 4)
            for (int32_t li = 0; li < n_leaves; ++li) {
                int32_t b_loc = leaf_local_idx[li];
                int32_t ts = tgt_start[li], te = tgt_end[li];
                if (ts >= te) continue;
                double cx = box_cx[li], cy = box_cy[li];
                const double *lr = L_r + (size_t)b_loc * (size_t)nterms;
                const double *li_arr = L_i + (size_t)b_loc * (size_t)nterms;

                for (int32_t i = ts; i < te; ++i) {
                    double dx = tx[i] - cx;
                    double dy = ty[i] - cy;
                    double r = hypot(dx, dy);
                    double zabs = kabs * r;
                    int need_w = miller_start_order(p1, zabs) + 4;
                    if (need_w > cur_wlen) {
                        size_t nw_bytes = (size_t)(need_w + 16) * sizeof(double);
                        double *nwr = (double *)realloc(wr, nw_bytes);
                        double *nwi = (double *)realloc(wi, nw_bytes);
                        if (!nwr || !nwi) {
                            if (nwr) wr = nwr;
                            if (nwi) wi = nwi;
                            #pragma omp atomic write
                            err_flag = 1;
                            continue;
                        }
                        wr = nwr; wi = nwi; cur_wlen = need_w + 16;
                    }
                    bessel_jn_scaled_complex(
                        p1, kr * r, ki * r, rscale, jr, ji, wr, wi
                    );
                    double epr = 1.0, epi = 0.0; /* exp(+i*theta) */
                    if (r > 0.0) {
                        double inv_r = 1.0 / r;
                        epr = dx * inv_r;
                        epi = dy * inv_r;
                    }
                    /* phi_tilde[n] = rscale^{-|n|} * J_n(kr) * exp(+i*n*theta) */
                    phi_r[p1] = jr[0];
                    phi_i[p1] = ji[0];
                    double er = 1.0, ei = 0.0;
                    double sgn = -1.0;
                    for (int n = 1; n <= p1; ++n) {
                        double ner = er * epr - ei * epi;
                        double nei = er * epi + ei * epr;
                        er = ner; ei = nei;
                        phi_r[p1 + n] = jr[n] * er - ji[n] * ei;
                        phi_i[p1 + n] = jr[n] * ei + ji[n] * er;
                        phi_r[p1 - n] = sgn * (jr[n] * er + ji[n] * ei);
                        phi_i[p1 - n] = sgn * (ji[n] * er - jr[n] * ei);
                        sgn = -sgn;
                    }
                    double ur = 0.0, ui = 0.0;
                    for (int n = -p; n <= p; ++n) {
                        double lnr = lr[p + n], lni = li_arr[p + n];
                        double pr = phi_r[p1 + n], pi_ = phi_i[p1 + n];
                        ur += lnr * pr - lni * pi_;
                        ui += lnr * pi_ + lni * pr;
                    }
                    pot_r[i] += ur;
                    pot_i[i] += ui;
                    if (pg == 2) {
                        /* u_x = (k/2) * sum L_n * (phi_{n-1} - phi_{n+1})
                         * u_y = (ik/2) * sum L_n * (phi_{n-1} + phi_{n+1})
                         * Rescale phi_{n+/-1} by rscale^{|n+/-1| - |n|}. */
                        double sxr = 0.0, sxi = 0.0;
                        double syr = 0.0, syi = 0.0;
                        for (int n = -p; n <= p; ++n) {
                            double lnr = lr[p + n], lni = li_arr[p + n];
                            double sm = (n > 0) ? rs_inv : rscale;
                            double sp = (n < 0) ? rs_inv : rscale;
                            double pmr = phi_r[p1 + n - 1] * sm;
                            double pmi = phi_i[p1 + n - 1] * sm;
                            double ppr = phi_r[p1 + n + 1] * sp;
                            double ppi = phi_i[p1 + n + 1] * sp;
                            double dr = pmr - ppr, di = pmi - ppi;
                            double sr_ = pmr + ppr, si_ = pmi + ppi;
                            sxr += lnr * dr - lni * di;
                            sxi += lnr * di + lni * dr;
                            syr += lnr * sr_ - lni * si_;
                            syi += lnr * si_ + lni * sr_;
                        }
                        double hkr = 0.5 * kr, hki = 0.5 * ki;
                        gx_r[i] += hkr * sxr - hki * sxi;
                        gx_i[i] += hkr * sxi + hki * sxr;
                        /* i * (hkr + i*hki) = (-hki + i*hkr) */
                        double ikr = -hki, iki = hkr;
                        gy_r[i] += ikr * syr - iki * syi;
                        gy_i[i] += ikr * syi + iki * syr;
                    }
                }
            }
        }
        free(jr); free(ji); free(wr); free(wi);
        free(phi_r); free(phi_i);
    }
    return err_flag ? -1 : 0;
}

/* List-3 M2P: evaluate source multipoles M_tilde at targets of List-3 leaves. */
int eval_list3_m2p_grouped_2d_c(
    int32_t n_groups, const int32_t *grp_tgt_start, const int32_t *grp_tgt_end,
    const int32_t *grp_ptr, const int32_t *pair_src_loc,
    const double *src_cx, const double *src_cy,
    const double *tx, const double *ty,
    double kr, double ki, double rscale, int p, int pg, int num_threads,
    const double *M_r, const double *M_i,
    double *pot_r, double *pot_i,
    double *gx_r, double *gx_i,
    double *gy_r, double *gy_i
) {
    if (n_groups <= 0) return 0;
    int nterms = 2 * p + 1;
    int p1 = (pg == 2) ? (p + 1) : p;
    double kabs = hypot(kr, ki);
    int work_len = p1 + (int)ceil(1.6 * sqrt((double)p1 + kabs * 4.0) + 40.0) + 64;
    double rs_inv = 1.0 / rscale;
    int err_flag = 0;

#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel
    {
        int cur_wlen = work_len;
        double *hr = (double *)malloc((size_t)(p1 + 2) * sizeof(double));
        double *hi = (double *)malloc((size_t)(p1 + 2) * sizeof(double));
        double *work = (double *)malloc((size_t)(cur_wlen + 4) * sizeof(double));
        double *chi_r = (double *)malloc((size_t)(2 * p1 + 1) * sizeof(double));
        double *chi_i = (double *)malloc((size_t)(2 * p1 + 1) * sizeof(double));
        if (!hr || !hi || !work || !chi_r || !chi_i) {
            #pragma omp atomic write
            err_flag = 1;
        } else {
            #pragma omp for schedule(dynamic, 4)
            for (int32_t gi = 0; gi < n_groups; ++gi) {
                int32_t ts = grp_tgt_start[gi], te = grp_tgt_end[gi];
                int32_t p0 = grp_ptr[gi], p_end = grp_ptr[gi + 1];
                if (ts >= te || p0 >= p_end) continue;
                for (int32_t i = ts; i < te; ++i) {
                    double xi = tx[i], yi = ty[i];
                    double ur = 0.0, ui = 0.0;
                    double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0;
                    for (int32_t e = p0; e < p_end; ++e) {
                        int32_t sl = pair_src_loc[e];
                        double dx = xi - src_cx[sl];
                        double dy = yi - src_cy[sl];
                        double r = hypot(dx, dy);
                        if (r == 0.0) continue;
                        double zabs = kabs * r;
                        int need_w = miller_start_order(p1, zabs) + 4;
                        if (need_w > cur_wlen) {
                            size_t nw_bytes = (size_t)(need_w + 16) * sizeof(double);
                            double *nw = (double *)realloc(work, nw_bytes);
                            if (!nw) {
                                #pragma omp atomic write
                                err_flag = 1;
                                continue;
                            }
                            work = nw; cur_wlen = need_w + 16;
                        }
                        hankel_hn_scaled(p1, kr * r, ki * r, rscale, hr, hi, work);
                        double inv_r = 1.0 / r;
                        double epr = dx * inv_r, epi = dy * inv_r;
                        /* chi_tilde[n] = rscale^{|n|} H_n^(1)(kr) exp(in*th) */
                        chi_r[p1] = hr[0];
                        chi_i[p1] = hi[0];
                        double er = 1.0, ei = 0.0;
                        double sgn = -1.0;
                        for (int n = 1; n <= p1; ++n) {
                            double ner = er * epr - ei * epi;
                            double nei = er * epi + ei * epr;
                            er = ner; ei = nei;
                            chi_r[p1 + n] = hr[n] * er - hi[n] * ei;
                            chi_i[p1 + n] = hr[n] * ei + hi[n] * er;
                            chi_r[p1 - n] = sgn * (hr[n] * er + hi[n] * ei);
                            chi_i[p1 - n] = sgn * (hi[n] * er - hr[n] * ei);
                            sgn = -sgn;
                        }
                        const double *mr = M_r + (size_t)sl * (size_t)nterms;
                        const double *mi = M_i + (size_t)sl * (size_t)nterms;
                        for (int n = -p; n <= p; ++n) {
                            double mnr = mr[p + n], mni = mi[p + n];
                            double cr_ = chi_r[p1 + n], ci_ = chi_i[p1 + n];
                            ur += mnr * cr_ - mni * ci_;
                            ui += mnr * ci_ + mni * cr_;
                        }
                        if (pg == 2) {
                            /* Rescale chi_{n+/-1} by rscale^{|n| - |n+/-1|} */
                            double sxr = 0.0, sxi = 0.0, syr = 0.0, syi = 0.0;
                            for (int n = -p; n <= p; ++n) {
                                double mnr = mr[p + n], mni = mi[p + n];
                                double sm = (n > 0) ? rscale : rs_inv;
                                double sp = (n < 0) ? rscale : rs_inv;
                                double cmr = chi_r[p1 + n - 1] * sm;
                                double cmi = chi_i[p1 + n - 1] * sm;
                                double cpr = chi_r[p1 + n + 1] * sp;
                                double cpi = chi_i[p1 + n + 1] * sp;
                                double dr = cmr - cpr, di = cmi - cpi;
                                double sr_ = cmr + cpr, si_ = cmi + cpi;
                                sxr += mnr * dr - mni * di;
                                sxi += mnr * di + mni * dr;
                                syr += mnr * sr_ - mni * si_;
                                syi += mnr * si_ + mni * sr_;
                            }
                            double hkr = 0.5 * kr, hki = 0.5 * ki;
                            gxr += hkr * sxr - hki * sxi;
                            gxi += hkr * sxi + hki * sxr;
                            gyr += (-hki) * syr - hkr * syi;
                            gyi += (-hki) * syi + hkr * syr;
                        }
                    }
                    pot_r[i] += ur;
                    pot_i[i] += ui;
                    if (pg == 2) {
                        gx_r[i] += gxr; gx_i[i] += gxi;
                        gy_r[i] += gyr; gy_i[i] += gyi;
                    }
                }
            }
        }
        free(hr); free(hi); free(work); free(chi_r); free(chi_i);
    }
    return err_flag ? -1 : 0;
}

/* List-4 P2L: accumulate coarser List-4 leaf sources into target L_tilde. */
int eval_list4_p2l_grouped_2d_c(
    int32_t n_groups, const int32_t *grp_tgt_loc,
    const int32_t *grp_ptr,
    const int32_t *pair_src_start, const int32_t *pair_src_end,
    const double *tgt_cx, const double *tgt_cy,
    const double *sx, const double *sy,
    int has_chg, const double *cr, const double *ci,
    int has_dip,
    const double *pxr, const double *pxi,
    const double *pyr, const double *pyi,
    double kr, double ki, double rscale, int p, int num_threads,
    double *L_r, double *L_i
) {
    if (n_groups <= 0) return 0;
    int nterms = 2 * p + 1;
    int p1 = has_dip ? (p + 1) : p;
    double kabs = hypot(kr, ki);
    int work_len = p1 + (int)ceil(1.6 * sqrt((double)p1 + kabs * 4.0) + 40.0) + 64;
    double rs_inv = 1.0 / rscale;
    int err_flag = 0;

#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel
    {
        int cur_wlen = work_len;
        double *hr = (double *)malloc((size_t)(p1 + 2) * sizeof(double));
        double *hi = (double *)malloc((size_t)(p1 + 2) * sizeof(double));
        double *work = (double *)malloc((size_t)(cur_wlen + 4) * sizeof(double));
        double *chi_r = (double *)malloc((size_t)(2 * p1 + 1) * sizeof(double));
        double *chi_i = (double *)malloc((size_t)(2 * p1 + 1) * sizeof(double));
        if (!hr || !hi || !work || !chi_r || !chi_i) {
            #pragma omp atomic write
            err_flag = 1;
        } else {
            #pragma omp for schedule(dynamic, 4)
            for (int32_t gi = 0; gi < n_groups; ++gi) {
                int32_t tl = grp_tgt_loc[gi];
                int32_t p0 = grp_ptr[gi], p_end = grp_ptr[gi + 1];
                if (p0 >= p_end) continue;
                double cx = tgt_cx[tl], cy = tgt_cy[tl];
                double *lr = L_r + (size_t)tl * (size_t)nterms;
                double *li_arr = L_i + (size_t)tl * (size_t)nterms;

                for (int32_t e = p0; e < p_end; ++e) {
                    int32_t ss = pair_src_start[e], se = pair_src_end[e];
                    for (int32_t j = ss; j < se; ++j) {
                        double dx = cx - sx[j];
                        double dy = cy - sy[j];
                        double d = hypot(dx, dy);
                        if (d == 0.0) continue;
                        double zabs = kabs * d;
                        int need_w = miller_start_order(p1, zabs) + 4;
                        if (need_w > cur_wlen) {
                            size_t nw_bytes = (size_t)(need_w + 16) * sizeof(double);
                            double *nw = (double *)realloc(work, nw_bytes);
                            if (!nw) {
                                #pragma omp atomic write
                                err_flag = 1;
                                continue;
                            }
                            work = nw; cur_wlen = need_w + 16;
                        }
                        hankel_hn_scaled(p1, kr * d, ki * d, rscale, hr, hi, work);
                        double inv_d = 1.0 / d;
                        double epr = dx * inv_d, epi = dy * inv_d;
                        /* chi_tilde[q] = rscale^{|q|} H_q^(1)(kd) exp(iq*phi_d)
                         * Charge: L_tilde[n] += c * chi_tilde[-n]
                         * Dipole: (k/2)*((px-i*py)*chi_{-n+1}
                         *         - (px+i*py)*chi_{-n-1}) * rscale^{|n|} */
                        chi_r[p1] = hr[0];
                        chi_i[p1] = hi[0];
                        double er = 1.0, ei = 0.0;
                        double sgn = -1.0;
                        for (int q = 1; q <= p1; ++q) {
                            double ner = er * epr - ei * epi;
                            double nei = er * epi + ei * epr;
                            er = ner; ei = nei;
                            chi_r[p1 + q] = hr[q] * er - hi[q] * ei;
                            chi_i[p1 + q] = hr[q] * ei + hi[q] * er;
                            chi_r[p1 - q] = sgn * (hr[q] * er + hi[q] * ei);
                            chi_i[p1 - q] = sgn * (hi[q] * er - hr[q] * ei);
                            sgn = -sgn;
                        }
                        if (has_chg) {
                            double cjr = cr[j], cji = ci[j];
                            for (int n = -p; n <= p; ++n) {
                                double ar = chi_r[p1 - n], ai = chi_i[p1 - n];
                                lr[p + n]     += cjr * ar - cji * ai;
                                li_arr[p + n] += cjr * ai + cji * ar;
                            }
                        }
                        if (has_dip) {
                            double pm_r = pxr[j] + pyi[j];
                            double pm_i = pxi[j] - pyr[j];
                            double pp_r = pxr[j] - pyi[j];
                            double pp_i = pxi[j] + pyr[j];
                            double dm_r = 0.5 * (kr * pm_r - ki * pm_i);
                            double dm_i = 0.5 * (kr * pm_i + ki * pm_r);
                            double dp_r = 0.5 * (kr * pp_r - ki * pp_i);
                            double dp_i = 0.5 * (kr * pp_i + ki * pp_r);
                            /* q1 = -n + 1 -> rscale^{|n| - |n-1|}
                             * q2 = -n - 1 -> rscale^{|n| - |n+1|} */
                            for (int n = -p; n <= p; ++n) {
                                double s1 = (n > 0) ? rscale : rs_inv;
                                double s2 = (n < 0) ? rscale : rs_inv;
                                double a1r = chi_r[p1 - n + 1] * s1;
                                double a1i = chi_i[p1 - n + 1] * s1;
                                double a2r = chi_r[p1 - n - 1] * s2;
                                double a2i = chi_i[p1 - n - 1] * s2;
                                lr[p + n] += (dm_r * a1r - dm_i * a1i)
                                    - (dp_r * a2r - dp_i * a2i);
                                li_arr[p + n] += (dm_r * a1i + dm_i * a1r)
                                    - (dp_r * a2i + dp_i * a2r);
                            }
                        }
                    }
                }
            }
        }
        free(hr); free(hi); free(work); free(chi_r); free(chi_i);
    }
    return err_flag ? -1 : 0;
}

/* -------------------------------------------------------------------------
 * G. Compiled C99 + OpenMP Low-Frequency M2M, M2L, L2L (Graf Addition)
 * ------------------------------------------------------------------------- */

/* Dense complex matvec add: y += A * x, where A is (m, n), row-major. */
static inline void cmatvec_add(
    int m, int n,
    const double *restrict Ar, const double *restrict Ai,
    const double *restrict xr, const double *restrict xi,
    double *restrict yr, double *restrict yi
) {
    int i = 0;
    for (; i + 3 < m; i += 4) {
        const double *r0r = Ar + (size_t)(i + 0) * (size_t)n;
        const double *r0i = Ai + (size_t)(i + 0) * (size_t)n;
        const double *r1r = Ar + (size_t)(i + 1) * (size_t)n;
        const double *r1i = Ai + (size_t)(i + 1) * (size_t)n;
        const double *r2r = Ar + (size_t)(i + 2) * (size_t)n;
        const double *r2i = Ai + (size_t)(i + 2) * (size_t)n;
        const double *r3r = Ar + (size_t)(i + 3) * (size_t)n;
        const double *r3i = Ai + (size_t)(i + 3) * (size_t)n;
        double s0r = 0.0, s0i = 0.0, s1r = 0.0, s1i = 0.0;
        double s2r = 0.0, s2i = 0.0, s3r = 0.0, s3i = 0.0;
        for (int j = 0; j < n; ++j) {
            double xjr = xr[j], xji = xi[j];
            s0r += r0r[j] * xjr - r0i[j] * xji;
            s0i += r0r[j] * xji + r0i[j] * xjr;
            s1r += r1r[j] * xjr - r1i[j] * xji;
            s1i += r1r[j] * xji + r1i[j] * xjr;
            s2r += r2r[j] * xjr - r2i[j] * xji;
            s2i += r2r[j] * xji + r2i[j] * xjr;
            s3r += r3r[j] * xjr - r3i[j] * xji;
            s3i += r3r[j] * xji + r3i[j] * xjr;
        }
        yr[i + 0] += s0r; yi[i + 0] += s0i;
        yr[i + 1] += s1r; yi[i + 1] += s1i;
        yr[i + 2] += s2r; yi[i + 2] += s2i;
        yr[i + 3] += s3r; yi[i + 3] += s3i;
    }
    for (; i < m; ++i) {
        const double *r0r = Ar + (size_t)i * (size_t)n;
        const double *r0i = Ai + (size_t)i * (size_t)n;
        double s0r = 0.0, s0i = 0.0;
        for (int j = 0; j < n; ++j) {
            double xjr = xr[j], xji = xi[j];
            s0r += r0r[j] * xjr - r0i[j] * xji;
            s0i += r0r[j] * xji + r0i[j] * xjr;
        }
        yr[i] += s0r; yi[i] += s0i;
    }
}

void eval_m2m_low_2d_c(
    int32_t n_parents,
    const int32_t *parent_children_loc, /* (n_parents, 4), -1 if absent */
    int n_p, int n_c,
    const double *mat_r, const double *mat_i, /* (4, n_p, n_c) */
    const double *Mc_r, const double *Mc_i,
    double *Mp_r, double *Mp_i,
    int num_threads
) {
    size_t mat_stride = (size_t)n_p * (size_t)n_c;
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel for schedule(dynamic, 8)
    for (int32_t p_idx = 0; p_idx < n_parents; ++p_idx) {
        double *yr = Mp_r + (size_t)p_idx * (size_t)n_p;
        double *yi = Mp_i + (size_t)p_idx * (size_t)n_p;
        for (int q = 0; q < 4; ++q) {
            int32_t c_idx = parent_children_loc[4 * p_idx + q];
            if (c_idx < 0) continue;
            cmatvec_add(
                n_p, n_c,
                mat_r + (size_t)q * mat_stride,
                mat_i + (size_t)q * mat_stride,
                Mc_r + (size_t)c_idx * (size_t)n_c,
                Mc_i + (size_t)c_idx * (size_t)n_c,
                yr, yi
            );
        }
    }
}

void eval_l2l_low_2d_c(
    int32_t n_children, const int32_t *child_parent_loc, const int32_t *child_quad,
    int n_c, int n_p,
    const double *mat_r, const double *mat_i, /* (4, n_c, n_p) */
    const double *Lp_r, const double *Lp_i,
    double *Lc_r, double *Lc_i,
    int num_threads
) {
    size_t mat_stride = (size_t)n_c * (size_t)n_p;
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel for schedule(dynamic, 8)
    for (int32_t c_idx = 0; c_idx < n_children; ++c_idx) {
        int32_t p_idx = child_parent_loc[c_idx];
        if (p_idx < 0) continue;
        int q = child_quad[c_idx];
        cmatvec_add(
            n_c, n_p,
            mat_r + (size_t)q * mat_stride,
            mat_i + (size_t)q * mat_stride,
            Lp_r + (size_t)p_idx * (size_t)n_p,
            Lp_i + (size_t)p_idx * (size_t)n_p,
            Lc_r + (size_t)c_idx * (size_t)n_c,
            Lc_i + (size_t)c_idx * (size_t)n_c
        );
    }
}

void eval_m2l_low_2d_c(
    int32_t n_tgt_boxes,
    const int32_t *l2_ptr, const int32_t *l2_src_loc, const int32_t *l2_off_id,
    int nterms,
    const double *mat_r, const double *mat_i, /* (40, nterms, nterms) */
    const double *M_r, const double *M_i,
    double *L_r, double *L_i,
    int num_threads
) {
    size_t mat_stride = (size_t)nterms * (size_t)nterms;
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t b = 0; b < n_tgt_boxes; ++b) {
        int32_t e0 = l2_ptr[b], e1 = l2_ptr[b + 1];
        if (e0 >= e1) continue;
        double *yr = L_r + (size_t)b * (size_t)nterms;
        double *yi = L_i + (size_t)b * (size_t)nterms;
        for (int32_t e = e0; e < e1; ++e) {
            int32_t s = l2_src_loc[e];
            int32_t oid = l2_off_id[e];
            cmatvec_add(
                nterms, nterms,
                mat_r + (size_t)oid * mat_stride,
                mat_i + (size_t)oid * mat_stride,
                M_r + (size_t)s * (size_t)nterms,
                M_i + (size_t)s * (size_t)nterms,
                yr, yi
            );
        }
    }
}

/* -------------------------------------------------------------------------
 * H. Compiled C99 + OpenMP High-Frequency Rokhlin Diagonal Engine
 * ------------------------------------------------------------------------- */

/* Pack Bessel modes M[n] (n=-p..p, rscale=1) into Fourier spectrum of length P:
 * spec[n mod P] = i^{-n} * M[n]. */
static inline void pack_bessel_to_spec(
    int p, int P,
    const double *restrict mr, const double *restrict mi,
    double *restrict sr, double *restrict si
) {
    memset(sr, 0, (size_t)P * sizeof(double));
    memset(si, 0, (size_t)P * sizeof(double));
    for (int n = -p; n <= p; ++n) {
        int idx = (n >= 0) ? n : (P + n);
        double vr = mr[p + n], vi = mi[p + n];
        /* i^{-n}: (-n) mod 4 in {0: 1, 1: i, 2: -1, 3: -i} */
        int q = ((-n) % 4 + 4) & 3;
        if (q == 0)      { sr[idx] =  vr; si[idx] =  vi; }
        else if (q == 1) { sr[idx] = -vi; si[idx] =  vr; }
        else if (q == 2) { sr[idx] = -vr; si[idx] = -vi; }
        else             { sr[idx] =  vi; si[idx] = -vr; }
    }
}

/* Unpack Fourier spectrum of length P (already divided by P) into Bessel modes:
 * L[n] += i^{+n} * (spec[n mod P] / P) for n = -p..p. */
static inline void unpack_spec_add_bessel(
    int p, int P,
    const double *restrict sr, const double *restrict si,
    double *restrict lr, double *restrict li
) {
    double inv_P = 1.0 / (double)P;
    for (int n = -p; n <= p; ++n) {
        int idx = (n >= 0) ? n : (P + n);
        double vr = sr[idx] * inv_P;
        double vi = si[idx] * inv_P;
        int q = (n % 4 + 4) & 3;
        if (q == 0)      { lr[p + n] +=  vr; li[p + n] +=  vi; }
        else if (q == 1) { lr[p + n] += -vi; li[p + n] +=  vr; }
        else if (q == 2) { lr[p + n] += -vr; li[p + n] += -vi; }
        else             { lr[p + n] +=  vi; li[p + n] += -vr; }
    }
}

/* Convert compact Bessel multipoles M (rscale=1) to signature S (length P).
 * Adds into S (or overwrites when add_mode == 0). */
int eval_m2s_high_2d_c(
    int32_t n_boxes, const int32_t *box_indices, /* length n_boxes */
    int p, int P, int add_mode, int num_threads,
    const double *M_r, const double *M_i,
    double *S_r, double *S_i
) {
    if (n_boxes <= 0) return 0;
    int nterms = 2 * p + 1;
    FFTPlan235 plan;
    if (fft_plan_init(&plan, P, num_threads) != 0) return -1;
    int err_flag = 0;
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel
    {
        double *in_r = (double *)malloc((size_t)P * sizeof(double));
        double *in_i = (double *)malloc((size_t)P * sizeof(double));
        double *out_r = (double *)malloc((size_t)P * sizeof(double));
        double *out_i = (double *)malloc((size_t)P * sizeof(double));
        double *buf_r = (double *)malloc((size_t)P * sizeof(double));
        double *buf_i = (double *)malloc((size_t)P * sizeof(double));
        if (!in_r || !in_i || !out_r || !out_i || !buf_r || !buf_i) {
            #pragma omp atomic write
            err_flag = 1;
        } else {
            #pragma omp for schedule(dynamic, 1)
            for (int32_t k = 0; k < n_boxes; ++k) {
                int32_t b = box_indices[k];
                pack_bessel_to_spec(
                    p, P,
                    M_r + (size_t)b * (size_t)nterms,
                    M_i + (size_t)b * (size_t)nterms,
                    in_r, in_i
                );
                fft_stockham_exec(&plan, in_r, in_i, out_r, out_i, +1, buf_r, buf_i);
                double *dr = S_r + (size_t)b * (size_t)P;
                double *di = S_i + (size_t)b * (size_t)P;
                if (add_mode) {
                    for (int j = 0; j < P; ++j) {
                        dr[j] += out_r[j];
                        di[j] += out_i[j];
                    }
                } else {
                    memcpy(dr, out_r, (size_t)P * sizeof(double));
                    memcpy(di, out_i, (size_t)P * sizeof(double));
                }
            }
        }
        free(in_r); free(in_i); free(out_r); free(out_i); free(buf_r); free(buf_i);
    }
    fft_plan_free(&plan);
    return err_flag ? -1 : 0;
}

/* Extract compact Bessel multipoles M (rscale=1, 2*p+1) from S (length P). */
int eval_s2m_high_2d_c(
    int32_t n_boxes, const int32_t *has_src_flag,
    int p, int P, int num_threads,
    const double *S_r, const double *S_i,
    double *M_r, double *M_i
) {
    if (n_boxes <= 0) return 0;
    int nterms = 2 * p + 1;
    FFTPlan235 plan;
    if (fft_plan_init(&plan, P, num_threads) != 0) return -1;
    int err_flag = 0;
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel
    {
        double *out_r = (double *)malloc((size_t)P * sizeof(double));
        double *out_i = (double *)malloc((size_t)P * sizeof(double));
        double *buf_r = (double *)malloc((size_t)P * sizeof(double));
        double *buf_i = (double *)malloc((size_t)P * sizeof(double));
        if (!out_r || !out_i || !buf_r || !buf_i) {
            #pragma omp atomic write
            err_flag = 1;
        } else {
            #pragma omp for schedule(dynamic, 1)
            for (int32_t b = 0; b < n_boxes; ++b) {
                if (!has_src_flag[b]) continue;
                fft_stockham_exec(
                    &plan,
                    S_r + (size_t)b * (size_t)P,
                    S_i + (size_t)b * (size_t)P,
                    out_r, out_i, -1, buf_r, buf_i
                );
                double *mr = M_r + (size_t)b * (size_t)nterms;
                double *mi = M_i + (size_t)b * (size_t)nterms;
                memset(mr, 0, (size_t)nterms * sizeof(double));
                memset(mi, 0, (size_t)nterms * sizeof(double));
                unpack_spec_add_bessel(p, P, out_r, out_i, mr, mi);
            }
        }
        free(out_r); free(out_i); free(buf_r); free(buf_i);
    }
    fft_plan_free(&plan);
    return err_flag ? -1 : 0;
}

/* Build up to 7 canonical D4-orbit Rokhlin tables T7[7, P] in C99+OpenMP. */
int build_rokhlin_tables_7_c(
    int L, int P, double h, double kr, double ki,
    const int32_t *active_orbit, int num_threads,
    double *T7_r, double *T7_i
) {
    static const int BASE_DX[7] = {2, 2, 2, 3, 3, 3, 3};
    static const int BASE_DY[7] = {0, 1, 2, 0, 1, 2, 3};
    FFTPlan235 plan;
    if (fft_plan_init(&plan, P, num_threads) != 0) return -1;

    double kabs = hypot(kr, ki);
    double max_z = kabs * h * sqrt(18.0);
    int max_work = miller_start_order(L, max_z) + 16;
    int err_flag = 0;

#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel
    {
        double *hr    = (double *)malloc((size_t)(L + 2) * sizeof(double));
        double *hi    = (double *)malloc((size_t)(L + 2) * sizeof(double));
        double *work  = (double *)malloc((size_t)(max_work + 4) * sizeof(double));
        double *that_r = (double *)malloc((size_t)P * sizeof(double));
        double *that_i = (double *)malloc((size_t)P * sizeof(double));
        double *buf_r  = (double *)malloc((size_t)P * sizeof(double));
        double *buf_i  = (double *)malloc((size_t)P * sizeof(double));
        int local_ok = (hr && hi && work && that_r && that_i && buf_r && buf_i);
        if (!local_ok) {
            #pragma omp atomic write
            err_flag = 1;
        }
        #pragma omp for schedule(dynamic, 1)
        for (int o = 0; o < 7; ++o) {
            if (!local_ok || !active_orbit[o]) continue;
            double dx = (double)BASE_DX[o];
            double dy = (double)BASE_DY[o];
            double d_len = h * hypot(dx, dy);
            double phi0 = atan2(dy, dx);
            hankel_hn_scaled(L, kr * d_len, ki * d_len, 1.0, hr, hi, work);

            memset(that_r, 0, (size_t)P * sizeof(double));
            memset(that_i, 0, (size_t)P * sizeof(double));
            that_r[0] = hr[0];
            that_i[0] = hi[0];

            double c1 = cos(phi0), s1 = sin(phi0);
            double cq = 1.0, sq = 0.0;
            for (int q = 1; q <= L; ++q) {
                if ((q & 255) == 0) {
                    double ang = (double)q * phi0;
                    cq = cos(ang);
                    sq = sin(ang);
                } else {
                    double ncq = cq * c1 - sq * s1;
                    double nsq = cq * s1 + sq * c1;
                    cq = ncq;
                    sq = nsq;
                }
                double hqr = hr[q], hqi = hi[q];
                double wr, wi;
                int rot = q & 3;
                if (rot == 0)      { wr =  hqr; wi =  hqi; }
                else if (rot == 1) { wr = -hqi; wi =  hqr; }
                else if (rot == 2) { wr = -hqr; wi = -hqi; }
                else               { wr =  hqi; wi = -hqr; }
                /* +q: w * exp(-i*q*phi0) */
                that_r[q] = wr * cq + wi * sq;
                that_i[q] = wi * cq - wr * sq;
                /* -q: i^(-q)*(-1)^q*H_q = i^q*H_q = w, times exp(+i*q*phi0) */
                that_r[P - q] = wr * cq - wi * sq;
                that_i[P - q] = wi * cq + wr * sq;
            }
            fft_stockham_exec(
                &plan, that_r, that_i,
                T7_r + (size_t)o * (size_t)P,
                T7_i + (size_t)o * (size_t)P,
                +1, buf_r, buf_i
            );
        }
        free(hr); free(hi); free(work);
        free(that_r); free(that_i); free(buf_r); free(buf_i);
    }
    fft_plan_free(&plan);
    return err_flag ? -1 : 0;
}

/* Build 4 high-frequency child shift vectors (4, P) in C99+OpenMP. */
void build_rokhlin_shifts_c(
    int P, double hp, double kr, double ki, int num_threads,
    double *up_r, double *up_i, double *dn_r, double *dn_i
) {
    static const double SX[4] = {-0.25, +0.25, -0.25, +0.25};
    static const double SY[4] = {-0.25, -0.25, +0.25, +0.25};
    double dtheta = (2.0 * M_PI) / (double)P;
    int is_real = (ki == 0.0);
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < P; ++j) {
        double th = dtheta * (double)j;
        double cs = cos(th), sn = sin(th);
        for (int q = 0; q < 4; ++q) {
            double proj = hp * (SX[q] * cs + SY[q] * sn);
            double pr = kr * proj;
            double c = cos(pr), s = sin(pr);
            size_t idx = (size_t)q * (size_t)P + (size_t)j;
            if (is_real) {
                /* up = exp(-i*pr), dn = exp(+i*pr) */
                up_r[idx] = c;  up_i[idx] = -s;
                dn_r[idx] = c;  dn_i[idx] =  s;
            } else {
                double pi_ = ki * proj;
                double e_up = exp(pi_);
                double e_dn = exp(-pi_);
                up_r[idx] = e_up * c;  up_i[idx] = -e_up * s;
                dn_r[idx] = e_dn * c;  dn_i[idx] =  e_dn * s;
            }
        }
    }
}

/* High-frequency M2M (handles BOTH low-to-high crossover AND high-to-high!):
 * Takes children's compact Bessel multipoles Mc (unscaled via rscale_c^|m|,
 * note rscale_c == 1 whenever child is high-freq or kh_c >= 2), zero-pads to
 * P_p, IFFTs to parent signature grid, shifts by shift_up[q], adds into Sp. */
int eval_m2m_to_sig_2d_c(
    int32_t n_parents, const int32_t *parent_children_loc,
    int p_c, double rscale_c, int P_p,
    const double *shift_r, const double *shift_i, /* (4, P_p) */
    const double *Mc_r, const double *Mc_i,
    double *Sp_r, double *Sp_i,
    int num_threads
) {
    if (n_parents <= 0) return 0;
    int n_c = 2 * p_c + 1;
    FFTPlan235 plan;
    if (fft_plan_init(&plan, P_p, num_threads) != 0) return -1;
    int err_flag = 0;
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel
    {
        double *in_r = (double *)malloc((size_t)P_p * sizeof(double));
        double *in_i = (double *)malloc((size_t)P_p * sizeof(double));
        double *out_r = (double *)malloc((size_t)P_p * sizeof(double));
        double *out_i = (double *)malloc((size_t)P_p * sizeof(double));
        double *buf_r = (double *)malloc((size_t)P_p * sizeof(double));
        double *buf_i = (double *)malloc((size_t)P_p * sizeof(double));
        double *rs_pow = (double *)malloc((size_t)(p_c + 1) * sizeof(double));
        if (!in_r || !in_i || !out_r || !out_i || !buf_r || !buf_i || !rs_pow) {
            #pragma omp atomic write
            err_flag = 1;
        } else {
            rs_pow[0] = 1.0;
            for (int n = 1; n <= p_c; ++n) rs_pow[n] = rs_pow[n - 1] * rscale_c;

            #pragma omp for schedule(dynamic, 1)
            for (int32_t p_idx = 0; p_idx < n_parents; ++p_idx) {
                double *dr = Sp_r + (size_t)p_idx * (size_t)P_p;
                double *di = Sp_i + (size_t)p_idx * (size_t)P_p;
                for (int q = 0; q < 4; ++q) {
                    int32_t c_idx = parent_children_loc[4 * p_idx + q];
                    if (c_idx < 0) continue;
                    const double *mcr = Mc_r + (size_t)c_idx * (size_t)n_c;
                    const double *mci = Mc_i + (size_t)c_idx * (size_t)n_c;
                    memset(in_r, 0, (size_t)P_p * sizeof(double));
                    memset(in_i, 0, (size_t)P_p * sizeof(double));
                    for (int n = -p_c; n <= p_c; ++n) {
                        int idx = (n >= 0) ? n : (P_p + n);
                        double sc = rs_pow[n >= 0 ? n : -n];
                        double vr = mcr[p_c + n] * sc;
                        double vi = mci[p_c + n] * sc;
                        int rot = ((-n) % 4 + 4) & 3;
                        if (rot == 0)      { in_r[idx] =  vr; in_i[idx] =  vi; }
                        else if (rot == 1) { in_r[idx] = -vi; in_i[idx] =  vr; }
                        else if (rot == 2) { in_r[idx] = -vr; in_i[idx] = -vi; }
                        else               { in_r[idx] =  vi; in_i[idx] = -vr; }
                    }
                    fft_stockham_exec(
                        &plan, in_r, in_i, out_r, out_i, +1, buf_r, buf_i
                    );
                    const double *shr = shift_r + (size_t)q * (size_t)P_p;
                    const double *shi = shift_i + (size_t)q * (size_t)P_p;
                    for (int j = 0; j < P_p; ++j) {
                        double or_ = out_r[j], oi_ = out_i[j];
                        double sr_ = shr[j], si_ = shi[j];
                        dr[j] += or_ * sr_ - oi_ * si_;
                        di[j] += or_ * si_ + oi_ * sr_;
                    }
                }
            }
        }
        free(in_r); free(in_i); free(out_r); free(out_i);
        free(buf_r); free(buf_i); free(rs_pow);
    }
    fft_plan_free(&plan);
    return err_flag ? -1 : 0;
}

/* High-frequency Rokhlin Diagonal M2L with 7-orbit D4 symmetry & thread-local
 * signature accumulation:
 * For each target box b:
 *   1. L_sig[0..P-1] = sum_{e in List2(b)} T7_D4[oid] * S[src] (O(P)!)
 *   2. Forward FFT(P) of L_sig -> bandlimit & unpack into compact L_modes[b, 0..2p]!
 * ZERO level-wide L_sig allocation and 5.71x smaller T tables! */
int eval_m2l_high_2d_c(
    int32_t n_tgt_boxes,
    const int32_t *l2_ptr, const int32_t *l2_src_loc, const int32_t *l2_off_id,
    const int32_t *off_base, const int32_t *off_flip, const int32_t *off_rotq,
    int p, int P,
    const double *T7_r, const double *T7_i, /* (7, P) */
    const double *S_r, const double *S_i,   /* (n_boxes, P) */
    double *L_r, double *L_i,               /* (n_boxes, 2*p+1) */
    int num_threads
) {
    if (n_tgt_boxes <= 0) return 0;
    int nterms = 2 * p + 1;
    int Q = P / 4;
    FFTPlan235 plan;
    if (fft_plan_init(&plan, P, num_threads) != 0) return -1;
    int err_flag = 0;
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel
    {
        double *lsig_r = (double *)malloc((size_t)P * sizeof(double));
        double *lsig_i = (double *)malloc((size_t)P * sizeof(double));
        double *spec_r = (double *)malloc((size_t)P * sizeof(double));
        double *spec_i = (double *)malloc((size_t)P * sizeof(double));
        double *buf_r  = (double *)malloc((size_t)P * sizeof(double));
        double *buf_i  = (double *)malloc((size_t)P * sizeof(double));
        if (!lsig_r || !lsig_i || !spec_r || !spec_i || !buf_r || !buf_i) {
            #pragma omp atomic write
            err_flag = 1;
        } else {
            #pragma omp for schedule(dynamic, 1)
            for (int32_t b = 0; b < n_tgt_boxes; ++b) {
                int32_t e0 = l2_ptr[b], e1 = l2_ptr[b + 1];
                if (e0 >= e1) continue;
                memset(lsig_r, 0, (size_t)P * sizeof(double));
                memset(lsig_i, 0, (size_t)P * sizeof(double));
                for (int32_t e = e0; e < e1; ++e) {
                    int32_t s = l2_src_loc[e];
                    int32_t oid = l2_off_id[e];
                    int32_t b7 = off_base[oid];
                    int32_t flip = off_flip[oid];
                    int shift = (int)off_rotq[oid] * Q;
                    const double *tr = T7_r + (size_t)b7 * (size_t)P;
                    const double *ti = T7_i + (size_t)b7 * (size_t)P;
                    const double *sr = S_r + (size_t)s * (size_t)P;
                    const double *si = S_i + (size_t)s * (size_t)P;
                    if (flip == 0) {
                        /* T[(j - shift) mod P] */
                        int rem = P - shift;
                        const double *tr1 = tr + rem;
                        const double *ti1 = ti + rem;
                        for (int j = 0; j < shift; ++j) {
                            double tjr = tr1[j], tji = ti1[j];
                            double sjr = sr[j], sji = si[j];
                            lsig_r[j] += tjr * sjr - tji * sji;
                            lsig_i[j] += tjr * sji + tji * sjr;
                        }
                        double *lr2 = lsig_r + shift;
                        double *li2 = lsig_i + shift;
                        const double *sr2 = sr + shift;
                        const double *si2 = si + shift;
                        for (int j = 0; j < rem; ++j) {
                            double tjr = tr[j], tji = ti[j];
                            double sjr = sr2[j], sji = si2[j];
                            lr2[j] += tjr * sjr - tji * sji;
                            li2[j] += tjr * sji + tji * sjr;
                        }
                    } else {
                        /* T[(shift - j) mod P] */
                        for (int j = 0; j <= shift; ++j) {
                            int ti_idx = shift - j;
                            double tjr = tr[ti_idx], tji = ti[ti_idx];
                            double sjr = sr[j], sji = si[j];
                            lsig_r[j] += tjr * sjr - tji * sji;
                            lsig_i[j] += tjr * sji + tji * sjr;
                        }
                        int base_idx = P + shift;
                        for (int j = shift + 1; j < P; ++j) {
                            int ti_idx = base_idx - j;
                            double tjr = tr[ti_idx], tji = ti[ti_idx];
                            double sjr = sr[j], sji = si[j];
                            lsig_r[j] += tjr * sjr - tji * sji;
                            lsig_i[j] += tjr * sji + tji * sjr;
                        }
                    }
                }
                fft_stockham_exec(
                    &plan, lsig_r, lsig_i, spec_r, spec_i, -1, buf_r, buf_i
                );
                unpack_spec_add_bessel(
                    p, P, spec_r, spec_i,
                    L_r + (size_t)b * (size_t)nterms,
                    L_i + (size_t)b * (size_t)nterms
                );
            }
        }
        free(lsig_r); free(lsig_i); free(spec_r); free(spec_i);
        free(buf_r); free(buf_i);
    }
    fft_plan_free(&plan);
    return err_flag ? -1 : 0;
}

/* High-frequency L2L (handles BOTH high-to-high AND high-to-low crossover!):
 * For each non-leaf parent box at high-freq level ell:
 *   1. Expand Lp[parent] (2*p_p+1, rscale_p=1) -> L_sig_p (P_p) via 1 IFFT.
 *   2. For each existing child q in 0..3:
 *      - Multiply L_sig_p by shift_dn[q, :] (exp(+i*k*d_q.s))
 *      - Forward FFT(P_p) -> extract [-p_c..p_c], scale by rscale_c^|n|, add!
 * ZERO level-wide signature allocation and 6-buffer thread scratch! */
int eval_l2l_from_high_2d_c(
    int32_t n_parents, const int32_t *parent_children_loc,
    int p_p, int P_p, int p_c, double rscale_c,
    const double *shift_r, const double *shift_i, /* (4, P_p) */
    const double *Lp_r, const double *Lp_i,
    double *Lc_r, double *Lc_i,
    int num_threads
) {
    if (n_parents <= 0) return 0;
    int n_p = 2 * p_p + 1;
    int n_c = 2 * p_c + 1;
    FFTPlan235 plan;
    if (fft_plan_init(&plan, P_p, num_threads) != 0) return -1;
    int err_flag = 0;
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel
    {
        double *lsig_r = (double *)malloc((size_t)P_p * sizeof(double));
        double *lsig_i = (double *)malloc((size_t)P_p * sizeof(double));
        double *work_r = (double *)malloc((size_t)P_p * sizeof(double));
        double *work_i = (double *)malloc((size_t)P_p * sizeof(double));
        double *buf_r  = (double *)malloc((size_t)P_p * sizeof(double));
        double *buf_i  = (double *)malloc((size_t)P_p * sizeof(double));
        double *rs_pow = (double *)malloc((size_t)(p_c + 1) * sizeof(double));
        if (!lsig_r || !lsig_i || !work_r || !work_i || !buf_r || !buf_i
            || !rs_pow) {
            #pragma omp atomic write
            err_flag = 1;
        } else {
            double inv_Pp = 1.0 / (double)P_p;
            rs_pow[0] = inv_Pp;
            for (int n = 1; n <= p_c; ++n) rs_pow[n] = rs_pow[n - 1] * rscale_c;

            #pragma omp for schedule(dynamic, 1)
            for (int32_t p_idx = 0; p_idx < n_parents; ++p_idx) {
                int any_child = 0;
                for (int q = 0; q < 4; ++q) {
                    if (parent_children_loc[4 * p_idx + q] >= 0) {
                        any_child = 1;
                        break;
                    }
                }
                if (!any_child) continue;

                pack_bessel_to_spec(
                    p_p, P_p,
                    Lp_r + (size_t)p_idx * (size_t)n_p,
                    Lp_i + (size_t)p_idx * (size_t)n_p,
                    work_r, work_i
                );
                fft_stockham_exec(
                    &plan, work_r, work_i, lsig_r, lsig_i, +1, buf_r, buf_i
                );

                for (int q = 0; q < 4; ++q) {
                    int32_t c_idx = parent_children_loc[4 * p_idx + q];
                    if (c_idx < 0) continue;
                    const double *shr = shift_r + (size_t)q * (size_t)P_p;
                    const double *shi = shift_i + (size_t)q * (size_t)P_p;
                    for (int j = 0; j < P_p; ++j) {
                        double lr_ = lsig_r[j], li_ = lsig_i[j];
                        double sr_ = shr[j], si_ = shi[j];
                        work_r[j] = lr_ * sr_ - li_ * si_;
                        work_i[j] = lr_ * si_ + li_ * sr_;
                    }
                    fft_stockham_exec(
                        &plan, work_r, work_i, work_r, work_i, -1, buf_r, buf_i
                    );
                    double *lcr = Lc_r + (size_t)c_idx * (size_t)n_c;
                    double *lci = Lc_i + (size_t)c_idx * (size_t)n_c;
                    for (int n = -p_c; n <= p_c; ++n) {
                        int idx = (n >= 0) ? n : (P_p + n);
                        double sc = rs_pow[n >= 0 ? n : -n];
                        double vr = work_r[idx] * sc;
                        double vi = work_i[idx] * sc;
                        int rot = (n % 4 + 4) & 3;
                        if (rot == 0) {
                            lcr[p_c + n] += vr; lci[p_c + n] += vi;
                        } else if (rot == 1) {
                            lcr[p_c + n] += -vi; lci[p_c + n] += vr;
                        } else if (rot == 2) {
                            lcr[p_c + n] += -vr; lci[p_c + n] += -vi;
                        } else {
                            lcr[p_c + n] += vi; lci[p_c + n] += -vr;
                        }
                    }
                }
            }
        }
        free(lsig_r); free(lsig_i); free(work_r); free(work_i);
        free(buf_r); free(buf_i); free(rs_pow);
    }
    fft_plan_free(&plan);
    return err_flag ? -1 : 0;
}

/* Expose C99 Hankel and Stockham FFT for unit testing & verification */
void test_hankel01_batch_c(
    int32_t n, const double *zr, const double *zi,
    double *h0r, double *h0i, double *h1r, double *h1i
) {
    for (int32_t i = 0; i < n; ++i) {
        hankel01_complex(zr[i], zi[i], &h0r[i], &h0i[i], &h1r[i], &h1i[i]);
    }
}

int test_fft_235_c(
    int n, const double *in_r, const double *in_i,
    double *out_r, double *out_i, int sign
) {
    double *br = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    double *bi = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    if (!br || !bi) { free(br); free(bi); return -1; }
    int rc = fft_stockham_235(n, in_r, in_i, out_r, out_i, sign, br, bi);
    free(br); free(bi);
    return rc;
}
"""


# ---------------------------------------------------------------------------
# 2. Thread-Safe On-Demand Shared-Library Compiler & Loader
# ---------------------------------------------------------------------------

_LIB_LOCK = threading.Lock()
_LIB_STATE: dict[str, Any] = {"lib": None, "tried": False}


def _neutral_isa_fingerprint() -> str:
    """Return a neutral CPU ISA / compiler fingerprint for shared-library caching."""
    parts = [
        platform.system(),
        platform.machine(),
        f"ptr{ctypes.sizeof(ctypes.c_void_p)}",
    ]
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        with contextlib.suppress(OSError):
            text = cpuinfo.read_text(encoding="utf-8", errors="ignore")
            for line in text.splitlines():
                if line.lower().startswith("flags") or line.lower().startswith(
                    "features"
                ):
                    _, _, vals = line.partition(":")
                    feats = sorted(
                        f
                        for f in vals.split()
                        if f
                        in {
                            "avx",
                            "avx2",
                            "fma",
                            "avx512f",
                            "avx512dq",
                            "avx512vl",
                            "sse4_2",
                            "asimd",
                            "neon",
                        }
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
    """Return a private per-user directory for compiled shared libraries."""
    override = os.environ.get("VOLUMENTIAL_NATIVE_C_CACHE_DIR")
    if override:
        base = Path(override) / "wideband_helmholtz_2d"
    else:
        xdg = os.environ.get("XDG_CACHE_HOME")
        root = Path(xdg) if xdg else Path(tempfile.gettempdir())
        uid = getattr(os, "getuid", lambda: 0)()
        base = root / f"volumential_wideband_h2d_{uid}"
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
    """Attach exact ``ctypes`` argument and return types to all C99 entry points."""
    c_i32 = ctypes.c_int32
    c_int = ctypes.c_int
    c_dbl = ctypes.c_double
    c_vp = ctypes.c_void_p
    p_i32 = ctypes.POINTER(c_i32)
    p_dbl = ctypes.POINTER(c_dbl)

    lib.build_quadtree_2d_c.argtypes = [
        c_i32,
        p_dbl,
        p_dbl,
        c_i32,
        p_dbl,
        p_dbl,
        c_i32,
        c_dbl,
        c_dbl,
        c_dbl,
        c_i32,
        c_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        ctypes.POINTER(c_vp),
    ]
    lib.build_quadtree_2d_c.restype = c_int

    lib.free_boxes_2d_c.argtypes = [c_vp]
    lib.free_boxes_2d_c.restype = None

    lib.export_boxes_2d_c.argtypes = [
        c_vp,
        c_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_dbl,
        p_dbl,
        p_dbl,
    ]
    lib.export_boxes_2d_c.restype = None

    lib.build_lists_2d_c.argtypes = [c_vp, c_i32]
    lib.build_lists_2d_c.restype = c_vp

    lib.get_list_counts_2d_c.argtypes = [c_vp, p_i32, p_i32, p_i32, p_i32]
    lib.get_list_counts_2d_c.restype = None

    lib.export_lists_2d_c.argtypes = [
        c_vp,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
    ]
    lib.export_lists_2d_c.restype = None

    lib.free_lists_2d_c.argtypes = [c_vp]
    lib.free_lists_2d_c.restype = None

    lib.eval_p2p_list1_2d_c.argtypes = [
        c_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        c_int,
        p_dbl,
        p_dbl,
        c_int,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        c_dbl,
        c_dbl,
        c_int,
        c_int,
        c_int,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
    ]
    lib.eval_p2p_list1_2d_c.restype = None

    lib.eval_direct_2d_c.argtypes = [
        c_i32,
        p_dbl,
        p_dbl,
        c_i32,
        p_dbl,
        p_dbl,
        p_i32,
        c_int,
        p_dbl,
        p_dbl,
        c_int,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        c_dbl,
        c_dbl,
        c_int,
        c_int,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
    ]
    lib.eval_direct_2d_c.restype = None

    lib.eval_p2m_level_2d_c.argtypes = [
        c_i32,
        p_i32,
        p_i32,
        p_i32,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        c_int,
        p_dbl,
        p_dbl,
        c_int,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        c_dbl,
        c_dbl,
        c_dbl,
        c_int,
        c_int,
        p_dbl,
        p_dbl,
    ]
    lib.eval_p2m_level_2d_c.restype = c_int

    lib.eval_l2p_level_2d_c.argtypes = [
        c_i32,
        p_i32,
        p_i32,
        p_i32,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        c_dbl,
        c_dbl,
        c_dbl,
        c_int,
        c_int,
        c_int,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
    ]
    lib.eval_l2p_level_2d_c.restype = c_int

    lib.eval_list3_m2p_grouped_2d_c.argtypes = [
        c_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        c_dbl,
        c_dbl,
        c_dbl,
        c_int,
        c_int,
        c_int,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
    ]
    lib.eval_list3_m2p_grouped_2d_c.restype = c_int

    lib.eval_list4_p2l_grouped_2d_c.argtypes = [
        c_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        c_int,
        p_dbl,
        p_dbl,
        c_int,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        c_dbl,
        c_dbl,
        c_dbl,
        c_int,
        c_int,
        p_dbl,
        p_dbl,
    ]
    lib.eval_list4_p2l_grouped_2d_c.restype = c_int

    lib.eval_m2m_low_2d_c.argtypes = [
        c_i32,
        p_i32,
        c_int,
        c_int,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        c_int,
    ]
    lib.eval_m2m_low_2d_c.restype = None

    lib.eval_l2l_low_2d_c.argtypes = [
        c_i32,
        p_i32,
        p_i32,
        c_int,
        c_int,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        c_int,
    ]
    lib.eval_l2l_low_2d_c.restype = None

    lib.eval_m2l_low_2d_c.argtypes = [
        c_i32,
        p_i32,
        p_i32,
        p_i32,
        c_int,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        c_int,
    ]
    lib.eval_m2l_low_2d_c.restype = None

    lib.eval_m2s_high_2d_c.argtypes = [
        c_i32,
        p_i32,
        c_int,
        c_int,
        c_int,
        c_int,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
    ]
    lib.eval_m2s_high_2d_c.restype = c_int

    lib.eval_s2m_high_2d_c.argtypes = [
        c_i32,
        p_i32,
        c_int,
        c_int,
        c_int,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
    ]
    lib.eval_s2m_high_2d_c.restype = c_int

    lib.eval_m2m_to_sig_2d_c.argtypes = [
        c_i32,
        p_i32,
        c_int,
        c_dbl,
        c_int,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        c_int,
    ]
    lib.eval_m2m_to_sig_2d_c.restype = c_int

    lib.build_rokhlin_tables_7_c.argtypes = [
        c_int,
        c_int,
        c_dbl,
        c_dbl,
        c_dbl,
        p_i32,
        c_int,
        p_dbl,
        p_dbl,
    ]
    lib.build_rokhlin_tables_7_c.restype = c_int

    lib.build_rokhlin_shifts_c.argtypes = [
        c_int,
        c_dbl,
        c_dbl,
        c_dbl,
        c_int,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
    ]
    lib.build_rokhlin_shifts_c.restype = None

    lib.eval_m2l_high_2d_c.argtypes = [
        c_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        c_int,
        c_int,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        c_int,
    ]
    lib.eval_m2l_high_2d_c.restype = c_int

    lib.eval_l2l_from_high_2d_c.argtypes = [
        c_i32,
        p_i32,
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
        c_int,
    ]
    lib.eval_l2l_from_high_2d_c.restype = c_int

    lib.test_hankel01_batch_c.argtypes = [
        c_i32,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
    ]
    lib.test_hankel01_batch_c.restype = None

    lib.test_fft_235_c.argtypes = [
        c_int,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        c_int,
    ]
    lib.test_fft_235_c.restype = c_int


def _load_c_lib() -> ctypes.CDLL | None:
    """Compile (once, with disk caching) and load the C99+OpenMP kernel library."""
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
        so_path = cache_dir / f"libwideband_h2d_{digest}{ext}"

        if not so_path.is_file():
            tmp_c = cache_dir / f"wideband_h2d_{digest}_{os.getpid()}.c"
            tmp_so = cache_dir / f"libwideband_h2d_{digest}_{os.getpid()}{ext}"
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
                        cmd,
                        capture_output=True,
                        text=True,
                        check=False,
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


def wideband_helmholtz_2d_c_available() -> bool:
    """Return ``True`` when the compiled C99+OpenMP backend is available."""
    return _load_c_lib() is not None


# ---------------------------------------------------------------------------
# 3. Canonical List-2 Offsets, Bandwidth Selection & Smooth FFT Helpers
# ---------------------------------------------------------------------------


def _build_canonical_list2_offsets() -> tuple[
    np.ndarray, dict[tuple[int, int], int]
]:
    """Return 40 canonical List-2 integer offsets ``(dx, dy)`` and inverse map."""
    offsets: list[tuple[int, int]] = []
    mapping: dict[tuple[int, int], int] = {}
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            if abs(dx) <= 1 and abs(dy) <= 1:
                continue
            mapping[(dx, dy)] = len(offsets)
            offsets.append((dx, dy))
    return np.asarray(offsets, dtype=np.int32), mapping


_CANONICAL_L2_OFFSETS, _CANONICAL_L2_MAP = _build_canonical_list2_offsets()

#: Seven canonical D4-orbit base offsets ``(a, b)``, ``a in {2, 3}, 0 <= b <= a``.
_CANONICAL_L2_BASE7: tuple[tuple[int, int], ...] = (
    (2, 0),
    (2, 1),
    (2, 2),
    (3, 0),
    (3, 1),
    (3, 2),
    (3, 3),
)


def _build_l2_d4_symmetry_map() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map each of the 40 canonical List-2 offsets to ``(base7, flip, rot_q)``."""
    base_idx = {ab: idx for idx, ab in enumerate(_CANONICAL_L2_BASE7)}
    off_base = np.empty(40, dtype=np.int32)
    off_flip = np.empty(40, dtype=np.int32)
    off_rotq = np.empty(40, dtype=np.int32)
    two_pi = 2.0 * math.pi
    half_pi = 0.5 * math.pi

    for oid in range(40):
        dx = int(_CANONICAL_L2_OFFSETS[oid, 0])
        dy = int(_CANONICAL_L2_OFFSETS[oid, 1])
        a, b = max(abs(dx), abs(dy)), min(abs(dx), abs(dy))
        b_id = base_idx[(a, b)]
        phi0 = math.atan2(float(b), float(a))
        phi = math.atan2(float(dy), float(dx))
        matched = False
        for flip in (0, 1):
            for rq in range(4):
                cand = (-phi0 if flip else phi0) + rq * half_pi
                diff = (phi - cand + math.pi) % two_pi - math.pi
                if abs(diff) < 1e-12:
                    off_base[oid] = b_id
                    off_flip[oid] = flip
                    off_rotq[oid] = rq
                    matched = True
                    break
            if matched:
                break
        if not matched:
            raise RuntimeError(f"Failed to map List-2 offset {(dx, dy)} under D4")
    return (
        np.ascontiguousarray(off_base, dtype=np.int32),
        np.ascontiguousarray(off_flip, dtype=np.int32),
        np.ascontiguousarray(off_rotq, dtype=np.int32),
    )


_L2_OFF_BASE, _L2_OFF_FLIP, _L2_OFF_ROTQ = _build_l2_d4_symmetry_map()


def _next_smooth_235_mult4(n: int) -> int:
    """Return a fast multiple-of-4 5-smooth FFT length ``2^a 3^b 5^c >= n``.

    Favors radix-4-rich factorizations (bounding the exponents of 3 and 5)
    within a few percent of ``n`` so large FFTs avoid deep radix-3 chains.
    """
    target = max(8, int(n))
    rem = target & 3
    if rem:
        target += 4 - rem
    best = 1 << max(30, target.bit_length() + 2)
    best_cost = float("inf")
    max_cand = int(target * 1.08) + 16
    p2 = 4
    a = 2
    while p2 < max_cand or p2 < best:
        p23 = p2
        b = 0
        while (p23 < max_cand or p23 < best) and b <= 4:
            p235 = p23
            c = 0
            while p235 < target and c < 3:
                p235 *= 5
                c += 1
            if p235 >= target:
                # Prefer smaller radix-4-heavy lengths (cost ~ n * weighted stages)
                n_r4 = a // 2
                n_r2 = a & 1
                cost = float(p235) * (1.0 * n_r4 + 1.15 * n_r2 + 1.35 * b + 1.6 * c)
                if p235 <= max_cand and cost < best_cost:
                    best = p235
                    best_cost = cost
                elif best_cost == float("inf") and p235 < best:
                    best = p235
            if p23 >= target:
                break
            p23 *= 3
            b += 1
        if p2 >= max_cand and best < (1 << max(30, target.bit_length() + 2)):
            break
        p2 *= 2
        a += 1
    return best


def _next_smooth_235_even(n: int) -> int:
    """Return the smallest even 5-smooth integer ``>= n`` (multiple of 4)."""
    return _next_smooth_235_mult4(n)


def _debye_eta(u: float) -> float:
    """Return Debye exponent ``eta(u) = arccosh(1/u) - sqrt(1 - u^2) > 0``."""
    t = math.sqrt(max(0.0, 1.0 - u * u))
    return math.log((1.0 + t) / u) - t


def _log_abs_jn_debye(n: int, x: float) -> float:
    """Overflow-free Debye uniform asymptotic estimate of ``log|J_n(x)|``."""
    if x <= 0.0:
        return 0.0 if n == 0 else -1e300
    nf = float(n)
    if nf <= x:
        denom = max(math.sqrt(max(0.0, x * x - nf * nf)), x ** (2.0 / 3.0))
        return 0.5 * math.log(2.0 / (math.pi * denom))
    u = x / nf
    eta = _debye_eta(u)
    t = math.sqrt(max(0.0, 1.0 - u * u))
    denom = max(nf * t, 0.5 * (nf ** (2.0 / 3.0)))
    return -nf * eta - 0.5 * math.log(2.0 * math.pi * denom)


def _log_abs_hn_ratio_debye(n: int, x: float) -> float:
    """Overflow-free Debye estimate of ``log|H_n^(1)(x) / H_0^(1)(x)|``."""
    if x <= 0.0:
        return 0.0 if n == 0 else 1e300
    nf = float(n)
    if nf <= x:
        denom = max(math.sqrt(max(0.0, x * x - nf * nf)), x ** (2.0 / 3.0))
        return 0.5 * math.log(x / denom)
    u = x / nf
    eta = _debye_eta(u)
    t = math.sqrt(max(0.0, 1.0 - u * u))
    denom = max(nf * t, 0.5 * (nf ** (2.0 / 3.0)))
    return nf * eta + 0.5 * math.log(x / denom)


def _log_abs_hankel1_ratio(n: int, z: complex) -> float:
    """Overflow-free ``log|H_n^(1)(z) / H_0^(1)(z)|`` via ``hankel1e`` + Debye."""
    h0 = abs(hankel1e(0, z))
    hn = abs(hankel1e(n, z))
    if math.isfinite(h0) and h0 > 0.0 and math.isfinite(hn) and hn > 0.0:
        return math.log(hn) - math.log(h0)
    return _log_abs_hn_ratio_debye(n, abs(z))


def _log_truncation_ratio(n: int, z_out: complex, z_in: complex) -> float:
    """Overflow-free ``log|H_n^(1)(z_out) J_n(z_in) / H_0^(1)(z_out)|``."""
    h0 = abs(hankel1e(0, z_out))
    hn = abs(hankel1e(n, z_out))
    jn = abs(jve(n, z_in))
    if (
        math.isfinite(h0)
        and h0 > 0.0
        and math.isfinite(hn)
        and hn > 0.0
        and math.isfinite(jn)
        and jn > 0.0
    ):
        return math.log(hn) - math.log(h0) + math.log(jn) + abs(z_in.imag)
    return (
        _log_abs_hn_ratio_debye(n, abs(z_out))
        + _log_abs_jn_debye(n, abs(z_in))
        + abs(z_in.imag)
    )


def _select_multipole_order(k: complex, h: float, tol: float) -> int:
    """Select minimal cylindrical multipole/local order ``p`` for box side ``h``."""
    kh = abs(k) * h
    target = max(tol * 0.05, 1e-15)
    # Small-kh geometric bound: ratio R / d_min = (sqrt(2)/2) / 1.5 = sqrt(2)/3
    if kh < 0.05:
        p = max(4, math.ceil(math.log(target) / math.log(math.sqrt(2.0) / 3.0)) + 1)
        return min(p, 64)

    r_box = 0.5 * math.sqrt(2.0) * h
    d_min = 1.5 * h
    z_out = k * d_min
    z_in = k * r_box
    log_target = math.log(target)

    # Overflow-free Debye bracket (valid up to arbitrary k*h without any ceiling)
    x_in = abs(z_in)
    x_out = abs(z_out)
    im_in = abs(z_in.imag)

    def _debye_log_err(n: int) -> float:
        return (
            _log_abs_hn_ratio_debye(n, x_out)
            + _log_abs_jn_debye(n, x_in)
            + im_in
        )

    min_p = max(4, math.ceil(x_in))
    lo_d = min_p
    if _debye_log_err(lo_d) < log_target:
        p_deb = lo_d
    else:
        step = max(16, math.ceil(6.0 * (x_in ** (1.0 / 3.0)) + 16.0))
        hi_d = lo_d + step
        while _debye_log_err(hi_d) >= log_target:
            lo_d = hi_d
            step *= 2
            hi_d = lo_d + step
        while hi_d - lo_d > 1:
            mid = (lo_d + hi_d) // 2
            if _debye_log_err(mid) < log_target:
                hi_d = mid
            else:
                lo_d = mid
        p_deb = hi_d

    # Refine tightly using scaled hankel1e/jve + Debye fallback (no upper cap,
    # while retaining the oscillatory bandwidth floor min_p = ceil(|z_in|)).
    lo = max(min_p, p_deb - max(8, math.ceil(1.5 * (x_in ** (1.0 / 3.0)) + 4.0)))
    hi = p_deb + max(8, math.ceil(1.5 * (x_in ** (1.0 / 3.0)) + 4.0))
    while lo > min_p and _log_truncation_ratio(lo, z_out, z_in) < log_target:
        hi = lo
        lo = max(min_p, lo - max(8, (hi - lo) * 2))
    while _log_truncation_ratio(hi, z_out, z_in) >= log_target:
        lo = hi
        hi = hi + max(16, math.ceil(2.0 * (x_in ** (1.0 / 3.0)) + 16.0))

    if _log_truncation_ratio(lo, z_out, z_in) < log_target:
        return max(min_p, lo)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _log_truncation_ratio(mid, z_out, z_in) < log_target:
            hi = mid
        else:
            lo = mid
    return max(min_p, hi)


def _select_rokhlin_params(
    k: complex,
    h: float,
    tol: float,
    p: int,
    crossover_kh: float | None,
) -> tuple[bool, int, int]:
    """Select Rokhlin diagonal M2L parameters ``(is_high, L, P)`` for side ``h``."""
    kh = abs(k) * h
    # Keep strongly damped levels in low-freq Graf mode (avoid exp(+Im(k)*r) growth)
    if k.imag * h > 2.2:
        return False, 0, 0

    min_kh = 1.5 if crossover_kh is None else float(crossover_kh)
    if kh < min_kh or p < 10:
        return False, 0, 0

    z_d = k * (2.0 * h)
    z_rho = k * (math.sqrt(2.0) * h)
    h0_e = abs(hankel1e(0, z_d))
    if h0_e == 0.0 or not math.isfinite(h0_e):
        return False, 0, 0

    target = max(tol * 0.05, 1e-15)
    log_target = math.log(target)

    lo = max(p, math.ceil(abs(z_rho)))
    hi_cap = 2 * p
    if _log_truncation_ratio(lo, z_d, z_rho) < log_target:
        l_rok = lo
    elif _log_truncation_ratio(hi_cap, z_d, z_rho) >= log_target:
        l_rok = hi_cap
    else:
        hi = hi_cap
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if _log_truncation_ratio(mid, z_d, z_rho) < log_target:
                hi = mid
            else:
                lo = mid
        l_rok = hi

    # Check FP64 cancellation safety in log space (overflow- and underflow-free)
    log_h_ratio = max(0.0, _log_abs_hankel1_ratio(l_rok, z_d))
    log_amp_ratio = log_h_ratio + math.sqrt(2.0) * max(k.imag, 0.0) * h
    log_thresh = math.log(tol) + math.log(0.12) - math.log(5e-16)
    if crossover_kh is None and log_amp_ratio > log_thresh:
        return False, 0, 0

    # Zero-aliasing signature grid size (multiple of 4 for D4 symmetry): P > L + 2*p
    p_sig = _next_smooth_235_mult4(l_rok + 2 * p + 4)
    return True, l_rok, p_sig


def _scaled_hankel_seq(p_max: int, z: complex, rscale: float) -> np.ndarray:
    """Compute ``w[q] = rscale^q * H_q^(1)(z)`` for ``q = 0..p_max`` safely."""
    if p_max < 0:
        return np.empty(0, dtype=np.complex128)
    # When rscale == 1 and |z| >= 0.5, scipy's Amos hankel1 is fast and exact
    if rscale == 1.0 and abs(z) >= 0.5:
        qs = np.arange(p_max + 1, dtype=np.float64)
        vals = hankel1(qs, z)
        if np.all(np.isfinite(vals)):
            return np.asarray(vals, dtype=np.complex128)

    out = np.empty(p_max + 1, dtype=np.complex128)
    h0 = complex(hankel1(0, z))
    out[0] = h0
    if p_max == 0:
        return out
    h1 = complex(hankel1(1, z))

    if z.imag == 0.0 and z.real > 0.0:
        # Real z > 0: J_n * rscale^n via scipy + Y_n via scaled upward recurrence
        x = z.real
        y = np.empty(p_max + 1, dtype=np.float64)
        y[0] = h0.imag
        y[1] = rscale * h1.imag
        c = 2.0 * rscale / x
        rs2 = rscale * rscale
        for n in range(1, p_max):
            y[n + 1] = (n * c) * y[n] - rs2 * y[n - 1]
        ns = np.arange(p_max + 1, dtype=np.float64)
        jvals = np.asarray(jv(ns, x), dtype=np.float64) * (rscale**ns)
        out = jvals + 1j * y
        return out

    # Complex z (Im(z) > 0): scaled upward recurrence
    out[1] = rscale * h1
    c = (2.0 * rscale) / z
    rs2 = rscale * rscale
    for n in range(1, p_max):
        out[n + 1] = (n * c) * out[n] - rs2 * out[n - 1]
    return out


def _scaled_bessel_seq(p_max: int, z: complex, rscale: float) -> np.ndarray:
    """Compute ``j[n] = J_n(z) / rscale^n`` for ``n = 0..p_max`` safely."""
    if abs(z) == 0.0:
        out = np.zeros(p_max + 1, dtype=np.complex128)
        out[0] = 1.0
        return out
    if rscale == 1.0:
        return np.asarray(
            jv(np.arange(p_max + 1, dtype=np.float64), z), dtype=np.complex128
        )

    # Miller backward recurrence directly in scaled variable
    n0 = max(p_max, math.ceil(abs(z)))
    delta = max(34, math.ceil(12.5 * ((n0 + 1.0) ** (1.0 / 3.0)) + 26.0))
    m_start = n0 + delta
    if m_start & 1:
        m_start += 1
    w = np.zeros(m_start + 2, dtype=np.complex128)
    w[m_start] = 1.0
    c = (2.0 * rscale) / z
    rs2 = rscale * rscale
    for n in range(m_start, 0, -1):
        val = (n * c) * w[n] - rs2 * w[n + 1]
        w[n - 1] = val
        if abs(val) > 1e100:
            w[n - 1 : m_start + 1] *= 1e-100
    if z.imag == 0.0 and z.real > 0.0:
        ks = np.arange(2, m_start + 1, 2)
        norm = w[0].real + 2.0 * np.sum((rscale**ks) * w[ks].real)
        return (w[: p_max + 1].real / norm).astype(np.complex128)
    ks = np.arange(1, m_start + 1)
    norm = w[0] + 2.0 * np.sum(((-1j * rscale) ** ks) * w[1 : m_start + 1])
    return w[: p_max + 1] * (np.exp(-1j * z) / norm)


# ---------------------------------------------------------------------------
# 4. Configuration, Result, and Per-Level Precomputed Operators
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WidebandHelmholtz2DConfig:
    """Configuration for :class:`WidebandHelmholtz2DFMM`.

    Parameters
    ----------
    k:
        Helmholtz wavenumber (real positive or complex with
        ``Im(k) >= 0`` and ``|k| > 0``).
    tol:
        Target relative accuracy tolerance (e.g. ``1e-6``, ``1e-9``,
        ``1e-12``).
    ncrit:
        Maximum number of sources or targets per adaptive leaf box. If
        ``None``, selected automatically from problem size and tolerance.
    max_level:
        Maximum adaptive quadtree refinement depth.
    normalization:
        Kernel normalization: ``"green"`` for
        :math:`\\frac{i}{4} H_0^{(1)}(k r)` (matching Volumential PDEs and
        ``FMM2D``) or ``"hankel"`` for raw :math:`H_0^{(1)}(k r)`.
    crossover_kh:
        Optional manual override for the box-electrical-size threshold
        :math:`k h` above which Rokhlin diagonal translation is used. When
        ``None``, an FP64-safe crossover is chosen automatically per level.
    use_native_c:
        If ``True``, execute all tree, near-field, and far-field stages
        via the compiled C99+OpenMP backend (falling back to pure NumPy if
        no compiler is available). If ``False``, force the pure-NumPy path.
    num_threads:
        Optional OpenMP thread count override. ``None`` uses the runtime
        default (``OMP_NUM_THREADS``).
    points_layout:
        Coordinate array layout selector: ``"auto"``, ``"2xN"``, or
        ``"Nx2"``.
    """

    k: complex = 1.0
    tol: float = 1e-6
    ncrit: int | None = None
    max_level: int = 24
    normalization: Helmholtz2DNormalization = "green"
    crossover_kh: float | None = None
    use_native_c: bool = True
    num_threads: int | None = None
    points_layout: PointsLayout2D = "auto"

    def __post_init__(self) -> None:
        """Validate configuration parameters."""
        kc = complex(self.k)
        if not (math.isfinite(kc.real) and math.isfinite(kc.imag)):
            raise ValueError(f"k must be finite, got {self.k!r}")
        if abs(kc) == 0.0:
            raise ValueError("k must be nonzero for Helmholtz2D")
        if kc.imag < -1e-15:
            raise ValueError(
                f"Im(k) must be non-negative for outgoing Hankel kernel, got {kc!r}"
            )
        if kc.real < -1e-15:
            raise ValueError(f"Re(k) must be non-negative, got {kc!r}")
        if not (0.0 < self.tol < 1.0):
            raise ValueError(f"tol must be in (0, 1), got {self.tol!r}")
        if self.ncrit is not None and self.ncrit < 1:
            raise ValueError(f"ncrit must be >= 1, got {self.ncrit!r}")
        if self.max_level < 1 or self.max_level > 28:
            raise ValueError(f"max_level must be in [1, 28], got {self.max_level!r}")
        if self.normalization not in ("green", "hankel"):
            raise ValueError(f"unknown normalization={self.normalization!r}")
        if self.points_layout not in ("auto", "2xN", "Nx2"):
            raise ValueError(f"unknown points_layout={self.points_layout!r}")
        if self.num_threads is not None and self.num_threads < 1:
            raise ValueError(f"num_threads must be >= 1, got {self.num_threads!r}")


@dataclass
class WidebandHelmholtz2DResult:
    """Output container returned by :meth:`WidebandHelmholtz2DFMM.evaluate`.

    Parameters
    ----------
    potential:
        Complex potential evaluated at all target locations, shape
        ``(n_targets,)``.
    grad:
        Complex gradient ``(du/dx, du/dy)`` of shape ``(2, n_targets)``
        when ``pg == 2``, or ``None`` when ``pg == 1``.
    timings:
        Wall-clock timing breakdown in seconds (``tree_s``, ``setup_s``,
        ``near_s``, ``far_s``, ``total_s``, and sub-stage timings).
    stats:
        Diagnostic metadata including box counts, level orders, signature
        grid sizes, crossover level, backend, and peak far-field bytes.
    """

    potential: np.ndarray
    grad: np.ndarray | None
    timings: dict[str, float]
    stats: dict[str, Any]


@dataclass
class _LevelOps:
    """Precomputed translation operators for a single quadtree level."""

    level: int
    h: float
    p: int
    rscale: float
    is_high: bool
    L_rokhlin: int
    P_sig: int
    # Low-frequency 40 canonical M2L matrices: (40, 2p+1, 2p+1) split real/imag
    m2l_low_r: np.ndarray | None = None
    m2l_low_i: np.ndarray | None = None
    # High-frequency 7 canonical D4-orbit Rokhlin diagonal tables: (7, P_sig)
    T_high_r: np.ndarray | None = None
    T_high_i: np.ndarray | None = None
    # Upward/downward shift operators from child level ell+1 to parent level ell:
    # Low-to-low: (4, 2p_p+1, 2p_c+1)
    m2m_low_r: np.ndarray | None = None
    m2m_low_i: np.ndarray | None = None
    l2l_low_r: np.ndarray | None = None
    l2l_low_i: np.ndarray | None = None
    # High-freq parent shifts: exp(-/+ i k d_q . s(theta)) of shape (4, P_sig)
    shift_up_r: np.ndarray | None = None
    shift_up_i: np.ndarray | None = None
    shift_dn_r: np.ndarray | None = None
    shift_dn_i: np.ndarray | None = None


def _normalize_points_2d(
    pts: np.ndarray,
    layout: PointsLayout2D,
    name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize a 2D point cloud into contiguous FP64 ``(x, y)`` arrays."""
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got shape {arr.shape}")
    if layout == "2xN":
        if arr.shape[0] != 2:
            raise ValueError(
                f"{name} with layout='2xN' must have shape (2, N), got {arr.shape}"
            )
        x, y = arr[0], arr[1]
    elif layout == "Nx2":
        if arr.shape[1] != 2:
            raise ValueError(
                f"{name} with layout='Nx2' must have shape (N, 2), got {arr.shape}"
            )
        x, y = arr[:, 0], arr[:, 1]
    elif arr.shape[0] == 2 and arr.shape[1] != 2:
        x, y = arr[0], arr[1]
    elif arr.shape[1] == 2 and arr.shape[0] != 2:
        x, y = arr[:, 0], arr[:, 1]
    elif arr.shape == (2, 2):
        x, y = arr[0], arr[1]
    else:
        raise ValueError(f"{name} must have shape (2, N) or (N, 2), got {arr.shape}")
    return np.ascontiguousarray(x, dtype=np.float64), np.ascontiguousarray(
        y, dtype=np.float64
    )


def _normalize_dipoles_2d(
    n_src: int,
    dipstr: np.ndarray | None,
    dipvec: np.ndarray | None,
    dipoles: np.ndarray | None,
    layout: PointsLayout2D,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Normalize dipole inputs into contiguous ``(px_r, px_i, py_r, py_i)``."""
    if dipoles is not None and (dipstr is not None or dipvec is not None):
        raise ValueError(
            "Specify either 'dipoles' or ('dipstr', 'dipvec'), not both."
        )
    if dipoles is not None:
        arr = np.asarray(dipoles, dtype=np.complex128)
        if arr.ndim != 2:
            raise ValueError(f"dipoles must be a 2D array, got shape {arr.shape}")
        if layout == "2xN" or (
            layout == "auto" and arr.shape[0] == 2 and arr.shape[1] == n_src
        ):
            px, py = arr[0], arr[1]
        elif layout == "Nx2" or (
            layout == "auto" and arr.shape[1] == 2 and arr.shape[0] == n_src
        ):
            px, py = arr[:, 0], arr[:, 1]
        else:
            raise ValueError(
                f"dipoles shape {arr.shape} incompatible with n_src={n_src}"
            )
        return (
            np.ascontiguousarray(px.real, dtype=np.float64),
            np.ascontiguousarray(px.imag, dtype=np.float64),
            np.ascontiguousarray(py.real, dtype=np.float64),
            np.ascontiguousarray(py.imag, dtype=np.float64),
        )
    if dipstr is None and dipvec is None:
        return None
    if dipstr is None or dipvec is None:
        raise ValueError("Both 'dipstr' and 'dipvec' must be provided together.")
    ds = np.asarray(dipstr, dtype=np.complex128).ravel()
    if ds.shape[0] != n_src:
        raise ValueError(f"dipstr length {ds.shape[0]} != n_src={n_src}")
    vx, vy = _normalize_points_2d(dipvec, layout, "dipvec")
    if vx.shape[0] != n_src:
        raise ValueError(f"dipvec length {vx.shape[0]} != n_src={n_src}")
    px = ds * vx
    py = ds * vy
    return (
        np.ascontiguousarray(px.real, dtype=np.float64),
        np.ascontiguousarray(px.imag, dtype=np.float64),
        np.ascontiguousarray(py.real, dtype=np.float64),
        np.ascontiguousarray(py.imag, dtype=np.float64),
    )


def _auto_ncrit(n_total: int, tol: float, kd: float) -> int:
    """Choose a balanced leaf capacity ``ncrit`` for 2D wideband Helmholtz FMM."""
    if n_total <= 256:
        return max(16, n_total)
    # Tighter tolerances increase expansion order p, favouring larger leaves
    digits = max(3.0, -math.log10(max(tol, 1e-15)))
    base = round(24.0 + 4.5 * digits)
    if kd > 500.0:
        base = max(base, 64)
    return max(32, min(base, 128))


# ---------------------------------------------------------------------------
# 5. Pure-NumPy Fallback Tree & List Builder
# ---------------------------------------------------------------------------


def _build_tree_and_lists_numpy(
    sx: np.ndarray,
    sy: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    same_src_tgt: bool,
    root_cx: float,
    root_cy: float,
    root_side: float,
    ncrit: int,
    max_level: int,
) -> dict[str, Any]:
    """Pure-NumPy fallback builder for the adaptive quadtree and Lists 1--4."""
    n_src = sx.shape[0]
    n_tgt = tx.shape[0]
    src_perm = np.arange(n_src, dtype=np.int32)
    tgt_perm = src_perm.copy() if same_src_tgt else np.arange(n_tgt, dtype=np.int32)

    levels: list[int] = [0]
    ixs: list[int] = [0]
    iys: list[int] = [0]
    parents: list[int] = [-1]
    children: list[list[int]] = [[-1, -1, -1, -1]]
    src_starts: list[int] = [0]
    src_ends: list[int] = [n_src]
    tgt_starts: list[int] = [0]
    tgt_ends: list[int] = [n_tgt]
    is_leaves: list[int] = [1]
    cxs: list[float] = [root_cx]
    cys: list[float] = [root_cy]
    sides: list[float] = [root_side]
    colleagues: list[list[int]] = [[0]]

    lvl_start = [0]
    lvl_end = [1]
    actual_max_level = 0

    for lvl in range(max_level):
        b0, b1 = lvl_start[lvl], lvl_end[lvl]
        next_start = len(levels)
        for b in range(b0, b1):
            ns = src_ends[b] - src_starts[b]
            nt = tgt_ends[b] - tgt_starts[b]
            if ns <= ncrit and nt <= ncrit:
                is_leaves[b] = 1
                continue
            is_leaves[b] = 0
            cx, cy = cxs[b], cys[b]
            h_ch = 0.5 * sides[b]

            s_ids = src_perm[src_starts[b] : src_ends[b]]
            sq = ((sx[s_ids] >= cx).astype(np.int32)) | (
                ((sy[s_ids] >= cy).astype(np.int32)) << 1
            )
            s_order = np.argsort(sq, kind="stable")
            src_perm[src_starts[b] : src_ends[b]] = s_ids[s_order]
            scnt = np.bincount(sq, minlength=4)
            soff = src_starts[b] + np.concatenate(([0], np.cumsum(scnt)))

            if same_src_tgt:
                toff = soff
            else:
                t_ids = tgt_perm[tgt_starts[b] : tgt_ends[b]]
                tq = ((tx[t_ids] >= cx).astype(np.int32)) | (
                    ((ty[t_ids] >= cy).astype(np.int32)) << 1
                )
                t_order = np.argsort(tq, kind="stable")
                tgt_perm[tgt_starts[b] : tgt_ends[b]] = t_ids[t_order]
                tcnt = np.bincount(tq, minlength=4)
                toff = tgt_starts[b] + np.concatenate(([0], np.cumsum(tcnt)))

            for q in range(4):
                if soff[q] == soff[q + 1] and toff[q] == toff[q + 1]:
                    continue
                cid = len(levels)
                children[b][q] = cid
                levels.append(lvl + 1)
                ixs.append(2 * ixs[b] + (q & 1))
                iys.append(2 * iys[b] + ((q >> 1) & 1))
                parents.append(b)
                children.append([-1, -1, -1, -1])
                src_starts.append(int(soff[q]))
                src_ends.append(int(soff[q + 1]))
                tgt_starts.append(int(toff[q]))
                tgt_ends.append(int(toff[q + 1]))
                is_leaves.append(1)
                cxs.append(cx + (0.5 if (q & 1) else -0.5) * h_ch)
                cys.append(cy + (0.5 if ((q >> 1) & 1) else -0.5) * h_ch)
                sides.append(h_ch)
                colleagues.append([])

        if len(levels) == next_start:
            break
        actual_max_level = lvl + 1
        lvl_start.append(next_start)
        lvl_end.append(len(levels))

    if same_src_tgt:
        tgt_perm = src_perm.copy()

    for lvl in range(1, actual_max_level + 1):
        for b in range(lvl_start[lvl], lvl_end[lvl]):
            p = parents[b]
            bx, by = ixs[b], iys[b]
            cols: list[int] = []
            for pc in colleagues[p]:
                for cand in children[pc]:
                    if cand < 0:
                        continue
                    if abs(ixs[cand] - bx) <= 1 and abs(iys[cand] - by) <= 1:
                        cols.append(cand)
            colleagues[b] = cols

    def _adjacent(a: int, b: int) -> bool:
        la, lb = levels[a], levels[b]
        if la <= lb:
            sh = lb - la
            ax0, ax1 = ixs[a] << sh, (ixs[a] + 1) << sh
            ay0, ay1 = iys[a] << sh, (iys[a] + 1) << sh
            bx0, bx1, by0, by1 = ixs[b], ixs[b] + 1, iys[b], iys[b] + 1
        else:
            sh = la - lb
            ax0, ax1, ay0, ay1 = ixs[a], ixs[a] + 1, iys[a], iys[a] + 1
            bx0, bx1 = ixs[b] << sh, (ixs[b] + 1) << sh
            by0, by1 = iys[b] << sh, (iys[b] + 1) << sh
        return ax0 <= bx1 and bx0 <= ax1 and ay0 <= by1 and by0 <= ay1

    l1_t: list[int] = []
    l1_s: list[int] = []
    l2_t: list[int] = []
    l2_s: list[int] = []
    l3_t: list[int] = []
    l3_s: list[int] = []
    l4_t: list[int] = []
    l4_s: list[int] = []

    n_boxes = len(levels)
    for b in range(n_boxes):
        b_has_tgt = tgt_ends[b] > tgt_starts[b]
        b_has_src = src_ends[b] > src_starts[b]
        if b_has_tgt and levels[b] >= 2:
            p = parents[b]
            bx, by = ixs[b], iys[b]
            for pc in colleagues[p]:
                for cand in children[pc]:
                    if cand < 0 or src_ends[cand] <= src_starts[cand]:
                        continue
                    if abs(bx - ixs[cand]) > 1 or abs(by - iys[cand]) > 1:
                        l2_t.append(b)
                        l2_s.append(cand)
        if not is_leaves[b]:
            continue
        if b_has_tgt and b_has_src:
            l1_t.append(b)
            l1_s.append(b)
        for c in colleagues[b]:
            if c == b:
                continue
            if is_leaves[c]:
                if b_has_tgt and src_ends[c] > src_starts[c]:
                    l1_t.append(b)
                    l1_s.append(c)
            else:
                stack = [ch for ch in children[c] if ch >= 0]
                while stack:
                    d = stack.pop()
                    if not _adjacent(b, d):
                        if b_has_tgt and src_ends[d] > src_starts[d]:
                            l3_t.append(b)
                            l3_s.append(d)
                        if b_has_src and tgt_ends[d] > tgt_starts[d]:
                            l4_t.append(d)
                            l4_s.append(b)
                    elif is_leaves[d]:
                        if b_has_tgt and src_ends[d] > src_starts[d]:
                            l1_t.append(b)
                            l1_s.append(d)
                        if b_has_src and tgt_ends[d] > tgt_starts[d]:
                            l1_t.append(d)
                            l1_s.append(b)
                    else:
                        stack.extend(ch for ch in children[d] if ch >= 0)

    return {
        "n_boxes": n_boxes,
        "max_level": actual_max_level,
        "lvl_start": np.asarray(lvl_start, dtype=np.int32),
        "lvl_end": np.asarray(lvl_end, dtype=np.int32),
        "level": np.asarray(levels, dtype=np.int32),
        "ix": np.asarray(ixs, dtype=np.int32),
        "iy": np.asarray(iys, dtype=np.int32),
        "parent": np.asarray(parents, dtype=np.int32),
        "children": np.asarray(children, dtype=np.int32),
        "src_start": np.asarray(src_starts, dtype=np.int32),
        "src_end": np.asarray(src_ends, dtype=np.int32),
        "tgt_start": np.asarray(tgt_starts, dtype=np.int32),
        "tgt_end": np.asarray(tgt_ends, dtype=np.int32),
        "is_leaf": np.asarray(is_leaves, dtype=np.int32),
        "cx": np.asarray(cxs, dtype=np.float64),
        "cy": np.asarray(cys, dtype=np.float64),
        "side": np.asarray(sides, dtype=np.float64),
        "src_perm": src_perm,
        "tgt_perm": tgt_perm,
        "l1_t": np.asarray(l1_t, dtype=np.int32),
        "l1_s": np.asarray(l1_s, dtype=np.int32),
        "l2_t": np.asarray(l2_t, dtype=np.int32),
        "l2_s": np.asarray(l2_s, dtype=np.int32),
        "l3_t": np.asarray(l3_t, dtype=np.int32),
        "l3_s": np.asarray(l3_s, dtype=np.int32),
        "l4_t": np.asarray(l4_t, dtype=np.int32),
        "l4_s": np.asarray(l4_s, dtype=np.int32),
    }


def _ptr_f64(arr: np.ndarray) -> Any:
    """Return a typed ``double*`` pointer for a contiguous FP64 NumPy array."""
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ptr_i32(arr: np.ndarray) -> Any:
    """Return a typed ``int32_t*`` pointer for a contiguous int32 NumPy array."""
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


# ---------------------------------------------------------------------------
# 6. WidebandHelmholtz2DFMM Solver Class
# ---------------------------------------------------------------------------


class WidebandHelmholtz2DFMM:
    """Compiled C99+OpenMP wideband 2D Helmholtz FMM evaluator.

    Constructs the adaptive 2D quadtree, exact interaction lists (Lists 1--4),
    and per-level low-frequency Graf and high-frequency Rokhlin diagonal
    translation operators once at initialization so repeated calls to
    :meth:`evaluate` with different charge or dipole vectors reuse the entire
    precomputation.

    Parameters
    ----------
    sources:
        2D source coordinates of shape ``(2, n_src)`` or ``(n_src, 2)``.
    targets:
        Optional 2D target coordinates of shape ``(2, n_tgt)`` or
        ``(n_tgt, 2)``. When ``None``, potentials are evaluated at
        ``sources`` with self-interactions excluded.
    config:
        Solver configuration (:class:`WidebandHelmholtz2DConfig`).
    """

    def __init__(
        self,
        sources: np.ndarray,
        targets: np.ndarray | None = None,
        config: WidebandHelmholtz2DConfig | None = None,
    ) -> None:
        self._config = config if config is not None else WidebandHelmholtz2DConfig()
        self._eval_lock = threading.Lock()
        self._k = complex(self._config.k)
        self._alpha = (
            (0.25j) if self._config.normalization == "green" else (1.0 + 0.0j)
        )
        self._num_threads = (
            int(self._config.num_threads)
            if self._config.num_threads is not None
            else 0
        )

        sx, sy = _normalize_points_2d(sources, self._config.points_layout, "sources")
        self._n_src = int(sx.shape[0])
        if targets is None:
            self._same_src_tgt = True
            tx, ty = sx, sy
            self._n_tgt = self._n_src
        else:
            self._same_src_tgt = False
            tx, ty = _normalize_points_2d(
                targets, self._config.points_layout, "targets"
            )
            self._n_tgt = int(tx.shape[0])

        self._lib = _load_c_lib() if self._config.use_native_c else None
        self._backend = "c99_openmp" if self._lib is not None else "numpy"

        # Bounding square
        if self._n_src == 0 and self._n_tgt == 0:
            root_cx, root_cy, root_side = 0.0, 0.0, 1.0
        else:
            all_x = sx if self._same_src_tgt else np.concatenate([sx, tx])
            all_y = sy if self._same_src_tgt else np.concatenate([sy, ty])
            xmin, xmax = float(np.min(all_x)), float(np.max(all_x))
            ymin, ymax = float(np.min(all_y)), float(np.max(all_y))
            span = max(xmax - xmin, ymax - ymin)
            if span == 0.0:
                span = 1.0
            root_side = span * (1.0 + 1e-12)
            root_cx = 0.5 * (xmin + xmax)
            root_cy = 0.5 * (ymin + ymax)

        self._root_side = root_side
        kd = abs(self._k) * root_side
        self._ncrit = (
            int(self._config.ncrit)
            if self._config.ncrit is not None
            else _auto_ncrit(max(self._n_src, self._n_tgt), self._config.tol, kd)
        )

        # Stage 1: Build adaptive quadtree + Lists 1..4
        t0 = time.perf_counter()
        self._build_tree(sx, sy, tx, ty, root_cx, root_cy, root_side)
        self._tree_s = time.perf_counter() - t0

        # Stage 2: Build per-level low-freq Graf & high-freq Rokhlin operators
        t1 = time.perf_counter()
        self._build_level_operators()
        self._setup_s = time.perf_counter() - t1

    @property
    def config(self) -> WidebandHelmholtz2DConfig:
        """Return the active :class:`WidebandHelmholtz2DConfig`."""
        return self._config

    @property
    def backend(self) -> str:
        """Return the active execution backend (``'c99_openmp'`` or ``'numpy'``)."""
        return self._backend

    def _build_tree(
        self,
        sx: np.ndarray,
        sy: np.ndarray,
        tx: np.ndarray,
        ty: np.ndarray,
        root_cx: float,
        root_cy: float,
        root_side: float,
    ) -> None:
        """Build the adaptive quadtree, reorder points, and assemble Lists 1--4."""
        if self._lib is not None and (self._n_src > 0 or self._n_tgt > 0):
            lib = self._lib
            src_perm = np.empty(max(1, self._n_src), dtype=np.int32)
            tgt_perm = np.empty(max(1, self._n_tgt), dtype=np.int32)
            n_boxes_c = ctypes.c_int32(0)
            max_lvl_c = ctypes.c_int32(0)
            lvl_start = np.zeros(self._config.max_level + 2, dtype=np.int32)
            lvl_end = np.zeros(self._config.max_level + 2, dtype=np.int32)
            boxes_ptr = ctypes.c_void_p(0)

            rc = lib.build_quadtree_2d_c(
                self._n_src,
                _ptr_f64(sx),
                _ptr_f64(sy),
                self._n_tgt,
                _ptr_f64(tx),
                _ptr_f64(ty),
                1 if self._same_src_tgt else 0,
                root_cx,
                root_cy,
                root_side,
                self._ncrit,
                self._config.max_level,
                _ptr_i32(src_perm),
                _ptr_i32(tgt_perm),
                ctypes.byref(n_boxes_c),
                ctypes.byref(max_lvl_c),
                _ptr_i32(lvl_start),
                _ptr_i32(lvl_end),
                ctypes.byref(boxes_ptr),
            )
            if rc != 0:
                raise MemoryError("C99 quadtree allocation failed")
            try:
                n_boxes = int(n_boxes_c.value)
                max_lvl = int(max_lvl_c.value)
                level = np.empty(n_boxes, dtype=np.int32)
                ix = np.empty(n_boxes, dtype=np.int32)
                iy = np.empty(n_boxes, dtype=np.int32)
                parent = np.empty(n_boxes, dtype=np.int32)
                children = np.empty((n_boxes, 4), dtype=np.int32)
                src_start = np.empty(n_boxes, dtype=np.int32)
                src_end = np.empty(n_boxes, dtype=np.int32)
                tgt_start = np.empty(n_boxes, dtype=np.int32)
                tgt_end = np.empty(n_boxes, dtype=np.int32)
                is_leaf = np.empty(n_boxes, dtype=np.int32)
                cx = np.empty(n_boxes, dtype=np.float64)
                cy = np.empty(n_boxes, dtype=np.float64)
                side = np.empty(n_boxes, dtype=np.float64)

                lib.export_boxes_2d_c(
                    boxes_ptr,
                    n_boxes,
                    _ptr_i32(level),
                    _ptr_i32(ix),
                    _ptr_i32(iy),
                    _ptr_i32(parent),
                    _ptr_i32(children),
                    _ptr_i32(src_start),
                    _ptr_i32(src_end),
                    _ptr_i32(tgt_start),
                    _ptr_i32(tgt_end),
                    _ptr_i32(is_leaf),
                    _ptr_f64(cx),
                    _ptr_f64(cy),
                    _ptr_f64(side),
                )

                lists_ptr = lib.build_lists_2d_c(boxes_ptr, n_boxes)
                if not lists_ptr:
                    raise MemoryError("C99 interaction-list allocation failed")
                try:
                    n1 = ctypes.c_int32(0)
                    n2 = ctypes.c_int32(0)
                    n3 = ctypes.c_int32(0)
                    n4 = ctypes.c_int32(0)
                    lib.get_list_counts_2d_c(
                        lists_ptr,
                        ctypes.byref(n1),
                        ctypes.byref(n2),
                        ctypes.byref(n3),
                        ctypes.byref(n4),
                    )
                    l1_t = np.empty(max(1, n1.value), dtype=np.int32)
                    l1_s = np.empty(max(1, n1.value), dtype=np.int32)
                    l2_t = np.empty(max(1, n2.value), dtype=np.int32)
                    l2_s = np.empty(max(1, n2.value), dtype=np.int32)
                    l3_t = np.empty(max(1, n3.value), dtype=np.int32)
                    l3_s = np.empty(max(1, n3.value), dtype=np.int32)
                    l4_t = np.empty(max(1, n4.value), dtype=np.int32)
                    l4_s = np.empty(max(1, n4.value), dtype=np.int32)
                    lib.export_lists_2d_c(
                        lists_ptr,
                        _ptr_i32(l1_t),
                        _ptr_i32(l1_s),
                        _ptr_i32(l2_t),
                        _ptr_i32(l2_s),
                        _ptr_i32(l3_t),
                        _ptr_i32(l3_s),
                        _ptr_i32(l4_t),
                        _ptr_i32(l4_s),
                    )
                    l1_t, l1_s = l1_t[: n1.value], l1_s[: n1.value]
                    l2_t, l2_s = l2_t[: n2.value], l2_s[: n2.value]
                    l3_t, l3_s = l3_t[: n3.value], l3_s[: n3.value]
                    l4_t, l4_s = l4_t[: n4.value], l4_s[: n4.value]
                finally:
                    lib.free_lists_2d_c(lists_ptr)
            finally:
                lib.free_boxes_2d_c(boxes_ptr)

            src_perm = src_perm[: self._n_src]
            tgt_perm = tgt_perm[: self._n_tgt]
            lvl_start = lvl_start[: max_lvl + 1]
            lvl_end = lvl_end[: max_lvl + 1]
        else:
            td = _build_tree_and_lists_numpy(
                sx,
                sy,
                tx,
                ty,
                self._same_src_tgt,
                root_cx,
                root_cy,
                root_side,
                self._ncrit,
                self._config.max_level,
            )
            n_boxes = td["n_boxes"]
            max_lvl = td["max_level"]
            lvl_start = td["lvl_start"]
            lvl_end = td["lvl_end"]
            level = td["level"]
            ix = td["ix"]
            iy = td["iy"]
            parent = td["parent"]
            children = td["children"]
            src_start = td["src_start"]
            src_end = td["src_end"]
            tgt_start = td["tgt_start"]
            tgt_end = td["tgt_end"]
            is_leaf = td["is_leaf"]
            cx = td["cx"]
            cy = td["cy"]
            side = td["side"]
            src_perm = td["src_perm"]
            tgt_perm = td["tgt_perm"]
            l1_t, l1_s = td["l1_t"], td["l1_s"]
            l2_t, l2_s = td["l2_t"], td["l2_s"]
            l3_t, l3_s = td["l3_t"], td["l3_s"]
            l4_t, l4_s = td["l4_t"], td["l4_s"]

        self._n_boxes = n_boxes
        self._max_level = max_lvl
        self._lvl_start = lvl_start
        self._lvl_end = lvl_end
        self._level = level
        self._ix = ix
        self._iy = iy
        self._parent = parent
        self._children = children
        self._src_start = src_start
        self._src_end = src_end
        self._tgt_start = tgt_start
        self._tgt_end = tgt_end
        self._is_leaf = is_leaf
        self._cx = cx
        self._cy = cy
        self._side = side
        self._src_perm = src_perm
        self._tgt_perm = tgt_perm
        self._n_leaves = int(np.sum(is_leaf))

        # Reorder coordinates into contiguous per-box slices
        self._sx_ord = np.ascontiguousarray(sx[src_perm], dtype=np.float64)
        self._sy_ord = np.ascontiguousarray(sy[src_perm], dtype=np.float64)
        if self._same_src_tgt:
            self._tx_ord = self._sx_ord
            self._ty_ord = self._sy_ord
        else:
            self._tx_ord = np.ascontiguousarray(tx[tgt_perm], dtype=np.float64)
            self._ty_ord = np.ascontiguousarray(ty[tgt_perm], dtype=np.float64)

        # Build target-leaf CSR for List 1 (P2P)
        tgt_leaves = np.flatnonzero((is_leaf == 1) & (tgt_end > tgt_start)).astype(
            np.int32
        )
        self._tgt_leaf_ids = np.ascontiguousarray(tgt_leaves, dtype=np.int32)
        if l1_t.size > 0 and tgt_leaves.size > 0:
            box_to_li = np.full(n_boxes, -1, dtype=np.int32)
            box_to_li[tgt_leaves] = np.arange(tgt_leaves.size, dtype=np.int32)
            li_idx = box_to_li[l1_t]
            order = np.argsort(li_idx, kind="stable")
            li_sorted = li_idx[order]
            self._l1_src_boxes = np.ascontiguousarray(l1_s[order], dtype=np.int32)
            cnts = np.bincount(li_sorted, minlength=tgt_leaves.size)
            self._l1_ptr = np.ascontiguousarray(
                np.concatenate(([0], np.cumsum(cnts, dtype=np.int32))),
                dtype=np.int32,
            )
        else:
            self._l1_src_boxes = np.empty(0, dtype=np.int32)
            self._l1_ptr = np.zeros(tgt_leaves.size + 1, dtype=np.int32)

        # Build per-level List-2 CSR (with canonical 0..39 offset IDs)
        self._l2_by_level: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        if l2_t.size > 0:
            l2_lvls = level[l2_t]
            dx_all = ix[l2_t] - ix[l2_s]
            dy_all = iy[l2_t] - iy[l2_s]
            # Vectorized canonical offset ID: raw = (dy+3)*7 + (dx+3)
            raw = (dy_all + 3) * 7 + (dx_all + 3)
            skip = np.where(
                raw > 32, 9, np.where(raw > 25, 6, np.where(raw > 18, 3, 0))
            )
            off_all = (raw - skip).astype(np.int32)

            for ell in range(2, max_lvl + 1):
                mask = l2_lvls == ell
                n_lvl = int(lvl_end[ell] - lvl_start[ell])
                if not np.any(mask):
                    self._l2_by_level[ell] = (
                        np.zeros(n_lvl + 1, dtype=np.int32),
                        np.empty(0, dtype=np.int32),
                        np.empty(0, dtype=np.int32),
                    )
                    continue
                b0 = int(lvl_start[ell])
                tl = l2_t[mask] - b0
                sl = l2_s[mask] - b0
                oids = off_all[mask]
                order = np.argsort(tl, kind="stable")
                tl_s = tl[order]
                cnts = np.bincount(tl_s, minlength=n_lvl)
                ptr = np.ascontiguousarray(
                    np.concatenate(([0], np.cumsum(cnts, dtype=np.int32))),
                    dtype=np.int32,
                )
                self._l2_by_level[ell] = (
                    ptr,
                    np.ascontiguousarray(sl[order], dtype=np.int32),
                    np.ascontiguousarray(oids[order], dtype=np.int32),
                )

        # Per-source-level grouped List-3 CSR (M2P: finer src -> coarser leaf)
        self._l3_by_src_level: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        if l3_s.size > 0:
            l3_src_lvls = level[l3_s]
            for ell in range(2, max_lvl + 1):
                mask = l3_src_lvls == ell
                if not np.any(mask):
                    continue
                b0 = int(lvl_start[ell])
                tb = l3_t[mask]
                sl = l3_s[mask] - b0
                # Group by unique tgt_leaf box so OpenMP has zero race conditions
                uniq_tb, inv = np.unique(tb, return_inverse=True)
                order = np.argsort(inv, kind="stable")
                cnts = np.bincount(inv[order], minlength=uniq_tb.size)
                ptr = np.ascontiguousarray(
                    np.concatenate(([0], np.cumsum(cnts, dtype=np.int32))),
                    dtype=np.int32,
                )
                self._l3_by_src_level[ell] = (
                    np.ascontiguousarray(tgt_start[uniq_tb], dtype=np.int32),
                    np.ascontiguousarray(tgt_end[uniq_tb], dtype=np.int32),
                    ptr,
                    np.ascontiguousarray(sl[order], dtype=np.int32),
                )

        # Per-target-level grouped List-4 CSR (P2L: coarser leaf -> finer tgt)
        self._l4_by_tgt_level: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        if l4_t.size > 0:
            l4_tgt_lvls = level[l4_t]
            for ell in range(2, max_lvl + 1):
                mask = l4_tgt_lvls == ell
                if not np.any(mask):
                    continue
                b0 = int(lvl_start[ell])
                tl = l4_t[mask] - b0
                sb = l4_s[mask]
                uniq_tl, inv = np.unique(tl, return_inverse=True)
                order = np.argsort(inv, kind="stable")
                cnts = np.bincount(inv[order], minlength=uniq_tl.size)
                ptr = np.ascontiguousarray(
                    np.concatenate(([0], np.cumsum(cnts, dtype=np.int32))),
                    dtype=np.int32,
                )
                sb_ord = sb[order]
                self._l4_by_tgt_level[ell] = (
                    np.ascontiguousarray(uniq_tl, dtype=np.int32),
                    ptr,
                    np.ascontiguousarray(src_start[sb_ord], dtype=np.int32),
                    np.ascontiguousarray(src_end[sb_ord], dtype=np.int32),
                )

        # Per-level parent/child local index tables & leaf lists
        self._level_leaves_src: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        self._level_leaves_tgt: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        self._parent_children_loc: dict[int, np.ndarray] = {}
        self._child_parent_loc: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._level_has_src: dict[int, np.ndarray] = {}

        for ell in range(2, max_lvl + 1):
            b0, b1 = int(lvl_start[ell]), int(lvl_end[ell])
            boxes_ell = np.arange(b0, b1, dtype=np.int32)
            self._level_has_src[ell] = np.ascontiguousarray(
                (src_end[boxes_ell] > src_start[boxes_ell]).astype(np.int32),
                dtype=np.int32,
            )
            ls_mask = (is_leaf[boxes_ell] == 1) & (
                src_end[boxes_ell] > src_start[boxes_ell]
            )
            ls_loc = np.flatnonzero(ls_mask).astype(np.int32)
            ls_glb = boxes_ell[ls_loc]
            self._level_leaves_src[ell] = (
                np.ascontiguousarray(ls_loc, dtype=np.int32),
                np.ascontiguousarray(src_start[ls_glb], dtype=np.int32),
                np.ascontiguousarray(src_end[ls_glb], dtype=np.int32),
                np.ascontiguousarray(cx[ls_glb], dtype=np.float64),
                np.ascontiguousarray(cy[ls_glb], dtype=np.float64),
            )
            lt_mask = (is_leaf[boxes_ell] == 1) & (
                tgt_end[boxes_ell] > tgt_start[boxes_ell]
            )
            lt_loc = np.flatnonzero(lt_mask).astype(np.int32)
            lt_glb = boxes_ell[lt_loc]
            self._level_leaves_tgt[ell] = (
                np.ascontiguousarray(lt_loc, dtype=np.int32),
                np.ascontiguousarray(tgt_start[lt_glb], dtype=np.int32),
                np.ascontiguousarray(tgt_end[lt_glb], dtype=np.int32),
                np.ascontiguousarray(cx[lt_glb], dtype=np.float64),
                np.ascontiguousarray(cy[lt_glb], dtype=np.float64),
            )

        for ell in range(2, max_lvl):
            p0, p1 = int(lvl_start[ell]), int(lvl_end[ell])
            c0, c1 = int(lvl_start[ell + 1]), int(lvl_end[ell + 1])
            ch = children[p0:p1].copy()
            ch_loc = np.where(ch >= 0, ch - c0, -1).astype(np.int32)
            self._parent_children_loc[ell] = np.ascontiguousarray(
                ch_loc, dtype=np.int32
            )

            c_boxes = np.arange(c0, c1, dtype=np.int32)
            par_loc = np.ascontiguousarray(
                (parent[c_boxes] - p0).astype(np.int32), dtype=np.int32
            )
            # Determine child quadrant from (ix % 2) | ((iy % 2) << 1)
            quad = np.ascontiguousarray(
                ((ix[c_boxes] & 1) | ((iy[c_boxes] & 1) << 1)).astype(np.int32),
                dtype=np.int32,
            )
            self._child_parent_loc[ell + 1] = (par_loc, quad)

    def _build_level_operators(self) -> None:
        """Precompute low-frequency Graf and high-frequency Rokhlin tables."""
        self._level_ops: dict[int, _LevelOps] = {}
        if self._max_level < 2:
            return

        k = self._k
        tol = self._config.tol
        kabs = abs(k)

        # First pass: select (p, rscale, is_high, l_rok, p_sig) per level
        for ell in range(2, self._max_level + 1):
            h = self._root_side / float(1 << ell)
            p = _select_multipole_order(k, h, tol)
            is_high, l_rok, p_sig = _select_rokhlin_params(
                k, h, tol, p, self._config.crossover_kh
            )
            rscale = 1.0 if is_high else min(1.0, 0.5 * kabs * h)
            if rscale <= 0.0:
                rscale = 1.0
            self._level_ops[ell] = _LevelOps(
                level=ell,
                h=h,
                p=p,
                rscale=rscale,
                is_high=is_high,
                L_rokhlin=l_rok,
                P_sig=p_sig,
            )

        # Build M2L operators at each level ell >= 2
        for ell in range(2, self._max_level + 1):
            op = self._level_ops[ell]
            h = op.h
            p = op.p
            if op.is_high:
                # 7 canonical D4-orbit Rokhlin diagonal tables of length p_sig
                # (5.71x smaller & faster than 40 explicit offsets; build only
                # orbits active in this level's List 2).
                l_rok = op.L_rokhlin
                p_sig = op.P_sig
                l2_entry = self._l2_by_level.get(ell)
                if l2_entry is None or l2_entry[2].size == 0:
                    continue
                active_orbit = np.zeros(7, dtype=np.int32)
                active_orbit[_L2_OFF_BASE[l2_entry[2]]] = 1

                if self._lib is not None:
                    t7_r = np.zeros((7, p_sig), dtype=np.float64)
                    t7_i = np.zeros((7, p_sig), dtype=np.float64)
                    rc = self._lib.build_rokhlin_tables_7_c(
                        l_rok,
                        p_sig,
                        h,
                        k.real,
                        k.imag,
                        _ptr_i32(active_orbit),
                        self._num_threads,
                        _ptr_f64(t7_r),
                        _ptr_f64(t7_i),
                    )
                    if rc != 0:
                        raise MemoryError("C99 Rokhlin table build failed")
                    op.T_high_r = t7_r
                    op.T_high_i = t7_i
                else:
                    t7 = np.zeros((7, p_sig), dtype=np.complex128)
                    qs = np.arange(-l_rok, l_rok + 1, dtype=np.int32)
                    iq = np.array([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex128)[
                        qs & 3
                    ]
                    q_bins = np.where(qs >= 0, qs, p_sig + qs)
                    signs = np.where((np.arange(1, l_rok + 1) & 1) == 1, -1.0, 1.0)
                    for o_id, (dx, dy) in enumerate(_CANONICAL_L2_BASE7):
                        if not active_orbit[o_id]:
                            continue
                        d_len = h * math.hypot(float(dx), float(dy))
                        h_pos = _scaled_hankel_seq(l_rok, k * d_len, 1.0)
                        h_full = np.empty(2 * l_rok + 1, dtype=np.complex128)
                        h_full[l_rok:] = h_pos
                        h_full[:l_rok] = (signs * h_pos[1:])[::-1]
                        phi0 = math.atan2(float(dy), float(dx))
                        t_hat = np.zeros(p_sig, dtype=np.complex128)
                        t_hat[q_bins] = iq * h_full * np.exp(-1j * qs * phi0)
                        t7[o_id] = np.fft.ifft(t_hat) * float(p_sig)
                    op.T_high_r = np.ascontiguousarray(t7.real, dtype=np.float64)
                    op.T_high_i = np.ascontiguousarray(t7.imag, dtype=np.float64)
            else:
                # 40 canonical low-frequency Graf M2L matrices (40, 2p+1, 2p+1)
                nterms = 2 * p + 1
                rs = op.rscale
                ns = np.arange(-p, p + 1, dtype=np.int32)
                abs_n = np.abs(ns)
                diff = ns[None, :] - ns[:, None]
                extra_exp = abs_n[:, None] + abs_n[None, :] - np.abs(diff)
                rs_pows = rs ** np.arange(0, 2 * p + 1, dtype=np.float64)
                rs_mat = rs_pows[extra_exp]

                dist_cache_low: dict[int, np.ndarray] = {}
                m2l_mats = np.zeros((40, nterms, nterms), dtype=np.complex128)
                qs = np.arange(-2 * p, 2 * p + 1, dtype=np.int32)
                diff_idx = diff + 2 * p

                for oid in range(40):
                    dx = int(_CANONICAL_L2_OFFSETS[oid, 0])
                    dy = int(_CANONICAL_L2_OFFSETS[oid, 1])
                    r2_int = dx * dx + dy * dy
                    if r2_int not in dist_cache_low:
                        d_len = h * math.sqrt(float(r2_int))
                        w_pos = _scaled_hankel_seq(2 * p, k * d_len, rs)
                        w_full = np.empty(4 * p + 1, dtype=np.complex128)
                        w_full[2 * p :] = w_pos
                        signs = np.where(
                            (np.arange(1, 2 * p + 1) & 1) == 1, -1.0, 1.0
                        )
                        w_full[: 2 * p] = (signs * w_pos[1:])[::-1]
                        dist_cache_low[r2_int] = w_full
                    w_full = dist_cache_low[r2_int]
                    phi_d = math.atan2(float(dy), float(dx))
                    h_ang = w_full * np.exp(1j * qs * phi_d)
                    m2l_mats[oid] = rs_mat * h_ang[diff_idx]

                op.m2l_low_r = np.ascontiguousarray(m2l_mats.real, dtype=np.float64)
                op.m2l_low_i = np.ascontiguousarray(m2l_mats.imag, dtype=np.float64)

        # Build M2M / L2L shift operators between parent ell and child ell+1
        for ell in range(2, self._max_level):
            op_p = self._level_ops[ell]
            op_c = self._level_ops[ell + 1]
            hp = op_p.h
            d_vecs = [
                (-0.25 * hp, -0.25 * hp),
                (+0.25 * hp, -0.25 * hp),
                (-0.25 * hp, +0.25 * hp),
                (+0.25 * hp, +0.25 * hp),
            ]
            if op_p.is_high:
                p_sig_p = op_p.P_sig
                if self._lib is not None:
                    up_r = np.empty((4, p_sig_p), dtype=np.float64)
                    up_i = np.empty((4, p_sig_p), dtype=np.float64)
                    dn_r = np.empty((4, p_sig_p), dtype=np.float64)
                    dn_i = np.empty((4, p_sig_p), dtype=np.float64)
                    self._lib.build_rokhlin_shifts_c(
                        p_sig_p,
                        hp,
                        k.real,
                        k.imag,
                        self._num_threads,
                        _ptr_f64(up_r),
                        _ptr_f64(up_i),
                        _ptr_f64(dn_r),
                        _ptr_f64(dn_i),
                    )
                    op_p.shift_up_r = up_r
                    op_p.shift_up_i = up_i
                    op_p.shift_dn_r = dn_r
                    op_p.shift_dn_i = dn_i
                else:
                    theta = (2.0 * math.pi / float(p_sig_p)) * np.arange(
                        p_sig_p, dtype=np.float64
                    )
                    cs, sn = np.cos(theta), np.sin(theta)
                    sh_up = np.empty((4, p_sig_p), dtype=np.complex128)
                    sh_dn = np.empty((4, p_sig_p), dtype=np.complex128)
                    for q, (dx, dy) in enumerate(d_vecs):
                        phase = k * (dx * cs + dy * sn)
                        sh_up[q] = np.exp(-1j * phase)
                        sh_dn[q] = np.exp(+1j * phase)
                    op_p.shift_up_r = np.ascontiguousarray(
                        sh_up.real, dtype=np.float64
                    )
                    op_p.shift_up_i = np.ascontiguousarray(
                        sh_up.imag, dtype=np.float64
                    )
                    op_p.shift_dn_r = np.ascontiguousarray(
                        sh_dn.real, dtype=np.float64
                    )
                    op_p.shift_dn_i = np.ascontiguousarray(
                        sh_dn.imag, dtype=np.float64
                    )
            else:
                # Low-to-low Graf M2M and L2L matrices
                p_p, p_c = op_p.p, op_c.p
                rs_p, rs_c = op_p.rscale, op_c.rscale
                d_len = 0.25 * math.sqrt(2.0) * hp
                q_max = p_p + p_c
                j_pos = _scaled_bessel_seq(q_max, k * d_len, rs_p)
                j_full = np.empty(2 * q_max + 1, dtype=np.complex128)
                j_full[q_max:] = j_pos
                signs = np.where((np.arange(1, q_max + 1) & 1) == 1, -1.0, 1.0)
                j_full[:q_max] = (signs * j_pos[1:])[::-1]

                ns_p = np.arange(-p_p, p_p + 1, dtype=np.int32)
                ns_c = np.arange(-p_c, p_c + 1, dtype=np.int32)
                rho = rs_c / rs_p

                # M2M: rho^|m| * rs_p^(|m|+|n-m|-|n|) * j_scaled * e^{-i(n-m)phi}
                diff_m2m = ns_p[:, None] - ns_c[None, :]
                exp_m2m = (
                    np.abs(ns_c)[None, :] + np.abs(diff_m2m) - np.abs(ns_p)[:, None]
                )
                scale_m2m = (rho ** np.abs(ns_c)[None, :]) * (rs_p**exp_m2m)

                # L2L: rho^|n| * rs_p^(|n|+|m-n|-|m|) * j_scaled * e^{+i(m-n)phi}
                diff_l2l = ns_p[None, :] - ns_c[:, None]
                exp_l2l = (
                    np.abs(ns_c)[:, None] + np.abs(diff_l2l) - np.abs(ns_p)[None, :]
                )
                scale_l2l = (rho ** np.abs(ns_c)[:, None]) * (rs_p**exp_l2l)

                m2m_mats = np.empty(
                    (4, 2 * p_p + 1, 2 * p_c + 1), dtype=np.complex128
                )
                l2l_mats = np.empty(
                    (4, 2 * p_c + 1, 2 * p_p + 1), dtype=np.complex128
                )
                qs_all = np.arange(-q_max, q_max + 1, dtype=np.int32)
                idx_m2m = diff_m2m + q_max
                idx_l2l = diff_l2l + q_max

                for q, (dx, dy) in enumerate(d_vecs):
                    phi_d = math.atan2(dy, dx)
                    j_neg = j_full * np.exp(-1j * qs_all * phi_d)
                    j_pos_ang = j_full * np.exp(+1j * qs_all * phi_d)
                    m2m_mats[q] = scale_m2m * j_neg[idx_m2m]
                    l2l_mats[q] = scale_l2l * j_pos_ang[idx_l2l]

                op_p.m2m_low_r = np.ascontiguousarray(
                    m2m_mats.real, dtype=np.float64
                )
                op_p.m2m_low_i = np.ascontiguousarray(
                    m2m_mats.imag, dtype=np.float64
                )
                op_p.l2l_low_r = np.ascontiguousarray(
                    l2l_mats.real, dtype=np.float64
                )
                op_p.l2l_low_i = np.ascontiguousarray(
                    l2l_mats.imag, dtype=np.float64
                )

    # -----------------------------------------------------------------------
    # Pure-NumPy Fallback Stage Helpers
    # -----------------------------------------------------------------------

    def _p2p_list1_numpy(
        self,
        has_chg: bool,
        chg: np.ndarray | None,
        has_dip: bool,
        px: np.ndarray | None,
        py: np.ndarray | None,
        pg: int,
        pot: np.ndarray,
        gx: np.ndarray | None,
        gy: np.ndarray | None,
    ) -> None:
        """Evaluate List-1 near-field P2P in pure NumPy/SciPy."""
        k = self._k
        for li, tb in enumerate(self._tgt_leaf_ids):
            ts, te = int(self._tgt_start[tb]), int(self._tgt_end[tb])
            p0, p1 = int(self._l1_ptr[li]), int(self._l1_ptr[li + 1])
            if ts >= te or p0 >= p1:
                continue
            tx_b = self._tx_ord[ts:te, None]
            ty_b = self._ty_ord[ts:te, None]
            for e in range(p0, p1):
                sb = int(self._l1_src_boxes[e])
                ss, se = int(self._src_start[sb]), int(self._src_end[sb])
                if ss >= se:
                    continue
                dx = tx_b - self._sx_ord[None, ss:se]
                dy = ty_b - self._sy_ord[None, ss:se]
                r = np.hypot(dx, dy)
                mask = r > 0.0
                if self._same_src_tgt and sb == int(tb):
                    np.fill_diagonal(mask, False)
                safe_r = np.where(mask, r, 1.0)
                z = k * safe_r
                h0 = np.where(mask, hankel1(0, z), 0.0)
                need_h1 = has_dip or (pg == 2)
                h1 = np.where(mask, hankel1(1, z), 0.0) if need_h1 else None
                inv_r = np.where(mask, 1.0 / safe_r, 0.0)
                rx = dx * inv_r
                ry = dy * inv_r

                if has_chg and chg is not None:
                    c_s = chg[None, ss:se]
                    pot[ts:te] += np.sum(h0 * c_s, axis=1)
                    if (
                        pg == 2
                        and gx is not None
                        and gy is not None
                        and h1 is not None
                    ):
                        f = (-k * h1) * c_s
                        gx[ts:te] += np.sum(f * rx, axis=1)
                        gy[ts:te] += np.sum(f * ry, axis=1)
                if has_dip and px is not None and py is not None and h1 is not None:
                    px_s = px[None, ss:se]
                    py_s = py[None, ss:se]
                    rdp = rx * px_s + ry * py_s
                    kh1 = k * h1
                    pot[ts:te] += np.sum(kh1 * rdp, axis=1)
                    if pg == 2 and gx is not None and gy is not None:
                        a = kh1 * inv_r
                        b = (k * k * h0 - 2.0 * a) * rdp
                        gx[ts:te] += np.sum(a * px_s + b * rx, axis=1)
                        gy[ts:te] += np.sum(a * py_s + b * ry, axis=1)

    def _p2m_level_numpy(
        self,
        ell: int,
        op: _LevelOps,
        has_chg: bool,
        chg: np.ndarray | None,
        has_dip: bool,
        px: np.ndarray | None,
        py: np.ndarray | None,
        m_buf: np.ndarray,
    ) -> None:
        """Pure-NumPy leaf P2M for one level."""
        ls_loc, s_starts, s_ends, bcx, bcy = self._level_leaves_src[ell]
        if ls_loc.size == 0:
            return
        k = self._k
        p = op.p
        p1 = p + 1
        rs = op.rscale
        ns = np.arange(-p, p + 1, dtype=np.int32)
        rs_inv = 1.0 / rs
        scale_m = np.where(ns > 0, rs_inv, rs)
        scale_p = np.where(ns < 0, rs_inv, rs)
        signs = np.where((np.arange(1, p1 + 1) & 1) == 1, -1.0, 1.0)

        for idx_l in range(ls_loc.size):
            b_loc = int(ls_loc[idx_l])
            ss, se = int(s_starts[idx_l]), int(s_ends[idx_l])
            dx = self._sx_ord[ss:se] - bcx[idx_l]
            dy = self._sy_ord[ss:se] - bcy[idx_l]
            r = np.hypot(dx, dy)
            theta = np.arctan2(dy, dx)
            for j_rel in range(se - ss):
                j = ss + j_rel
                j_pos = _scaled_bessel_seq(p1, k * float(r[j_rel]), rs)
                em = np.exp(
                    -1j * np.arange(p1 + 1, dtype=np.float64) * float(theta[j_rel])
                )
                psi = np.empty(2 * p1 + 1, dtype=np.complex128)
                psi[p1:] = j_pos * em
                psi[:p1] = (signs * j_pos[1:] * np.conj(em[1:]))[::-1]
                if has_chg and chg is not None:
                    m_buf[b_loc] += chg[j] * psi[1 : 2 * p + 2]
                if has_dip and px is not None and py is not None:
                    dm = 0.5 * k * (px[j] - 1j * py[j])
                    dp = 0.5 * k * (px[j] + 1j * py[j])
                    m_buf[b_loc] += dm * (psi[0 : 2 * p + 1] * scale_m) - dp * (
                        psi[2 : 2 * p + 3] * scale_p
                    )

    def _l2p_level_numpy(
        self,
        ell: int,
        op: _LevelOps,
        l_buf: np.ndarray,
        pg: int,
        pot: np.ndarray,
        gx: np.ndarray | None,
        gy: np.ndarray | None,
    ) -> None:
        """Pure-NumPy leaf L2P for one level."""
        lt_loc, t_starts, t_ends, bcx, bcy = self._level_leaves_tgt[ell]
        if lt_loc.size == 0:
            return
        k = self._k
        p = op.p
        p1 = p + 1 if pg == 2 else p
        rs = op.rscale
        ns = np.arange(-p, p + 1, dtype=np.int32)
        rs_inv = 1.0 / rs
        sm = np.where(ns > 0, rs_inv, rs)
        sp = np.where(ns < 0, rs_inv, rs)
        signs = np.where((np.arange(1, p1 + 1) & 1) == 1, -1.0, 1.0)

        for idx_l in range(lt_loc.size):
            b_loc = int(lt_loc[idx_l])
            ts, te = int(t_starts[idx_l]), int(t_ends[idx_l])
            lb = l_buf[b_loc]
            dx = self._tx_ord[ts:te] - bcx[idx_l]
            dy = self._ty_ord[ts:te] - bcy[idx_l]
            r = np.hypot(dx, dy)
            theta = np.arctan2(dy, dx)
            for i_rel in range(te - ts):
                i = ts + i_rel
                j_pos = _scaled_bessel_seq(p1, k * float(r[i_rel]), rs)
                ep = np.exp(
                    +1j * np.arange(p1 + 1, dtype=np.float64) * float(theta[i_rel])
                )
                phi = np.empty(2 * p1 + 1, dtype=np.complex128)
                phi[p1:] = j_pos * ep
                phi[:p1] = (signs * j_pos[1:] * np.conj(ep[1:]))[::-1]
                off = 1 if pg == 2 else 0
                pot[i] += np.dot(lb, phi[off : off + 2 * p + 1])
                if pg == 2 and gx is not None and gy is not None:
                    pm = phi[0 : 2 * p + 1] * sm
                    pp = phi[2 : 2 * p + 3] * sp
                    gx[i] += 0.5 * k * np.dot(lb, pm - pp)
                    gy[i] += 0.5j * k * np.dot(lb, pm + pp)

    def _list3_m2p_level_numpy(
        self,
        ell: int,
        op: _LevelOps,
        m_buf: np.ndarray,
        pg: int,
        pot: np.ndarray,
        gx: np.ndarray | None,
        gy: np.ndarray | None,
    ) -> None:
        """Pure-NumPy List-3 M2P for source boxes at level ``ell``."""
        if ell not in self._l3_by_src_level:
            return
        g_ts, g_te, g_ptr, pair_sl = self._l3_by_src_level[ell]
        b0 = int(self._lvl_start[ell])
        scx = self._cx[b0 : int(self._lvl_end[ell])]
        scy = self._cy[b0 : int(self._lvl_end[ell])]
        k = self._k
        p = op.p
        p1 = p + 1 if pg == 2 else p
        rs = op.rscale
        ns = np.arange(-p, p + 1, dtype=np.int32)
        rs_inv = 1.0 / rs
        sm = np.where(ns > 0, rs, rs_inv)
        sp = np.where(ns < 0, rs, rs_inv)
        signs = np.where((np.arange(1, p1 + 1) & 1) == 1, -1.0, 1.0)

        for gi in range(g_ts.size):
            ts, te = int(g_ts[gi]), int(g_te[gi])
            e0, e1 = int(g_ptr[gi]), int(g_ptr[gi + 1])
            for e in range(e0, e1):
                sl = int(pair_sl[e])
                mb = m_buf[sl]
                dx = self._tx_ord[ts:te] - scx[sl]
                dy = self._ty_ord[ts:te] - scy[sl]
                r = np.hypot(dx, dy)
                theta = np.arctan2(dy, dx)
                for i_rel in range(te - ts):
                    i = ts + i_rel
                    rv = float(r[i_rel])
                    if rv == 0.0:
                        continue
                    w_pos = _scaled_hankel_seq(p1, k * rv, rs)
                    ep = np.exp(
                        +1j
                        * np.arange(p1 + 1, dtype=np.float64)
                        * float(theta[i_rel])
                    )
                    chi = np.empty(2 * p1 + 1, dtype=np.complex128)
                    chi[p1:] = w_pos * ep
                    chi[:p1] = (signs * w_pos[1:] * np.conj(ep[1:]))[::-1]
                    off = 1 if pg == 2 else 0
                    pot[i] += np.dot(mb, chi[off : off + 2 * p + 1])
                    if pg == 2 and gx is not None and gy is not None:
                        cm = chi[0 : 2 * p + 1] * sm
                        cp = chi[2 : 2 * p + 3] * sp
                        gx[i] += 0.5 * k * np.dot(mb, cm - cp)
                        gy[i] += 0.5j * k * np.dot(mb, cm + cp)

    def _list4_p2l_level_numpy(
        self,
        ell: int,
        op: _LevelOps,
        has_chg: bool,
        chg: np.ndarray | None,
        has_dip: bool,
        px: np.ndarray | None,
        py: np.ndarray | None,
        l_buf: np.ndarray,
    ) -> None:
        """Pure-NumPy List-4 P2L for target boxes at level ``ell``."""
        if ell not in self._l4_by_tgt_level:
            return
        g_tl, g_ptr, p_ss, p_se = self._l4_by_tgt_level[ell]
        b0 = int(self._lvl_start[ell])
        tcx = self._cx[b0 : int(self._lvl_end[ell])]
        tcy = self._cy[b0 : int(self._lvl_end[ell])]
        k = self._k
        p = op.p
        p1 = p + 1 if has_dip else p
        rs = op.rscale
        ns = np.arange(-p, p + 1, dtype=np.int32)
        rs_inv = 1.0 / rs
        s1 = np.where(ns > 0, rs, rs_inv)
        s2 = np.where(ns < 0, rs, rs_inv)
        signs = np.where((np.arange(1, p1 + 1) & 1) == 1, -1.0, 1.0)
        idx_neg_n = p1 - ns

        for gi in range(g_tl.size):
            tl = int(g_tl[gi])
            e0, e1 = int(g_ptr[gi]), int(g_ptr[gi + 1])
            for e in range(e0, e1):
                ss, se = int(p_ss[e]), int(p_se[e])
                dx = tcx[tl] - self._sx_ord[ss:se]
                dy = tcy[tl] - self._sy_ord[ss:se]
                d = np.hypot(dx, dy)
                phi = np.arctan2(dy, dx)
                for j_rel in range(se - ss):
                    j = ss + j_rel
                    dv = float(d[j_rel])
                    if dv == 0.0:
                        continue
                    w_pos = _scaled_hankel_seq(p1, k * dv, rs)
                    ep = np.exp(
                        +1j * np.arange(p1 + 1, dtype=np.float64) * float(phi[j_rel])
                    )
                    chi = np.empty(2 * p1 + 1, dtype=np.complex128)
                    chi[p1:] = w_pos * ep
                    chi[:p1] = (signs * w_pos[1:] * np.conj(ep[1:]))[::-1]
                    if has_chg and chg is not None:
                        l_buf[tl] += chg[j] * chi[idx_neg_n]
                    if has_dip and px is not None and py is not None:
                        dm = 0.5 * k * (px[j] - 1j * py[j])
                        dp = 0.5 * k * (px[j] + 1j * py[j])
                        l_buf[tl] += dm * (chi[idx_neg_n + 1] * s1) - dp * (
                            chi[idx_neg_n - 1] * s2
                        )

    # -----------------------------------------------------------------------
    # Public Evaluation Method
    # -----------------------------------------------------------------------

    def evaluate(
        self,
        charges: np.ndarray | None = None,
        *,
        dipstr: np.ndarray | None = None,
        dipvec: np.ndarray | None = None,
        dipoles: np.ndarray | None = None,
        pg: int = 1,
    ) -> WidebandHelmholtz2DResult:
        """Evaluate the 2D Helmholtz potential (and optionally gradient).

        Parameters
        ----------
        charges:
            Optional complex charge strengths of shape ``(n_src,)``.
        dipstr:
            Optional complex dipole strengths of shape ``(n_src,)`` (paired
            with ``dipvec``).
        dipvec:
            Optional real 2D dipole unit/orientation vectors of shape
            ``(2, n_src)`` or ``(n_src, 2)``.
        dipoles:
            Optional complex 2D dipole vectors ``dipstr * dipvec`` of shape
            ``(2, n_src)`` or ``(n_src, 2)``. Mutually exclusive with
            ``(dipstr, dipvec)``.
        pg:
            Output flag: ``1`` for potential only, ``2`` for potential and
            gradient :math:`(\\partial_x u, \\partial_y u)`.

        Returns
        -------
        WidebandHelmholtz2DResult
            Evaluated potentials, optional gradients, timings, and tree/FMM
            diagnostics.
        """
        if pg not in (1, 2):
            raise ValueError(f"pg must be 1 or 2, got {pg!r}")

        has_chg = charges is not None
        dip_norm = _normalize_dipoles_2d(
            self._n_src, dipstr, dipvec, dipoles, self._config.points_layout
        )
        has_dip = dip_norm is not None
        if not has_chg and not has_dip:
            raise ValueError(
                "At least one of 'charges' or dipoles must be provided."
            )

        if has_chg:
            chg_arr = np.asarray(charges, dtype=np.complex128).ravel()
            if chg_arr.shape[0] != self._n_src:
                raise ValueError(
                    f"charges length {chg_arr.shape[0]} != n_src={self._n_src}"
                )
            chg_ord = chg_arr[self._src_perm]
            cr_ord = np.ascontiguousarray(chg_ord.real, dtype=np.float64)
            ci_ord = np.ascontiguousarray(chg_ord.imag, dtype=np.float64)
        else:
            chg_ord = None
            cr_ord = np.empty(1, dtype=np.float64)
            ci_ord = np.empty(1, dtype=np.float64)

        if has_dip and dip_norm is not None:
            pxr_in, pxi_in, pyr_in, pyi_in = dip_norm
            pxr_ord = np.ascontiguousarray(pxr_in[self._src_perm], dtype=np.float64)
            pxi_ord = np.ascontiguousarray(pxi_in[self._src_perm], dtype=np.float64)
            pyr_ord = np.ascontiguousarray(pyr_in[self._src_perm], dtype=np.float64)
            pyi_ord = np.ascontiguousarray(pyi_in[self._src_perm], dtype=np.float64)
            px_ord = pxr_ord + 1j * pxi_ord
            py_ord = pyr_ord + 1j * pyi_ord
        else:
            pxr_ord = pxi_ord = pyr_ord = pyi_ord = np.empty(1, dtype=np.float64)
            px_ord = py_ord = None

        if self._n_tgt == 0 or self._n_src == 0:
            pot_empty = np.zeros(self._n_tgt, dtype=np.complex128)
            grad_empty = (
                np.zeros((2, self._n_tgt), dtype=np.complex128) if pg == 2 else None
            )
            return WidebandHelmholtz2DResult(
                potential=pot_empty,
                grad=grad_empty,
                timings={
                    "tree_s": self._tree_s,
                    "setup_s": self._setup_s,
                    "near_s": 0.0,
                    "far_s": 0.0,
                    "total_s": self._tree_s + self._setup_s,
                },
                stats={"n_boxes": self._n_boxes, "backend": self._backend},
            )

        with self._eval_lock:
            return self._evaluate_locked(
                has_chg,
                chg_ord,
                cr_ord,
                ci_ord,
                has_dip,
                px_ord,
                py_ord,
                pxr_ord,
                pxi_ord,
                pyr_ord,
                pyi_ord,
                pg,
            )

    def _evaluate_locked(
        self,
        has_chg: bool,
        chg_ord: np.ndarray | None,
        cr_ord: np.ndarray,
        ci_ord: np.ndarray,
        has_dip: bool,
        px_ord: np.ndarray | None,
        py_ord: np.ndarray | None,
        pxr_ord: np.ndarray,
        pxi_ord: np.ndarray,
        pyr_ord: np.ndarray,
        pyi_ord: np.ndarray,
        pg: int,
    ) -> WidebandHelmholtz2DResult:
        """Execute near-field and streaming wideband far-field passes under lock."""
        t_eval_start = time.perf_counter()
        n_tgt = self._n_tgt
        kr, ki = self._k.real, self._k.imag
        nt = self._num_threads
        lib = self._lib

        pot_r = np.zeros(n_tgt, dtype=np.float64)
        pot_i = np.zeros(n_tgt, dtype=np.float64)
        gx_r = (
            np.zeros(n_tgt, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gx_i = (
            np.zeros(n_tgt, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gy_r = (
            np.zeros(n_tgt, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gy_i = (
            np.zeros(n_tgt, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )

        # ---- 1. Near-Field List-1 P2P ----
        t0 = time.perf_counter()
        if lib is not None:
            if self._tgt_leaf_ids.size > 0 and self._l1_src_boxes.size > 0:
                lib.eval_p2p_list1_2d_c(
                    self._tgt_leaf_ids.size,
                    _ptr_i32(self._tgt_leaf_ids),
                    _ptr_i32(self._l1_ptr),
                    _ptr_i32(self._l1_src_boxes),
                    _ptr_i32(self._src_start),
                    _ptr_i32(self._src_end),
                    _ptr_i32(self._tgt_start),
                    _ptr_i32(self._tgt_end),
                    _ptr_f64(self._sx_ord),
                    _ptr_f64(self._sy_ord),
                    _ptr_f64(self._tx_ord),
                    _ptr_f64(self._ty_ord),
                    1 if has_chg else 0,
                    _ptr_f64(cr_ord),
                    _ptr_f64(ci_ord),
                    1 if has_dip else 0,
                    _ptr_f64(pxr_ord),
                    _ptr_f64(pxi_ord),
                    _ptr_f64(pyr_ord),
                    _ptr_f64(pyi_ord),
                    kr,
                    ki,
                    1 if self._same_src_tgt else 0,
                    pg,
                    nt,
                    _ptr_f64(pot_r),
                    _ptr_f64(pot_i),
                    _ptr_f64(gx_r),
                    _ptr_f64(gx_i),
                    _ptr_f64(gy_r),
                    _ptr_f64(gy_i),
                )
        else:
            pot_c = np.zeros(n_tgt, dtype=np.complex128)
            gx_c = np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
            gy_c = np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
            self._p2p_list1_numpy(
                has_chg, chg_ord, has_dip, px_ord, py_ord, pg, pot_c, gx_c, gy_c
            )
            pot_r[:] = pot_c.real
            pot_i[:] = pot_c.imag
            if pg == 2 and gx_c is not None and gy_c is not None:
                gx_r[:] = gx_c.real
                gx_i[:] = gx_c.imag
                gy_r[:] = gy_c.real
                gy_i[:] = gy_c.imag
        near_s = time.perf_counter() - t0

        # ---- 2. Streaming Wideband Far-Field Pass ----
        p2m_s = 0.0
        upward_s = 0.0
        m2l_s = 0.0
        downward_s = 0.0
        l2p_s = 0.0
        list3_s = 0.0
        list4_s = 0.0
        peak_far_bytes = 0
        cur_far_bytes = 0

        def _track_add(nbytes: int) -> None:
            nonlocal cur_far_bytes, peak_far_bytes
            cur_far_bytes += nbytes
            peak_far_bytes = max(peak_far_bytes, cur_far_bytes)

        def _track_sub(nbytes: int) -> None:
            nonlocal cur_far_bytes
            cur_far_bytes = max(0, cur_far_bytes - nbytes)

        t_far0 = time.perf_counter()

        if self._max_level >= 2:
            # Compact local expansions l_modes[ell] stored as (n_lvl, 2*p+1)
            l_modes_r: dict[int, np.ndarray] = {}
            l_modes_i: dict[int, np.ndarray] = {}

            # Child compact multipole modes carried one level up
            m_child_r: np.ndarray | None = None
            m_child_i: np.ndarray | None = None
            m_child_bytes = 0

            # ===== UPWARD + M2L + LIST-3 STREAMING (ell = max_level .. 2) =====
            for ell in range(self._max_level, 1, -1):
                op = self._level_ops[ell]
                b0, b1 = int(self._lvl_start[ell]), int(self._lvl_end[ell])
                n_lvl = b1 - b0
                nterms = 2 * op.p + 1
                m_bytes = 2 * n_lvl * nterms * 8

                lr = np.zeros((n_lvl, nterms), dtype=np.float64)
                li = np.zeros((n_lvl, nterms), dtype=np.float64)
                _track_add(m_bytes)
                l_modes_r[ell] = lr
                l_modes_i[ell] = li

                if op.is_high:
                    p_sig = op.P_sig
                    s_bytes = 2 * n_lvl * p_sig * 8
                    sr = np.zeros((n_lvl, p_sig), dtype=np.float64)
                    si = np.zeros((n_lvl, p_sig), dtype=np.float64)
                    _track_add(s_bytes)

                    # (a) Child M2M into signature buffer (low->high and high->high)
                    if (
                        ell < self._max_level
                        and m_child_r is not None
                        and m_child_i is not None
                    ):
                        tu0 = time.perf_counter()
                        op_c = self._level_ops[ell + 1]
                        pc_loc = self._parent_children_loc[ell]
                        assert (
                            op.shift_up_r is not None and op.shift_up_i is not None
                        )
                        if lib is not None:
                            rc = lib.eval_m2m_to_sig_2d_c(
                                n_lvl,
                                _ptr_i32(pc_loc),
                                op_c.p,
                                op_c.rscale,
                                p_sig,
                                _ptr_f64(op.shift_up_r),
                                _ptr_f64(op.shift_up_i),
                                _ptr_f64(m_child_r),
                                _ptr_f64(m_child_i),
                                _ptr_f64(sr),
                                _ptr_f64(si),
                                nt,
                            )
                            if rc != 0:
                                raise MemoryError("C99 high-freq M2M failed")
                        else:
                            mc = m_child_r + 1j * m_child_i
                            ns_c = np.arange(-op_c.p, op_c.p + 1, dtype=np.int32)
                            rot_c = np.array([1.0, 1.0j, -1.0, -1.0j])[(-ns_c) & 3]
                            sc_c = (op_c.rscale ** np.abs(ns_c)) * rot_c
                            bins_c = np.where(ns_c >= 0, ns_c, p_sig + ns_c)
                            sh_up = op.shift_up_r + 1j * op.shift_up_i
                            sc_acc = np.zeros((n_lvl, p_sig), dtype=np.complex128)
                            for q in range(4):
                                ch_q = pc_loc[:, q]
                                valid = ch_q >= 0
                                if not np.any(valid):
                                    continue
                                spec = np.zeros(
                                    (int(np.sum(valid)), p_sig), dtype=np.complex128
                                )
                                spec[:, bins_c] = mc[ch_q[valid]] * sc_c[None, :]
                                sc_acc[valid] += (
                                    np.fft.ifft(spec, axis=1) * float(p_sig)
                                ) * sh_up[q][None, :]
                            sr += sc_acc.real
                            si += sc_acc.imag
                        upward_s += time.perf_counter() - tu0
                        m_child_r = None
                        m_child_i = None
                        _track_sub(m_child_bytes)
                        m_child_bytes = 0

                    # (b) Leaf P2M at this high-freq level -> M2S -> add into sr/si
                    ls_loc, s_starts, s_ends, bcx, bcy = self._level_leaves_src[ell]
                    if ls_loc.size > 0:
                        tp0 = time.perf_counter()
                        mr_tmp = np.zeros((n_lvl, nterms), dtype=np.float64)
                        mi_tmp = np.zeros((n_lvl, nterms), dtype=np.float64)
                        if lib is not None:
                            rc = lib.eval_p2m_level_2d_c(
                                ls_loc.size,
                                _ptr_i32(ls_loc),
                                _ptr_i32(s_starts),
                                _ptr_i32(s_ends),
                                _ptr_f64(bcx),
                                _ptr_f64(bcy),
                                _ptr_f64(self._sx_ord),
                                _ptr_f64(self._sy_ord),
                                1 if has_chg else 0,
                                _ptr_f64(cr_ord),
                                _ptr_f64(ci_ord),
                                1 if has_dip else 0,
                                _ptr_f64(pxr_ord),
                                _ptr_f64(pxi_ord),
                                _ptr_f64(pyr_ord),
                                _ptr_f64(pyi_ord),
                                kr,
                                ki,
                                op.rscale,
                                op.p,
                                nt,
                                _ptr_f64(mr_tmp),
                                _ptr_f64(mi_tmp),
                            )
                            if rc != 0:
                                raise MemoryError("C99 P2M allocation failed")
                            rc = lib.eval_m2s_high_2d_c(
                                ls_loc.size,
                                _ptr_i32(ls_loc),
                                op.p,
                                p_sig,
                                1,
                                nt,
                                _ptr_f64(mr_tmp),
                                _ptr_f64(mi_tmp),
                                _ptr_f64(sr),
                                _ptr_f64(si),
                            )
                            if rc != 0:
                                raise MemoryError("C99 M2S allocation failed")
                        else:
                            m_tmp = np.zeros((n_lvl, nterms), dtype=np.complex128)
                            self._p2m_level_numpy(
                                ell,
                                op,
                                has_chg,
                                chg_ord,
                                has_dip,
                                px_ord,
                                py_ord,
                                m_tmp,
                            )
                            ns = np.arange(-op.p, op.p + 1, dtype=np.int32)
                            rot = np.array([1.0, 1.0j, -1.0, -1.0j])[(-ns) & 3]
                            bins = np.where(ns >= 0, ns, p_sig + ns)
                            spec = np.zeros(
                                (ls_loc.size, p_sig), dtype=np.complex128
                            )
                            spec[:, bins] = m_tmp[ls_loc] * rot[None, :]
                            s_add = np.fft.ifft(spec, axis=1) * float(p_sig)
                            sr[ls_loc] += s_add.real
                            si[ls_loc] += s_add.imag
                        p2m_s += time.perf_counter() - tp0

                    # (c) High-frequency Rokhlin diagonal M2L
                    tm0 = time.perf_counter()
                    l2_ptr, l2_sl, l2_oid = self._l2_by_level.get(
                        ell,
                        (
                            np.zeros(n_lvl + 1, dtype=np.int32),
                            np.empty(0, dtype=np.int32),
                            np.empty(0, dtype=np.int32),
                        ),
                    )
                    if l2_sl.size > 0:
                        assert op.T_high_r is not None and op.T_high_i is not None
                        if lib is not None:
                            rc = lib.eval_m2l_high_2d_c(
                                n_lvl,
                                _ptr_i32(l2_ptr),
                                _ptr_i32(l2_sl),
                                _ptr_i32(l2_oid),
                                _ptr_i32(_L2_OFF_BASE),
                                _ptr_i32(_L2_OFF_FLIP),
                                _ptr_i32(_L2_OFF_ROTQ),
                                op.p,
                                p_sig,
                                _ptr_f64(op.T_high_r),
                                _ptr_f64(op.T_high_i),
                                _ptr_f64(sr),
                                _ptr_f64(si),
                                _ptr_f64(lr),
                                _ptr_f64(li),
                                nt,
                            )
                            if rc != 0:
                                raise MemoryError("C99 high-freq M2L failed")
                        else:
                            t7 = op.T_high_r + 1j * op.T_high_i
                            q_step = p_sig // 4
                            js = np.arange(p_sig, dtype=np.int32)
                            t_cache: dict[int, np.ndarray] = {}
                            s_c = sr + 1j * si
                            ns = np.arange(-op.p, op.p + 1, dtype=np.int32)
                            rot_p = np.array([1.0, 1.0j, -1.0, -1.0j])[ns & 3]
                            bins = np.where(ns >= 0, ns, p_sig + ns)
                            for b_loc in range(n_lvl):
                                e0, e1 = int(l2_ptr[b_loc]), int(l2_ptr[b_loc + 1])
                                if e0 >= e1:
                                    continue
                                lsig = np.zeros(p_sig, dtype=np.complex128)
                                for e in range(e0, e1):
                                    oid = int(l2_oid[e])
                                    t_vec = t_cache.get(oid)
                                    if t_vec is None:
                                        b7 = int(_L2_OFF_BASE[oid])
                                        flip = int(_L2_OFF_FLIP[oid])
                                        sh = int(_L2_OFF_ROTQ[oid]) * q_step
                                        idx_t = (
                                            (sh - js) % p_sig
                                            if flip
                                            else (js - sh) % p_sig
                                        )
                                        t_vec = t7[b7, idx_t]
                                        t_cache[oid] = t_vec
                                    lsig += t_vec * s_c[l2_sl[e]]
                                spec = np.fft.fft(lsig) / float(p_sig)
                                lm = rot_p * spec[bins]
                                lr[b_loc] += lm.real
                                li[b_loc] += lm.imag
                    m2l_s += time.perf_counter() - tm0

                    # (d) Extract compact m_cur if parent or List-3 needs it
                    need_m_cur = (ell > 2) or (ell in self._l3_by_src_level)
                    if need_m_cur:
                        mr_cur = np.zeros((n_lvl, nterms), dtype=np.float64)
                        mi_cur = np.zeros((n_lvl, nterms), dtype=np.float64)
                        _track_add(m_bytes)
                        tu1 = time.perf_counter()
                        has_src = self._level_has_src[ell]
                        if lib is not None:
                            rc = lib.eval_s2m_high_2d_c(
                                n_lvl,
                                _ptr_i32(has_src),
                                op.p,
                                p_sig,
                                nt,
                                _ptr_f64(sr),
                                _ptr_f64(si),
                                _ptr_f64(mr_cur),
                                _ptr_f64(mi_cur),
                            )
                            if rc != 0:
                                raise MemoryError("C99 S2M allocation failed")
                        else:
                            s_c = sr + 1j * si
                            ns = np.arange(-op.p, op.p + 1, dtype=np.int32)
                            rot_p = np.array([1.0, 1.0j, -1.0, -1.0j])[ns & 3]
                            bins = np.where(ns >= 0, ns, p_sig + ns)
                            active = np.flatnonzero(has_src)
                            if active.size > 0:
                                spec = np.fft.fft(s_c[active], axis=1) / float(p_sig)
                                mc = spec[:, bins] * rot_p[None, :]
                                mr_cur[active] = mc.real
                                mi_cur[active] = mc.imag
                        upward_s += time.perf_counter() - tu1
                    else:
                        mr_cur = None
                        mi_cur = None

                    del sr, si
                    _track_sub(s_bytes)

                    # (e) List-3 M2P for source boxes at this level
                    if (
                        ell in self._l3_by_src_level
                        and mr_cur is not None
                        and mi_cur is not None
                    ):
                        tl3 = time.perf_counter()
                        if lib is not None:
                            g_ts, g_te, g_ptr, pair_sl = self._l3_by_src_level[ell]
                            scx = np.ascontiguousarray(
                                self._cx[b0:b1], dtype=np.float64
                            )
                            scy = np.ascontiguousarray(
                                self._cy[b0:b1], dtype=np.float64
                            )
                            rc = lib.eval_list3_m2p_grouped_2d_c(
                                g_ts.size,
                                _ptr_i32(g_ts),
                                _ptr_i32(g_te),
                                _ptr_i32(g_ptr),
                                _ptr_i32(pair_sl),
                                _ptr_f64(scx),
                                _ptr_f64(scy),
                                _ptr_f64(self._tx_ord),
                                _ptr_f64(self._ty_ord),
                                kr,
                                ki,
                                op.rscale,
                                op.p,
                                pg,
                                nt,
                                _ptr_f64(mr_cur),
                                _ptr_f64(mi_cur),
                                _ptr_f64(pot_r),
                                _ptr_f64(pot_i),
                                _ptr_f64(gx_r),
                                _ptr_f64(gx_i),
                                _ptr_f64(gy_r),
                                _ptr_f64(gy_i),
                            )
                            if rc != 0:
                                raise MemoryError("C99 List-3 M2P failed")
                        else:
                            pot_c = pot_r + 1j * pot_i
                            gx_c = (gx_r + 1j * gx_i) if pg == 2 else None
                            gy_c = (gy_r + 1j * gy_i) if pg == 2 else None
                            self._list3_m2p_level_numpy(
                                ell, op, mr_cur + 1j * mi_cur, pg, pot_c, gx_c, gy_c
                            )
                            pot_r[:] = pot_c.real
                            pot_i[:] = pot_c.imag
                            if pg == 2 and gx_c is not None and gy_c is not None:
                                gx_r[:] = gx_c.real
                                gx_i[:] = gx_c.imag
                                gy_r[:] = gy_c.real
                                gy_i[:] = gy_c.imag
                        list3_s += time.perf_counter() - tl3

                    if ell > 2:
                        m_child_r, m_child_i = mr_cur, mi_cur
                        m_child_bytes = m_bytes
                    elif mr_cur is not None:
                        del mr_cur, mi_cur
                        _track_sub(m_bytes)
                else:
                    # Low-frequency Bessel/Hankel level
                    mr_cur = np.zeros((n_lvl, nterms), dtype=np.float64)
                    mi_cur = np.zeros((n_lvl, nterms), dtype=np.float64)
                    _track_add(m_bytes)

                    # (a) Leaf P2M
                    ls_loc, s_starts, s_ends, bcx, bcy = self._level_leaves_src[ell]
                    if ls_loc.size > 0:
                        tp0 = time.perf_counter()
                        if lib is not None:
                            rc = lib.eval_p2m_level_2d_c(
                                ls_loc.size,
                                _ptr_i32(ls_loc),
                                _ptr_i32(s_starts),
                                _ptr_i32(s_ends),
                                _ptr_f64(bcx),
                                _ptr_f64(bcy),
                                _ptr_f64(self._sx_ord),
                                _ptr_f64(self._sy_ord),
                                1 if has_chg else 0,
                                _ptr_f64(cr_ord),
                                _ptr_f64(ci_ord),
                                1 if has_dip else 0,
                                _ptr_f64(pxr_ord),
                                _ptr_f64(pxi_ord),
                                _ptr_f64(pyr_ord),
                                _ptr_f64(pyi_ord),
                                kr,
                                ki,
                                op.rscale,
                                op.p,
                                nt,
                                _ptr_f64(mr_cur),
                                _ptr_f64(mi_cur),
                            )
                            if rc != 0:
                                raise MemoryError("C99 P2M allocation failed")
                        else:
                            m_c = mr_cur + 1j * mi_cur
                            self._p2m_level_numpy(
                                ell,
                                op,
                                has_chg,
                                chg_ord,
                                has_dip,
                                px_ord,
                                py_ord,
                                m_c,
                            )
                            mr_cur[:] = m_c.real
                            mi_cur[:] = m_c.imag
                        p2m_s += time.perf_counter() - tp0

                    # (b) Child M2M (low-to-low Graf)
                    if (
                        ell < self._max_level
                        and m_child_r is not None
                        and m_child_i is not None
                    ):
                        tu0 = time.perf_counter()
                        op_c = self._level_ops[ell + 1]
                        pc_loc = self._parent_children_loc[ell]
                        assert op.m2m_low_r is not None and op.m2m_low_i is not None
                        if lib is not None:
                            lib.eval_m2m_low_2d_c(
                                n_lvl,
                                _ptr_i32(pc_loc),
                                nterms,
                                2 * op_c.p + 1,
                                _ptr_f64(op.m2m_low_r),
                                _ptr_f64(op.m2m_low_i),
                                _ptr_f64(m_child_r),
                                _ptr_f64(m_child_i),
                                _ptr_f64(mr_cur),
                                _ptr_f64(mi_cur),
                                nt,
                            )
                        else:
                            mc = m_child_r + 1j * m_child_i
                            mats = op.m2m_low_r + 1j * op.m2m_low_i
                            mp = mr_cur + 1j * mi_cur
                            for q in range(4):
                                ch_q = pc_loc[:, q]
                                valid = ch_q >= 0
                                if np.any(valid):
                                    mp[valid] += mc[ch_q[valid]] @ mats[q].T
                            mr_cur[:] = mp.real
                            mi_cur[:] = mp.imag
                        upward_s += time.perf_counter() - tu0
                        m_child_r = None
                        m_child_i = None
                        _track_sub(m_child_bytes)
                        m_child_bytes = 0

                    # (c) Low-frequency Graf M2L
                    tm0 = time.perf_counter()
                    l2_ptr, l2_sl, l2_oid = self._l2_by_level.get(
                        ell,
                        (
                            np.zeros(n_lvl + 1, dtype=np.int32),
                            np.empty(0, dtype=np.int32),
                            np.empty(0, dtype=np.int32),
                        ),
                    )
                    if l2_sl.size > 0:
                        assert op.m2l_low_r is not None and op.m2l_low_i is not None
                        if lib is not None:
                            lib.eval_m2l_low_2d_c(
                                n_lvl,
                                _ptr_i32(l2_ptr),
                                _ptr_i32(l2_sl),
                                _ptr_i32(l2_oid),
                                nterms,
                                _ptr_f64(op.m2l_low_r),
                                _ptr_f64(op.m2l_low_i),
                                _ptr_f64(mr_cur),
                                _ptr_f64(mi_cur),
                                _ptr_f64(lr),
                                _ptr_f64(li),
                                nt,
                            )
                        else:
                            m_c = mr_cur + 1j * mi_cur
                            mats = op.m2l_low_r + 1j * op.m2l_low_i
                            l_c = lr + 1j * li
                            for b_loc in range(n_lvl):
                                e0, e1 = int(l2_ptr[b_loc]), int(l2_ptr[b_loc + 1])
                                for e in range(e0, e1):
                                    l_c[b_loc] += mats[l2_oid[e]] @ m_c[l2_sl[e]]
                            lr[:] = l_c.real
                            li[:] = l_c.imag
                    m2l_s += time.perf_counter() - tm0

                    # (d) List-3 M2P for source boxes at this level
                    if ell in self._l3_by_src_level:
                        tl3 = time.perf_counter()
                        if lib is not None:
                            g_ts, g_te, g_ptr, pair_sl = self._l3_by_src_level[ell]
                            scx = np.ascontiguousarray(
                                self._cx[b0:b1], dtype=np.float64
                            )
                            scy = np.ascontiguousarray(
                                self._cy[b0:b1], dtype=np.float64
                            )
                            rc = lib.eval_list3_m2p_grouped_2d_c(
                                g_ts.size,
                                _ptr_i32(g_ts),
                                _ptr_i32(g_te),
                                _ptr_i32(g_ptr),
                                _ptr_i32(pair_sl),
                                _ptr_f64(scx),
                                _ptr_f64(scy),
                                _ptr_f64(self._tx_ord),
                                _ptr_f64(self._ty_ord),
                                kr,
                                ki,
                                op.rscale,
                                op.p,
                                pg,
                                nt,
                                _ptr_f64(mr_cur),
                                _ptr_f64(mi_cur),
                                _ptr_f64(pot_r),
                                _ptr_f64(pot_i),
                                _ptr_f64(gx_r),
                                _ptr_f64(gx_i),
                                _ptr_f64(gy_r),
                                _ptr_f64(gy_i),
                            )
                            if rc != 0:
                                raise MemoryError("C99 List-3 M2P failed")
                        else:
                            pot_c = pot_r + 1j * pot_i
                            gx_c = (gx_r + 1j * gx_i) if pg == 2 else None
                            gy_c = (gy_r + 1j * gy_i) if pg == 2 else None
                            self._list3_m2p_level_numpy(
                                ell, op, mr_cur + 1j * mi_cur, pg, pot_c, gx_c, gy_c
                            )
                            pot_r[:] = pot_c.real
                            pot_i[:] = pot_c.imag
                            if pg == 2 and gx_c is not None and gy_c is not None:
                                gx_r[:] = gx_c.real
                                gx_i[:] = gx_c.imag
                                gy_r[:] = gy_c.real
                                gy_i[:] = gy_c.imag
                        list3_s += time.perf_counter() - tl3

                    if ell > 2:
                        m_child_r, m_child_i = mr_cur, mi_cur
                        m_child_bytes = m_bytes
                    else:
                        del mr_cur, mi_cur
                        _track_sub(m_bytes)

            # ===== DOWNWARD + LIST-4 + L2P STREAMING (ell = 2 .. max_level) =====
            for ell in range(2, self._max_level + 1):
                op = self._level_ops[ell]
                b0, b1 = int(self._lvl_start[ell]), int(self._lvl_end[ell])
                n_lvl = b1 - b0
                nterms = 2 * op.p + 1
                m_bytes = 2 * n_lvl * nterms * 8
                lr = l_modes_r[ell]
                li = l_modes_i[ell]

                # (a) List-4 P2L into l_modes[ell]
                if ell in self._l4_by_tgt_level:
                    tl4 = time.perf_counter()
                    if lib is not None:
                        g_tl, g_ptr, p_ss, p_se = self._l4_by_tgt_level[ell]
                        tcx = np.ascontiguousarray(self._cx[b0:b1], dtype=np.float64)
                        tcy = np.ascontiguousarray(self._cy[b0:b1], dtype=np.float64)
                        rc = lib.eval_list4_p2l_grouped_2d_c(
                            g_tl.size,
                            _ptr_i32(g_tl),
                            _ptr_i32(g_ptr),
                            _ptr_i32(p_ss),
                            _ptr_i32(p_se),
                            _ptr_f64(tcx),
                            _ptr_f64(tcy),
                            _ptr_f64(self._sx_ord),
                            _ptr_f64(self._sy_ord),
                            1 if has_chg else 0,
                            _ptr_f64(cr_ord),
                            _ptr_f64(ci_ord),
                            1 if has_dip else 0,
                            _ptr_f64(pxr_ord),
                            _ptr_f64(pxi_ord),
                            _ptr_f64(pyr_ord),
                            _ptr_f64(pyi_ord),
                            kr,
                            ki,
                            op.rscale,
                            op.p,
                            nt,
                            _ptr_f64(lr),
                            _ptr_f64(li),
                        )
                        if rc != 0:
                            raise MemoryError("C99 List-4 P2L allocation failed")
                    else:
                        l_c = lr + 1j * li
                        self._list4_p2l_level_numpy(
                            ell, op, has_chg, chg_ord, has_dip, px_ord, py_ord, l_c
                        )
                        lr[:] = l_c.real
                        li[:] = l_c.imag
                    list4_s += time.perf_counter() - tl4

                # (b) Leaf L2P at level ell
                lt_loc, t_starts, t_ends, bcx, bcy = self._level_leaves_tgt[ell]
                if lt_loc.size > 0:
                    tlp = time.perf_counter()
                    if lib is not None:
                        rc = lib.eval_l2p_level_2d_c(
                            lt_loc.size,
                            _ptr_i32(lt_loc),
                            _ptr_i32(t_starts),
                            _ptr_i32(t_ends),
                            _ptr_f64(bcx),
                            _ptr_f64(bcy),
                            _ptr_f64(self._tx_ord),
                            _ptr_f64(self._ty_ord),
                            kr,
                            ki,
                            op.rscale,
                            op.p,
                            pg,
                            nt,
                            _ptr_f64(lr),
                            _ptr_f64(li),
                            _ptr_f64(pot_r),
                            _ptr_f64(pot_i),
                            _ptr_f64(gx_r),
                            _ptr_f64(gx_i),
                            _ptr_f64(gy_r),
                            _ptr_f64(gy_i),
                        )
                        if rc != 0:
                            raise MemoryError("C99 L2P allocation failed")
                    else:
                        pot_c = pot_r + 1j * pot_i
                        gx_c = (gx_r + 1j * gx_i) if pg == 2 else None
                        gy_c = (gy_r + 1j * gy_i) if pg == 2 else None
                        self._l2p_level_numpy(
                            ell, op, lr + 1j * li, pg, pot_c, gx_c, gy_c
                        )
                        pot_r[:] = pot_c.real
                        pot_i[:] = pot_c.imag
                        if pg == 2 and gx_c is not None and gy_c is not None:
                            gx_r[:] = gx_c.real
                            gx_i[:] = gx_c.imag
                            gy_r[:] = gy_c.real
                            gy_i[:] = gy_c.imag
                    l2p_s += time.perf_counter() - tlp

                # (c) L2L down to child level ell + 1
                if ell < self._max_level:
                    td0 = time.perf_counter()
                    op_c = self._level_ops[ell + 1]
                    lcr = l_modes_r[ell + 1]
                    lci = l_modes_i[ell + 1]
                    if op.is_high:
                        pc_loc = self._parent_children_loc[ell]
                        assert (
                            op.shift_dn_r is not None and op.shift_dn_i is not None
                        )
                        if lib is not None:
                            rc = lib.eval_l2l_from_high_2d_c(
                                n_lvl,
                                _ptr_i32(pc_loc),
                                op.p,
                                op.P_sig,
                                op_c.p,
                                op_c.rscale,
                                _ptr_f64(op.shift_dn_r),
                                _ptr_f64(op.shift_dn_i),
                                _ptr_f64(lr),
                                _ptr_f64(li),
                                _ptr_f64(lcr),
                                _ptr_f64(lci),
                                nt,
                            )
                            if rc != 0:
                                raise MemoryError("C99 high-freq L2L failed")
                        else:
                            lp = lr + 1j * li
                            p_sig_p = op.P_sig
                            ns_p = np.arange(-op.p, op.p + 1, dtype=np.int32)
                            rot_neg = np.array([1.0, 1.0j, -1.0, -1.0j])[(-ns_p) & 3]
                            bins_p = np.where(ns_p >= 0, ns_p, p_sig_p + ns_p)
                            ns_c = np.arange(-op_c.p, op_c.p + 1, dtype=np.int32)
                            rot_pos = np.array([1.0, 1.0j, -1.0, -1.0j])[ns_c & 3]
                            sc_c = (
                                (op_c.rscale ** np.abs(ns_c))
                                * rot_pos
                                / float(p_sig_p)
                            )
                            bins_c = np.where(ns_c >= 0, ns_c, p_sig_p + ns_c)
                            sh_dn = op.shift_dn_r + 1j * op.shift_dn_i
                            has_ch = np.any(pc_loc >= 0, axis=1)
                            p_ids = np.flatnonzero(has_ch)
                            if p_ids.size > 0:
                                spec_p = np.zeros(
                                    (p_ids.size, p_sig_p), dtype=np.complex128
                                )
                                spec_p[:, bins_p] = lp[p_ids] * rot_neg[None, :]
                                lsig_p = np.fft.ifft(spec_p, axis=1) * float(p_sig_p)
                                for q in range(4):
                                    ch_q = pc_loc[p_ids, q]
                                    valid = ch_q >= 0
                                    if not np.any(valid):
                                        continue
                                    shifted = lsig_p[valid] * sh_dn[q][None, :]
                                    spec_c = (
                                        np.fft.fft(shifted, axis=1)[:, bins_c]
                                        * sc_c[None, :]
                                    )
                                    lcr[ch_q[valid]] += spec_c.real
                                    lci[ch_q[valid]] += spec_c.imag
                    else:
                        par_loc, quad = self._child_parent_loc[ell + 1]
                        assert op.l2l_low_r is not None and op.l2l_low_i is not None
                        if lib is not None:
                            lib.eval_l2l_low_2d_c(
                                par_loc.size,
                                _ptr_i32(par_loc),
                                _ptr_i32(quad),
                                2 * op_c.p + 1,
                                nterms,
                                _ptr_f64(op.l2l_low_r),
                                _ptr_f64(op.l2l_low_i),
                                _ptr_f64(lr),
                                _ptr_f64(li),
                                _ptr_f64(lcr),
                                _ptr_f64(lci),
                                nt,
                            )
                        else:
                            lp = lr + 1j * li
                            mats = op.l2l_low_r + 1j * op.l2l_low_i
                            lc = lcr + 1j * lci
                            for q in range(4):
                                mask = quad == q
                                if np.any(mask):
                                    lc[mask] += lp[par_loc[mask]] @ mats[q].T
                            lcr[:] = lc.real
                            lci[:] = lc.imag
                    downward_s += time.perf_counter() - td0

                del l_modes_r[ell], l_modes_i[ell]
                _track_sub(m_bytes)

        far_s = time.perf_counter() - t_far0

        # ---- 3. Apply Normalization & Scatter Back to Original Target Order ----
        pot_ord = (pot_r + 1j * pot_i) * self._alpha
        pot_out = np.empty(n_tgt, dtype=np.complex128)
        pot_out[self._tgt_perm] = pot_ord

        grad_out: np.ndarray | None = None
        if pg == 2:
            grad_out = np.empty((2, n_tgt), dtype=np.complex128)
            grad_out[0, self._tgt_perm] = (gx_r + 1j * gx_i) * self._alpha
            grad_out[1, self._tgt_perm] = (gy_r + 1j * gy_i) * self._alpha

        eval_s = time.perf_counter() - t_eval_start
        low_lvls = [ell for ell, op in self._level_ops.items() if not op.is_high]
        high_lvls = [ell for ell, op in self._level_ops.items() if op.is_high]
        crossover_lvl = max(high_lvls) if high_lvls else None

        return WidebandHelmholtz2DResult(
            potential=pot_out,
            grad=grad_out,
            timings={
                "tree_s": self._tree_s,
                "setup_s": self._setup_s,
                "near_s": near_s,
                "far_s": far_s,
                "p2m_s": p2m_s,
                "upward_s": upward_s,
                "m2l_s": m2l_s,
                "downward_s": downward_s,
                "l2p_s": l2p_s,
                "list3_s": list3_s,
                "list4_s": list4_s,
                "eval_s": eval_s,
                "total_s": self._tree_s + self._setup_s + eval_s,
            },
            stats={
                "n_src": self._n_src,
                "n_tgt": self._n_tgt,
                "n_boxes": self._n_boxes,
                "n_leaves": self._n_leaves,
                "max_level": self._max_level,
                "ncrit": self._ncrit,
                "n_low_levels": len(low_lvls),
                "n_high_levels": len(high_lvls),
                "crossover_level": crossover_lvl,
                "backend": self._backend,
                "num_threads": self._num_threads,
                "level_orders": {ell: op.p for ell, op in self._level_ops.items()},
                "level_sig_sizes": {
                    ell: op.P_sig
                    for ell, op in self._level_ops.items()
                    if op.is_high
                },
                "peak_far_bytes": peak_far_bytes,
            },
        )


# ---------------------------------------------------------------------------
# 7. Convenience Top-Level FMM & Compiled C99+OpenMP Direct Reference
# ---------------------------------------------------------------------------


def wideband_helmholtz_2d_fmm(
    sources: np.ndarray,
    charges: np.ndarray | None = None,
    *,
    targets: np.ndarray | None = None,
    dipstr: np.ndarray | None = None,
    dipvec: np.ndarray | None = None,
    dipoles: np.ndarray | None = None,
    k: complex = 1.0,
    tol: float = 1e-6,
    pg: int = 1,
    ncrit: int | None = None,
    max_level: int = 24,
    normalization: Helmholtz2DNormalization = "green",
    crossover_kh: float | None = None,
    use_native_c: bool = True,
    num_threads: int | None = None,
    points_layout: PointsLayout2D = "auto",
) -> WidebandHelmholtz2DResult:
    """One-shot 2D wideband Helmholtz FMM evaluation.

    Constructs a :class:`WidebandHelmholtz2DFMM` instance and immediately
    evaluates the requested charge/dipole potential (and optional gradient).

    Parameters
    ----------
    sources:
        2D source coordinates of shape ``(2, n_src)`` or ``(n_src, 2)``.
    charges:
        Optional complex charge strengths of shape ``(n_src,)``.
    targets:
        Optional 2D target coordinates of shape ``(2, n_tgt)`` or
        ``(n_tgt, 2)``. When ``None``, evaluates at ``sources`` excluding
        self-interactions.
    dipstr:
        Optional complex dipole strengths of shape ``(n_src,)``.
    dipvec:
        Optional real 2D dipole orientation vectors.
    dipoles:
        Optional complex 2D dipole vectors ``dipstr * dipvec``.
    k:
        Helmholtz wavenumber (real positive or complex with ``Im(k) >= 0``).
    tol:
        Target relative accuracy tolerance.
    pg:
        Output flag (``1`` potential only, ``2`` potential and gradient).
    ncrit:
        Optional maximum leaf point capacity.
    max_level:
        Maximum quadtree depth.
    normalization:
        ``"green"`` (:math:`\\frac{i}{4} H_0^{(1)}(k r)`) or ``"hankel"``
        (:math:`H_0^{(1)}(k r)`).
    crossover_kh:
        Optional manual low-to-high frequency crossover threshold.
    use_native_c:
        Use the compiled C99+OpenMP backend when available.
    num_threads:
        Optional OpenMP thread count.
    points_layout:
        Coordinate array layout selector (``"auto"``, ``"2xN"``, ``"Nx2"``).

    Returns
    -------
    WidebandHelmholtz2DResult
        Evaluated potentials, optional gradients, timings, and diagnostics.
    """
    cfg = WidebandHelmholtz2DConfig(
        k=k,
        tol=tol,
        ncrit=ncrit,
        max_level=max_level,
        normalization=normalization,
        crossover_kh=crossover_kh,
        use_native_c=use_native_c,
        num_threads=num_threads,
        points_layout=points_layout,
    )
    solver = WidebandHelmholtz2DFMM(sources, targets=targets, config=cfg)
    return solver.evaluate(
        charges=charges,
        dipstr=dipstr,
        dipvec=dipvec,
        dipoles=dipoles,
        pg=pg,
    )


def direct_helmholtz_2d(
    sources: np.ndarray,
    charges: np.ndarray | None = None,
    *,
    targets: np.ndarray | None = None,
    dipstr: np.ndarray | None = None,
    dipvec: np.ndarray | None = None,
    dipoles: np.ndarray | None = None,
    k: complex = 1.0,
    pg: int = 1,
    normalization: Helmholtz2DNormalization = "green",
    use_native_c: bool = True,
    num_threads: int | None = None,
    points_layout: PointsLayout2D = "auto",
    target_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate the exact 2D Helmholtz direct sum via compiled C99+OpenMP or NumPy.

    Parameters
    ----------
    sources:
        2D source coordinates of shape ``(2, n_src)`` or ``(n_src, 2)``.
    charges:
        Optional complex charge strengths of shape ``(n_src,)``.
    targets:
        Optional 2D target coordinates. When ``None``, evaluates at
        ``sources`` with self-interactions excluded.
    dipstr:
        Optional complex dipole strengths of shape ``(n_src,)``.
    dipvec:
        Optional real 2D dipole orientation vectors.
    dipoles:
        Optional complex 2D dipole vectors ``dipstr * dipvec``.
    k:
        Helmholtz wavenumber (real positive or complex with ``Im(k) >= 0``).
    pg:
        Output flag (``1`` potential only, ``2`` potential and gradient).
    normalization:
        ``"green"`` (:math:`\\frac{i}{4} H_0^{(1)}(k r)`) or ``"hankel"``.
    use_native_c:
        Use the compiled C99+OpenMP direct summation kernel when available.
    num_threads:
        Optional OpenMP thread count.
    points_layout:
        Coordinate array layout selector (``"auto"``, ``"2xN"``, ``"Nx2"``).
    target_indices:
        Optional 1D integer array of target indices to evaluate (useful for
        fast accuracy verification on large point clouds).

    Returns
    -------
    tuple[np.ndarray, np.ndarray | None]
        ``(potential, grad)`` evaluated at all targets (or the subset
        selected by ``target_indices``).
    """
    if pg not in (1, 2):
        raise ValueError(f"pg must be 1 or 2, got {pg!r}")
    kc = complex(k)
    if abs(kc) == 0.0:
        raise ValueError("k must be nonzero")
    alpha = (0.25j) if normalization == "green" else (1.0 + 0.0j)

    sx, sy = _normalize_points_2d(sources, points_layout, "sources")
    n_src = int(sx.shape[0])
    if targets is None:
        same_src_tgt = True
        tx_full, ty_full = sx, sy
        n_tgt_full = n_src
    else:
        same_src_tgt = False
        tx_full, ty_full = _normalize_points_2d(targets, points_layout, "targets")
        n_tgt_full = int(tx_full.shape[0])

    if target_indices is not None:
        tidx = np.ascontiguousarray(
            np.asarray(target_indices, dtype=np.int32).ravel()
        )
        tx = np.ascontiguousarray(tx_full[tidx], dtype=np.float64)
        ty = np.ascontiguousarray(ty_full[tidx], dtype=np.float64)
        self_skip = tidx if same_src_tgt else None
    else:
        tx, ty = tx_full, ty_full
        self_skip = np.arange(n_tgt_full, dtype=np.int32) if same_src_tgt else None
    n_eval = int(tx.shape[0])

    has_chg = charges is not None
    dip_norm = _normalize_dipoles_2d(n_src, dipstr, dipvec, dipoles, points_layout)
    has_dip = dip_norm is not None
    if not has_chg and not has_dip:
        raise ValueError("At least one of 'charges' or dipoles must be provided.")

    if has_chg:
        chg_arr = np.asarray(charges, dtype=np.complex128).ravel()
        cr = np.ascontiguousarray(chg_arr.real, dtype=np.float64)
        ci = np.ascontiguousarray(chg_arr.imag, dtype=np.float64)
    else:
        chg_arr = None
        cr = ci = np.empty(1, dtype=np.float64)

    if has_dip and dip_norm is not None:
        pxr, pxi, pyr, pyi = dip_norm
    else:
        pxr = pxi = pyr = pyi = np.empty(1, dtype=np.float64)

    if n_eval == 0 or n_src == 0:
        return (
            np.zeros(n_eval, dtype=np.complex128),
            np.zeros((2, n_eval), dtype=np.complex128) if pg == 2 else None,
        )

    lib = _load_c_lib() if use_native_c else None
    if lib is not None:
        pot_r = np.zeros(n_eval, dtype=np.float64)
        pot_i = np.zeros(n_eval, dtype=np.float64)
        gx_r = (
            np.zeros(n_eval, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gx_i = (
            np.zeros(n_eval, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gy_r = (
            np.zeros(n_eval, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gy_i = (
            np.zeros(n_eval, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        skip_ptr = (
            _ptr_i32(self_skip)
            if self_skip is not None
            else ctypes.cast(0, ctypes.POINTER(ctypes.c_int32))
        )
        nt = int(num_threads) if num_threads is not None else 0
        lib.eval_direct_2d_c(
            n_src,
            _ptr_f64(sx),
            _ptr_f64(sy),
            n_eval,
            _ptr_f64(tx),
            _ptr_f64(ty),
            skip_ptr,
            1 if has_chg else 0,
            _ptr_f64(cr),
            _ptr_f64(ci),
            1 if has_dip else 0,
            _ptr_f64(pxr),
            _ptr_f64(pxi),
            _ptr_f64(pyr),
            _ptr_f64(pyi),
            kc.real,
            kc.imag,
            pg,
            nt,
            _ptr_f64(pot_r),
            _ptr_f64(pot_i),
            _ptr_f64(gx_r),
            _ptr_f64(gx_i),
            _ptr_f64(gy_r),
            _ptr_f64(gy_i),
        )
        pot = (pot_r + 1j * pot_i) * alpha
        if pg == 2:
            grad = np.empty((2, n_eval), dtype=np.complex128)
            grad[0] = (gx_r + 1j * gx_i) * alpha
            grad[1] = (gy_r + 1j * gy_i) * alpha
            return pot, grad
        return pot, None

    # Pure-NumPy chunked direct reference
    pot = np.zeros(n_eval, dtype=np.complex128)
    grad = np.zeros((2, n_eval), dtype=np.complex128) if pg == 2 else None
    px_c = (pxr + 1j * pxi) if has_dip else None
    py_c = (pyr + 1j * pyi) if has_dip else None
    chunk = max(1, min(n_eval, 256))
    for s0 in range(0, n_eval, chunk):
        s1 = min(n_eval, s0 + chunk)
        dx = tx[s0:s1, None] - sx[None, :]
        dy = ty[s0:s1, None] - sy[None, :]
        r = np.hypot(dx, dy)
        mask = r > 0.0
        if self_skip is not None:
            rows = np.arange(s1 - s0)
            cols = self_skip[s0:s1]
            valid_skip = (cols >= 0) & (cols < n_src)
            mask[rows[valid_skip], cols[valid_skip]] = False
        safe_r = np.where(mask, r, 1.0)
        z = kc * safe_r
        h0 = np.where(mask, hankel1(0, z), 0.0)
        h1 = np.where(mask, hankel1(1, z), 0.0) if (has_dip or pg == 2) else None
        inv_r = np.where(mask, 1.0 / safe_r, 0.0)
        rx = dx * inv_r
        ry = dy * inv_r
        if has_chg and chg_arr is not None:
            pot[s0:s1] += np.sum(h0 * chg_arr[None, :], axis=1)
            if pg == 2 and grad is not None and h1 is not None:
                f = (-kc * h1) * chg_arr[None, :]
                grad[0, s0:s1] += np.sum(f * rx, axis=1)
                grad[1, s0:s1] += np.sum(f * ry, axis=1)
        if has_dip and px_c is not None and py_c is not None and h1 is not None:
            rdp = rx * px_c[None, :] + ry * py_c[None, :]
            kh1 = kc * h1
            pot[s0:s1] += np.sum(kh1 * rdp, axis=1)
            if pg == 2 and grad is not None:
                a = kh1 * inv_r
                b = (kc * kc * h0 - 2.0 * a) * rdp
                grad[0, s0:s1] += np.sum(a * px_c[None, :] + b * rx, axis=1)
                grad[1, s0:s1] += np.sum(a * py_c[None, :] + b * ry, axis=1)
    pot *= alpha
    if grad is not None:
        grad *= alpha
    return pot, grad


__all__ = [
    "Helmholtz2DNormalization",
    "PointsLayout2D",
    "WidebandHelmholtz2DConfig",
    "WidebandHelmholtz2DFMM",
    "WidebandHelmholtz2DResult",
    "direct_helmholtz_2d",
    "wideband_helmholtz_2d_c_available",
    "wideband_helmholtz_2d_fmm",
]
