# SPDX-License-Identifier: MIT
"""Compiled C99+OpenMP 3D wideband Helmholtz FMM (low- to high-frequency).

Provides a self-contained, pure-host 3D Helmholtz fast multipole method
(:class:`WidebandHelmholtz3DFMM` and :func:`wideband_helmholtz_3d_fmm`)
spanning seamlessly from deep sub-wavelength clusters (:math:`k D \\ll 1`)
to high-frequency multi-wavelength regimes (:math:`k D \\ge 128+`):

1. **Adaptive 3D Octree & Exact Four-List Decomposition**:
   Builds a sparse pointerless adaptive 3D octree and exact
   Carrier--Greengard--Rokhlin interaction lists (List 1 near-field P2P,
   List 2 same-level M2L, List 3 finer-to-coarser M2P, and List 4
   coarser-to-finer P2L) directly in compiled C99 for both uniform and
   adaptive 3D point clouds (``sources == targets`` and
   ``sources != targets``), with leaf-contiguous Structure-of-Arrays (SoA)
   particle buffers.
2. **Low- and Mid-Frequency Regime (:math:`k h < k h_{\\mathrm{cross}}`)**:
   Uses double-factorial scaled spherical harmonics
   :math:`\\widetilde{M}_n^m, \\widetilde{L}_n^m` (completely immune to
   underflow/overflow down to :math:`k h \\to 0^+`), singularity-free
   Cartesian modal derivative operators for dipoles and gradients
   (``pg = 1, 2``), Wigner point-and-shoot coaxial M2M/L2L, and a
   streaming 6-cone propagating-plus-evanescent Sommerfeld plane-wave
   diagonal M2L operator that processes one axis pair (:math:`\\pm z`,
   :math:`\\pm y`, :math:`\\pm x`) at a time to keep peak memory small.
3. **High-Frequency Regime (:math:`k h \\ge k h_{\\mathrm{cross}}`)**:
   Uses Rokhlin's diagonalized 3D spherical far-field signature
   representation sampled on Gauss--Legendre polar (:math:`N_\\theta`)
   :math:`\\times` 5-smooth equispaced azimuthal (:math:`N_\\phi`) grids
   with compiled C99+OpenMP mixed-radix 2/3/4/5 Stockham azimuthal FFTs
   and equatorial-symmetric exact Legendre polar interpolation/anterpolation
   for M2M/L2L, plus zero-table L1-resident Clenshaw :math:`T_L` diagonal
   M2L from a 15-radius spherical Hankel table.
4. **Seamless Exact Low-to-High Crossover & Level-by-Level Streaming**:
   Connects low-frequency scaled spherical harmonics and high-frequency
   spherical signatures via the exact spherical harmonic transform at the
   crossover level, freeing each level's multipoles immediately after
   List-2 M2L, List-3 M2P, and upward M2M so peak RSS remains strictly
   bounded even at :math:`N = 262{,}144`, :math:`k D = 128`.
5. **Fast Compiled Near-Field & Reference Direct Evaluator**:
   Includes a compiled C99+OpenMP direct summation kernel
   (:func:`direct_helmholtz_3d`) supporting real :math:`k > 0` and complex
   damped wavenumbers (:math:`\\operatorname{Im} k \\ge 0`), charges,
   dipoles, and ``pg = 1, 2``, with a complete pure-NumPy/SciPy fallback.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import itertools
import math
import os
import platform
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.special import jv, roots_legendre


#: Supported 3D Helmholtz kernel normalizations.
Helmholtz3DNormalization = Literal["green", "raw"]

#: Explicit layout selector for 3D point coordinate arrays.
PointsLayout3D = Literal["auto", "3xN", "Nx3"]

_INV_4PI: float = 1.0 / (4.0 * math.pi)


# ---------------------------------------------------------------------------
# 1. Precomputed Generalized Gaussian Quadrature Nodes for Evanescent Modes
# ---------------------------------------------------------------------------

# Compact positive-weight evanescent radial nodes (lam_j, w_j) for the
# half-space integral int_0^infty exp(-lam z) J_0(rho sqrt(lam^2 + k^2)) dlam
# on z in [1, 4], rho in [0, 4*sqrt(2)], indexed by accuracy digits 2..12.
_EVANESCENT_GGQ_TABLE: dict[int, tuple[tuple[float, ...], tuple[float, ...]]] = {
    2: (
        (
            0.10505766760948228,
            0.50619746193226633,
            1.1195210190848397,
            1.8708190431347602,
            2.7127124524697042,
            3.615544235266539,
            4.5429972241158421,
        ),
        (
            0.26244902037230017,
            0.522642787506304,
            0.692786141116291,
            0.80466474052439496,
            0.88676759304515618,
            0.97134898332093622,
            1.0366388891863505,
        ),
    ),
    3: (
        (
            0.081359240066847471,
            0.4023956730193935,
            0.91175286976311565,
            1.5578704405959871,
            2.3057645903385264,
            3.1312291141781508,
            4.0176876245209074,
            4.9537918400433183,
            5.929515577672154,
            6.9156973917953204,
        ),
        (
            0.20517683396533015,
            0.42548163759074481,
            0.58475219246539767,
            0.70182849912007494,
            0.79007043572884217,
            0.85867148567287022,
            0.91524772470669358,
            0.96888292849567559,
            1.0372564877776764,
            1.0909800366412599,
        ),
    ),
    4: (
        (
            0.063042065641047723,
            0.088368522776477679,
            0.33714120770539791,
            0.77806880930496702,
            1.3520128422239628,
            2.0287947471442642,
            2.785989695725974,
            3.6069939839103253,
            4.4797607553991625,
            5.3958264202774657,
            6.3496800465115717,
            7.3386691027101643,
            8.3644430576653974,
            9.441242695479227,
        ),
        (
            0.13838443415696758,
            0.032232364701250633,
            0.36182240060554821,
            0.51325069475884655,
            0.62966624857780928,
            0.72019113531127454,
            0.7914473575723755,
            0.84856979530236076,
            0.89561489721687337,
            0.93590213417249957,
            0.97272746400858956,
            1.011565335446704,
            1.0733109426673675,
            1.3830247446296,
        ),
    ),
    5: (
        (
            0.05050116842726779,
            0.15353492734220317,
            0.29064747461206814,
            0.63876881930212115,
            0.99715936104705938,
            1.3028473673837468,
            1.8405679647575783,
            2.5077731334615989,
            3.2505512283666618,
            4.0515887480253667,
            4.900832012769663,
            5.7914097925746777,
            6.7185590663713093,
            7.6792000253267281,
            8.6718491932772324,
            9.6970391683141965,
            10.75989124666417,
            11.88354005932884,
        ),
        (
            0.12428900708114747,
            0.041437995388142884,
            0.28014112747713055,
            0.39275439917618804,
            0.28019774445984347,
            0.42181936225588629,
            0.61877362231765565,
            0.70897132007957198,
            0.77394828784082759,
            0.82649675552320989,
            0.87086230619941463,
            0.90952173534110647,
            0.94432874745664608,
            0.97694242636367834,
            1.0093472912879187,
            1.0456296362587991,
            1.10588711478055,
            1.4896629981050731,
        ),
    ),
    6: (
        (
            0.021198899826440978,
            0.1176798594208934,
            0.2926048213190815,
            0.53724577515845806,
            0.856341748949493,
            1.2489233531762749,
            1.7050749439578008,
            2.2212280052876312,
            2.7982524100880264,
            3.4325759813300887,
            4.1161559323740446,
            4.8405232308594632,
            5.5989579050047329,
            6.3866355868470048,
            7.1996392309499777,
            8.0334179870403446,
            8.8810683346776109,
            9.7319000341340658,
            10.572868052753465,
            11.398902998456789,
            12.219978663904934,
            13.022798623699101,
            13.759698565120564,
        ),
        (
            0.05558234178346292,
            0.13754325020128882,
            0.21011785889429116,
            0.28063716586073567,
            0.35736150657657967,
            0.42578410417105789,
            0.48600692703559517,
            0.54664416969641461,
            0.60678130723102019,
            0.6604440853111514,
            0.70527041126686363,
            0.74234398822439773,
            0.77373913577705944,
            0.80099018885449935,
            0.82428809551764692,
            0.84214702007900855,
            0.85136474363032999,
            0.84792523205329462,
            0.83274598300864211,
            0.82117807605195514,
            0.81833521651172536,
            0.7745025928136291,
            1.4082843190633894,
        ),
    ),
    7: (
        (
            0.017469707081464978,
            0.10324051187183567,
            0.26595608071180871,
            0.49012192350112183,
            0.77360134002335967,
            1.1276288499788019,
            1.5502433693106665,
            2.0311889899411146,
            2.5612609038723337,
            3.1359473377103635,
            3.757197359027352,
            4.42954382572802,
            5.1539181470609847,
            5.926677541898286,
            6.7422415870940116,
            7.5951436016789016,
            8.4807508391387731,
            9.3953002555463083,
            10.335679012408816,
            11.299015217753437,
            12.281715508381076,
            13.275939525171461,
            14.248903501273178,
            15.025840522981904,
            15.683972737789942,
            16.639535363224223,
        ),
        (
            0.046928037545198573,
            0.12594964302789391,
            0.19606015188769746,
            0.25191135500768425,
            0.31764033050142509,
            0.38982278008606697,
            0.45355339860847477,
            0.50675773990254569,
            0.55258419646765078,
            0.5971882509022981,
            0.64619834973346846,
            0.69865536824509433,
            0.74943013085975829,
            0.79512435480134414,
            0.83508269742532737,
            0.86994968238537818,
            0.90064166905590526,
            0.92794508189701619,
            0.95234711869225852,
            0.97376169940648882,
            0.99047433746469138,
            0.99366037162111776,
            0.9258429991369963,
            0.60128087155813903,
            0.85509204521545989,
            1.5470620807616555,
        ),
    ),
    8: (
        (
            0.016804568560130333,
            0.089079800745526877,
            0.21889916211244076,
            0.40493519735625605,
            0.64712622502322503,
            0.94406518558650698,
            1.2936075894422154,
            1.6946959112479218,
            2.1456183116701903,
            2.6434451432157586,
            3.1854633467640507,
            3.7695025571634981,
            4.3930443170149402,
            5.0527672123876428,
            5.7449146611110473,
            6.4658168311493887,
            7.2120797475291614,
            7.9804154813994206,
            8.7673094509381606,
            9.5687483215419729,
            10.38020474216648,
            11.197050825585032,
            12.015348096136391,
            12.832181912593235,
            13.644191218597845,
            14.445487193647272,
            15.230534283032551,
            15.99950630358253,
            16.746970275673867,
            17.46267022046715,
            18.164078803702616,
            19.437977516600725,
        ),
        (
            0.043235386597941121,
            0.1013149822357598,
            0.15801620111047968,
            0.21413936988788421,
            0.26998005214477744,
            0.32349179707482778,
            0.37546859249684728,
            0.42643153591872052,
            0.47488975702056446,
            0.52030751189919355,
            0.56338754221009979,
            0.6042792082498043,
            0.64224238329271377,
            0.6765674284018216,
            0.70711274848948524,
            0.73412930412944799,
            0.75785463584993518,
            0.77823605054337297,
            0.79488371298156402,
            0.8072327414640208,
            0.81489380698379565,
            0.81813181082334041,
            0.81800236562882955,
            0.81515727978521735,
            0.80783934658690804,
            0.79366028859481175,
            0.7766807166543257,
            0.7606106195902399,
            0.73107349536624455,
            0.70538875466786077,
            0.99047488297713215,
            2.0491253995830037,
        ),
    ),
    9: (
        (
            0.015698698118048204,
            0.082557060750640093,
            0.2025093417738317,
            0.37519087400103518,
            0.5997736610905835,
            0.87530936174315177,
            1.2007501848738669,
            1.5746631769282236,
            1.9954160375912295,
            2.4613216811098164,
            2.9704733552150921,
            3.5206767655490161,
            4.1095695411820863,
            4.7347038412454472,
            5.3935137025635553,
            6.0832588006808077,
            6.8010202926713914,
            7.5437438124019094,
            8.3082903410920768,
            9.0914669660596772,
            9.8900302883129854,
            10.700668983956421,
            11.519981968765931,
            12.344480055471053,
            13.170641963163197,
            13.995015434125737,
            14.814254793937851,
            15.624969356432187,
            16.423587910509784,
            17.206708698491575,
            17.971334526037761,
            18.714045968810169,
            19.431638157757231,
            20.121515120963014,
            20.780383023517285,
        ),
        (
            0.040263964170253408,
            0.09343638854946465,
            0.14641750921025171,
            0.19879626021165525,
            0.25021175026227677,
            0.30069310345129502,
            0.34994396179546366,
            0.39760690957199274,
            0.44362201276151048,
            0.48787269882724987,
            0.53006215016577418,
            0.56994941121211529,
            0.60742903035097984,
            0.64241304562626889,
            0.6747499850234816,
            0.70425290759781767,
            0.73076009946413067,
            0.75416324464892359,
            0.7743976209731791,
            0.79141539071122058,
            0.80515979818683092,
            0.81555080881106889,
            0.82249271107074329,
            0.82591463335042681,
            0.82583271557046734,
            0.82235952956027447,
            0.81555822289252677,
            0.80526890137952167,
            0.79139143040992532,
            0.77437293943391561,
            0.75429554156159651,
            0.73053619588581453,
            0.70425417624833353,
            0.67456777583311656,
            1.9093543718559669,
        ),
    ),
}


def _get_evanescent_ggq(digits: int) -> tuple[np.ndarray, np.ndarray]:
    """Return evanescent radial nodes and weights ``(lam, w)`` for ``digits``.

    Uses precomputed generalized Gaussian quadrature for ``2 <= digits <= 9``
    and high-order composite Gauss--Legendre panels for ``digits >= 10`` so
    accuracy holds all the way to :math:`10^{-13}`.
    """
    d = max(2, min(13, int(digits)))
    if d <= 9:
        lam, w = _EVANESCENT_GGQ_TABLE[d]
        return np.asarray(lam, dtype=np.float64), np.asarray(w, dtype=np.float64)
    # High-accuracy composite Gauss-Legendre on [0, lam_max] for tol <= 1e-9.
    lam_max = max(22.0, d * math.log(10.0) + 4.5)
    # Panel width <= 3.5 so J_0(5.66 * lam) is resolved to 1e-14 with 14 nodes/panel.
    n_panels = max(6, math.ceil(lam_max / 3.2))
    n_per = 12 if d <= 10 else 16
    edges = np.linspace(0.0, lam_max, n_panels + 1)
    tg, wg = roots_legendre(n_per)
    lams = []
    ws = []
    for a, b in itertools.pairwise(edges):
        lams.append(0.5 * (b - a) * tg + 0.5 * (a + b))
        ws.append(0.5 * (b - a) * wg)
    return np.concatenate(lams), np.concatenate(ws)


# ---------------------------------------------------------------------------
# 2. Compiled C99 + OpenMP Kernels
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

static inline int _resolve_threads(int num_threads) {
#ifdef _OPENMP
    if (num_threads > 0)
        return num_threads;
    return omp_get_max_threads();
#else
    (void)num_threads;
    return 1;
#endif
}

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

int test_fft_235_3d_c(int n, const double *in_r, const double *in_i, double *out_r,
                      double *out_i, int sign) {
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

int build_octree_3d_c(int32_t n_src, const double *sx, const double *sy,
                      const double *sz, int32_t n_tgt, const double *tx,
                      const double *ty, const double *tz, int32_t same_src_tgt,
                      double root_cx, double root_cy, double root_cz,
                      double root_size, int32_t ncrit, int32_t max_level,
                      int32_t *src_perm, int32_t *tgt_perm, int32_t *out_n_boxes,
                      int32_t *out_n_leaves, int32_t *out_max_level,
                      void **out_tree_ptr) {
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
    *out_tree_ptr = (void *)tree;
    return 0;
}

void export_octree_3d_c(void *tree_ptr, int32_t *parent, int32_t *level,
                        int32_t *ix, int32_t *iy, int32_t *iz, int32_t *children,
                        int32_t *is_leaf, int32_t *src_start, int32_t *src_end,
                        int32_t *tgt_start, int32_t *tgt_end, double *cx,
                        double *cy, double *cz, double *size) {
    Tree3D *tree = (Tree3D *)tree_ptr;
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

void free_octree_3d_c(void *tree_ptr) {
    if (!tree_ptr)
        return;
    Tree3D *tree = (Tree3D *)tree_ptr;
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

void *build_lists_3d_c(void *tree_ptr) {
    Tree3D *tree = (Tree3D *)tree_ptr;
    const Box3D *boxes = tree->boxes;
    const int32_t n = tree->n_boxes;

    /* Build hash map */
    size_t hcap = 16;
    while (hcap < (size_t)n * 3)
        hcap <<= 1;
    HashSlot3D *htab = (HashSlot3D *)malloc(hcap * sizeof(HashSlot3D));
    if (!htab)
        return NULL;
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
        return NULL;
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
    return (void *)L;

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
    return NULL;
}

void get_list_counts_3d_c(void *lists_ptr, int32_t *n1, int32_t *n2, int32_t *n3,
                          int32_t *n4) {
    Lists3D *L = (Lists3D *)lists_ptr;
    *n1 = L->n1;
    *n2 = L->n2;
    *n3 = L->n3;
    *n4 = L->n4;
}

void export_lists_3d_c(void *lists_ptr, int32_t *l1_tgt, int32_t *l1_src,
                       int32_t *l2_tgt, int32_t *l2_src, int32_t *l3_tgt,
                       int32_t *l3_src, int32_t *l4_tgt, int32_t *l4_src) {
    Lists3D *L = (Lists3D *)lists_ptr;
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

void free_lists_3d_c(void *lists_ptr) {
    if (!lists_ptr)
        return;
    Lists3D *L = (Lists3D *)lists_ptr;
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

/* -------------------------------------------------------------------------
 * C. Fast 3D Helmholtz P2P (List 1) & Direct Reference Kernel
 *    Raw kernel: K(x, y) = exp(i k r) / r, r = |x - y|
 *    Dipole: p . grad_y K = (exp(ikr) / r^3) (1 - i k r) (r_vec . p)
 * ------------------------------------------------------------------------- */

static inline void _p2p_pair_accumulate(
    double dx, double dy, double dz, double r2, double kr, double ki, int is_real_k,
    int has_chg, double qr, double qi, int has_dip, double pxr, double pxi,
    double pyr, double pyi, double pzr, double pzi, int pg, double *pr, double *pi,
    double *gxr, double *gxi, double *gyr, double *gyi, double *gzr, double *gzi) {
    const double r = sqrt(r2);
    const double inv_r = 1.0 / r;
    const double inv_r2 = 1.0 / r2;
    double sr, cr;
    _sincos_d(kr * r, &sr, &cr);
    double damp = is_real_k ? inv_r : (exp(-ki * r) * inv_r);
    /* e^{ikr} / r = damp * (cr + i sr) */
    const double er = damp * cr;
    const double ei = damp * sr;

    if (has_chg) {
        *pr += er * qr - ei * qi;
        *pi += er * qi + ei * qr;
        if (pg == 2) {
            /* grad_x (e^{ikr}/r) = (e^{ikr}/r^3) * (i k r - 1) * r_vec
             * i*k*r - 1 = (-ki*r - 1) + i*(kr*r) */
            const double ar = (-ki * r - 1.0) * inv_r2;
            const double ai = (kr * r) * inv_r2;
            const double fr = er * ar - ei * ai;
            const double fi = er * ai + ei * ar;
            const double fqr = fr * qr - fi * qi;
            const double fqi = fr * qi + fi * qr;
            *gxr += fqr * dx;
            *gxi += fqi * dx;
            *gyr += fqr * dy;
            *gyi += fqi * dy;
            *gzr += fqr * dz;
            *gzi += fqi * dz;
        }
    }
    if (has_dip) {
        /* f(r) = (e^{ikr}/r^3) * (1 - i k r) = (e^{ikr}/r) * ((1 + ki*r) -
         * i*(kr*r)) / r^2 */
        const double br = (1.0 + ki * r) * inv_r2;
        const double bi = (-kr * r) * inv_r2;
        const double fr = er * br - ei * bi;
        const double fi = er * bi + ei * br;
        const double rdp_r = dx * pxr + dy * pyr + dz * pzr;
        const double rdp_i = dx * pxi + dy * pyi + dz * pzi;
        *pr += fr * rdp_r - fi * rdp_i;
        *pi += fr * rdp_i + fi * rdp_r;
        if (pg == 2) {
            /* grad_x u_d = f(r) * p + (f'(r)/r) * (r.p) * r
             * f'(r)/r = (e^{ikr}/r^5) * ((k r)^2 - 3(1 - i k r))
             * (k r)^2 = (kr^2 - ki^2)*r^2 + i*(2*kr*ki*r^2) */
            const double inv_r4 = inv_r2 * inv_r2;
            const double kr2_r = (kr * kr - ki * ki) * r2 - 3.0 * (1.0 + ki * r);
            const double kr2_i = (2.0 * kr * ki) * r2 + 3.0 * (kr * r);
            const double dr_ = (er * kr2_r - ei * kr2_i) * inv_r4;
            const double di_ = (er * kr2_i + ei * kr2_r) * inv_r4;
            const double cr_ = dr_ * rdp_r - di_ * rdp_i;
            const double ci_ = dr_ * rdp_i + di_ * rdp_r;
            *gxr += (fr * pxr - fi * pxi) + cr_ * dx;
            *gxi += (fr * pxi + fi * pxr) + ci_ * dx;
            *gyr += (fr * pyr - fi * pyi) + cr_ * dy;
            *gyi += (fr * pyi + fi * pyr) + ci_ * dy;
            *gzr += (fr * pzr - fi * pzi) + cr_ * dz;
            *gzi += (fr * pzi + fi * pzr) + ci_ * dz;
        }
    }
}

void eval_p2p_list1_3d_c(
    int32_t n_tgt_leaves, const int32_t *tgt_leaf_ids, const int32_t *l1_ptr,
    const int32_t *l1_src_boxes, const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end, const double *sx,
    const double *sy, const double *sz, const double *tx, const double *ty,
    const double *tz, int has_chg, const double *cr, const double *ci, int has_dip,
    const double *pxr, const double *pxi, const double *pyr, const double *pyi,
    const double *pzr, const double *pzi, double kr, double ki, int same_src_tgt,
    int pg, int num_threads, double *pot_r, double *pot_i, double *gx_r,
    double *gx_i, double *gy_r, double *gy_i, double *gz_r, double *gz_i) {
    const int nt = _resolve_threads(num_threads);
    const int is_real_k = (ki == 0.0);
    const int fast_chg_p1 = (has_chg && !has_dip && pg == 1 && is_real_k);

#pragma omp parallel for schedule(dynamic, 4) num_threads(nt)
    for (int32_t li = 0; li < n_tgt_leaves; ++li) {
        const int32_t tb = tgt_leaf_ids[li];
        const int32_t ts = tgt_start[tb];
        const int32_t te = tgt_end[tb];
        const int32_t p0 = l1_ptr[li];
        const int32_t p1 = l1_ptr[li + 1];
        if (ts >= te || p0 >= p1)
            continue;

        if (fast_chg_p1) {
            for (int32_t i = ts; i < te; ++i) {
                const double x = tx[i], y = ty[i], z = tz[i];
                double acc_r = 0.0, acc_i = 0.0;
                for (int32_t k = p0; k < p1; ++k) {
                    const int32_t sb = l1_src_boxes[k];
                    const int32_t ss = src_start[sb];
                    const int32_t se = src_end[sb];
                    if (same_src_tgt && sb == tb) {
                        for (int32_t j = ss; j < i; ++j) {
                            const double dx = x - sx[j];
                            const double dy = y - sy[j];
                            const double dz = z - sz[j];
                            const double r2 = dx * dx + dy * dy + dz * dz;
                            if (r2 == 0.0)
                                continue;
                            const double r = sqrt(r2);
                            const double inv_r = 1.0 / r;
                            double s_, c_;
                            _sincos_d(kr * r, &s_, &c_);
                            const double er = c_ * inv_r;
                            const double ei = s_ * inv_r;
                            acc_r += er * cr[j] - ei * ci[j];
                            acc_i += er * ci[j] + ei * cr[j];
                        }
                        for (int32_t j = i + 1; j < se; ++j) {
                            const double dx = x - sx[j];
                            const double dy = y - sy[j];
                            const double dz = z - sz[j];
                            const double r2 = dx * dx + dy * dy + dz * dz;
                            if (r2 == 0.0)
                                continue;
                            const double r = sqrt(r2);
                            const double inv_r = 1.0 / r;
                            double s_, c_;
                            _sincos_d(kr * r, &s_, &c_);
                            const double er = c_ * inv_r;
                            const double ei = s_ * inv_r;
                            acc_r += er * cr[j] - ei * ci[j];
                            acc_i += er * ci[j] + ei * cr[j];
                        }
                    } else {
                        for (int32_t j = ss; j < se; ++j) {
                            const double dx = x - sx[j];
                            const double dy = y - sy[j];
                            const double dz = z - sz[j];
                            const double r2 = dx * dx + dy * dy + dz * dz;
                            if (r2 == 0.0)
                                continue;
                            const double r = sqrt(r2);
                            const double inv_r = 1.0 / r;
                            double s_, c_;
                            _sincos_d(kr * r, &s_, &c_);
                            const double er = c_ * inv_r;
                            const double ei = s_ * inv_r;
                            acc_r += er * cr[j] - ei * ci[j];
                            acc_i += er * ci[j] + ei * cr[j];
                        }
                    }
                }
                pot_r[i] += acc_r;
                pot_i[i] += acc_i;
            }
        } else {
            for (int32_t i = ts; i < te; ++i) {
                const double x = tx[i], y = ty[i], z = tz[i];
                double pr = 0.0, pi = 0.0;
                double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0, gzr = 0.0,
                       gzi = 0.0;
                for (int32_t k = p0; k < p1; ++k) {
                    const int32_t sb = l1_src_boxes[k];
                    const int32_t ss = src_start[sb];
                    const int32_t se = src_end[sb];
                    for (int32_t j = ss; j < se; ++j) {
                        if (same_src_tgt && sb == tb && j == i)
                            continue;
                        const double dx = x - sx[j];
                        const double dy = y - sy[j];
                        const double dz = z - sz[j];
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 == 0.0)
                            continue;
                        _p2p_pair_accumulate(
                            dx, dy, dz, r2, kr, ki, is_real_k, has_chg,
                            has_chg ? cr[j] : 0.0, has_chg ? ci[j] : 0.0, has_dip,
                            has_dip ? pxr[j] : 0.0, has_dip ? pxi[j] : 0.0,
                            has_dip ? pyr[j] : 0.0, has_dip ? pyi[j] : 0.0,
                            has_dip ? pzr[j] : 0.0, has_dip ? pzi[j] : 0.0, pg, &pr,
                            &pi, &gxr, &gxi, &gyr, &gyi, &gzr, &gzi);
                    }
                }
                pot_r[i] += pr;
                pot_i[i] += pi;
                if (pg == 2) {
                    gx_r[i] += gxr;
                    gx_i[i] += gxi;
                    gy_r[i] += gyr;
                    gy_i[i] += gyi;
                    gz_r[i] += gzr;
                    gz_i[i] += gzi;
                }
            }
        }
    }
}

void eval_direct_3d_c(int32_t n_src, const double *sx, const double *sy,
                      const double *sz, int32_t n_tgt, const double *tx,
                      const double *ty, const double *tz, const int32_t *self_skip,
                      int has_chg, const double *cr, const double *ci, int has_dip,
                      const double *pxr, const double *pxi, const double *pyr,
                      const double *pyi, const double *pzr, const double *pzi,
                      double kr, double ki, int pg, int num_threads, double *pot_r,
                      double *pot_i, double *gx_r, double *gx_i, double *gy_r,
                      double *gy_i, double *gz_r, double *gz_i) {
    const int nt = _resolve_threads(num_threads);
    const int is_real_k = (ki == 0.0);
    const int fast_chg_p1 = (has_chg && !has_dip && pg == 1 && is_real_k);

#pragma omp parallel for schedule(static) num_threads(nt)
    for (int32_t i = 0; i < n_tgt; ++i) {
        const double x = tx[i], y = ty[i], z = tz[i];
        const int32_t skip = self_skip ? self_skip[i] : -1;
        if (fast_chg_p1) {
            double acc_r = 0.0, acc_i = 0.0;
            for (int32_t j = 0; j < n_src; ++j) {
                if (j == skip)
                    continue;
                const double dx = x - sx[j];
                const double dy = y - sy[j];
                const double dz = z - sz[j];
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 == 0.0)
                    continue;
                const double r = sqrt(r2);
                const double inv_r = 1.0 / r;
                double s_, c_;
                _sincos_d(kr * r, &s_, &c_);
                const double er = c_ * inv_r;
                const double ei = s_ * inv_r;
                acc_r += er * cr[j] - ei * ci[j];
                acc_i += er * ci[j] + ei * cr[j];
            }
            pot_r[i] = acc_r;
            pot_i[i] = acc_i;
        } else {
            double pr = 0.0, pi = 0.0;
            double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0, gzr = 0.0, gzi = 0.0;
            for (int32_t j = 0; j < n_src; ++j) {
                if (j == skip)
                    continue;
                const double dx = x - sx[j];
                const double dy = y - sy[j];
                const double dz = z - sz[j];
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 == 0.0)
                    continue;
                _p2p_pair_accumulate(dx, dy, dz, r2, kr, ki, is_real_k, has_chg,
                                     has_chg ? cr[j] : 0.0, has_chg ? ci[j] : 0.0,
                                     has_dip, has_dip ? pxr[j] : 0.0,
                                     has_dip ? pxi[j] : 0.0, has_dip ? pyr[j] : 0.0,
                                     has_dip ? pyi[j] : 0.0, has_dip ? pzr[j] : 0.0,
                                     has_dip ? pzi[j] : 0.0, pg, &pr, &pi, &gxr,
                                     &gxi, &gyr, &gyi, &gzr, &gzi);
            }
            pot_r[i] = pr;
            pot_i[i] = pi;
            if (pg == 2) {
                gx_r[i] = gxr;
                gx_i[i] = gxi;
                gy_r[i] = gyr;
                gy_i[i] = gyi;
                gz_r[i] = gzr;
                gz_i[i] = gzi;
            }
        }
    }
}
"""

_C_SOURCE += r"""
/* -------------------------------------------------------------------------
 * D. Low-Frequency Scaled Spherical Harmonics (P2M, L2P, List 3, List 4)
 *    Mode indexing: idx(n, m) = n * n + n + m, 0 <= n <= p, -n <= m <= n
 *    Total modes: (p + 1) * (p + 1)
 * ------------------------------------------------------------------------- */

static inline int _sh_idx(int n, int m) { return n * n + n + m; }

static void _eval_schmidt_pnm(int p, double u, double *P) {
    /* P[n * (p + 1) + m] = tilde_P_n^m(u) for 0 <= m <= n <= p (no CS phase) */
    const int ld = p + 1;
    const double s2 = 1.0 - u * u;
    const double s = (s2 > 0.0) ? sqrt(s2) : 0.0;
    P[0] = 1.0;
    for (int m = 1; m <= p; ++m) {
        double fac = sqrt((double)(2 * m - 1) / (double)(2 * m));
        P[m * ld + m] = fac * s * P[(m - 1) * ld + (m - 1)];
    }
    for (int m = 0; m < p; ++m) {
        P[(m + 1) * ld + m] = sqrt((double)(2 * m + 1)) * u * P[m * ld + m];
        for (int n = m + 2; n <= p; ++n) {
            double denom = sqrt((double)(n * n - m * m));
            double c1 = (double)(2 * n - 1) / denom;
            double c2 = sqrt((double)((n - 1) * (n - 1) - m * m)) / denom;
            P[n * ld + m] = c1 * u * P[(n - 1) * ld + m] - c2 * P[(n - 2) * ld + m];
        }
    }
}

static void _eval_scaled_jn_hat(int p, double zr, double zi, double *jr,
                                double *ji) {
    /* j_hat_n(z) = (2n+1)!! j_n(z) / z^n, accurate for all complex z including z ->
     * 0 */
    const double zabs = hypot(zr, zi);
    const double z2r = zr * zr - zi * zi;
    const double z2i = 2.0 * zr * zi;

    if (zabs < 0.5) {
        for (int n = 0; n <= p; ++n) {
            double tr = 1.0, ti = 0.0;
            double ar = 1.0, ai = 0.0;
            for (int r = 1; r <= 32; ++r) {
                double inv_d = -0.5 / (double)(r * (2 * n + 2 * r + 1));
                double ntr = (tr * z2r - ti * z2i) * inv_d;
                double nti = (tr * z2i + ti * z2r) * inv_d;
                tr = ntr;
                ti = nti;
                ar += tr;
                ai += ti;
                if (fabs(tr) + fabs(ti) < 1e-16 * (fabs(ar) + fabs(ai)))
                    break;
            }
            jr[n] = ar;
            ji[n] = ai;
        }
        return;
    }

    int m_top = p + 25;
    int z_top = (int)ceil(zabs) + 30;
    if (z_top > m_top)
        m_top = z_top;

    /* Backward ratio recurrence: r_n = 1 / (1 - z^2 / ((2n+3)(2n+5)) * r_{n+1}) */
    double rr = 1.0, ri = 0.0;
    /* Store ratios in jr[1..p], ji[1..p] temporarily */
    for (int n = m_top; n >= 0; --n) {
        double sc = 1.0 / (double)((2 * n + 3) * (2 * n + 5));
        double prod_r = (z2r * rr - z2i * ri) * sc;
        double prod_i = (z2r * ri + z2i * rr) * sc;
        double dr = 1.0 - prod_r;
        double di = -prod_i;
        double inv_d2 = 1.0 / (dr * dr + di * di);
        rr = dr * inv_d2;
        ri = -di * inv_d2;
        if (n < p) {
            jr[n + 1] = rr;
            ji[n + 1] = ri;
        }
    }

    /* j_hat_0(z) = sin(z) / z = (sin(zr)cosh(zi) + i cos(zr)sinh(zi)) / (zr + i zi)
     */
    double sin_zr, cos_zr;
    _sincos_d(zr, &sin_zr, &cos_zr);
    double num_r, num_i;
    if (zi == 0.0) {
        num_r = sin_zr;
        num_i = 0.0;
    } else {
        num_r = sin_zr * cosh(zi);
        num_i = cos_zr * sinh(zi);
    }
    double inv_z2 = 1.0 / (zr * zr + zi * zi);
    jr[0] = (num_r * zr + num_i * zi) * inv_z2;
    ji[0] = (num_i * zr - num_r * zi) * inv_z2;

    for (int n = 0; n < p; ++n) {
        double cr = jr[n], ci = ji[n];
        double r_r = jr[n + 1], r_i = ji[n + 1];
        jr[n + 1] = cr * r_r - ci * r_i;
        ji[n + 1] = cr * r_i + ci * r_r;
    }
}

static void _eval_scaled_hn(int p, double r, double kr, double ki, double s,
                            double *hr, double *hi) {
    /* H_n(kr; s) = i k (k s)^n / (2n-1)!! * h_n^(1)(kr) */
    const double inv_r = 1.0 / r;
    double sr, cr;
    _sincos_d(kr * r, &sr, &cr);
    double damp = (ki == 0.0) ? inv_r : (exp(-ki * r) * inv_r);
    hr[0] = damp * cr;
    hi[0] = damp * sr;
    if (p == 0)
        return;

    const double sr_rat = s * inv_r;
    /* 1 - i k r = (1 + ki*r) - i*(kr*r) */
    const double f1r = sr_rat * (1.0 + ki * r);
    const double f1i = sr_rat * (-kr * r);
    hr[1] = f1r * hr[0] - f1i * hi[0];
    hi[1] = f1r * hi[0] + f1i * hr[0];

    const double ks2r = (kr * kr - ki * ki) * s * s;
    const double ks2i = (2.0 * kr * ki) * s * s;
    for (int n = 2; n <= p; ++n) {
        const double sc = 1.0 / (double)((2 * n - 1) * (2 * n - 3));
        const double tr = (ks2r * hr[n - 2] - ks2i * hi[n - 2]) * sc;
        const double ti = (ks2r * hi[n - 2] + ks2i * hr[n - 2]) * sc;
        hr[n] = sr_rat * hr[n - 1] - tr;
        hi[n] = sr_rat * hi[n - 1] - ti;
    }
}

/* Evaluate Psi_tilde_n^m(dx, dy, dz; s) = (r/s)^n j_hat_n(kr) tilde_Y_n^m(r_hat)
 * into out_r, out_i of size (p+1)^2 */
static void _eval_psi_tilde_point(int p, double dx, double dy, double dz, double kr,
                                  double ki, double s, double *P_buf,
                                  double *jr_buf, double *ji_buf, double *cm_buf,
                                  double *sm_buf, double *out_r, double *out_i) {
    const double r = sqrt(dx * dx + dy * dy + dz * dz);
    const double u = (r > 0.0) ? (dz / r) : 1.0;
    const double rho = hypot(dx, dy);
    const double cphi = (rho > 0.0) ? (dx / rho) : 1.0;
    const double sphi = (rho > 0.0) ? (dy / rho) : 0.0;

    cm_buf[0] = 1.0;
    sm_buf[0] = 0.0;
    for (int m = 1; m <= p; ++m) {
        cm_buf[m] = cm_buf[m - 1] * cphi - sm_buf[m - 1] * sphi;
        sm_buf[m] = sm_buf[m - 1] * cphi + cm_buf[m - 1] * sphi;
    }

    _eval_schmidt_pnm(p, u, P_buf);
    _eval_scaled_jn_hat(p, kr * r, ki * r, jr_buf, ji_buf);

    const int ld = p + 1;
    const double inv_s = 1.0 / s;
    double rp = 1.0;
    for (int n = 0; n <= p; ++n) {
        const double fr = rp * jr_buf[n];
        const double fi = rp * ji_buf[n];
        const int base = n * n + n;
        const double p0 = P_buf[n * ld];
        out_r[base] = fr * p0;
        out_i[base] = fi * p0;
        for (int m = 1; m <= n; ++m) {
            const double pm = P_buf[n * ld + m];
            const double ar = fr * pm;
            const double ai = fi * pm;
            const double cm = cm_buf[m];
            const double sm = sm_buf[m];
            /* +m: (ar + i ai)(cm + i sm) */
            out_r[base + m] = ar * cm - ai * sm;
            out_i[base + m] = ar * sm + ai * cm;
            /* -m: (ar + i ai)(cm - i sm) */
            out_r[base - m] = ar * cm + ai * sm;
            out_i[base - m] = ai * cm - ar * sm;
        }
        rp *= r * inv_s;
    }
}

static void _eval_phi_tilde_point(int p, double dx, double dy, double dz, double kr,
                                  double ki, double s, double *P_buf,
                                  double *hr_buf, double *hi_buf, double *cm_buf,
                                  double *sm_buf, double *out_r, double *out_i) {
    const double r = sqrt(dx * dx + dy * dy + dz * dz);
    const double u = dz / r;
    const double rho = hypot(dx, dy);
    const double cphi = (rho > 0.0) ? (dx / rho) : 1.0;
    const double sphi = (rho > 0.0) ? (dy / rho) : 0.0;

    cm_buf[0] = 1.0;
    sm_buf[0] = 0.0;
    for (int m = 1; m <= p; ++m) {
        cm_buf[m] = cm_buf[m - 1] * cphi - sm_buf[m - 1] * sphi;
        sm_buf[m] = sm_buf[m - 1] * cphi + cm_buf[m - 1] * sphi;
    }

    _eval_schmidt_pnm(p, u, P_buf);
    _eval_scaled_hn(p, r, kr, ki, s, hr_buf, hi_buf);

    const int ld = p + 1;
    for (int n = 0; n <= p; ++n) {
        const double fr = hr_buf[n];
        const double fi = hi_buf[n];
        const int base = n * n + n;
        const double p0 = P_buf[n * ld];
        out_r[base] = fr * p0;
        out_i[base] = fi * p0;
        for (int m = 1; m <= n; ++m) {
            const double pm = P_buf[n * ld + m];
            const double ar = fr * pm;
            const double ai = fi * pm;
            const double cm = cm_buf[m];
            const double sm = sm_buf[m];
            out_r[base + m] = ar * cm - ai * sm;
            out_i[base + m] = ar * sm + ai * cm;
            out_r[base - m] = ar * cm + ai * sm;
            out_i[base - m] = ai * cm - ar * sm;
        }
    }
}

/* Exact singularity-free modal derivative of Psi_tilde (kind=0) or Phi_tilde
 * (kind=1): Given moments A(n, m) for n <= p+1 (in Psi/Phi basis, NOT flipped),
 * compute (Dx A, Dy A, Dz A) at (n, m) for n <= p. */
static void _apply_modal_deriv(int p, int kind, double kr, double ki, double s,
                               const double *ar, const double *ai, double *dxr,
                               double *dxi, double *dyr, double *dyi, double *dzr,
                               double *dzi) {
    const double inv_s = 1.0 / s;
    const double ks2r = (kr * kr - ki * ki) * s * s;
    const double ks2i = (2.0 * kr * ki) * s * s;

    for (int n = 0; n <= p; ++n) {
        double cdn_r, cdn_i, cup_r, cup_i;
        if (kind == 0) {
            /* Psi_tilde */
            cdn_r = inv_s;
            cdn_i = 0.0;
            double sc = inv_s / (double)((2 * n + 1) * (2 * n + 3));
            cup_r = ks2r * sc;
            cup_i = ks2i * sc;
        } else {
            /* Phi_tilde */
            if (n >= 1) {
                double sc = inv_s / (double)((2 * n - 1) * (2 * n + 1));
                cdn_r = ks2r * sc;
                cdn_i = ks2i * sc;
            } else {
                cdn_r = 0.0;
                cdn_i = 0.0;
            }
            cup_r = inv_s;
            cup_i = 0.0;
        }

        for (int m = -n; m <= n; ++m) {
            const int idx = _sh_idx(n, m);

            /* dz */
            double zr = 0.0, zi = 0.0;
            if (n >= 1 && abs(m) <= n - 1) {
                double w = sqrt((double)(n * n - m * m));
                int id_dn = _sh_idx(n - 1, m);
                zr += w * (cdn_r * ar[id_dn] - cdn_i * ai[id_dn]);
                zi += w * (cdn_r * ai[id_dn] + cdn_i * ar[id_dn]);
            }
            {
                double w = sqrt((double)((n + 1) * (n + 1) - m * m));
                int id_up = _sh_idx(n + 1, m);
                zr -= w * (cup_r * ar[id_up] - cup_i * ai[id_up]);
                zi -= w * (cup_r * ai[id_up] + cup_i * ar[id_up]);
            }
            dzr[idx] = zr;
            dzi[idx] = zi;

            /* d_plus = dx + i dy (shifts m -> m + 1) */
            double a_dn, a_up;
            if (m >= 0) {
                int v = (n - m - 1) * (n - m);
                a_dn = (v > 0) ? -sqrt((double)v) : 0.0;
                a_up = sqrt((double)((n + m + 1) * (n + m + 2)));
            } else {
                int mm = -m;
                a_dn = sqrt((double)((n + mm - 1) * (n + mm)));
                a_up = -sqrt((double)((n - mm + 1) * (n - mm + 2)));
            }
            double dpr = 0.0, dpi = 0.0;
            if (n >= 1 && abs(m + 1) <= n - 1 && a_dn != 0.0) {
                int id_dn = _sh_idx(n - 1, m + 1);
                dpr += a_dn * (cdn_r * ar[id_dn] - cdn_i * ai[id_dn]);
                dpi += a_dn * (cdn_r * ai[id_dn] + cdn_i * ar[id_dn]);
            }
            {
                int id_up = _sh_idx(n + 1, m + 1);
                dpr -= a_up * (cup_r * ar[id_up] - cup_i * ai[id_up]);
                dpi -= a_up * (cup_r * ai[id_up] + cup_i * ar[id_up]);
            }

            /* d_minus = dx - i dy (shifts m -> m - 1) */
            double b_dn, b_up;
            if (m <= 0) {
                int mm = -m;
                int v = (n - mm - 1) * (n - mm);
                b_dn = (v > 0) ? -sqrt((double)v) : 0.0;
                b_up = sqrt((double)((n + mm + 1) * (n + mm + 2)));
            } else {
                b_dn = sqrt((double)((n + m - 1) * (n + m)));
                b_up = -sqrt((double)((n - m + 1) * (n - m + 2)));
            }
            double dmr = 0.0, dmi = 0.0;
            if (n >= 1 && abs(m - 1) <= n - 1 && b_dn != 0.0) {
                int id_dn = _sh_idx(n - 1, m - 1);
                dmr += b_dn * (cdn_r * ar[id_dn] - cdn_i * ai[id_dn]);
                dmi += b_dn * (cdn_r * ai[id_dn] + cdn_i * ar[id_dn]);
            }
            {
                int id_up = _sh_idx(n + 1, m - 1);
                dmr -= b_up * (cup_r * ar[id_up] - cup_i * ai[id_up]);
                dmi -= b_up * (cup_r * ai[id_up] + cup_i * ar[id_up]);
            }

            dxr[idx] = 0.5 * (dpr + dmr);
            dxi[idx] = 0.5 * (dpi + dmi);
            /* dy = -0.5i * (dp - dm) = 0.5 * ((dpi - dmi) - i*(dpr - dmr)) */
            dyr[idx] = 0.5 * (dpi - dmi);
            dyi[idx] = -0.5 * (dpr - dmr);
        }
    }
}

/* Adjoint (transpose, unconjugated) of _apply_modal_deriv:
 * Given coefficients C(n, m) for n <= p, computes C_x, C_y, C_z for n <= p+1
 * such that sum_{n<=p} C * grad(Basis) == sum_{n<=p+1} (C_x, C_y, C_z) * Basis. */
static void _apply_modal_deriv_transpose(int p, int kind, double kr, double ki,
                                         double s, const double *cr,
                                         const double *ci, double *cxr, double *cxi,
                                         double *cyr, double *cyi, double *czr,
                                         double *czi) {
    const int nmodes1 = (p + 2) * (p + 2);
    memset(cxr, 0, (size_t)nmodes1 * sizeof(double));
    memset(cxi, 0, (size_t)nmodes1 * sizeof(double));
    memset(cyr, 0, (size_t)nmodes1 * sizeof(double));
    memset(cyi, 0, (size_t)nmodes1 * sizeof(double));
    memset(czr, 0, (size_t)nmodes1 * sizeof(double));
    memset(czi, 0, (size_t)nmodes1 * sizeof(double));

    const double inv_s = 1.0 / s;
    const double ks2r = (kr * kr - ki * ki) * s * s;
    const double ks2i = (2.0 * kr * ki) * s * s;

    for (int n = 0; n <= p; ++n) {
        double cdn_r, cdn_i, cup_r, cup_i;
        if (kind == 0) {
            cdn_r = inv_s;
            cdn_i = 0.0;
            double sc = inv_s / (double)((2 * n + 1) * (2 * n + 3));
            cup_r = ks2r * sc;
            cup_i = ks2i * sc;
        } else {
            if (n >= 1) {
                double sc = inv_s / (double)((2 * n - 1) * (2 * n + 1));
                cdn_r = ks2r * sc;
                cdn_i = ks2i * sc;
            } else {
                cdn_r = 0.0;
                cdn_i = 0.0;
            }
            cup_r = inv_s;
            cup_i = 0.0;
        }

        for (int m = -n; m <= n; ++m) {
            const int idx = _sh_idx(n, m);
            const double vr = cr[idx], vi = ci[idx];
            if (vr == 0.0 && vi == 0.0)
                continue;

            const double dn_r = cdn_r * vr - cdn_i * vi;
            const double dn_i = cdn_r * vi + cdn_i * vr;
            const double up_r = cup_r * vr - cup_i * vi;
            const double up_i = cup_r * vi + cup_i * vr;

            /* dz */
            if (n >= 1 && abs(m) <= n - 1) {
                double w = sqrt((double)(n * n - m * m));
                int id = _sh_idx(n - 1, m);
                czr[id] += w * dn_r;
                czi[id] += w * dn_i;
            }
            {
                double w = sqrt((double)((n + 1) * (n + 1) - m * m));
                int id = _sh_idx(n + 1, m);
                czr[id] -= w * up_r;
                czi[id] -= w * up_i;
            }

            /* dp contributes +0.5 to dx and -0.5i to dy:
             * -0.5i * (r + i*i_) = 0.5*i_ - 0.5i*r */
            double a_dn, a_up;
            if (m >= 0) {
                int v = (n - m - 1) * (n - m);
                a_dn = (v > 0) ? -sqrt((double)v) : 0.0;
                a_up = sqrt((double)((n + m + 1) * (n + m + 2)));
            } else {
                int mm = -m;
                a_dn = sqrt((double)((n + mm - 1) * (n + mm)));
                a_up = -sqrt((double)((n - mm + 1) * (n - mm + 2)));
            }
            if (n >= 1 && abs(m + 1) <= n - 1 && a_dn != 0.0) {
                int id = _sh_idx(n - 1, m + 1);
                double tr = 0.5 * a_dn * dn_r, ti = 0.5 * a_dn * dn_i;
                cxr[id] += tr;
                cxi[id] += ti;
                cyr[id] += ti;
                cyi[id] -= tr;
            }
            {
                int id = _sh_idx(n + 1, m + 1);
                double tr = -0.5 * a_up * up_r, ti = -0.5 * a_up * up_i;
                cxr[id] += tr;
                cxi[id] += ti;
                cyr[id] += ti;
                cyi[id] -= tr;
            }

            /* dm contributes +0.5 to dx and +0.5i to dy:
             * +0.5i * (r + i*i_) = -0.5*i_ + 0.5i*r */
            double b_dn, b_up;
            if (m <= 0) {
                int mm = -m;
                int v = (n - mm - 1) * (n - mm);
                b_dn = (v > 0) ? -sqrt((double)v) : 0.0;
                b_up = sqrt((double)((n + mm + 1) * (n + mm + 2)));
            } else {
                b_dn = sqrt((double)((n + m - 1) * (n + m)));
                b_up = -sqrt((double)((n - m + 1) * (n - m + 2)));
            }
            if (n >= 1 && abs(m - 1) <= n - 1 && b_dn != 0.0) {
                int id = _sh_idx(n - 1, m - 1);
                double tr = 0.5 * b_dn * dn_r, ti = 0.5 * b_dn * dn_i;
                cxr[id] += tr;
                cxi[id] += ti;
                cyr[id] -= ti;
                cyi[id] += tr;
            }
            {
                int id = _sh_idx(n + 1, m - 1);
                double tr = -0.5 * b_up * up_r, ti = -0.5 * b_up * up_i;
                cxr[id] += tr;
                cxi[id] += ti;
                cyr[id] -= ti;
                cyi[id] += tr;
            }
        }
    }
}

int eval_p2m_low_3d_c(int32_t n_leaves, const int32_t *leaf_box_ids,
                      const int32_t *leaf_loc_ids, const int32_t *src_start,
                      const int32_t *src_end, const double *cx, const double *cy,
                      const double *cz, const double *sx, const double *sy,
                      const double *sz, int has_chg, const double *cr,
                      const double *ci, int has_dip, const double *pxr,
                      const double *pxi, const double *pyr, const double *pyi,
                      const double *pzr, const double *pzi, double kr, double ki,
                      int p, double rscale, int num_threads, double *m_r,
                      double *m_i) {
    const int nt = _resolve_threads(num_threads);
    const int nmodes = (p + 1) * (p + 1);
    const int p1 = has_dip ? (p + 1) : p;
    const int nmodes1 = (p1 + 1) * (p1 + 1);
    int alloc_err = 0;

#pragma omp parallel num_threads(nt)
    {
        double *P_buf =
            (double *)malloc((size_t)(p1 + 1) * (p1 + 1) * sizeof(double));
        double *jr = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *ji = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *cm = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *sm = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *psi_r = (double *)malloc((size_t)nmodes1 * sizeof(double));
        double *psi_i = (double *)malloc((size_t)nmodes1 * sizeof(double));
        double *axr =
            has_dip ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *axi =
            has_dip ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *ayr =
            has_dip ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *ayi =
            has_dip ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *azr =
            has_dip ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *azi =
            has_dip ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *dxr =
            has_dip ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;
        double *dxi =
            has_dip ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;
        double *dyr =
            has_dip ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;
        double *dyi =
            has_dip ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;
        double *dzr =
            has_dip ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;
        double *dzi =
            has_dip ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;

        if (!P_buf || !jr || !ji || !cm || !sm || !psi_r || !psi_i ||
            (has_dip && (!axr || !axi || !ayr || !ayi || !azr || !azi || !dxr ||
                         !dxi || !dyr || !dyi || !dzr || !dzi))) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
#pragma omp for schedule(dynamic, 4)
            for (int32_t li = 0; li < n_leaves; ++li) {
                const int32_t b = leaf_box_ids[li];
                const int32_t ss = src_start[b];
                const int32_t se = src_end[b];
                if (ss >= se)
                    continue;
                const int32_t loc = leaf_loc_ids[li];
                double *mr = m_r + (size_t)loc * nmodes;
                double *mi = m_i + (size_t)loc * nmodes;
                const double bx = cx[b], by = cy[b], bz = cz[b];

                if (has_dip) {
                    memset(axr, 0, (size_t)nmodes1 * sizeof(double));
                    memset(axi, 0, (size_t)nmodes1 * sizeof(double));
                    memset(ayr, 0, (size_t)nmodes1 * sizeof(double));
                    memset(ayi, 0, (size_t)nmodes1 * sizeof(double));
                    memset(azr, 0, (size_t)nmodes1 * sizeof(double));
                    memset(azi, 0, (size_t)nmodes1 * sizeof(double));
                }

                for (int32_t j = ss; j < se; ++j) {
                    _eval_psi_tilde_point(p1, sx[j] - bx, sy[j] - by, sz[j] - bz,
                                          kr, ki, rscale, P_buf, jr, ji, cm, sm,
                                          psi_r, psi_i);
                    if (has_chg) {
                        const double qr = cr[j], qi = ci[j];
                        for (int n = 0; n <= p; ++n) {
                            const int base = n * n + n;
                            for (int m = -n; m <= n; ++m) {
                                /* M_tilde(n, m) += q * Psi_tilde(n, -m) */
                                const double pr = psi_r[base - m];
                                const double pi = psi_i[base - m];
                                mr[base + m] += qr * pr - qi * pi;
                                mi[base + m] += qr * pi + qi * pr;
                            }
                        }
                    }
                    if (has_dip) {
                        const double x0 = pxr[j], x1 = pxi[j];
                        const double y0 = pyr[j], y1 = pyi[j];
                        const double z0 = pzr[j], z1 = pzi[j];
                        for (int k = 0; k < nmodes1; ++k) {
                            const double pr = psi_r[k], pi = psi_i[k];
                            axr[k] += x0 * pr - x1 * pi;
                            axi[k] += x0 * pi + x1 * pr;
                            ayr[k] += y0 * pr - y1 * pi;
                            ayi[k] += y0 * pi + y1 * pr;
                            azr[k] += z0 * pr - z1 * pi;
                            azi[k] += z0 * pi + z1 * pr;
                        }
                    }
                }

                if (has_dip) {
                    /* Apply Dx to ax, Dy to ay, Dz to az and scatter (n, -m) ->
                     * M(n, m) */
                    _apply_modal_deriv(p, 0, kr, ki, rscale, axr, axi, dxr, dxi,
                                       dyr, dyi, dzr, dzi);
                    for (int n = 0; n <= p; ++n) {
                        const int base = n * n + n;
                        for (int m = -n; m <= n; ++m) {
                            mr[base + m] += dxr[base - m];
                            mi[base + m] += dxi[base - m];
                        }
                    }
                    _apply_modal_deriv(p, 0, kr, ki, rscale, ayr, ayi, dxr, dxi,
                                       dyr, dyi, dzr, dzi);
                    for (int n = 0; n <= p; ++n) {
                        const int base = n * n + n;
                        for (int m = -n; m <= n; ++m) {
                            mr[base + m] += dyr[base - m];
                            mi[base + m] += dyi[base - m];
                        }
                    }
                    _apply_modal_deriv(p, 0, kr, ki, rscale, azr, azi, dxr, dxi,
                                       dyr, dyi, dzr, dzi);
                    for (int n = 0; n <= p; ++n) {
                        const int base = n * n + n;
                        for (int m = -n; m <= n; ++m) {
                            mr[base + m] += dzr[base - m];
                            mi[base + m] += dzi[base - m];
                        }
                    }
                }
            }
        }
        free(P_buf);
        free(jr);
        free(ji);
        free(cm);
        free(sm);
        free(psi_r);
        free(psi_i);
        free(axr);
        free(axi);
        free(ayr);
        free(ayi);
        free(azr);
        free(azi);
        free(dxr);
        free(dxi);
        free(dyr);
        free(dyi);
        free(dzr);
        free(dzi);
    }
    return alloc_err ? -1 : 0;
}

int eval_l2p_low_3d_c(int32_t n_leaves, const int32_t *leaf_box_ids,
                      const int32_t *leaf_loc_ids, const int32_t *tgt_start,
                      const int32_t *tgt_end, const double *cx, const double *cy,
                      const double *cz, const double *tx, const double *ty,
                      const double *tz, double kr, double ki, int p, double rscale,
                      int pg, int num_threads, const double *l_r, const double *l_i,
                      double *pot_r, double *pot_i, double *gx_r, double *gx_i,
                      double *gy_r, double *gy_i, double *gz_r, double *gz_i) {
    const int nt = _resolve_threads(num_threads);
    const int nmodes = (p + 1) * (p + 1);
    const int p1 = (pg == 2) ? (p + 1) : p;
    const int nmodes1 = (p1 + 1) * (p1 + 1);
    int alloc_err = 0;

#pragma omp parallel num_threads(nt)
    {
        double *P_buf =
            (double *)malloc((size_t)(p1 + 1) * (p1 + 1) * sizeof(double));
        double *jr = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *ji = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *cm = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *sm = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *psi_r = (double *)malloc((size_t)nmodes1 * sizeof(double));
        double *psi_i = (double *)malloc((size_t)nmodes1 * sizeof(double));
        double *lxr =
            (pg == 2) ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *lxi =
            (pg == 2) ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *lyr =
            (pg == 2) ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *lyi =
            (pg == 2) ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *lzr =
            (pg == 2) ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *lzi =
            (pg == 2) ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;

        if (!P_buf || !jr || !ji || !cm || !sm || !psi_r || !psi_i ||
            (pg == 2 && (!lxr || !lxi || !lyr || !lyi || !lzr || !lzi))) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
#pragma omp for schedule(dynamic, 4)
            for (int32_t li = 0; li < n_leaves; ++li) {
                const int32_t b = leaf_box_ids[li];
                const int32_t ts = tgt_start[b];
                const int32_t te = tgt_end[b];
                if (ts >= te)
                    continue;
                const int32_t loc = leaf_loc_ids[li];
                const double *lr = l_r + (size_t)loc * nmodes;
                const double *li_ = l_i + (size_t)loc * nmodes;
                const double bx = cx[b], by = cy[b], bz = cz[b];

                if (pg == 2) {
                    _apply_modal_deriv_transpose(p, 0, kr, ki, rscale, lr, li_, lxr,
                                                 lxi, lyr, lyi, lzr, lzi);
                }

                for (int32_t i = ts; i < te; ++i) {
                    _eval_psi_tilde_point(p1, tx[i] - bx, ty[i] - by, tz[i] - bz,
                                          kr, ki, rscale, P_buf, jr, ji, cm, sm,
                                          psi_r, psi_i);
                    double pr = 0.0, pi = 0.0;
                    for (int k = 0; k < nmodes; ++k) {
                        pr += lr[k] * psi_r[k] - li_[k] * psi_i[k];
                        pi += lr[k] * psi_i[k] + li_[k] * psi_r[k];
                    }
                    pot_r[i] += pr;
                    pot_i[i] += pi;

                    if (pg == 2) {
                        double xr = 0.0, xi = 0.0, yr = 0.0, yi = 0.0, zr = 0.0,
                               zi = 0.0;
                        for (int k = 0; k < nmodes1; ++k) {
                            const double wr = psi_r[k], wi = psi_i[k];
                            xr += lxr[k] * wr - lxi[k] * wi;
                            xi += lxr[k] * wi + lxi[k] * wr;
                            yr += lyr[k] * wr - lyi[k] * wi;
                            yi += lyr[k] * wi + lyi[k] * wr;
                            zr += lzr[k] * wr - lzi[k] * wi;
                            zi += lzr[k] * wi + lzi[k] * wr;
                        }
                        gx_r[i] += xr;
                        gx_i[i] += xi;
                        gy_r[i] += yr;
                        gy_i[i] += yi;
                        gz_r[i] += zr;
                        gz_i[i] += zi;
                    }
                }
            }
        }
        free(P_buf);
        free(jr);
        free(ji);
        free(cm);
        free(sm);
        free(psi_r);
        free(psi_i);
        free(lxr);
        free(lxi);
        free(lyr);
        free(lyi);
        free(lzr);
        free(lzi);
    }
    return alloc_err ? -1 : 0;
}

/* List 3 (M2P) from low-frequency source boxes at one level to target leaves */
int eval_list3_low_3d_c(int32_t n_tgt_leaves, const int32_t *tgt_leaf_ids,
                        const int32_t *l3_ptr, const int32_t *l3_src_box_ids,
                        const int32_t *l3_src_loc_ids, const int32_t *tgt_start,
                        const int32_t *tgt_end, const double *cx, const double *cy,
                        const double *cz, const double *tx, const double *ty,
                        const double *tz, double kr, double ki, int p,
                        double rscale, int pg, int num_threads, const double *m_r,
                        const double *m_i, double *pot_r, double *pot_i,
                        double *gx_r, double *gx_i, double *gy_r, double *gy_i,
                        double *gz_r, double *gz_i) {
    const int nt = _resolve_threads(num_threads);
    const int nmodes = (p + 1) * (p + 1);
    const int p1 = (pg == 2) ? (p + 1) : p;
    const int nmodes1 = (p1 + 1) * (p1 + 1);
    int alloc_err = 0;

#pragma omp parallel num_threads(nt)
    {
        double *P_buf =
            (double *)malloc((size_t)(p1 + 1) * (p1 + 1) * sizeof(double));
        double *hr = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *hi = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *cm = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *sm = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *phi_r = (double *)malloc((size_t)nmodes1 * sizeof(double));
        double *phi_i = (double *)malloc((size_t)nmodes1 * sizeof(double));
        double *mxr =
            (pg == 2) ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *mxi =
            (pg == 2) ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *myr =
            (pg == 2) ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *myi =
            (pg == 2) ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *mzr =
            (pg == 2) ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *mzi =
            (pg == 2) ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;

        if (!P_buf || !hr || !hi || !cm || !sm || !phi_r || !phi_i ||
            (pg == 2 && (!mxr || !mxi || !myr || !myi || !mzr || !mzi))) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
#pragma omp for schedule(dynamic, 2)
            for (int32_t ti = 0; ti < n_tgt_leaves; ++ti) {
                const int32_t tb = tgt_leaf_ids[ti];
                const int32_t ts = tgt_start[tb];
                const int32_t te = tgt_end[tb];
                const int32_t p0 = l3_ptr[ti];
                const int32_t p1_ = l3_ptr[ti + 1];
                if (ts >= te || p0 >= p1_)
                    continue;

                for (int32_t e = p0; e < p1_; ++e) {
                    const int32_t sb = l3_src_box_ids[e];
                    const int32_t sloc = l3_src_loc_ids[e];
                    const double bx = cx[sb], by = cy[sb], bz = cz[sb];
                    const double *mr = m_r + (size_t)sloc * nmodes;
                    const double *mi = m_i + (size_t)sloc * nmodes;

                    if (pg == 2) {
                        _apply_modal_deriv_transpose(p, 1, kr, ki, rscale, mr, mi,
                                                     mxr, mxi, myr, myi, mzr, mzi);
                    }

                    for (int32_t i = ts; i < te; ++i) {
                        _eval_phi_tilde_point(p1, tx[i] - bx, ty[i] - by,
                                              tz[i] - bz, kr, ki, rscale, P_buf, hr,
                                              hi, cm, sm, phi_r, phi_i);
                        double pr = 0.0, pi = 0.0;
                        for (int k = 0; k < nmodes; ++k) {
                            pr += mr[k] * phi_r[k] - mi[k] * phi_i[k];
                            pi += mr[k] * phi_i[k] + mi[k] * phi_r[k];
                        }
                        pot_r[i] += pr;
                        pot_i[i] += pi;

                        if (pg == 2) {
                            double xr = 0.0, xi = 0.0, yr = 0.0, yi = 0.0, zr = 0.0,
                                   zi = 0.0;
                            for (int k = 0; k < nmodes1; ++k) {
                                const double wr = phi_r[k], wi = phi_i[k];
                                xr += mxr[k] * wr - mxi[k] * wi;
                                xi += mxr[k] * wi + mxi[k] * wr;
                                yr += myr[k] * wr - myi[k] * wi;
                                yi += myr[k] * wi + myi[k] * wr;
                                zr += mzr[k] * wr - mzi[k] * wi;
                                zi += mzr[k] * wi + mzi[k] * wr;
                            }
                            gx_r[i] += xr;
                            gx_i[i] += xi;
                            gy_r[i] += yr;
                            gy_i[i] += yi;
                            gz_r[i] += zr;
                            gz_i[i] += zi;
                        }
                    }
                }
            }
        }
        free(P_buf);
        free(hr);
        free(hi);
        free(cm);
        free(sm);
        free(phi_r);
        free(phi_i);
        free(mxr);
        free(mxi);
        free(myr);
        free(myi);
        free(mzr);
        free(mzi);
    }
    return alloc_err ? -1 : 0;
}

/* List 4 (P2L) from coarser source leaves into low-frequency target boxes at one
 * level */
int eval_list4_low_3d_c(int32_t n_tgt_boxes, const int32_t *tgt_box_ids,
                        const int32_t *tgt_loc_ids, const int32_t *l4_ptr,
                        const int32_t *l4_src_box_ids, const int32_t *src_start,
                        const int32_t *src_end, const double *cx, const double *cy,
                        const double *cz, const double *sx, const double *sy,
                        const double *sz, int has_chg, const double *cr,
                        const double *ci, int has_dip, const double *pxr,
                        const double *pxi, const double *pyr, const double *pyi,
                        const double *pzr, const double *pzi, double kr, double ki,
                        int p, double rscale, int num_threads, double *l_r,
                        double *l_i) {
    const int nt = _resolve_threads(num_threads);
    const int nmodes = (p + 1) * (p + 1);
    const int p1 = has_dip ? (p + 1) : p;
    const int nmodes1 = (p1 + 1) * (p1 + 1);
    int alloc_err = 0;

#pragma omp parallel num_threads(nt)
    {
        double *P_buf =
            (double *)malloc((size_t)(p1 + 1) * (p1 + 1) * sizeof(double));
        double *hr = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *hi = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *cm = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *sm = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *phi_r = (double *)malloc((size_t)nmodes1 * sizeof(double));
        double *phi_i = (double *)malloc((size_t)nmodes1 * sizeof(double));
        double *axr =
            has_dip ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *axi =
            has_dip ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *ayr =
            has_dip ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *ayi =
            has_dip ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *azr =
            has_dip ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *azi =
            has_dip ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *dxr =
            has_dip ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;
        double *dxi =
            has_dip ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;
        double *dyr =
            has_dip ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;
        double *dyi =
            has_dip ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;
        double *dzr =
            has_dip ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;
        double *dzi =
            has_dip ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;

        if (!P_buf || !hr || !hi || !cm || !sm || !phi_r || !phi_i ||
            (has_dip && (!axr || !axi || !ayr || !ayi || !azr || !azi || !dxr ||
                         !dxi || !dyr || !dyi || !dzr || !dzi))) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
#pragma omp for schedule(dynamic, 2)
            for (int32_t ti = 0; ti < n_tgt_boxes; ++ti) {
                const int32_t p0 = l4_ptr[ti];
                const int32_t p1_ = l4_ptr[ti + 1];
                if (p0 >= p1_)
                    continue;
                const int32_t tb = tgt_box_ids[ti];
                const int32_t tloc = tgt_loc_ids[ti];
                const double bx = cx[tb], by = cy[tb], bz = cz[tb];
                double *lr = l_r + (size_t)tloc * nmodes;
                double *li_ = l_i + (size_t)tloc * nmodes;

                if (has_dip) {
                    memset(axr, 0, (size_t)nmodes1 * sizeof(double));
                    memset(axi, 0, (size_t)nmodes1 * sizeof(double));
                    memset(ayr, 0, (size_t)nmodes1 * sizeof(double));
                    memset(ayi, 0, (size_t)nmodes1 * sizeof(double));
                    memset(azr, 0, (size_t)nmodes1 * sizeof(double));
                    memset(azi, 0, (size_t)nmodes1 * sizeof(double));
                }

                for (int32_t e = p0; e < p1_; ++e) {
                    const int32_t sb = l4_src_box_ids[e];
                    const int32_t ss = src_start[sb];
                    const int32_t se = src_end[sb];
                    for (int32_t j = ss; j < se; ++j) {
                        _eval_phi_tilde_point(p1, sx[j] - bx, sy[j] - by,
                                              sz[j] - bz, kr, ki, rscale, P_buf, hr,
                                              hi, cm, sm, phi_r, phi_i);
                        if (has_chg) {
                            const double qr = cr[j], qi = ci[j];
                            for (int n = 0; n <= p; ++n) {
                                const int base = n * n + n;
                                for (int m = -n; m <= n; ++m) {
                                    const double pr = phi_r[base - m];
                                    const double pi = phi_i[base - m];
                                    lr[base + m] += qr * pr - qi * pi;
                                    li_[base + m] += qr * pi + qi * pr;
                                }
                            }
                        }
                        if (has_dip) {
                            const double x0 = pxr[j], x1 = pxi[j];
                            const double y0 = pyr[j], y1 = pyi[j];
                            const double z0 = pzr[j], z1 = pzi[j];
                            for (int k = 0; k < nmodes1; ++k) {
                                const double pr = phi_r[k], pi = phi_i[k];
                                axr[k] += x0 * pr - x1 * pi;
                                axi[k] += x0 * pi + x1 * pr;
                                ayr[k] += y0 * pr - y1 * pi;
                                ayi[k] += y0 * pi + y1 * pr;
                                azr[k] += z0 * pr - z1 * pi;
                                azi[k] += z0 * pi + z1 * pr;
                            }
                        }
                    }
                }

                if (has_dip) {
                    _apply_modal_deriv(p, 1, kr, ki, rscale, axr, axi, dxr, dxi,
                                       dyr, dyi, dzr, dzi);
                    for (int n = 0; n <= p; ++n) {
                        const int base = n * n + n;
                        for (int m = -n; m <= n; ++m) {
                            lr[base + m] += dxr[base - m];
                            li_[base + m] += dxi[base - m];
                        }
                    }
                    _apply_modal_deriv(p, 1, kr, ki, rscale, ayr, ayi, dxr, dxi,
                                       dyr, dyi, dzr, dzi);
                    for (int n = 0; n <= p; ++n) {
                        const int base = n * n + n;
                        for (int m = -n; m <= n; ++m) {
                            lr[base + m] += dyr[base - m];
                            li_[base + m] += dyi[base - m];
                        }
                    }
                    _apply_modal_deriv(p, 1, kr, ki, rscale, azr, azi, dxr, dxi,
                                       dyr, dyi, dzr, dzi);
                    for (int n = 0; n <= p; ++n) {
                        const int base = n * n + n;
                        for (int m = -n; m <= n; ++m) {
                            lr[base + m] += dzr[base - m];
                            li_[base + m] += dzi[base - m];
                        }
                    }
                }
            }
        }
        free(P_buf);
        free(hr);
        free(hi);
        free(cm);
        free(sm);
        free(phi_r);
        free(phi_i);
        free(axr);
        free(axi);
        free(ayr);
        free(ayi);
        free(azr);
        free(azi);
        free(dxr);
        free(dxi);
        free(dyr);
        free(dyi);
        free(dzr);
        free(dzi);
    }
    return alloc_err ? -1 : 0;
}

/* -------------------------------------------------------------------------
 * E. Low-Frequency Point-and-Shoot Coaxial M2M & L2L (Real Wigner d-matrices)
 * ------------------------------------------------------------------------- */

/* Apply block-diagonal real Wigner d-matrix D[n] (size (2n+1)x(2n+1)) or D[n]^T
 * packed sequentially in d_flat with offsets d_off[n]. */
static void _apply_real_wigner(int p, const double *d_flat, const int32_t *d_off,
                               int transpose, const double *in_r,
                               const double *in_i, double *out_r, double *out_i) {
    for (int n = 0; n <= p; ++n) {
        const int sz = 2 * n + 1;
        const int base = n * n;
        const double *Dn = d_flat + d_off[n];
        const double *xr = in_r + base;
        const double *xi = in_i + base;
        double *yr = out_r + base;
        double *yi = out_i + base;
        if (!transpose) {
            for (int i = 0; i < sz; ++i) {
                const double *row = Dn + i * sz;
                double sr = 0.0, si = 0.0;
                for (int j = 0; j < sz; ++j) {
                    const double v = row[j];
                    sr += v * xr[j];
                    si += v * xi[j];
                }
                yr[i] = sr;
                yi[i] = si;
            }
        } else {
            for (int i = 0; i < sz; ++i) {
                yr[i] = 0.0;
                yi[i] = 0.0;
            }
            for (int j = 0; j < sz; ++j) {
                const double *row = Dn + j * sz;
                const double xrj = xr[j], xij = xi[j];
                for (int i = 0; i < sz; ++i) {
                    const double v = row[i];
                    yr[i] += v * xrj;
                    yi[i] += v * xij;
                }
            }
        }
    }
}

/* Apply block-diagonal complex unitary rotation D_conj (conj(D) or D^T) */
static void _apply_complex_wigner(int p, const double *dr_flat,
                                  const double *di_flat, const int32_t *d_off,
                                  int adjoint, const double *in_r,
                                  const double *in_i, double *out_r,
                                  double *out_i) {
    for (int n = 0; n <= p; ++n) {
        const int sz = 2 * n + 1;
        const int base = n * n;
        const double *Dr = dr_flat + d_off[n];
        const double *Di = di_flat + d_off[n];
        const double *xr = in_r + base;
        const double *xi = in_i + base;
        double *yr = out_r + base;
        double *yi = out_i + base;
        if (!adjoint) {
            /* y = D * x */
            for (int i = 0; i < sz; ++i) {
                const double *rr = Dr + i * sz;
                const double *ri = Di + i * sz;
                double sr = 0.0, si = 0.0;
                for (int j = 0; j < sz; ++j) {
                    sr += rr[j] * xr[j] - ri[j] * xi[j];
                    si += rr[j] * xi[j] + ri[j] * xr[j];
                }
                yr[i] = sr;
                yi[i] = si;
            }
        } else {
            /* y = D^H * x */
            for (int i = 0; i < sz; ++i) {
                yr[i] = 0.0;
                yi[i] = 0.0;
            }
            for (int j = 0; j < sz; ++j) {
                const double *rr = Dr + j * sz;
                const double *ri = Di + j * sz;
                const double xrj = xr[j], xij = xi[j];
                for (int i = 0; i < sz; ++i) {
                    /* conj(D_{j,i}) * x_j = (rr - i ri)(xr + i xi) */
                    yr[i] += rr[i] * xrj + ri[i] * xij;
                    yi[i] += rr[i] * xij - ri[i] * xrj;
                }
            }
        }
    }
}

/* Azimuthal twist: out(n, m) = in(n, m) * exp(i * sign * m * phi_q) */
static void _apply_z_twist(int p, int sign, const double *c_phi,
                           const double *s_phi, const double *in_r,
                           const double *in_i, double *out_r, double *out_i) {
    for (int n = 0; n <= p; ++n) {
        const int base = n * n + n;
        out_r[base] = in_r[base];
        out_i[base] = in_i[base];
        for (int m = 1; m <= n; ++m) {
            const double cm = c_phi[m];
            const double sm = (sign > 0) ? s_phi[m] : -s_phi[m];
            /* +m */
            double xr = in_r[base + m], xi = in_i[base + m];
            out_r[base + m] = xr * cm - xi * sm;
            out_i[base + m] = xr * sm + xi * cm;
            /* -m: angle is -m * sign * phi */
            xr = in_r[base - m];
            xi = in_i[base - m];
            out_r[base - m] = xr * cm + xi * sm;
            out_i[base - m] = xi * cm - xr * sm;
        }
    }
}

/* Generic coaxial point-and-shoot shift for M2M (dir=0) or L2L (dir=1):
 * Loops over parent boxes (M2M) or child boxes (L2L) in parallel! */
int eval_m2m_low_3d_c(
    int32_t n_parents,
    const int32_t *parent_children_loc, /* (n_parents, 8), -1 if absent */
    int p_p, int p_c, int phi_stride, const double *d_pos_flat,
    const double *d_neg_flat, const int32_t *d_off, const double *c_phi_tab,
    const double *s_phi_tab, /* (4, phi_stride) */
    const double *coax_r,
    const double *coax_i, /* ((min(p_p,p_c)+1), (p_p+1), (p_c+1)) */
    const double *mc_r, const double *mc_i, double *mp_r, double *mp_i,
    int num_threads) {
    const int nt = _resolve_threads(num_threads);
    const int nmodes_p = (p_p + 1) * (p_p + 1);
    const int nmodes_c = (p_c + 1) * (p_c + 1);
    const int p_min = (p_p < p_c) ? p_p : p_c;
    const int stride_m = (p_p + 1) * (p_c + 1);
    int alloc_err = 0;

#pragma omp parallel num_threads(nt)
    {
        double *t1r = (double *)malloc((size_t)nmodes_c * sizeof(double));
        double *t1i = (double *)malloc((size_t)nmodes_c * sizeof(double));
        double *t2r = (double *)malloc((size_t)nmodes_c * sizeof(double));
        double *t2i = (double *)malloc((size_t)nmodes_c * sizeof(double));
        double *t3r = (double *)malloc((size_t)nmodes_p * sizeof(double));
        double *t3i = (double *)malloc((size_t)nmodes_p * sizeof(double));
        double *t4r = (double *)malloc((size_t)nmodes_p * sizeof(double));
        double *t4i = (double *)malloc((size_t)nmodes_p * sizeof(double));
        if (!t1r || !t1i || !t2r || !t2i || !t3r || !t3i || !t4r || !t4i) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
#pragma omp for schedule(dynamic, 4)
            for (int32_t pi = 0; pi < n_parents; ++pi) {
                double *pr = mp_r + (size_t)pi * nmodes_p;
                double *pi_ = mp_i + (size_t)pi * nmodes_p;
                const int32_t *ch = parent_children_loc + (size_t)pi * 8;
                for (int oct = 0; oct < 8; ++oct) {
                    const int32_t cloc = ch[oct];
                    if (cloc < 0)
                        continue;
                    const int q_xy = oct & 3;
                    const int oz = (oct >> 2) & 1;
                    const double *cf = c_phi_tab + (size_t)q_xy * phi_stride;
                    const double *sf = s_phi_tab + (size_t)q_xy * phi_stride;
                    const double *D_use = oz ? d_pos_flat : d_neg_flat;

                    /* 1. Rotate child to align offset delta along +z: Rz(-phi) then
                     * Ry(-theta) Remember M transforms by conj(D(R)), and
                     * conj(D(Rz(-phi))) = exp(+i m phi) */
                    _apply_z_twist(p_c, +1, cf, sf, mc_r + (size_t)cloc * nmodes_c,
                                   mc_i + (size_t)cloc * nmodes_c, t1r, t1i);
                    _apply_real_wigner(p_c, D_use, d_off, 0, t1r, t1i, t2r, t2i);

                    /* 2. Coaxial +z shift: t3(np, m) = sum_{nc=|m|}^{p_c} C[|m|,
                     * np, nc] * t2(nc, m) */
                    memset(t3r, 0, (size_t)nmodes_p * sizeof(double));
                    memset(t3i, 0, (size_t)nmodes_p * sizeof(double));
                    for (int m = -p_min; m <= p_min; ++m) {
                        const int am = abs(m);
                        const double *Cr = coax_r + (size_t)am * stride_m;
                        const double *Ci = coax_i + (size_t)am * stride_m;
                        for (int np_ = am; np_ <= p_p; ++np_) {
                            const double *row_r = Cr + np_ * (p_c + 1);
                            const double *row_i = Ci + np_ * (p_c + 1);
                            double sr = 0.0, si = 0.0;
                            for (int nc = am; nc <= p_c; ++nc) {
                                const int id_c = _sh_idx(nc, m);
                                const double xr = t2r[id_c], xi = t2i[id_c];
                                sr += row_r[nc] * xr - row_i[nc] * xi;
                                si += row_r[nc] * xi + row_i[nc] * xr;
                            }
                            const int id_p = _sh_idx(np_, m);
                            t3r[id_p] = sr;
                            t3i[id_p] = si;
                        }
                    }

                    /* 3. Rotate back: Ry(+theta) (D^T) then Rz(+phi) (exp(-i m
                     * phi)) */
                    _apply_real_wigner(p_p, D_use, d_off, 1, t3r, t3i, t4r, t4i);
                    _apply_z_twist(p_p, -1, cf, sf, t4r, t4i, t3r, t3i);

                    for (int k = 0; k < nmodes_p; ++k) {
                        pr[k] += t3r[k];
                        pi_[k] += t3i[k];
                    }
                }
            }
        }
        free(t1r);
        free(t1i);
        free(t2r);
        free(t2i);
        free(t3r);
        free(t3i);
        free(t4r);
        free(t4i);
    }
    return alloc_err ? -1 : 0;
}

int eval_l2l_low_3d_c(
    int32_t n_children, const int32_t *child_parent_loc, const int32_t *child_oct,
    int p_p, int p_c, int phi_stride, const double *d_pos_flat,
    const double *d_neg_flat, const int32_t *d_off, const double *c_phi_tab,
    const double *s_phi_tab, const double *coax_r,
    const double *coax_i, /* ((min(p_p,p_c)+1), (p_c+1), (p_p+1)) */
    const double *lp_r, const double *lp_i, double *lc_r, double *lc_i,
    int num_threads) {
    const int nt = _resolve_threads(num_threads);
    const int nmodes_p = (p_p + 1) * (p_p + 1);
    const int nmodes_c = (p_c + 1) * (p_c + 1);
    const int p_min = (p_p < p_c) ? p_p : p_c;
    const int stride_m = (p_c + 1) * (p_p + 1);
    int alloc_err = 0;

#pragma omp parallel num_threads(nt)
    {
        double *t1r = (double *)malloc((size_t)nmodes_p * sizeof(double));
        double *t1i = (double *)malloc((size_t)nmodes_p * sizeof(double));
        double *t2r = (double *)malloc((size_t)nmodes_p * sizeof(double));
        double *t2i = (double *)malloc((size_t)nmodes_p * sizeof(double));
        double *t3r = (double *)malloc((size_t)nmodes_c * sizeof(double));
        double *t3i = (double *)malloc((size_t)nmodes_c * sizeof(double));
        double *t4r = (double *)malloc((size_t)nmodes_c * sizeof(double));
        double *t4i = (double *)malloc((size_t)nmodes_c * sizeof(double));
        if (!t1r || !t1i || !t2r || !t2i || !t3r || !t3i || !t4r || !t4i) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
#pragma omp for schedule(dynamic, 4)
            for (int32_t ci = 0; ci < n_children; ++ci) {
                const int32_t ploc = child_parent_loc[ci];
                if (ploc < 0)
                    continue;
                const int oct = child_oct[ci];
                const int q_xy = oct & 3;
                const int oz = (oct >> 2) & 1;
                const double *cf = c_phi_tab + (size_t)q_xy * phi_stride;
                const double *sf = s_phi_tab + (size_t)q_xy * phi_stride;
                const double *D_use = oz ? d_pos_flat : d_neg_flat;

                _apply_z_twist(p_p, +1, cf, sf, lp_r + (size_t)ploc * nmodes_p,
                               lp_i + (size_t)ploc * nmodes_p, t1r, t1i);
                _apply_real_wigner(p_p, D_use, d_off, 0, t1r, t1i, t2r, t2i);

                memset(t3r, 0, (size_t)nmodes_c * sizeof(double));
                memset(t3i, 0, (size_t)nmodes_c * sizeof(double));
                for (int m = -p_min; m <= p_min; ++m) {
                    const int am = abs(m);
                    const double *Cr = coax_r + (size_t)am * stride_m;
                    const double *Ci = coax_i + (size_t)am * stride_m;
                    for (int nc = am; nc <= p_c; ++nc) {
                        const double *row_r = Cr + nc * (p_p + 1);
                        const double *row_i = Ci + nc * (p_p + 1);
                        double sr = 0.0, si = 0.0;
                        for (int np_ = am; np_ <= p_p; ++np_) {
                            const int id_p = _sh_idx(np_, m);
                            const double xr = t2r[id_p], xi = t2i[id_p];
                            sr += row_r[np_] * xr - row_i[np_] * xi;
                            si += row_r[np_] * xi + row_i[np_] * xr;
                        }
                        const int id_c = _sh_idx(nc, m);
                        t3r[id_c] = sr;
                        t3i[id_c] = si;
                    }
                }

                _apply_real_wigner(p_c, D_use, d_off, 1, t3r, t3i, t4r, t4i);
                _apply_z_twist(p_c, -1, cf, sf, t4r, t4i, t3r, t3i);

                double *cr_out = lc_r + (size_t)ci * nmodes_c;
                double *ci_out = lc_i + (size_t)ci * nmodes_c;
                for (int k = 0; k < nmodes_c; ++k) {
                    cr_out[k] += t3r[k];
                    ci_out[k] += t3i[k];
                }
            }
        }
        free(t1r);
        free(t1i);
        free(t2r);
        free(t2i);
        free(t3r);
        free(t3i);
        free(t4r);
        free(t4i);
    }
    return alloc_err ? -1 : 0;
}

/* -------------------------------------------------------------------------
 * F. Low-Frequency Streaming 6-Cone Plane-Wave Diagonal M2L (One Axis Pair)
 *    Processes (+axis, -axis) simultaneously using even/odd parity in n - |m|
 * ------------------------------------------------------------------------- */

static inline void _acc_cmul_add(int n, double *restrict acc_r,
                                 double *restrict acc_i, const double *restrict tr,
                                 const double *restrict ti,
                                 const double *restrict wr,
                                 const double *restrict wi) {
    for (int d = 0; d < n; ++d) {
        acc_r[d] += tr[d] * wr[d] - ti[d] * wi[d];
        acc_i[d] += tr[d] * wi[d] + ti[d] * wr[d];
    }
}

int eval_m2l_pw_axis_3d_c(
    int32_t n_boxes, int p, int use_rot, const double *rot_r, const double *rot_i,
    const int32_t *rot_off, int n_rad, int n_dir,
    const int32_t *ring_off,                      /* (n_rad + 1) */
    const int32_t *ring_M,                        /* (n_rad) */
    const double *cos_phi, const double *sin_phi, /* (n_dir) */
    const double *qm2e_r,
    const double *qm2e_i, /* ((p+1) * n_rad * (p+1)): [m, j, n] */
    const double *qe2l_r,
    const double *qe2l_i, /* ((p+1) * n_rad * (p+1)): [m, j, n] */
    const double *t_uv_r,
    const double *t_uv_i, /* (49 * n_dir): [(du+3)*7 + (dv+3), d] */
    const double *t_w_r, const double *t_w_i, /* (2 * n_dir): [dw-2, d] */
    /* +axis CSR per target box */
    const int32_t *pos_ptr, const int32_t *pos_src, const int32_t *pos_uv,
    const int32_t *pos_dw,
    /* -axis CSR per target box */
    const int32_t *neg_ptr, const int32_t *neg_src, const int32_t *neg_uv,
    const int32_t *neg_dw, const double *m_r, const double *m_i, double *l_r,
    double *l_i, int num_threads) {
    if (n_boxes <= 0 || n_dir <= 0)
        return 0;
    const int nt = _resolve_threads(num_threads);
    const int nmodes = (p + 1) * (p + 1);
    const size_t total_pw = (size_t)n_boxes * (size_t)n_dir;

    /* Allocate ONLY W_pos and W_neg (source plane waves for this single axis pair).
     * Target V_pos and V_neg are accumulated directly on thread-local stack/heap
     * buffers and immediately converted via E2L -> ZERO global V allocation (2x
     * less memory)! */
    double *wp_r = (double *)malloc(total_pw * sizeof(double));
    double *wp_i = (double *)malloc(total_pw * sizeof(double));
    double *wn_r = (double *)malloc(total_pw * sizeof(double));
    double *wn_i = (double *)malloc(total_pw * sizeof(double));
    if (!wp_r || !wp_i || !wn_r || !wn_i) {
        free(wp_r);
        free(wp_i);
        free(wn_r);
        free(wn_i);
        return -1;
    }

    int max_M = 1;
    for (int j = 0; j < n_rad; ++j)
        if (ring_M[j] > max_M)
            max_M = ring_M[j];

    /* Precompute contiguous per-ring cosine/sine DFT matrices for k = 1..k_lim
     * where k_lim = min(p, M/2) -> enables AVX2 auto-vectorization and 2x-4x less
     * DFT work! */
    size_t dft_size = 0;
    int32_t *dft_off = (int32_t *)malloc((size_t)(n_rad + 1) * sizeof(int32_t));
    int32_t *dft_klim = (int32_t *)malloc((size_t)n_rad * sizeof(int32_t));
    if (!dft_off || !dft_klim) {
        free(dft_off);
        free(dft_klim);
        free(wp_r);
        free(wp_i);
        free(wn_r);
        free(wn_i);
        return -1;
    }
    for (int j = 0; j < n_rad; ++j) {
        dft_off[j] = (int32_t)dft_size;
        const int M = ring_M[j];
        int kl = M / 2;
        if (kl > p)
            kl = p;
        dft_klim[j] = kl;
        dft_size += (size_t)(kl + 1) * (size_t)M;
    }
    dft_off[n_rad] = (int32_t)dft_size;
    double *dft_c =
        (double *)malloc((dft_size > 0 ? dft_size : 1) * sizeof(double));
    double *dft_s =
        (double *)malloc((dft_size > 0 ? dft_size : 1) * sizeof(double));
    if (!dft_c || !dft_s) {
        free(dft_c);
        free(dft_s);
        free(dft_off);
        free(dft_klim);
        free(wp_r);
        free(wp_i);
        free(wn_r);
        free(wn_i);
        return -1;
    }
    for (int j = 0; j < n_rad; ++j) {
        const int M = ring_M[j];
        const int kl = dft_klim[j];
        const int d0 = ring_off[j];
        const double *cp = cos_phi + d0;
        const double *sp = sin_phi + d0;
        double *cr_j = dft_c + dft_off[j];
        double *sr_j = dft_s + dft_off[j];
        for (int k = 0; k <= kl; ++k) {
            double *cr_k = cr_j + (size_t)k * M;
            double *sr_k = sr_j + (size_t)k * M;
            int idx_a = 0;
            for (int q = 0; q < M; ++q) {
                cr_k[q] = cp[idx_a];
                sr_k[q] = sp[idx_a];
                idx_a += k;
                if (idx_a >= M)
                    idx_a -= M;
            }
        }
    }

    int alloc_err = 0;

/* Stage 1: M2E for all source boxes (both +axis and -axis simultaneously!) */
#pragma omp parallel num_threads(nt)
    {
        double *mrot_r =
            use_rot ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;
        double *mrot_i =
            use_rot ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;
        double *fp_r = (double *)malloc((size_t)max_M * sizeof(double));
        double *fp_i = (double *)malloc((size_t)max_M * sizeof(double));
        double *fn_r = (double *)malloc((size_t)max_M * sizeof(double));
        double *fn_i = (double *)malloc((size_t)max_M * sizeof(double));
        double *wp_hat_r = (double *)malloc((size_t)(2 * p + 1) * sizeof(double));
        double *wp_hat_i = (double *)malloc((size_t)(2 * p + 1) * sizeof(double));
        double *wn_hat_r = (double *)malloc((size_t)(2 * p + 1) * sizeof(double));
        double *wn_hat_i = (double *)malloc((size_t)(2 * p + 1) * sizeof(double));

        if ((use_rot && (!mrot_r || !mrot_i)) || !fp_r || !fp_i || !fn_r || !fn_i ||
            !wp_hat_r || !wp_hat_i || !wn_hat_r || !wn_hat_i) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
#pragma omp for schedule(static)
            for (int32_t b = 0; b < n_boxes; ++b) {
                const double *mb_r = m_r + (size_t)b * nmodes;
                const double *mb_i = m_i + (size_t)b * nmodes;
                if (use_rot) {
                    _apply_complex_wigner(p, rot_r, rot_i, rot_off, 0, mb_r, mb_i,
                                          mrot_r, mrot_i);
                    mb_r = mrot_r;
                    mb_i = mrot_i;
                }
                double *out_pr = wp_r + (size_t)b * n_dir;
                double *out_pi = wp_i + (size_t)b * n_dir;
                double *out_nr = wn_r + (size_t)b * n_dir;
                double *out_ni = wn_i + (size_t)b * n_dir;

                for (int j = 0; j < n_rad; ++j) {
                    const int M = ring_M[j];
                    const int d0 = ring_off[j];
                    const int kl = dft_klim[j];
                    const double *cr_j = dft_c + dft_off[j];
                    const double *sr_j = dft_s + dft_off[j];

                    for (int m = -p; m <= p; ++m) {
                        const int am = abs(m);
                        const double *Qr =
                            qm2e_r + ((size_t)am * n_rad + j) * (p + 1);
                        const double *Qi =
                            qm2e_i + ((size_t)am * n_rad + j) * (p + 1);
                        double ev_r = 0.0, ev_i = 0.0, od_r = 0.0, od_i = 0.0;
                        for (int n = am; n <= p; n += 2) {
                            const int id = _sh_idx(n, m);
                            ev_r += Qr[n] * mb_r[id] - Qi[n] * mb_i[id];
                            ev_i += Qr[n] * mb_i[id] + Qi[n] * mb_r[id];
                        }
                        for (int n = am + 1; n <= p; n += 2) {
                            const int id = _sh_idx(n, m);
                            od_r += Qr[n] * mb_r[id] - Qi[n] * mb_i[id];
                            od_i += Qr[n] * mb_i[id] + Qi[n] * mb_r[id];
                        }
                        wp_hat_r[m + p] = ev_r + od_r;
                        wp_hat_i[m + p] = ev_i + od_i;
                        wn_hat_r[m + p] = ev_r - od_r;
                        wn_hat_i[m + p] = ev_i - od_i;
                    }

                    /* Fold modes m in [-p, p] into k in [0, M-1] */
                    memset(fp_r, 0, (size_t)M * sizeof(double));
                    memset(fp_i, 0, (size_t)M * sizeof(double));
                    memset(fn_r, 0, (size_t)M * sizeof(double));
                    memset(fn_i, 0, (size_t)M * sizeof(double));
                    for (int m = -p; m <= p; ++m) {
                        int k = m % M;
                        if (k < 0)
                            k += M;
                        fp_r[k] += wp_hat_r[m + p];
                        fp_i[k] += wp_hat_i[m + p];
                        fn_r[k] += wn_hat_r[m + p];
                        fn_i[k] += wn_hat_i[m + p];
                    }

                    /* Vectorized +/-k paired synthesis over q = 0..M-1 */
                    double *restrict opr = out_pr + d0;
                    double *restrict opi = out_pi + d0;
                    double *restrict onr = out_nr + d0;
                    double *restrict oni = out_ni + d0;
                    const double f0pr = fp_r[0], f0pi = fp_i[0];
                    const double f0nr = fn_r[0], f0ni = fn_i[0];
                    for (int q = 0; q < M; ++q) {
                        opr[q] = f0pr;
                        opi[q] = f0pi;
                        onr[q] = f0nr;
                        oni[q] = f0ni;
                    }
                    const int k_pair_end = (kl < (M - 1) / 2) ? kl : ((M - 1) / 2);
                    for (int k = 1; k <= k_pair_end; ++k) {
                        const int km = M - k;
                        /* f[k]*e^{+i k phi} + f[M-k]*e^{-i k phi}
                         * = (f[k]+f[M-k])*cos(k phi) + i*(f[k]-f[M-k])*sin(k phi)
                         */
                        const double p_sr = fp_r[k] + fp_r[km],
                                     p_si = fp_i[k] + fp_i[km];
                        const double p_dr = -(fp_i[k] - fp_i[km]),
                                     p_di = fp_r[k] - fp_r[km];
                        const double n_sr = fn_r[k] + fn_r[km],
                                     n_si = fn_i[k] + fn_i[km];
                        const double n_dr = -(fn_i[k] - fn_i[km]),
                                     n_di = fn_r[k] - fn_r[km];
                        const double *restrict ck = cr_j + (size_t)k * M;
                        const double *restrict sk = sr_j + (size_t)k * M;
                        for (int q = 0; q < M; ++q) {
                            opr[q] += p_sr * ck[q] + p_dr * sk[q];
                            opi[q] += p_si * ck[q] + p_di * sk[q];
                            onr[q] += n_sr * ck[q] + n_dr * sk[q];
                            oni[q] += n_si * ck[q] + n_di * sk[q];
                        }
                    }
                    /* Nyquist mode if M is even and M/2 <= kl */
                    if ((M & 1) == 0 && (M / 2) <= kl) {
                        const int kh = M / 2;
                        const double p_r = fp_r[kh], p_i = fp_i[kh];
                        const double n_r = fn_r[kh], n_i = fn_i[kh];
                        const double *restrict ck = cr_j + (size_t)kh * M;
                        for (int q = 0; q < M; ++q) {
                            const double c_ = ck[q];
                            opr[q] += p_r * c_;
                            opi[q] += p_i * c_;
                            onr[q] += n_r * c_;
                            oni[q] += n_i * c_;
                        }
                    }
                }
            }
        }
        free(mrot_r);
        free(mrot_i);
        free(fp_r);
        free(fp_i);
        free(fn_r);
        free(fn_i);
        free(wp_hat_r);
        free(wp_hat_i);
        free(wn_hat_r);
        free(wn_hat_i);
    }

    if (alloc_err) {
        free(dft_c);
        free(dft_s);
        free(dft_off);
        free(dft_klim);
        free(wp_r);
        free(wp_i);
        free(wn_r);
        free(wn_i);
        return -1;
    }

    /* Stage 2: Fused E2E + E2L per target box (zero global V memory, zero atomics!)
     */
    const double *tw2_r = t_w_r;
    const double *tw2_i = t_w_i;
    const double *tw3_r = t_w_r + n_dir;
    const double *tw3_i = t_w_i + n_dir;

#pragma omp parallel num_threads(nt)
    {
        double *a2_r = (double *)malloc((size_t)n_dir * sizeof(double));
        double *a2_i = (double *)malloc((size_t)n_dir * sizeof(double));
        double *a3_r = (double *)malloc((size_t)n_dir * sizeof(double));
        double *a3_i = (double *)malloc((size_t)n_dir * sizeof(double));
        double *vp_r = (double *)malloc((size_t)n_dir * sizeof(double));
        double *vp_i = (double *)malloc((size_t)n_dir * sizeof(double));
        double *vn_r = (double *)malloc((size_t)n_dir * sizeof(double));
        double *vn_i = (double *)malloc((size_t)n_dir * sizeof(double));
        double *hp_r = (double *)malloc((size_t)max_M * sizeof(double));
        double *hp_i = (double *)malloc((size_t)max_M * sizeof(double));
        double *hn_r = (double *)malloc((size_t)max_M * sizeof(double));
        double *hn_i = (double *)malloc((size_t)max_M * sizeof(double));
        double *lrot_r = (double *)malloc((size_t)nmodes * sizeof(double));
        double *lrot_i = (double *)malloc((size_t)nmodes * sizeof(double));
        double *lout_r =
            use_rot ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;
        double *lout_i =
            use_rot ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;

        if (!a2_r || !a2_i || !a3_r || !a3_i || !vp_r || !vp_i || !vn_r || !vn_i ||
            !hp_r || !hp_i || !hn_r || !hn_i || !lrot_r || !lrot_i ||
            (use_rot && (!lout_r || !lout_i))) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
#pragma omp for schedule(dynamic, 4)
            for (int32_t t = 0; t < n_boxes; ++t) {
                const int32_t pp0 = pos_ptr[t], pp1 = pos_ptr[t + 1];
                const int32_t np0 = neg_ptr[t], np1 = neg_ptr[t + 1];
                if (pp0 >= pp1 && np0 >= np1)
                    continue;

                const int has_pos = (pp0 < pp1);
                const int has_neg = (np0 < np1);

                /* Accumulate +axis */
                if (has_pos) {
                    memset(a2_r, 0, (size_t)n_dir * sizeof(double));
                    memset(a2_i, 0, (size_t)n_dir * sizeof(double));
                    memset(a3_r, 0, (size_t)n_dir * sizeof(double));
                    memset(a3_i, 0, (size_t)n_dir * sizeof(double));
                    int used2 = 0, used3 = 0;
                    for (int32_t e = pp0; e < pp1; ++e) {
                        const int32_t s = pos_src[e];
                        const int32_t uv = pos_uv[e];
                        const double *wr = wp_r + (size_t)s * n_dir;
                        const double *wi = wp_i + (size_t)s * n_dir;
                        const double *tr = t_uv_r + (size_t)uv * n_dir;
                        const double *ti = t_uv_i + (size_t)uv * n_dir;
                        if (pos_dw[e] == 2) {
                            used2 = 1;
                            _acc_cmul_add(n_dir, a2_r, a2_i, tr, ti, wr, wi);
                        } else {
                            used3 = 1;
                            _acc_cmul_add(n_dir, a3_r, a3_i, tr, ti, wr, wi);
                        }
                    }
                    if (used2 && used3) {
                        for (int d = 0; d < n_dir; ++d) {
                            vp_r[d] = (tw2_r[d] * a2_r[d] - tw2_i[d] * a2_i[d]) +
                                      (tw3_r[d] * a3_r[d] - tw3_i[d] * a3_i[d]);
                            vp_i[d] = (tw2_r[d] * a2_i[d] + tw2_i[d] * a2_r[d]) +
                                      (tw3_r[d] * a3_i[d] + tw3_i[d] * a3_r[d]);
                        }
                    } else if (used2) {
                        for (int d = 0; d < n_dir; ++d) {
                            vp_r[d] = tw2_r[d] * a2_r[d] - tw2_i[d] * a2_i[d];
                            vp_i[d] = tw2_r[d] * a2_i[d] + tw2_i[d] * a2_r[d];
                        }
                    } else {
                        for (int d = 0; d < n_dir; ++d) {
                            vp_r[d] = tw3_r[d] * a3_r[d] - tw3_i[d] * a3_i[d];
                            vp_i[d] = tw3_r[d] * a3_i[d] + tw3_i[d] * a3_r[d];
                        }
                    }
                }

                /* Accumulate -axis */
                if (has_neg) {
                    memset(a2_r, 0, (size_t)n_dir * sizeof(double));
                    memset(a2_i, 0, (size_t)n_dir * sizeof(double));
                    memset(a3_r, 0, (size_t)n_dir * sizeof(double));
                    memset(a3_i, 0, (size_t)n_dir * sizeof(double));
                    int used2 = 0, used3 = 0;
                    for (int32_t e = np0; e < np1; ++e) {
                        const int32_t s = neg_src[e];
                        const int32_t uv = neg_uv[e];
                        const double *wr = wn_r + (size_t)s * n_dir;
                        const double *wi = wn_i + (size_t)s * n_dir;
                        const double *tr = t_uv_r + (size_t)uv * n_dir;
                        const double *ti = t_uv_i + (size_t)uv * n_dir;
                        if (neg_dw[e] == 2) {
                            used2 = 1;
                            _acc_cmul_add(n_dir, a2_r, a2_i, tr, ti, wr, wi);
                        } else {
                            used3 = 1;
                            _acc_cmul_add(n_dir, a3_r, a3_i, tr, ti, wr, wi);
                        }
                    }
                    if (used2 && used3) {
                        for (int d = 0; d < n_dir; ++d) {
                            vn_r[d] = (tw2_r[d] * a2_r[d] - tw2_i[d] * a2_i[d]) +
                                      (tw3_r[d] * a3_r[d] - tw3_i[d] * a3_i[d]);
                            vn_i[d] = (tw2_r[d] * a2_i[d] + tw2_i[d] * a2_r[d]) +
                                      (tw3_r[d] * a3_i[d] + tw3_i[d] * a3_r[d]);
                        }
                    } else if (used2) {
                        for (int d = 0; d < n_dir; ++d) {
                            vn_r[d] = tw2_r[d] * a2_r[d] - tw2_i[d] * a2_i[d];
                            vn_i[d] = tw2_r[d] * a2_i[d] + tw2_i[d] * a2_r[d];
                        }
                    } else {
                        for (int d = 0; d < n_dir; ++d) {
                            vn_r[d] = tw3_r[d] * a3_r[d] - tw3_i[d] * a3_i[d];
                            vn_i[d] = tw3_r[d] * a3_i[d] + tw3_i[d] * a3_r[d];
                        }
                    }
                }

                /* E2L: project V_pos and V_neg directly into lrot */
                memset(lrot_r, 0, (size_t)nmodes * sizeof(double));
                memset(lrot_i, 0, (size_t)nmodes * sizeof(double));

                for (int j = 0; j < n_rad; ++j) {
                    const int M = ring_M[j];
                    const int d0 = ring_off[j];
                    const int kl = dft_klim[j];
                    const double *cr_j = dft_c + dft_off[j];
                    const double *sr_j = dft_s + dft_off[j];
                    const double *restrict vpr = vp_r + d0;
                    const double *restrict vpi = vp_i + d0;
                    const double *restrict vnr = vn_r + d0;
                    const double *restrict vni = vn_i + d0;

                    /* Vectorized +/-k paired forward azimuthal DFT only for k in
                     * [0..kl] & [M-kl..M-1] */
                    {
                        double p0r = 0.0, p0i = 0.0, n0r = 0.0, n0i = 0.0;
                        if (has_pos) {
                            for (int q = 0; q < M; ++q) {
                                p0r += vpr[q];
                                p0i += vpi[q];
                            }
                        }
                        if (has_neg) {
                            for (int q = 0; q < M; ++q) {
                                n0r += vnr[q];
                                n0i += vni[q];
                            }
                        }
                        hp_r[0] = p0r;
                        hp_i[0] = p0i;
                        hn_r[0] = n0r;
                        hn_i[0] = n0i;
                    }
                    const int k_pair_end = (kl < (M - 1) / 2) ? kl : ((M - 1) / 2);
                    for (int k = 1; k <= k_pair_end; ++k) {
                        const int km = M - k;
                        const double *restrict ck = cr_j + (size_t)k * M;
                        const double *restrict sk = sr_j + (size_t)k * M;
                        double pcr = 0.0, pci = 0.0, psr = 0.0, psi = 0.0;
                        double ncr = 0.0, nci = 0.0, nsr = 0.0, nsi = 0.0;
                        if (has_pos) {
                            for (int q = 0; q < M; ++q) {
                                pcr += vpr[q] * ck[q];
                                pci += vpi[q] * ck[q];
                                psr += vpr[q] * sk[q];
                                psi += vpi[q] * sk[q];
                            }
                        }
                        if (has_neg) {
                            for (int q = 0; q < M; ++q) {
                                ncr += vnr[q] * ck[q];
                                nci += vni[q] * ck[q];
                                nsr += vnr[q] * sk[q];
                                nsi += vni[q] * sk[q];
                            }
                        }
                        /* +k: sum V*(c - i s) = (cr + si) + i*(ci - sr)
                         * -k: sum V*(c + i s) = (cr - si) + i*(ci + sr) */
                        hp_r[k] = pcr + psi;
                        hp_i[k] = pci - psr;
                        hp_r[km] = pcr - psi;
                        hp_i[km] = pci + psr;
                        hn_r[k] = ncr + nsi;
                        hn_i[k] = nci - nsr;
                        hn_r[km] = ncr - nsi;
                        hn_i[km] = nci + nsr;
                    }
                    if ((M & 1) == 0 && (M / 2) <= kl) {
                        const int kh = M / 2;
                        const double *restrict ck = cr_j + (size_t)kh * M;
                        double pcr = 0.0, pci = 0.0, ncr = 0.0, nci = 0.0;
                        if (has_pos) {
                            for (int q = 0; q < M; ++q) {
                                pcr += vpr[q] * ck[q];
                                pci += vpi[q] * ck[q];
                            }
                        }
                        if (has_neg) {
                            for (int q = 0; q < M; ++q) {
                                ncr += vnr[q] * ck[q];
                                nci += vni[q] * ck[q];
                            }
                        }
                        hp_r[kh] = pcr;
                        hp_i[kh] = pci;
                        hn_r[kh] = ncr;
                        hn_i[kh] = nci;
                    }

                    for (int m = -p; m <= p; ++m) {
                        const int am = abs(m);
                        int k = m % M;
                        if (k < 0)
                            k += M;
                        const double ev_r = hp_r[k] + hn_r[k];
                        const double ev_i = hp_i[k] + hn_i[k];
                        const double od_r = hp_r[k] - hn_r[k];
                        const double od_i = hp_i[k] - hn_i[k];
                        const double *Qr =
                            qe2l_r + ((size_t)am * n_rad + j) * (p + 1);
                        const double *Qi =
                            qe2l_i + ((size_t)am * n_rad + j) * (p + 1);
                        for (int n = am; n <= p; n += 2) {
                            const int id = _sh_idx(n, m);
                            lrot_r[id] += Qr[n] * ev_r - Qi[n] * ev_i;
                            lrot_i[id] += Qr[n] * ev_i + Qi[n] * ev_r;
                        }
                        for (int n = am + 1; n <= p; n += 2) {
                            const int id = _sh_idx(n, m);
                            lrot_r[id] += Qr[n] * od_r - Qi[n] * od_i;
                            lrot_i[id] += Qr[n] * od_i + Qi[n] * od_r;
                        }
                    }
                }

                double *lt_r = l_r + (size_t)t * nmodes;
                double *lt_i = l_i + (size_t)t * nmodes;
                if (use_rot) {
                    _apply_complex_wigner(p, rot_r, rot_i, rot_off, 1, lrot_r,
                                          lrot_i, lout_r, lout_i);
                    for (int k = 0; k < nmodes; ++k) {
                        lt_r[k] += lout_r[k];
                        lt_i[k] += lout_i[k];
                    }
                } else {
                    for (int k = 0; k < nmodes; ++k) {
                        lt_r[k] += lrot_r[k];
                        lt_i[k] += lrot_i[k];
                    }
                }
            }
        }
        free(a2_r);
        free(a2_i);
        free(a3_r);
        free(a3_i);
        free(vp_r);
        free(vp_i);
        free(vn_r);
        free(vn_i);
        free(hp_r);
        free(hp_i);
        free(hn_r);
        free(hn_i);
        free(lrot_r);
        free(lrot_i);
        free(lout_r);
        free(lout_i);
    }

    free(dft_c);
    free(dft_s);
    free(dft_off);
    free(dft_klim);
    free(wp_r);
    free(wp_i);
    free(wn_r);
    free(wn_i);
    return alloc_err ? -1 : 0;
}

/* -------------------------------------------------------------------------
 * G. High-Frequency Rokhlin 3D Spherical Signatures
 *    - Zero-table L1-resident Clenshaw T_L diagonal M2L
 *    - Exact Stockham azimuthal FFT + Equatorial-Symmetric Legendre M2M / L2L
 *    - Exact Low-to-High & High-to-Low Crossover Bridge
 *    - High-Freq P2M, L2P, List 3, and List 4
 * ------------------------------------------------------------------------- */

int eval_m2l_rokhlin_3d_c(int32_t n_active_cousins, const int32_t *cousin_rad,
                          const double *cousin_dx, const double *cousin_dy,
                          const double *cousin_dz, const int32_t *cousin_ptr,
                          const int32_t *pair_src, const int32_t *pair_tgt, int L,
                          int n_dir, const double *sx, const double *sy,
                          const double *sz, const double *c_rev_r,
                          const double *c_rev_i, /* (15, L+1) reversed ell = L..0 */
                          const double *a_rev,
                          const double *b_rev, /* (L+1) Clenshaw coeffs */
                          const double *f_r, const double *f_i, double *g_r,
                          double *g_i, int num_threads) {
    if (n_active_cousins <= 0 || n_dir <= 0)
        return 0;
    const int nt = _resolve_threads(num_threads);
    const int n_ell = L + 1;
    int alloc_err = 0;

/* Partition directions [0..n_dir) across OpenMP threads ->
 * ZERO atomics, ZERO barriers between cousins, 100% L1-resident T_L! */
#pragma omp parallel num_threads(nt)
    {
        int tid = 0, nthr = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        nthr = omp_get_num_threads();
#endif
        const int d0 = (int)(((int64_t)n_dir * tid) / nthr);
        const int d1 = (int)(((int64_t)n_dir * (tid + 1)) / nthr);
        const int dlen = d1 - d0;

        if (dlen > 0) {
            /* Tile direction slice in blocks of 64 to keep T_L strictly in L1 cache
             */
            double tr_blk[64], ti_blk[64];
            for (int blk0 = d0; blk0 < d1; blk0 += 64) {
                const int blen = (blk0 + 64 <= d1) ? 64 : (d1 - blk0);
                for (int32_t c = 0; c < n_active_cousins; ++c) {
                    const int32_t p0 = cousin_ptr[c];
                    const int32_t p1 = cousin_ptr[c + 1];
                    if (p0 >= p1)
                        continue;

                    const int rad = cousin_rad[c];
                    const double cdx = cousin_dx[c];
                    const double cdy = cousin_dy[c];
                    const double cdz = cousin_dz[c];
                    const double *cr = c_rev_r + (size_t)rad * n_ell;
                    const double *ci = c_rev_i + (size_t)rad * n_ell;

                    /* Clenshaw synthesis of T_L(s . d_hat) for this 64-lane block
                     */
                    for (int k = 0; k < blen; ++k) {
                        const int d = blk0 + k;
                        const double mu = sx[d] * cdx + sy[d] * cdy + sz[d] * cdz;
                        double b1r = 0.0, b1i = 0.0, b2r = 0.0, b2i = 0.0;
                        for (int idx = 0; idx < n_ell; ++idx) {
                            const double am = a_rev[idx] * mu;
                            const double bv = b_rev[idx];
                            const double b0r = cr[idx] + am * b1r - bv * b2r;
                            const double b0i = ci[idx] + am * b1i - bv * b2i;
                            b2r = b1r;
                            b2i = b1i;
                            b1r = b0r;
                            b1i = b0i;
                        }
                        tr_blk[k] = b1r;
                        ti_blk[k] = b1i;
                    }

                    /* Stream all box pairs sharing this cousin */
                    for (int32_t e = p0; e < p1; ++e) {
                        const double *fsr =
                            f_r + (size_t)pair_src[e] * n_dir + blk0;
                        const double *fsi =
                            f_i + (size_t)pair_src[e] * n_dir + blk0;
                        double *gtr = g_r + (size_t)pair_tgt[e] * n_dir + blk0;
                        double *gti = g_i + (size_t)pair_tgt[e] * n_dir + blk0;
                        for (int k = 0; k < blen; ++k) {
                            const double fr = fsr[k], fi = fsi[k];
                            const double tr = tr_blk[k], ti = ti_blk[k];
                            gtr[k] += tr * fr - ti * fi;
                            gti[k] += tr * fi + ti * fr;
                        }
                    }
                }
            }
        }
    }
    return alloc_err ? -1 : 0;
}

/* High-frequency M2M: child signature (n_th_c, n_ph_c) -> parent signature (n_th_p,
 * n_ph_p) Uses exact 5-smooth Stockham azimuthal FFT + equatorial-symmetric
 * Legendre polar interp
 * + 8-child phase shift exp(-i k s_hat . delta_c). */
int eval_m2m_high_3d_c(int32_t n_parents, const int32_t *parent_children_loc,
                       int L_c, int n_th_c, int n_ph_c, int n_th_p, int n_ph_p,
                       const double *i_even,
                       const double *i_odd, /* (L_c+1, half_p, half_c) */
                       const double *sh_r,
                       const double *sh_i, /* (8, n_dir_p): exp(-i k s . delta) */
                       const double *fc_r, const double *fc_i, double *fp_r,
                       double *fp_i, int num_threads) {
    const int nt = _resolve_threads(num_threads);
    const int half_c = n_th_c / 2;
    const int half_p = n_th_p / 2;
    const int n_dir_c = n_th_c * n_ph_c;
    const int n_dir_p = n_th_p * n_ph_p;
    const int stride_m = half_p * half_c;
    const double inv_nph_c = 1.0 / (double)n_ph_c;
    int alloc_err = 0;

#pragma omp parallel num_threads(nt)
    {
        double *spec_c_r =
            (double *)malloc((size_t)n_th_c * n_ph_c * sizeof(double));
        double *spec_c_i =
            (double *)malloc((size_t)n_th_c * n_ph_c * sizeof(double));
        double *spec_p_r =
            (double *)malloc((size_t)n_th_p * n_ph_p * sizeof(double));
        double *spec_p_i =
            (double *)malloc((size_t)n_th_p * n_ph_p * sizeof(double));
        double *row_r = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *row_i = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *tmp_r = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *tmp_i = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *ev_r = (double *)malloc((size_t)half_c * sizeof(double));
        double *ev_i = (double *)malloc((size_t)half_c * sizeof(double));
        double *od_r = (double *)malloc((size_t)half_c * sizeof(double));
        double *od_i = (double *)malloc((size_t)half_c * sizeof(double));

        if (!spec_c_r || !spec_c_i || !spec_p_r || !spec_p_i || !row_r || !row_i ||
            !tmp_r || !tmp_i || !ev_r || !ev_i || !od_r || !od_i) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
#pragma omp for schedule(dynamic, 2)
            for (int32_t pi = 0; pi < n_parents; ++pi) {
                double *out_pr = fp_r + (size_t)pi * n_dir_p;
                double *out_pi = fp_i + (size_t)pi * n_dir_p;
                const int32_t *ch = parent_children_loc + (size_t)pi * 8;

                for (int oct = 0; oct < 8; ++oct) {
                    const int32_t cloc = ch[oct];
                    if (cloc < 0)
                        continue;
                    const double *src_r = fc_r + (size_t)cloc * n_dir_c;
                    const double *src_i = fc_i + (size_t)cloc * n_dir_c;

                    /* 1. Forward azimuthal FFT per child theta row */
                    for (int it = 0; it < n_th_c; ++it) {
                        _fft_235_stockham(n_ph_c, src_r + it * n_ph_c,
                                          src_i + it * n_ph_c,
                                          spec_c_r + it * n_ph_c,
                                          spec_c_i + it * n_ph_c, tmp_r, tmp_i, -1);
                    }

                    /* 2. Exact Legendre polar interpolation per azimuthal mode m in
                     * [-L_c, L_c] */
                    memset(spec_p_r, 0, (size_t)n_th_p * n_ph_p * sizeof(double));
                    memset(spec_p_i, 0, (size_t)n_th_p * n_ph_p * sizeof(double));
                    for (int m = -L_c; m <= L_c; ++m) {
                        const int am = abs(m);
                        const int bc = (m >= 0) ? m : (n_ph_c + m);
                        const int bp = (m >= 0) ? m : (n_ph_p + m);
                        for (int j = 0; j < half_c; ++j) {
                            const double ar = spec_c_r[j * n_ph_c + bc] * inv_nph_c;
                            const double ai = spec_c_i[j * n_ph_c + bc] * inv_nph_c;
                            const double br =
                                spec_c_r[(n_th_c - 1 - j) * n_ph_c + bc] *
                                inv_nph_c;
                            const double bi =
                                spec_c_i[(n_th_c - 1 - j) * n_ph_c + bc] *
                                inv_nph_c;
                            ev_r[j] = 0.5 * (ar + br);
                            ev_i[j] = 0.5 * (ai + bi);
                            od_r[j] = 0.5 * (ar - br);
                            od_i[j] = 0.5 * (ai - bi);
                        }
                        const double *Ie = i_even + (size_t)am * stride_m;
                        const double *Io = i_odd + (size_t)am * stride_m;
                        for (int i = 0; i < half_p; ++i) {
                            const double *re = Ie + i * half_c;
                            const double *ro = Io + i * half_c;
                            double yer = 0.0, yei = 0.0, yor = 0.0, yoi = 0.0;
                            for (int j = 0; j < half_c; ++j) {
                                yer += re[j] * ev_r[j];
                                yei += re[j] * ev_i[j];
                                yor += ro[j] * od_r[j];
                                yoi += ro[j] * od_i[j];
                            }
                            spec_p_r[i * n_ph_p + bp] = yer + yor;
                            spec_p_i[i * n_ph_p + bp] = yei + yoi;
                            spec_p_r[(n_th_p - 1 - i) * n_ph_p + bp] = yer - yor;
                            spec_p_i[(n_th_p - 1 - i) * n_ph_p + bp] = yei - yoi;
                        }
                    }

                    /* 3. Unnormalized inverse azimuthal FFT + octant phase shift &
                     * accumulate */
                    const double *shr = sh_r + (size_t)oct * n_dir_p;
                    const double *shi = sh_i + (size_t)oct * n_dir_p;
                    for (int it = 0; it < n_th_p; ++it) {
                        _fft_235_stockham(n_ph_p, spec_p_r + it * n_ph_p,
                                          spec_p_i + it * n_ph_p, row_r, row_i,
                                          tmp_r, tmp_i, +1);
                        const int base = it * n_ph_p;
                        for (int q = 0; q < n_ph_p; ++q) {
                            const double xr = row_r[q], xi = row_i[q];
                            const double sr = shr[base + q], si = shi[base + q];
                            out_pr[base + q] += xr * sr - xi * si;
                            out_pi[base + q] += xr * si + xi * sr;
                        }
                    }
                }
            }
        }
        free(spec_c_r);
        free(spec_c_i);
        free(spec_p_r);
        free(spec_p_i);
        free(row_r);
        free(row_i);
        free(tmp_r);
        free(tmp_i);
        free(ev_r);
        free(ev_i);
        free(od_r);
        free(od_i);
    }
    return alloc_err ? -1 : 0;
}

/* High-frequency L2L (exact algebraic adjoint of M2M):
 * parent signature G_p -> child signature G_c.
 * Note: an_even/an_odd are (L_c+1, half_c, half_p) = (I_even/w_c)^T, (I_odd/w_c)^T
 * scaled by w_th_p / n_ph_p so no extra weights needed inside inner loop! */
int eval_l2l_high_3d_c(int32_t n_children, const int32_t *child_parent_loc,
                       const int32_t *child_oct, int L_c, int n_th_c, int n_ph_c,
                       int n_th_p, int n_ph_p, const double *an_even,
                       const double *an_odd, /* (L_c+1, half_c, half_p) */
                       const double *sh_r,
                       const double *sh_i, /* (8, n_dir_p): exp(+i k s . delta) */
                       const double *gp_r, const double *gp_i, double *gc_r,
                       double *gc_i, int num_threads) {
    const int nt = _resolve_threads(num_threads);
    const int half_c = n_th_c / 2;
    const int half_p = n_th_p / 2;
    const int n_dir_c = n_th_c * n_ph_c;
    const int n_dir_p = n_th_p * n_ph_p;
    const int stride_m = half_c * half_p;
    int alloc_err = 0;

#pragma omp parallel num_threads(nt)
    {
        double *spec_p_r =
            (double *)malloc((size_t)n_th_p * n_ph_p * sizeof(double));
        double *spec_p_i =
            (double *)malloc((size_t)n_th_p * n_ph_p * sizeof(double));
        double *spec_c_r =
            (double *)malloc((size_t)n_th_c * n_ph_c * sizeof(double));
        double *spec_c_i =
            (double *)malloc((size_t)n_th_c * n_ph_c * sizeof(double));
        double *row_r = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *row_i = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *tmp_r = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *tmp_i = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *ev_r = (double *)malloc((size_t)half_p * sizeof(double));
        double *ev_i = (double *)malloc((size_t)half_p * sizeof(double));
        double *od_r = (double *)malloc((size_t)half_p * sizeof(double));
        double *od_i = (double *)malloc((size_t)half_p * sizeof(double));

        if (!spec_p_r || !spec_p_i || !spec_c_r || !spec_c_i || !row_r || !row_i ||
            !tmp_r || !tmp_i || !ev_r || !ev_i || !od_r || !od_i) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
#pragma omp for schedule(dynamic, 2)
            for (int32_t ci = 0; ci < n_children; ++ci) {
                const int32_t ploc = child_parent_loc[ci];
                if (ploc < 0)
                    continue;
                const int oct = child_oct[ci];
                const double *src_r = gp_r + (size_t)ploc * n_dir_p;
                const double *src_i = gp_i + (size_t)ploc * n_dir_p;
                const double *shr = sh_r + (size_t)oct * n_dir_p;
                const double *shi = sh_i + (size_t)oct * n_dir_p;

                /* 1. Multiply parent G_p by exp(+i k s . delta) and run azimuthal
                 * IFFT (+1) */
                for (int it = 0; it < n_th_p; ++it) {
                    const int base = it * n_ph_p;
                    for (int q = 0; q < n_ph_p; ++q) {
                        const double gr = src_r[base + q], gi = src_i[base + q];
                        const double sr = shr[base + q], si = shi[base + q];
                        row_r[q] = gr * sr - gi * si;
                        row_i[q] = gr * si + gi * sr;
                    }
                    _fft_235_stockham(n_ph_p, row_r, row_i, spec_p_r + base,
                                      spec_p_i + base, tmp_r, tmp_i, +1);
                }

                /* 2. Exact transpose Legendre polar anterpolation */
                memset(spec_c_r, 0, (size_t)n_th_c * n_ph_c * sizeof(double));
                memset(spec_c_i, 0, (size_t)n_th_c * n_ph_c * sizeof(double));
                for (int m = -L_c; m <= L_c; ++m) {
                    const int am = abs(m);
                    const int bp = (m >= 0) ? m : (n_ph_p + m);
                    const int bc = (m >= 0) ? m : (n_ph_c + m);
                    for (int i = 0; i < half_p; ++i) {
                        const double ar = spec_p_r[i * n_ph_p + bp];
                        const double ai = spec_p_i[i * n_ph_p + bp];
                        const double br = spec_p_r[(n_th_p - 1 - i) * n_ph_p + bp];
                        const double bi = spec_p_i[(n_th_p - 1 - i) * n_ph_p + bp];
                        ev_r[i] = 0.5 * (ar + br);
                        ev_i[i] = 0.5 * (ai + bi);
                        od_r[i] = 0.5 * (ar - br);
                        od_i[i] = 0.5 * (ai - bi);
                    }
                    const double *Ae = an_even + (size_t)am * stride_m;
                    const double *Ao = an_odd + (size_t)am * stride_m;
                    for (int j = 0; j < half_c; ++j) {
                        const double *re = Ae + j * half_p;
                        const double *ro = Ao + j * half_p;
                        double yer = 0.0, yei = 0.0, yor = 0.0, yoi = 0.0;
                        for (int i = 0; i < half_p; ++i) {
                            yer += re[i] * ev_r[i];
                            yei += re[i] * ev_i[i];
                            yor += ro[i] * od_r[i];
                            yoi += ro[i] * od_i[i];
                        }
                        spec_c_r[j * n_ph_c + bc] = yer + yor;
                        spec_c_i[j * n_ph_c + bc] = yei + yoi;
                        spec_c_r[(n_th_c - 1 - j) * n_ph_c + bc] = yer - yor;
                        spec_c_i[(n_th_c - 1 - j) * n_ph_c + bc] = yei - yoi;
                    }
                }

                /* 3. Forward azimuthal FFT (-1) into child G_c */
                double *out_r = gc_r + (size_t)ci * n_dir_c;
                double *out_i = gc_i + (size_t)ci * n_dir_c;
                for (int it = 0; it < n_th_c; ++it) {
                    const int base = it * n_ph_c;
                    _fft_235_stockham(n_ph_c, spec_c_r + base, spec_c_i + base,
                                      row_r, row_i, tmp_r, tmp_i, -1);
                    for (int q = 0; q < n_ph_c; ++q) {
                        out_r[base + q] += row_r[q];
                        out_i[base + q] += row_i[q];
                    }
                }
            }
        }
        free(spec_p_r);
        free(spec_p_i);
        free(spec_c_r);
        free(spec_c_i);
        free(row_r);
        free(row_i);
        free(tmp_r);
        free(tmp_i);
        free(ev_r);
        free(ev_i);
        free(od_r);
        free(od_i);
    }
    return alloc_err ? -1 : 0;
}

/* Exact Upward Crossover Bridge: low-freq child M_tilde -> high-freq parent F_p
 * B_r/i[m, i, n] = (-i)^n * (k * s_c)^n / (2n-1)!! * tilde_P_n^m(cos theta_p[i])
 * for i = 0..half_p-1, n = 0..p_c. */
int eval_low_to_high_m2m_3d_c(
    int32_t n_parents, const int32_t *parent_children_loc, int p_c, int n_th_p,
    int n_ph_p, const double *b_r,
    const double *b_i,                      /* ((p_c+1) * half_p * (p_c+1)) */
    const double *sh_r, const double *sh_i, /* (8, n_dir_p): exp(-i k s . delta) */
    const double *mc_r, const double *mc_i, double *fp_r, double *fp_i,
    int num_threads) {
    const int nt = _resolve_threads(num_threads);
    const int nmodes_c = (p_c + 1) * (p_c + 1);
    const int half_p = n_th_p / 2;
    const int n_dir_p = n_th_p * n_ph_p;
    const int stride_m = half_p * (p_c + 1);
    int alloc_err = 0;

#pragma omp parallel num_threads(nt)
    {
        double *spec_p_r =
            (double *)malloc((size_t)n_th_p * n_ph_p * sizeof(double));
        double *spec_p_i =
            (double *)malloc((size_t)n_th_p * n_ph_p * sizeof(double));
        double *row_r = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *row_i = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *tmp_r = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *tmp_i = (double *)malloc((size_t)n_ph_p * sizeof(double));

        if (!spec_p_r || !spec_p_i || !row_r || !row_i || !tmp_r || !tmp_i) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
#pragma omp for schedule(dynamic, 2)
            for (int32_t pi = 0; pi < n_parents; ++pi) {
                double *out_pr = fp_r + (size_t)pi * n_dir_p;
                double *out_pi = fp_i + (size_t)pi * n_dir_p;
                const int32_t *ch = parent_children_loc + (size_t)pi * 8;

                for (int oct = 0; oct < 8; ++oct) {
                    const int32_t cloc = ch[oct];
                    if (cloc < 0)
                        continue;
                    const double *mr = mc_r + (size_t)cloc * nmodes_c;
                    const double *mi = mc_i + (size_t)cloc * nmodes_c;

                    memset(spec_p_r, 0, (size_t)n_th_p * n_ph_p * sizeof(double));
                    memset(spec_p_i, 0, (size_t)n_th_p * n_ph_p * sizeof(double));

                    for (int m = -p_c; m <= p_c; ++m) {
                        const int am = abs(m);
                        int bp = m % n_ph_p;
                        if (bp < 0)
                            bp += n_ph_p;
                        const double *Br = b_r + (size_t)am * stride_m;
                        const double *Bi = b_i + (size_t)am * stride_m;
                        for (int i = 0; i < half_p; ++i) {
                            const double *rr = Br + i * (p_c + 1);
                            const double *ri = Bi + i * (p_c + 1);
                            double ev_r = 0.0, ev_i = 0.0, od_r = 0.0, od_i = 0.0;
                            for (int n = am; n <= p_c; n += 2) {
                                const int id = _sh_idx(n, m);
                                ev_r += rr[n] * mr[id] - ri[n] * mi[id];
                                ev_i += rr[n] * mi[id] + ri[n] * mr[id];
                            }
                            for (int n = am + 1; n <= p_c; n += 2) {
                                const int id = _sh_idx(n, m);
                                od_r += rr[n] * mr[id] - ri[n] * mi[id];
                                od_i += rr[n] * mi[id] + ri[n] * mr[id];
                            }
                            spec_p_r[i * n_ph_p + bp] += ev_r + od_r;
                            spec_p_i[i * n_ph_p + bp] += ev_i + od_i;
                            spec_p_r[(n_th_p - 1 - i) * n_ph_p + bp] += ev_r - od_r;
                            spec_p_i[(n_th_p - 1 - i) * n_ph_p + bp] += ev_i - od_i;
                        }
                    }

                    const double *shr = sh_r + (size_t)oct * n_dir_p;
                    const double *shi = sh_i + (size_t)oct * n_dir_p;
                    for (int it = 0; it < n_th_p; ++it) {
                        const int base = it * n_ph_p;
                        _fft_235_stockham(n_ph_p, spec_p_r + base, spec_p_i + base,
                                          row_r, row_i, tmp_r, tmp_i, +1);
                        for (int q = 0; q < n_ph_p; ++q) {
                            const double xr = row_r[q], xi = row_i[q];
                            const double sr = shr[base + q], si = shi[base + q];
                            out_pr[base + q] += xr * sr - xi * si;
                            out_pi[base + q] += xr * si + xi * sr;
                        }
                    }
                }
            }
        }
        free(spec_p_r);
        free(spec_p_i);
        free(row_r);
        free(row_i);
        free(tmp_r);
        free(tmp_i);
    }
    return alloc_err ? -1 : 0;
}

/* Exact Downward Crossover Bridge: high-freq parent G_p -> low-freq child L_tilde_c
 * A_r/i[m, n, i] = i^n * (k * s_c)^n / (2n-1)!! * w_th_p[i] * (2pi/n_ph_p) *
 * tilde_P_n^m(cos theta_p[i]) */
int eval_high_to_low_l2l_3d_c(
    int32_t n_children, const int32_t *child_parent_loc, const int32_t *child_oct,
    int p_c, int n_th_p, int n_ph_p, const double *a_r,
    const double *a_i,                      /* ((p_c+1) * (p_c+1) * half_p) */
    const double *sh_r, const double *sh_i, /* (8, n_dir_p): exp(+i k s . delta) */
    const double *gp_r, const double *gp_i, double *lc_r, double *lc_i,
    int num_threads) {
    const int nt = _resolve_threads(num_threads);
    const int nmodes_c = (p_c + 1) * (p_c + 1);
    const int half_p = n_th_p / 2;
    const int n_dir_p = n_th_p * n_ph_p;
    const int stride_m = (p_c + 1) * half_p;
    int alloc_err = 0;

#pragma omp parallel num_threads(nt)
    {
        double *spec_p_r =
            (double *)malloc((size_t)n_th_p * n_ph_p * sizeof(double));
        double *spec_p_i =
            (double *)malloc((size_t)n_th_p * n_ph_p * sizeof(double));
        double *row_r = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *row_i = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *tmp_r = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *tmp_i = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *ev_r = (double *)malloc((size_t)half_p * sizeof(double));
        double *ev_i = (double *)malloc((size_t)half_p * sizeof(double));
        double *od_r = (double *)malloc((size_t)half_p * sizeof(double));
        double *od_i = (double *)malloc((size_t)half_p * sizeof(double));

        if (!spec_p_r || !spec_p_i || !row_r || !row_i || !tmp_r || !tmp_i ||
            !ev_r || !ev_i || !od_r || !od_i) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
#pragma omp for schedule(dynamic, 2)
            for (int32_t ci = 0; ci < n_children; ++ci) {
                const int32_t ploc = child_parent_loc[ci];
                if (ploc < 0)
                    continue;
                const int oct = child_oct[ci];
                const double *src_r = gp_r + (size_t)ploc * n_dir_p;
                const double *src_i = gp_i + (size_t)ploc * n_dir_p;
                const double *shr = sh_r + (size_t)oct * n_dir_p;
                const double *shi = sh_i + (size_t)oct * n_dir_p;

                for (int it = 0; it < n_th_p; ++it) {
                    const int base = it * n_ph_p;
                    for (int q = 0; q < n_ph_p; ++q) {
                        const double gr = src_r[base + q], gi = src_i[base + q];
                        const double sr = shr[base + q], si = shi[base + q];
                        row_r[q] = gr * sr - gi * si;
                        row_i[q] = gr * si + gi * sr;
                    }
                    /* Forward azimuthal FFT (-1): sum_q exp(-i m phi_q) * (exp(+ik
                     * s.delta) G_p) */
                    _fft_235_stockham(n_ph_p, row_r, row_i, spec_p_r + base,
                                      spec_p_i + base, tmp_r, tmp_i, -1);
                }

                double *out_r = lc_r + (size_t)ci * nmodes_c;
                double *out_i = lc_i + (size_t)ci * nmodes_c;

                for (int m = -p_c; m <= p_c; ++m) {
                    const int am = abs(m);
                    int bp = m % n_ph_p;
                    if (bp < 0)
                        bp += n_ph_p;
                    for (int i = 0; i < half_p; ++i) {
                        const double ar = spec_p_r[i * n_ph_p + bp];
                        const double ai = spec_p_i[i * n_ph_p + bp];
                        const double br = spec_p_r[(n_th_p - 1 - i) * n_ph_p + bp];
                        const double bi = spec_p_i[(n_th_p - 1 - i) * n_ph_p + bp];
                        ev_r[i] = ar + br;
                        ev_i[i] = ai + bi;
                        od_r[i] = ar - br;
                        od_i[i] = ai - bi;
                    }
                    const double *Ar = a_r + (size_t)am * stride_m;
                    const double *Ai = a_i + (size_t)am * stride_m;
                    for (int n = am; n <= p_c; ++n) {
                        const double *rr = Ar + n * half_p;
                        const double *ri = Ai + n * half_p;
                        const double *vr = (((n - am) & 1) == 0) ? ev_r : od_r;
                        const double *vi = (((n - am) & 1) == 0) ? ev_i : od_i;
                        double sr = 0.0, si = 0.0;
                        for (int i = 0; i < half_p; ++i) {
                            sr += rr[i] * vr[i] - ri[i] * vi[i];
                            si += rr[i] * vi[i] + ri[i] * vr[i];
                        }
                        const int id = _sh_idx(n, m);
                        out_r[id] += sr;
                        out_i[id] += si;
                    }
                }
            }
        }
        free(spec_p_r);
        free(spec_p_i);
        free(row_r);
        free(row_i);
        free(tmp_r);
        free(tmp_i);
        free(ev_r);
        free(ev_i);
        free(od_r);
        free(od_i);
    }
    return alloc_err ? -1 : 0;
}

/* High-Frequency Leaf P2M: F(s_j) += (q - i k (s_j . p)) * exp(-i k s_j . (y - c))
 */
void eval_p2m_high_3d_c(int32_t n_leaves, const int32_t *leaf_box_ids,
                        const int32_t *leaf_loc_ids, const int32_t *src_start,
                        const int32_t *src_end, const double *cx, const double *cy,
                        const double *cz, const double *sx, const double *sy,
                        const double *sz, int has_chg, const double *cr,
                        const double *ci, int has_dip, const double *pxr,
                        const double *pxi, const double *pyr, const double *pyi,
                        const double *pzr, const double *pzi, double kr, double ki,
                        int n_dir, const double *dir_x, const double *dir_y,
                        const double *dir_z, int num_threads, double *f_r,
                        double *f_i) {
    const int nt = _resolve_threads(num_threads);
    const int is_real_k = (ki == 0.0);

#pragma omp parallel for schedule(dynamic, 2) num_threads(nt)
    for (int32_t li = 0; li < n_leaves; ++li) {
        const int32_t b = leaf_box_ids[li];
        const int32_t ss = src_start[b];
        const int32_t se = src_end[b];
        if (ss >= se)
            continue;
        const int32_t loc = leaf_loc_ids[li];
        double *fr = f_r + (size_t)loc * n_dir;
        double *fi = f_i + (size_t)loc * n_dir;
        const double bx = cx[b], by = cy[b], bz = cz[b];

        for (int32_t j = ss; j < se; ++j) {
            const double rx = sx[j] - bx;
            const double ry = sy[j] - by;
            const double rz = sz[j] - bz;
            const double qr = has_chg ? cr[j] : 0.0;
            const double qi = has_chg ? ci[j] : 0.0;
            const double x0 = has_dip ? pxr[j] : 0.0, x1 = has_dip ? pxi[j] : 0.0;
            const double y0 = has_dip ? pyr[j] : 0.0, y1 = has_dip ? pyi[j] : 0.0;
            const double z0 = has_dip ? pzr[j] : 0.0, z1 = has_dip ? pzi[j] : 0.0;

            for (int d = 0; d < n_dir; ++d) {
                const double dot = dir_x[d] * rx + dir_y[d] * ry + dir_z[d] * rz;
                double s_, c_;
                _sincos_d(-kr * dot, &s_, &c_);
                double amp = is_real_k ? 1.0 : exp(ki * dot);
                const double er = amp * c_;
                const double ei = amp * s_;

                double wr = qr, wi = qi;
                if (has_dip) {
                    const double sdp_r =
                        dir_x[d] * x0 + dir_y[d] * y0 + dir_z[d] * z0;
                    const double sdp_i =
                        dir_x[d] * x1 + dir_y[d] * y1 + dir_z[d] * z1;
                    /* -i * (kr + i ki) = ki - i kr */
                    wr += ki * sdp_r + kr * sdp_i;
                    wi += ki * sdp_i - kr * sdp_r;
                }
                fr[d] += wr * er - wi * ei;
                fi[d] += wr * ei + wi * er;
            }
        }
    }
}

/* High-Frequency Leaf L2P: u(x) += sum_d w_d exp(+i k s_d . (x - c)) G(s_d) */
void eval_l2p_high_3d_c(int32_t n_leaves, const int32_t *leaf_box_ids,
                        const int32_t *leaf_loc_ids, const int32_t *tgt_start,
                        const int32_t *tgt_end, const double *cx, const double *cy,
                        const double *cz, const double *tx, const double *ty,
                        const double *tz, double kr, double ki, int n_dir,
                        const double *dir_x, const double *dir_y,
                        const double *dir_z, const double *weights, int pg,
                        int num_threads, const double *g_r, const double *g_i,
                        double *pot_r, double *pot_i, double *gx_r, double *gx_i,
                        double *gy_r, double *gy_i, double *gz_r, double *gz_i) {
    const int nt = _resolve_threads(num_threads);
    const int is_real_k = (ki == 0.0);

#pragma omp parallel for schedule(dynamic, 2) num_threads(nt)
    for (int32_t li = 0; li < n_leaves; ++li) {
        const int32_t b = leaf_box_ids[li];
        const int32_t ts = tgt_start[b];
        const int32_t te = tgt_end[b];
        if (ts >= te)
            continue;
        const int32_t loc = leaf_loc_ids[li];
        const double *gr = g_r + (size_t)loc * n_dir;
        const double *gi = g_i + (size_t)loc * n_dir;
        const double bx = cx[b], by = cy[b], bz = cz[b];

        for (int32_t i = ts; i < te; ++i) {
            const double rx = tx[i] - bx;
            const double ry = ty[i] - by;
            const double rz = tz[i] - bz;
            double pr = 0.0, pi = 0.0;
            double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0, gzr = 0.0, gzi = 0.0;

            for (int d = 0; d < n_dir; ++d) {
                const double dot = dir_x[d] * rx + dir_y[d] * ry + dir_z[d] * rz;
                double s_, c_;
                _sincos_d(kr * dot, &s_, &c_);
                double amp = (is_real_k ? 1.0 : exp(-ki * dot)) * weights[d];
                const double er = amp * c_;
                const double ei = amp * s_;
                const double vr = er * gr[d] - ei * gi[d];
                const double vi = er * gi[d] + ei * gr[d];
                pr += vr;
                pi += vi;
                if (pg == 2) {
                    /* i * (kr + i ki) = -ki + i kr */
                    const double ikv_r = -ki * vr - kr * vi;
                    const double ikv_i = -ki * vi + kr * vr;
                    gxr += dir_x[d] * ikv_r;
                    gxi += dir_x[d] * ikv_i;
                    gyr += dir_y[d] * ikv_r;
                    gyi += dir_y[d] * ikv_i;
                    gzr += dir_z[d] * ikv_r;
                    gzi += dir_z[d] * ikv_i;
                }
            }
            pot_r[i] += pr;
            pot_i[i] += pi;
            if (pg == 2) {
                gx_r[i] += gxr;
                gx_i[i] += gxi;
                gy_r[i] += gyr;
                gy_i[i] += gyi;
                gz_r[i] += gzr;
                gz_i[i] += gzi;
            }
        }
    }
}

/* Helper: upward spherical Hankel h_ell^(1)(z) for ell = 0..L_max */
static void _eval_sph_hankel1_up(int L, double zr, double zi, double *hr,
                                 double *hi) {
    /* h_0^(1)(z) = -i * exp(i z) / z */
    double sr, cr;
    _sincos_d(zr, &sr, &cr);
    double damp = (zi == 0.0) ? 1.0 : exp(-zi);
    /* -i * (cr + i sr) = sr - i cr */
    const double nr = damp * sr;
    const double ni = -damp * cr;
    const double inv_z2 = 1.0 / (zr * zr + zi * zi);
    const double inv_zr = zr * inv_z2;
    const double inv_zi = -zi * inv_z2;
    hr[0] = nr * inv_zr - ni * inv_zi;
    hi[0] = nr * inv_zi + ni * inv_zr;
    if (L == 0)
        return;
    /* h_1^(1)(z) = h_0^(1)(z) * (1/z - i) */
    const double f1r = inv_zr;
    const double f1i = inv_zi - 1.0;
    hr[1] = hr[0] * f1r - hi[0] * f1i;
    hi[1] = hr[0] * f1i + hi[0] * f1r;
    for (int ell = 2; ell <= L; ++ell) {
        const double m = (double)(2 * ell - 1);
        const double cr_ = m * inv_zr;
        const double ci_ = m * inv_zi;
        hr[ell] = (cr_ * hr[ell - 1] - ci_ * hi[ell - 1]) - hr[ell - 2];
        hi[ell] = (cr_ * hi[ell - 1] + ci_ * hr[ell - 1]) - hi[ell - 2];
    }
}

/* High-frequency List 3 (M2P) from high-freq source box F_S to target leaf points
 * Uses Clenshaw T_{L_eff} with automatic P2P fallback if |h_{L_eff}(k d)| > 1e4 */
int eval_list3_high_3d_c(
    int32_t n_tgt_leaves, const int32_t *tgt_leaf_ids, const int32_t *l3_ptr,
    const int32_t *l3_src_box_ids, const int32_t *l3_src_loc_ids,
    const int32_t *src_start, const int32_t *src_end, const int32_t *tgt_start,
    const int32_t *tgt_end, const double *cx, const double *cy, const double *cz,
    const double *sx, const double *sy, const double *sz, const double *tx,
    const double *ty, const double *tz, int has_chg, const double *cr_s,
    const double *ci_s, int has_dip, const double *pxr, const double *pxi,
    const double *pyr, const double *pyi, const double *pzr, const double *pzi,
    double kr, double ki, int L_eff, int n_dir, const double *dir_x,
    const double *dir_y, const double *dir_z, const double *weights, int pg,
    int num_threads, const double *f_r, const double *f_i, double *pot_r,
    double *pot_i, double *gx_r, double *gx_i, double *gy_r, double *gy_i,
    double *gz_r, double *gz_i) {
    const int nt = _resolve_threads(num_threads);
    const int is_real_k = (ki == 0.0);
    const int n_ell = L_eff + 1;
    int alloc_err = 0;

#pragma omp parallel num_threads(nt)
    {
        double *hr = (double *)malloc((size_t)n_ell * sizeof(double));
        double *hi = (double *)malloc((size_t)n_ell * sizeof(double));
        double *cr = (double *)malloc((size_t)n_ell * sizeof(double));
        double *ci = (double *)malloc((size_t)n_ell * sizeof(double));
        double *ar = (double *)malloc((size_t)n_ell * sizeof(double));
        double *br = (double *)malloc((size_t)n_ell * sizeof(double));
        if (!hr || !hi || !cr || !ci || !ar || !br) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
            for (int idx = 0; idx < n_ell; ++idx) {
                int ell = L_eff - idx;
                ar[idx] = (double)(2 * ell + 1) / (double)(ell + 1);
                br[idx] = (double)(ell + 1) / (double)(ell + 2);
            }
#pragma omp for schedule(dynamic, 2)
            for (int32_t ti = 0; ti < n_tgt_leaves; ++ti) {
                const int32_t tb = tgt_leaf_ids[ti];
                const int32_t ts = tgt_start[tb];
                const int32_t te = tgt_end[tb];
                const int32_t p0 = l3_ptr[ti];
                const int32_t p1 = l3_ptr[ti + 1];
                if (ts >= te || p0 >= p1)
                    continue;

                for (int32_t e = p0; e < p1; ++e) {
                    const int32_t sb = l3_src_box_ids[e];
                    const int32_t sloc = l3_src_loc_ids[e];
                    const double bx = cx[sb], by = cy[sb], bz = cz[sb];
                    const double *fsr = f_r + (size_t)sloc * n_dir;
                    const double *fsi = f_i + (size_t)sloc * n_dir;

                    for (int32_t i = ts; i < te; ++i) {
                        const double dx = tx[i] - bx;
                        const double dy = ty[i] - by;
                        const double dz = tz[i] - bz;
                        const double dist = sqrt(dx * dx + dy * dy + dz * dz);
                        _eval_sph_hankel1_up(L_eff, kr * dist, ki * dist, hr, hi);
                        double max_h = fabs(hr[L_eff]) + fabs(hi[L_eff]);
                        if (max_h > 1e4 || !isfinite(max_h)) {
                            /* Safe exact P2P fallback when target is inside Hankel
                             * turning point */
                            double pr = 0.0, pi = 0.0;
                            double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0,
                                   gzr = 0.0, gzi = 0.0;
                            const int32_t ss = src_start[sb], se = src_end[sb];
                            for (int32_t j = ss; j < se; ++j) {
                                const double rx = tx[i] - sx[j];
                                const double ry = ty[i] - sy[j];
                                const double rz = tz[i] - sz[j];
                                const double r2 = rx * rx + ry * ry + rz * rz;
                                if (r2 == 0.0)
                                    continue;
                                _p2p_pair_accumulate(
                                    rx, ry, rz, r2, kr, ki, is_real_k, has_chg,
                                    has_chg ? cr_s[j] : 0.0,
                                    has_chg ? ci_s[j] : 0.0, has_dip,
                                    has_dip ? pxr[j] : 0.0, has_dip ? pxi[j] : 0.0,
                                    has_dip ? pyr[j] : 0.0, has_dip ? pyi[j] : 0.0,
                                    has_dip ? pzr[j] : 0.0, has_dip ? pzi[j] : 0.0,
                                    pg, &pr, &pi, &gxr, &gxi, &gyr, &gyi, &gzr,
                                    &gzi);
                            }
                            pot_r[i] += pr;
                            pot_i[i] += pi;
                            if (pg == 2) {
                                gx_r[i] += gxr;
                                gx_i[i] += gxi;
                                gy_r[i] += gyr;
                                gy_i[i] += gyi;
                                gz_r[i] += gzr;
                                gz_i[i] += gzi;
                            }
                            continue;
                        }

                        /* Build reversed Clenshaw coeffs c_ell = (ik/(4pi)) * i^ell
                         * * (2ell+1) * h_ell */
                        const double inv_4pi =
                            0.079577471545947667884441881686257181;
                        const double ikr = -ki * inv_4pi;
                        const double iki = kr * inv_4pi;
                        for (int idx = 0; idx < n_ell; ++idx) {
                            int ell = L_eff - idx;
                            double w_ = (double)(2 * ell + 1);
                            /* i^ell * (hr + i hi) */
                            double pr_, pi_;
                            int rem = ell & 3;
                            if (rem == 0) {
                                pr_ = hr[ell];
                                pi_ = hi[ell];
                            } else if (rem == 1) {
                                pr_ = -hi[ell];
                                pi_ = hr[ell];
                            } else if (rem == 2) {
                                pr_ = -hr[ell];
                                pi_ = -hi[ell];
                            } else {
                                pr_ = hi[ell];
                                pi_ = -hr[ell];
                            }
                            cr[idx] = w_ * (ikr * pr_ - iki * pi_);
                            ci[idx] = w_ * (ikr * pi_ + iki * pr_);
                        }

                        const double inv_d = 1.0 / dist;
                        const double dxh = dx * inv_d, dyh = dy * inv_d,
                                     dzh = dz * inv_d;
                        double pr = 0.0, pi = 0.0;
                        double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0,
                               gzr = 0.0, gzi = 0.0;

                        for (int d = 0; d < n_dir; ++d) {
                            const double mu =
                                dir_x[d] * dxh + dir_y[d] * dyh + dir_z[d] * dzh;
                            double b1r = 0.0, b1i = 0.0, b2r = 0.0, b2i = 0.0;
                            for (int idx = 0; idx < n_ell; ++idx) {
                                const double am = ar[idx] * mu;
                                const double bv = br[idx];
                                const double b0r = cr[idx] + am * b1r - bv * b2r;
                                const double b0i = ci[idx] + am * b1i - bv * b2i;
                                b2r = b1r;
                                b2i = b1i;
                                b1r = b0r;
                                b1i = b0i;
                            }
                            const double wt = weights[d];
                            const double vr = wt * (b1r * fsr[d] - b1i * fsi[d]);
                            const double vi = wt * (b1r * fsi[d] + b1i * fsr[d]);
                            pr += vr;
                            pi += vi;
                            if (pg == 2) {
                                const double ikv_r = -ki * vr - kr * vi;
                                const double ikv_i = -ki * vi + kr * vr;
                                gxr += dir_x[d] * ikv_r;
                                gxi += dir_x[d] * ikv_i;
                                gyr += dir_y[d] * ikv_r;
                                gyi += dir_y[d] * ikv_i;
                                gzr += dir_z[d] * ikv_r;
                                gzi += dir_z[d] * ikv_i;
                            }
                        }
                        pot_r[i] += pr;
                        pot_i[i] += pi;
                        if (pg == 2) {
                            gx_r[i] += gxr;
                            gx_i[i] += gxi;
                            gy_r[i] += gyr;
                            gy_i[i] += gyi;
                            gz_r[i] += gzr;
                            gz_i[i] += gzi;
                        }
                    }
                }
            }
        }
        free(hr);
        free(hi);
        free(cr);
        free(ci);
        free(ar);
        free(br);
    }
    return alloc_err ? -1 : 0;
}

/* High-frequency List 4 (P2L) from coarser source leaves to high-freq target box
 * G_T Any source too close for L_eff (|h_{L_eff}| > 1e4) is evaluated directly at
 * targets in T! */
int eval_list4_high_3d_c(
    int32_t n_tgt_boxes, const int32_t *tgt_box_ids, const int32_t *tgt_loc_ids,
    const int32_t *l4_ptr, const int32_t *l4_src_box_ids, const int32_t *src_start,
    const int32_t *src_end, const int32_t *tgt_start, const int32_t *tgt_end,
    const double *cx, const double *cy, const double *cz, const double *sx,
    const double *sy, const double *sz, const double *tx, const double *ty,
    const double *tz, int has_chg, const double *cr_s, const double *ci_s,
    int has_dip, const double *pxr, const double *pxi, const double *pyr,
    const double *pyi, const double *pzr, const double *pzi, double kr, double ki,
    int L_eff, int n_dir, const double *dir_x, const double *dir_y,
    const double *dir_z, int pg, int num_threads, double *g_r, double *g_i,
    double *pot_r, double *pot_i, double *gx_r, double *gx_i, double *gy_r,
    double *gy_i, double *gz_r, double *gz_i) {
    const int nt = _resolve_threads(num_threads);
    const int is_real_k = (ki == 0.0);
    const int n_ell = L_eff + 1;
    int alloc_err = 0;

#pragma omp parallel num_threads(nt)
    {
        double *hr = (double *)malloc((size_t)n_ell * sizeof(double));
        double *hi = (double *)malloc((size_t)n_ell * sizeof(double));
        double *cr = (double *)malloc((size_t)n_ell * sizeof(double));
        double *ci = (double *)malloc((size_t)n_ell * sizeof(double));
        double *ar = (double *)malloc((size_t)n_ell * sizeof(double));
        double *br = (double *)malloc((size_t)n_ell * sizeof(double));
        if (!hr || !hi || !cr || !ci || !ar || !br) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
            for (int idx = 0; idx < n_ell; ++idx) {
                int ell = L_eff - idx;
                ar[idx] = (double)(2 * ell + 1) / (double)(ell + 1);
                br[idx] = (double)(ell + 1) / (double)(ell + 2);
            }
#pragma omp for schedule(dynamic, 2)
            for (int32_t ti = 0; ti < n_tgt_boxes; ++ti) {
                const int32_t p0 = l4_ptr[ti];
                const int32_t p1 = l4_ptr[ti + 1];
                if (p0 >= p1)
                    continue;
                const int32_t tb = tgt_box_ids[ti];
                const int32_t tloc = tgt_loc_ids[ti];
                const double bx = cx[tb], by = cy[tb], bz = cz[tb];
                double *gtr = g_r + (size_t)tloc * n_dir;
                double *gti = g_i + (size_t)tloc * n_dir;

                for (int32_t e = p0; e < p1; ++e) {
                    const int32_t sb = l4_src_box_ids[e];
                    const int32_t ss = src_start[sb], se = src_end[sb];
                    for (int32_t j = ss; j < se; ++j) {
                        /* d = c_T - y */
                        const double dx = bx - sx[j];
                        const double dy = by - sy[j];
                        const double dz = bz - sz[j];
                        const double dist = sqrt(dx * dx + dy * dy + dz * dz);
                        _eval_sph_hankel1_up(L_eff, kr * dist, ki * dist, hr, hi);
                        double max_h = fabs(hr[L_eff]) + fabs(hi[L_eff]);
                        if (max_h > 1e4 || !isfinite(max_h)) {
                            const int32_t ts = tgt_start[tb], te = tgt_end[tb];
                            for (int32_t i = ts; i < te; ++i) {
                                const double rx = tx[i] - sx[j];
                                const double ry = ty[i] - sy[j];
                                const double rz = tz[i] - sz[j];
                                const double r2 = rx * rx + ry * ry + rz * rz;
                                if (r2 == 0.0)
                                    continue;
                                double pr = 0.0, pi = 0.0;
                                double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0,
                                       gzr = 0.0, gzi = 0.0;
                                _p2p_pair_accumulate(
                                    rx, ry, rz, r2, kr, ki, is_real_k, has_chg,
                                    has_chg ? cr_s[j] : 0.0,
                                    has_chg ? ci_s[j] : 0.0, has_dip,
                                    has_dip ? pxr[j] : 0.0, has_dip ? pxi[j] : 0.0,
                                    has_dip ? pyr[j] : 0.0, has_dip ? pyi[j] : 0.0,
                                    has_dip ? pzr[j] : 0.0, has_dip ? pzi[j] : 0.0,
                                    pg, &pr, &pi, &gxr, &gxi, &gyr, &gyi, &gzr,
                                    &gzi);
#pragma omp atomic
                                pot_r[i] += pr;
#pragma omp atomic
                                pot_i[i] += pi;
                                if (pg == 2) {
#pragma omp atomic
                                    gx_r[i] += gxr;
#pragma omp atomic
                                    gx_i[i] += gxi;
#pragma omp atomic
                                    gy_r[i] += gyr;
#pragma omp atomic
                                    gy_i[i] += gyi;
#pragma omp atomic
                                    gz_r[i] += gzr;
#pragma omp atomic
                                    gz_i[i] += gzi;
                                }
                            }
                            continue;
                        }

                        const double inv_4pi =
                            0.079577471545947667884441881686257181;
                        const double ikr = -ki * inv_4pi;
                        const double iki = kr * inv_4pi;
                        for (int idx = 0; idx < n_ell; ++idx) {
                            int ell = L_eff - idx;
                            double w_ = (double)(2 * ell + 1);
                            double pr_, pi_;
                            int rem = ell & 3;
                            if (rem == 0) {
                                pr_ = hr[ell];
                                pi_ = hi[ell];
                            } else if (rem == 1) {
                                pr_ = -hi[ell];
                                pi_ = hr[ell];
                            } else if (rem == 2) {
                                pr_ = -hr[ell];
                                pi_ = -hi[ell];
                            } else {
                                pr_ = hi[ell];
                                pi_ = -hr[ell];
                            }
                            cr[idx] = w_ * (ikr * pr_ - iki * pi_);
                            ci[idx] = w_ * (ikr * pi_ + iki * pr_);
                        }

                        const double inv_d = 1.0 / dist;
                        const double dxh = dx * inv_d, dyh = dy * inv_d,
                                     dzh = dz * inv_d;
                        const double qr = has_chg ? cr_s[j] : 0.0;
                        const double qi = has_chg ? ci_s[j] : 0.0;
                        const double x0 = has_dip ? pxr[j] : 0.0,
                                     x1 = has_dip ? pxi[j] : 0.0;
                        const double y0 = has_dip ? pyr[j] : 0.0,
                                     y1 = has_dip ? pyi[j] : 0.0;
                        const double z0 = has_dip ? pzr[j] : 0.0,
                                     z1 = has_dip ? pzi[j] : 0.0;

                        for (int d = 0; d < n_dir; ++d) {
                            const double mu =
                                dir_x[d] * dxh + dir_y[d] * dyh + dir_z[d] * dzh;
                            double b1r = 0.0, b1i = 0.0, b2r = 0.0, b2i = 0.0;
                            for (int idx = 0; idx < n_ell; ++idx) {
                                const double am = ar[idx] * mu;
                                const double bv = br[idx];
                                const double b0r = cr[idx] + am * b1r - bv * b2r;
                                const double b0i = ci[idx] + am * b1i - bv * b2i;
                                b2r = b1r;
                                b2i = b1i;
                                b1r = b0r;
                                b1i = b0i;
                            }
                            double wr = qr, wi = qi;
                            if (has_dip) {
                                const double sdp_r =
                                    dir_x[d] * x0 + dir_y[d] * y0 + dir_z[d] * z0;
                                const double sdp_i =
                                    dir_x[d] * x1 + dir_y[d] * y1 + dir_z[d] * z1;
                                wr += ki * sdp_r + kr * sdp_i;
                                wi += ki * sdp_i - kr * sdp_r;
                            }
                            gtr[d] += wr * b1r - wi * b1i;
                            gti[d] += wr * b1i + wi * b1r;
                        }
                    }
                }
            }
        }
        free(hr);
        free(hi);
        free(cr);
        free(ci);
        free(ar);
        free(br);
    }
    return alloc_err ? -1 : 0;
}
"""


# ---------------------------------------------------------------------------
# 3. Compiled C99+OpenMP Loader & Private Cache
# ---------------------------------------------------------------------------

_C_LIB_LOCK = threading.Lock()
_C_LIB_STATE: dict[str, Any] = {"handle": None, "attempted": False}


def _ptr_f64(arr: np.ndarray) -> Any:
    """Return a ``ctypes`` ``double*`` pointer for a contiguous ``float64`` array."""
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ptr_i32(arr: np.ndarray) -> Any:
    """Return a ``ctypes`` ``int32*`` pointer for a contiguous ``int32`` array."""
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _cpu_fingerprint() -> str:
    """Build an ISA-sensitive cache key tag without exposing host identifiers."""
    parts = [platform.system(), platform.machine()]
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        with contextlib.suppress(OSError):
            for line in cpuinfo.read_text(
                encoding="utf-8", errors="ignore"
            ).splitlines():
                if line.startswith(("flags", "Features")):
                    toks = set(line.split(":", 1)[1].split())
                    feats = sorted(
                        toks
                        & {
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
        base = Path(override) / "wideband_helmholtz_3d"
    else:
        xdg = os.environ.get("XDG_CACHE_HOME")
        root = Path(xdg) if xdg else Path(tempfile.gettempdir())
        uid = getattr(os, "getuid", lambda: 0)()
        base = root / f"volumential_wideband_h3d_{uid}"
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    if base.is_symlink():
        raise PermissionError(f"Refusing to use symlinked cache directory: {base}")
    if hasattr(os, "getuid"):
        st = base.lstat()
        if st.st_uid != os.getuid():
            raise PermissionError(
                f"Cache directory {base} is not owned by current user"
            )
    with contextlib.suppress(OSError):
        os.chmod(base, 0o700)
    return base


def _bind_c_prototypes(lib: ctypes.CDLL) -> None:
    """Attach exact ``ctypes`` argument and return types to all C99 entry points."""
    c_i32 = ctypes.c_int32
    c_int = ctypes.c_int
    c_dbl = ctypes.c_double
    c_vp = ctypes.c_void_p
    p_i32 = ctypes.POINTER(c_i32)
    p_dbl = ctypes.POINTER(c_dbl)

    lib.test_fft_235_3d_c.argtypes = [c_int, p_dbl, p_dbl, p_dbl, p_dbl, c_int]
    lib.test_fft_235_3d_c.restype = c_int

    lib.build_octree_3d_c.argtypes = [
        c_i32,
        p_dbl,
        p_dbl,
        p_dbl,
        c_i32,
        p_dbl,
        p_dbl,
        p_dbl,
        c_i32,
        c_dbl,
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
        ctypes.POINTER(c_vp),
    ]
    lib.build_octree_3d_c.restype = c_int

    lib.export_octree_3d_c.argtypes = [
        c_vp,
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
        p_i32,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
    ]
    lib.export_octree_3d_c.restype = None

    lib.free_octree_3d_c.argtypes = [c_vp]
    lib.free_octree_3d_c.restype = None

    lib.build_lists_3d_c.argtypes = [c_vp]
    lib.build_lists_3d_c.restype = c_vp

    lib.get_list_counts_3d_c.argtypes = [c_vp, p_i32, p_i32, p_i32, p_i32]
    lib.get_list_counts_3d_c.restype = None

    lib.export_lists_3d_c.argtypes = [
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
    lib.export_lists_3d_c.restype = None

    lib.free_lists_3d_c.argtypes = [c_vp]
    lib.free_lists_3d_c.restype = None

    lib.eval_p2p_list1_3d_c.argtypes = [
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
        p_dbl,
        p_dbl,
    ]
    lib.eval_p2p_list1_3d_c.restype = None

    lib.eval_direct_3d_c.argtypes = [
        c_i32,
        p_dbl,
        p_dbl,
        p_dbl,
        c_i32,
        p_dbl,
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
        p_dbl,
        p_dbl,
    ]
    lib.eval_direct_3d_c.restype = None

    lib.eval_p2m_low_3d_c.argtypes = [
        c_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_dbl,
        p_dbl,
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
        p_dbl,
        p_dbl,
        c_dbl,
        c_dbl,
        c_int,
        c_dbl,
        c_int,
        p_dbl,
        p_dbl,
    ]
    lib.eval_p2m_low_3d_c.restype = c_int

    lib.eval_l2p_low_3d_c.argtypes = [
        c_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        c_dbl,
        c_dbl,
        c_int,
        c_dbl,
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
        p_dbl,
        p_dbl,
    ]
    lib.eval_l2p_low_3d_c.restype = c_int

    lib.eval_list3_low_3d_c.argtypes = [
        c_i32,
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
        p_dbl,
        p_dbl,
        c_dbl,
        c_dbl,
        c_int,
        c_dbl,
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
        p_dbl,
        p_dbl,
    ]
    lib.eval_list3_low_3d_c.restype = c_int

    lib.eval_list4_low_3d_c.argtypes = [
        c_i32,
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
        p_dbl,
        p_dbl,
        c_dbl,
        c_dbl,
        c_int,
        c_dbl,
        c_int,
        p_dbl,
        p_dbl,
    ]
    lib.eval_list4_low_3d_c.restype = c_int

    lib.eval_m2m_low_3d_c.argtypes = [
        c_i32,
        p_i32,
        c_int,
        c_int,
        c_int,
        p_dbl,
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
        c_int,
    ]
    lib.eval_m2m_low_3d_c.restype = c_int

    lib.eval_l2l_low_3d_c.argtypes = [
        c_i32,
        p_i32,
        p_i32,
        c_int,
        c_int,
        c_int,
        p_dbl,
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
        c_int,
    ]
    lib.eval_l2l_low_3d_c.restype = c_int

    lib.eval_m2l_pw_axis_3d_c.argtypes = [
        c_i32,
        c_int,
        c_int,
        p_dbl,
        p_dbl,
        p_i32,
        c_int,
        c_int,
        p_i32,
        p_i32,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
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
        p_dbl,
        c_int,
    ]
    lib.eval_m2l_pw_axis_3d_c.restype = c_int

    lib.eval_m2l_rokhlin_3d_c.argtypes = [
        c_i32,
        p_i32,
        p_dbl,
        p_dbl,
        p_dbl,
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
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        c_int,
    ]
    lib.eval_m2l_rokhlin_3d_c.restype = c_int

    lib.eval_m2m_high_3d_c.argtypes = [
        c_i32,
        p_i32,
        c_int,
        c_int,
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
        c_int,
    ]
    lib.eval_m2m_high_3d_c.restype = c_int

    lib.eval_l2l_high_3d_c.argtypes = [
        c_i32,
        p_i32,
        p_i32,
        c_int,
        c_int,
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
        c_int,
    ]
    lib.eval_l2l_high_3d_c.restype = c_int

    lib.eval_low_to_high_m2m_3d_c.argtypes = [
        c_i32,
        p_i32,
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
        c_int,
    ]
    lib.eval_low_to_high_m2m_3d_c.restype = c_int

    lib.eval_high_to_low_l2l_3d_c.argtypes = [
        c_i32,
        p_i32,
        p_i32,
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
        c_int,
    ]
    lib.eval_high_to_low_l2l_3d_c.restype = c_int

    lib.eval_p2m_high_3d_c.argtypes = [
        c_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_dbl,
        p_dbl,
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
        p_dbl,
        p_dbl,
        c_dbl,
        c_dbl,
        c_int,
        p_dbl,
        p_dbl,
        p_dbl,
        c_int,
        p_dbl,
        p_dbl,
    ]
    lib.eval_p2m_high_3d_c.restype = None

    lib.eval_l2p_high_3d_c.argtypes = [
        c_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        c_dbl,
        c_dbl,
        c_int,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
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
        p_dbl,
        p_dbl,
    ]
    lib.eval_l2p_high_3d_c.restype = None

    lib.eval_list3_high_3d_c.argtypes = [
        c_i32,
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
        p_dbl,
        p_dbl,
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
        p_dbl,
        p_dbl,
    ]
    lib.eval_list3_high_3d_c.restype = c_int

    lib.eval_list4_high_3d_c.argtypes = [
        c_i32,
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
        p_dbl,
        p_dbl,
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
        p_dbl,
        p_dbl,
        c_dbl,
        c_dbl,
        c_int,
        c_int,
        p_dbl,
        p_dbl,
        p_dbl,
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
        p_dbl,
        p_dbl,
    ]
    lib.eval_list4_high_3d_c.restype = c_int


def _load_c_lib() -> ctypes.CDLL | None:
    """Compile (if needed) and load the C99+OpenMP 3D wideband Helmholtz library."""
    with _C_LIB_LOCK:
        if _C_LIB_STATE["attempted"]:
            return _C_LIB_STATE["handle"]
        _C_LIB_STATE["attempted"] = True

        cc = _find_compiler()
        if cc is None:
            return None

        try:
            cache_dir = _get_cache_dir()
        except OSError:
            return None

        ext = ".dylib" if platform.system() == "Darwin" else ".so"
        digest = hashlib.sha256(
            f"{cc}|{_cpu_fingerprint()}|{_C_SOURCE}".encode()
        ).hexdigest()[:24]
        so_path = cache_dir / f"libwideband_h3d_{digest}{ext}"

        if not so_path.is_file():
            flag_sets = [
                [
                    "-O3",
                    "-std=c99",
                    "-fPIC",
                    "-shared",
                    "-march=native",
                    "-ffp-contract=fast",
                    "-fno-math-errno",
                    "-fopenmp",
                ],
                ["-O3", "-std=c99", "-fPIC", "-shared", "-fopenmp"],
                ["-O3", "-std=c99", "-fPIC", "-shared"],
            ]
            compiled = False
            with tempfile.TemporaryDirectory(dir=cache_dir) as tmpdir:
                c_file = Path(tmpdir) / "wideband_h3d.c"
                tmp_so = Path(tmpdir) / f"wideband_h3d{ext}"
                c_file.write_text(_C_SOURCE, encoding="utf-8")
                for flags in flag_sets:
                    cmd = [cc, *flags, str(c_file), "-o", str(tmp_so), "-lm"]
                    res = subprocess.run(
                        cmd,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if res.returncode == 0 and tmp_so.is_file():
                        os.replace(tmp_so, so_path)
                        compiled = True
                        break
            if not compiled:
                return None

        try:
            lib = ctypes.CDLL(str(so_path))
            _bind_c_prototypes(lib)
            _C_LIB_STATE["handle"] = lib
        except OSError:
            _C_LIB_STATE["handle"] = None
        return _C_LIB_STATE["handle"]


def wideband_helmholtz_3d_c_available() -> bool:
    """Return ``True`` if the compiled C99+OpenMP 3D wideband kernel is available."""
    return _load_c_lib() is not None


# ---------------------------------------------------------------------------
# 4. Mathematical Operators, Quadratures & Order/Crossover Selectors
# ---------------------------------------------------------------------------

#: Canonical 15 unique squared radii ``r^2 / H^2`` for 3D List-2 cousin offsets.
_CANONICAL_3D_R2: tuple[int, ...] = (
    4,
    5,
    6,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    17,
    18,
    19,
    22,
    27,
)
_R2_TO_RAD_ID: dict[int, int] = {r2: i for i, r2 in enumerate(_CANONICAL_3D_R2)}


def _next_5smooth_even(n: int) -> int:
    """Return the smallest even 5-smooth integer ``>= max(2, n)``."""
    target = max(2, int(n))
    if target % 2 == 1:
        target += 1
    while True:
        v = target
        while (v % 2) == 0:
            v //= 2
        while (v % 3) == 0:
            v //= 3
        while (v % 5) == 0:
            v //= 5
        if v == 1:
            return target
        target += 2


def _schmidt_pnm(p: int, u: np.ndarray | float) -> np.ndarray:
    """Evaluate Schmidt semi-normalized ``P~_n^m(u)`` (no CS phase) for
    ``0 <= m <= n <= p``.
    """
    u_arr = np.asarray(u, dtype=np.float64)
    s = np.sqrt(np.maximum(0.0, 1.0 - u_arr * u_arr))
    out = np.zeros((p + 1, p + 1, *u_arr.shape), dtype=np.float64)
    out[0, 0] = 1.0
    for m in range(1, p + 1):
        out[m, m] = math.sqrt((2 * m - 1) / (2 * m)) * s * out[m - 1, m - 1]
    for m in range(p):
        out[m + 1, m] = math.sqrt(2 * m + 1) * u_arr * out[m, m]
        for n in range(m + 2, p + 1):
            denom = math.sqrt(n * n - m * m)
            c1 = (2 * n - 1) / denom
            c2 = math.sqrt((n - 1) ** 2 - m * m) / denom
            out[n, m] = c1 * u_arr * out[n - 1, m] - c2 * out[n - 2, m]
    return out


def _scaled_jn_hat(p: int, z: complex) -> np.ndarray:
    """Compute ``j_hat_n(z) = (2n+1)!! j_n(z) / z^n`` stably for complex ``z``."""
    zc = complex(z)
    out = np.zeros(p + 1, dtype=np.complex128)
    z2 = zc * zc
    if abs(zc) < 0.5:
        for n in range(p + 1):
            term = 1.0 + 0.0j
            acc = term
            for r in range(1, 35):
                term *= -0.5 * z2 / (r * (2 * n + 2 * r + 1))
                acc += term
                if abs(term) < 1e-16 * abs(acc):
                    break
            out[n] = acc
        return out
    m_top = max(p + 25, math.ceil(abs(zc)) + 30)
    rat = 1.0 + 0.0j
    ratios = np.empty(p, dtype=np.complex128)
    for n in range(m_top, -1, -1):
        rat = 1.0 / (1.0 - (z2 / ((2 * n + 3) * (2 * n + 5))) * rat)
        if n < p:
            ratios[n] = rat
    out[0] = np.sin(zc) / zc
    for n in range(p):
        out[n + 1] = out[n] * ratios[n]
    return out


def _sph_hankel1_vec(l_max: int, z: complex) -> np.ndarray:
    """Compute spherical Hankel functions ``h_ell^(1)(z)`` for ``ell = 0..l_max``."""
    zc = complex(z)
    out = np.empty(l_max + 1, dtype=np.complex128)
    out[0] = -1j * np.exp(1j * zc) / zc
    if l_max == 0:
        return out
    out[1] = out[0] * (1.0 / zc - 1j)
    inv_z = 1.0 / zc
    for ell in range(2, l_max + 1):
        out[ell] = ((2 * ell - 1) * inv_z) * out[ell - 1] - out[ell - 2]
    return out


def _select_crossover_kh(tol: float, manual_kh: float | None) -> float:
    """Select the low-to-high frequency crossover ``k_r * H`` for ``tol``."""
    if manual_kh is not None:
        return float(manual_kh)
    digits = -math.log10(max(min(tol, 1e-1), 1e-14))
    if digits <= 6.2:
        return 10.0
    if digits <= 9.2:
        return 16.0
    return 24.0


def _select_low_order(kh_abs: float, tol: float) -> int:
    """Select spherical harmonic truncation order ``p`` for a low-frequency box."""
    digits = max(2.0, -math.log10(max(min(tol, 1e-1), 1e-14)))
    p_base = math.ceil(2.45 * digits + 1.0)
    if kh_abs > 1e-8:
        p_wave = math.ceil(
                1.02 * kh_abs
                + 0.44 * (digits**0.75) * (max(kh_abs, 0.25) ** (1.0 / 3.0))
            )
        return max(4, p_base + p_wave)
    return max(4, p_base)


def _select_rokhlin_bandwidth(k: complex, box_size: float, tol: float) -> int:
    """Select Rokhlin truncation order ``L`` for a high-frequency 3D box."""
    kh = abs(k) * box_size
    digits = max(2.0, -math.log10(max(min(tol, 1e-1), 1e-14)))
    x = math.sqrt(3.0) * kh
    l_raw = math.ceil(x + 1.25 * (digits**0.75) * (max(x, 1.0) ** (1.0 / 3.0)) + 2.0)
    # Cap L so |h_L^(1)(2 * k * H)| stays safely below 2e3 to avoid FP64 loss.
    h_vals = _sph_hankel1_vec(l_raw + 4, 2.0 * k * box_size)
    l_safe = l_raw
    while l_safe > math.ceil(x) + 4 and abs(h_vals[l_safe]) > 2.5e3:
        l_safe -= 1
    return max(4, l_safe)


def _select_default_ncrit(n_src: int, n_tgt: int, tol: float, kd: float) -> int:
    """Choose a balanced default leaf capacity ``ncrit`` for 3D Helmholtz."""
    digits = max(2.0, -math.log10(max(min(tol, 1e-1), 1e-14)))
    base = round(40.0 + 11.0 * digits)
    if kd >= 32.0:
        base = round(base * 0.90)
    n_tot = max(n_src, n_tgt)
    if n_tot < 2000:
        base = min(base, max(16, n_tot // 16))
    return max(16, min(base, 256))


def _build_rotation_blocks(
    p: int, rot_mat: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build block-diagonal ``conj(D^(n)(R))`` for ``n = 0..p`` via S2 projection.

    Returns ``(dr_flat, di_flat, d_off)`` where ``dr_flat + 1j*di_flat`` stores
    ``conj(D^(n)(R))`` sequentially for ``n = 0..p`` so both ``M_tilde`` and
    ``L_tilde`` transform via ``v' = conj(D) @ v``.
    """
    n_th = p + 1
    n_ph = 2 * p + 1
    u, wu = roots_legendre(n_th)
    s_th = np.sqrt(np.maximum(0.0, 1.0 - u * u))
    phi = (2.0 * math.pi / n_ph) * np.arange(n_ph, dtype=np.float64)
    w_phi = 2.0 * math.pi / n_ph

    sx = (s_th[:, None] * np.cos(phi)[None, :]).ravel()
    sy = (s_th[:, None] * np.sin(phi)[None, :]).ravel()
    sz = np.broadcast_to(u[:, None], (n_th, n_ph)).ravel()
    np.broadcast_to(wu[:, None] * w_phi, (n_th, n_ph)).ravel()

    rx = rot_mat[0, 0] * sx + rot_mat[0, 1] * sy + rot_mat[0, 2] * sz
    ry = rot_mat[1, 0] * sx + rot_mat[1, 1] * sy + rot_mat[1, 2] * sz
    rz = np.clip(
        rot_mat[2, 0] * sx + rot_mat[2, 1] * sy + rot_mat[2, 2] * sz, -1.0, 1.0
    )
    rphi = np.arctan2(ry, rx)

    # Exploit tensor-product structure for original grid (only n_th unique u values!)
    p_orig_1d = _schmidt_pnm(p, u)  # (p+1, p+1, n_th)
    p_rot = _schmidt_pnm(p, rz)  # (p+1, p+1, n_th*n_ph)

    ms_all = np.arange(-p, p + 1, dtype=np.float64)
    e_orig_1d = np.exp(-1j * ms_all[:, None] * phi[None, :])  # conj(e^{i m phi})
    e_rot = np.exp(1j * ms_all[:, None] * rphi[None, :])

    d_off = np.zeros(p + 1, dtype=np.int32)
    total = 0
    for n in range(p + 1):
        d_off[n] = total
        total += (2 * n + 1) * (2 * n + 1)

    dr_flat = np.empty(total, dtype=np.float64)
    di_flat = np.empty(total, dtype=np.float64)

    for n in range(p + 1):
        sz_n = 2 * n + 1
        am = np.abs(np.arange(-n, n + 1))
        # (sz_n, n_th, n_ph) weighted by wt = wu * w_phi
        y_orig_w_conj = (
            (p_orig_1d[n, am, :] * (wu[None, :] * w_phi))[:, :, None]
            * e_orig_1d[p - n : p + n + 1, None, :]
        ).reshape(sz_n, n_th * n_ph)
        y_rot = p_rot[n, am, :] * e_rot[p - n : p + n + 1, :]
        d_n = ((2 * n + 1) / (4.0 * math.pi)) * (y_rot @ y_orig_w_conj.T)
        dc = np.conj(d_n).ravel()
        off = int(d_off[n])
        dr_flat[off : off + sz_n * sz_n] = dc.real
        di_flat[off : off + sz_n * sz_n] = dc.imag

    return dr_flat, di_flat, d_off


@lru_cache(maxsize=16)
def _build_octant_wigner_tables(
    p_max: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build cached Wigner ``d`` tables for octant shifts and ``cos/sin`` angles."""
    c_th = 1.0 / math.sqrt(3.0)
    s_th = math.sqrt(2.0 / 3.0)
    # R_y(-theta_0) aligns (s_th, 0, c_th) onto (0, 0, 1)
    r_pos = np.array(
        [[c_th, 0.0, -s_th], [0.0, 1.0, 0.0], [s_th, 0.0, c_th]], dtype=np.float64
    )
    # R_y(-(pi - theta_0)) aligns (s_th, 0, -c_th) onto (0, 0, 1)
    r_neg = np.array(
        [[-c_th, 0.0, -s_th], [0.0, 1.0, 0.0], [s_th, 0.0, -c_th]], dtype=np.float64
    )
    d_pos, _, d_off = _build_rotation_blocks(p_max, r_pos)
    d_neg, _, _ = _build_rotation_blocks(p_max, r_neg)

    # 4 xy octant azimuths: q_xy = (ox | (oy << 1))
    # q=0: (-,-)->-3pi/4; q=1: (+,-)->-pi/4; q=2: (-,+)->+3pi/4; q=3: (+,+)->+pi/4
    phis = np.array(
        [-0.75 * math.pi, -0.25 * math.pi, 0.75 * math.pi, 0.25 * math.pi],
        dtype=np.float64,
    )
    ms = np.arange(p_max + 1, dtype=np.float64)
    c_phi_tab = np.ascontiguousarray(
        np.cos(phis[:, None] * ms[None, :]), dtype=np.float64
    )
    s_phi_tab = np.ascontiguousarray(
        np.sin(phis[:, None] * ms[None, :]), dtype=np.float64
    )
    return (
        np.ascontiguousarray(d_pos, dtype=np.float64),
        np.ascontiguousarray(d_neg, dtype=np.float64),
        np.ascontiguousarray(d_off, dtype=np.int32),
        c_phi_tab,
        s_phi_tab,
    )


@lru_cache(maxsize=16)
def _build_axis_wigner_tables(
    p_max: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build cached cyclic axis rotation tables
    ``(rot_y_r, rot_y_i, rot_x_r, rot_x_i, off)``.
    """
    r_y2z = np.array(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
    )
    ry_r, ry_i, r_off = _build_rotation_blocks(p_max, r_y2z)
    # R_x2z = R_y2z^T = R_y2z^{-1} => conj(D(R_x2z)) = conj(D(R_y2z))^H!
    rx_r = np.empty_like(ry_r)
    rx_i = np.empty_like(ry_i)
    for n in range(p_max + 1):
        sz = 2 * n + 1
        off = int(r_off[n])
        br = ry_r[off : off + sz * sz].reshape(sz, sz)
        bi = ry_i[off : off + sz * sz].reshape(sz, sz)
        rx_r[off : off + sz * sz] = br.T.ravel()
        rx_i[off : off + sz * sz] = (-bi.T).ravel()
    return (
        np.ascontiguousarray(ry_r, dtype=np.float64),
        np.ascontiguousarray(ry_i, dtype=np.float64),
        np.ascontiguousarray(rx_r, dtype=np.float64),
        np.ascontiguousarray(rx_i, dtype=np.float64),
        np.ascontiguousarray(r_off, dtype=np.int32),
    )


def _build_coaxial_m2m_l2l(
    p_p: int, p_c: int, k: complex, s_p: float, s_c: float, delta: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build coaxial ``+z`` M2M and L2L shift matrices for ``m <= min(p_p, p_c)``."""
    p_max = max(p_p, p_c)
    p_min = min(p_p, p_c)
    ell_max = p_p + p_c
    u, wu = roots_legendre(ell_max + 2)
    p_mat = _schmidt_pnm(p_max, u)  # (p_max+1, p_max+1, nq)
    pl_mat = _schmidt_pnm(ell_max, u)[:, 0, :]  # (ell_max+1, nq)
    jh = _scaled_jn_hat(ell_max, k * delta)

    ldf = np.zeros(ell_max + 3, dtype=np.float64)
    for n in range(1, ell_max + 3):
        ldf[n] = ldf[n - 1] + math.log(2 * n - 1)

    m2m = np.zeros((p_min + 1, p_p + 1, p_c + 1), dtype=np.complex128)
    l2l = np.zeros((p_min + 1, p_c + 1, p_p + 1), dtype=np.complex128)

    # Precompute vectorized ell-weighted Legendre kernels for each diff d = nc - np_
    # For fixed (np_, nc), ell runs over |np_-nc| .. np_+nc in steps of 2:
    # M2M term(ell) = 0.5 * (2*np_+1) * i^{(np_-nc-ell)%4}
    #                 * exp(ldf[np_] - ldf[nc] - ldf[ell])
    #                 * (s_c^{nc} / s_p^{np_}) * delta^ell
    #                 * k^{ell+nc-np_} * jh[ell] * P_ell(u).
    # Dependence on ell separates via delta^ell * k^ell * jh[ell] * (-i)^ell
    # / (2*ell-1)!! .
    ells = np.arange(ell_max + 1, dtype=np.int32)
    neg_i = np.array([1.0, -1.0j, -1.0, 1.0j], dtype=np.complex128)[ells & 3]
    pos_i = np.array([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex128)[ells & 3]
    inv_df_ell = np.exp(-ldf[: ell_max + 1])
    # For k == 0 or tiny k, avoid dividing by k^{np_-nc}; split by (np_, nc).
    # Instead, notice (k delta)^ell / k^{np_ - nc} = delta^ell * k^{ell + nc - np_}!
    # Group by r = ell + nc - np_ >= 0 (even): g_mat[ell] = 0.5 * pl_mat[ell] * wu.
    pl_w = 0.5 * (pl_mat * wu[None, :])  # (ell_max+1, nq)
    delta_pow = np.array(
        [delta**ell for ell in range(ell_max + 1)], dtype=np.float64
    )
    sc_pow = np.array([s_c**n for n in range(p_c + 1)], dtype=np.float64)
    sp_inv = np.array([s_p ** (-n) for n in range(p_p + 1)], dtype=np.float64)
    k_pows = np.array([k**e for e in range(2 * p_max + 2)], dtype=np.complex128)
    phases = np.array([1.0 + 0.0j, 1.0j, -1.0 + 0.0j, -1.0j], dtype=np.complex128)
    ell_base = inv_df_ell * delta_pow * jh  # (ell_max+1,)

    # Compute the 1D weight vector over u once per (np_, nc) (independent of m):
    # W_m2m[np_, nc, :] and W_l2l[nc, np_, :]; then each m-step is one matmul.
    nq = u.size
    w_m2m_u = np.zeros((p_p + 1, p_c + 1, nq), dtype=np.complex128)
    w_l2l_u = np.zeros((p_p + 1, p_c + 1, nq), dtype=np.complex128)
    for np_ in range(p_p + 1):
        for nc in range(p_c + 1):
            ell_lo = abs(np_ - nc)
            ell_hi = np_ + nc
            es = np.arange(ell_lo, ell_hi + 1, 2, dtype=np.int32)
            kp = k_pows[es + (nc - np_)] * ell_base[es]
            base_s = sc_pow[nc] * sp_inv[np_]
            ph_m = phases[(np_ - nc) & 3] * neg_i[es]
            cm = (
                ph_m * ((2 * np_ + 1) * math.exp(ldf[np_] - ldf[nc]) * base_s)
            ) * kp
            w_m2m_u[np_, nc] = cm @ pl_w[es]

            ph_l = phases[(nc - np_) & 3] * pos_i[es]
            cl = (ph_l * (math.exp(ldf[np_ + 1] - ldf[nc]) * base_s)) * kp
            w_l2l_u[np_, nc] = cl @ pl_w[es]

    for m in range(p_min + 1):
        # P_np: (p_p+1-m, nq), P_nc: (p_c+1-m, nq)
        # m2m[m, np_, nc] = sum_q P[np_, m, q] * P[nc, m, q] * w_m2m_u[np_, nc, q]
        p_p_m = p_mat[m : p_p + 1, m, :]  # (np_cnt, nq)
        p_c_m = p_mat[m : p_c + 1, m, :]  # (nc_cnt, nq)
        prod_m = p_p_m[:, None, :] * p_c_m[None, :, :]  # (np_cnt, nc_cnt, nq)
        m2m[m, m : p_p + 1, m : p_c + 1] = np.einsum(
            "ijq,ijq->ij", prod_m, w_m2m_u[m : p_p + 1, m : p_c + 1, :]
        )
        l2l[m, m : p_c + 1, m : p_p + 1] = np.einsum(
            "ijq,ijq->ji", prod_m, w_l2l_u[m : p_p + 1, m : p_c + 1, :]
        )

    return (
        np.ascontiguousarray(m2m.real, dtype=np.float64),
        np.ascontiguousarray(m2m.imag, dtype=np.float64),
        np.ascontiguousarray(l2l.real, dtype=np.float64),
        np.ascontiguousarray(l2l.imag, dtype=np.float64),
    )


def _eval_q_tilde_rad(
    p: int, gam: np.ndarray, xi: np.ndarray, k: complex, rscale: float
) -> np.ndarray:
    """Compute scaled M2E/E2L matrix ``Q_tilde[m, j, n]`` without dividing by k."""
    n_rad = gam.size
    out = np.zeros((p + 1, n_rad, p + 1), dtype=np.complex128)
    ig_s = 1j * gam * rscale
    xi_s = xi * rscale
    ks2 = (k * rscale) ** 2

    out[0, :, 0] = 1.0
    for m in range(1, p + 1):
        out[m, :, m] = (xi_s / math.sqrt(2 * m * (2 * m - 1))) * out[m - 1, :, m - 1]
    for m in range(p):
        out[m, :, m + 1] = (ig_s / math.sqrt(2 * m + 1)) * out[m, :, m]
        for n in range(m + 2, p + 1):
            denom = math.sqrt(n * n - m * m)
            c2 = math.sqrt((n - 1) ** 2 - m * m) / ((2 * n - 1) * (2 * n - 3))
            out[m, :, n] = (
                ig_s * out[m, :, n - 1] - (c2 * ks2) * out[m, :, n - 2]
            ) / denom
    return out


@dataclass
class _PWAxisPlan:
    """Precomputed plane-wave tables for one axis pair (``±z``, ``±y``, ``±x``)."""

    n_rad: int
    n_dir: int
    ring_off: np.ndarray
    ring_m: np.ndarray
    cos_phi: np.ndarray
    sin_phi: np.ndarray
    qm2e_r: np.ndarray
    qm2e_i: np.ndarray
    qe2l_r: np.ndarray
    qe2l_i: np.ndarray
    t_uv_r: np.ndarray
    t_uv_i: np.ndarray
    t_w_r: np.ndarray
    t_w_i: np.ndarray


def _build_pw_level_plans(
    k: complex, box_size: float, p: int, rscale: float, tol: float
) -> tuple[_PWAxisPlan, _PWAxisPlan, _PWAxisPlan]:
    """Build compact Sommerfeld plane-wave M2L plans for ``±z``, ``±y``, ``±x``."""
    kc = complex(k)
    digits = max(2, min(12, math.ceil(-math.log10(max(min(tol, 1e-1), 1e-13)))))
    kr_h = kc.real * box_size
    ki_h = kc.imag * box_size
    # Account for exponential decay exp(-ki*H) when choosing evanescent digits.
    digits_ev = min(13, digits + math.ceil(ki_h / math.log(10.0)))
    if ki_h > 0.35:
        digits_ev = min(13, digits_ev + 1)

    gamma_list: list[complex] = []
    xi_list: list[complex] = []
    w_list: list[complex] = []

    if ki_h <= 0.35:
        # Use GGQ[digits - 1] only at digits == 6 (1e-6) where worst-corner GGQ[5]
        # still gives ~2e-7 on boxes; keep full digits for tol <= 1e-7.
        d_ggq = 5 if (digits_ev == 6 and ki_h == 0.0) else digits_ev
        lam_u, w_u = _get_evanescent_ggq(d_ggq)
        kh_abs = abs(kc) * box_size
        if kh_abs > 1e-12:
            # Propagating integral on u in [0, 1]
            n_prop = max(
                2,
                math.ceil(
                        2.25 * kh_abs
                        + digits * 0.90 * (kh_abs / (kh_abs + 0.35))
                        + 1.0
                    ),
            )
            ug, wg = roots_legendre(n_prop)
            u = 0.5 * (ug + 1.0)
            wu = 0.5 * wg
            for ui, wui in zip(u, wu, strict=True):
                gamma_list.append(-1j * kc * float(ui))
                xi_list.append(kc * math.sqrt(max(0.0, 1.0 - float(ui) * float(ui))))
                w_list.append(1j * kc * float(wui))
        for li, wi in zip(lam_u, w_u, strict=True):
            l_phys = float(li) / box_size
            gamma_list.append(complex(l_phys, 0.0))
            xi_list.append(complex(np.sqrt(l_phys * l_phys + kc * kc)))
            w_list.append(complex(float(wi) / box_size, 0.0))
    else:
        if kr_h > 1e-10:
            n_a = max(10, math.ceil(3.2 * kr_h + digits * 1.8))
            tg, wg = roots_legendre(n_a)
            s = 0.5 * (tg + 1.0)
            ws_s = 0.5 * wg
            u = s * s
            du_ds = 2.0 * s
            for ui, dui, wsi in zip(u, du_ds, ws_s, strict=True):
                xi_v = kc.real * math.sqrt(max(0.0, 1.0 - float(ui) * float(ui)))
                g = complex(np.sqrt(xi_v * xi_v - kc * kc))
                if g.real < 0.0:
                    g = -g
                gamma_list.append(g)
                xi_list.append(complex(xi_v, 0.0))
                w_list.append((kc.real * kc.real * float(ui) / g) * float(dui * wsi))
        # Damped real-xi evanescent panels with graded sub-panel near lam = 0
        lam_max = max(8.0, (digits_ev + 1) * math.log(10.0) + 3.0)
        edges = [0.0, 0.35, 1.2, 3.0]
        cur_e = 3.0
        while cur_e < lam_max:
            cur_e = min(lam_max, cur_e + 3.0)
            edges.append(cur_e)
        n_per = max(8, digits + 4)
        tg, wg = roots_legendre(n_per)
        for a, b in itertools.pairwise(edges):
            lams = (0.5 * (b - a) * tg + 0.5 * (a + b)) / box_size
            wls = (0.5 * (b - a) * wg) / box_size
            for l_phys, wl in zip(lams, wls, strict=True):
                xi_v = math.sqrt(kc.real * kc.real + float(l_phys) * float(l_phys))
                g = complex(np.sqrt(xi_v * xi_v - kc * kc))
                if g.real < 0.0:
                    g = -g
                gamma_list.append(g)
                xi_list.append(complex(xi_v, 0.0))
                w_list.append((float(l_phys) / g) * float(wl))

    gamma = np.asarray(gamma_list, dtype=np.complex128)
    xi = np.asarray(xi_list, dtype=np.complex128)
    w_rad = np.asarray(w_list, dtype=np.complex128)
    n_rad = int(gamma.size)

    # Base Q_tilde[m, j, n] shared by all 3 axes!
    q_base = _eval_q_tilde_rad(p, gamma, xi, kc, rscale)
    ns = np.arange(p + 1, dtype=np.int32)
    rot_m2e = np.array([1.0, -1.0j, -1.0, 1.0j], dtype=np.complex128)[ns & 3]
    rot_e2l = np.array([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex128)[ns & 3]
    qm2e = q_base * rot_m2e[None, None, :]
    qm2e_r = np.ascontiguousarray(qm2e.real, dtype=np.float64)
    qm2e_i = np.ascontiguousarray(qm2e.imag, dtype=np.float64)

    def _make_axis_plan(rho_max_factor: float) -> _PWAxisPlan:
        rho_max = rho_max_factor * box_size
        ring_m = np.empty(n_rad, dtype=np.int32)
        for j in range(n_rad):
            amp = (
                abs(w_rad[j])
                * box_size
                * math.exp(-min(50.0, gamma[j].real * box_size))
            )
            if amp < tol * 1e-3:
                ring_m[j] = 1
                continue
            bw = abs(xi[j]) * rho_max
            im_fac = math.exp(min(40.0, abs(xi[j].imag) * rho_max))
            target = tol * 0.30 / max(amp * im_fac, 1e-30)
            if target >= 1.0:
                ring_m[j] = 1
                continue
            # Fast bracketed search using Debye/Airy initial guess
            d_eff = max(0.5, -math.log10(max(target, 1e-15)))
            m_lo = max(2, math.ceil(bw) + 1)
            m_guess = max(
                m_lo,
                math.ceil(
                        bw
                        + 1.15 * (d_eff**0.7) * (max(bw, 1.0) ** (1.0 / 3.0))
                        + 1.0
                    ),
            )
            m_val = min(256, m_guess)
            while m_val > m_lo and 2.0 * abs(float(jv(m_val - 1, bw))) < target:
                m_val -= 1
            while m_val < 256 and 2.0 * abs(float(jv(m_val, bw))) >= target:
                m_val += 1
            ring_m[j] = m_val

        ring_off = np.zeros(n_rad + 1, dtype=np.int32)
        np.cumsum(ring_m, out=ring_off[1:])
        n_dir = int(ring_off[-1])

        cos_phi = np.empty(n_dir, dtype=np.float64)
        sin_phi = np.empty(n_dir, dtype=np.float64)
        gamma_d = np.empty(n_dir, dtype=np.complex128)
        xi_d = np.empty(n_dir, dtype=np.complex128)
        for j in range(n_rad):
            m_val = int(ring_m[j])
            d0 = int(ring_off[j])
            ang = (2.0 * math.pi / m_val) * np.arange(m_val, dtype=np.float64)
            cos_phi[d0 : d0 + m_val] = np.cos(ang)
            sin_phi[d0 : d0 + m_val] = np.sin(ang)
            gamma_d[d0 : d0 + m_val] = gamma[j]
            xi_d[d0 : d0 + m_val] = xi[j]

        # qe2l[m, j, n] = i^n * Q_tilde[m, j, n] * (w_rad[j] / M_j)
        w_scale = w_rad / ring_m.astype(np.float64)
        qe2l = q_base * (w_scale[None, :, None] * rot_e2l[None, None, :])

        # Precompute 49 transverse shifts:
        # T_uv[(du+3)*7 + (dv+3), d] = exp(i xi H (du cos + dv sin))
        t_uv = np.empty((49, n_dir), dtype=np.complex128)
        for du in range(-3, 4):
            for dv in range(-3, 4):
                idx = (du + 3) * 7 + (dv + 3)
                t_uv[idx] = np.exp(
                    1j * xi_d * (box_size * (du * cos_phi + dv * sin_phi))
                )
        # Axial shifts T_w[0] for |dw|=2, T_w[1] for |dw|=3
        t_w = np.empty((2, n_dir), dtype=np.complex128)
        t_w[0] = np.exp(-gamma_d * (2.0 * box_size))
        t_w[1] = np.exp(-gamma_d * (3.0 * box_size))

        return _PWAxisPlan(
            n_rad=n_rad,
            n_dir=n_dir,
            ring_off=ring_off,
            ring_m=ring_m,
            cos_phi=np.ascontiguousarray(cos_phi, dtype=np.float64),
            sin_phi=np.ascontiguousarray(sin_phi, dtype=np.float64),
            qm2e_r=qm2e_r,
            qm2e_i=qm2e_i,
            qe2l_r=np.ascontiguousarray(qe2l.real, dtype=np.float64),
            qe2l_i=np.ascontiguousarray(qe2l.imag, dtype=np.float64),
            t_uv_r=np.ascontiguousarray(t_uv.real, dtype=np.float64),
            t_uv_i=np.ascontiguousarray(t_uv.imag, dtype=np.float64),
            t_w_r=np.ascontiguousarray(t_w.real, dtype=np.float64),
            t_w_i=np.ascontiguousarray(t_w.imag, dtype=np.float64),
        )

    plan_z = _make_axis_plan(4.0 * math.sqrt(2.0))
    plan_y = _make_axis_plan(math.sqrt(20.0))
    plan_x = _make_axis_plan(2.0 * math.sqrt(2.0))
    return plan_z, plan_y, plan_x


@dataclass
class _RokhlinGrid3D:
    """Gauss--Legendre polar x 5-smooth azimuthal spherical signature grid."""

    L: int
    n_th: int
    n_ph: int
    n_dir: int
    u_th: np.ndarray
    w_th: np.ndarray
    dir_x: np.ndarray
    dir_y: np.ndarray
    dir_z: np.ndarray
    weights: np.ndarray
    c_rev_r: np.ndarray
    c_rev_i: np.ndarray
    a_rev: np.ndarray
    b_rev: np.ndarray


def _build_rokhlin_grid(k: complex, box_size: float, l_bw: int) -> _RokhlinGrid3D:
    """Construct spherical quadrature grid and 15-radius Clenshaw table."""
    n_th = l_bw + 1
    if (n_th % 2) == 1:
        n_th += 1
    n_ph = _next_5smooth_even(2 * l_bw + 2)
    u_th, w_th = roots_legendre(n_th)
    # Reverse to descending cos(theta) (1 -> -1) with exact anti-symmetry
    u_th = np.ascontiguousarray(u_th[::-1], dtype=np.float64)
    w_th = np.ascontiguousarray(w_th[::-1], dtype=np.float64)
    s_th = np.sqrt(np.maximum(0.0, 1.0 - u_th * u_th))
    phi = (2.0 * math.pi / n_ph) * np.arange(n_ph, dtype=np.float64)
    w_phi = 2.0 * math.pi / n_ph

    dir_x = np.ascontiguousarray(
        (s_th[:, None] * np.cos(phi)[None, :]).ravel(), dtype=np.float64
    )
    dir_y = np.ascontiguousarray(
        (s_th[:, None] * np.sin(phi)[None, :]).ravel(), dtype=np.float64
    )
    dir_z = np.ascontiguousarray(
        np.broadcast_to(u_th[:, None], (n_th, n_ph)).ravel(), dtype=np.float64
    )
    weights = np.ascontiguousarray(
        np.broadcast_to(w_th[:, None] * w_phi, (n_th, n_ph)).ravel(),
        dtype=np.float64,
    )

    # 15-radius Hankel table c_ell(r_q) = (ik/(4*pi)) * i^ell * (2*ell+1) * h_ell
    n_ell = l_bw + 1
    ells = np.arange(n_ell, dtype=np.int32)
    i_pows = np.array([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex128)[ells & 3]
    pref = (1j * k * _INV_4PI) * i_pows * (2 * ells + 1)

    c_rev = np.empty((len(_CANONICAL_3D_R2), n_ell), dtype=np.complex128)
    for rid, r2 in enumerate(_CANONICAL_3D_R2):
        r_phys = box_size * math.sqrt(float(r2))
        hv = _sph_hankel1_vec(l_bw, k * r_phys)
        c_rev[rid] = (pref * hv)[::-1]

    ell_rev = np.arange(l_bw, -1, -1, dtype=np.float64)
    a_rev = np.ascontiguousarray(
        (2.0 * ell_rev + 1.0) / (ell_rev + 1.0), dtype=np.float64
    )
    b_rev = np.ascontiguousarray((ell_rev + 1.0) / (ell_rev + 2.0), dtype=np.float64)

    return _RokhlinGrid3D(
        L=l_bw,
        n_th=n_th,
        n_ph=n_ph,
        n_dir=n_th * n_ph,
        u_th=u_th,
        w_th=w_th,
        dir_x=dir_x,
        dir_y=dir_y,
        dir_z=dir_z,
        weights=weights,
        c_rev_r=np.ascontiguousarray(c_rev.real, dtype=np.float64),
        c_rev_i=np.ascontiguousarray(c_rev.imag, dtype=np.float64),
        a_rev=a_rev,
        b_rev=b_rev,
    )


def _build_rokhlin_polar_transfer(
    grid_c: _RokhlinGrid3D, grid_p: _RokhlinGrid3D
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact equatorial-symmetric Legendre polar interp & anterp matrices."""
    l_c = grid_c.L
    half_c = grid_c.n_th // 2
    half_p = grid_p.n_th // 2
    uc = grid_c.u_th[:half_c]
    wc = grid_c.w_th[:half_c]
    up = grid_p.u_th[:half_p]
    wp = grid_p.w_th[:half_p]

    pc = _schmidt_pnm(l_c, uc)
    pp = _schmidt_pnm(l_c, up)

    i_even = np.zeros((l_c + 1, half_p, half_c), dtype=np.float64)
    i_odd = np.zeros((l_c + 1, half_p, half_c), dtype=np.float64)
    an_even = np.zeros((l_c + 1, half_c, half_p), dtype=np.float64)
    an_odd = np.zeros((l_c + 1, half_c, half_p), dtype=np.float64)

    # Since u is symmetric on [-1, 1], full-grid sum = 2 * half-grid sum.
    # for matching parity (even*even or odd*odd):
    # I_even[i, j] = (2 * wc[j]) * sum_{n=m, step 2} ((2n+1)/2) P_p[n, i] P_c[n, j]
    #              = wc[j] * sum_{n=m, step 2} (2n+1) * P_p[n, i] * P_c[n, j]
    # Exact adjoint anterpolation matrix (including parent weight wp[i] / n_ph_p):
    # an_even[j, i] = (wp[i] / n_ph_p) * sum_{n=m, step 2} (2n+1) P_c[n, j] P_p[n, i]
    inv_nph_p = 1.0 / float(grid_p.n_ph)
    for m in range(l_c + 1):
        ns_ev = np.arange(m, l_c + 1, 2)
        if ns_ev.size > 0:
            w_n = 2.0 * ns_ev + 1.0
            # (half_p, k) @ (k, half_c)
            core = (pp[ns_ev, m, :].T * w_n[None, :]) @ pc[ns_ev, m, :]
            i_even[m] = core * wc[None, :]
            an_even[m] = core.T * (wp[None, :] * inv_nph_p)
        ns_od = np.arange(m + 1, l_c + 1, 2)
        if ns_od.size > 0:
            w_n = 2.0 * ns_od + 1.0
            core = (pp[ns_od, m, :].T * w_n[None, :]) @ pc[ns_od, m, :]
            i_odd[m] = core * wc[None, :]
            an_odd[m] = core.T * (wp[None, :] * inv_nph_p)

    return (
        np.ascontiguousarray(i_even, dtype=np.float64),
        np.ascontiguousarray(i_odd, dtype=np.float64),
        np.ascontiguousarray(an_even, dtype=np.float64),
        np.ascontiguousarray(an_odd, dtype=np.float64),
    )


def _build_crossover_bridge_mats(
    p_c: int, k: complex, s_c: float, grid_p: _RokhlinGrid3D
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact low-to-high (B) and high-to-low (A) crossover SHT matrices."""
    half_p = grid_p.n_th // 2
    up = grid_p.u_th[:half_p]
    wp = grid_p.w_th[:half_p]
    pp = _schmidt_pnm(p_c, up)

    ks = k * s_c
    # sc[n] = (k * s_c)^n / (2n-1)!!
    sc = np.ones(p_c + 1, dtype=np.complex128)
    for n in range(1, p_c + 1):
        sc[n] = sc[n - 1] * ks / float(2 * n - 1)

    ns = np.arange(p_c + 1, dtype=np.int32)
    neg_i = np.array([1.0, -1.0j, -1.0, 1.0j], dtype=np.complex128)[ns & 3]
    pos_i = np.array([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex128)[ns & 3]

    b_mat = np.zeros((p_c + 1, half_p, p_c + 1), dtype=np.complex128)
    a_mat = np.zeros((p_c + 1, p_c + 1, half_p), dtype=np.complex128)
    w_phi_p = 2.0 * math.pi / float(grid_p.n_ph)

    for m in range(p_c + 1):
        for n in range(m, p_c + 1):
            b_mat[m, :, n] = (neg_i[n] * sc[n]) * pp[n, m, :]
            a_mat[m, n, :] = (pos_i[n] * sc[n] * w_phi_p) * (wp * pp[n, m, :])

    return (
        np.ascontiguousarray(b_mat.real, dtype=np.float64),
        np.ascontiguousarray(b_mat.imag, dtype=np.float64),
        np.ascontiguousarray(a_mat.real, dtype=np.float64),
        np.ascontiguousarray(a_mat.imag, dtype=np.float64),
    )


def _build_octant_phase_shifts(
    k: complex, parent_size: float, grid_p: _RokhlinGrid3D
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 8-child phase shifts ``exp(-/+ i k s . delta_c)`` on ``grid_p``."""
    hq = 0.25 * parent_size
    sh_up = np.empty((8, grid_p.n_dir), dtype=np.complex128)
    sh_dn = np.empty((8, grid_p.n_dir), dtype=np.complex128)
    for oct_id in range(8):
        dx = hq if (oct_id & 1) else -hq
        dy = hq if (oct_id & 2) else -hq
        dz = hq if (oct_id & 4) else -hq
        dot = grid_p.dir_x * dx + grid_p.dir_y * dy + grid_p.dir_z * dz
        sh_up[oct_id] = np.exp(-1j * k * dot)
        sh_dn[oct_id] = np.exp(1j * k * dot)
    return (
        np.ascontiguousarray(sh_up.real, dtype=np.float64),
        np.ascontiguousarray(sh_up.imag, dtype=np.float64),
        np.ascontiguousarray(sh_dn.real, dtype=np.float64),
        np.ascontiguousarray(sh_dn.imag, dtype=np.float64),
    )


def _normalize_points_3d(
    pts: np.ndarray, layout: PointsLayout3D, name: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and unpack 3D coordinates into contiguous ``(x, y, z)`` arrays."""
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got shape {arr.shape}")
    if layout == "3xN":
        if arr.shape[0] != 3:
            raise ValueError(
                f"{name} with points_layout='3xN' must have shape (3, N), "
                f"got {arr.shape}"
            )
        coords = arr
    elif layout == "Nx3":
        if arr.shape[1] != 3:
            raise ValueError(
                f"{name} with points_layout='Nx3' must have shape (N, 3), "
                f"got {arr.shape}"
            )
        coords = arr.T
    elif layout == "auto":
        if arr.shape[0] == 3 and arr.shape[1] != 3:
            coords = arr
        elif arr.shape[1] == 3 and arr.shape[0] != 3:
            coords = arr.T
        elif arr.shape == (3, 3):
            coords = arr
        else:
            raise ValueError(
                f"{name} must have shape (3, N) or (N, 3), got {arr.shape}"
            )
    else:
        raise ValueError(f"Unsupported points_layout {layout!r}")
    return (
        np.ascontiguousarray(coords[0], dtype=np.float64),
        np.ascontiguousarray(coords[1], dtype=np.float64),
        np.ascontiguousarray(coords[2], dtype=np.float64),
    )


def _normalize_dipoles_3d(
    n_src: int,
    dipstr: np.ndarray | None,
    dipvec: np.ndarray | None,
    dipoles: np.ndarray | None,
    layout: PointsLayout3D,
) -> (
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    | None
):
    """Normalize optional 3D dipole inputs into contiguous
    ``(pxr, pxi, pyr, pyi, pzr, pzi)``.
    """
    if dipoles is not None:
        if dipstr is not None or dipvec is not None:
            raise ValueError(
                "Provide either 'dipoles' or ('dipstr', 'dipvec'), not both."
            )
        arr = np.asarray(dipoles, dtype=np.complex128)
        if arr.ndim != 2:
            raise ValueError(f"dipoles must be 2D, got shape {arr.shape}")
        if layout == "3xN" or (layout == "auto" and arr.shape == (3, n_src)):
            if arr.shape != (3, n_src):
                raise ValueError(
                    f"dipoles expected shape (3, {n_src}), got {arr.shape}"
                )
            vec = arr
        elif layout == "Nx3" or (layout == "auto" and arr.shape == (n_src, 3)):
            if arr.shape != (n_src, 3):
                raise ValueError(
                    f"dipoles expected shape ({n_src}, 3), got {arr.shape}"
                )
            vec = arr.T
        else:
            raise ValueError(
                f"dipoles shape {arr.shape} incompatible with n_src={n_src}"
            )
        return (
            np.ascontiguousarray(vec[0].real, dtype=np.float64),
            np.ascontiguousarray(vec[0].imag, dtype=np.float64),
            np.ascontiguousarray(vec[1].real, dtype=np.float64),
            np.ascontiguousarray(vec[1].imag, dtype=np.float64),
            np.ascontiguousarray(vec[2].real, dtype=np.float64),
            np.ascontiguousarray(vec[2].imag, dtype=np.float64),
        )
    if dipstr is None and dipvec is None:
        return None
    if dipstr is None or dipvec is None:
        raise ValueError("Both 'dipstr' and 'dipvec' must be provided together.")
    ds = np.asarray(dipstr, dtype=np.complex128).ravel()
    if ds.size != n_src:
        raise ValueError(f"dipstr length {ds.size} != n_src {n_src}")
    vx, vy, vz = _normalize_points_3d(dipvec, layout, "dipvec")
    if vx.size != n_src:
        raise ValueError(f"dipvec length {vx.size} != n_src {n_src}")
    px = ds * vx
    py = ds * vy
    pz = ds * vz
    return (
        np.ascontiguousarray(px.real, dtype=np.float64),
        np.ascontiguousarray(px.imag, dtype=np.float64),
        np.ascontiguousarray(py.real, dtype=np.float64),
        np.ascontiguousarray(py.imag, dtype=np.float64),
        np.ascontiguousarray(pz.real, dtype=np.float64),
        np.ascontiguousarray(pz.imag, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# 5. Pure-NumPy Fallback Helpers (Tree, Lists, Operators)
# ---------------------------------------------------------------------------


def _build_octree_and_lists_numpy(
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    tz: np.ndarray,
    same_src_tgt: bool,
    root_cx: float,
    root_cy: float,
    root_cz: float,
    root_size: float,
    ncrit: int,
    max_level: int,
) -> dict[str, Any]:
    """Pure-NumPy adaptive 3D octree and exact Lists 1--4 builder."""
    n_src = int(sx.size)
    n_tgt = n_src if same_src_tgt else int(tx.size)
    src_perm = np.arange(n_src, dtype=np.int32)
    tgt_perm = np.arange(n_tgt, dtype=np.int32)

    parent_l: list[int] = [-1]
    level_l: list[int] = [0]
    ix_l: list[int] = [0]
    iy_l: list[int] = [0]
    iz_l: list[int] = [0]
    children_l: list[list[int]] = [[-1] * 8]
    is_leaf_l: list[int] = [1]
    ss_l: list[int] = [0]
    se_l: list[int] = [n_src]
    ts_l: list[int] = [0]
    te_l: list[int] = [n_tgt]
    cx_l: list[float] = [root_cx]
    cy_l: list[float] = [root_cy]
    cz_l: list[float] = [root_cz]
    sz_l: list[float] = [root_size]

    lvl_start, lvl_end, deepest = 0, 1, 0
    for lvl in range(max_level):
        if lvl_start >= lvl_end:
            break
        next_start = len(parent_l)
        for b in range(lvl_start, lvl_end):
            ns = se_l[b] - ss_l[b]
            nt = te_l[b] - ts_l[b]
            if max(ns, nt) <= ncrit:
                is_leaf_l[b] = 1
                continue
            is_leaf_l[b] = 0
            bx, by, bz = cx_l[b], cy_l[b], cz_l[b]
            hc = 0.5 * sz_l[b]
            hq = 0.25 * sz_l[b]

            sp = src_perm[ss_l[b] : se_l[b]]
            soct = (
                (sx[sp] >= bx).astype(np.int32)
                | ((sy[sp] >= by).astype(np.int32) << 1)
                | ((sz[sp] >= bz).astype(np.int32) << 2)
            )
            s_order = np.argsort(soct, kind="stable")
            src_perm[ss_l[b] : se_l[b]] = sp[s_order]
            scnt = np.bincount(soct, minlength=8)
            soff = np.empty(8, dtype=np.int32)
            soff[0] = ss_l[b]
            soff[1:] = ss_l[b] + np.cumsum(scnt[:-1])

            if same_src_tgt:
                tcnt = scnt
                toff = soff
            else:
                tp = tgt_perm[ts_l[b] : te_l[b]]
                toct = (
                    (tx[tp] >= bx).astype(np.int32)
                    | ((ty[tp] >= by).astype(np.int32) << 1)
                    | ((tz[tp] >= bz).astype(np.int32) << 2)
                )
                t_order = np.argsort(toct, kind="stable")
                tgt_perm[ts_l[b] : te_l[b]] = tp[t_order]
                tcnt = np.bincount(toct, minlength=8)
                toff = np.empty(8, dtype=np.int32)
                toff[0] = ts_l[b]
                toff[1:] = ts_l[b] + np.cumsum(tcnt[:-1])

            for c in range(8):
                if int(scnt[c]) == 0 and int(tcnt[c]) == 0:
                    continue
                cid = len(parent_l)
                children_l[b][c] = cid
                ox, oy, oz = c & 1, (c >> 1) & 1, (c >> 2) & 1
                parent_l.append(b)
                level_l.append(lvl + 1)
                ix_l.append((ix_l[b] << 1) | ox)
                iy_l.append((iy_l[b] << 1) | oy)
                iz_l.append((iz_l[b] << 1) | oz)
                children_l.append([-1] * 8)
                is_leaf_l.append(1)
                ss_l.append(int(soff[c]))
                se_l.append(int(soff[c] + scnt[c]))
                ts_l.append(int(toff[c]))
                te_l.append(int(toff[c] + tcnt[c]))
                cx_l.append(bx + (hq if ox else -hq))
                cy_l.append(by + (hq if oy else -hq))
                cz_l.append(bz + (hq if oz else -hq))
                sz_l.append(hc)
        if len(parent_l) > next_start:
            deepest = lvl + 1
        lvl_start, lvl_end = next_start, len(parent_l)

    if same_src_tgt:
        tgt_perm = src_perm.copy()

    n_boxes = len(parent_l)
    box_map: dict[tuple[int, int, int, int], int] = {
        (level_l[b], ix_l[b], iy_l[b], iz_l[b]): b for b in range(n_boxes)
    }

    def _touch(a: int, b: int) -> bool:
        tol = 0.5 * (sz_l[a] + sz_l[b]) + 1e-12 * (sz_l[a] + sz_l[b])
        return (
            abs(cx_l[a] - cx_l[b]) <= tol
            and abs(cy_l[a] - cy_l[b]) <= tol
            and abs(cz_l[a] - cz_l[b]) <= tol
        )

    l1_t: list[int] = []
    l1_s: list[int] = []
    l2_t: list[int] = []
    l2_s: list[int] = []
    l3_t: list[int] = []
    l3_s: list[int] = []
    l4_t: list[int] = []
    l4_s: list[int] = []

    def _desc_l1_l3(tl: int, sb: int) -> None:
        if se_l[sb] <= ss_l[sb]:
            return
        if not _touch(tl, sb):
            l3_t.append(tl)
            l3_s.append(sb)
            return
        if is_leaf_l[sb]:
            l1_t.append(tl)
            l1_s.append(sb)
            return
        for ch in children_l[sb]:
            if ch >= 0:
                _desc_l1_l3(tl, ch)

    def _desc_l4(tb: int, sl: int) -> None:
        if te_l[tb] <= ts_l[tb]:
            return
        if not _touch(tb, sl):
            l4_t.append(tb)
            l4_s.append(sl)
            return
        if is_leaf_l[tb]:
            l1_t.append(tb)
            l1_s.append(sl)
            return
        for ch in children_l[tb]:
            if ch >= 0:
                _desc_l4(ch, sl)

    for b in range(n_boxes):
        has_tgt = te_l[b] > ts_l[b]
        has_src = se_l[b] > ss_l[b]
        lvl = level_l[b]

        if has_tgt and lvl >= 2:
            par = parent_l[b]
            plvl = level_l[par]
            for dz in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        pcol = box_map.get(
                            (plvl, ix_l[par] + dx, iy_l[par] + dy, iz_l[par] + dz),
                            -1,
                        )
                        if pcol < 0 or is_leaf_l[pcol]:
                            continue
                        for s in children_l[pcol]:
                            if s < 0 or se_l[s] <= ss_l[s]:
                                continue
                            if (
                                abs(ix_l[s] - ix_l[b]) > 1
                                or abs(iy_l[s] - iy_l[b]) > 1
                                or abs(iz_l[s] - iz_l[b]) > 1
                            ):
                                l2_t.append(b)
                                l2_s.append(s)

        if is_leaf_l[b] and has_tgt:
            for dz in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        col = box_map.get(
                            (lvl, ix_l[b] + dx, iy_l[b] + dy, iz_l[b] + dz), -1
                        )
                        if col < 0 or se_l[col] <= ss_l[col]:
                            continue
                        if is_leaf_l[col]:
                            l1_t.append(b)
                            l1_s.append(col)
                        else:
                            for ch in children_l[col]:
                                if ch >= 0:
                                    _desc_l1_l3(b, ch)

        if is_leaf_l[b] and has_src:
            for dz in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0 and dz == 0:
                            continue
                        col = box_map.get(
                            (lvl, ix_l[b] + dx, iy_l[b] + dy, iz_l[b] + dz), -1
                        )
                        if col < 0 or is_leaf_l[col] or te_l[col] <= ts_l[col]:
                            continue
                        for ch in children_l[col]:
                            if ch >= 0:
                                _desc_l4(ch, b)

    return {
        "n_boxes": n_boxes,
        "n_leaves": int(sum(is_leaf_l)),
        "max_level": deepest,
        "parent": np.asarray(parent_l, dtype=np.int32),
        "level": np.asarray(level_l, dtype=np.int32),
        "ix": np.asarray(ix_l, dtype=np.int32),
        "iy": np.asarray(iy_l, dtype=np.int32),
        "iz": np.asarray(iz_l, dtype=np.int32),
        "children": np.asarray(children_l, dtype=np.int32),
        "is_leaf": np.asarray(is_leaf_l, dtype=np.int32),
        "src_start": np.asarray(ss_l, dtype=np.int32),
        "src_end": np.asarray(se_l, dtype=np.int32),
        "tgt_start": np.asarray(ts_l, dtype=np.int32),
        "tgt_end": np.asarray(te_l, dtype=np.int32),
        "cx": np.asarray(cx_l, dtype=np.float64),
        "cy": np.asarray(cy_l, dtype=np.float64),
        "cz": np.asarray(cz_l, dtype=np.float64),
        "size": np.asarray(sz_l, dtype=np.float64),
        "src_perm": src_perm,
        "tgt_perm": tgt_perm,
        "l1_tgt": np.asarray(l1_t, dtype=np.int32),
        "l1_src": np.asarray(l1_s, dtype=np.int32),
        "l2_tgt": np.asarray(l2_t, dtype=np.int32),
        "l2_src": np.asarray(l2_s, dtype=np.int32),
        "l3_tgt": np.asarray(l3_t, dtype=np.int32),
        "l3_src": np.asarray(l3_s, dtype=np.int32),
        "l4_tgt": np.asarray(l4_t, dtype=np.int32),
        "l4_src": np.asarray(l4_s, dtype=np.int32),
    }


def _eval_psi_tilde_batch_np(
    p: int, dx: np.ndarray, dy: np.ndarray, dz: np.ndarray, k: complex, rscale: float
) -> np.ndarray:
    """Vectorized NumPy evaluation of ``Psi_tilde_n^m`` -> shape ``(N, (p+1)^2)``."""
    n_pts = dx.size
    nmodes = (p + 1) * (p + 1)
    out = np.zeros((n_pts, nmodes), dtype=np.complex128)
    r = np.sqrt(dx * dx + dy * dy + dz * dz)
    u = np.where(r > 0.0, dz / np.where(r > 0.0, r, 1.0), 1.0)
    phi = np.arctan2(dy, dx)
    p_mat = _schmidt_pnm(p, u)  # (p+1, p+1, N)

    jh = np.empty((p + 1, n_pts), dtype=np.complex128)
    for i in range(n_pts):
        jh[:, i] = _scaled_jn_hat(p, k * float(r[i]))

    rp = np.ones(n_pts, dtype=np.float64)
    rs = r / rscale
    for n in range(p + 1):
        fac = rp * jh[n]
        base = n * n + n
        out[:, base] = fac * p_mat[n, 0]
        for m in range(1, n + 1):
            em = np.exp(1j * m * phi)
            a = fac * p_mat[n, m]
            out[:, base + m] = a * em
            out[:, base - m] = a * np.conj(em)
        rp = rp * rs
    return out


def _eval_phi_tilde_batch_np(
    p: int, dx: np.ndarray, dy: np.ndarray, dz: np.ndarray, k: complex, rscale: float
) -> np.ndarray:
    """Vectorized NumPy evaluation of ``Phi_tilde_n^m`` -> shape ``(N, (p+1)^2)``."""
    n_pts = dx.size
    nmodes = (p + 1) * (p + 1)
    out = np.zeros((n_pts, nmodes), dtype=np.complex128)
    r = np.sqrt(dx * dx + dy * dy + dz * dz)
    u = dz / r
    phi = np.arctan2(dy, dx)
    p_mat = _schmidt_pnm(p, u)

    h = np.empty((p + 1, n_pts), dtype=np.complex128)
    h[0] = np.exp(1j * k * r) / r
    if p >= 1:
        h[1] = (rscale / r) * (1.0 - 1j * k * r) * h[0]
    ks2 = (k * rscale) ** 2
    sr = rscale / r
    for n in range(2, p + 1):
        h[n] = sr * h[n - 1] - (ks2 / ((2 * n - 1) * (2 * n - 3))) * h[n - 2]

    for n in range(p + 1):
        base = n * n + n
        out[:, base] = h[n] * p_mat[n, 0]
        for m in range(1, n + 1):
            em = np.exp(1j * m * phi)
            a = h[n] * p_mat[n, m]
            out[:, base + m] = a * em
            out[:, base - m] = a * np.conj(em)
    return out


def _modal_deriv_np(
    p: int, kind: int, k: complex, rscale: float, arr: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy modal derivative of ``arr``: ``((p+2)^2,)`` -> ``((p+1)^2,)``."""
    nmodes = (p + 1) * (p + 1)
    dx = np.zeros(nmodes, dtype=np.complex128)
    dy = np.zeros(nmodes, dtype=np.complex128)
    dz = np.zeros(nmodes, dtype=np.complex128)
    inv_s = 1.0 / rscale
    ks2 = (k * rscale) ** 2

    for n in range(p + 1):
        if kind == 0:
            cdn: complex = inv_s
            cup: complex = ks2 * inv_s / float((2 * n + 1) * (2 * n + 3))
        else:
            cdn = (ks2 * inv_s / float((2 * n - 1) * (2 * n + 1))) if n >= 1 else 0.0
            cup = inv_s
        for m in range(-n, n + 1):
            idx = n * n + n + m
            z_val = 0.0j
            if n >= 1 and abs(m) <= n - 1:
                z_val += (
                    math.sqrt(n * n - m * m)
                    * cdn
                    * arr[(n - 1) * (n - 1) + (n - 1) + m]
                )
            z_val -= (
                math.sqrt((n + 1) ** 2 - m * m)
                * cup
                * arr[(n + 1) * (n + 1) + (n + 1) + m]
            )
            dz[idx] = z_val

            if m >= 0:
                v = (n - m - 1) * (n - m)
                a_dn = -math.sqrt(v) if v > 0 else 0.0
                a_up = math.sqrt((n + m + 1) * (n + m + 2))
            else:
                mm = -m
                a_dn = math.sqrt((n + mm - 1) * (n + mm))
                a_up = -math.sqrt((n - mm + 1) * (n - mm + 2))
            dp = 0.0j
            if n >= 1 and abs(m + 1) <= n - 1 and a_dn != 0.0:
                dp += a_dn * cdn * arr[(n - 1) * (n - 1) + (n - 1) + (m + 1)]
            dp -= a_up * cup * arr[(n + 1) * (n + 1) + (n + 1) + (m + 1)]

            if m <= 0:
                mm = -m
                v = (n - mm - 1) * (n - mm)
                b_dn = -math.sqrt(v) if v > 0 else 0.0
                b_up = math.sqrt((n + mm + 1) * (n + mm + 2))
            else:
                b_dn = math.sqrt((n + m - 1) * (n + m))
                b_up = -math.sqrt((n - m + 1) * (n - m + 2))
            dm = 0.0j
            if n >= 1 and abs(m - 1) <= n - 1 and b_dn != 0.0:
                dm += b_dn * cdn * arr[(n - 1) * (n - 1) + (n - 1) + (m - 1)]
            dm -= b_up * cup * arr[(n + 1) * (n + 1) + (n + 1) + (m - 1)]

            dx[idx] = 0.5 * (dp + dm)
            dy[idx] = -0.5j * (dp - dm)
    return dx, dy, dz


def _modal_deriv_transpose_np(
    p: int, kind: int, k: complex, rscale: float, coeff: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact transpose of :func:`_modal_deriv_np` for gradient evaluation."""
    nmodes1 = (p + 2) * (p + 2)
    cx = np.zeros(nmodes1, dtype=np.complex128)
    cy = np.zeros(nmodes1, dtype=np.complex128)
    cz = np.zeros(nmodes1, dtype=np.complex128)
    inv_s = 1.0 / rscale
    ks2 = (k * rscale) ** 2

    for n in range(p + 1):
        if kind == 0:
            cdn: complex = inv_s
            cup: complex = ks2 * inv_s / float((2 * n + 1) * (2 * n + 3))
        else:
            cdn = (ks2 * inv_s / float((2 * n - 1) * (2 * n + 1))) if n >= 1 else 0.0
            cup = inv_s
        for m in range(-n, n + 1):
            val = coeff[n * n + n + m]
            if val == 0.0j:
                continue
            dn_v = cdn * val
            up_v = cup * val
            if n >= 1 and abs(m) <= n - 1:
                cz[(n - 1) * (n - 1) + (n - 1) + m] += (
                    math.sqrt(n * n - m * m) * dn_v
                )
            cz[(n + 1) * (n + 1) + (n + 1) + m] -= (
                math.sqrt((n + 1) ** 2 - m * m) * up_v
            )

            if m >= 0:
                v = (n - m - 1) * (n - m)
                a_dn = -math.sqrt(v) if v > 0 else 0.0
                a_up = math.sqrt((n + m + 1) * (n + m + 2))
            else:
                mm = -m
                a_dn = math.sqrt((n + mm - 1) * (n + mm))
                a_up = -math.sqrt((n - mm + 1) * (n - mm + 2))
            if n >= 1 and abs(m + 1) <= n - 1 and a_dn != 0.0:
                t = 0.5 * a_dn * dn_v
                id_ = (n - 1) * (n - 1) + (n - 1) + (m + 1)
                cx[id_] += t
                cy[id_] += -1j * t
            t = -0.5 * a_up * up_v
            id_ = (n + 1) * (n + 1) + (n + 1) + (m + 1)
            cx[id_] += t
            cy[id_] += -1j * t

            if m <= 0:
                mm = -m
                v = (n - mm - 1) * (n - mm)
                b_dn = -math.sqrt(v) if v > 0 else 0.0
                b_up = math.sqrt((n + mm + 1) * (n + mm + 2))
            else:
                b_dn = math.sqrt((n + m - 1) * (n + m))
                b_up = -math.sqrt((n - m + 1) * (n - m + 2))
            if n >= 1 and abs(m - 1) <= n - 1 and b_dn != 0.0:
                t = 0.5 * b_dn * dn_v
                id_ = (n - 1) * (n - 1) + (n - 1) + (m - 1)
                cx[id_] += t
                cy[id_] += 1j * t
            t = -0.5 * b_up * up_v
            id_ = (n + 1) * (n + 1) + (n + 1) + (m - 1)
            cx[id_] += t
            cy[id_] += 1j * t
    return cx, cy, cz


def _apply_block_wigner_np(
    p: int,
    d_flat: np.ndarray,
    d_off: np.ndarray,
    vec: np.ndarray,
    adjoint: bool = False,
) -> np.ndarray:
    """Apply block-diagonal Wigner matrix ``D`` (or ``D^H``) to ``vec``
    of shape ``(..., (p+1)^2)``.
    """
    out = np.empty_like(vec)
    for n in range(p + 1):
        sz = 2 * n + 1
        base = n * n
        off = int(d_off[n])
        dn = d_flat[off : off + sz * sz].reshape(sz, sz)
        mat = np.conj(dn).T if adjoint else dn
        out[..., base : base + sz] = vec[..., base : base + sz] @ mat.T
    return out


# ---------------------------------------------------------------------------
# 6. Public Configuration, Result, and Reusable Wideband 3D FMM Solver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WidebandHelmholtz3DConfig:
    """Configuration for :class:`WidebandHelmholtz3DFMM`.

    Parameters
    ----------
    k:
        Helmholtz wavenumber (real positive or complex with ``Im(k) >= 0``).
    tol:
        Target relative accuracy tolerance (``1e-13 <= tol < 1``).
    ncrit:
        Optional maximum leaf capacity. When ``None``, automatically selected
        from ``(n_src, n_tgt, tol, k * D)``.
    max_level:
        Maximum octree depth (``1 <= max_level <= 20``).
    normalization:
        ``"green"`` (:math:`e^{ikr} / (4\\pi r)`) or ``"raw"``
        (:math:`e^{ikr} / r`).
    crossover_kh:
        Optional manual low-to-high frequency crossover ``Re(k) * H``.
        When ``None``, automatically selected for FP64 stability at ``tol``.
    use_native_c:
        Prefer the compiled C99+OpenMP backend when a C compiler is available.
    num_threads:
        Optional OpenMP thread count (defaults to runtime OpenMP max threads).
    points_layout:
        Coordinate array layout selector (``"auto"``, ``"3xN"``, ``"Nx3"``).
    """

    k: complex = 1.0
    tol: float = 1e-6
    ncrit: int | None = None
    max_level: int = 20
    normalization: Helmholtz3DNormalization = "green"
    crossover_kh: float | None = None
    use_native_c: bool = True
    num_threads: int | None = None
    points_layout: PointsLayout3D = "auto"

    def __post_init__(self) -> None:
        kc = complex(self.k)
        if abs(kc) == 0.0:
            raise ValueError("k must be nonzero")
        if kc.imag < 0.0:
            raise ValueError(f"Im(k) must be non-negative, got {kc.imag!r}")
        if not (0.0 < self.tol < 1.0):
            raise ValueError(f"tol must lie in (0, 1), got {self.tol!r}")
        if self.ncrit is not None and self.ncrit < 1:
            raise ValueError(f"ncrit must be >= 1, got {self.ncrit!r}")
        if not (1 <= self.max_level <= 20):
            raise ValueError(
                f"max_level must lie in [1, 20], got {self.max_level!r}"
            )
        if self.normalization not in ("green", "raw"):
            raise ValueError(f"Unsupported normalization {self.normalization!r}")
        if self.crossover_kh is not None and self.crossover_kh <= 0.0:
            raise ValueError(
                f"crossover_kh must be positive, got {self.crossover_kh!r}"
            )
        if self.num_threads is not None and self.num_threads < 1:
            raise ValueError(f"num_threads must be >= 1, got {self.num_threads!r}")


@dataclass(frozen=True)
class WidebandHelmholtz3DResult:
    """Output container returned by :meth:`WidebandHelmholtz3DFMM.evaluate`.

    Parameters
    ----------
    potential:
        Complex potential array of shape ``(n_tgt,)``.
    grad:
        Complex gradient array of shape ``(3, n_tgt)`` when ``pg == 2``,
        otherwise ``None``.
    timings:
        Dictionary of stage wall-clock times in seconds (``tree_s``,
        ``setup_s``, ``near_s``, ``far_s``, ``p2m_s``, ``upward_s``,
        ``m2l_s``, ``downward_s``, ``l2p_s``, ``list3_s``, ``list4_s``,
        ``eval_s``, ``total_s``).
    stats:
        Dictionary of tree, regime, and peak far-field memory diagnostics.
    """

    potential: np.ndarray
    grad: np.ndarray | None
    timings: dict[str, float]
    stats: dict[str, Any]


@dataclass
class _LevelOp3D:
    """Precomputed per-level operators and interaction plans for level ``ell``."""

    level: int
    box_size: float
    is_high: bool
    p: int  # Low-freq spherical harmonic order (or 0 if high)
    rscale: float
    grid: _RokhlinGrid3D | None
    # Low-freq operators
    pw_z: _PWAxisPlan | None = None
    pw_y: _PWAxisPlan | None = None
    pw_x: _PWAxisPlan | None = None
    m2l_cones: (
        dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None
    ) = None
    # High-freq operators
    rokhlin_cousins: (
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ]
        | None
    ) = None
    # Parent-to-child transfers (stored on parent level ell for child ell+1)
    coax_m2m_r: np.ndarray | None = None
    coax_m2m_i: np.ndarray | None = None
    coax_l2l_r: np.ndarray | None = None
    coax_l2l_i: np.ndarray | None = None
    i_even: np.ndarray | None = None
    i_odd: np.ndarray | None = None
    an_even: np.ndarray | None = None
    an_odd: np.ndarray | None = None
    bridge_b_r: np.ndarray | None = None
    bridge_b_i: np.ndarray | None = None
    bridge_a_r: np.ndarray | None = None
    bridge_a_i: np.ndarray | None = None
    sh_up_r: np.ndarray | None = None
    sh_up_i: np.ndarray | None = None
    sh_dn_r: np.ndarray | None = None
    sh_dn_i: np.ndarray | None = None
    l_eff_list34: int = 0


class WidebandHelmholtz3DFMM:
    """Reusable compiled C99+OpenMP 3D wideband Helmholtz FMM evaluator.

    Builds the adaptive 3D octree, exact List-1/2/3/4 interaction graphs, and
    frequency-adaptive level operators once in ``__init__``. Subsequent calls
    to :meth:`evaluate` are thread-safe and stream multipole/local buffers
    level-by-level to keep peak memory strictly bounded.

    Parameters
    ----------
    sources:
        3D source coordinates of shape ``(3, n_src)`` or ``(n_src, 3)``.
    targets:
        Optional 3D target coordinates. When ``None``, evaluates at
        ``sources`` excluding self-interactions.
    config:
        Optional :class:`WidebandHelmholtz3DConfig`.
    """

    def __init__(
        self,
        sources: np.ndarray,
        *,
        targets: np.ndarray | None = None,
        config: WidebandHelmholtz3DConfig | None = None,
    ) -> None:
        self._cfg = config if config is not None else WidebandHelmholtz3DConfig()
        self._k = complex(self._cfg.k)
        self._tol = float(self._cfg.tol)
        self._alpha = _INV_4PI if self._cfg.normalization == "green" else 1.0
        self._lib = _load_c_lib() if self._cfg.use_native_c else None
        self._backend = "c99_openmp" if self._lib is not None else "numpy"
        self._num_threads = (
            int(self._cfg.num_threads) if self._cfg.num_threads is not None else 0
        )

        sx, sy, sz = _normalize_points_3d(
            sources, self._cfg.points_layout, "sources"
        )
        self._n_src = int(sx.size)
        if targets is None:
            self._same_src_tgt = True
            tx, ty, tz = sx, sy, sz
            self._n_tgt = self._n_src
        else:
            self._same_src_tgt = False
            tx, ty, tz = _normalize_points_3d(
                targets, self._cfg.points_layout, "targets"
            )
            self._n_tgt = int(tx.size)

        # Bounding cube
        t_tree0 = time.perf_counter()
        if self._n_src == 0 and self._n_tgt == 0:
            root_cx, root_cy, root_cz, root_size = 0.0, 0.0, 0.0, 1.0
        else:
            all_x = sx if self._same_src_tgt else np.concatenate([sx, tx])
            all_y = sy if self._same_src_tgt else np.concatenate([sy, ty])
            all_z = sz if self._same_src_tgt else np.concatenate([sz, tz])
            xmin, xmax = float(np.min(all_x)), float(np.max(all_x))
            ymin, ymax = float(np.min(all_y)), float(np.max(all_y))
            zmin, zmax = float(np.min(all_z)), float(np.max(all_z))
            root_cx = 0.5 * (xmin + xmax)
            root_cy = 0.5 * (ymin + ymax)
            root_cz = 0.5 * (zmin + zmax)
            span = max(xmax - xmin, ymax - ymin, zmax - zmin, 1e-12)
            root_size = span * (1.0 + 1e-7)

        self._root_size = root_size
        kd_est = abs(self._k) * root_size
        self._ncrit = (
            int(self._cfg.ncrit)
            if self._cfg.ncrit is not None
            else _select_default_ncrit(self._n_src, self._n_tgt, self._tol, kd_est)
        )

        # Build octree & Lists 1-4
        if self._lib is not None and (self._n_src > 0 or self._n_tgt > 0):
            src_perm = np.empty(max(self._n_src, 1), dtype=np.int32)
            tgt_perm = np.empty(max(self._n_tgt, 1), dtype=np.int32)
            nb_c = ctypes.c_int32(0)
            nl_c = ctypes.c_int32(0)
            ml_c = ctypes.c_int32(0)
            tree_ptr = ctypes.c_void_p(0)
            rc = self._lib.build_octree_3d_c(
                self._n_src,
                _ptr_f64(sx),
                _ptr_f64(sy),
                _ptr_f64(sz),
                self._n_tgt,
                _ptr_f64(tx),
                _ptr_f64(ty),
                _ptr_f64(tz),
                1 if self._same_src_tgt else 0,
                root_cx,
                root_cy,
                root_cz,
                root_size,
                self._ncrit,
                self._cfg.max_level,
                _ptr_i32(src_perm),
                _ptr_i32(tgt_perm),
                ctypes.byref(nb_c),
                ctypes.byref(nl_c),
                ctypes.byref(ml_c),
                ctypes.byref(tree_ptr),
            )
            if rc != 0:
                raise MemoryError("C99 3D octree allocation failed")
            n_boxes = int(nb_c.value)
            self._n_boxes = n_boxes
            self._n_leaves = int(nl_c.value)
            self._max_level = int(ml_c.value)
            self._parent = np.empty(n_boxes, dtype=np.int32)
            self._level = np.empty(n_boxes, dtype=np.int32)
            self._ix = np.empty(n_boxes, dtype=np.int32)
            self._iy = np.empty(n_boxes, dtype=np.int32)
            self._iz = np.empty(n_boxes, dtype=np.int32)
            self._children = np.empty((n_boxes, 8), dtype=np.int32)
            self._is_leaf = np.empty(n_boxes, dtype=np.int32)
            self._src_start = np.empty(n_boxes, dtype=np.int32)
            self._src_end = np.empty(n_boxes, dtype=np.int32)
            self._tgt_start = np.empty(n_boxes, dtype=np.int32)
            self._tgt_end = np.empty(n_boxes, dtype=np.int32)
            self._cx = np.empty(n_boxes, dtype=np.float64)
            self._cy = np.empty(n_boxes, dtype=np.float64)
            self._cz = np.empty(n_boxes, dtype=np.float64)
            self._size = np.empty(n_boxes, dtype=np.float64)
            try:
                self._lib.export_octree_3d_c(
                    tree_ptr,
                    _ptr_i32(self._parent),
                    _ptr_i32(self._level),
                    _ptr_i32(self._ix),
                    _ptr_i32(self._iy),
                    _ptr_i32(self._iz),
                    _ptr_i32(self._children),
                    _ptr_i32(self._is_leaf),
                    _ptr_i32(self._src_start),
                    _ptr_i32(self._src_end),
                    _ptr_i32(self._tgt_start),
                    _ptr_i32(self._tgt_end),
                    _ptr_f64(self._cx),
                    _ptr_f64(self._cy),
                    _ptr_f64(self._cz),
                    _ptr_f64(self._size),
                )
                lists_ptr = self._lib.build_lists_3d_c(tree_ptr)
                if not lists_ptr:
                    raise MemoryError("C99 3D interaction list allocation failed")
                try:
                    n1_c = ctypes.c_int32(0)
                    n2_c = ctypes.c_int32(0)
                    n3_c = ctypes.c_int32(0)
                    n4_c = ctypes.c_int32(0)
                    self._lib.get_list_counts_3d_c(
                        lists_ptr,
                        ctypes.byref(n1_c),
                        ctypes.byref(n2_c),
                        ctypes.byref(n3_c),
                        ctypes.byref(n4_c),
                    )
                    n1, n2, n3, n4 = (
                        int(n1_c.value),
                        int(n2_c.value),
                        int(n3_c.value),
                        int(n4_c.value),
                    )
                    l1_t = np.empty(max(n1, 1), dtype=np.int32)
                    l1_s = np.empty(max(n1, 1), dtype=np.int32)
                    l2_t = np.empty(max(n2, 1), dtype=np.int32)
                    l2_s = np.empty(max(n2, 1), dtype=np.int32)
                    l3_t = np.empty(max(n3, 1), dtype=np.int32)
                    l3_s = np.empty(max(n3, 1), dtype=np.int32)
                    l4_t = np.empty(max(n4, 1), dtype=np.int32)
                    l4_s = np.empty(max(n4, 1), dtype=np.int32)
                    self._lib.export_lists_3d_c(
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
                    l1_t, l1_s = l1_t[:n1], l1_s[:n1]
                    l2_t, l2_s = l2_t[:n2], l2_s[:n2]
                    l3_t, l3_s = l3_t[:n3], l3_s[:n3]
                    l4_t, l4_s = l4_t[:n4], l4_s[:n4]
                finally:
                    self._lib.free_lists_3d_c(lists_ptr)
            finally:
                self._lib.free_octree_3d_c(tree_ptr)
            self._src_perm = src_perm[: self._n_src]
            self._tgt_perm = tgt_perm[: self._n_tgt]
        else:
            td = _build_octree_and_lists_numpy(
                sx,
                sy,
                sz,
                tx,
                ty,
                tz,
                self._same_src_tgt,
                root_cx,
                root_cy,
                root_cz,
                root_size,
                self._ncrit,
                self._cfg.max_level,
            )
            self._n_boxes = td["n_boxes"]
            self._n_leaves = td["n_leaves"]
            self._max_level = td["max_level"]
            self._parent = td["parent"]
            self._level = td["level"]
            self._ix = td["ix"]
            self._iy = td["iy"]
            self._iz = td["iz"]
            self._children = td["children"]
            self._is_leaf = td["is_leaf"]
            self._src_start = td["src_start"]
            self._src_end = td["src_end"]
            self._tgt_start = td["tgt_start"]
            self._tgt_end = td["tgt_end"]
            self._cx = td["cx"]
            self._cy = td["cy"]
            self._cz = td["cz"]
            self._size = td["size"]
            self._src_perm = td["src_perm"]
            self._tgt_perm = td["tgt_perm"]
            l1_t, l1_s = td["l1_tgt"], td["l1_src"]
            l2_t, l2_s = td["l2_tgt"], td["l2_src"]
            l3_t, l3_s = td["l3_tgt"], td["l3_src"]
            l4_t, l4_s = td["l4_tgt"], td["l4_src"]

        # Leaf-contiguous SoA coordinates
        self._sx_ord = np.ascontiguousarray(sx[self._src_perm], dtype=np.float64)
        self._sy_ord = np.ascontiguousarray(sy[self._src_perm], dtype=np.float64)
        self._sz_ord = np.ascontiguousarray(sz[self._src_perm], dtype=np.float64)
        if self._same_src_tgt:
            self._tx_ord = self._sx_ord
            self._ty_ord = self._sy_ord
            self._tz_ord = self._sz_ord
        else:
            self._tx_ord = np.ascontiguousarray(tx[self._tgt_perm], dtype=np.float64)
            self._ty_ord = np.ascontiguousarray(ty[self._tgt_perm], dtype=np.float64)
            self._tz_ord = np.ascontiguousarray(tz[self._tgt_perm], dtype=np.float64)

        self._tree_s = time.perf_counter() - t_tree0

        # Setup stage: build CSR interaction lists and adaptive level operators.
        t_setup0 = time.perf_counter()
        self._build_csr_and_level_ops(l1_t, l1_s, l2_t, l2_s, l3_t, l3_s, l4_t, l4_s)
        self._setup_s = time.perf_counter() - t_setup0

    def _build_csr_and_level_ops(
        self,
        l1_t: np.ndarray,
        l1_s: np.ndarray,
        l2_t: np.ndarray,
        l2_s: np.ndarray,
        l3_t: np.ndarray,
        l3_s: np.ndarray,
        l4_t: np.ndarray,
        l4_s: np.ndarray,
    ) -> None:
        """Organize Lists 1--4 into CSR buffers and precompute level operators."""
        # 1. Promote small List-3 / leaf-target List-4 pairs directly into List-1 P2P
        # (cheaper and exact when source or target count is below harmonic cost).
        p2p_thresh = 48
        extra_l1_t: list[np.ndarray] = []
        extra_l1_s: list[np.ndarray] = []
        if l3_s.size > 0:
            ns_l3 = self._src_end[l3_s] - self._src_start[l3_s]
            small_l3 = ns_l3 <= p2p_thresh
            if np.any(small_l3):
                extra_l1_t.append(l3_t[small_l3])
                extra_l1_s.append(l3_s[small_l3])
                l3_t = l3_t[~small_l3]
                l3_s = l3_s[~small_l3]
        if l4_t.size > 0:
            nt_l4 = self._tgt_end[l4_t] - self._tgt_start[l4_t]
            small_l4 = (self._is_leaf[l4_t] == 1) & (nt_l4 <= p2p_thresh)
            if np.any(small_l4):
                extra_l1_t.append(l4_t[small_l4])
                extra_l1_s.append(l4_s[small_l4])
                l4_t = l4_t[~small_l4]
                l4_s = l4_s[~small_l4]
        if extra_l1_t:
            l1_t = np.concatenate([l1_t, *extra_l1_t])
            l1_s = np.concatenate([l1_s, *extra_l1_s])

        # List 1 CSR grouped by target leaf
        tgt_leaves = np.flatnonzero(
            (self._is_leaf == 1) & (self._tgt_end > self._tgt_start)
        ).astype(np.int32)
        self._l1_tgt_leaves = np.ascontiguousarray(tgt_leaves, dtype=np.int32)
        leaf_to_l1 = np.full(self._n_boxes, -1, dtype=np.int32)
        leaf_to_l1[tgt_leaves] = np.arange(tgt_leaves.size, dtype=np.int32)
        if l1_t.size > 0:
            order = np.argsort(leaf_to_l1[l1_t], kind="stable")
            l1_t_s = l1_t[order]
            l1_s_s = l1_s[order]
            counts = np.bincount(leaf_to_l1[l1_t_s], minlength=tgt_leaves.size)
            ptr = np.zeros(tgt_leaves.size + 1, dtype=np.int32)
            np.cumsum(counts, out=ptr[1:])
            self._l1_ptr = ptr
            self._l1_src_boxes = np.ascontiguousarray(l1_s_s, dtype=np.int32)
        else:
            self._l1_ptr = np.zeros(tgt_leaves.size + 1, dtype=np.int32)
            self._l1_src_boxes = np.empty(0, dtype=np.int32)

        # 2. Level-local indexing for levels 2..max_level
        self._level_boxes: dict[int, np.ndarray] = {}
        self._box_to_loc = np.full(self._n_boxes, -1, dtype=np.int32)
        self._level_src_leaves: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._level_tgt_leaves: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._parent_children_loc: dict[int, np.ndarray] = {}
        self._child_parent_loc: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        for ell in range(2, self._max_level + 1):
            b_ids = np.flatnonzero(self._level == ell).astype(np.int32)
            self._level_boxes[ell] = b_ids
            self._box_to_loc[b_ids] = np.arange(b_ids.size, dtype=np.int32)

            sl_mask = (self._is_leaf[b_ids] == 1) & (
                self._src_end[b_ids] > self._src_start[b_ids]
            )
            sl_loc = np.flatnonzero(sl_mask).astype(np.int32)
            self._level_src_leaves[ell] = (
                np.ascontiguousarray(b_ids[sl_loc], dtype=np.int32),
                np.ascontiguousarray(sl_loc, dtype=np.int32),
            )

            tl_mask = (self._is_leaf[b_ids] == 1) & (
                self._tgt_end[b_ids] > self._tgt_start[b_ids]
            )
            tl_loc = np.flatnonzero(tl_mask).astype(np.int32)
            self._level_tgt_leaves[ell] = (
                np.ascontiguousarray(b_ids[tl_loc], dtype=np.int32),
                np.ascontiguousarray(tl_loc, dtype=np.int32),
            )

        for ell in range(2, self._max_level):
            p_ids = self._level_boxes[ell]
            c_ids = self._level_boxes[ell + 1]
            ch_raw = self._children[p_ids]  # (n_p, 8)
            pc_loc = np.where(
                ch_raw >= 0, self._box_to_loc[np.maximum(ch_raw, 0)], -1
            ).astype(np.int32)
            self._parent_children_loc[ell] = np.ascontiguousarray(
                pc_loc, dtype=np.int32
            )

            par_of_c = self._parent[c_ids]
            par_loc = self._box_to_loc[par_of_c].astype(np.int32)
            oct_c = (
                (self._ix[c_ids] & 1)
                | ((self._iy[c_ids] & 1) << 1)
                | ((self._iz[c_ids] & 1) << 2)
            ).astype(np.int32)
            self._child_parent_loc[ell + 1] = (
                np.ascontiguousarray(par_loc, dtype=np.int32),
                np.ascontiguousarray(oct_c, dtype=np.int32),
            )

        # 3. Group List 3 by source box level, List 4 by target box level
        self._l3_by_level: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        if l3_s.size > 0:
            s_lvls = self._level[l3_s]
            for ell in range(2, self._max_level + 1):
                m = s_lvls == ell
                if not np.any(m):
                    continue
                lt = l3_t[m]
                ls = l3_s[m]
                uniq_t, inv = np.unique(lt, return_inverse=True)
                ord_ = np.argsort(inv, kind="stable")
                ls_o = ls[ord_]
                cnt = np.bincount(inv[ord_], minlength=uniq_t.size)
                ptr = np.zeros(uniq_t.size + 1, dtype=np.int32)
                np.cumsum(cnt, out=ptr[1:])
                self._l3_by_level[ell] = (
                    np.ascontiguousarray(uniq_t, dtype=np.int32),
                    ptr,
                    np.ascontiguousarray(ls_o, dtype=np.int32),
                    np.ascontiguousarray(self._box_to_loc[ls_o], dtype=np.int32),
                )

        self._l4_by_level: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        if l4_t.size > 0:
            t_lvls = self._level[l4_t]
            for ell in range(2, self._max_level + 1):
                m = t_lvls == ell
                if not np.any(m):
                    continue
                lt = l4_t[m]
                ls = l4_s[m]
                uniq_t, inv = np.unique(lt, return_inverse=True)
                ord_ = np.argsort(inv, kind="stable")
                ls_o = ls[ord_]
                cnt = np.bincount(inv[ord_], minlength=uniq_t.size)
                ptr = np.zeros(uniq_t.size + 1, dtype=np.int32)
                np.cumsum(cnt, out=ptr[1:])
                self._l4_by_level[ell] = (
                    np.ascontiguousarray(uniq_t, dtype=np.int32),
                    np.ascontiguousarray(self._box_to_loc[uniq_t], dtype=np.int32),
                    ptr,
                    np.ascontiguousarray(ls_o, dtype=np.int32),
                )

        # 4. Select low- vs high-frequency regime per level & build operators
        kh_cross = _select_crossover_kh(self._tol, self._cfg.crossover_kh)
        self._level_ops: dict[int, _LevelOp3D] = {}
        max_low_p = 0

        for ell in range(2, self._max_level + 1):
            b_ids = self._level_boxes[ell]
            h_ell = self._root_size / float(1 << ell)
            kr_h = self._k.real * h_ell
            ki_h = self._k.imag * h_ell
            # High-frequency Rokhlin regime needs kr*H >= kh_cross and mild damping.
            # (ki*H <= 2.5 keeps exp(0.866 * ki * H) <= 9 on S^2, zero FP64 loss).
            is_high = (kr_h >= kh_cross) and (ki_h <= 2.5)
            rscale = 0.5 * math.sqrt(3.0) * h_ell
            if is_high:
                l_bw = _select_rokhlin_bandwidth(self._k, h_ell, self._tol)
                grid = _build_rokhlin_grid(self._k, h_ell, l_bw)
                # List 3/4 truncation for a point + one box (radius sqrt(3)/2 H).
                digits = max(2.0, -math.log10(max(min(self._tol, 1e-1), 1e-14)))
                x_half = 0.5 * math.sqrt(3.0) * abs(self._k) * h_ell
                l_eff = min(
                    l_bw,
                    max(
                        4,
                        math.ceil(
                                x_half
                                + 1.25
                                * (digits**0.75)
                                * (max(x_half, 1.0) ** (1.0 / 3.0))
                                + 2.0
                            ),
                    ),
                )
                self._level_ops[ell] = _LevelOp3D(
                    level=ell,
                    box_size=h_ell,
                    is_high=True,
                    p=0,
                    rscale=rscale,
                    grid=grid,
                    l_eff_list34=l_eff,
                )
            else:
                p_ord = _select_low_order(abs(self._k) * h_ell, self._tol)
                max_low_p = max(max_low_p, p_ord)
                self._level_ops[ell] = _LevelOp3D(
                    level=ell,
                    box_size=h_ell,
                    is_high=False,
                    p=p_ord,
                    rscale=rscale,
                    grid=None,
                )

        # Shared cached Wigner rotation tables for all low-frequency levels
        self._max_low_p = max_low_p
        if max_low_p > 0:
            (
                self._d_pos,
                self._d_neg,
                self._d_off,
                self._c_phi_tab,
                self._s_phi_tab,
            ) = _build_octant_wigner_tables(max_low_p)
            (
                self._rot_y_r,
                self._rot_y_i,
                self._rot_x_r,
                self._rot_x_i,
                self._rot_off,
            ) = _build_axis_wigner_tables(max_low_p)
        else:
            self._d_pos = self._d_neg = self._c_phi_tab = self._s_phi_tab = np.empty(
                0, dtype=np.float64
            )
            self._d_off = self._rot_off = np.empty(0, dtype=np.int32)
            self._rot_y_r = self._rot_y_i = self._rot_x_r = self._rot_x_i = np.empty(
                0, dtype=np.float64
            )

        # Group List-2 pairs by level and build M2L plans
        l2_by_lvl: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if l2_t.size > 0:
            l2_lvls = self._level[l2_t]
            for ell in range(2, self._max_level + 1):
                m = l2_lvls == ell
                if np.any(m):
                    l2_by_lvl[ell] = (l2_t[m], l2_s[m])

        for ell, op in self._level_ops.items():
            n_lvl = self._level_boxes[ell].size
            if ell not in l2_by_lvl:
                continue
            lt_g, ls_g = l2_by_lvl[ell]
            lt_loc = self._box_to_loc[lt_g]
            ls_loc = self._box_to_loc[ls_g]
            dx = self._ix[lt_g] - self._ix[ls_g]
            dy = self._iy[lt_g] - self._iy[ls_g]
            dz = self._iz[lt_g] - self._iz[ls_g]

            if not op.is_high:
                op.pw_z, op.pw_y, op.pw_x = _build_pw_level_plans(
                    self._k, op.box_size, op.p, op.rscale, self._tol
                )
                # Partition List-2 pairs into 6 mutually exclusive cones:
                # ±z: |dz|>=2; ±y: |dz|<=1,|dy|>=2; ±x: |dz|<=1,|dy|<=1,|dx|>=2
                m_zp = dz >= 2
                m_zn = dz <= -2
                m_rem_z = (~m_zp) & (~m_zn)
                m_yp = m_rem_z & (dy >= 2)
                m_yn = m_rem_z & (dy <= -2)
                m_rem_y = m_rem_z & (~m_yp) & (~m_yn)
                m_xp = m_rem_y & (dx >= 2)
                m_xn = m_rem_y & (dx <= -2)

                def _build_cone_csr(
                    mask: np.ndarray,
                    du: np.ndarray,
                    dv: np.ndarray,
                    dw_abs: np.ndarray,
                    n_lvl_cur: int = n_lvl,
                    lt_cur: np.ndarray = lt_loc,
                    ls_cur: np.ndarray = ls_loc,
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                    if not np.any(mask):
                        return (
                            np.zeros(n_lvl_cur + 1, dtype=np.int32),
                            np.empty(0, dtype=np.int32),
                            np.empty(0, dtype=np.int32),
                            np.empty(0, dtype=np.int32),
                        )
                    t_c = lt_cur[mask]
                    s_c = ls_cur[mask]
                    uv_c = ((du[mask] + 3) * 7 + (dv[mask] + 3)).astype(np.int32)
                    dw_c = dw_abs[mask].astype(np.int32)
                    ord_ = np.argsort(t_c, kind="stable")
                    t_c = t_c[ord_]
                    cnt = np.bincount(t_c, minlength=n_lvl_cur)
                    ptr = np.zeros(n_lvl_cur + 1, dtype=np.int32)
                    np.cumsum(cnt, out=ptr[1:])
                    return (
                        ptr,
                        np.ascontiguousarray(s_c[ord_], dtype=np.int32),
                        np.ascontiguousarray(uv_c[ord_], dtype=np.int32),
                        np.ascontiguousarray(dw_c[ord_], dtype=np.int32),
                    )

                # Rotated frame offsets:
                # ±z: (u, v, w) = (dx, dy, dz)
                # ±y via R_y2z (x'=z, y'=x, z'=y): (u, v, w) = (dz, dx, dy)
                # ±x via R_x2z (x'=y, y'=z, z'=x): (u, v, w) = (dy, dz, dx)
                op.m2l_cones = {
                    "+z": _build_cone_csr(m_zp, dx, dy, dz),
                    "-z": _build_cone_csr(m_zn, dx, dy, -dz),
                    "+y": _build_cone_csr(m_yp, dz, dx, dy),
                    "-y": _build_cone_csr(m_yn, dz, dx, -dy),
                    "+x": _build_cone_csr(m_xp, dy, dz, dx),
                    "-x": _build_cone_csr(m_xn, dy, dz, -dx),
                }
            else:
                # Group List-2 pairs by canonical cousin offset (dx, dy, dz)
                code = ((dx + 3) * 49 + (dy + 3) * 7 + (dz + 3)).astype(np.int32)
                ord_ = np.argsort(code, kind="stable")
                code_s = code[ord_]
                src_s = ls_loc[ord_]
                tgt_s = lt_loc[ord_]
                uniq_codes, _starts, counts = np.unique(
                    code_s, return_index=True, return_counts=True
                )
                n_c = int(uniq_codes.size)
                c_ptr = np.zeros(n_c + 1, dtype=np.int32)
                np.cumsum(counts, out=c_ptr[1:])
                c_rad = np.empty(n_c, dtype=np.int32)
                c_dx = np.empty(n_c, dtype=np.float64)
                c_dy = np.empty(n_c, dtype=np.float64)
                c_dz = np.empty(n_c, dtype=np.float64)
                for idx_c, cc in enumerate(uniq_codes):
                    cc_i = int(cc)
                    ddx = (cc_i // 49) - 3
                    ddy = ((cc_i % 49) // 7) - 3
                    ddz = (cc_i % 7) - 3
                    r2 = ddx * ddx + ddy * ddy + ddz * ddz
                    c_rad[idx_c] = _R2_TO_RAD_ID[r2]
                    inv_r = 1.0 / math.sqrt(float(r2))
                    c_dx[idx_c] = ddx * inv_r
                    c_dy[idx_c] = ddy * inv_r
                    c_dz[idx_c] = ddz * inv_r
                op.rokhlin_cousins = (
                    c_rad,
                    c_dx,
                    c_dy,
                    c_dz,
                    c_ptr,
                    np.ascontiguousarray(src_s, dtype=np.int32),
                    np.ascontiguousarray(tgt_s, dtype=np.int32),
                )

        # 5. Build inter-level M2M/L2L transfer operators (stored on parent ell).
        for ell in range(2, self._max_level):
            op_p = self._level_ops[ell]
            op_c = self._level_ops[ell + 1]
            if not op_p.is_high and not op_c.is_high:
                delta = 0.25 * math.sqrt(3.0) * op_p.box_size
                (
                    op_p.coax_m2m_r,
                    op_p.coax_m2m_i,
                    op_p.coax_l2l_r,
                    op_p.coax_l2l_i,
                ) = _build_coaxial_m2m_l2l(
                    op_p.p, op_c.p, self._k, op_p.rscale, op_c.rscale, delta
                )
            elif op_p.is_high and op_c.is_high:
                assert op_p.grid is not None and op_c.grid is not None
                (
                    op_p.i_even,
                    op_p.i_odd,
                    op_p.an_even,
                    op_p.an_odd,
                ) = _build_rokhlin_polar_transfer(op_c.grid, op_p.grid)
                (
                    op_p.sh_up_r,
                    op_p.sh_up_i,
                    op_p.sh_dn_r,
                    op_p.sh_dn_i,
                ) = _build_octant_phase_shifts(self._k, op_p.box_size, op_p.grid)
            elif op_p.is_high and not op_c.is_high:
                # Exact crossover bridge (low-freq child -> high-freq parent)
                assert op_p.grid is not None
                (
                    op_p.bridge_b_r,
                    op_p.bridge_b_i,
                    op_p.bridge_a_r,
                    op_p.bridge_a_i,
                ) = _build_crossover_bridge_mats(
                    op_c.p, self._k, op_c.rscale, op_p.grid
                )
                (
                    op_p.sh_up_r,
                    op_p.sh_up_i,
                    op_p.sh_dn_r,
                    op_p.sh_dn_i,
                ) = _build_octant_phase_shifts(self._k, op_p.box_size, op_p.grid)

    def _p2p_list1_numpy(
        self,
        has_chg: bool,
        cr: np.ndarray,
        ci: np.ndarray,
        has_dip: bool,
        pxr: np.ndarray,
        pxi: np.ndarray,
        pyr: np.ndarray,
        pyi: np.ndarray,
        pzr: np.ndarray,
        pzi: np.ndarray,
        pg: int,
        pot: np.ndarray,
        gx: np.ndarray | None,
        gy: np.ndarray | None,
        gz: np.ndarray | None,
    ) -> None:
        """Pure-NumPy List-1 near-field evaluator."""
        q_c = (cr + 1j * ci) if has_chg else None
        px_c = (pxr + 1j * pxi) if has_dip else None
        py_c = (pyr + 1j * pyi) if has_dip else None
        pz_c = (pzr + 1j * pzi) if has_dip else None
        kc = self._k

        for li, tb in enumerate(self._l1_tgt_leaves):
            ts, te = int(self._tgt_start[tb]), int(self._tgt_end[tb])
            p0, p1 = int(self._l1_ptr[li]), int(self._l1_ptr[li + 1])
            if ts >= te or p0 >= p1:
                continue
            tx = self._tx_ord[ts:te, None]
            ty = self._ty_ord[ts:te, None]
            tz = self._tz_ord[ts:te, None]
            for e in range(p0, p1):
                sb = int(self._l1_src_boxes[e])
                ss, se = int(self._src_start[sb]), int(self._src_end[sb])
                dx = tx - self._sx_ord[None, ss:se]
                dy = ty - self._sy_ord[None, ss:se]
                dz = tz - self._sz_ord[None, ss:se]
                r2 = dx * dx + dy * dy + dz * dz
                mask = r2 > 0.0
                if self._same_src_tgt and sb == int(tb):
                    np.fill_diagonal(mask, False)
                safe_r2 = np.where(mask, r2, 1.0)
                r = np.sqrt(safe_r2)
                inv_r = np.where(mask, 1.0 / r, 0.0)
                inv_r2 = np.where(mask, 1.0 / safe_r2, 0.0)
                ekr = np.where(mask, np.exp(1j * kc * r) * inv_r, 0.0)

                if has_chg and q_c is not None:
                    qs = q_c[ss:se]
                    pot[ts:te] += ekr @ qs
                    if (
                        pg == 2
                        and gx is not None
                        and gy is not None
                        and gz is not None
                    ):
                        f = ekr * (1j * kc * r - 1.0) * inv_r2
                        fq = f * qs[None, :]
                        gx[ts:te] += np.sum(fq * dx, axis=1)
                        gy[ts:te] += np.sum(fq * dy, axis=1)
                        gz[ts:te] += np.sum(fq * dz, axis=1)
                if (
                    has_dip
                    and px_c is not None
                    and py_c is not None
                    and pz_c is not None
                ):
                    pxs, pys, pzs = px_c[ss:se], py_c[ss:se], pz_c[ss:se]
                    rdp = dx * pxs[None, :] + dy * pys[None, :] + dz * pzs[None, :]
                    f = ekr * (1.0 - 1j * kc * r) * inv_r2
                    pot[ts:te] += np.sum(f * rdp, axis=1)
                    if (
                        pg == 2
                        and gx is not None
                        and gy is not None
                        and gz is not None
                    ):
                        fp_r = (
                            ekr
                            * ((kc * kc) * safe_r2 - 3.0 * (1.0 - 1j * kc * r))
                            * (inv_r2 * inv_r2)
                        )
                        c_term = fp_r * rdp
                        gx[ts:te] += np.sum(f * pxs[None, :] + c_term * dx, axis=1)
                        gy[ts:te] += np.sum(f * pys[None, :] + c_term * dy, axis=1)
                        gz[ts:te] += np.sum(f * pzs[None, :] + c_term * dz, axis=1)

    def _p2m_level_numpy(
        self,
        ell: int,
        op: _LevelOp3D,
        has_chg: bool,
        cr: np.ndarray,
        ci: np.ndarray,
        has_dip: bool,
        pxr: np.ndarray,
        pxi: np.ndarray,
        pyr: np.ndarray,
        pyi: np.ndarray,
        pzr: np.ndarray,
        pzi: np.ndarray,
        m_arr: np.ndarray,
    ) -> None:
        """Pure-NumPy P2M at level ``ell``."""
        leaf_ids, leaf_locs = self._level_src_leaves[ell]
        if leaf_ids.size == 0:
            return
        q_c = (cr + 1j * ci) if has_chg else None
        px_c = (pxr + 1j * pxi) if has_dip else None
        py_c = (pyr + 1j * pyi) if has_dip else None
        pz_c = (pzr + 1j * pzi) if has_dip else None

        if not op.is_high:
            p = op.p
            p1 = (p + 1) if has_dip else p
            flip_idx = np.array(
                [n * n + n - m for n in range(p + 1) for m in range(-n, n + 1)],
                dtype=np.int32,
            )
            for b, loc in zip(leaf_ids, leaf_locs, strict=True):
                ss, se = int(self._src_start[b]), int(self._src_end[b])
                dx = self._sx_ord[ss:se] - self._cx[b]
                dy = self._sy_ord[ss:se] - self._cy[b]
                dz = self._sz_ord[ss:se] - self._cz[b]
                psi = _eval_psi_tilde_batch_np(p1, dx, dy, dz, self._k, op.rscale)
                if has_chg and q_c is not None:
                    acc = q_c[ss:se] @ psi[:, : (p + 1) * (p + 1)]
                    m_arr[loc] += acc[flip_idx]
                if (
                    has_dip
                    and px_c is not None
                    and py_c is not None
                    and pz_c is not None
                ):
                    ax = px_c[ss:se] @ psi
                    ay = py_c[ss:se] @ psi
                    az = pz_c[ss:se] @ psi
                    dxm, _, _ = _modal_deriv_np(p, 0, self._k, op.rscale, ax)
                    _, dym, _ = _modal_deriv_np(p, 0, self._k, op.rscale, ay)
                    _, _, dzm = _modal_deriv_np(p, 0, self._k, op.rscale, az)
                    m_arr[loc] += (dxm + dym + dzm)[flip_idx]
        else:
            assert op.grid is not None
            g = op.grid
            for b, loc in zip(leaf_ids, leaf_locs, strict=True):
                ss, se = int(self._src_start[b]), int(self._src_end[b])
                dx = self._sx_ord[ss:se] - self._cx[b]
                dy = self._sy_ord[ss:se] - self._cy[b]
                dz = self._sz_ord[ss:se] - self._cz[b]
                dot = (
                    g.dir_x[:, None] * dx[None, :]
                    + g.dir_y[:, None] * dy[None, :]
                    + g.dir_z[:, None] * dz[None, :]
                )
                ex = np.exp(-1j * self._k * dot)
                if has_chg and q_c is not None:
                    m_arr[loc] += ex @ q_c[ss:se]
                if (
                    has_dip
                    and px_c is not None
                    and py_c is not None
                    and pz_c is not None
                ):
                    sdp = (
                        g.dir_x[:, None] * px_c[None, ss:se]
                        + g.dir_y[:, None] * py_c[None, ss:se]
                        + g.dir_z[:, None] * pz_c[None, ss:se]
                    )
                    m_arr[loc] += np.sum((-1j * self._k) * sdp * ex, axis=1)

    def _l2p_level_numpy(
        self,
        ell: int,
        op: _LevelOp3D,
        l_arr: np.ndarray,
        pg: int,
        pot: np.ndarray,
        gx: np.ndarray | None,
        gy: np.ndarray | None,
        gz: np.ndarray | None,
    ) -> None:
        """Pure-NumPy L2P at level ``ell``."""
        leaf_ids, leaf_locs = self._level_tgt_leaves[ell]
        if leaf_ids.size == 0:
            return
        if not op.is_high:
            p = op.p
            p1 = (p + 1) if pg == 2 else p
            nmodes = (p + 1) * (p + 1)
            for b, loc in zip(leaf_ids, leaf_locs, strict=True):
                ts, te = int(self._tgt_start[b]), int(self._tgt_end[b])
                dx = self._tx_ord[ts:te] - self._cx[b]
                dy = self._ty_ord[ts:te] - self._cy[b]
                dz = self._tz_ord[ts:te] - self._cz[b]
                psi = _eval_psi_tilde_batch_np(p1, dx, dy, dz, self._k, op.rscale)
                pot[ts:te] += psi[:, :nmodes] @ l_arr[loc]
                if pg == 2 and gx is not None and gy is not None and gz is not None:
                    lx, ly, lz = _modal_deriv_transpose_np(
                        p, 0, self._k, op.rscale, l_arr[loc]
                    )
                    gx[ts:te] += psi @ lx
                    gy[ts:te] += psi @ ly
                    gz[ts:te] += psi @ lz
        else:
            assert op.grid is not None
            g = op.grid
            for b, loc in zip(leaf_ids, leaf_locs, strict=True):
                ts, te = int(self._tgt_start[b]), int(self._tgt_end[b])
                dx = self._tx_ord[ts:te] - self._cx[b]
                dy = self._ty_ord[ts:te] - self._cy[b]
                dz = self._tz_ord[ts:te] - self._cz[b]
                dot = (
                    dx[:, None] * g.dir_x[None, :]
                    + dy[:, None] * g.dir_y[None, :]
                    + dz[:, None] * g.dir_z[None, :]
                )
                wg = g.weights * l_arr[loc]
                ex = np.exp(1j * self._k * dot)
                pot[ts:te] += ex @ wg
                if pg == 2 and gx is not None and gy is not None and gz is not None:
                    ik_wg = (1j * self._k) * wg
                    gx[ts:te] += ex @ (ik_wg * g.dir_x)
                    gy[ts:te] += ex @ (ik_wg * g.dir_y)
                    gz[ts:te] += ex @ (ik_wg * g.dir_z)

    def _m2l_pw_level_numpy(
        self, op: _LevelOp3D, m_arr: np.ndarray, l_arr: np.ndarray
    ) -> None:
        """Pure-NumPy 6-cone plane-wave M2L at low-frequency level ``op.level``."""
        if op.m2l_cones is None:
            return
        p = op.p
        n_boxes = m_arr.shape[0]
        rot_y = self._rot_y_r + 1j * self._rot_y_i
        rot_x = self._rot_x_r + 1j * self._rot_x_i

        axis_specs = [
            ("z", op.pw_z, None, op.m2l_cones["+z"], op.m2l_cones["-z"]),
            ("y", op.pw_y, rot_y, op.m2l_cones["+y"], op.m2l_cones["-y"]),
            ("x", op.pw_x, rot_x, op.m2l_cones["+x"], op.m2l_cones["-x"]),
        ]
        for _, plan, rot_mat, pos_csr, neg_csr in axis_specs:
            if plan is None:
                continue
            m_use = (
                _apply_block_wigner_np(
                    p, rot_mat, self._rot_off, m_arr, adjoint=False
                )
                if rot_mat is not None
                else m_arr
            )
            qm2e = plan.qm2e_r + 1j * plan.qm2e_i
            qe2l = plan.qe2l_r + 1j * plan.qe2l_i
            t_uv = plan.t_uv_r + 1j * plan.t_uv_i
            t_w = plan.t_w_r + 1j * plan.t_w_i

            wp = np.zeros((n_boxes, plan.n_dir), dtype=np.complex128)
            wn = np.zeros((n_boxes, plan.n_dir), dtype=np.complex128)

            # M2E
            for j in range(plan.n_rad):
                m_cnt = int(plan.ring_m[j])
                d0 = int(plan.ring_off[j])
                fp = np.zeros((n_boxes, m_cnt), dtype=np.complex128)
                fn = np.zeros((n_boxes, m_cnt), dtype=np.complex128)
                for m in range(-p, p + 1):
                    am = abs(m)
                    ns_ev = np.arange(am, p + 1, 2)
                    ns_od = np.arange(am + 1, p + 1, 2)
                    ev = (
                        m_use[:, ns_ev * ns_ev + ns_ev + m] @ qm2e[am, j, ns_ev]
                        if ns_ev.size
                        else 0.0
                    )
                    od = (
                        m_use[:, ns_od * ns_od + ns_od + m] @ qm2e[am, j, ns_od]
                        if ns_od.size
                        else 0.0
                    )
                    k_bin = m % m_cnt
                    fp[:, k_bin] += ev + od
                    fn[:, k_bin] += ev - od
                ang = (2.0 * math.pi / m_cnt) * np.outer(
                    np.arange(m_cnt), np.arange(m_cnt)
                )
                epos = np.exp(1j * ang)  # (k, q)
                wp[:, d0 : d0 + m_cnt] = fp @ epos
                wn[:, d0 : d0 + m_cnt] = fn @ epos

            # E2E + E2L
            l_rot = np.zeros_like(m_use)
            pos_ptr, pos_src, pos_uv, pos_dw = pos_csr
            neg_ptr, neg_src, neg_uv, neg_dw = neg_csr
            vp = np.zeros((n_boxes, plan.n_dir), dtype=np.complex128)
            vn = np.zeros((n_boxes, plan.n_dir), dtype=np.complex128)

            for t in range(n_boxes):
                p0, p1 = int(pos_ptr[t]), int(pos_ptr[t + 1])
                if p0 < p1:
                    s_ids = pos_src[p0:p1]
                    uv_ids = pos_uv[p0:p1]
                    dws = pos_dw[p0:p1]
                    m2 = dws == 2
                    m3 = ~m2
                    if np.any(m2):
                        vp[t] += t_w[0] * np.sum(
                            t_uv[uv_ids[m2]] * wp[s_ids[m2]], axis=0
                        )
                    if np.any(m3):
                        vp[t] += t_w[1] * np.sum(
                            t_uv[uv_ids[m3]] * wp[s_ids[m3]], axis=0
                        )
                n0, n1 = int(neg_ptr[t]), int(neg_ptr[t + 1])
                if n0 < n1:
                    s_ids = neg_src[n0:n1]
                    uv_ids = neg_uv[n0:n1]
                    dws = neg_dw[n0:n1]
                    m2 = dws == 2
                    m3 = ~m2
                    if np.any(m2):
                        vn[t] += t_w[0] * np.sum(
                            t_uv[uv_ids[m2]] * wn[s_ids[m2]], axis=0
                        )
                    if np.any(m3):
                        vn[t] += t_w[1] * np.sum(
                            t_uv[uv_ids[m3]] * wn[s_ids[m3]], axis=0
                        )

            for j in range(plan.n_rad):
                m_cnt = int(plan.ring_m[j])
                d0 = int(plan.ring_off[j])
                ang = (2.0 * math.pi / m_cnt) * np.outer(
                    np.arange(m_cnt), np.arange(m_cnt)
                )
                eneg = np.exp(-1j * ang)  # (q, k)
                hp = vp[:, d0 : d0 + m_cnt] @ eneg
                hn = vn[:, d0 : d0 + m_cnt] @ eneg
                for m in range(-p, p + 1):
                    am = abs(m)
                    k_bin = m % m_cnt
                    ev = hp[:, k_bin] + hn[:, k_bin]
                    od = hp[:, k_bin] - hn[:, k_bin]
                    ns_ev = np.arange(am, p + 1, 2)
                    ns_od = np.arange(am + 1, p + 1, 2)
                    if ns_ev.size:
                        l_rot[:, ns_ev * ns_ev + ns_ev + m] += (
                            ev[:, None] * qe2l[am, j, ns_ev][None, :]
                        )
                    if ns_od.size:
                        l_rot[:, ns_od * ns_od + ns_od + m] += (
                            od[:, None] * qe2l[am, j, ns_od][None, :]
                        )

            if rot_mat is not None:
                l_arr += _apply_block_wigner_np(
                    p, rot_mat, self._rot_off, l_rot, adjoint=True
                )
            else:
                l_arr += l_rot

    def _m2l_rokhlin_level_numpy(
        self, op: _LevelOp3D, f_arr: np.ndarray, g_arr: np.ndarray
    ) -> None:
        """Pure-NumPy Clenshaw Rokhlin M2L at high-frequency level ``op.level``."""
        if op.rokhlin_cousins is None or op.grid is None:
            return
        grid = op.grid
        c_rad, c_dx, c_dy, c_dz, c_ptr, p_src, p_tgt = op.rokhlin_cousins
        c_rev = grid.c_rev_r + 1j * grid.c_rev_i
        n_ell = grid.L + 1
        for c in range(c_rad.size):
            p0, p1 = int(c_ptr[c]), int(c_ptr[c + 1])
            if p0 >= p1:
                continue
            mu = grid.dir_x * c_dx[c] + grid.dir_y * c_dy[c] + grid.dir_z * c_dz[c]
            cr = c_rev[int(c_rad[c])]
            b1 = np.zeros(grid.n_dir, dtype=np.complex128)
            b2 = np.zeros(grid.n_dir, dtype=np.complex128)
            for idx in range(n_ell):
                b0 = cr[idx] + (grid.a_rev[idx] * mu) * b1 - grid.b_rev[idx] * b2
                b2, b1 = b1, b0
            t_vec = b1
            for e in range(p0, p1):
                g_arr[int(p_tgt[e])] += t_vec * f_arr[int(p_src[e])]

    def _m2m_numpy(
        self,
        ell_p: int,
        op_p: _LevelOp3D,
        op_c: _LevelOp3D,
        mc: np.ndarray,
        mp: np.ndarray,
    ) -> None:
        """Pure-NumPy upward M2M (low-low, low-high bridge, or high-high)."""
        pc_loc = self._parent_children_loc[ell_p]
        n_p = pc_loc.shape[0]
        if not op_p.is_high and not op_c.is_high:
            assert op_p.coax_m2m_r is not None and op_p.coax_m2m_i is not None
            coax = op_p.coax_m2m_r + 1j * op_p.coax_m2m_i
            p_p, p_c = op_p.p, op_c.p
            p_min = min(p_p, p_c)
            e_phi = self._c_phi_tab + 1j * self._s_phi_tab
            for oct_id in range(8):
                ch_col = pc_loc[:, oct_id]
                valid = ch_col >= 0
                if not np.any(valid):
                    continue
                p_ids = np.flatnonzero(valid)
                c_ids = ch_col[valid]
                q_xy = oct_id & 3
                oz = (oct_id >> 2) & 1
                d_use = self._d_pos if oz else self._d_neg
                tw_c = np.array(
                    [
                        e_phi[q_xy, abs(m)]
                        if m >= 0
                        else np.conj(e_phi[q_xy, abs(m)])
                        for n in range(p_c + 1)
                        for m in range(-n, n + 1)
                    ],
                    dtype=np.complex128,
                )
                tw_p = np.array(
                    [
                        np.conj(e_phi[q_xy, abs(m)])
                        if m >= 0
                        else e_phi[q_xy, abs(m)]
                        for n in range(p_p + 1)
                        for m in range(-n, n + 1)
                    ],
                    dtype=np.complex128,
                )
                t1 = mc[c_ids] * tw_c[None, :]
                t2 = _apply_block_wigner_np(
                    p_c, d_use, self._d_off, t1, adjoint=False
                )
                t3 = np.zeros(
                    (p_ids.size, (p_p + 1) * (p_p + 1)), dtype=np.complex128
                )
                for m in range(-p_min, p_min + 1):
                    am = abs(m)
                    ns_c = np.arange(am, p_c + 1)
                    ns_p = np.arange(am, p_p + 1)
                    mat = coax[am, am : p_p + 1, am : p_c + 1]
                    t3[:, ns_p * ns_p + ns_p + m] = (
                        t2[:, ns_c * ns_c + ns_c + m] @ mat.T
                    )
                t4 = _apply_block_wigner_np(
                    p_p, d_use, self._d_off, t3, adjoint=True
                )
                mp[p_ids] += t4 * tw_p[None, :]
        elif op_p.is_high and op_c.is_high:
            assert (
                op_p.grid is not None
                and op_c.grid is not None
                and op_p.i_even is not None
                and op_p.i_odd is not None
                and op_p.sh_up_r is not None
                and op_p.sh_up_i is not None
            )
            gc, gp = op_c.grid, op_p.grid
            half_c, half_p = gc.n_th // 2, gp.n_th // 2
            sh_up = op_p.sh_up_r + 1j * op_p.sh_up_i
            for pi in range(n_p):
                for oct_id in range(8):
                    cloc = int(pc_loc[pi, oct_id])
                    if cloc < 0:
                        continue
                    fc = mc[cloc].reshape(gc.n_th, gc.n_ph)
                    sc = np.fft.fft(fc, axis=1) / float(gc.n_ph)
                    sp = np.zeros((gp.n_th, gp.n_ph), dtype=np.complex128)
                    for m in range(-gc.L, gc.L + 1):
                        am = abs(m)
                        bc = m % gc.n_ph
                        bp = m % gp.n_ph
                        col = sc[:, bc]
                        ev = 0.5 * (col[:half_c] + col[: half_c - 1 : -1])
                        od = 0.5 * (col[:half_c] - col[: half_c - 1 : -1])
                        ye = op_p.i_even[am] @ ev
                        yo = op_p.i_odd[am] @ od
                        sp[:half_p, bp] = ye + yo
                        sp[: half_p - 1 : -1, bp] = ye - yo
                    fp_c = (np.fft.ifft(sp, axis=1) * float(gp.n_ph)).ravel()
                    mp[pi] += fp_c * sh_up[oct_id]
        elif op_p.is_high and not op_c.is_high:
            assert (
                op_p.grid is not None
                and op_p.bridge_b_r is not None
                and op_p.bridge_b_i is not None
                and op_p.sh_up_r is not None
                and op_p.sh_up_i is not None
            )
            gp = op_p.grid
            half_p = gp.n_th // 2
            b_mat = op_p.bridge_b_r + 1j * op_p.bridge_b_i
            sh_up = op_p.sh_up_r + 1j * op_p.sh_up_i
            p_c = op_c.p
            for pi in range(n_p):
                for oct_id in range(8):
                    cloc = int(pc_loc[pi, oct_id])
                    if cloc < 0:
                        continue
                    m_vec = mc[cloc]
                    sp = np.zeros((gp.n_th, gp.n_ph), dtype=np.complex128)
                    for m in range(-p_c, p_c + 1):
                        am = abs(m)
                        bp = m % gp.n_ph
                        ns_ev = np.arange(am, p_c + 1, 2)
                        ns_od = np.arange(am + 1, p_c + 1, 2)
                        ev = (
                            b_mat[am][:, ns_ev] @ m_vec[ns_ev * ns_ev + ns_ev + m]
                            if ns_ev.size
                            else 0.0
                        )
                        od = (
                            b_mat[am][:, ns_od] @ m_vec[ns_od * ns_od + ns_od + m]
                            if ns_od.size
                            else 0.0
                        )
                        sp[:half_p, bp] += ev + od
                        sp[: half_p - 1 : -1, bp] += ev - od
                    fp_c = (np.fft.ifft(sp, axis=1) * float(gp.n_ph)).ravel()
                    mp[pi] += fp_c * sh_up[oct_id]

    def _l2l_numpy(
        self,
        ell_p: int,
        op_p: _LevelOp3D,
        op_c: _LevelOp3D,
        lp: np.ndarray,
        lc: np.ndarray,
    ) -> None:
        """Pure-NumPy downward L2L (low-low, high-low bridge, or high-high)."""
        par_loc, oct_c = self._child_parent_loc[ell_p + 1]
        n_c = par_loc.size
        if not op_p.is_high and not op_c.is_high:
            assert op_p.coax_l2l_r is not None and op_p.coax_l2l_i is not None
            coax = op_p.coax_l2l_r + 1j * op_p.coax_l2l_i
            p_p, p_c = op_p.p, op_c.p
            p_min = min(p_p, p_c)
            e_phi = self._c_phi_tab + 1j * self._s_phi_tab
            for oct_id in range(8):
                mask = (par_loc >= 0) & (oct_c == oct_id)
                if not np.any(mask):
                    continue
                c_ids = np.flatnonzero(mask)
                p_ids = par_loc[mask]
                q_xy = oct_id & 3
                oz = (oct_id >> 2) & 1
                d_use = self._d_pos if oz else self._d_neg
                tw_p = np.array(
                    [
                        e_phi[q_xy, abs(m)]
                        if m >= 0
                        else np.conj(e_phi[q_xy, abs(m)])
                        for n in range(p_p + 1)
                        for m in range(-n, n + 1)
                    ],
                    dtype=np.complex128,
                )
                tw_c = np.array(
                    [
                        np.conj(e_phi[q_xy, abs(m)])
                        if m >= 0
                        else e_phi[q_xy, abs(m)]
                        for n in range(p_c + 1)
                        for m in range(-n, n + 1)
                    ],
                    dtype=np.complex128,
                )
                t1 = lp[p_ids] * tw_p[None, :]
                t2 = _apply_block_wigner_np(
                    p_p, d_use, self._d_off, t1, adjoint=False
                )
                t3 = np.zeros(
                    (c_ids.size, (p_c + 1) * (p_c + 1)), dtype=np.complex128
                )
                for m in range(-p_min, p_min + 1):
                    am = abs(m)
                    ns_p = np.arange(am, p_p + 1)
                    ns_c = np.arange(am, p_c + 1)
                    mat = coax[am, am : p_c + 1, am : p_p + 1]
                    t3[:, ns_c * ns_c + ns_c + m] = (
                        t2[:, ns_p * ns_p + ns_p + m] @ mat.T
                    )
                t4 = _apply_block_wigner_np(
                    p_c, d_use, self._d_off, t3, adjoint=True
                )
                lc[c_ids] += t4 * tw_c[None, :]
        elif op_p.is_high and op_c.is_high:
            assert (
                op_p.grid is not None
                and op_c.grid is not None
                and op_p.an_even is not None
                and op_p.an_odd is not None
                and op_p.sh_dn_r is not None
                and op_p.sh_dn_i is not None
            )
            gc, gp = op_c.grid, op_p.grid
            half_c, half_p = gc.n_th // 2, gp.n_th // 2
            sh_dn = op_p.sh_dn_r + 1j * op_p.sh_dn_i
            for ci in range(n_c):
                ploc = int(par_loc[ci])
                if ploc < 0:
                    continue
                oct_id = int(oct_c[ci])
                shifted = (lp[ploc] * sh_dn[oct_id]).reshape(gp.n_th, gp.n_ph)
                sp = np.fft.ifft(shifted, axis=1) * float(gp.n_ph)
                sc = np.zeros((gc.n_th, gc.n_ph), dtype=np.complex128)
                for m in range(-gc.L, gc.L + 1):
                    am = abs(m)
                    bp = m % gp.n_ph
                    bc = m % gc.n_ph
                    col = sp[:, bp]
                    ev = 0.5 * (col[:half_p] + col[: half_p - 1 : -1])
                    od = 0.5 * (col[:half_p] - col[: half_p - 1 : -1])
                    ye = op_p.an_even[am] @ ev
                    yo = op_p.an_odd[am] @ od
                    sc[:half_c, bc] = ye + yo
                    sc[: half_c - 1 : -1, bc] = ye - yo
                lc[ci] += np.fft.fft(sc, axis=1).ravel()
        elif op_p.is_high and not op_c.is_high:
            assert (
                op_p.grid is not None
                and op_p.bridge_a_r is not None
                and op_p.bridge_a_i is not None
                and op_p.sh_dn_r is not None
                and op_p.sh_dn_i is not None
            )
            gp = op_p.grid
            half_p = gp.n_th // 2
            a_mat = op_p.bridge_a_r + 1j * op_p.bridge_a_i
            sh_dn = op_p.sh_dn_r + 1j * op_p.sh_dn_i
            p_c = op_c.p
            for ci in range(n_c):
                ploc = int(par_loc[ci])
                if ploc < 0:
                    continue
                oct_id = int(oct_c[ci])
                shifted = (lp[ploc] * sh_dn[oct_id]).reshape(gp.n_th, gp.n_ph)
                sp = np.fft.fft(shifted, axis=1)
                for m in range(-p_c, p_c + 1):
                    am = abs(m)
                    bp = m % gp.n_ph
                    col = sp[:, bp]
                    ev = col[:half_p] + col[: half_p - 1 : -1]
                    od = col[:half_p] - col[: half_p - 1 : -1]
                    ns_ev = np.arange(am, p_c + 1, 2)
                    ns_od = np.arange(am + 1, p_c + 1, 2)
                    if ns_ev.size:
                        lc[ci, ns_ev * ns_ev + ns_ev + m] += a_mat[am, ns_ev, :] @ ev
                    if ns_od.size:
                        lc[ci, ns_od * ns_od + ns_od + m] += a_mat[am, ns_od, :] @ od

    def _list3_level_numpy(
        self,
        ell: int,
        op: _LevelOp3D,
        m_arr: np.ndarray,
        has_chg: bool,
        cr: np.ndarray,
        ci: np.ndarray,
        has_dip: bool,
        pxr: np.ndarray,
        pxi: np.ndarray,
        pyr: np.ndarray,
        pyi: np.ndarray,
        pzr: np.ndarray,
        pzi: np.ndarray,
        pg: int,
        pot: np.ndarray,
        gx: np.ndarray | None,
        gy: np.ndarray | None,
        gz: np.ndarray | None,
    ) -> None:
        """Pure-NumPy List 3 M2P for source boxes at level ``ell``."""
        if ell not in self._l3_by_level:
            return
        tgt_leaves, ptr, src_boxes, src_locs = self._l3_by_level[ell]
        if not op.is_high:
            p = op.p
            p1 = (p + 1) if pg == 2 else p
            nmodes = (p + 1) * (p + 1)
            for ti, tb in enumerate(tgt_leaves):
                ts, te = int(self._tgt_start[tb]), int(self._tgt_end[tb])
                p0, p1_ = int(ptr[ti]), int(ptr[ti + 1])
                for e in range(p0, p1_):
                    sb = int(src_boxes[e])
                    sloc = int(src_locs[e])
                    dx = self._tx_ord[ts:te] - self._cx[sb]
                    dy = self._ty_ord[ts:te] - self._cy[sb]
                    dz = self._tz_ord[ts:te] - self._cz[sb]
                    phi = _eval_phi_tilde_batch_np(
                        p1, dx, dy, dz, self._k, op.rscale
                    )
                    pot[ts:te] += phi[:, :nmodes] @ m_arr[sloc]
                    if (
                        pg == 2
                        and gx is not None
                        and gy is not None
                        and gz is not None
                    ):
                        mx, my, mz = _modal_deriv_transpose_np(
                            p, 1, self._k, op.rscale, m_arr[sloc]
                        )
                        gx[ts:te] += phi @ mx
                        gy[ts:te] += phi @ my
                        gz[ts:te] += phi @ mz
        else:
            # High-freq List 3 via Clenshaw or exact P2P fallback
            assert op.grid is not None
            g = op.grid
            l_eff = op.l_eff_list34
            n_ell = l_eff + 1
            ells = np.arange(n_ell, dtype=np.int32)
            i_pows = np.array([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex128)[
                ells & 3
            ]
            pref = (1j * self._k * _INV_4PI) * i_pows * (2 * ells + 1)
            ell_rev = np.arange(l_eff, -1, -1, dtype=np.float64)
            a_rev = (2.0 * ell_rev + 1.0) / (ell_rev + 1.0)
            b_rev = (ell_rev + 1.0) / (ell_rev + 2.0)
            q_c = (cr + 1j * ci) if has_chg else None
            px_c = (pxr + 1j * pxi) if has_dip else None
            py_c = (pyr + 1j * pyi) if has_dip else None
            pz_c = (pzr + 1j * pzi) if has_dip else None

            for ti, tb in enumerate(tgt_leaves):
                ts, te = int(self._tgt_start[tb]), int(self._tgt_end[tb])
                p0, p1_ = int(ptr[ti]), int(ptr[ti + 1])
                for e in range(p0, p1_):
                    sb = int(src_boxes[e])
                    sloc = int(src_locs[e])
                    fs = m_arr[sloc]
                    for i in range(ts, te):
                        dx = float(self._tx_ord[i] - self._cx[sb])
                        dy = float(self._ty_ord[i] - self._cy[sb])
                        dz = float(self._tz_ord[i] - self._cz[sb])
                        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                        hv = _sph_hankel1_vec(l_eff, self._k * dist)
                        if abs(hv[l_eff]) > 1e4 or not np.isfinite(hv[l_eff]):
                            ss, se = int(self._src_start[sb]), int(self._src_end[sb])
                            rx = self._tx_ord[i] - self._sx_ord[ss:se]
                            ry = self._ty_ord[i] - self._sy_ord[ss:se]
                            rz = self._tz_ord[i] - self._sz_ord[ss:se]
                            r2 = rx * rx + ry * ry + rz * rz
                            r = np.sqrt(r2)
                            ekr = np.exp(1j * self._k * r) / r
                            if has_chg and q_c is not None:
                                qs = q_c[ss:se]
                                pot[i] += np.dot(ekr, qs)
                                if (
                                    pg == 2
                                    and gx is not None
                                    and gy is not None
                                    and gz is not None
                                ):
                                    f = ekr * (1j * self._k * r - 1.0) / r2 * qs
                                    gx[i] += np.dot(f, rx)
                                    gy[i] += np.dot(f, ry)
                                    gz[i] += np.dot(f, rz)
                            if (
                                has_dip
                                and px_c is not None
                                and py_c is not None
                                and pz_c is not None
                            ):
                                pxs, pys, pzs = px_c[ss:se], py_c[ss:se], pz_c[ss:se]
                                rdp = rx * pxs + ry * pys + rz * pzs
                                f = ekr * (1.0 - 1j * self._k * r) / r2
                                pot[i] += np.dot(f, rdp)
                                if (
                                    pg == 2
                                    and gx is not None
                                    and gy is not None
                                    and gz is not None
                                ):
                                    fp = (
                                        ekr
                                        * (
                                            (self._k**2) * r2
                                            - 3.0 * (1.0 - 1j * self._k * r)
                                        )
                                        / (r2 * r2)
                                        * rdp
                                    )
                                    gx[i] += np.dot(f, pxs) + np.dot(fp, rx)
                                    gy[i] += np.dot(f, pys) + np.dot(fp, ry)
                                    gz[i] += np.dot(f, pzs) + np.dot(fp, rz)
                            continue
                        c_rev = (pref * hv)[::-1]
                        mu = (g.dir_x * dx + g.dir_y * dy + g.dir_z * dz) / dist
                        b1 = np.zeros(g.n_dir, dtype=np.complex128)
                        b2 = np.zeros(g.n_dir, dtype=np.complex128)
                        for idx in range(n_ell):
                            b0 = (
                                c_rev[idx] + (a_rev[idx] * mu) * b1 - b_rev[idx] * b2
                            )
                            b2, b1 = b1, b0
                        v = g.weights * b1 * fs
                        pot[i] += np.sum(v)
                        if (
                            pg == 2
                            and gx is not None
                            and gy is not None
                            and gz is not None
                        ):
                            ikv = (1j * self._k) * v
                            gx[i] += np.dot(ikv, g.dir_x)
                            gy[i] += np.dot(ikv, g.dir_y)
                            gz[i] += np.dot(ikv, g.dir_z)

    def _list4_level_numpy(
        self,
        ell: int,
        op: _LevelOp3D,
        l_arr: np.ndarray,
        has_chg: bool,
        cr: np.ndarray,
        ci: np.ndarray,
        has_dip: bool,
        pxr: np.ndarray,
        pxi: np.ndarray,
        pyr: np.ndarray,
        pyi: np.ndarray,
        pzr: np.ndarray,
        pzi: np.ndarray,
        pg: int,
        pot: np.ndarray,
        gx: np.ndarray | None,
        gy: np.ndarray | None,
        gz: np.ndarray | None,
    ) -> None:
        """Pure-NumPy List 4 P2L into target boxes at level ``ell``."""
        if ell not in self._l4_by_level:
            return
        tgt_boxes, tgt_locs, ptr, src_boxes = self._l4_by_level[ell]
        q_c = (cr + 1j * ci) if has_chg else None
        px_c = (pxr + 1j * pxi) if has_dip else None
        py_c = (pyr + 1j * pyi) if has_dip else None
        pz_c = (pzr + 1j * pzi) if has_dip else None

        if not op.is_high:
            p = op.p
            p1 = (p + 1) if has_dip else p
            flip_idx = np.array(
                [n * n + n - m for n in range(p + 1) for m in range(-n, n + 1)],
                dtype=np.int32,
            )
            for ti, tb in enumerate(tgt_boxes):
                tloc = int(tgt_locs[ti])
                p0, p1_ = int(ptr[ti]), int(ptr[ti + 1])
                s_idx_list = [
                    np.arange(
                        int(self._src_start[sb]),
                        int(self._src_end[sb]),
                        dtype=np.int32,
                    )
                    for sb in src_boxes[p0:p1_]
                ]
                if not s_idx_list:
                    continue
                s_idx = np.concatenate(s_idx_list)
                dx = self._sx_ord[s_idx] - self._cx[tb]
                dy = self._sy_ord[s_idx] - self._cy[tb]
                dz = self._sz_ord[s_idx] - self._cz[tb]
                phi = _eval_phi_tilde_batch_np(p1, dx, dy, dz, self._k, op.rscale)
                if has_chg and q_c is not None:
                    acc = q_c[s_idx] @ phi[:, : (p + 1) * (p + 1)]
                    l_arr[tloc] += acc[flip_idx]
                if (
                    has_dip
                    and px_c is not None
                    and py_c is not None
                    and pz_c is not None
                ):
                    ax = px_c[s_idx] @ phi
                    ay = py_c[s_idx] @ phi
                    az = pz_c[s_idx] @ phi
                    dxm, _, _ = _modal_deriv_np(p, 1, self._k, op.rscale, ax)
                    _, dym, _ = _modal_deriv_np(p, 1, self._k, op.rscale, ay)
                    _, _, dzm = _modal_deriv_np(p, 1, self._k, op.rscale, az)
                    l_arr[tloc] += (dxm + dym + dzm)[flip_idx]
        else:
            assert op.grid is not None
            g = op.grid
            l_eff = op.l_eff_list34
            n_ell = l_eff + 1
            ells = np.arange(n_ell, dtype=np.int32)
            i_pows = np.array([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex128)[
                ells & 3
            ]
            pref = (1j * self._k * _INV_4PI) * i_pows * (2 * ells + 1)
            ell_rev = np.arange(l_eff, -1, -1, dtype=np.float64)
            a_rev = (2.0 * ell_rev + 1.0) / (ell_rev + 1.0)
            b_rev = (ell_rev + 1.0) / (ell_rev + 2.0)

            for ti, tb in enumerate(tgt_boxes):
                tloc = int(tgt_locs[ti])
                p0, p1_ = int(ptr[ti]), int(ptr[ti + 1])
                ts, te = int(self._tgt_start[tb]), int(self._tgt_end[tb])
                for e in range(p0, p1_):
                    sb = int(src_boxes[e])
                    ss, se = int(self._src_start[sb]), int(self._src_end[sb])
                    for j in range(ss, se):
                        dx = float(self._cx[tb] - self._sx_ord[j])
                        dy = float(self._cy[tb] - self._sy_ord[j])
                        dz = float(self._cz[tb] - self._sz_ord[j])
                        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                        hv = _sph_hankel1_vec(l_eff, self._k * dist)
                        if abs(hv[l_eff]) > 1e4 or not np.isfinite(hv[l_eff]):
                            rx = self._tx_ord[ts:te] - self._sx_ord[j]
                            ry = self._ty_ord[ts:te] - self._sy_ord[j]
                            rz = self._tz_ord[ts:te] - self._sz_ord[j]
                            r2 = rx * rx + ry * ry + rz * rz
                            r = np.sqrt(r2)
                            ekr = np.exp(1j * self._k * r) / r
                            if has_chg and q_c is not None:
                                pot[ts:te] += ekr * q_c[j]
                                if (
                                    pg == 2
                                    and gx is not None
                                    and gy is not None
                                    and gz is not None
                                ):
                                    f = ekr * (1j * self._k * r - 1.0) / r2 * q_c[j]
                                    gx[ts:te] += f * rx
                                    gy[ts:te] += f * ry
                                    gz[ts:te] += f * rz
                            if (
                                has_dip
                                and px_c is not None
                                and py_c is not None
                                and pz_c is not None
                            ):
                                rdp = rx * px_c[j] + ry * py_c[j] + rz * pz_c[j]
                                f = ekr * (1.0 - 1j * self._k * r) / r2
                                pot[ts:te] += f * rdp
                                if (
                                    pg == 2
                                    and gx is not None
                                    and gy is not None
                                    and gz is not None
                                ):
                                    fp = (
                                        ekr
                                        * (
                                            (self._k**2) * r2
                                            - 3.0 * (1.0 - 1j * self._k * r)
                                        )
                                        / (r2 * r2)
                                        * rdp
                                    )
                                    gx[ts:te] += f * px_c[j] + fp * rx
                                    gy[ts:te] += f * py_c[j] + fp * ry
                                    gz[ts:te] += f * pz_c[j] + fp * rz
                            continue
                        c_rev = (pref * hv)[::-1]
                        mu = (g.dir_x * dx + g.dir_y * dy + g.dir_z * dz) / dist
                        b1 = np.zeros(g.n_dir, dtype=np.complex128)
                        b2 = np.zeros(g.n_dir, dtype=np.complex128)
                        for idx in range(n_ell):
                            b0 = (
                                c_rev[idx] + (a_rev[idx] * mu) * b1 - b_rev[idx] * b2
                            )
                            b2, b1 = b1, b0
                        w_vec = np.zeros(g.n_dir, dtype=np.complex128)
                        if has_chg and q_c is not None:
                            w_vec += q_c[j]
                        if (
                            has_dip
                            and px_c is not None
                            and py_c is not None
                            and pz_c is not None
                        ):
                            w_vec += (-1j * self._k) * (
                                g.dir_x * px_c[j]
                                + g.dir_y * py_c[j]
                                + g.dir_z * pz_c[j]
                            )
                        l_arr[tloc] += w_vec * b1

    def evaluate(
        self,
        charges: np.ndarray | None = None,
        *,
        dipstr: np.ndarray | None = None,
        dipvec: np.ndarray | None = None,
        dipoles: np.ndarray | None = None,
        pg: int = 1,
    ) -> WidebandHelmholtz3DResult:
        """Evaluate the 3D Helmholtz potential (and optional gradient).

        Parameters
        ----------
        charges:
            Optional complex charge strengths of shape ``(n_src,)``.
        dipstr:
            Optional complex dipole strengths of shape ``(n_src,)``.
        dipvec:
            Optional real 3D dipole orientation vectors.
        dipoles:
            Optional complex 3D dipole vectors ``dipstr * dipvec``.
        pg:
            Output flag: ``1`` for potential only, ``2`` for potential and
            3D gradient ``(3, n_tgt)``.

        Returns
        -------
        WidebandHelmholtz3DResult
            Evaluated potentials, optional gradients, stage timings, and
            memory/tree diagnostics.
        """
        if pg not in (1, 2):
            raise ValueError(f"pg must be 1 or 2, got {pg!r}")

        has_chg = charges is not None
        dip_norm = _normalize_dipoles_3d(
            self._n_src, dipstr, dipvec, dipoles, self._cfg.points_layout
        )
        has_dip = dip_norm is not None
        if not has_chg and not has_dip:
            raise ValueError(
                "At least one of 'charges' or dipoles must be provided."
            )

        t_eval0 = time.perf_counter()
        n_tgt = self._n_tgt
        if n_tgt == 0 or self._n_src == 0:
            return WidebandHelmholtz3DResult(
                potential=np.zeros(n_tgt, dtype=np.complex128),
                grad=np.zeros((3, n_tgt), dtype=np.complex128) if pg == 2 else None,
                timings={
                    "tree_s": self._tree_s,
                    "setup_s": self._setup_s,
                    "near_s": 0.0,
                    "far_s": 0.0,
                    "p2m_s": 0.0,
                    "upward_s": 0.0,
                    "m2l_s": 0.0,
                    "downward_s": 0.0,
                    "l2p_s": 0.0,
                    "list3_s": 0.0,
                    "list4_s": 0.0,
                    "eval_s": time.perf_counter() - t_eval0,
                    "total_s": self._tree_s + self._setup_s,
                },
                stats={
                    "n_src": self._n_src,
                    "n_tgt": n_tgt,
                    "n_boxes": self._n_boxes,
                    "n_leaves": self._n_leaves,
                    "max_level": self._max_level,
                    "ncrit": self._ncrit,
                    "n_low_levels": 0,
                    "n_high_levels": 0,
                    "crossover_level": None,
                    "backend": self._backend,
                    "num_threads": self._num_threads,
                    "level_orders": {},
                    "level_sig_sizes": {},
                    "peak_far_bytes": 0,
                },
            )

        if has_chg:
            chg_arr = np.asarray(charges, dtype=np.complex128).ravel()
            if chg_arr.size != self._n_src:
                raise ValueError(
                    f"charges length {chg_arr.size} != n_src {self._n_src}"
                )
            chg_ord = chg_arr[self._src_perm]
            cr = np.ascontiguousarray(chg_ord.real, dtype=np.float64)
            ci = np.ascontiguousarray(chg_ord.imag, dtype=np.float64)
        else:
            cr = ci = np.empty(1, dtype=np.float64)

        if has_dip and dip_norm is not None:
            pxr0, pxi0, pyr0, pyi0, pzr0, pzi0 = dip_norm
            pxr = np.ascontiguousarray(pxr0[self._src_perm], dtype=np.float64)
            pxi = np.ascontiguousarray(pxi0[self._src_perm], dtype=np.float64)
            pyr = np.ascontiguousarray(pyr0[self._src_perm], dtype=np.float64)
            pyi = np.ascontiguousarray(pyi0[self._src_perm], dtype=np.float64)
            pzr = np.ascontiguousarray(pzr0[self._src_perm], dtype=np.float64)
            pzi = np.ascontiguousarray(pzi0[self._src_perm], dtype=np.float64)
        else:
            pxr = pxi = pyr = pyi = pzr = pzi = np.empty(1, dtype=np.float64)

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
        gz_r = (
            np.zeros(n_tgt, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gz_i = (
            np.zeros(n_tgt, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )

        lib = self._lib
        nt = self._num_threads
        kr, ki = self._k.real, self._k.imag

        # ---- 1. Near-Field List 1 P2P ----
        t_near0 = time.perf_counter()
        if self._l1_src_boxes.size > 0:
            if lib is not None:
                lib.eval_p2p_list1_3d_c(
                    self._l1_tgt_leaves.size,
                    _ptr_i32(self._l1_tgt_leaves),
                    _ptr_i32(self._l1_ptr),
                    _ptr_i32(self._l1_src_boxes),
                    _ptr_i32(self._src_start),
                    _ptr_i32(self._src_end),
                    _ptr_i32(self._tgt_start),
                    _ptr_i32(self._tgt_end),
                    _ptr_f64(self._sx_ord),
                    _ptr_f64(self._sy_ord),
                    _ptr_f64(self._sz_ord),
                    _ptr_f64(self._tx_ord),
                    _ptr_f64(self._ty_ord),
                    _ptr_f64(self._tz_ord),
                    1 if has_chg else 0,
                    _ptr_f64(cr),
                    _ptr_f64(ci),
                    1 if has_dip else 0,
                    _ptr_f64(pxr),
                    _ptr_f64(pxi),
                    _ptr_f64(pyr),
                    _ptr_f64(pyi),
                    _ptr_f64(pzr),
                    _ptr_f64(pzi),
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
                    _ptr_f64(gz_r),
                    _ptr_f64(gz_i),
                )
            else:
                pot_c = np.zeros(n_tgt, dtype=np.complex128)
                gx_c = np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                gy_c = np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                gz_c = np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                self._p2p_list1_numpy(
                    has_chg,
                    cr,
                    ci,
                    has_dip,
                    pxr,
                    pxi,
                    pyr,
                    pyi,
                    pzr,
                    pzi,
                    pg,
                    pot_c,
                    gx_c,
                    gy_c,
                    gz_c,
                )
                pot_r += pot_c.real
                pot_i += pot_c.imag
                if (
                    pg == 2
                    and gx_c is not None
                    and gy_c is not None
                    and gz_c is not None
                ):
                    gx_r += gx_c.real
                    gx_i += gx_c.imag
                    gy_r += gy_c.real
                    gy_i += gy_c.imag
                    gz_r += gz_c.real
                    gz_i += gz_c.imag
        near_s = time.perf_counter() - t_near0

        # ---- 2. Streaming Level-by-Level Far-Field ----
        p2m_s = upward_s = m2l_s = downward_s = l2p_s = list3_s = list4_s = 0.0
        live_far_bytes = 0
        peak_far_bytes = 0

        def _track_add(nbytes: int) -> None:
            nonlocal live_far_bytes, peak_far_bytes
            live_far_bytes += nbytes
            peak_far_bytes = max(peak_far_bytes, live_far_bytes)

        def _track_sub(nbytes: int) -> None:
            nonlocal live_far_bytes
            live_far_bytes = max(0, live_far_bytes - nbytes)

        t_far0 = time.perf_counter()
        if self._max_level >= 2:
            l_bufs_r: dict[int, np.ndarray] = {}
            l_bufs_i: dict[int, np.ndarray] = {}
            l_bufs_c: dict[int, np.ndarray] = {}
            prev_mr: np.ndarray | None = None
            prev_mi: np.ndarray | None = None
            prev_mc: np.ndarray | None = None
            prev_bytes = 0

            # (A) Streaming Upward Pass:
            # P2M -> M2M(child->ell) -> free child -> List 3 -> List 2 M2L.
            for ell in range(self._max_level, 1, -1):
                op = self._level_ops[ell]
                n_lvl = self._level_boxes[ell].size
                width = (
                    op.grid.n_dir
                    if (op.is_high and op.grid is not None)
                    else ((op.p + 1) * (op.p + 1))
                )
                m_bytes = n_lvl * width * 16

                if lib is not None:
                    mr = np.zeros((n_lvl, width), dtype=np.float64)
                    mi = np.zeros((n_lvl, width), dtype=np.float64)
                    mc_arr: np.ndarray | None = None
                else:
                    mr = mi = np.empty(0, dtype=np.float64)
                    mc_arr = np.zeros((n_lvl, width), dtype=np.complex128)
                _track_add(m_bytes)

                # (i) P2M for source leaves at level ell
                tp0 = time.perf_counter()
                sl_ids, sl_locs = self._level_src_leaves[ell]
                if sl_ids.size > 0:
                    if lib is not None:
                        if not op.is_high:
                            rc = lib.eval_p2m_low_3d_c(
                                sl_ids.size,
                                _ptr_i32(sl_ids),
                                _ptr_i32(sl_locs),
                                _ptr_i32(self._src_start),
                                _ptr_i32(self._src_end),
                                _ptr_f64(self._cx),
                                _ptr_f64(self._cy),
                                _ptr_f64(self._cz),
                                _ptr_f64(self._sx_ord),
                                _ptr_f64(self._sy_ord),
                                _ptr_f64(self._sz_ord),
                                1 if has_chg else 0,
                                _ptr_f64(cr),
                                _ptr_f64(ci),
                                1 if has_dip else 0,
                                _ptr_f64(pxr),
                                _ptr_f64(pxi),
                                _ptr_f64(pyr),
                                _ptr_f64(pyi),
                                _ptr_f64(pzr),
                                _ptr_f64(pzi),
                                kr,
                                ki,
                                op.p,
                                op.rscale,
                                nt,
                                _ptr_f64(mr),
                                _ptr_f64(mi),
                            )
                            if rc != 0:
                                raise MemoryError("C99 low-freq P2M failed")
                        else:
                            assert op.grid is not None
                            lib.eval_p2m_high_3d_c(
                                sl_ids.size,
                                _ptr_i32(sl_ids),
                                _ptr_i32(sl_locs),
                                _ptr_i32(self._src_start),
                                _ptr_i32(self._src_end),
                                _ptr_f64(self._cx),
                                _ptr_f64(self._cy),
                                _ptr_f64(self._cz),
                                _ptr_f64(self._sx_ord),
                                _ptr_f64(self._sy_ord),
                                _ptr_f64(self._sz_ord),
                                1 if has_chg else 0,
                                _ptr_f64(cr),
                                _ptr_f64(ci),
                                1 if has_dip else 0,
                                _ptr_f64(pxr),
                                _ptr_f64(pxi),
                                _ptr_f64(pyr),
                                _ptr_f64(pyi),
                                _ptr_f64(pzr),
                                _ptr_f64(pzi),
                                kr,
                                ki,
                                op.grid.n_dir,
                                _ptr_f64(op.grid.dir_x),
                                _ptr_f64(op.grid.dir_y),
                                _ptr_f64(op.grid.dir_z),
                                nt,
                                _ptr_f64(mr),
                                _ptr_f64(mi),
                            )
                    else:
                        assert mc_arr is not None
                        self._p2m_level_numpy(
                            ell,
                            op,
                            has_chg,
                            cr,
                            ci,
                            has_dip,
                            pxr,
                            pxi,
                            pyr,
                            pyi,
                            pzr,
                            pzi,
                            mc_arr,
                        )
                p2m_s += time.perf_counter() - tp0

                # (ii) Upward M2M from child level ell+1 -> ell, then free child M.
                if ell < self._max_level:
                    tu0 = time.perf_counter()
                    op_c = self._level_ops[ell + 1]
                    pc_loc = self._parent_children_loc[ell]
                    if lib is not None:
                        assert prev_mr is not None and prev_mi is not None
                        if not op.is_high and not op_c.is_high:
                            assert (
                                op.coax_m2m_r is not None
                                and op.coax_m2m_i is not None
                            )
                            rc = lib.eval_m2m_low_3d_c(
                                n_lvl,
                                _ptr_i32(pc_loc),
                                op.p,
                                op_c.p,
                                self._max_low_p + 1,
                                _ptr_f64(self._d_pos),
                                _ptr_f64(self._d_neg),
                                _ptr_i32(self._d_off),
                                _ptr_f64(self._c_phi_tab),
                                _ptr_f64(self._s_phi_tab),
                                _ptr_f64(op.coax_m2m_r),
                                _ptr_f64(op.coax_m2m_i),
                                _ptr_f64(prev_mr),
                                _ptr_f64(prev_mi),
                                _ptr_f64(mr),
                                _ptr_f64(mi),
                                nt,
                            )
                        elif op.is_high and op_c.is_high:
                            assert (
                                op.grid is not None
                                and op_c.grid is not None
                                and op.i_even is not None
                                and op.i_odd is not None
                                and op.sh_up_r is not None
                                and op.sh_up_i is not None
                            )
                            rc = lib.eval_m2m_high_3d_c(
                                n_lvl,
                                _ptr_i32(pc_loc),
                                op_c.grid.L,
                                op_c.grid.n_th,
                                op_c.grid.n_ph,
                                op.grid.n_th,
                                op.grid.n_ph,
                                _ptr_f64(op.i_even),
                                _ptr_f64(op.i_odd),
                                _ptr_f64(op.sh_up_r),
                                _ptr_f64(op.sh_up_i),
                                _ptr_f64(prev_mr),
                                _ptr_f64(prev_mi),
                                _ptr_f64(mr),
                                _ptr_f64(mi),
                                nt,
                            )
                        else:
                            assert (
                                op.grid is not None
                                and op.bridge_b_r is not None
                                and op.bridge_b_i is not None
                                and op.sh_up_r is not None
                                and op.sh_up_i is not None
                            )
                            rc = lib.eval_low_to_high_m2m_3d_c(
                                n_lvl,
                                _ptr_i32(pc_loc),
                                op_c.p,
                                op.grid.n_th,
                                op.grid.n_ph,
                                _ptr_f64(op.bridge_b_r),
                                _ptr_f64(op.bridge_b_i),
                                _ptr_f64(op.sh_up_r),
                                _ptr_f64(op.sh_up_i),
                                _ptr_f64(prev_mr),
                                _ptr_f64(prev_mi),
                                _ptr_f64(mr),
                                _ptr_f64(mi),
                                nt,
                            )
                        if rc != 0:
                            raise MemoryError("C99 upward M2M failed")
                    else:
                        assert prev_mc is not None and mc_arr is not None
                        self._m2m_numpy(ell, op, op_c, prev_mc, mc_arr)
                    upward_s += time.perf_counter() - tu0
                    prev_mr = prev_mi = prev_mc = None
                    _track_sub(prev_bytes)
                    prev_bytes = 0

                # (iii) List 3 M2P from level ell source boxes
                if ell in self._l3_by_level:
                    tl3 = time.perf_counter()
                    if lib is not None:
                        t_leaves, l3_ptr, s_boxes, s_locs = self._l3_by_level[ell]
                        if not op.is_high:
                            rc = lib.eval_list3_low_3d_c(
                                t_leaves.size,
                                _ptr_i32(t_leaves),
                                _ptr_i32(l3_ptr),
                                _ptr_i32(s_boxes),
                                _ptr_i32(s_locs),
                                _ptr_i32(self._tgt_start),
                                _ptr_i32(self._tgt_end),
                                _ptr_f64(self._cx),
                                _ptr_f64(self._cy),
                                _ptr_f64(self._cz),
                                _ptr_f64(self._tx_ord),
                                _ptr_f64(self._ty_ord),
                                _ptr_f64(self._tz_ord),
                                kr,
                                ki,
                                op.p,
                                op.rscale,
                                pg,
                                nt,
                                _ptr_f64(mr),
                                _ptr_f64(mi),
                                _ptr_f64(pot_r),
                                _ptr_f64(pot_i),
                                _ptr_f64(gx_r),
                                _ptr_f64(gx_i),
                                _ptr_f64(gy_r),
                                _ptr_f64(gy_i),
                                _ptr_f64(gz_r),
                                _ptr_f64(gz_i),
                            )
                        else:
                            assert op.grid is not None
                            rc = lib.eval_list3_high_3d_c(
                                t_leaves.size,
                                _ptr_i32(t_leaves),
                                _ptr_i32(l3_ptr),
                                _ptr_i32(s_boxes),
                                _ptr_i32(s_locs),
                                _ptr_i32(self._src_start),
                                _ptr_i32(self._src_end),
                                _ptr_i32(self._tgt_start),
                                _ptr_i32(self._tgt_end),
                                _ptr_f64(self._cx),
                                _ptr_f64(self._cy),
                                _ptr_f64(self._cz),
                                _ptr_f64(self._sx_ord),
                                _ptr_f64(self._sy_ord),
                                _ptr_f64(self._sz_ord),
                                _ptr_f64(self._tx_ord),
                                _ptr_f64(self._ty_ord),
                                _ptr_f64(self._tz_ord),
                                1 if has_chg else 0,
                                _ptr_f64(cr),
                                _ptr_f64(ci),
                                1 if has_dip else 0,
                                _ptr_f64(pxr),
                                _ptr_f64(pxi),
                                _ptr_f64(pyr),
                                _ptr_f64(pyi),
                                _ptr_f64(pzr),
                                _ptr_f64(pzi),
                                kr,
                                ki,
                                op.l_eff_list34,
                                op.grid.n_dir,
                                _ptr_f64(op.grid.dir_x),
                                _ptr_f64(op.grid.dir_y),
                                _ptr_f64(op.grid.dir_z),
                                _ptr_f64(op.grid.weights),
                                pg,
                                nt,
                                _ptr_f64(mr),
                                _ptr_f64(mi),
                                _ptr_f64(pot_r),
                                _ptr_f64(pot_i),
                                _ptr_f64(gx_r),
                                _ptr_f64(gx_i),
                                _ptr_f64(gy_r),
                                _ptr_f64(gy_i),
                                _ptr_f64(gz_r),
                                _ptr_f64(gz_i),
                            )
                        if rc != 0:
                            raise MemoryError("C99 List 3 M2P failed")
                    else:
                        assert mc_arr is not None
                        pot_c = np.zeros(n_tgt, dtype=np.complex128)
                        gx_c = (
                            np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                        )
                        gy_c = (
                            np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                        )
                        gz_c = (
                            np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                        )
                        self._list3_level_numpy(
                            ell,
                            op,
                            mc_arr,
                            has_chg,
                            cr,
                            ci,
                            has_dip,
                            pxr,
                            pxi,
                            pyr,
                            pyi,
                            pzr,
                            pzi,
                            pg,
                            pot_c,
                            gx_c,
                            gy_c,
                            gz_c,
                        )
                        pot_r += pot_c.real
                        pot_i += pot_c.imag
                        if (
                            pg == 2
                            and gx_c is not None
                            and gy_c is not None
                            and gz_c is not None
                        ):
                            gx_r += gx_c.real
                            gx_i += gx_c.imag
                            gy_r += gy_c.real
                            gy_i += gy_c.imag
                            gz_r += gz_c.real
                            gz_i += gz_c.imag
                    list3_s += time.perf_counter() - tl3

                # (iv) Allocate L[ell] and execute List 2 M2L immediately
                tm0 = time.perf_counter()
                if lib is not None:
                    lr = np.zeros((n_lvl, width), dtype=np.float64)
                    li = np.zeros((n_lvl, width), dtype=np.float64)
                    l_bufs_r[ell] = lr
                    l_bufs_i[ell] = li
                else:
                    lc_arr = np.zeros((n_lvl, width), dtype=np.complex128)
                    l_bufs_c[ell] = lc_arr
                _track_add(m_bytes)

                if not op.is_high and op.m2l_cones is not None:
                    if lib is not None:
                        null_d = ctypes.cast(0, ctypes.POINTER(ctypes.c_double))
                        null_i = ctypes.cast(0, ctypes.POINTER(ctypes.c_int32))
                        axis_calls = [
                            (
                                op.pw_z,
                                0,
                                null_d,
                                null_d,
                                null_i,
                                op.m2l_cones["+z"],
                                op.m2l_cones["-z"],
                            ),
                            (
                                op.pw_y,
                                1,
                                _ptr_f64(self._rot_y_r),
                                _ptr_f64(self._rot_y_i),
                                _ptr_i32(self._rot_off),
                                op.m2l_cones["+y"],
                                op.m2l_cones["-y"],
                            ),
                            (
                                op.pw_x,
                                1,
                                _ptr_f64(self._rot_x_r),
                                _ptr_f64(self._rot_x_i),
                                _ptr_i32(self._rot_off),
                                op.m2l_cones["+x"],
                                op.m2l_cones["-x"],
                            ),
                        ]
                        for (
                            plan,
                            use_r,
                            rr_p,
                            ri_p,
                            ro_p,
                            pos_c,
                            neg_c,
                        ) in axis_calls:
                            if plan is None:
                                continue
                            if pos_c[1].size == 0 and neg_c[1].size == 0:
                                continue
                            pw_bytes = 2 * n_lvl * plan.n_dir * 16
                            _track_add(pw_bytes)
                            rc = lib.eval_m2l_pw_axis_3d_c(
                                n_lvl,
                                op.p,
                                use_r,
                                rr_p,
                                ri_p,
                                ro_p,
                                plan.n_rad,
                                plan.n_dir,
                                _ptr_i32(plan.ring_off),
                                _ptr_i32(plan.ring_m),
                                _ptr_f64(plan.cos_phi),
                                _ptr_f64(plan.sin_phi),
                                _ptr_f64(plan.qm2e_r),
                                _ptr_f64(plan.qm2e_i),
                                _ptr_f64(plan.qe2l_r),
                                _ptr_f64(plan.qe2l_i),
                                _ptr_f64(plan.t_uv_r),
                                _ptr_f64(plan.t_uv_i),
                                _ptr_f64(plan.t_w_r),
                                _ptr_f64(plan.t_w_i),
                                _ptr_i32(pos_c[0]),
                                _ptr_i32(pos_c[1]),
                                _ptr_i32(pos_c[2]),
                                _ptr_i32(pos_c[3]),
                                _ptr_i32(neg_c[0]),
                                _ptr_i32(neg_c[1]),
                                _ptr_i32(neg_c[2]),
                                _ptr_i32(neg_c[3]),
                                _ptr_f64(mr),
                                _ptr_f64(mi),
                                _ptr_f64(lr),
                                _ptr_f64(li),
                                nt,
                            )
                            _track_sub(pw_bytes)
                            if rc != 0:
                                raise MemoryError("C99 plane-wave M2L failed")
                    else:
                        assert mc_arr is not None
                        self._m2l_pw_level_numpy(op, mc_arr, l_bufs_c[ell])
                elif (
                    op.is_high
                    and op.rokhlin_cousins is not None
                    and op.grid is not None
                ):
                    if lib is not None:
                        c_rad, c_dx, c_dy, c_dz, c_ptr, p_src, p_tgt = (
                            op.rokhlin_cousins
                        )
                        rc = lib.eval_m2l_rokhlin_3d_c(
                            c_rad.size,
                            _ptr_i32(c_rad),
                            _ptr_f64(c_dx),
                            _ptr_f64(c_dy),
                            _ptr_f64(c_dz),
                            _ptr_i32(c_ptr),
                            _ptr_i32(p_src),
                            _ptr_i32(p_tgt),
                            op.grid.L,
                            op.grid.n_dir,
                            _ptr_f64(op.grid.dir_x),
                            _ptr_f64(op.grid.dir_y),
                            _ptr_f64(op.grid.dir_z),
                            _ptr_f64(op.grid.c_rev_r),
                            _ptr_f64(op.grid.c_rev_i),
                            _ptr_f64(op.grid.a_rev),
                            _ptr_f64(op.grid.b_rev),
                            _ptr_f64(mr),
                            _ptr_f64(mi),
                            _ptr_f64(lr),
                            _ptr_f64(li),
                            nt,
                        )
                        if rc != 0:
                            raise MemoryError("C99 Rokhlin M2L failed")
                    else:
                        assert mc_arr is not None
                        self._m2l_rokhlin_level_numpy(op, mc_arr, l_bufs_c[ell])
                m2l_s += time.perf_counter() - tm0

                # Retain M[ell] only for parent M2M (or free at ell == 2).
                if ell > 2:
                    prev_mr, prev_mi, prev_mc, prev_bytes = mr, mi, mc_arr, m_bytes
                else:
                    _track_sub(m_bytes)

            # (B) Streaming Downward Pass: List 4 -> L2P -> L2L -> free L[ell].
            for ell in range(2, self._max_level + 1):
                op = self._level_ops[ell]
                n_lvl = self._level_boxes[ell].size
                width = (
                    op.grid.n_dir
                    if (op.is_high and op.grid is not None)
                    else ((op.p + 1) * (op.p + 1))
                )
                l_bytes = n_lvl * width * 16

                # (i) List 4 P2L into level ell
                if ell in self._l4_by_level:
                    tl4 = time.perf_counter()
                    if lib is not None:
                        t_boxes, t_locs, l4_ptr, s_boxes = self._l4_by_level[ell]
                        lr, li = l_bufs_r[ell], l_bufs_i[ell]
                        if not op.is_high:
                            rc = lib.eval_list4_low_3d_c(
                                t_boxes.size,
                                _ptr_i32(t_boxes),
                                _ptr_i32(t_locs),
                                _ptr_i32(l4_ptr),
                                _ptr_i32(s_boxes),
                                _ptr_i32(self._src_start),
                                _ptr_i32(self._src_end),
                                _ptr_f64(self._cx),
                                _ptr_f64(self._cy),
                                _ptr_f64(self._cz),
                                _ptr_f64(self._sx_ord),
                                _ptr_f64(self._sy_ord),
                                _ptr_f64(self._sz_ord),
                                1 if has_chg else 0,
                                _ptr_f64(cr),
                                _ptr_f64(ci),
                                1 if has_dip else 0,
                                _ptr_f64(pxr),
                                _ptr_f64(pxi),
                                _ptr_f64(pyr),
                                _ptr_f64(pyi),
                                _ptr_f64(pzr),
                                _ptr_f64(pzi),
                                kr,
                                ki,
                                op.p,
                                op.rscale,
                                nt,
                                _ptr_f64(lr),
                                _ptr_f64(li),
                            )
                        else:
                            assert op.grid is not None
                            rc = lib.eval_list4_high_3d_c(
                                t_boxes.size,
                                _ptr_i32(t_boxes),
                                _ptr_i32(t_locs),
                                _ptr_i32(l4_ptr),
                                _ptr_i32(s_boxes),
                                _ptr_i32(self._src_start),
                                _ptr_i32(self._src_end),
                                _ptr_i32(self._tgt_start),
                                _ptr_i32(self._tgt_end),
                                _ptr_f64(self._cx),
                                _ptr_f64(self._cy),
                                _ptr_f64(self._cz),
                                _ptr_f64(self._sx_ord),
                                _ptr_f64(self._sy_ord),
                                _ptr_f64(self._sz_ord),
                                _ptr_f64(self._tx_ord),
                                _ptr_f64(self._ty_ord),
                                _ptr_f64(self._tz_ord),
                                1 if has_chg else 0,
                                _ptr_f64(cr),
                                _ptr_f64(ci),
                                1 if has_dip else 0,
                                _ptr_f64(pxr),
                                _ptr_f64(pxi),
                                _ptr_f64(pyr),
                                _ptr_f64(pyi),
                                _ptr_f64(pzr),
                                _ptr_f64(pzi),
                                kr,
                                ki,
                                op.l_eff_list34,
                                op.grid.n_dir,
                                _ptr_f64(op.grid.dir_x),
                                _ptr_f64(op.grid.dir_y),
                                _ptr_f64(op.grid.dir_z),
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
                                _ptr_f64(gz_r),
                                _ptr_f64(gz_i),
                            )
                        if rc != 0:
                            raise MemoryError("C99 List 4 P2L failed")
                    else:
                        pot_c = np.zeros(n_tgt, dtype=np.complex128)
                        gx_c = (
                            np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                        )
                        gy_c = (
                            np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                        )
                        gz_c = (
                            np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                        )
                        self._list4_level_numpy(
                            ell,
                            op,
                            l_bufs_c[ell],
                            has_chg,
                            cr,
                            ci,
                            has_dip,
                            pxr,
                            pxi,
                            pyr,
                            pyi,
                            pzr,
                            pzi,
                            pg,
                            pot_c,
                            gx_c,
                            gy_c,
                            gz_c,
                        )
                        pot_r += pot_c.real
                        pot_i += pot_c.imag
                        if (
                            pg == 2
                            and gx_c is not None
                            and gy_c is not None
                            and gz_c is not None
                        ):
                            gx_r += gx_c.real
                            gx_i += gx_c.imag
                            gy_r += gy_c.real
                            gy_i += gy_c.imag
                            gz_r += gz_c.real
                            gz_i += gz_c.imag
                    list4_s += time.perf_counter() - tl4

                # (ii) L2P for target leaves at level ell
                tl_ids, tl_locs = self._level_tgt_leaves[ell]
                if tl_ids.size > 0:
                    tlp = time.perf_counter()
                    if lib is not None:
                        lr, li = l_bufs_r[ell], l_bufs_i[ell]
                        if not op.is_high:
                            rc = lib.eval_l2p_low_3d_c(
                                tl_ids.size,
                                _ptr_i32(tl_ids),
                                _ptr_i32(tl_locs),
                                _ptr_i32(self._tgt_start),
                                _ptr_i32(self._tgt_end),
                                _ptr_f64(self._cx),
                                _ptr_f64(self._cy),
                                _ptr_f64(self._cz),
                                _ptr_f64(self._tx_ord),
                                _ptr_f64(self._ty_ord),
                                _ptr_f64(self._tz_ord),
                                kr,
                                ki,
                                op.p,
                                op.rscale,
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
                                _ptr_f64(gz_r),
                                _ptr_f64(gz_i),
                            )
                            if rc != 0:
                                raise MemoryError("C99 low-freq L2P failed")
                        else:
                            assert op.grid is not None
                            lib.eval_l2p_high_3d_c(
                                tl_ids.size,
                                _ptr_i32(tl_ids),
                                _ptr_i32(tl_locs),
                                _ptr_i32(self._tgt_start),
                                _ptr_i32(self._tgt_end),
                                _ptr_f64(self._cx),
                                _ptr_f64(self._cy),
                                _ptr_f64(self._cz),
                                _ptr_f64(self._tx_ord),
                                _ptr_f64(self._ty_ord),
                                _ptr_f64(self._tz_ord),
                                kr,
                                ki,
                                op.grid.n_dir,
                                _ptr_f64(op.grid.dir_x),
                                _ptr_f64(op.grid.dir_y),
                                _ptr_f64(op.grid.dir_z),
                                _ptr_f64(op.grid.weights),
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
                                _ptr_f64(gz_r),
                                _ptr_f64(gz_i),
                            )
                    else:
                        pot_c = np.zeros(n_tgt, dtype=np.complex128)
                        gx_c = (
                            np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                        )
                        gy_c = (
                            np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                        )
                        gz_c = (
                            np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                        )
                        self._l2p_level_numpy(
                            ell, op, l_bufs_c[ell], pg, pot_c, gx_c, gy_c, gz_c
                        )
                        pot_r += pot_c.real
                        pot_i += pot_c.imag
                        if (
                            pg == 2
                            and gx_c is not None
                            and gy_c is not None
                            and gz_c is not None
                        ):
                            gx_r += gx_c.real
                            gx_i += gx_c.imag
                            gy_r += gy_c.real
                            gy_i += gy_c.imag
                            gz_r += gz_c.real
                            gz_i += gz_c.imag
                    l2p_s += time.perf_counter() - tlp

                # (iii) Downward L2L to level ell+1
                if ell < self._max_level:
                    td0 = time.perf_counter()
                    op_c = self._level_ops[ell + 1]
                    par_loc, oct_c = self._child_parent_loc[ell + 1]
                    if lib is not None:
                        lr, li = l_bufs_r[ell], l_bufs_i[ell]
                        lcr, lci = l_bufs_r[ell + 1], l_bufs_i[ell + 1]
                        if not op.is_high and not op_c.is_high:
                            assert (
                                op.coax_l2l_r is not None
                                and op.coax_l2l_i is not None
                            )
                            rc = lib.eval_l2l_low_3d_c(
                                par_loc.size,
                                _ptr_i32(par_loc),
                                _ptr_i32(oct_c),
                                op.p,
                                op_c.p,
                                self._max_low_p + 1,
                                _ptr_f64(self._d_pos),
                                _ptr_f64(self._d_neg),
                                _ptr_i32(self._d_off),
                                _ptr_f64(self._c_phi_tab),
                                _ptr_f64(self._s_phi_tab),
                                _ptr_f64(op.coax_l2l_r),
                                _ptr_f64(op.coax_l2l_i),
                                _ptr_f64(lr),
                                _ptr_f64(li),
                                _ptr_f64(lcr),
                                _ptr_f64(lci),
                                nt,
                            )
                        elif op.is_high and op_c.is_high:
                            assert (
                                op.grid is not None
                                and op_c.grid is not None
                                and op.an_even is not None
                                and op.an_odd is not None
                                and op.sh_dn_r is not None
                                and op.sh_dn_i is not None
                            )
                            rc = lib.eval_l2l_high_3d_c(
                                par_loc.size,
                                _ptr_i32(par_loc),
                                _ptr_i32(oct_c),
                                op_c.grid.L,
                                op_c.grid.n_th,
                                op_c.grid.n_ph,
                                op.grid.n_th,
                                op.grid.n_ph,
                                _ptr_f64(op.an_even),
                                _ptr_f64(op.an_odd),
                                _ptr_f64(op.sh_dn_r),
                                _ptr_f64(op.sh_dn_i),
                                _ptr_f64(lr),
                                _ptr_f64(li),
                                _ptr_f64(lcr),
                                _ptr_f64(lci),
                                nt,
                            )
                        else:
                            assert (
                                op.grid is not None
                                and op.bridge_a_r is not None
                                and op.bridge_a_i is not None
                                and op.sh_dn_r is not None
                                and op.sh_dn_i is not None
                            )
                            rc = lib.eval_high_to_low_l2l_3d_c(
                                par_loc.size,
                                _ptr_i32(par_loc),
                                _ptr_i32(oct_c),
                                op_c.p,
                                op.grid.n_th,
                                op.grid.n_ph,
                                _ptr_f64(op.bridge_a_r),
                                _ptr_f64(op.bridge_a_i),
                                _ptr_f64(op.sh_dn_r),
                                _ptr_f64(op.sh_dn_i),
                                _ptr_f64(lr),
                                _ptr_f64(li),
                                _ptr_f64(lcr),
                                _ptr_f64(lci),
                                nt,
                            )
                        if rc != 0:
                            raise MemoryError("C99 downward L2L failed")
                    else:
                        self._l2l_numpy(
                            ell, op, op_c, l_bufs_c[ell], l_bufs_c[ell + 1]
                        )
                    downward_s += time.perf_counter() - td0

                # Free L[ell] immediately
                if lib is not None:
                    del l_bufs_r[ell], l_bufs_i[ell]
                else:
                    del l_bufs_c[ell]
                _track_sub(l_bytes)

        far_s = time.perf_counter() - t_far0

        # ---- 3. Normalization & Scatter Back to Original Target Order ----
        pot_out = np.empty(n_tgt, dtype=np.complex128)
        pot_out[self._tgt_perm] = (pot_r + 1j * pot_i) * self._alpha

        grad_out: np.ndarray | None = None
        if pg == 2:
            grad_out = np.empty((3, n_tgt), dtype=np.complex128)
            grad_out[0, self._tgt_perm] = (gx_r + 1j * gx_i) * self._alpha
            grad_out[1, self._tgt_perm] = (gy_r + 1j * gy_i) * self._alpha
            grad_out[2, self._tgt_perm] = (gz_r + 1j * gz_i) * self._alpha

        eval_s = time.perf_counter() - t_eval0
        low_lvls = [ell for ell, op in self._level_ops.items() if not op.is_high]
        high_lvls = [ell for ell, op in self._level_ops.items() if op.is_high]
        crossover_lvl = max(high_lvls) if high_lvls else None

        return WidebandHelmholtz3DResult(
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
                "level_orders": {
                    ell: (
                        op.grid.L if (op.is_high and op.grid is not None) else op.p
                    )
                    for ell, op in self._level_ops.items()
                },
                "level_sig_sizes": {
                    ell: op.grid.n_dir
                    for ell, op in self._level_ops.items()
                    if op.is_high and op.grid is not None
                },
                "peak_far_bytes": peak_far_bytes,
            },
        )


# ---------------------------------------------------------------------------
# 7. Convenience Top-Level FMM & Compiled C99+OpenMP Direct Reference
# ---------------------------------------------------------------------------


def wideband_helmholtz_3d_fmm(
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
    max_level: int = 20,
    normalization: Helmholtz3DNormalization = "green",
    crossover_kh: float | None = None,
    use_native_c: bool = True,
    num_threads: int | None = None,
    points_layout: PointsLayout3D = "auto",
) -> WidebandHelmholtz3DResult:
    """One-shot 3D wideband Helmholtz FMM evaluation.

    Constructs a :class:`WidebandHelmholtz3DFMM` instance and immediately
    evaluates the requested charge/dipole potential (and optional gradient).

    Parameters
    ----------
    sources:
        3D source coordinates of shape ``(3, n_src)`` or ``(n_src, 3)``.
    charges:
        Optional complex charge strengths of shape ``(n_src,)``.
    targets:
        Optional 3D target coordinates. When ``None``, evaluates at
        ``sources`` excluding self-interactions.
    dipstr:
        Optional complex dipole strengths of shape ``(n_src,)``.
    dipvec:
        Optional real 3D dipole orientation vectors.
    dipoles:
        Optional complex 3D dipole vectors ``dipstr * dipvec``.
    k:
        Helmholtz wavenumber (real positive or complex with ``Im(k) >= 0``).
    tol:
        Target relative accuracy tolerance.
    pg:
        Output flag (``1`` potential only, ``2`` potential and gradient).
    ncrit:
        Optional maximum leaf point capacity.
    max_level:
        Maximum octree depth.
    normalization:
        ``"green"`` (:math:`e^{ikr}/(4\\pi r)`) or ``"raw"``
        (:math:`e^{ikr}/r`).
    crossover_kh:
        Optional manual low-to-high frequency crossover threshold.
    use_native_c:
        Use the compiled C99+OpenMP backend when available.
    num_threads:
        Optional OpenMP thread count.
    points_layout:
        Coordinate array layout selector (``"auto"``, ``"3xN"``, ``"Nx3"``).

    Returns
    -------
    WidebandHelmholtz3DResult
        Evaluated potentials, optional gradients, timings, and diagnostics.
    """
    cfg = WidebandHelmholtz3DConfig(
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
    solver = WidebandHelmholtz3DFMM(sources, targets=targets, config=cfg)
    return solver.evaluate(
        charges=charges,
        dipstr=dipstr,
        dipvec=dipvec,
        dipoles=dipoles,
        pg=pg,
    )


def direct_helmholtz_3d(
    sources: np.ndarray,
    charges: np.ndarray | None = None,
    *,
    targets: np.ndarray | None = None,
    dipstr: np.ndarray | None = None,
    dipvec: np.ndarray | None = None,
    dipoles: np.ndarray | None = None,
    k: complex = 1.0,
    pg: int = 1,
    normalization: Helmholtz3DNormalization = "green",
    use_native_c: bool = True,
    num_threads: int | None = None,
    points_layout: PointsLayout3D = "auto",
    target_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate the exact 3D Helmholtz direct sum via compiled C99+OpenMP or NumPy.

    Parameters
    ----------
    sources:
        3D source coordinates of shape ``(3, n_src)`` or ``(n_src, 3)``.
    charges:
        Optional complex charge strengths of shape ``(n_src,)``.
    targets:
        Optional 3D target coordinates. When ``None``, evaluates at
        ``sources`` excluding self-interactions.
    dipstr:
        Optional complex dipole strengths of shape ``(n_src,)``.
    dipvec:
        Optional real 3D dipole orientation vectors.
    dipoles:
        Optional complex 3D dipole vectors ``dipstr * dipvec``.
    k:
        Helmholtz wavenumber (real positive or complex with ``Im(k) >= 0``).
    pg:
        Output flag (``1`` potential only, ``2`` potential and gradient).
    normalization:
        ``"green"`` (:math:`e^{ikr}/(4\\pi r)`) or ``"raw"``
        (:math:`e^{ikr}/r`).
    use_native_c:
        Use the compiled C99+OpenMP direct summation kernel when available.
    num_threads:
        Optional OpenMP thread count.
    points_layout:
        Coordinate array layout selector (``"auto"``, ``"3xN"``, ``"Nx3"``).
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
    if kc.imag < 0.0:
        raise ValueError(f"Im(k) must be non-negative, got {kc.imag!r}")
    if normalization not in ("green", "raw"):
        raise ValueError(f"Unsupported normalization {normalization!r}")
    alpha = _INV_4PI if normalization == "green" else 1.0

    sx, sy, sz = _normalize_points_3d(sources, points_layout, "sources")
    n_src = int(sx.size)
    if targets is None:
        same_src_tgt = True
        tx_full, ty_full, tz_full = sx, sy, sz
        n_tgt_full = n_src
    else:
        same_src_tgt = False
        tx_full, ty_full, tz_full = _normalize_points_3d(
            targets, points_layout, "targets"
        )
        n_tgt_full = int(tx_full.size)

    if target_indices is not None:
        tidx = np.ascontiguousarray(
            np.asarray(target_indices, dtype=np.int32).ravel()
        )
        tx = np.ascontiguousarray(tx_full[tidx], dtype=np.float64)
        ty = np.ascontiguousarray(ty_full[tidx], dtype=np.float64)
        tz = np.ascontiguousarray(tz_full[tidx], dtype=np.float64)
        self_skip = tidx if same_src_tgt else None
    else:
        tx, ty, tz = tx_full, ty_full, tz_full
        self_skip = np.arange(n_tgt_full, dtype=np.int32) if same_src_tgt else None
    n_eval = int(tx.size)

    has_chg = charges is not None
    dip_norm = _normalize_dipoles_3d(n_src, dipstr, dipvec, dipoles, points_layout)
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
        pxr, pxi, pyr, pyi, pzr, pzi = dip_norm
    else:
        pxr = pxi = pyr = pyi = pzr = pzi = np.empty(1, dtype=np.float64)

    if n_eval == 0 or n_src == 0:
        return (
            np.zeros(n_eval, dtype=np.complex128),
            np.zeros((3, n_eval), dtype=np.complex128) if pg == 2 else None,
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
        gz_r = (
            np.zeros(n_eval, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gz_i = (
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
        lib.eval_direct_3d_c(
            n_src,
            _ptr_f64(sx),
            _ptr_f64(sy),
            _ptr_f64(sz),
            n_eval,
            _ptr_f64(tx),
            _ptr_f64(ty),
            _ptr_f64(tz),
            skip_ptr,
            1 if has_chg else 0,
            _ptr_f64(cr),
            _ptr_f64(ci),
            1 if has_dip else 0,
            _ptr_f64(pxr),
            _ptr_f64(pxi),
            _ptr_f64(pyr),
            _ptr_f64(pyi),
            _ptr_f64(pzr),
            _ptr_f64(pzi),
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
            _ptr_f64(gz_r),
            _ptr_f64(gz_i),
        )
        pot = (pot_r + 1j * pot_i) * alpha
        if pg == 2:
            grad = np.empty((3, n_eval), dtype=np.complex128)
            grad[0] = (gx_r + 1j * gx_i) * alpha
            grad[1] = (gy_r + 1j * gy_i) * alpha
            grad[2] = (gz_r + 1j * gz_i) * alpha
            return pot, grad
        return pot, None

    # Pure-NumPy chunked direct reference
    pot = np.zeros(n_eval, dtype=np.complex128)
    grad = np.zeros((3, n_eval), dtype=np.complex128) if pg == 2 else None
    px_c = (pxr + 1j * pxi) if has_dip else None
    py_c = (pyr + 1j * pyi) if has_dip else None
    pz_c = (pzr + 1j * pzi) if has_dip else None
    chunk = max(1, min(n_eval, 256))
    for s0 in range(0, n_eval, chunk):
        s1 = min(n_eval, s0 + chunk)
        dx = tx[s0:s1, None] - sx[None, :]
        dy = ty[s0:s1, None] - sy[None, :]
        dz = tz[s0:s1, None] - sz[None, :]
        r2 = dx * dx + dy * dy + dz * dz
        mask = r2 > 0.0
        if self_skip is not None:
            rows = np.arange(s1 - s0)
            cols = self_skip[s0:s1]
            valid_skip = (cols >= 0) & (cols < n_src)
            mask[rows[valid_skip], cols[valid_skip]] = False
        safe_r2 = np.where(mask, r2, 1.0)
        r = np.sqrt(safe_r2)
        inv_r = np.where(mask, 1.0 / r, 0.0)
        inv_r2 = np.where(mask, 1.0 / safe_r2, 0.0)
        ekr = np.where(mask, np.exp(1j * kc * r) * inv_r, 0.0)

        if has_chg and chg_arr is not None:
            pot[s0:s1] += ekr @ chg_arr
            if pg == 2 and grad is not None:
                fq = ekr * (1j * kc * r - 1.0) * inv_r2 * chg_arr[None, :]
                grad[0, s0:s1] += np.sum(fq * dx, axis=1)
                grad[1, s0:s1] += np.sum(fq * dy, axis=1)
                grad[2, s0:s1] += np.sum(fq * dz, axis=1)
        if has_dip and px_c is not None and py_c is not None and pz_c is not None:
            rdp = dx * px_c[None, :] + dy * py_c[None, :] + dz * pz_c[None, :]
            f = ekr * (1.0 - 1j * kc * r) * inv_r2
            pot[s0:s1] += np.sum(f * rdp, axis=1)
            if pg == 2 and grad is not None:
                fp = (
                    ekr
                    * ((kc * kc) * safe_r2 - 3.0 * (1.0 - 1j * kc * r))
                    * (inv_r2 * inv_r2)
                    * rdp
                )
                grad[0, s0:s1] += np.sum(f * px_c[None, :] + fp * dx, axis=1)
                grad[1, s0:s1] += np.sum(f * py_c[None, :] + fp * dy, axis=1)
                grad[2, s0:s1] += np.sum(f * pz_c[None, :] + fp * dz, axis=1)
    pot *= alpha
    if grad is not None:
        grad *= alpha
    return pot, grad


__all__ = [
    "Helmholtz3DNormalization",
    "PointsLayout3D",
    "WidebandHelmholtz3DConfig",
    "WidebandHelmholtz3DFMM",
    "WidebandHelmholtz3DResult",
    "direct_helmholtz_3d",
    "wideband_helmholtz_3d_c_available",
    "wideband_helmholtz_3d_fmm",
]
