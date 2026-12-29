# SPDX-License-Identifier: MIT
"""Verified AOT external C99 helpers for Fast BBQ non-polyhedral algorithms.

Compiles two focused, SHA-256 verified ``AOTExternalCModule`` bundles via
:func:`volumential._native.build_external_c_aot_library` (honest
``evidence="external-c-unverified"`` provenance in ``manifest.json``):

1. **Spherical-Harmonic / Bessel / Hankel & Octree Expansion Bundle**
   (``bbq_sh``): Miller spherical Bessel/Hankel recurrences, triangular solid
   harmonics, octree P2M / M2L-table-build / L2L / leaf-L2P, surface P2L, QBX,
   and ``O(p)`` addition-theorem helpers.
2. **Closest-Point & Polar/Sinh Singular Quadrature Bundle**
   (``bbq_quad``): active-set projected Gauss-Newton closest-point projection
   (with cancellation-free barycentric Lagrange differentiation), polar-sinh
   and touching-sinh singular quadrature, and block-parallel RRQR compression.

All polyhedral/affine runtime loops (dense CSR, UV low-rank, ball L2P, octree
M2L matrix-apply, smooth quadrature rows, and shared-ball mode reduction) live
in :mod:`volumential.fmm._bbq_kernels` and
:mod:`volumential.fmm._surface_bie_kernels` as multi-target Loopty
``@kernel`` definitions.
"""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Any

from volumential._native.builder import (
    _SHARED_LIB_SUFFIX,
    build_external_c_aot_library,
    default_aot_output_dir,
)
from volumential._runtime.native_compile import load_verified_aot_library


_BBQ_SH_EXT_C_SOURCE: str = r"""#include <math.h>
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

#define MAX_ORDER 32
#define MAX_MODES ((MAX_ORDER + 1) * (MAX_ORDER + 1))
#define MAX_Q 20
#define MAX_SINH 320

/* ---- Spherical Bessel / Modified Spherical Bessel (15-digit accurate) ---- */

static inline void spherical_in_all(int order, double z, double *out) {
    if (z < 1e-4) {
        double z2 = z * z;
        double df = 1.0;
        double zp = 1.0;
        for (int ell = 0; ell <= order; ++ell) {
            if (ell > 0) {
                df *= (double)(2 * ell + 1);
                zp *= z;
            }
            double t1 = z2 / (2.0 * (double)(2 * ell + 3));
            double t2 = t1 * z2 / (4.0 * (double)(2 * ell + 5));
            out[ell] = (zp / df) * (1.0 + t1 + t2);
        }
        return;
    }
    int extra = 28 + (int)(2.5 * z);
    if (extra > 220) extra = 220;
    int top = order + extra;
    double inv_z = 1.0 / z;
    double f_next = 0.0;
    double f_curr = 1.0;
    for (int ell = top; ell >= 0; --ell) {
        if (ell <= order) {
            out[ell] = f_curr;
        }
        if (ell == 0) break;
        double f_prev = f_next + (double)(2 * ell + 1) * inv_z * f_curr;
        if (fabs(f_prev) > 1e100) {
            double sc = 1e-100;
            f_prev *= sc;
            f_curr *= sc;
            int lim = (ell - 1 <= order) ? (ell - 1) : order;
            for (int k = ell; k <= order; ++k) {
                out[k] *= sc;
            }
            (void)lim;
        }
        f_next = f_curr;
        f_curr = f_prev;
    }
    double i0 = sinh(z) * inv_z;
    double scale = i0 / out[0];
    for (int ell = 0; ell <= order; ++ell) {
        out[ell] *= scale;
    }
}

static inline void spherical_kn_all(int order_plus1, double z, double *out) {
    double inv_z = 1.0 / z;
    double k0 = (0.5 * M_PI * inv_z) * exp(-z);
    out[0] = k0;
    if (order_plus1 >= 1) {
        out[1] = k0 * (1.0 + inv_z);
        for (int ell = 1; ell < order_plus1; ++ell) {
            out[ell + 1] = out[ell - 1] + (double)(2 * ell + 1) * inv_z * out[ell];
        }
    }
}

static inline void spherical_jn_all(int order_plus1, double z, double *out) {
    if (z < 1e-4) {
        double z2 = z * z;
        double df = 1.0;
        double zp = 1.0;
        for (int ell = 0; ell <= order_plus1; ++ell) {
            if (ell > 0) {
                df *= (double)(2 * ell + 1);
                zp *= z;
            }
            double t1 = -z2 / (2.0 * (double)(2 * ell + 3));
            double t2 = -t1 * z2 / (4.0 * (double)(2 * ell + 5));
            out[ell] = (zp / df) * (1.0 + t1 + t2);
        }
        return;
    }
    int extra = 28 + (int)(2.5 * z);
    if (extra > 240) extra = 240;
    int top = order_plus1 + extra;
    double inv_z = 1.0 / z;
    double f_next = 0.0;
    double f_curr = 1.0;
    for (int ell = top; ell >= 0; --ell) {
        if (ell <= order_plus1) {
            out[ell] = f_curr;
        }
        if (ell == 0) break;
        double f_prev = (double)(2 * ell + 1) * inv_z * f_curr - f_next;
        if (fabs(f_prev) > 1e100) {
            double sc = 1e-100;
            f_prev *= sc;
            f_curr *= sc;
            for (int k = ell; k <= order_plus1; ++k) {
                out[k] *= sc;
            }
        }
        f_next = f_curr;
        f_curr = f_prev;
    }
    double sz = sin(z);
    double cz = cos(z);
    double j0 = sz * inv_z;
    double j1 = (j0 - cz) * inv_z;
    double scale;
    if (order_plus1 >= 1 && fabs(j1) > fabs(j0)) {
        scale = j1 / out[1];
    } else {
        scale = j0 / out[0];
    }
    for (int ell = 0; ell <= order_plus1; ++ell) {
        out[ell] *= scale;
    }
}

static inline void spherical_yn_all(int order_plus1, double z, double *out) {
    double inv_z = 1.0 / z;
    double sz = sin(z);
    double cz = cos(z);
    out[0] = -cz * inv_z;
    if (order_plus1 >= 1) {
        out[1] = (-cz * inv_z - sz) * inv_z;
        for (int ell = 1; ell < order_plus1; ++ell) {
            out[ell + 1] = (double)(2 * ell + 1) * inv_z * out[ell] - out[ell - 1];
        }
    }
}

/* ---- Pole-free Cartesian regular solid harmonics and exact gradients ---- */

static double SH_FAC[MAX_ORDER + 2];
static double SH_F1[MAX_ORDER + 2];
static double SH_C1[MAX_ORDER + 2][MAX_ORDER + 2];
static double SH_C2[MAX_ORDER + 2][MAX_ORDER + 2];
static int SH_TABLES_READY = 0;

static void init_sh_tables(void) {
    if (SH_TABLES_READY) return;
    for (int m = 0; m <= MAX_ORDER; ++m) {
        SH_FAC[m] = (m > 0) ? sqrt((double)(2 * m + 1) / (2.0 * (double)m)) : 1.0;
        SH_F1[m] = sqrt((double)(2 * m + 3));
        for (int ell = m + 2; ell <= MAX_ORDER; ++ell) {
            double denom = (double)(ell * ell - m * m);
            SH_C1[ell][m] = sqrt((double)(4 * ell * ell - 1) / denom);
            SH_C2[ell][m] = sqrt(
                (double)(2 * ell + 1)
                * (double)((ell - 1) * (ell - 1) - m * m)
                / ((double)(2 * ell - 3) * denom)
            );
        }
    }
    SH_TABLES_READY = 1;
}

static inline void eval_solid_harm_pt(
    double dx,
    double dy,
    double dz,
    double inv_r,
    int order,
    double *val,
    double *gx,
    double *gy,
    double *gz,
    int need_grad
) {
    const double x = dx * inv_r;
    const double y = dy * inv_r;
    const double z = dz * inv_r;
    const double r2 = x * x + y * y + z * z;
    const double sqrt2 = 1.41421356237309504880;
    const double c0 = 0.28209479177387814347; /* 1 / sqrt(4 * pi) */

    double z_re = c0, z_im = 0.0;
    double dx_re = 0.0, dx_im = 0.0;
    double dy_re = 0.0, dy_im = 0.0;
    double dz_re = 0.0, dz_im = 0.0;

    for (int m = 0; m <= order; ++m) {
        if (m > 0) {
            double fac = SH_FAC[m];
            double oz_r = z_re, oz_i = z_im;
            z_re = fac * (x * oz_r - y * oz_i);
            z_im = fac * (x * oz_i + y * oz_r);
            if (need_grad) {
                double odx_r = dx_re, odx_i = dx_im;
                double pdy_r = dy_re, pdy_i = dy_im;
                double odz_r = dz_re, odz_i = dz_im;
                dx_re = fac * (oz_r + x * odx_r - y * odx_i);
                dx_im = fac * (oz_i + x * odx_i + y * odx_r);
                dy_re = fac * (-oz_i + x * pdy_r - y * pdy_i);
                dy_im = fac * (oz_r + x * pdy_i + y * pdy_r);
                dz_re = fac * (x * odz_r - y * odz_i);
                dz_im = fac * (x * odz_i + y * odz_r);
            }
        }

        int base = m * m + m;
        if (m == 0) {
            val[base] = z_re;
            if (need_grad) {
                gx[base] = dx_re * inv_r;
                gy[base] = dy_re * inv_r;
                gz[base] = dz_re * inv_r;
            }
        } else {
            val[base + m] = sqrt2 * z_re;
            val[base - m] = sqrt2 * z_im;
            if (need_grad) {
                gx[base + m] = sqrt2 * dx_re * inv_r;
                gy[base + m] = sqrt2 * dy_re * inv_r;
                gz[base + m] = sqrt2 * dz_re * inv_r;
                gx[base - m] = sqrt2 * dx_im * inv_r;
                gy[base - m] = sqrt2 * dy_im * inv_r;
                gz[base - m] = sqrt2 * dz_im * inv_r;
            }
        }

        double p2_r = z_re, p2_i = z_im;
        double dx2_r = dx_re, dx2_i = dx_im;
        double dy2_r = dy_re, dy2_i = dy_im;
        double dz2_r = dz_re, dz2_i = dz_im;

        if (m + 1 <= order) {
            double f1 = SH_F1[m];
            double p1_r = f1 * z * p2_r;
            double p1_i = f1 * z * p2_i;
            double dx1_r = 0.0, dx1_i = 0.0;
            double dy1_r = 0.0, dy1_i = 0.0;
            double dz1_r = 0.0, dz1_i = 0.0;
            if (need_grad) {
                dx1_r = f1 * z * dx2_r;
                dx1_i = f1 * z * dx2_i;
                dy1_r = f1 * z * dy2_r;
                dy1_i = f1 * z * dy2_i;
                dz1_r = f1 * (p2_r + z * dz2_r);
                dz1_i = f1 * (p2_i + z * dz2_i);
            }
            int ell1 = m + 1;
            int b1 = ell1 * ell1 + ell1;
            if (m == 0) {
                val[b1] = p1_r;
                if (need_grad) {
                    gx[b1] = dx1_r * inv_r;
                    gy[b1] = dy1_r * inv_r;
                    gz[b1] = dz1_r * inv_r;
                }
            } else {
                val[b1 + m] = sqrt2 * p1_r;
                val[b1 - m] = sqrt2 * p1_i;
                if (need_grad) {
                    gx[b1 + m] = sqrt2 * dx1_r * inv_r;
                    gy[b1 + m] = sqrt2 * dy1_r * inv_r;
                    gz[b1 + m] = sqrt2 * dz1_r * inv_r;
                    gx[b1 - m] = sqrt2 * dx1_i * inv_r;
                    gy[b1 - m] = sqrt2 * dy1_i * inv_r;
                    gz[b1 - m] = sqrt2 * dz1_i * inv_r;
                }
            }

            for (int ell = m + 2; ell <= order; ++ell) {
                double c1 = SH_C1[ell][m];
                double c2 = SH_C2[ell][m];
                double pl_r = c1 * z * p1_r - c2 * r2 * p2_r;
                double pl_i = c1 * z * p1_i - c2 * r2 * p2_i;
                double dxl_r = 0.0, dxl_i = 0.0;
                double dyl_r = 0.0, dyl_i = 0.0;
                double dzl_r = 0.0, dzl_i = 0.0;
                if (need_grad) {
                    dxl_r = c1 * z * dx1_r - c2 * (2.0 * x * p2_r + r2 * dx2_r);
                    dxl_i = c1 * z * dx1_i - c2 * (2.0 * x * p2_i + r2 * dx2_i);
                    dyl_r = c1 * z * dy1_r - c2 * (2.0 * y * p2_r + r2 * dy2_r);
                    dyl_i = c1 * z * dy1_i - c2 * (2.0 * y * p2_i + r2 * dy2_i);
                    dzl_r
                        = c1 * (p1_r + z * dz1_r) - c2 * (2.0 * z * p2_r
                            + r2 * dz2_r);
                    dzl_i
                        = c1 * (p1_i + z * dz1_i) - c2 * (2.0 * z * p2_i
                            + r2 * dz2_i);
                }
                int bl = ell * ell + ell;
                if (m == 0) {
                    val[bl] = pl_r;
                    if (need_grad) {
                        gx[bl] = dxl_r * inv_r;
                        gy[bl] = dyl_r * inv_r;
                        gz[bl] = dzl_r * inv_r;
                    }
                } else {
                    val[bl + m] = sqrt2 * pl_r;
                    val[bl - m] = sqrt2 * pl_i;
                    if (need_grad) {
                        gx[bl + m] = sqrt2 * dxl_r * inv_r;
                        gy[bl + m] = sqrt2 * dyl_r * inv_r;
                        gz[bl + m] = sqrt2 * dzl_r * inv_r;
                        gx[bl - m] = sqrt2 * dxl_i * inv_r;
                        gy[bl - m] = sqrt2 * dyl_i * inv_r;
                        gz[bl - m] = sqrt2 * dzl_i * inv_r;
                    }
                }
                p2_r = p1_r; p2_i = p1_i;
                p1_r = pl_r; p1_i = pl_i;
                if (need_grad) {
                    dx2_r = dx1_r; dx2_i = dx1_i;
                    dy2_r = dy1_r; dy2_i = dy1_i;
                    dz2_r = dz1_r; dz2_i = dz1_i;
                    dx1_r = dxl_r; dx1_i = dxl_i;
                    dy1_r = dyl_r; dy1_i = dyl_i;
                    dz1_r = dzl_r; dz1_i = dzl_i;
                }
            }
        }
    }
}

void bbq_init_tables(void) {
    init_sh_tables();
}

static inline void eval_reg_basis_pt(
    double dx,
    double dy,
    double dz,
    double radius,
    int order,
    int kernel_code,
    double param,
    const double *reg_scale_ell,
    double *val_out,
    double *gx_out,
    double *gy_out,
    double *gz_out,
    int need_grad
) {
    const double inv_r = 1.0 / radius;
    eval_solid_harm_pt(dx, dy, dz, inv_r, order, val_out, gx_out, gy_out, gz_out,
        need_grad);
    if (kernel_code == 0) {
        return;
    }
    const double r2 = dx * dx + dy * dy + dz * dz;
    const double r = sqrt(r2);
    const double z = param * r;
    double bes[MAX_ORDER + 2];
    if (kernel_code == 1) {
        spherical_in_all(order + 1, z, bes);
    } else {
        spherical_jn_all(order + 1, z, bes);
    }
    const double safe_r = (r > 1e-30) ? r : 1.0;
    const double rho = safe_r * inv_r;
    const double ux = dx / safe_r;
    const double uy = dy / safe_r;
    const double uz = dz / safe_r;
    double rho_pow = 1.0;
    double dfact = 1.0;
    double pow_zr = 1.0;
    const double z_r = param * radius;

    for (int ell = 0; ell <= order; ++ell) {
        if (ell > 0) {
            rho_pow *= rho;
            dfact *= (double)(2 * ell + 1);
            pow_zr *= z_r;
        }
        double sc = reg_scale_ell[ell];
        double ratio, dratio_dr;
        if (r > 1e-7 * radius) {
            double bl = bes[ell];
            double bl1 = bes[ell + 1];
            ratio = (bl / sc) / rho_pow;
            /* d/dr (b_l(k r) / (r/R)^l) = +/- k * b_{l+1}(k r) / (r/R)^l */
            if (kernel_code == 1) {
                dratio_dr = (param * bl1 / sc) / rho_pow;
            } else {
                dratio_dr = (-param * bl1 / sc) / rho_pow;
            }
        } else {
            double lim0 = (kernel_code == 1) ? ((pow_zr / dfact) / sc) : 1.0;
            ratio = lim0;
            dratio_dr = 0.0;
        }
        int i0 = ell * ell;
        int i1 = (ell + 1) * (ell + 1);
        for (int idx = i0; idx < i1; ++idx) {
            double f = val_out[idx];
            val_out[idx] = ratio * f;
            if (need_grad) {
                double df_r = dratio_dr * f;
                gx_out[idx] = ratio * gx_out[idx] + df_r * ux;
                gy_out[idx] = ratio * gy_out[idx] + df_r * uy;
                gz_out[idx] = ratio * gz_out[idx] + df_r * uz;
            }
        }
    }
}

void bbq_eval_reg_basis_balls_f64(
    int n_balls,
    int m_b,
    int order,
    int kernel_code,
    double param,
    const double *restrict centers,
    const double *restrict radii,
    const double *restrict pts_x,
    const double *restrict pts_y,
    const double *restrict pts_z,
    double *restrict reg_mats,
    int n_threads
) {
    const int n_modes = (order + 1) * (order + 1);
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        double rad = radii[b];
        double reg_sc[MAX_ORDER + 2];
        if (kernel_code == 1) {
            spherical_in_all(order, param * rad, reg_sc);
            for (int ell = 0; ell <= order; ++ell) {
                if (reg_sc[ell] < 1e-300) reg_sc[ell] = 1e-300;
            }
        } else if (kernel_code == 2) {
            double df = 1.0, pz = 1.0, zr = param * rad;
            for (int ell = 0; ell <= order; ++ell) {
                if (ell > 0) { df *= (double)(2 * ell + 1); pz *= zr; }
                reg_sc[ell] = (pz / df > 1e-300) ? (pz / df) : 1e-300;
            }
        } else {
            for (int ell = 0; ell <= order; ++ell) reg_sc[ell] = 1.0;
        }
        double *mat = reg_mats + (size_t)b * (size_t)m_b * (size_t)n_modes;
        int base_pt = b * m_b;
        for (int a = 0; a < m_b; ++a) {
            int p = base_pt + a;
            eval_reg_basis_pt(
                pts_x[p] - cx, pts_y[p] - cy, pts_z[p] - cz,
                rad, order, kernel_code, param, reg_sc,
                mat + (size_t)a * (size_t)n_modes,
                NULL, NULL, NULL, 0
            );
        }
    }
}

static inline void accum_outgoing_real_pt(
    double dx,
    double dy,
    double dz,
    double nx,
    double ny,
    double nz,
    double radius,
    int order,
    int kernel_code,
    double param,
    const double *out_scale_ell,
    double w_sl,
    double w_dl,
    double *restrict loc
) {
    double fval[MAX_MODES];
    double gx[MAX_MODES], gy[MAX_MODES], gz[MAX_MODES];
    const double inv_r = 1.0 / radius;
    const int need_g = (w_dl != 0.0);
    eval_solid_harm_pt(dx, dy, dz, inv_r, order, fval, gx, gy, gz, need_g);

    const double r2 = dx * dx + dy * dy + dz * dz;
    const double r = sqrt((r2 > 1e-30) ? r2 : 1e-30);
    const double inv_dist = 1.0 / r;
    const double inv_r2 = inv_dist * inv_dist;
    const double ndot_dir = need_g ? (dx * nx + dy * ny + dz * nz) : 0.0;

    if (kernel_code == 0) {
        double r_over_d = radius * inv_dist;
        double r2_over_d2 = r_over_d * r_over_d;
        double pow_b = r_over_d;
        const double ndot_r2 = ndot_dir * inv_r2;
        for (int ell = 0; ell <= order; ++ell) {
            double sc = pow_b * inv_r / (double)(2 * ell + 1);
            int i0 = ell * ell;
            int i1 = (ell + 1) * (ell + 1);
            if (!need_g) {
                double c_sl = w_sl * sc;
                for (int idx = i0; idx < i1; ++idx) {
                    loc[idx] += c_sl * fval[idx];
                }
            } else {
                double c_sl = w_sl * sc;
                double c_dl = w_dl * sc;
                double fac_r = -(double)(2 * ell + 1) * ndot_r2;
                for (int idx = i0; idx < i1; ++idx) {
                    double fv = fval[idx];
                    double dn_f = gx[idx] * nx + gy[idx] * ny + gz[idx] * nz;
                    loc[idx] += c_sl * fv + c_dl * (dn_f + fac_r * fv);
                }
            }
            pow_b *= r2_over_d2;
        }
        return;
    }

    /* Yukawa */
    double kn[MAX_ORDER + 2];
    spherical_kn_all(order + 1, param * r, kn);
    double inv_rho = radius * inv_dist;
    double inv_rho_pow = 1.0;
    const double ndot_u = ndot_dir * inv_dist;
    for (int ell = 0; ell <= order; ++ell) {
        if (ell > 0) inv_rho_pow *= inv_rho;
        double sc = out_scale_ell[ell];
        double ql = sc * kn[ell] * inv_rho_pow;
        double qpl = -sc * param * kn[ell + 1] * inv_rho_pow;
        int i0 = ell * ell;
        int i1 = (ell + 1) * (ell + 1);
        if (!need_g) {
            double c_sl = w_sl * ql;
            for (int idx = i0; idx < i1; ++idx) {
                loc[idx] += c_sl * fval[idx];
            }
        } else {
            double c_f = w_sl * ql + w_dl * qpl * ndot_u;
            double c_g = w_dl * ql;
            for (int idx = i0; idx < i1; ++idx) {
                double dn_f = gx[idx] * nx + gy[idx] * ny + gz[idx] * nz;
                loc[idx] += c_f * fval[idx] + c_g * dn_f;
            }
        }
    }
}

static inline void accum_outgoing_helm_pt(
    double dx,
    double dy,
    double dz,
    double nx,
    double ny,
    double nz,
    double radius,
    int order,
    double param,
    const double *out_scale_ell,
    double wsl_r,
    double wsl_i,
    double wdl_r,
    double wdl_i,
    double *restrict loc_r,
    double *restrict loc_i
) {
    double fval[MAX_MODES];
    double gx[MAX_MODES], gy[MAX_MODES], gz[MAX_MODES];
    const double inv_r = 1.0 / radius;
    const int need_g = (wdl_r != 0.0 || wdl_i != 0.0);
    eval_solid_harm_pt(dx, dy, dz, inv_r, order, fval, gx, gy, gz, need_g);

    const double r2 = dx * dx + dy * dy + dz * dz;
    const double r = sqrt((r2 > 1e-30) ? r2 : 1e-30);
    const double inv_dist = 1.0 / r;
    const double ndot_u = need_g ? ((dx * nx + dy * ny + dz * nz) * inv_dist) : 0.0;

    double jn[MAX_ORDER + 2], yn[MAX_ORDER + 2];
    spherical_jn_all(order + 1, param * r, jn);
    spherical_yn_all(order + 1, param * r, yn);

    double inv_rho = radius * inv_dist;
    double inv_rho_pow = 1.0;
    for (int ell = 0; ell <= order; ++ell) {
        if (ell > 0) inv_rho_pow *= inv_rho;
        /* scale_c = i * param * (k R)^l / (2l+1)!! = i * out_scale_ell[ell] */
        /* i * (j + i y) = -y + i j */
        double sc = out_scale_ell[ell] * inv_rho_pow;
        double ql_r = -sc * yn[ell];
        double ql_i = sc * jn[ell];
        double qpl_r = sc * param * yn[ell + 1];
        double qpl_i = -sc * param * jn[ell + 1];

        int i0 = ell * ell;
        int i1 = (ell + 1) * (ell + 1);
        if (!need_g) {
            double cf_r = wsl_r * ql_r - wsl_i * ql_i;
            double cf_i = wsl_r * ql_i + wsl_i * ql_r;
            for (int idx = i0; idx < i1; ++idx) {
                double fv = fval[idx];
                loc_r[idx] += cf_r * fv;
                loc_i[idx] += cf_i * fv;
            }
        } else {
            double cf_r = (wsl_r * ql_r - wsl_i * ql_i)
                + ndot_u * (wdl_r * qpl_r - wdl_i * qpl_i);
            double cf_i = (wsl_r * ql_i + wsl_i * ql_r)
                + ndot_u * (wdl_r * qpl_i + wdl_i * qpl_r);
            double cg_r = wdl_r * ql_r - wdl_i * ql_i;
            double cg_i = wdl_r * ql_i + wdl_i * ql_r;
            for (int idx = i0; idx < i1; ++idx) {
                double fv = fval[idx];
                double dn_f = gx[idx] * nx + gy[idx] * ny + gz[idx] * nz;
                loc_r[idx] += cf_r * fv + cg_r * dn_f;
                loc_i[idx] += cf_i * fv + cg_i * dn_f;
            }
        }
    }
}

void bbq_eval_outgoing_pts_f64(
    int n_pts,
    int order,
    int kernel_code,
    double param,
    double radius,
    const double *restrict dx_arr,
    const double *restrict dy_arr,
    const double *restrict dz_arr,
    double *restrict out_mat
) {
    init_sh_tables();
    const int n_modes = (order + 1) * (order + 1);
    double out_sc[MAX_ORDER + 2];
    if (kernel_code == 1) {
        spherical_in_all(order, param * radius, out_sc);
        double pref = 2.0 * param / M_PI;
        for (int ell = 0; ell <= order; ++ell) out_sc[ell] *= pref;
    } else {
        for (int ell = 0; ell <= order; ++ell) out_sc[ell] = 1.0;
    }
    for (int p = 0; p < n_pts; ++p) {
        double *row = out_mat + (size_t)p * (size_t)n_modes;
        memset(row, 0, (size_t)n_modes * sizeof(double));
        accum_outgoing_real_pt(
            dx_arr[p], dy_arr[p], dz_arr[p],
            0.0, 0.0, 0.0,
            radius, order, kernel_code, param, out_sc,
            1.0, 0.0, row
        );
    }
}

void bbq_eval_outgoing_pts_c128(
    int n_pts,
    int order,
    double param,
    double radius,
    const double *restrict dx_arr,
    const double *restrict dy_arr,
    const double *restrict dz_arr,
    double *restrict out_re,
    double *restrict out_im
) {
    init_sh_tables();
    const int n_modes = (order + 1) * (order + 1);
    double out_sc[MAX_ORDER + 2];
    double df = 1.0, pz = 1.0, zr = param * radius;
    for (int ell = 0; ell <= order; ++ell) {
        if (ell > 0) { df *= (double)(2 * ell + 1); pz *= zr; }
        out_sc[ell] = param * (pz / df);
    }
    for (int p = 0; p < n_pts; ++p) {
        double *rr = out_re + (size_t)p * (size_t)n_modes;
        double *ri = out_im + (size_t)p * (size_t)n_modes;
        memset(rr, 0, (size_t)n_modes * sizeof(double));
        memset(ri, 0, (size_t)n_modes * sizeof(double));
        accum_outgoing_helm_pt(
            dx_arr[p], dy_arr[p], dz_arr[p],
            0.0, 0.0, 0.0,
            radius, order, param, out_sc,
            1.0, 0.0, 0.0, 0.0, rr, ri
        );
    }
}

void bbq_p2l_surface_f64(
    int n_balls,
    int n_b,
    int order,
    int kernel_code,
    double param,
    double beta_dl,
    double gamma_sl,
    const double *restrict centers,
    const double *restrict radii,
    const int32_t *restrict p2l_row_ptr,
    const int32_t *restrict p2l_src_panel,
    const double *restrict sx,
    const double *restrict sy,
    const double *restrict sz,
    const double *restrict snx,
    const double *restrict sny,
    const double *restrict snz,
    const double *restrict sw,
    double *restrict loc_coeffs,
    int n_threads
) {
    const int n_modes = (order + 1) * (order + 1);
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(dynamic, 4) num_threads(nt)
#endif
    for (int b = 0; b < n_balls; ++b) {
        int ps = p2l_row_ptr[b];
        int pe = p2l_row_ptr[b + 1];
        if (ps >= pe) continue;
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        double rad = radii[b];
        double out_sc[MAX_ORDER + 2];
        if (kernel_code == 1) {
            spherical_in_all(order, param * rad, out_sc);
            double pref = 2.0 * param / M_PI;
            for (int ell = 0; ell <= order; ++ell) out_sc[ell] *= pref;
        } else {
            for (int ell = 0; ell <= order; ++ell) out_sc[ell] = 1.0;
        }
        double *loc = loc_coeffs + (size_t)b * (size_t)n_modes;
        for (int k = ps; k < pe; ++k) {
            int j_base = p2l_src_panel[k] * n_b;
            for (int c = 0; c < n_b; ++c) {
                int s = j_base + c;
                double w = sw[s];
                accum_outgoing_real_pt(
                    sx[s] - cx, sy[s] - cy, sz[s] - cz,
                    snx[s], sny[s], snz[s],
                    rad, order, kernel_code, param, out_sc,
                    gamma_sl * w, beta_dl * w, loc
                );
            }
        }
    }
}

void bbq_p2l_surface_c128(
    int n_balls,
    int n_b,
    int order,
    double param,
    double beta_r,
    double beta_i,
    double gamma_r,
    double gamma_i,
    const double *restrict centers,
    const double *restrict radii,
    const int32_t *restrict p2l_row_ptr,
    const int32_t *restrict p2l_src_panel,
    const double *restrict sx,
    const double *restrict sy,
    const double *restrict sz,
    const double *restrict snx,
    const double *restrict sny,
    const double *restrict snz,
    const double *restrict sw_r,
    const double *restrict sw_i,
    double *restrict loc_r,
    double *restrict loc_i,
    int n_threads
) {
    const int n_modes = (order + 1) * (order + 1);
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(dynamic, 4) num_threads(nt)
#endif
    for (int b = 0; b < n_balls; ++b) {
        int ps = p2l_row_ptr[b];
        int pe = p2l_row_ptr[b + 1];
        if (ps >= pe) continue;
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        double rad = radii[b];
        double out_sc[MAX_ORDER + 2];
        double df = 1.0, pz = 1.0, zr = param * rad;
        for (int ell = 0; ell <= order; ++ell) {
            if (ell > 0) { df *= (double)(2 * ell + 1); pz *= zr; }
            out_sc[ell] = param * (pz / df);
        }
        double *lr = loc_r + (size_t)b * (size_t)n_modes;
        double *li = loc_i + (size_t)b * (size_t)n_modes;
        for (int k = ps; k < pe; ++k) {
            int j_base = p2l_src_panel[k] * n_b;
            for (int c = 0; c < n_b; ++c) {
                int s = j_base + c;
                double wr = sw_r[s], wi = sw_i[s];
                double wsl_r = gamma_r * wr - gamma_i * wi;
                double wsl_i = gamma_r * wi + gamma_i * wr;
                double wdl_r = beta_r * wr - beta_i * wi;
                double wdl_i = beta_r * wi + beta_i * wr;
                accum_outgoing_helm_pt(
                    sx[s] - cx, sy[s] - cy, sz[s] - cz,
                    snx[s], sny[s], snz[s],
                    rad, order, param, out_sc,
                    wsl_r, wsl_i, wdl_r, wdl_i, lr, li
                );
            }
        }
    }
}

void octree_p2m_sh_f64(
    int n_boxes,
    int n_b,
    int order,
    int kernel_code,
    double param,
    double beta_dl,
    double gamma_sl,
    const double *restrict box_centers,
    double box_radius,
    const int32_t *restrict box_panel_ptr,
    const int32_t *restrict box_panels,
    const double *restrict sx,
    const double *restrict sy,
    const double *restrict sz,
    const double *restrict snx,
    const double *restrict sny,
    const double *restrict snz,
    const double *restrict sw,
    double *restrict mult_out,
    int n_threads
) {
    const int n_modes = (order + 1) * (order + 1);
    const int need_g = (beta_dl != 0.0);
    double reg_sc[MAX_ORDER + 2];
    if (kernel_code == 1) {
        spherical_in_all(order, param * box_radius, reg_sc);
        for (int ell = 0; ell <= order; ++ell) {
            if (reg_sc[ell] < 1e-300) reg_sc[ell] = 1e-300;
        }
    } else {
        for (int ell = 0; ell <= order; ++ell) reg_sc[ell] = 1.0;
    }

#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(dynamic, 2) num_threads(nt)
#endif
    for (int b = 0; b < n_boxes; ++b) {
        double *restrict M = mult_out + (size_t)b * (size_t)n_modes;
        memset(M, 0, (size_t)n_modes * sizeof(double));
        int ps = box_panel_ptr[b];
        int pe = box_panel_ptr[b + 1];
        if (ps >= pe) continue;
        double cx = box_centers[3 * b + 0];
        double cy = box_centers[3 * b + 1];
        double cz = box_centers[3 * b + 2];
        double fval[MAX_MODES], gx[MAX_MODES], gy[MAX_MODES], gz[MAX_MODES];
        for (int k = ps; k < pe; ++k) {
            int j_base = box_panels[k] * n_b;
            for (int c = 0; c < n_b; ++c) {
                int s = j_base + c;
                double w = sw[s];
                eval_reg_basis_pt(
                    sx[s] - cx, sy[s] - cy, sz[s] - cz,
                    box_radius, order, kernel_code, param, reg_sc,
                    fval, gx, gy, gz, need_g
                );
                if (!need_g) {
                    double cw = gamma_sl * w;
                    for (int m = 0; m < n_modes; ++m) M[m] += cw * fval[m];
                } else {
                    double c_sl = gamma_sl * w;
                    double c_dl = beta_dl * w;
                    double nx = snx[s], ny = sny[s], nz = snz[s];
                    for (int m = 0; m < n_modes; ++m) {
                        double dn = gx[m] * nx + gy[m] * ny + gz[m] * nz;
                        M[m] += c_sl * fval[m] + c_dl * dn;
                    }
                }
            }
        }
    }
}

void octree_p2m_sh_c128(
    int n_boxes,
    int n_b,
    int order,
    double param,
    double beta_r,
    double beta_i,
    double gamma_r,
    double gamma_i,
    const double *restrict box_centers,
    double box_radius,
    const int32_t *restrict box_panel_ptr,
    const int32_t *restrict box_panels,
    const double *restrict sx,
    const double *restrict sy,
    const double *restrict sz,
    const double *restrict snx,
    const double *restrict sny,
    const double *restrict snz,
    const double *restrict sw_r,
    const double *restrict sw_i,
    double *restrict mult_r,
    double *restrict mult_i,
    int n_threads
) {
    const int n_modes = (order + 1) * (order + 1);
    const int need_g = (beta_r != 0.0 || beta_i != 0.0);
    double reg_sc[MAX_ORDER + 2];
    double df = 1.0, pz = 1.0, zr = param * box_radius;
    for (int ell = 0; ell <= order; ++ell) {
        if (ell > 0) { df *= (double)(2 * ell + 1); pz *= zr; }
        reg_sc[ell] = (pz / df > 1e-300) ? (pz / df) : 1e-300;
    }

#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(dynamic, 2) num_threads(nt)
#endif
    for (int b = 0; b < n_boxes; ++b) {
        double *restrict Mr = mult_r + (size_t)b * (size_t)n_modes;
        double *restrict Mi = mult_i + (size_t)b * (size_t)n_modes;
        memset(Mr, 0, (size_t)n_modes * sizeof(double));
        memset(Mi, 0, (size_t)n_modes * sizeof(double));
        int ps = box_panel_ptr[b];
        int pe = box_panel_ptr[b + 1];
        if (ps >= pe) continue;
        double cx = box_centers[3 * b + 0];
        double cy = box_centers[3 * b + 1];
        double cz = box_centers[3 * b + 2];
        double fval[MAX_MODES], gx[MAX_MODES], gy[MAX_MODES], gz[MAX_MODES];
        for (int k = ps; k < pe; ++k) {
            int j_base = box_panels[k] * n_b;
            for (int c = 0; c < n_b; ++c) {
                int s = j_base + c;
                double wr = sw_r[s], wi = sw_i[s];
                double csl_r = gamma_r * wr - gamma_i * wi;
                double csl_i = gamma_r * wi + gamma_i * wr;
                double cdl_r = beta_r * wr - beta_i * wi;
                double cdl_i = beta_r * wi + beta_i * wr;
                eval_reg_basis_pt(
                    sx[s] - cx, sy[s] - cy, sz[s] - cz,
                    box_radius, order, 2, param, reg_sc,
                    fval, gx, gy, gz, need_g
                );
                if (!need_g) {
                    for (int m = 0; m < n_modes; ++m) {
                        double fv = fval[m];
                        Mr[m] += csl_r * fv;
                        Mi[m] += csl_i * fv;
                    }
                } else {
                    double nx = snx[s], ny = sny[s], nz = snz[s];
                    for (int m = 0; m < n_modes; ++m) {
                        double fv = fval[m];
                        double dn = gx[m] * nx + gy[m] * ny + gz[m] * nz;
                        Mr[m] += csl_r * fv + cdl_r * dn;
                        Mi[m] += csl_i * fv + cdl_i * dn;
                    }
                }
            }
        }
    }
}

int octree_m2l_target_grouped_f64(
    int n_tgt_boxes,
    int n_groups,
    int n_chk,
    int order,
    int kernel_code,
    double param,
    double box_radius,
    const double *restrict chk_dirs,
    const double *restrict group_shifts,
    const int32_t *restrict tgt_ptr,
    const int32_t *restrict pair_src,
    const int32_t *restrict pair_grp,
    const double *restrict mult_in,
    const double *restrict proj_mat,
    double *restrict loc_out,
    int n_threads
) {
    const int n_modes = (order + 1) * (order + 1);
    double out_sc[MAX_ORDER + 2];
    if (kernel_code == 1) {
        spherical_in_all(order, param * box_radius, out_sc);
        double pref = 2.0 * param / M_PI;
        for (int ell = 0; ell <= order; ++ell) out_sc[ell] *= pref;
    } else {
        for (int ell = 0; ell <= order; ++ell) out_sc[ell] = 1.0;
    }

    double *phi_all = (double *)malloc(
        (size_t)n_groups * (size_t)n_chk * (size_t)n_modes * sizeof(double)
    );
    if (!phi_all) return -1;
    int alloc_err = 0;

#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int g = 0; g < n_groups; ++g) {
        double sx = group_shifts[3 * g + 0];
        double sy = group_shifts[3 * g + 1];
        double sz = group_shifts[3 * g + 2];
        double *restrict pg = phi_all + (size_t)g * (size_t)n_chk * (size_t)n_modes;
        const double inv_r = 1.0 / box_radius;
        for (int q = 0; q < n_chk; ++q) {
            double dx = sx + box_radius * chk_dirs[3 * q + 0];
            double dy = sy + box_radius * chk_dirs[3 * q + 1];
            double dz = sz + box_radius * chk_dirs[3 * q + 2];
            double *restrict row = pg + (size_t)q * (size_t)n_modes;
            eval_solid_harm_pt(dx, dy, dz, inv_r, order, row, NULL, NULL, NULL, 0);
            double r2 = dx * dx + dy * dy + dz * dz;
            double r = sqrt((r2 > 1e-30) ? r2 : 1e-30);
            double inv_d = 1.0 / r;
            if (kernel_code == 0) {
                double r_over_d = box_radius * inv_d;
                double r2_over_d2 = r_over_d * r_over_d;
                double pow_b = r_over_d;
                for (int ell = 0; ell <= order; ++ell) {
                    double sc = pow_b * inv_r / (double)(2 * ell + 1);
                    int i0 = ell * ell, i1 = (ell + 1) * (ell + 1);
                    for (int m = i0; m < i1; ++m) row[m] *= sc;
                    pow_b *= r2_over_d2;
                }
            } else {
                double kn[MAX_ORDER + 2];
                spherical_kn_all(order, param * r, kn);
                double inv_rho = box_radius * inv_d;
                double inv_rho_pow = 1.0;
                for (int ell = 0; ell <= order; ++ell) {
                    if (ell > 0) inv_rho_pow *= inv_rho;
                    double sc = out_sc[ell] * kn[ell] * inv_rho_pow;
                    int i0 = ell * ell, i1 = (ell + 1) * (ell + 1);
                    for (int m = i0; m < i1; ++m) row[m] *= sc;
                }
            }
        }
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 2) num_threads(nt)
#endif
    for (int b = 0; b < n_tgt_boxes; ++b) {
        int ps = tgt_ptr[b];
        int pe = tgt_ptr[b + 1];
        if (ps >= pe) continue;
        double *v_chk = (double *)calloc((size_t)n_chk, sizeof(double));
        if (!v_chk) continue;
        for (int k = ps; k < pe; ++k) {
            int s_box = pair_src[k];
            int grp = pair_grp[k];
            const double *restrict M = mult_in + (size_t)s_box * (size_t)n_modes;
            const double *restrict pg
                = phi_all + (size_t)grp * (size_t)n_chk * (size_t)n_modes;
            int q = 0;
            for (; q + 3 < n_chk; q += 4) {
                const double *restrict r0 = pg + (size_t)(q + 0) * (size_t)n_modes;
                const double *restrict r1 = pg + (size_t)(q + 1) * (size_t)n_modes;
                const double *restrict r2 = pg + (size_t)(q + 2) * (size_t)n_modes;
                const double *restrict r3 = pg + (size_t)(q + 3) * (size_t)n_modes;
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (int m = 0; m < n_modes; ++m) {
                    double mv = M[m];
                    s0 += r0[m] * mv;
                    s1 += r1[m] * mv;
                    s2 += r2[m] * mv;
                    s3 += r3[m] * mv;
                }
                v_chk[q + 0] += s0;
                v_chk[q + 1] += s1;
                v_chk[q + 2] += s2;
                v_chk[q + 3] += s3;
            }
            for (; q < n_chk; ++q) {
                const double *restrict r0 = pg + (size_t)q * (size_t)n_modes;
                double s0 = 0.0;
                for (int m = 0; m < n_modes; ++m) s0 += r0[m] * M[m];
                v_chk[q] += s0;
            }
        }
        /* Orthogonal projection: loc_out[b] += proj_mat @ v_chk */
        double *restrict L = loc_out + (size_t)b * (size_t)n_modes;
        for (int m = 0; m < n_modes; ++m) {
            const double *restrict prow = proj_mat + (size_t)m * (size_t)n_chk;
            double acc = 0.0;
            for (int q = 0; q < n_chk; ++q) acc += prow[q] * v_chk[q];
            L[m] += acc;
        }
        free(v_chk);
    }

    free(phi_all);
    return alloc_err;
}

int octree_m2l_target_grouped_c128(
    int n_tgt_boxes,
    int n_groups,
    int n_chk,
    int order,
    double param,
    double box_radius,
    int use_robin,
    const double *restrict chk_dirs,
    const double *restrict group_shifts,
    const int32_t *restrict tgt_ptr,
    const int32_t *restrict pair_src,
    const int32_t *restrict pair_grp,
    const double *restrict mult_r,
    const double *restrict mult_i,
    const double *restrict proj_r,
    const double *restrict proj_i,
    double *restrict loc_r,
    double *restrict loc_i,
    int n_threads
) {
    const int n_modes = (order + 1) * (order + 1);
    double out_sc[MAX_ORDER + 2];
    double df = 1.0, pz = 1.0, zr = param * box_radius;
    for (int ell = 0; ell <= order; ++ell) {
        if (ell > 0) { df *= (double)(2 * ell + 1); pz *= zr; }
        out_sc[ell] = param * (pz / df);
    }

    size_t stride = (size_t)n_chk * (size_t)n_modes;
    double *phi_r = (double *)malloc((size_t)n_groups * stride * sizeof(double));
    double *phi_i = (double *)malloc((size_t)n_groups * stride * sizeof(double));
    if (!phi_r || !phi_i) {
        free(phi_r);
        free(phi_i);
        return -1;
    }
    int alloc_err = 0;

#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int g = 0; g < n_groups; ++g) {
        double sx = group_shifts[3 * g + 0];
        double sy = group_shifts[3 * g + 1];
        double sz = group_shifts[3 * g + 2];
        double *restrict pgr = phi_r + (size_t)g * stride;
        double *restrict pgi = phi_i + (size_t)g * stride;
        const double inv_r = 1.0 / box_radius;
        const double inv_k = 1.0 / param;
        double fval[MAX_MODES], gx[MAX_MODES], gy[MAX_MODES], gz[MAX_MODES];
        for (int q = 0; q < n_chk; ++q) {
            double ux = chk_dirs[3 * q + 0];
            double uy = chk_dirs[3 * q + 1];
            double uz = chk_dirs[3 * q + 2];
            double dx = sx + box_radius * ux;
            double dy = sy + box_radius * uy;
            double dz = sz + box_radius * uz;
            eval_solid_harm_pt(dx, dy, dz, inv_r, order, fval, gx, gy, gz,
                use_robin);
            double r2 = dx * dx + dy * dy + dz * dz;
            double r = sqrt((r2 > 1e-30) ? r2 : 1e-30);
            double inv_d = 1.0 / r;
            double ndot_u
                = use_robin ? ((dx * ux + dy * uy + dz * uz) * inv_d) : 0.0;
            double jn[MAX_ORDER + 2], yn[MAX_ORDER + 2];
            spherical_jn_all(order + 1, param * r, jn);
            spherical_yn_all(order + 1, param * r, yn);
            double inv_rho = box_radius * inv_d;
            double inv_rho_pow = 1.0;
            double *restrict rr = pgr + (size_t)q * (size_t)n_modes;
            double *restrict ri = pgi + (size_t)q * (size_t)n_modes;
            for (int ell = 0; ell <= order; ++ell) {
                if (ell > 0) inv_rho_pow *= inv_rho;
                double sc = out_sc[ell] * inv_rho_pow;
                double ql_r = -sc * yn[ell];
                double ql_i = sc * jn[ell];
                int i0 = ell * ell, i1 = (ell + 1) * (ell + 1);
                if (!use_robin) {
                    for (int m = i0; m < i1; ++m) {
                        double fv = fval[m];
                        rr[m] = ql_r * fv;
                        ri[m] = ql_i * fv;
                    }
                } else {
                    /* Robin combination: v + (i / k) * (u . grad v) */
                    double qpl_r = sc * param * yn[ell + 1];
                    double qpl_i = -sc * param * jn[ell + 1];
                    /* i/k * (dr_r + i dr_i) = (-dr_i/k) + i (dr_r/k) */
                    for (int m = i0; m < i1; ++m) {
                        double fv = fval[m];
                        double dn_f = gx[m] * ux + gy[m] * uy + gz[m] * uz;
                        double vr = ql_r * fv;
                        double vi = ql_i * fv;
                        double dr_r = ql_r * dn_f + qpl_r * fv * ndot_u;
                        double dr_i = ql_i * dn_f + qpl_i * fv * ndot_u;
                        rr[m] = vr - inv_k * dr_i;
                        ri[m] = vi + inv_k * dr_r;
                    }
                }
            }
        }
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 2) num_threads(nt)
#endif
    for (int b = 0; b < n_tgt_boxes; ++b) {
        int ps = tgt_ptr[b];
        int pe = tgt_ptr[b + 1];
        if (ps >= pe) continue;
        double *vr = (double *)calloc((size_t)n_chk, sizeof(double));
        double *vi = (double *)calloc((size_t)n_chk, sizeof(double));
        if (!vr || !vi) { free(vr); free(vi); continue; }
        for (int k = ps; k < pe; ++k) {
            int s_box = pair_src[k];
            int grp = pair_grp[k];
            const double *restrict Mr = mult_r + (size_t)s_box * (size_t)n_modes;
            const double *restrict Mi = mult_i + (size_t)s_box * (size_t)n_modes;
            const double *restrict pgr = phi_r + (size_t)grp * stride;
            const double *restrict pgi = phi_i + (size_t)grp * stride;
            for (int q = 0; q < n_chk; ++q) {
                const double *restrict r_r = pgr + (size_t)q * (size_t)n_modes;
                const double *restrict r_i = pgi + (size_t)q * (size_t)n_modes;
                double sr = 0.0, si = 0.0;
                for (int m = 0; m < n_modes; ++m) {
                    double ar = r_r[m], ai = r_i[m];
                    double mr = Mr[m], mi = Mi[m];
                    sr += ar * mr - ai * mi;
                    si += ar * mi + ai * mr;
                }
                vr[q] += sr;
                vi[q] += si;
            }
        }
        double *restrict Lr = loc_r + (size_t)b * (size_t)n_modes;
        double *restrict Li = loc_i + (size_t)b * (size_t)n_modes;
        for (int m = 0; m < n_modes; ++m) {
            const double *restrict pr = proj_r + (size_t)m * (size_t)n_chk;
            const double *restrict pi = proj_i + (size_t)m * (size_t)n_chk;
            double sr = 0.0, si = 0.0;
            for (int q = 0; q < n_chk; ++q) {
                sr += pr[q] * vr[q] - pi[q] * vi[q];
                si += pr[q] * vi[q] + pi[q] * vr[q];
            }
            Lr[m] += sr;
            Li[m] += si;
        }
        free(vr);
        free(vi);
    }

    free(phi_r);
    free(phi_i);
    return alloc_err;
}

/* ---- Precomputed M2L translation matrices T_grp = proj @ Phi_out (for GMRES)
   ---- */

int octree_m2l_build_mats_f64(
    int n_groups,
    int n_chk,
    int order,
    int kernel_code,
    double param,
    double box_radius,
    const double *restrict chk_dirs,
    const double *restrict group_shifts,
    const double *restrict proj_mat,
    double *restrict t_mats_out,
    int n_threads
) {
    const int n_modes = (order + 1) * (order + 1);
    double out_sc[MAX_ORDER + 2];
    if (kernel_code == 1) {
        spherical_in_all(order, param * box_radius, out_sc);
        double pref = 2.0 * param / M_PI;
        for (int ell = 0; ell <= order; ++ell) out_sc[ell] *= pref;
    } else {
        for (int ell = 0; ell <= order; ++ell) out_sc[ell] = 1.0;
    }

    int alloc_err = 0;
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(static) reduction(|:alloc_err) num_threads(nt)
#endif
    for (int g = 0; g < n_groups; ++g) {
        double *phi
            = (double *)malloc((size_t)n_chk * (size_t)n_modes * sizeof(double));
        if (!phi) { alloc_err = 1; continue; }
        double sx = group_shifts[3 * g + 0];
        double sy = group_shifts[3 * g + 1];
        double sz = group_shifts[3 * g + 2];
        const double inv_r = 1.0 / box_radius;
        for (int q = 0; q < n_chk; ++q) {
            double dx = sx + box_radius * chk_dirs[3 * q + 0];
            double dy = sy + box_radius * chk_dirs[3 * q + 1];
            double dz = sz + box_radius * chk_dirs[3 * q + 2];
            double *restrict row = phi + (size_t)q * (size_t)n_modes;
            eval_solid_harm_pt(dx, dy, dz, inv_r, order, row, NULL, NULL, NULL, 0);
            double r2 = dx * dx + dy * dy + dz * dz;
            double r = sqrt((r2 > 1e-30) ? r2 : 1e-30);
            double inv_d = 1.0 / r;
            if (kernel_code == 0) {
                double r_over_d = box_radius * inv_d;
                double r2_over_d2 = r_over_d * r_over_d;
                double pow_b = r_over_d;
                for (int ell = 0; ell <= order; ++ell) {
                    double sc = pow_b * inv_r / (double)(2 * ell + 1);
                    int i0 = ell * ell, i1 = (ell + 1) * (ell + 1);
                    for (int m = i0; m < i1; ++m) row[m] *= sc;
                    pow_b *= r2_over_d2;
                }
            } else {
                double kn[MAX_ORDER + 2];
                spherical_kn_all(order, param * r, kn);
                double inv_rho = box_radius * inv_d;
                double inv_rho_pow = 1.0;
                for (int ell = 0; ell <= order; ++ell) {
                    if (ell > 0) inv_rho_pow *= inv_rho;
                    double sc = out_sc[ell] * kn[ell] * inv_rho_pow;
                    int i0 = ell * ell, i1 = (ell + 1) * (ell + 1);
                    for (int m = i0; m < i1; ++m) row[m] *= sc;
                }
            }
        }
        double *restrict T
            = t_mats_out + (size_t)g * (size_t)n_modes * (size_t)n_modes;
        memset(T, 0, (size_t)n_modes * (size_t)n_modes * sizeof(double));
        for (int a = 0; a < n_modes; ++a) {
            const double *restrict pr = proj_mat + (size_t)a * (size_t)n_chk;
            double *restrict tr = T + (size_t)a * (size_t)n_modes;
            for (int q = 0; q < n_chk; ++q) {
                double pq = pr[q];
                const double *restrict phiq = phi + (size_t)q * (size_t)n_modes;
                for (int b = 0; b < n_modes; ++b) tr[b] += pq * phiq[b];
            }
        }
        free(phi);
    }
    return alloc_err ? -1 : 0;
}

int octree_m2l_build_mats_c128(
    int n_groups,
    int n_chk,
    int order,
    double param,
    double box_radius,
    int use_robin,
    const double *restrict chk_dirs,
    const double *restrict group_shifts,
    const double *restrict proj_r,
    const double *restrict proj_i,
    double *restrict t_re_out,
    double *restrict t_im_out,
    int n_threads
) {
    const int n_modes = (order + 1) * (order + 1);
    double out_sc[MAX_ORDER + 2];
    double df = 1.0, pz = 1.0, zr = param * box_radius;
    for (int ell = 0; ell <= order; ++ell) {
        if (ell > 0) { df *= (double)(2 * ell + 1); pz *= zr; }
        out_sc[ell] = param * (pz / df);
    }

    int alloc_err = 0;
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(static) reduction(|:alloc_err) num_threads(nt)
#endif
    for (int g = 0; g < n_groups; ++g) {
        double *phir
            = (double *)malloc((size_t)n_chk * (size_t)n_modes * sizeof(double));
        double *phii
            = (double *)malloc((size_t)n_chk * (size_t)n_modes * sizeof(double));
        if (!phir || !phii) { free(phir); free(phii); alloc_err = 1; continue; }
        double sx = group_shifts[3 * g + 0];
        double sy = group_shifts[3 * g + 1];
        double sz = group_shifts[3 * g + 2];
        const double inv_r = 1.0 / box_radius;
        const double inv_k = 1.0 / param;
        double fval[MAX_MODES], gx[MAX_MODES], gy[MAX_MODES], gz[MAX_MODES];
        for (int q = 0; q < n_chk; ++q) {
            double ux = chk_dirs[3 * q + 0];
            double uy = chk_dirs[3 * q + 1];
            double uz = chk_dirs[3 * q + 2];
            double dx = sx + box_radius * ux;
            double dy = sy + box_radius * uy;
            double dz = sz + box_radius * uz;
            eval_solid_harm_pt(dx, dy, dz, inv_r, order, fval, gx, gy, gz,
                use_robin);
            double r2 = dx * dx + dy * dy + dz * dz;
            double r = sqrt((r2 > 1e-30) ? r2 : 1e-30);
            double inv_d = 1.0 / r;
            double ndot_u
                = use_robin ? ((dx * ux + dy * uy + dz * uz) * inv_d) : 0.0;
            double jn[MAX_ORDER + 2], yn[MAX_ORDER + 2];
            spherical_jn_all(order + 1, param * r, jn);
            spherical_yn_all(order + 1, param * r, yn);
            double inv_rho = box_radius * inv_d;
            double inv_rho_pow = 1.0;
            double *restrict rr = phir + (size_t)q * (size_t)n_modes;
            double *restrict ri = phii + (size_t)q * (size_t)n_modes;
            for (int ell = 0; ell <= order; ++ell) {
                if (ell > 0) inv_rho_pow *= inv_rho;
                double sc = out_sc[ell] * inv_rho_pow;
                double ql_r = -sc * yn[ell];
                double ql_i = sc * jn[ell];
                int i0 = ell * ell, i1 = (ell + 1) * (ell + 1);
                if (!use_robin) {
                    for (int m = i0; m < i1; ++m) {
                        double fv = fval[m];
                        rr[m] = ql_r * fv;
                        ri[m] = ql_i * fv;
                    }
                } else {
                    double qpl_r = sc * param * yn[ell + 1];
                    double qpl_i = -sc * param * jn[ell + 1];
                    for (int m = i0; m < i1; ++m) {
                        double fv = fval[m];
                        double dn_f = gx[m] * ux + gy[m] * uy + gz[m] * uz;
                        double vr = ql_r * fv, vi = ql_i * fv;
                        double dr_r = ql_r * dn_f + qpl_r * fv * ndot_u;
                        double dr_i = ql_i * dn_f + qpl_i * fv * ndot_u;
                        rr[m] = vr - inv_k * dr_i;
                        ri[m] = vi + inv_k * dr_r;
                    }
                }
            }
        }
        double *restrict Tr
            = t_re_out + (size_t)g * (size_t)n_modes * (size_t)n_modes;
        double *restrict Ti
            = t_im_out + (size_t)g * (size_t)n_modes * (size_t)n_modes;
        memset(Tr, 0, (size_t)n_modes * (size_t)n_modes * sizeof(double));
        memset(Ti, 0, (size_t)n_modes * (size_t)n_modes * sizeof(double));
        for (int a = 0; a < n_modes; ++a) {
            const double *restrict pr = proj_r + (size_t)a * (size_t)n_chk;
            const double *restrict pi = proj_i + (size_t)a * (size_t)n_chk;
            double *restrict tr = Tr + (size_t)a * (size_t)n_modes;
            double *restrict ti = Ti + (size_t)a * (size_t)n_modes;
            for (int q = 0; q < n_chk; ++q) {
                double pqr = pr[q], pqi = pi[q];
                const double *restrict phr = phir + (size_t)q * (size_t)n_modes;
                const double *restrict phi = phii + (size_t)q * (size_t)n_modes;
                for (int b = 0; b < n_modes; ++b) {
                    tr[b] += pqr * phr[b] - pqi * phi[b];
                    ti[b] += pqr * phi[b] + pqi * phr[b];
                }
            }
        }
        free(phir);
        free(phii);
    }
    return alloc_err ? -1 : 0;
}

void octree_l2l_to_ball_f64(
    int n_balls,
    int n_chk,
    int order_fmm,
    int order_ball,
    int kernel_code,
    double param,
    double box_radius,
    const int32_t *restrict ball_to_box,
    const double *restrict box_centers,
    const double *restrict ball_centers,
    const double *restrict ball_radii,
    const double *restrict chk_dirs,
    const double *restrict chk_wts,
    const double *restrict y_chk_mat,
    const double *restrict box_loc,
    double *restrict ball_loc,
    int n_threads
) {
    const int n_modes_fmm = (order_fmm + 1) * (order_fmm + 1);
    const int n_modes_ball = (order_ball + 1) * (order_ball + 1);
    double box_sc[MAX_ORDER + 2];
    if (kernel_code == 1) {
        spherical_in_all(order_fmm, param * box_radius, box_sc);
        for (int ell = 0; ell <= order_fmm; ++ell) {
            if (box_sc[ell] < 1e-300) box_sc[ell] = 1e-300;
        }
    } else {
        for (int ell = 0; ell <= order_fmm; ++ell) box_sc[ell] = 1.0;
    }

#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(dynamic, 4) num_threads(nt)
#endif
    for (int b = 0; b < n_balls; ++b) {
        int box = ball_to_box[b];
        const double *restrict Lb = box_loc + (size_t)box * (size_t)n_modes_fmm;
        double bx = box_centers[3 * box + 0];
        double by = box_centers[3 * box + 1];
        double bz = box_centers[3 * box + 2];
        double cx = ball_centers[3 * b + 0];
        double cy = ball_centers[3 * b + 1];
        double cz = ball_centers[3 * b + 2];
        double rad = ball_radii[b];

        double *v_chk = (double *)malloc((size_t)n_chk * sizeof(double));
        if (!v_chk) continue;
        double fval[MAX_MODES];
        for (int q = 0; q < n_chk; ++q) {
            double dx = (cx + rad * chk_dirs[3 * q + 0]) - bx;
            double dy = (cy + rad * chk_dirs[3 * q + 1]) - by;
            double dz = (cz + rad * chk_dirs[3 * q + 2]) - bz;
            eval_reg_basis_pt(
                dx, dy, dz, box_radius, order_fmm, kernel_code, param, box_sc,
                fval, NULL, NULL, NULL, 0
            );
            double acc = 0.0;
            for (int m = 0; m < n_modes_fmm; ++m) acc += fval[m] * Lb[m];
            v_chk[q] = acc * chk_wts[q];
        }
        /* For Laplace & Yukawa, on |x - c_b| = rad, reg_basis(rad * u) = Y_lm(u)
           exactly! */
        double *restrict L_ball = ball_loc + (size_t)b * (size_t)n_modes_ball;
        for (int m = 0; m < n_modes_ball; ++m) {
            const double *restrict yrow = y_chk_mat + (size_t)m * (size_t)n_chk;
            double acc = 0.0;
            for (int q = 0; q < n_chk; ++q) acc += yrow[q] * v_chk[q];
            L_ball[m] += acc;
        }
        free(v_chk);
    }
}

void octree_l2l_to_ball_c128(
    int n_balls,
    int n_chk,
    int order_fmm,
    int order_ball,
    double param,
    double box_radius,
    const int32_t *restrict ball_to_box,
    const double *restrict box_centers,
    const double *restrict ball_centers,
    const double *restrict ball_radii,
    const double *restrict chk_dirs,
    const double *restrict chk_wts,
    const double *restrict y_chk_mat,
    const double *restrict box_loc_r,
    const double *restrict box_loc_i,
    double *restrict ball_loc_r,
    double *restrict ball_loc_i,
    int n_threads
) {
    const int n_modes_fmm = (order_fmm + 1) * (order_fmm + 1);
    const int n_modes_ball = (order_ball + 1) * (order_ball + 1);
    double box_sc[MAX_ORDER + 2];
    double df = 1.0, pz = 1.0, zr = param * box_radius;
    for (int ell = 0; ell <= order_fmm; ++ell) {
        if (ell > 0) { df *= (double)(2 * ell + 1); pz *= zr; }
        box_sc[ell] = (pz / df > 1e-300) ? (pz / df) : 1e-300;
    }

#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(dynamic, 4) num_threads(nt)
#endif
    for (int b = 0; b < n_balls; ++b) {
        int box = ball_to_box[b];
        const double *restrict Lbr = box_loc_r + (size_t)box * (size_t)n_modes_fmm;
        const double *restrict Lbi = box_loc_i + (size_t)box * (size_t)n_modes_fmm;
        double bx = box_centers[3 * box + 0];
        double by = box_centers[3 * box + 1];
        double bz = box_centers[3 * box + 2];
        double cx = ball_centers[3 * b + 0];
        double cy = ball_centers[3 * b + 1];
        double cz = ball_centers[3 * b + 2];
        double rad = ball_radii[b];

        /* Use Robin combination on ball sphere if k * rad >= 2.0 */
        double krad = param * rad;
        int use_rob = (krad >= 2.0);
        double jn_r[MAX_ORDER + 2];
        spherical_jn_all(order_ball + 1, krad, jn_r);
        double inv_rad_sc_r[MAX_ORDER + 2];
        double inv_rad_sc_i[MAX_ORDER + 2];
        double dfb = 1.0, pzb = 1.0;
        for (int ell = 0; ell <= order_ball; ++ell) {
            if (ell > 0) { dfb *= (double)(2 * ell + 1); pzb *= krad; }
            double sc_b = (pzb / dfb > 1e-300) ? (pzb / dfb) : 1e-300;
            double c_r = jn_r[ell] / sc_b;
            if (!use_rob) {
                inv_rad_sc_r[ell] = 1.0 / c_r;
                inv_rad_sc_i[ell] = 0.0;
            } else {
                /* j_l'(z) = (l/z) j_l(z) - j_{l+1}(z) */
                double jlp = ((double)ell / krad) * jn_r[ell] - jn_r[ell + 1];
                double c_i = jlp / sc_b;
                double d2 = c_r * c_r + c_i * c_i;
                inv_rad_sc_r[ell] = c_r / d2;
                inv_rad_sc_i[ell] = -c_i / d2;
            }
        }

        double *vr = (double *)malloc((size_t)n_chk * sizeof(double));
        double *vi = (double *)malloc((size_t)n_chk * sizeof(double));
        if (!vr || !vi) { free(vr); free(vi); continue; }
        double fval[MAX_MODES], gx[MAX_MODES], gy[MAX_MODES], gz[MAX_MODES];
        const double inv_k = 1.0 / param;
        for (int q = 0; q < n_chk; ++q) {
            double ux = chk_dirs[3 * q + 0];
            double uy = chk_dirs[3 * q + 1];
            double uz = chk_dirs[3 * q + 2];
            double dx = (cx + rad * ux) - bx;
            double dy = (cy + rad * uy) - by;
            double dz = (cz + rad * uz) - bz;
            eval_reg_basis_pt(
                dx, dy, dz, box_radius, order_fmm, 2, param, box_sc,
                fval, gx, gy, gz, use_rob
            );
            double sr = 0.0, si = 0.0;
            if (!use_rob) {
                for (int m = 0; m < n_modes_fmm; ++m) {
                    double fv = fval[m];
                    sr += fv * Lbr[m];
                    si += fv * Lbi[m];
                }
            } else {
                double gr = 0.0, gi = 0.0;
                for (int m = 0; m < n_modes_fmm; ++m) {
                    double fv = fval[m];
                    double dn = gx[m] * ux + gy[m] * uy + gz[m] * uz;
                    sr += fv * Lbr[m];
                    si += fv * Lbi[m];
                    gr += dn * Lbr[m];
                    gi += dn * Lbi[m];
                }
                sr -= inv_k * gi;
                si += inv_k * gr;
            }
            vr[q] = sr * chk_wts[q];
            vi[q] = si * chk_wts[q];
        }
        double *restrict Lr = ball_loc_r + (size_t)b * (size_t)n_modes_ball;
        double *restrict Li = ball_loc_i + (size_t)b * (size_t)n_modes_ball;
        for (int ell = 0; ell <= order_ball; ++ell) {
            double ir = inv_rad_sc_r[ell];
            double ii = inv_rad_sc_i[ell];
            int i0 = ell * ell, i1 = (ell + 1) * (ell + 1);
            for (int m = i0; m < i1; ++m) {
                const double *restrict yrow = y_chk_mat + (size_t)m * (size_t)n_chk;
                double pr = 0.0, pi = 0.0;
                for (int q = 0; q < n_chk; ++q) {
                    double yv = yrow[q];
                    pr += yv * vr[q];
                    pi += yv * vi[q];
                }
                Lr[m] += ir * pr - ii * pi;
                Li[m] += ir * pi + ii * pr;
            }
        }
        free(vr);
        free(vi);
    }
}

void octree_leaf_l2p_pts_f64(
    int n_pts,
    int order_fmm,
    int kernel_code,
    double param,
    double box_radius,
    const int32_t *restrict pt_to_box,
    const double *restrict box_centers,
    const double *restrict px,
    const double *restrict py,
    const double *restrict pz,
    const double *restrict box_loc,
    double *restrict out,
    int n_threads
) {
    const int n_modes = (order_fmm + 1) * (order_fmm + 1);
    double box_sc[MAX_ORDER + 2];
    if (kernel_code == 1) {
        spherical_in_all(order_fmm, param * box_radius, box_sc);
        for (int ell = 0; ell <= order_fmm; ++ell) {
            if (box_sc[ell] < 1e-300) box_sc[ell] = 1e-300;
        }
    } else {
        for (int ell = 0; ell <= order_fmm; ++ell) box_sc[ell] = 1.0;
    }

#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int t = 0; t < n_pts; ++t) {
        int box = pt_to_box[t];
        const double *restrict Lb = box_loc + (size_t)box * (size_t)n_modes;
        double dx = px[t] - box_centers[3 * box + 0];
        double dy = py[t] - box_centers[3 * box + 1];
        double dz = pz[t] - box_centers[3 * box + 2];
        double fval[MAX_MODES];
        eval_reg_basis_pt(
            dx, dy, dz, box_radius, order_fmm, kernel_code, param, box_sc,
            fval, NULL, NULL, NULL, 0
        );
        double acc = 0.0;
        for (int m = 0; m < n_modes; ++m) acc += fval[m] * Lb[m];
        out[t] += acc;
    }
}

void octree_leaf_l2p_pts_c128(
    int n_pts,
    int order_fmm,
    double param,
    double box_radius,
    const int32_t *restrict pt_to_box,
    const double *restrict box_centers,
    const double *restrict px,
    const double *restrict py,
    const double *restrict pz,
    const double *restrict box_loc_r,
    const double *restrict box_loc_i,
    double *restrict out_r,
    double *restrict out_i,
    int n_threads
) {
    const int n_modes = (order_fmm + 1) * (order_fmm + 1);
    double box_sc[MAX_ORDER + 2];
    double df = 1.0, pz_v = 1.0, zr = param * box_radius;
    for (int ell = 0; ell <= order_fmm; ++ell) {
        if (ell > 0) { df *= (double)(2 * ell + 1); pz_v *= zr; }
        box_sc[ell] = (pz_v / df > 1e-300) ? (pz_v / df) : 1e-300;
    }

#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int t = 0; t < n_pts; ++t) {
        int box = pt_to_box[t];
        const double *restrict Lr = box_loc_r + (size_t)box * (size_t)n_modes;
        const double *restrict Li = box_loc_i + (size_t)box * (size_t)n_modes;
        double dx = px[t] - box_centers[3 * box + 0];
        double dy = py[t] - box_centers[3 * box + 1];
        double dz = pz[t] - box_centers[3 * box + 2];
        double fval[MAX_MODES];
        eval_reg_basis_pt(
            dx, dy, dz, box_radius, order_fmm, 2, param, box_sc,
            fval, NULL, NULL, NULL, 0
        );
        double sr = 0.0, si = 0.0;
        for (int m = 0; m < n_modes; ++m) {
            double fv = fval[m];
            sr += fv * Lr[m];
            si += fv * Li[m];
        }
        out_r[t] += sr;
        out_i[t] += si;
    }
}

void bbq_build_p2l_transfers_f64(
    int n_pairs,
    int n_b,
    int kernel_code,
    double param,
    double beta_dl,
    double gamma_sl,
    const int32_t *restrict pair_tgt,
    const int32_t *restrict pair_src,
    const int32_t *restrict pair_order,
    const int64_t *restrict pair_t_off,
    const double *restrict ball_centers,
    const double *restrict ball_radii,
    const double *restrict sx,
    const double *restrict sy,
    const double *restrict sz,
    const double *restrict snx,
    const double *restrict sny,
    const double *restrict snz,
    const double *restrict sw,
    double *restrict t_data,
    int n_threads
) {
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(dynamic, 4) num_threads(nt)
#endif
    for (int p = 0; p < n_pairs; ++p) {
        int i = pair_tgt[p];
        int j = pair_src[p];
        int ord = pair_order[p];
        int n_modes = (ord + 1) * (ord + 1);
        double cx = ball_centers[3 * i + 0];
        double cy = ball_centers[3 * i + 1];
        double cz = ball_centers[3 * i + 2];
        double rad = ball_radii[i];
        double out_sc[MAX_ORDER + 2];
        if (kernel_code == 1) {
            spherical_in_all(ord, param * rad, out_sc);
            double pref = 2.0 * param / M_PI;
            for (int ell = 0; ell <= ord; ++ell) out_sc[ell] *= pref;
        } else {
            for (int ell = 0; ell <= ord; ++ell) out_sc[ell] = 1.0;
        }
        double *restrict T = t_data + pair_t_off[p];
        memset(T, 0, (size_t)n_modes * (size_t)n_b * sizeof(double));
        int j_base = j * n_b;
        double col[MAX_MODES];
        for (int c = 0; c < n_b; ++c) {
            int s = j_base + c;
            memset(col, 0, (size_t)n_modes * sizeof(double));
            accum_outgoing_real_pt(
                sx[s] - cx, sy[s] - cy, sz[s] - cz,
                snx[s], sny[s], snz[s],
                rad, ord, kernel_code, param, out_sc,
                gamma_sl * sw[s], beta_dl * sw[s], col
            );
            for (int m = 0; m < n_modes; ++m) {
                T[(size_t)m * (size_t)n_b + (size_t)c] = col[m];
            }
        }
    }
}

void bbq_build_p2l_transfers_c128(
    int n_pairs,
    int n_b,
    double param,
    double beta_r,
    double beta_i,
    double gamma_r,
    double gamma_i,
    const int32_t *restrict pair_tgt,
    const int32_t *restrict pair_src,
    const int32_t *restrict pair_order,
    const int64_t *restrict pair_t_off,
    const double *restrict ball_centers,
    const double *restrict ball_radii,
    const double *restrict sx,
    const double *restrict sy,
    const double *restrict sz,
    const double *restrict snx,
    const double *restrict sny,
    const double *restrict snz,
    const double *restrict sw,
    double *restrict t_re,
    double *restrict t_im,
    int n_threads
) {
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(dynamic, 4) num_threads(nt)
#endif
    for (int p = 0; p < n_pairs; ++p) {
        int i = pair_tgt[p];
        int j = pair_src[p];
        int ord = pair_order[p];
        int n_modes = (ord + 1) * (ord + 1);
        double cx = ball_centers[3 * i + 0];
        double cy = ball_centers[3 * i + 1];
        double cz = ball_centers[3 * i + 2];
        double rad = ball_radii[i];
        double out_sc[MAX_ORDER + 2];
        double df = 1.0, pz = 1.0, zr = param * rad;
        for (int ell = 0; ell <= ord; ++ell) {
            if (ell > 0) { df *= (double)(2 * ell + 1); pz *= zr; }
            out_sc[ell] = param * (pz / df);
        }
        double *restrict Tr = t_re + pair_t_off[p];
        double *restrict Ti = t_im + pair_t_off[p];
        memset(Tr, 0, (size_t)n_modes * (size_t)n_b * sizeof(double));
        memset(Ti, 0, (size_t)n_modes * (size_t)n_b * sizeof(double));
        int j_base = j * n_b;
        double col_r[MAX_MODES], col_i[MAX_MODES];
        for (int c = 0; c < n_b; ++c) {
            int s = j_base + c;
            double w = sw[s];
            memset(col_r, 0, (size_t)n_modes * sizeof(double));
            memset(col_i, 0, (size_t)n_modes * sizeof(double));
            accum_outgoing_helm_pt(
                sx[s] - cx, sy[s] - cy, sz[s] - cz,
                snx[s], sny[s], snz[s],
                rad, ord, param, out_sc,
                gamma_r * w, gamma_i * w, beta_r * w, beta_i * w,
                col_r, col_i
            );
            for (int m = 0; m < n_modes; ++m) {
                Tr[(size_t)m * (size_t)n_b + (size_t)c] = col_r[m];
                Ti[(size_t)m * (size_t)n_b + (size_t)c] = col_i[m];
            }
        }
    }
}

void qbx_near_p2l_eval_f64(
    int n_targets,
    int m_up,
    int order_qbx,
    int kernel_code,
    double param,
    double beta_dl,
    double gamma_sl,
    const double *restrict tx,
    const double *restrict ty,
    const double *restrict tz,
    const double *restrict qbx_cx,
    const double *restrict qbx_cy,
    const double *restrict qbx_cz,
    const double *restrict qbx_rad,
    const int32_t *restrict near_ptr,
    const int32_t *restrict near_panels,
    const double *restrict ux,
    const double *restrict uy,
    const double *restrict uz,
    const double *restrict unx,
    const double *restrict uny,
    const double *restrict unz,
    const double *restrict usw,
    double *restrict out,
    int n_threads
) {
    const int n_modes = (order_qbx + 1) * (order_qbx + 1);
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(dynamic, 16) num_threads(nt)
#endif
    for (int t = 0; t < n_targets; ++t) {
        int ps = near_ptr[t];
        int pe = near_ptr[t + 1];
        if (ps >= pe) continue;
        double cx = qbx_cx[t], cy = qbx_cy[t], cz = qbx_cz[t];
        double rad = qbx_rad[t];
        double loc[MAX_MODES];
        memset(loc, 0, (size_t)n_modes * sizeof(double));

        double out_sc[MAX_ORDER + 2], reg_sc[MAX_ORDER + 2];
        if (kernel_code == 1) {
            spherical_in_all(order_qbx, param * rad, reg_sc);
            double pref = 2.0 * param / M_PI;
            for (int ell = 0; ell <= order_qbx; ++ell) {
                if (reg_sc[ell] < 1e-300) reg_sc[ell] = 1e-300;
                out_sc[ell] = pref * reg_sc[ell];
            }
        } else {
            for (int ell = 0; ell <= order_qbx; ++ell) {
                reg_sc[ell] = 1.0;
                out_sc[ell] = 1.0;
            }
        }

        for (int k = ps; k < pe; ++k) {
            int j_base = near_panels[k] * m_up;
            for (int c = 0; c < m_up; ++c) {
                int s = j_base + c;
                double w = usw[s];
                accum_outgoing_real_pt(
                    ux[s] - cx, uy[s] - cy, uz[s] - cz,
                    unx[s], uny[s], unz[s],
                    rad, order_qbx, kernel_code, param, out_sc,
                    gamma_sl * w, beta_dl * w, loc
                );
            }
        }
        double fval[MAX_MODES];
        eval_reg_basis_pt(
            tx[t] - cx, ty[t] - cy, tz[t] - cz,
            rad, order_qbx, kernel_code, param, reg_sc,
            fval, NULL, NULL, NULL, 0
        );
        double acc = 0.0;
        for (int m = 0; m < n_modes; ++m) acc += fval[m] * loc[m];
        out[t] += acc;
    }
}

void qbx_near_p2l_eval_c128(
    int n_targets,
    int m_up,
    int order_qbx,
    double param,
    double beta_r,
    double beta_i,
    double gamma_r,
    double gamma_i,
    const double *restrict tx,
    const double *restrict ty,
    const double *restrict tz,
    const double *restrict qbx_cx,
    const double *restrict qbx_cy,
    const double *restrict qbx_cz,
    const double *restrict qbx_rad,
    const int32_t *restrict near_ptr,
    const int32_t *restrict near_panels,
    const double *restrict ux,
    const double *restrict uy,
    const double *restrict uz,
    const double *restrict unx,
    const double *restrict uny,
    const double *restrict unz,
    const double *restrict usw_r,
    const double *restrict usw_i,
    double *restrict out_r,
    double *restrict out_i,
    int n_threads
) {
    const int n_modes = (order_qbx + 1) * (order_qbx + 1);
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(dynamic, 16) num_threads(nt)
#endif
    for (int t = 0; t < n_targets; ++t) {
        int ps = near_ptr[t];
        int pe = near_ptr[t + 1];
        if (ps >= pe) continue;
        double cx = qbx_cx[t], cy = qbx_cy[t], cz = qbx_cz[t];
        double rad = qbx_rad[t];
        double lr[MAX_MODES], li[MAX_MODES];
        memset(lr, 0, (size_t)n_modes * sizeof(double));
        memset(li, 0, (size_t)n_modes * sizeof(double));

        double out_sc[MAX_ORDER + 2], reg_sc[MAX_ORDER + 2];
        double df = 1.0, pz = 1.0, zr = param * rad;
        for (int ell = 0; ell <= order_qbx; ++ell) {
            if (ell > 0) { df *= (double)(2 * ell + 1); pz *= zr; }
            double sc = (pz / df > 1e-300) ? (pz / df) : 1e-300;
            reg_sc[ell] = sc;
            out_sc[ell] = param * sc;
        }

        for (int k = ps; k < pe; ++k) {
            int j_base = near_panels[k] * m_up;
            for (int c = 0; c < m_up; ++c) {
                int s = j_base + c;
                double wr = usw_r[s], wi = usw_i[s];
                double wsl_r = gamma_r * wr - gamma_i * wi;
                double wsl_i = gamma_r * wi + gamma_i * wr;
                double wdl_r = beta_r * wr - beta_i * wi;
                double wdl_i = beta_r * wi + beta_i * wr;
                accum_outgoing_helm_pt(
                    ux[s] - cx, uy[s] - cy, uz[s] - cz,
                    unx[s], uny[s], unz[s],
                    rad, order_qbx, param, out_sc,
                    wsl_r, wsl_i, wdl_r, wdl_i, lr, li
                );
            }
        }
        double fval[MAX_MODES];
        eval_reg_basis_pt(
            tx[t] - cx, ty[t] - cy, tz[t] - cz,
            rad, order_qbx, 2, param, reg_sc,
            fval, NULL, NULL, NULL, 0
        );
        double sr = 0.0, si = 0.0;
        for (int m = 0; m < n_modes; ++m) {
            double fv = fval[m];
            sr += fv * lr[m];
            si += fv * li[m];
        }
        out_r[t] += sr;
        out_i[t] += si;
    }
}

void bbq_target_specific_addthm_f64(
    int n_targets,
    int m_src,
    int order,
    int kernel_code,
    double param,
    double beta_dl,
    double gamma_sl,
    const double *restrict tx,
    const double *restrict ty,
    const double *restrict tz,
    const double *restrict cx_arr,
    const double *restrict cy_arr,
    const double *restrict cz_arr,
    const int32_t *restrict pan_ptr,
    const int32_t *restrict pan_idx,
    const double *restrict sx,
    const double *restrict sy,
    const double *restrict sz,
    const double *restrict snx,
    const double *restrict sny,
    const double *restrict snz,
    const double *restrict sw,
    double *restrict out,
    int64_t *restrict kernel_eval_count,
    int n_threads
) {
    const double inv_4pi = 0.07957747154594766788;
    const int has_dl = (fabs(beta_dl) > 0.0);
    const int has_sl = (fabs(gamma_sl) > 0.0);
    double inv_l[MAX_ORDER + 2];
    inv_l[0] = 0.0;
    for (int ell = 1; ell <= order; ++ell) {
        inv_l[ell] = 1.0 / (double)ell;
    }
    int64_t total_evals = 0;

#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(dynamic, 16) \
        reduction(+:total_evals) num_threads(nt)
#endif
    for (int t = 0; t < n_targets; ++t) {
        int ps = pan_ptr[t];
        int pe = pan_ptr[t + 1];
        if (ps >= pe) continue;

        double cx = cx_arr[t], cy = cy_arr[t], cz = cz_arr[t];
        double ax = tx[t] - cx, ay = ty[t] - cy, az = tz[t] - cz;
        double rx = sqrt(ax * ax + ay * ay + az * az);
        double ahx = 0.0, ahy = 0.0, ahz = 0.0;
        if (rx > 1e-15) {
            double inv_rx = 1.0 / rx;
            ahx = ax * inv_rx;
            ahy = ay * inv_rx;
            ahz = az * inv_rx;
        }

        double reg[MAX_ORDER + 2];
        if (kernel_code == 1) {
            double il_rx[MAX_ORDER + 2];
            spherical_in_all(order, param * rx, il_rx);
            double pref = param / (2.0 * M_PI * M_PI);
            for (int ell = 0; ell <= order; ++ell) {
                reg[ell] = pref * (double)(2 * ell + 1) * il_rx[ell];
            }
        }

        double acc = 0.0;
        for (int k = ps; k < pe; ++k) {
            int j_base = pan_idx[k] * m_src;
            total_evals += (int64_t)m_src;
            for (int c = 0; c < m_src; ++c) {
                int s = j_base + c;
                double bx = sx[s] - cx;
                double by = sy[s] - cy;
                double bz = sz[s] - cz;
                double ry = sqrt(bx * bx + by * by + bz * bz);
                double inv_ry = 1.0 / ry;
                double bhx = bx * inv_ry;
                double bhy = by * inv_ry;
                double bhz = bz * inv_ry;
                double mu = ahx * bhx + ahy * bhy + ahz * bhz;
                if (mu > 1.0) mu = 1.0;
                else if (mu < -1.0) mu = -1.0;

                double nu_b = 0.0, nu_perp = 0.0;
                if (has_dl) {
                    double nx = snx[s], ny = sny[s], nz = snz[s];
                    nu_b = bhx * nx + bhy * ny + bhz * nz;
                    nu_perp = (ahx * nx + ahy * ny + ahz * nz) - mu * nu_b;
                }

                double val = 0.0;
                if (kernel_code == 0) {
                    double rho = rx * inv_ry;
                    double rhol = 1.0;
                    double pl_m2 = 0.0, pl_m1 = 1.0;
                    double dpl_m2 = 0.0, dpl_m1 = 0.0;
                    double s_sl = 0.0, s_dl = 0.0;
                    for (int ell = 0; ell <= order; ++ell) {
                        double pl, dpl;
                        if (ell == 0) {
                            pl = 1.0;
                            dpl = 0.0;
                        } else if (ell == 1) {
                            pl = mu;
                            dpl = 1.0;
                        } else {
                            double c2 = (double)(2 * ell - 1);
                            pl = (c2 * mu * pl_m1 - (double)(ell - 1) * pl_m2)
                                * inv_l[ell];
                            dpl = c2 * pl_m1 + dpl_m2;
                        }
                        if (has_sl) s_sl += rhol * pl;
                        if (has_dl) {
                            s_dl += rhol * (
                                -(double)(ell + 1) * nu_b * pl + nu_perp * dpl
                            );
                        }
                        rhol *= rho;
                        pl_m2 = pl_m1;
                        pl_m1 = pl;
                        dpl_m2 = dpl_m1;
                        dpl_m1 = dpl;
                    }
                    val = (inv_4pi * inv_ry)
                        * (gamma_sl * s_sl + beta_dl * inv_ry * s_dl);
                } else {
                    double kl_ry[MAX_ORDER + 2];
                    double w = param * ry;
                    double inv_w = 1.0 / w;
                    spherical_kn_all(order + 1, w, kl_ry);
                    double pl_m2 = 0.0, pl_m1 = 1.0;
                    double dpl_m2 = 0.0, dpl_m1 = 0.0;
                    double s_sl = 0.0, s_dl = 0.0;
                    for (int ell = 0; ell <= order; ++ell) {
                        double pl, dpl;
                        if (ell == 0) {
                            pl = 1.0;
                            dpl = 0.0;
                        } else if (ell == 1) {
                            pl = mu;
                            dpl = 1.0;
                        } else {
                            double c2 = (double)(2 * ell - 1);
                            pl = (c2 * mu * pl_m1 - (double)(ell - 1) * pl_m2)
                                * inv_l[ell];
                            dpl = c2 * pl_m1 + dpl_m2;
                        }
                        double rg = reg[ell];
                        double kl = kl_ry[ell];
                        if (has_sl) s_sl += rg * kl * pl;
                        if (has_dl) {
                            double dkl = -kl_ry[ell + 1]
                                + (double)ell * inv_w * kl;
                            s_dl += rg * (
                                param * dkl * nu_b * pl
                                + inv_ry * kl * nu_perp * dpl
                            );
                        }
                        pl_m2 = pl_m1;
                        pl_m1 = pl;
                        dpl_m2 = dpl_m1;
                        dpl_m1 = dpl;
                    }
                    val = gamma_sl * s_sl + beta_dl * s_dl;
                }
                acc += val * sw[s];
            }
        }
        out[t] += acc;
    }
    if (kernel_eval_count != NULL) {
        *kernel_eval_count += total_evals;
    }
}

void bbq_target_specific_addthm_c128(
    int n_targets,
    int m_src,
    int order,
    double param,
    double beta_r,
    double beta_i,
    double gamma_r,
    double gamma_i,
    const double *restrict tx,
    const double *restrict ty,
    const double *restrict tz,
    const double *restrict cx_arr,
    const double *restrict cy_arr,
    const double *restrict cz_arr,
    const int32_t *restrict pan_ptr,
    const int32_t *restrict pan_idx,
    const double *restrict sx,
    const double *restrict sy,
    const double *restrict sz,
    const double *restrict snx,
    const double *restrict sny,
    const double *restrict snz,
    const double *restrict sw_r,
    const double *restrict sw_i,
    double *restrict out_r,
    double *restrict out_i,
    int64_t *restrict kernel_eval_count,
    int n_threads
) {
    const double inv_4pi = 0.07957747154594766788;
    const int has_dl = (fabs(beta_r) + fabs(beta_i) > 0.0);
    const int has_sl = (fabs(gamma_r) + fabs(gamma_i) > 0.0);
    double inv_l[MAX_ORDER + 2];
    inv_l[0] = 0.0;
    for (int ell = 1; ell <= order; ++ell) {
        inv_l[ell] = 1.0 / (double)ell;
    }
    int64_t total_evals = 0;

#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(dynamic, 16) \
        reduction(+:total_evals) num_threads(nt)
#endif
    for (int t = 0; t < n_targets; ++t) {
        int ps = pan_ptr[t];
        int pe = pan_ptr[t + 1];
        if (ps >= pe) continue;

        double cx = cx_arr[t], cy = cy_arr[t], cz = cz_arr[t];
        double ax = tx[t] - cx, ay = ty[t] - cy, az = tz[t] - cz;
        double rx = sqrt(ax * ax + ay * ay + az * az);
        double ahx = 0.0, ahy = 0.0, ahz = 0.0;
        if (rx > 1e-15) {
            double inv_rx = 1.0 / rx;
            ahx = ax * inv_rx;
            ahy = ay * inv_rx;
            ahz = az * inv_rx;
        }

        double jl_rx[MAX_ORDER + 2];
        double reg[MAX_ORDER + 2];
        spherical_jn_all(order, param * rx, jl_rx);
        double pref = param * inv_4pi;
        for (int ell = 0; ell <= order; ++ell) {
            reg[ell] = pref * (double)(2 * ell + 1) * jl_rx[ell];
        }

        double acc_r = 0.0, acc_i = 0.0;
        for (int k = ps; k < pe; ++k) {
            int j_base = pan_idx[k] * m_src;
            total_evals += (int64_t)m_src;
            for (int c = 0; c < m_src; ++c) {
                int s = j_base + c;
                double bx = sx[s] - cx;
                double by = sy[s] - cy;
                double bz = sz[s] - cz;
                double ry = sqrt(bx * bx + by * by + bz * bz);
                double inv_ry = 1.0 / ry;
                double bhx = bx * inv_ry;
                double bhy = by * inv_ry;
                double bhz = bz * inv_ry;
                double mu = ahx * bhx + ahy * bhy + ahz * bhz;
                if (mu > 1.0) mu = 1.0;
                else if (mu < -1.0) mu = -1.0;

                double nu_b = 0.0, nu_perp = 0.0;
                if (has_dl) {
                    double nx = snx[s], ny = sny[s], nz = snz[s];
                    nu_b = bhx * nx + bhy * ny + bhz * nz;
                    nu_perp = (ahx * nx + ahy * ny + ahz * nz) - mu * nu_b;
                }

                double w = param * ry;
                double inv_w = 1.0 / w;
                double jl_ry[MAX_ORDER + 2];
                double yl_ry[MAX_ORDER + 2];
                spherical_jn_all(order + 1, w, jl_ry);
                spherical_yn_all(order + 1, w, yl_ry);

                double pl_m2 = 0.0, pl_m1 = 1.0;
                double dpl_m2 = 0.0, dpl_m1 = 0.0;
                double sl_r = 0.0, sl_i = 0.0;
                double dl_r = 0.0, dl_i = 0.0;
                for (int ell = 0; ell <= order; ++ell) {
                    double pl, dpl;
                    if (ell == 0) {
                        pl = 1.0;
                        dpl = 0.0;
                    } else if (ell == 1) {
                        pl = mu;
                        dpl = 1.0;
                    } else {
                        double c2 = (double)(2 * ell - 1);
                        pl = (c2 * mu * pl_m1 - (double)(ell - 1) * pl_m2)
                            * inv_l[ell];
                        dpl = c2 * pl_m1 + dpl_m2;
                    }
                    double rg = reg[ell];
                    double jl = jl_ry[ell];
                    double yl = yl_ry[ell];
                    /* i * h_l^(1) = i * (j_l + i * y_l) = -y_l + i * j_l */
                    if (has_sl) {
                        sl_r += rg * (-yl) * pl;
                        sl_i += rg * jl * pl;
                    }
                    if (has_dl) {
                        double djl = -jl_ry[ell + 1] + (double)ell * inv_w * jl;
                        double dyl = -yl_ry[ell + 1] + (double)ell * inv_w * yl;
                        double cb = param * nu_b * pl;
                        double cp = inv_ry * nu_perp * dpl;
                        dl_r += rg * ((-dyl) * cb + (-yl) * cp);
                        dl_i += rg * (djl * cb + jl * cp);
                    }
                    pl_m2 = pl_m1;
                    pl_m1 = pl;
                    dpl_m2 = dpl_m1;
                    dpl_m1 = dpl;
                }

                double wr = sw_r[s], wi = sw_i[s];
                double kr = 0.0, ki = 0.0;
                if (has_sl) {
                    kr += gamma_r * sl_r - gamma_i * sl_i;
                    ki += gamma_r * sl_i + gamma_i * sl_r;
                }
                if (has_dl) {
                    kr += beta_r * dl_r - beta_i * dl_i;
                    ki += beta_r * dl_i + beta_i * dl_r;
                }
                acc_r += kr * wr - ki * wi;
                acc_i += kr * wi + ki * wr;
            }
        }
        out_r[t] += acc_r;
        out_i[t] += acc_i;
    }
    if (kernel_eval_count != NULL) {
        *kernel_eval_count += total_evals;
    }
}


void set_omp_threads_bbq_c(int32_t num_threads) {
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#else
    (void)num_threads;
#endif
}
"""

_BBQ_QUAD_EXT_C_SOURCE: str = r"""#include <math.h>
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

#define MAX_ORDER 32
#define MAX_MODES ((MAX_ORDER + 1) * (MAX_ORDER + 1))
#define MAX_Q 20
#define MAX_SINH 320

/* ---- Spherical Bessel / Modified Spherical Bessel (15-digit accurate) ---- */

static inline void lagrange_1d_eval_pt(
    int q,
    const double *gl_x,
    const double *bary_w,
    double t,
    double *l_out,
    double *d_out
) {
    int hit = -1;
    for (int j = 0; j < q; ++j) {
        if (fabs(t - gl_x[j]) < 1e-14) {
            hit = j;
            break;
        }
    }
    if (hit >= 0) {
        for (int j = 0; j < q; ++j) l_out[j] = 0.0;
        l_out[hit] = 1.0;
        if (d_out) {
            double dsum = 0.0;
            double wb = bary_w[hit];
            for (int j = 0; j < q; ++j) {
                if (j == hit) continue;
                double dj = (bary_w[j] / wb) / (gl_x[hit] - gl_x[j]);
                d_out[j] = dj;
                dsum -= dj;
            }
            d_out[hit] = dsum;
        }
        return;
    }
    double denom = 0.0;
    double tmp[MAX_Q];
    int close = 0;
    for (int j = 0; j < q; ++j) {
        double dt = t - gl_x[j];
        if (fabs(dt) < 1e-2) close = 1;
        double v = bary_w[j] / dt;
        tmp[j] = v;
        denom += v;
    }
    double inv_d = 1.0 / denom;
    for (int j = 0; j < q; ++j) l_out[j] = tmp[j] * inv_d;
    if (d_out && close) {
        /* Exact barycentric differentiation matrix product l @ D avoids
           catastrophic 1/(t - x_j) cancellation near interpolation nodes. */
        for (int j = 0; j < q; ++j) d_out[j] = 0.0;
        for (int k = 0; k < q; ++k) {
            double lk = l_out[k];
            double inv_wk = 1.0 / bary_w[k];
            double xk = gl_x[k];
            double dsum = 0.0;
            for (int j = 0; j < q; ++j) {
                if (j == k) continue;
                double dj = (bary_w[j] * inv_wk) / (xk - gl_x[j]);
                d_out[j] += lk * dj;
                dsum -= dj;
            }
            d_out[k] += lk * dsum;
        }
    } else if (d_out) {
        double d_num = 0.0;
        for (int j = 0; j < q; ++j) d_num -= tmp[j] / (t - gl_x[j]);
        double ratio = d_num * inv_d;
        for (int j = 0; j < q; ++j) {
            d_out[j] = l_out[j] * (-1.0 / (t - gl_x[j]) - ratio);
        }
    }
}

static inline int build_sinh_1d_c(
    double t0,
    double delta,
    int n_pts,
    double panel_width,
    const double *gl_n,
    const double *gw_n,
    double *t_out,
    double *w_out
) {
    double s_min = asinh((-1.0 - t0) / delta);
    double s_max = asinh((1.0 - t0) / delta);
    double cuts[16];
    int n_seg = 0;
    if (s_min < -0.25 && s_max > 0.25) {
        int n_lo = (int)ceil(-s_min / panel_width);
        int n_hi = (int)ceil(s_max / panel_width);
        if (n_lo < 1) n_lo = 1;
        if (n_hi < 1) n_hi = 1;
        if (n_lo + n_hi > 15) {
            n_lo = 7; n_hi = 7;
        }
        for (int k = 0; k < n_lo; ++k) {
            cuts[n_seg++] = s_min + (0.0 - s_min) * ((double)k / (double)n_lo);
        }
        for (int k = 0; k <= n_hi; ++k) {
            cuts[n_seg++] = 0.0 + (s_max - 0.0) * ((double)k / (double)n_hi);
        }
        n_seg -= 1;
    } else {
        int n_a = (int)ceil((s_max - s_min) / panel_width);
        if (n_a < 1) n_a = 1;
        if (n_a > 15) n_a = 15;
        for (int k = 0; k <= n_a; ++k) {
            cuts[k] = s_min + (s_max - s_min) * ((double)k / (double)n_a);
        }
        n_seg = n_a;
    }
    int pos = 0;
    for (int seg = 0; seg < n_seg; ++seg) {
        double mid = 0.5 * (cuts[seg] + cuts[seg + 1]);
        double half = 0.5 * (cuts[seg + 1] - cuts[seg]);
        for (int k = 0; k < n_pts; ++k) {
            if (pos >= MAX_SINH) break;
            double s = mid + half * gl_n[k];
            double t = t0 + delta * sinh(s);
            if (t < -1.0) t = -1.0;
            if (t > 1.0) t = 1.0;
            t_out[pos] = t;
            w_out[pos] = half * gw_n[k] * delta * cosh(s);
            pos++;
        }
    }
    return pos;
}

void bbq_closest_point_pairs_c(
    int n_pairs,
    int q,
    int n_iter,
    const double *restrict gl_x,
    const double *restrict bary_w,
    const int32_t *restrict pair_tgt,
    const int32_t *restrict pair_src,
    const double *restrict panel_nodes,
    double *restrict u_out,
    double *restrict v_out,
    double *restrict dist_out,
    double *restrict delta_out,
    int n_threads
) {
    const int n_b = q * q;
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(dynamic, 8) num_threads(nt)
#endif
    for (int p = 0; p < n_pairs; ++p) {
        int i = pair_tgt[p];
        int j = pair_src[p];
        const double *restrict pi = panel_nodes + (size_t)i * (size_t)n_b * 3;
        const double *restrict pj = panel_nodes + (size_t)j * (size_t)n_b * 3;
        double *restrict u_p = u_out + (size_t)p * (size_t)n_b;
        double *restrict v_p = v_out + (size_t)p * (size_t)n_b;
        double *restrict d_p = dist_out + (size_t)p * (size_t)n_b;
        double *restrict del_p = delta_out + (size_t)p * (size_t)n_b;

        for (int a = 0; a < n_b; ++a) {
            double xa = pi[3 * a + 0];
            double ya = pi[3 * a + 1];
            double za = pi[3 * a + 2];
            int best = 0;
            double best_d2 = 1e300;
            for (int b = 0; b < n_b; ++b) {
                double dx = xa - pj[3 * b + 0];
                double dy = ya - pj[3 * b + 1];
                double dz = za - pj[3 * b + 2];
                double d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < best_d2) { best_d2 = d2; best = b; }
            }
            double u = gl_x[best / q];
            double v = gl_x[best % q];

            double lu[MAX_Q], du[MAX_Q], lv[MAX_Q], dv[MAX_Q];
            double yx = 0.0, yy = 0.0, yz = 0.0;
            double dux = 0.0, duy = 0.0, duz = 0.0;
            double dvx = 0.0, dvy = 0.0, dvz = 0.0;

            for (int it = 0; it < n_iter; ++it) {
                lagrange_1d_eval_pt(q, gl_x, bary_w, u, lu, du);
                lagrange_1d_eval_pt(q, gl_x, bary_w, v, lv, dv);
                yx = yy = yz = 0.0;
                dux = duy = duz = 0.0;
                dvx = dvy = dvz = 0.0;
                for (int m = 0; m < q; ++m) {
                    double lm = lu[m], dm = du[m];
                    double tx = 0.0, ty = 0.0, tz = 0.0;
                    double tdx = 0.0, tdy = 0.0, tdz = 0.0;
                    for (int n = 0; n < q; ++n) {
                        int idx = m * q + n;
                        double ln = lv[n], dn = dv[n];
                        double px = pj[3 * idx + 0];
                        double py = pj[3 * idx + 1];
                        double pz = pj[3 * idx + 2];
                        tx += ln * px; ty += ln * py; tz += ln * pz;
                        tdx += dn * px; tdy += dn * py; tdz += dn * pz;
                    }
                    yx += lm * tx; yy += lm * ty; yz += lm * tz;
                    dux += dm * tx; duy += dm * ty; duz += dm * tz;
                    dvx += lm * tdx; dvy += lm * tdy; dvz += lm * tdz;
                }
                double rx = yx - xa, ry = yy - ya, rz = yz - za;
                double g11 = dux * dux + duy * duy + duz * duz;
                double g12 = dux * dvx + duy * dvy + duz * dvz;
                double g22 = dvx * dvx + dvy * dvy + dvz * dvz;
                double rhs1 = -(dux * rx + duy * ry + duz * rz);
                double rhs2 = -(dvx * rx + dvy * ry + dvz * rz);
                int u_fix = ((u <= -1.0 + 1e-13) && (rhs1 < 0.0)) ||
                            ((u >=  1.0 - 1e-13) && (rhs1 > 0.0));
                int v_fix = ((v <= -1.0 + 1e-13) && (rhs2 < 0.0)) ||
                            ((v >=  1.0 - 1e-13) && (rhs2 > 0.0));
                double det = g11 * g22 - g12 * g12;
                double su = 0.0, sv = 0.0;
                if (u_fix && v_fix) {
                    su = 0.0; sv = 0.0;
                } else if (u_fix) {
                    sv = (g22 > 1e-30) ? (rhs2 / g22) : 0.0;
                } else if (v_fix) {
                    su = (g11 > 1e-30) ? (rhs1 / g11) : 0.0;
                } else if (det > 1e-30) {
                    su = (g22 * rhs1 - g12 * rhs2) / det;
                    sv = (-g12 * rhs1 + g11 * rhs2) / det;
                }
                double un = u + su;
                double vn = v + sv;
                if (un < -1.0) un = -1.0;
                if (un >  1.0) un =  1.0;
                if (vn < -1.0) vn = -1.0;
                if (vn >  1.0) vn =  1.0;
                double step = fabs(un - u) + fabs(vn - v);
                u = un; v = vn;
                if (step < 1e-13) break;
            }
            /* Final metric evaluation at converged (u, v) */
            lagrange_1d_eval_pt(q, gl_x, bary_w, u, lu, du);
            lagrange_1d_eval_pt(q, gl_x, bary_w, v, lv, dv);
            yx = yy = yz = 0.0;
            dux = duy = duz = 0.0;
            dvx = dvy = dvz = 0.0;
            for (int m = 0; m < q; ++m) {
                double lm = lu[m], dm = du[m];
                double tx = 0.0, ty = 0.0, tz = 0.0;
                double tdx = 0.0, tdy = 0.0, tdz = 0.0;
                for (int n = 0; n < q; ++n) {
                    int idx = m * q + n;
                    double ln = lv[n], dn = dv[n];
                    double px = pj[3 * idx + 0];
                    double py = pj[3 * idx + 1];
                    double pz = pj[3 * idx + 2];
                    tx += ln * px; ty += ln * py; tz += ln * pz;
                    tdx += dn * px; tdy += dn * py; tdz += dn * pz;
                }
                yx += lm * tx; yy += lm * ty; yz += lm * tz;
                dux += dm * tx; duy += dm * ty; duz += dm * tz;
                dvx += lm * tdx; dvy += lm * tdy; dvz += lm * tdz;
            }
            double rx = xa - yx, ry = ya - yy, rz = za - yz;
            double dist = sqrt(rx * rx + ry * ry + rz * rz);
            double g11 = dux * dux + duy * duy + duz * duz;
            double g12 = dux * dvx + duy * dvy + duz * dvz;
            double g22 = dvx * dvx + dvy * dvy + dvz * dvz;
            double disc = (g11 - g22) * (g11 - g22) + 4.0 * g12 * g12;
            if (disc < 0.0) disc = 0.0;
            double lmax = 0.5 * (g11 + g22 + sqrt(disc));
            if (lmax < 1e-30) lmax = 1e-30;
            double smax = sqrt(lmax);
            u_p[a] = u;
            v_p[a] = v;
            d_p[a] = dist;
            del_p[a] = dist / smax;
        }
    }
}

static inline double eval_kernel_f64(
    double dx,
    double dy,
    double dz,
    double nx,
    double ny,
    double nz,
    int kernel_code,
    double param,
    double beta_dl,
    double gamma_sl
) {
    double r2 = dx * dx + dy * dy + dz * dz;
    if (r2 <= 1e-28) return 0.0;
    double inv_r = 1.0 / sqrt(r2);
    double inv_r2 = 1.0 / r2;
    const double inv_4pi = 0.0795774715459476678844;
    double val = 0.0;
    if (kernel_code == 0) {
        if (gamma_sl != 0.0) val += gamma_sl * inv_4pi * inv_r;
        if (beta_dl != 0.0) {
            double ndot = dx * nx + dy * ny + dz * nz;
            val += beta_dl * inv_4pi * ndot * inv_r * inv_r2;
        }
    } else {
        double r = r2 * inv_r;
        double kr = param * r;
        double em = exp(-kr) * inv_4pi * inv_r;
        if (gamma_sl != 0.0) val += gamma_sl * em;
        if (beta_dl != 0.0) {
            double ndot = dx * nx + dy * ny + dz * nz;
            val += beta_dl * em * (1.0 + kr) * ndot * inv_r2;
        }
    }
    return val;
}

static inline void eval_kernel_c128(
    double dx,
    double dy,
    double dz,
    double nx,
    double ny,
    double nz,
    double param,
    double beta_r,
    double beta_i,
    double gamma_r,
    double gamma_i,
    double *out_r,
    double *out_i
) {
    double r2 = dx * dx + dy * dy + dz * dz;
    if (r2 <= 1e-28) { *out_r = 0.0; *out_i = 0.0; return; }
    double inv_r = 1.0 / sqrt(r2);
    double inv_r2 = 1.0 / r2;
    double r = r2 * inv_r;
    double kr = param * r;
    double cs = cos(kr);
    double sn = sin(kr);
    const double inv_4pi = 0.0795774715459476678844;
    double sc = inv_4pi * inv_r;
    double vr = 0.0, vi = 0.0;
    if (gamma_r != 0.0 || gamma_i != 0.0) {
        double sr = sc * cs, si = sc * sn;
        vr += gamma_r * sr - gamma_i * si;
        vi += gamma_r * si + gamma_i * sr;
    }
    if (beta_r != 0.0 || beta_i != 0.0) {
        double ndot = dx * nx + dy * ny + dz * nz;
        double df = sc * ndot * inv_r2;
        double dr = df * (cs + kr * sn);
        double di = df * (sn - kr * cs);
        vr += beta_r * dr - beta_i * di;
        vi += beta_r * di + beta_i * dr;
    }
    *out_r = vr;
    *out_i = vi;
}

void bbq_self_apply_f64(
    int n_panels,
    int q,
    int n_tris,
    int kernel_code,
    double param,
    double beta_dl,
    double gamma_sl,
    const int32_t *restrict tri_tgt_node,
    const int32_t *restrict tri_is_u_perp,
    const int32_t *restrict tri_n_rad,
    const int32_t *restrict tri_n_psi,
    const int64_t *restrict tri_lp_off,
    const int64_t *restrict tri_lpar_off,
    const int64_t *restrict tri_w_off,
    const double *restrict all_l_perp,
    const double *restrict all_d_perp,
    const double *restrict all_l_par,
    const double *restrict all_d_par,
    const double *restrict all_w_tri,
    const double *restrict panel_nodes,
    const double *restrict density,
    double *restrict out,
    int n_threads
) {
    const int n_b = q * q;
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int p = 0; p < n_panels; ++p) {
        const double *restrict pn = panel_nodes + (size_t)p * (size_t)n_b * 3;
        const double *restrict sp = density + (size_t)p * (size_t)n_b;
        double *restrict yp = out + (size_t)p * (size_t)n_b;

        for (int t = 0; t < n_tris; ++t) {
            int a = tri_tgt_node[t];
            int is_u = tri_is_u_perp[t];
            int n_rad = tri_n_rad[t];
            int n_psi = tri_n_psi[t];
            const double *restrict lp = all_l_perp + tri_lp_off[t];
            const double *restrict dp = all_d_perp + tri_lp_off[t];
            const double *restrict lpar = all_l_par + tri_lpar_off[t];
            const double *restrict dpar = all_d_par + tri_lpar_off[t];
            const double *restrict wtri = all_w_tri + tri_w_off[t];

            double xa = pn[3 * a + 0];
            double ya = pn[3 * a + 1];
            double za = pn[3 * a + 2];
            double acc = 0.0;

            for (int r = 0; r < n_rad; ++r) {
                const double *restrict lr = lp + (size_t)r * (size_t)q;
                const double *restrict dr = dp + (size_t)r * (size_t)q;
                double gx_l[MAX_Q], gy_l[MAX_Q], gz_l[MAX_Q];
                double gx_d[MAX_Q], gy_d[MAX_Q], gz_d[MAX_Q];
                double sig_l[MAX_Q];
                for (int b = 0; b < q; ++b) {
                    double lx = 0.0, ly = 0.0, lz = 0.0;
                    double dpx = 0.0, dpy = 0.0, dpz = 0.0;
                    double sl = 0.0;
                    for (int k = 0; k < q; ++k) {
                        int idx = is_u ? (k * q + b) : (b * q + k);
                        double lk = lr[k], dk = dr[k];
                        double px = pn[3 * idx + 0];
                        double py = pn[3 * idx + 1];
                        double pz = pn[3 * idx + 2];
                        lx += lk * px; ly += lk * py; lz += lk * pz;
                        dpx += dk * px; dpy += dk * py; dpz += dk * pz;
                        sl += lk * sp[idx];
                    }
                    gx_l[b] = lx; gy_l[b] = ly; gz_l[b] = lz;
                    gx_d[b] = dpx; gy_d[b] = dpy; gz_d[b] = dpz;
                    sig_l[b] = sl;
                }
                for (int s = 0; s < n_psi; ++s) {
                    const double *restrict lq
                        = lpar + ((size_t)r * (size_t)n_psi + (size_t)s) * (size_t)q;
                    const double *restrict dq
                        = dpar + ((size_t)r * (size_t)n_psi + (size_t)s) * (size_t)q;
                    double yx = 0.0, yy = 0.0, yz = 0.0;
                    double d1x = 0.0, d1y = 0.0, d1z = 0.0;
                    double d2x = 0.0, d2y = 0.0, d2z = 0.0;
                    double sig_q = 0.0;
                    for (int b = 0; b < q; ++b) {
                        double lb = lq[b], db = dq[b];
                        yx += lb * gx_l[b]; yy += lb * gy_l[b]; yz += lb * gz_l[b];
                        d1x += lb * gx_d[b];
                        d1y += lb * gy_d[b];
                        d1z += lb * gz_d[b];
                        d2x += db * gx_l[b];
                        d2y += db * gy_l[b];
                        d2z += db * gz_l[b];
                        sig_q += lb * sig_l[b];
                    }
                    double cx, cy, cz;
                    if (is_u) {
                        cx = d1y * d2z - d1z * d2y;
                        cy = d1z * d2x - d1x * d2z;
                        cz = d1x * d2y - d1y * d2x;
                    } else {
                        cx = d2y * d1z - d2z * d1y;
                        cy = d2z * d1x - d2x * d1z;
                        cz = d2x * d1y - d2y * d1x;
                    }
                    double jac = sqrt(cx * cx + cy * cy + cz * cz);
                    double inv_j = (jac > 1e-30) ? (1.0 / jac) : 0.0;
                    double kv = eval_kernel_f64(
                        xa - yx, ya - yy, za - yz,
                        cx * inv_j, cy * inv_j, cz * inv_j,
                        kernel_code, param, beta_dl, gamma_sl
                    );
                    acc += kv * wtri[(size_t)r * (size_t)n_psi
                        + (size_t)s] * jac * sig_q;
                }
            }
            yp[a] += acc;
        }
    }
}

void bbq_self_apply_c128(
    int n_panels,
    int q,
    int n_tris,
    double param,
    double beta_r,
    double beta_i,
    double gamma_r,
    double gamma_i,
    const int32_t *restrict tri_tgt_node,
    const int32_t *restrict tri_is_u_perp,
    const int32_t *restrict tri_n_rad,
    const int32_t *restrict tri_n_psi,
    const int64_t *restrict tri_lp_off,
    const int64_t *restrict tri_lpar_off,
    const int64_t *restrict tri_w_off,
    const double *restrict all_l_perp,
    const double *restrict all_d_perp,
    const double *restrict all_l_par,
    const double *restrict all_d_par,
    const double *restrict all_w_tri,
    const double *restrict panel_nodes,
    const double *restrict dens_r,
    const double *restrict dens_i,
    double *restrict out_r,
    double *restrict out_i,
    int n_threads
) {
    const int n_b = q * q;
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int p = 0; p < n_panels; ++p) {
        const double *restrict pn = panel_nodes + (size_t)p * (size_t)n_b * 3;
        const double *restrict spr = dens_r + (size_t)p * (size_t)n_b;
        const double *restrict spi = dens_i + (size_t)p * (size_t)n_b;
        double *restrict ypr = out_r + (size_t)p * (size_t)n_b;
        double *restrict ypi = out_i + (size_t)p * (size_t)n_b;

        for (int t = 0; t < n_tris; ++t) {
            int a = tri_tgt_node[t];
            int is_u = tri_is_u_perp[t];
            int n_rad = tri_n_rad[t];
            int n_psi = tri_n_psi[t];
            const double *restrict lp = all_l_perp + tri_lp_off[t];
            const double *restrict dp = all_d_perp + tri_lp_off[t];
            const double *restrict lpar = all_l_par + tri_lpar_off[t];
            const double *restrict dpar = all_d_par + tri_lpar_off[t];
            const double *restrict wtri = all_w_tri + tri_w_off[t];

            double xa = pn[3 * a + 0];
            double ya = pn[3 * a + 1];
            double za = pn[3 * a + 2];
            double acc_r = 0.0, acc_i = 0.0;

            for (int r = 0; r < n_rad; ++r) {
                const double *restrict lr = lp + (size_t)r * (size_t)q;
                const double *restrict dr = dp + (size_t)r * (size_t)q;
                double gx_l[MAX_Q], gy_l[MAX_Q], gz_l[MAX_Q];
                double gx_d[MAX_Q], gy_d[MAX_Q], gz_d[MAX_Q];
                double sr_l[MAX_Q], si_l[MAX_Q];
                for (int b = 0; b < q; ++b) {
                    double lx = 0.0, ly = 0.0, lz = 0.0;
                    double dpx = 0.0, dpy = 0.0, dpz = 0.0;
                    double slr = 0.0, sli = 0.0;
                    for (int k = 0; k < q; ++k) {
                        int idx = is_u ? (k * q + b) : (b * q + k);
                        double lk = lr[k], dk = dr[k];
                        double px = pn[3 * idx + 0];
                        double py = pn[3 * idx + 1];
                        double pz = pn[3 * idx + 2];
                        lx += lk * px; ly += lk * py; lz += lk * pz;
                        dpx += dk * px; dpy += dk * py; dpz += dk * pz;
                        slr += lk * spr[idx];
                        sli += lk * spi[idx];
                    }
                    gx_l[b] = lx; gy_l[b] = ly; gz_l[b] = lz;
                    gx_d[b] = dpx; gy_d[b] = dpy; gz_d[b] = dpz;
                    sr_l[b] = slr; si_l[b] = sli;
                }
                for (int s = 0; s < n_psi; ++s) {
                    const double *restrict lq
                        = lpar + ((size_t)r * (size_t)n_psi + (size_t)s) * (size_t)q;
                    const double *restrict dq
                        = dpar + ((size_t)r * (size_t)n_psi + (size_t)s) * (size_t)q;
                    double yx = 0.0, yy = 0.0, yz = 0.0;
                    double d1x = 0.0, d1y = 0.0, d1z = 0.0;
                    double d2x = 0.0, d2y = 0.0, d2z = 0.0;
                    double sq_r = 0.0, sq_i = 0.0;
                    for (int b = 0; b < q; ++b) {
                        double lb = lq[b], db = dq[b];
                        yx += lb * gx_l[b]; yy += lb * gy_l[b]; yz += lb * gz_l[b];
                        d1x += lb * gx_d[b];
                        d1y += lb * gy_d[b];
                        d1z += lb * gz_d[b];
                        d2x += db * gx_l[b];
                        d2y += db * gy_l[b];
                        d2z += db * gz_l[b];
                        sq_r += lb * sr_l[b]; sq_i += lb * si_l[b];
                    }
                    double cx, cy, cz;
                    if (is_u) {
                        cx = d1y * d2z - d1z * d2y;
                        cy = d1z * d2x - d1x * d2z;
                        cz = d1x * d2y - d1y * d2x;
                    } else {
                        cx = d2y * d1z - d2z * d1y;
                        cy = d2z * d1x - d2x * d1z;
                        cz = d2x * d1y - d2y * d1x;
                    }
                    double jac = sqrt(cx * cx + cy * cy + cz * cz);
                    double inv_j = (jac > 1e-30) ? (1.0 / jac) : 0.0;
                    double kr_v, ki_v;
                    eval_kernel_c128(
                        xa - yx, ya - yy, za - yz,
                        cx * inv_j, cy * inv_j, cz * inv_j,
                        param, beta_r, beta_i, gamma_r, gamma_i,
                        &kr_v, &ki_v
                    );
                    double wt = wtri[(size_t)r * (size_t)n_psi + (size_t)s] * jac;
                    acc_r += wt * (kr_v * sq_r - ki_v * sq_i);
                    acc_i += wt * (kr_v * sq_i + ki_v * sq_r);
                }
            }
            ypr[a] += acc_r;
            ypi[a] += acc_i;
        }
    }
}

void bbq_build_self_blocks_f64(
    int n_panels,
    int q,
    int n_tris,
    int kernel_code,
    double param,
    double beta_dl,
    double gamma_sl,
    const int32_t *restrict tri_tgt_node,
    const int32_t *restrict tri_is_u_perp,
    const int32_t *restrict tri_n_rad,
    const int32_t *restrict tri_n_psi,
    const int64_t *restrict tri_lp_off,
    const int64_t *restrict tri_lpar_off,
    const int64_t *restrict tri_w_off,
    const double *restrict all_l_perp,
    const double *restrict all_d_perp,
    const double *restrict all_l_par,
    const double *restrict all_d_par,
    const double *restrict all_w_tri,
    const double *restrict panel_nodes,
    double *restrict self_blocks,
    int n_threads
) {
    const int n_b = q * q;
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int p = 0; p < n_panels; ++p) {
        const double *restrict pn = panel_nodes + (size_t)p * (size_t)n_b * 3;
        double *restrict blk = self_blocks + (size_t)p * (size_t)n_b * (size_t)n_b;
        memset(blk, 0, (size_t)n_b * (size_t)n_b * sizeof(double));

        for (int t = 0; t < n_tris; ++t) {
            int a = tri_tgt_node[t];
            int is_u = tri_is_u_perp[t];
            int n_rad = tri_n_rad[t];
            int n_psi = tri_n_psi[t];
            const double *restrict lp = all_l_perp + tri_lp_off[t];
            const double *restrict dp = all_d_perp + tri_lp_off[t];
            const double *restrict lpar = all_l_par + tri_lpar_off[t];
            const double *restrict dpar = all_d_par + tri_lpar_off[t];
            const double *restrict wtri = all_w_tri + tri_w_off[t];

            double xa = pn[3 * a + 0];
            double ya = pn[3 * a + 1];
            double za = pn[3 * a + 2];
            double *restrict row = blk + (size_t)a * (size_t)n_b;

            for (int r = 0; r < n_rad; ++r) {
                const double *restrict lr = lp + (size_t)r * (size_t)q;
                const double *restrict dr = dp + (size_t)r * (size_t)q;
                double gx_l[MAX_Q], gy_l[MAX_Q], gz_l[MAX_Q];
                double gx_d[MAX_Q], gy_d[MAX_Q], gz_d[MAX_Q];
                for (int b = 0; b < q; ++b) {
                    double lx = 0.0, ly = 0.0, lz = 0.0;
                    double dpx = 0.0, dpy = 0.0, dpz = 0.0;
                    for (int k = 0; k < q; ++k) {
                        int idx = is_u ? (k * q + b) : (b * q + k);
                        double lk = lr[k], dk = dr[k];
                        double px = pn[3 * idx + 0];
                        double py = pn[3 * idx + 1];
                        double pz = pn[3 * idx + 2];
                        lx += lk * px; ly += lk * py; lz += lk * pz;
                        dpx += dk * px; dpy += dk * py; dpz += dk * pz;
                    }
                    gx_l[b] = lx; gy_l[b] = ly; gz_l[b] = lz;
                    gx_d[b] = dpx; gy_d[b] = dpy; gz_d[b] = dpz;
                }
                double c_par[MAX_Q];
                for (int b = 0; b < q; ++b) c_par[b] = 0.0;
                for (int s = 0; s < n_psi; ++s) {
                    const double *restrict lq
                        = lpar + ((size_t)r * (size_t)n_psi + (size_t)s) * (size_t)q;
                    const double *restrict dq
                        = dpar + ((size_t)r * (size_t)n_psi + (size_t)s) * (size_t)q;
                    double yx = 0.0, yy = 0.0, yz = 0.0;
                    double d1x = 0.0, d1y = 0.0, d1z = 0.0;
                    double d2x = 0.0, d2y = 0.0, d2z = 0.0;
                    for (int b = 0; b < q; ++b) {
                        double lb = lq[b], db = dq[b];
                        yx += lb * gx_l[b]; yy += lb * gy_l[b]; yz += lb * gz_l[b];
                        d1x += lb * gx_d[b];
                        d1y += lb * gy_d[b];
                        d1z += lb * gz_d[b];
                        d2x += db * gx_l[b];
                        d2y += db * gy_l[b];
                        d2z += db * gz_l[b];
                    }
                    double cx, cy, cz;
                    if (is_u) {
                        cx = d1y * d2z - d1z * d2y;
                        cy = d1z * d2x - d1x * d2z;
                        cz = d1x * d2y - d1y * d2x;
                    } else {
                        cx = d2y * d1z - d2z * d1y;
                        cy = d2z * d1x - d2x * d1z;
                        cz = d2x * d1y - d2y * d1x;
                    }
                    double jac = sqrt(cx * cx + cy * cy + cz * cz);
                    double inv_j = (jac > 1e-30) ? (1.0 / jac) : 0.0;
                    double kw = eval_kernel_f64(
                        xa - yx, ya - yy, za - yz,
                        cx * inv_j, cy * inv_j, cz * inv_j,
                        kernel_code, param, beta_dl, gamma_sl
                    ) * wtri[(size_t)r * (size_t)n_psi + (size_t)s] * jac;
                    for (int b = 0; b < q; ++b) c_par[b] += kw * lq[b];
                }
                if (is_u) {
                    for (int k = 0; k < q; ++k) {
                        double lk = lr[k];
                        for (int b = 0; b < q; ++b) row[k * q + b] += lk * c_par[b];
                    }
                } else {
                    for (int b = 0; b < q; ++b) {
                        double cb = c_par[b];
                        for (int k = 0; k < q; ++k) row[b * q + k] += lr[k] * cb;
                    }
                }
            }
        }
    }
}

void bbq_build_self_blocks_c128(
    int n_panels,
    int q,
    int n_tris,
    double param,
    double beta_r,
    double beta_i,
    double gamma_r,
    double gamma_i,
    const int32_t *restrict tri_tgt_node,
    const int32_t *restrict tri_is_u_perp,
    const int32_t *restrict tri_n_rad,
    const int32_t *restrict tri_n_psi,
    const int64_t *restrict tri_lp_off,
    const int64_t *restrict tri_lpar_off,
    const int64_t *restrict tri_w_off,
    const double *restrict all_l_perp,
    const double *restrict all_d_perp,
    const double *restrict all_l_par,
    const double *restrict all_d_par,
    const double *restrict all_w_tri,
    const double *restrict panel_nodes,
    double *restrict self_re,
    double *restrict self_im,
    int n_threads
) {
    const int n_b = q * q;
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int p = 0; p < n_panels; ++p) {
        const double *restrict pn = panel_nodes + (size_t)p * (size_t)n_b * 3;
        double *restrict blkr = self_re + (size_t)p * (size_t)n_b * (size_t)n_b;
        double *restrict blki = self_im + (size_t)p * (size_t)n_b * (size_t)n_b;
        memset(blkr, 0, (size_t)n_b * (size_t)n_b * sizeof(double));
        memset(blki, 0, (size_t)n_b * (size_t)n_b * sizeof(double));

        for (int t = 0; t < n_tris; ++t) {
            int a = tri_tgt_node[t];
            int is_u = tri_is_u_perp[t];
            int n_rad = tri_n_rad[t];
            int n_psi = tri_n_psi[t];
            const double *restrict lp = all_l_perp + tri_lp_off[t];
            const double *restrict dp = all_d_perp + tri_lp_off[t];
            const double *restrict lpar = all_l_par + tri_lpar_off[t];
            const double *restrict dpar = all_d_par + tri_lpar_off[t];
            const double *restrict wtri = all_w_tri + tri_w_off[t];

            double xa = pn[3 * a + 0];
            double ya = pn[3 * a + 1];
            double za = pn[3 * a + 2];
            double *restrict rowr = blkr + (size_t)a * (size_t)n_b;
            double *restrict rowi = blki + (size_t)a * (size_t)n_b;

            for (int r = 0; r < n_rad; ++r) {
                const double *restrict lr = lp + (size_t)r * (size_t)q;
                const double *restrict dr = dp + (size_t)r * (size_t)q;
                double gx_l[MAX_Q], gy_l[MAX_Q], gz_l[MAX_Q];
                double gx_d[MAX_Q], gy_d[MAX_Q], gz_d[MAX_Q];
                for (int b = 0; b < q; ++b) {
                    double lx = 0.0, ly = 0.0, lz = 0.0;
                    double dpx = 0.0, dpy = 0.0, dpz = 0.0;
                    for (int k = 0; k < q; ++k) {
                        int idx = is_u ? (k * q + b) : (b * q + k);
                        double lk = lr[k], dk = dr[k];
                        double px = pn[3 * idx + 0];
                        double py = pn[3 * idx + 1];
                        double pz = pn[3 * idx + 2];
                        lx += lk * px; ly += lk * py; lz += lk * pz;
                        dpx += dk * px; dpy += dk * py; dpz += dk * pz;
                    }
                    gx_l[b] = lx; gy_l[b] = ly; gz_l[b] = lz;
                    gx_d[b] = dpx; gy_d[b] = dpy; gz_d[b] = dpz;
                }
                double cpr[MAX_Q], cpi[MAX_Q];
                for (int b = 0; b < q; ++b) { cpr[b] = 0.0; cpi[b] = 0.0; }
                for (int s = 0; s < n_psi; ++s) {
                    const double *restrict lq
                        = lpar + ((size_t)r * (size_t)n_psi + (size_t)s) * (size_t)q;
                    const double *restrict dq
                        = dpar + ((size_t)r * (size_t)n_psi + (size_t)s) * (size_t)q;
                    double yx = 0.0, yy = 0.0, yz = 0.0;
                    double d1x = 0.0, d1y = 0.0, d1z = 0.0;
                    double d2x = 0.0, d2y = 0.0, d2z = 0.0;
                    for (int b = 0; b < q; ++b) {
                        double lb = lq[b], db = dq[b];
                        yx += lb * gx_l[b]; yy += lb * gy_l[b]; yz += lb * gz_l[b];
                        d1x += lb * gx_d[b];
                        d1y += lb * gy_d[b];
                        d1z += lb * gz_d[b];
                        d2x += db * gx_l[b];
                        d2y += db * gy_l[b];
                        d2z += db * gz_l[b];
                    }
                    double cx, cy, cz;
                    if (is_u) {
                        cx = d1y * d2z - d1z * d2y;
                        cy = d1z * d2x - d1x * d2z;
                        cz = d1x * d2y - d1y * d2x;
                    } else {
                        cx = d2y * d1z - d2z * d1y;
                        cy = d2z * d1x - d2x * d1z;
                        cz = d2x * d1y - d2y * d1x;
                    }
                    double jac = sqrt(cx * cx + cy * cy + cz * cz);
                    double inv_j = (jac > 1e-30) ? (1.0 / jac) : 0.0;
                    double kr_v, ki_v;
                    eval_kernel_c128(
                        xa - yx, ya - yy, za - yz,
                        cx * inv_j, cy * inv_j, cz * inv_j,
                        param, beta_r, beta_i, gamma_r, gamma_i,
                        &kr_v, &ki_v
                    );
                    double wt = wtri[(size_t)r * (size_t)n_psi + (size_t)s] * jac;
                    double kwr = kr_v * wt, kwi = ki_v * wt;
                    for (int b = 0; b < q; ++b) {
                        cpr[b] += kwr * lq[b];
                        cpi[b] += kwi * lq[b];
                    }
                }
                if (is_u) {
                    for (int k = 0; k < q; ++k) {
                        double lk = lr[k];
                        for (int b = 0; b < q; ++b) {
                            rowr[k * q + b] += lk * cpr[b];
                            rowi[k * q + b] += lk * cpi[b];
                        }
                    }
                } else {
                    for (int b = 0; b < q; ++b) {
                        double cr = cpr[b], ci = cpi[b];
                        for (int k = 0; k < q; ++k) {
                            rowr[b * q + k] += lr[k] * cr;
                            rowi[b * q + k] += lr[k] * ci;
                        }
                    }
                }
            }
        }
    }
}

void bbq_touching_sinh_apply_f64(
    int n_panels,
    int q,
    int n_sinh,
    double sinh_pw,
    int kernel_code,
    double param,
    double beta_dl,
    double gamma_sl,
    const double *restrict gl_x,
    const double *restrict bary_w,
    const double *restrict gl_n,
    const double *restrict gw_n,
    const int32_t *restrict task_ptr,
    const int32_t *restrict task_tgt_local,
    const int32_t *restrict task_src_panel,
    const double *restrict task_u0,
    const double *restrict task_v0,
    const double *restrict task_delta,
    const double *restrict panel_nodes,
    const double *restrict density,
    double *restrict out,
    int64_t *restrict keval_count_out,
    int n_threads
) {
    const int n_b = q * q;
    int64_t total_kevals = 0;
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(dynamic, 2) \
        reduction(+:total_kevals) num_threads(nt)
#endif
    for (int i = 0; i < n_panels; ++i) {
        int ts = task_ptr[i];
        int te = task_ptr[i + 1];
        if (ts >= te) continue;
        const double *restrict pi = panel_nodes + (size_t)i * (size_t)n_b * 3;
        double *restrict yi = out + (size_t)i * (size_t)n_b;

        for (int k = ts; k < te; ++k) {
            int a = task_tgt_local[k];
            int j = task_src_panel[k];
            double xa = pi[3 * a + 0];
            double ya = pi[3 * a + 1];
            double za = pi[3 * a + 2];
            const double *restrict pj = panel_nodes + (size_t)j * (size_t)n_b * 3;
            const double *restrict sj = density + (size_t)j * (size_t)n_b;

            double uq[MAX_SINH], wu[MAX_SINH], vq[MAX_SINH], wv[MAX_SINH];
            double del = task_delta[k];
            if (del < 1e-6) del = 1e-6;
            int nu
                = build_sinh_1d_c(task_u0[k], del, n_sinh, sinh_pw, gl_n, gw_n, uq,
                    wu);
            int nv
                = build_sinh_1d_c(task_v0[k], del, n_sinh, sinh_pw, gl_n, gw_n, vq,
                    wv);
            total_kevals += (int64_t)nu * (int64_t)nv;

            double lv_all[MAX_SINH * MAX_Q];
            double dv_all[MAX_SINH * MAX_Q];
            for (int iv = 0; iv < nv; ++iv) {
                lagrange_1d_eval_pt(
                    q, gl_x, bary_w, vq[iv],
                    lv_all + iv * q, dv_all + iv * q
                );
            }

            double acc = 0.0;
            for (int iu = 0; iu < nu; ++iu) {
                double lu[MAX_Q], du[MAX_Q];
                lagrange_1d_eval_pt(q, gl_x, bary_w, uq[iu], lu, du);
                double gx_l[MAX_Q], gy_l[MAX_Q], gz_l[MAX_Q];
                double gx_d[MAX_Q], gy_d[MAX_Q], gz_d[MAX_Q];
                double sig_l[MAX_Q];
                for (int b = 0; b < q; ++b) {
                    double lx = 0.0, ly = 0.0, lz = 0.0;
                    double dpx = 0.0, dpy = 0.0, dpz = 0.0;
                    double sl = 0.0;
                    for (int m = 0; m < q; ++m) {
                        int idx = m * q + b;
                        double lm = lu[m], dm = du[m];
                        double px = pj[3 * idx + 0];
                        double py = pj[3 * idx + 1];
                        double pz = pj[3 * idx + 2];
                        lx += lm * px; ly += lm * py; lz += lm * pz;
                        dpx += dm * px; dpy += dm * py; dpz += dm * pz;
                        sl += lm * sj[idx];
                    }
                    gx_l[b] = lx; gy_l[b] = ly; gz_l[b] = lz;
                    gx_d[b] = dpx; gy_d[b] = dpy; gz_d[b] = dpz;
                    sig_l[b] = sl;
                }
                double w_iu = wu[iu];
                for (int iv = 0; iv < nv; ++iv) {
                    const double *lv = lv_all + iv * q;
                    const double *dv = dv_all + iv * q;
                    double yx = 0.0, yy = 0.0, yz = 0.0;
                    double d1x = 0.0, d1y = 0.0, d1z = 0.0;
                    double d2x = 0.0, d2y = 0.0, d2z = 0.0;
                    double sig_q = 0.0;
                    for (int b = 0; b < q; ++b) {
                        double lb = lv[b], db = dv[b];
                        yx += lb * gx_l[b]; yy += lb * gy_l[b]; yz += lb * gz_l[b];
                        d1x += lb * gx_d[b];
                        d1y += lb * gy_d[b];
                        d1z += lb * gz_d[b];
                        d2x += db * gx_l[b];
                        d2y += db * gy_l[b];
                        d2z += db * gz_l[b];
                        sig_q += lb * sig_l[b];
                    }
                    double cx = d1y * d2z - d1z * d2y;
                    double cy = d1z * d2x - d1x * d2z;
                    double cz = d1x * d2y - d1y * d2x;
                    double jac = sqrt(cx * cx + cy * cy + cz * cz);
                    double inv_j = (jac > 1e-30) ? (1.0 / jac) : 0.0;
                    double kv = eval_kernel_f64(
                        xa - yx, ya - yy, za - yz,
                        cx * inv_j, cy * inv_j, cz * inv_j,
                        kernel_code, param, beta_dl, gamma_sl
                    );
                    acc += kv * (w_iu * wv[iv] * jac) * sig_q;
                }
            }
            yi[a] += acc;
        }
    }
    if (keval_count_out) *keval_count_out += total_kevals;
}

void bbq_touching_sinh_apply_c128(
    int n_panels,
    int q,
    int n_sinh,
    double sinh_pw,
    double param,
    double beta_r,
    double beta_i,
    double gamma_r,
    double gamma_i,
    const double *restrict gl_x,
    const double *restrict bary_w,
    const double *restrict gl_n,
    const double *restrict gw_n,
    const int32_t *restrict task_ptr,
    const int32_t *restrict task_tgt_local,
    const int32_t *restrict task_src_panel,
    const double *restrict task_u0,
    const double *restrict task_v0,
    const double *restrict task_delta,
    const double *restrict panel_nodes,
    const double *restrict dens_r,
    const double *restrict dens_i,
    double *restrict out_r,
    double *restrict out_i,
    int64_t *restrict keval_count_out,
    int n_threads
) {
    const int n_b = q * q;
    int64_t total_kevals = 0;
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(dynamic, 2) \
        reduction(+:total_kevals) num_threads(nt)
#endif
    for (int i = 0; i < n_panels; ++i) {
        int ts = task_ptr[i];
        int te = task_ptr[i + 1];
        if (ts >= te) continue;
        const double *restrict pi = panel_nodes + (size_t)i * (size_t)n_b * 3;
        double *restrict yir = out_r + (size_t)i * (size_t)n_b;
        double *restrict yii = out_i + (size_t)i * (size_t)n_b;

        for (int k = ts; k < te; ++k) {
            int a = task_tgt_local[k];
            int j = task_src_panel[k];
            double xa = pi[3 * a + 0];
            double ya = pi[3 * a + 1];
            double za = pi[3 * a + 2];
            const double *restrict pj = panel_nodes + (size_t)j * (size_t)n_b * 3;
            const double *restrict sjr = dens_r + (size_t)j * (size_t)n_b;
            const double *restrict sji = dens_i + (size_t)j * (size_t)n_b;

            double uq[MAX_SINH], wu[MAX_SINH], vq[MAX_SINH], wv[MAX_SINH];
            double del = task_delta[k];
            if (del < 1e-6) del = 1e-6;
            int nu
                = build_sinh_1d_c(task_u0[k], del, n_sinh, sinh_pw, gl_n, gw_n, uq,
                    wu);
            int nv
                = build_sinh_1d_c(task_v0[k], del, n_sinh, sinh_pw, gl_n, gw_n, vq,
                    wv);
            total_kevals += (int64_t)nu * (int64_t)nv;

            double lv_all[MAX_SINH * MAX_Q];
            double dv_all[MAX_SINH * MAX_Q];
            for (int iv = 0; iv < nv; ++iv) {
                lagrange_1d_eval_pt(
                    q, gl_x, bary_w, vq[iv],
                    lv_all + iv * q, dv_all + iv * q
                );
            }

            double acc_r = 0.0, acc_i = 0.0;
            for (int iu = 0; iu < nu; ++iu) {
                double lu[MAX_Q], du[MAX_Q];
                lagrange_1d_eval_pt(q, gl_x, bary_w, uq[iu], lu, du);
                double gx_l[MAX_Q], gy_l[MAX_Q], gz_l[MAX_Q];
                double gx_d[MAX_Q], gy_d[MAX_Q], gz_d[MAX_Q];
                double sr_l[MAX_Q], si_l[MAX_Q];
                for (int b = 0; b < q; ++b) {
                    double lx = 0.0, ly = 0.0, lz = 0.0;
                    double dpx = 0.0, dpy = 0.0, dpz = 0.0;
                    double slr = 0.0, sli = 0.0;
                    for (int m = 0; m < q; ++m) {
                        int idx = m * q + b;
                        double lm = lu[m], dm = du[m];
                        double px = pj[3 * idx + 0];
                        double py = pj[3 * idx + 1];
                        double pz = pj[3 * idx + 2];
                        lx += lm * px; ly += lm * py; lz += lm * pz;
                        dpx += dm * px; dpy += dm * py; dpz += dm * pz;
                        slr += lm * sjr[idx];
                        sli += lm * sji[idx];
                    }
                    gx_l[b] = lx; gy_l[b] = ly; gz_l[b] = lz;
                    gx_d[b] = dpx; gy_d[b] = dpy; gz_d[b] = dpz;
                    sr_l[b] = slr; si_l[b] = sli;
                }
                double w_iu = wu[iu];
                for (int iv = 0; iv < nv; ++iv) {
                    const double *lv = lv_all + iv * q;
                    const double *dv = dv_all + iv * q;
                    double yx = 0.0, yy = 0.0, yz = 0.0;
                    double d1x = 0.0, d1y = 0.0, d1z = 0.0;
                    double d2x = 0.0, d2y = 0.0, d2z = 0.0;
                    double sq_r = 0.0, sq_i = 0.0;
                    for (int b = 0; b < q; ++b) {
                        double lb = lv[b], db = dv[b];
                        yx += lb * gx_l[b]; yy += lb * gy_l[b]; yz += lb * gz_l[b];
                        d1x += lb * gx_d[b];
                        d1y += lb * gy_d[b];
                        d1z += lb * gz_d[b];
                        d2x += db * gx_l[b];
                        d2y += db * gy_l[b];
                        d2z += db * gz_l[b];
                        sq_r += lb * sr_l[b]; sq_i += lb * si_l[b];
                    }
                    double cx = d1y * d2z - d1z * d2y;
                    double cy = d1z * d2x - d1x * d2z;
                    double cz = d1x * d2y - d1y * d2x;
                    double jac = sqrt(cx * cx + cy * cy + cz * cz);
                    double inv_j = (jac > 1e-30) ? (1.0 / jac) : 0.0;
                    double kr_v, ki_v;
                    eval_kernel_c128(
                        xa - yx, ya - yy, za - yz,
                        cx * inv_j, cy * inv_j, cz * inv_j,
                        param, beta_r, beta_i, gamma_r, gamma_i,
                        &kr_v, &ki_v
                    );
                    double wt = w_iu * wv[iv] * jac;
                    acc_r += wt * (kr_v * sq_r - ki_v * sq_i);
                    acc_i += wt * (kr_v * sq_i + ki_v * sq_r);
                }
            }
            yir[a] += acc_r;
            yii[a] += acc_i;
        }
    }
    if (keval_count_out) *keval_count_out += total_kevals;
}

void bbq_build_pair_blocks_f64(
    int n_pairs,
    int q,
    int q_mid,
    int n_sinh,
    double sinh_pw,
    double delta_sinh_cut,
    double delta_mid_cut,
    int kernel_code,
    double param,
    double beta_dl,
    double gamma_sl,
    const double *restrict gl_x,
    const double *restrict bary_w,
    const double *restrict gl_n,
    const double *restrict gw_n,
    const int32_t *restrict pair_tgt,
    const int32_t *restrict pair_src,
    const double *restrict pair_u0,
    const double *restrict pair_v0,
    const double *restrict pair_delta,
    const double *restrict panel_nodes,
    const double *restrict panel_normals,
    const double *restrict panel_weights,
    const double *restrict mid_nodes,
    const double *restrict mid_normals,
    const double *restrict mid_weights,
    const double *restrict mid_l1d,
    double *restrict blocks_out,
    int n_threads
) {
    const int n_b = q * q;
    const int m_mid = q_mid * q_mid;
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(dynamic, 4) num_threads(nt)
#endif
    for (int p = 0; p < n_pairs; ++p) {
        int i = pair_tgt[p];
        int j = pair_src[p];
        const double *restrict pi = panel_nodes + (size_t)i * (size_t)n_b * 3;
        const double *restrict pj = panel_nodes + (size_t)j * (size_t)n_b * 3;
        const double *restrict nj = panel_normals + (size_t)j * (size_t)n_b * 3;
        const double *restrict wj = panel_weights + (size_t)j * (size_t)n_b;
        const double *restrict mj = mid_nodes + (size_t)j * (size_t)m_mid * 3;
        const double *restrict mnj = mid_normals + (size_t)j * (size_t)m_mid * 3;
        const double *restrict mwj = mid_weights + (size_t)j * (size_t)m_mid;
        double *restrict blk = blocks_out + (size_t)p * (size_t)n_b * (size_t)n_b;
        const double *restrict u0_p = pair_u0 + (size_t)p * (size_t)n_b;
        const double *restrict v0_p = pair_v0 + (size_t)p * (size_t)n_b;
        const double *restrict del_p = pair_delta + (size_t)p * (size_t)n_b;

        for (int a = 0; a < n_b; ++a) {
            double xa = pi[3 * a + 0];
            double ya = pi[3 * a + 1];
            double za = pi[3 * a + 2];
            double *restrict row = blk + (size_t)a * (size_t)n_b;
            double del = del_p[a];

            if (del >= delta_mid_cut) {
                for (int b = 0; b < n_b; ++b) {
                    row[b] = eval_kernel_f64(
                        xa - pj[3 * b + 0], ya - pj[3 * b + 1], za - pj[3 * b + 2],
                        nj[3 * b + 0], nj[3 * b + 1], nj[3 * b + 2],
                        kernel_code, param, beta_dl, gamma_sl
                    ) * wj[b];
                }
            } else if (del >= delta_sinh_cut) {
                /* Separable contraction from mid_nodes (q_mid x q_mid) -> (q x q) */
                double tmp[MAX_Q * MAX_Q];
                memset(row, 0, (size_t)n_b * sizeof(double));
                for (int iu = 0; iu < q_mid; ++iu) {
                    for (int b = 0; b < q; ++b) tmp[b] = 0.0;
                    for (int iv = 0; iv < q_mid; ++iv) {
                        int m_idx = iu * q_mid + iv;
                        double kw = eval_kernel_f64(
                            xa - mj[3 * m_idx + 0], ya - mj[3 * m_idx + 1],
                                za - mj[3 * m_idx + 2],
                            mnj[3 * m_idx + 0], mnj[3 * m_idx + 1],
                                mnj[3 * m_idx + 2],
                            kernel_code, param, beta_dl, gamma_sl
                        ) * mwj[m_idx];
                        const double *restrict lv = mid_l1d + (size_t)iv * (size_t)q;
                        for (int b = 0; b < q; ++b) tmp[b] += kw * lv[b];
                    }
                    const double *restrict lu = mid_l1d + (size_t)iu * (size_t)q;
                    for (int k = 0; k < q; ++k) {
                        double lk = lu[k];
                        for (int b = 0; b < q; ++b) row[k * q + b] += lk * tmp[b];
                    }
                }
            } else {
                /* Exact separable sinh-graded quadrature */
                memset(row, 0, (size_t)n_b * sizeof(double));
                if (del < 1e-6) del = 1e-6;
                double uq[MAX_SINH], wu[MAX_SINH], vq[MAX_SINH], wv[MAX_SINH];
                int nu
                    = build_sinh_1d_c(u0_p[a], del, n_sinh, sinh_pw, gl_n, gw_n,
                        uq, wu);
                int nv
                    = build_sinh_1d_c(v0_p[a], del, n_sinh, sinh_pw, gl_n, gw_n,
                        vq, wv);
                double lv_all[MAX_SINH * MAX_Q];
                double dv_all[MAX_SINH * MAX_Q];
                for (int iv = 0; iv < nv; ++iv) {
                    lagrange_1d_eval_pt(
                        q, gl_x, bary_w, vq[iv],
                        lv_all + iv * q, dv_all + iv * q
                    );
                }
                for (int iu = 0; iu < nu; ++iu) {
                    double lu[MAX_Q], du[MAX_Q];
                    lagrange_1d_eval_pt(q, gl_x, bary_w, uq[iu], lu, du);
                    double gx_l[MAX_Q], gy_l[MAX_Q], gz_l[MAX_Q];
                    double gx_d[MAX_Q], gy_d[MAX_Q], gz_d[MAX_Q];
                    for (int b = 0; b < q; ++b) {
                        double lx = 0.0, ly = 0.0, lz = 0.0;
                        double dpx = 0.0, dpy = 0.0, dpz = 0.0;
                        for (int m = 0; m < q; ++m) {
                            int idx = m * q + b;
                            double lm = lu[m], dm = du[m];
                            double px = pj[3 * idx + 0];
                            double py = pj[3 * idx + 1];
                            double pz = pj[3 * idx + 2];
                            lx += lm * px; ly += lm * py; lz += lm * pz;
                            dpx += dm * px; dpy += dm * py; dpz += dm * pz;
                        }
                        gx_l[b] = lx; gy_l[b] = ly; gz_l[b] = lz;
                        gx_d[b] = dpx; gy_d[b] = dpy; gz_d[b] = dpz;
                    }
                    double c_v[MAX_Q];
                    for (int b = 0; b < q; ++b) c_v[b] = 0.0;
                    double w_iu = wu[iu];
                    for (int iv = 0; iv < nv; ++iv) {
                        const double *lv = lv_all + iv * q;
                        const double *dv = dv_all + iv * q;
                        double yx = 0.0, yy = 0.0, yz = 0.0;
                        double d1x = 0.0, d1y = 0.0, d1z = 0.0;
                        double d2x = 0.0, d2y = 0.0, d2z = 0.0;
                        for (int b = 0; b < q; ++b) {
                            double lb = lv[b], db = dv[b];
                            yx += lb * gx_l[b];
                            yy += lb * gy_l[b];
                            yz += lb * gz_l[b];
                            d1x += lb * gx_d[b];
                            d1y += lb * gy_d[b];
                            d1z += lb * gz_d[b];
                            d2x += db * gx_l[b];
                            d2y += db * gy_l[b];
                            d2z += db * gz_l[b];
                        }
                        double cx = d1y * d2z - d1z * d2y;
                        double cy = d1z * d2x - d1x * d2z;
                        double cz = d1x * d2y - d1y * d2x;
                        double jac = sqrt(cx * cx + cy * cy + cz * cz);
                        double inv_j = (jac > 1e-30) ? (1.0 / jac) : 0.0;
                        double kw = eval_kernel_f64(
                            xa - yx, ya - yy, za - yz,
                            cx * inv_j, cy * inv_j, cz * inv_j,
                            kernel_code, param, beta_dl, gamma_sl
                        ) * (w_iu * wv[iv] * jac);
                        for (int b = 0; b < q; ++b) c_v[b] += kw * lv[b];
                    }
                    for (int m = 0; m < q; ++m) {
                        double lm = lu[m];
                        for (int b = 0; b < q; ++b) row[m * q + b] += lm * c_v[b];
                    }
                }
            }
        }
    }
}

void bbq_build_pair_blocks_c128(
    int n_pairs,
    int q,
    int q_mid,
    int n_sinh,
    double sinh_pw,
    double delta_sinh_cut,
    double delta_mid_cut,
    double param,
    double beta_r,
    double beta_i,
    double gamma_r,
    double gamma_i,
    const double *restrict gl_x,
    const double *restrict bary_w,
    const double *restrict gl_n,
    const double *restrict gw_n,
    const int32_t *restrict pair_tgt,
    const int32_t *restrict pair_src,
    const double *restrict pair_u0,
    const double *restrict pair_v0,
    const double *restrict pair_delta,
    const double *restrict panel_nodes,
    const double *restrict panel_normals,
    const double *restrict panel_weights,
    const double *restrict mid_nodes,
    const double *restrict mid_normals,
    const double *restrict mid_weights,
    const double *restrict mid_l1d,
    double *restrict blocks_re,
    double *restrict blocks_im,
    int n_threads
) {
    const int n_b = q * q;
    const int m_mid = q_mid * q_mid;
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(dynamic, 4) num_threads(nt)
#endif
    for (int p = 0; p < n_pairs; ++p) {
        int i = pair_tgt[p];
        int j = pair_src[p];
        const double *restrict pi = panel_nodes + (size_t)i * (size_t)n_b * 3;
        const double *restrict pj = panel_nodes + (size_t)j * (size_t)n_b * 3;
        const double *restrict nj = panel_normals + (size_t)j * (size_t)n_b * 3;
        const double *restrict wj = panel_weights + (size_t)j * (size_t)n_b;
        const double *restrict mj = mid_nodes + (size_t)j * (size_t)m_mid * 3;
        const double *restrict mnj = mid_normals + (size_t)j * (size_t)m_mid * 3;
        const double *restrict mwj = mid_weights + (size_t)j * (size_t)m_mid;
        double *restrict blkr = blocks_re + (size_t)p * (size_t)n_b * (size_t)n_b;
        double *restrict blki = blocks_im + (size_t)p * (size_t)n_b * (size_t)n_b;
        const double *restrict u0_p = pair_u0 + (size_t)p * (size_t)n_b;
        const double *restrict v0_p = pair_v0 + (size_t)p * (size_t)n_b;
        const double *restrict del_p = pair_delta + (size_t)p * (size_t)n_b;

        for (int a = 0; a < n_b; ++a) {
            double xa = pi[3 * a + 0];
            double ya = pi[3 * a + 1];
            double za = pi[3 * a + 2];
            double *restrict rowr = blkr + (size_t)a * (size_t)n_b;
            double *restrict rowi = blki + (size_t)a * (size_t)n_b;
            double del = del_p[a];

            if (del >= delta_mid_cut) {
                for (int b = 0; b < n_b; ++b) {
                    double kr_v, ki_v;
                    eval_kernel_c128(
                        xa - pj[3 * b + 0], ya - pj[3 * b + 1], za - pj[3 * b + 2],
                        nj[3 * b + 0], nj[3 * b + 1], nj[3 * b + 2],
                        param, beta_r, beta_i, gamma_r, gamma_i,
                        &kr_v, &ki_v
                    );
                    rowr[b] = kr_v * wj[b];
                    rowi[b] = ki_v * wj[b];
                }
            } else if (del >= delta_sinh_cut) {
                double tmpr[MAX_Q], tmpi[MAX_Q];
                memset(rowr, 0, (size_t)n_b * sizeof(double));
                memset(rowi, 0, (size_t)n_b * sizeof(double));
                for (int iu = 0; iu < q_mid; ++iu) {
                    for (int b = 0; b < q; ++b) { tmpr[b] = 0.0; tmpi[b] = 0.0; }
                    for (int iv = 0; iv < q_mid; ++iv) {
                        int m_idx = iu * q_mid + iv;
                        double kr_v, ki_v;
                        eval_kernel_c128(
                            xa - mj[3 * m_idx + 0], ya - mj[3 * m_idx + 1],
                                za - mj[3 * m_idx + 2],
                            mnj[3 * m_idx + 0], mnj[3 * m_idx + 1],
                                mnj[3 * m_idx + 2],
                            param, beta_r, beta_i, gamma_r, gamma_i,
                            &kr_v, &ki_v
                        );
                        double kwr = kr_v * mwj[m_idx];
                        double kwi = ki_v * mwj[m_idx];
                        const double *restrict lv = mid_l1d + (size_t)iv * (size_t)q;
                        for (int b = 0; b < q; ++b) {
                            tmpr[b] += kwr * lv[b];
                            tmpi[b] += kwi * lv[b];
                        }
                    }
                    const double *restrict lu = mid_l1d + (size_t)iu * (size_t)q;
                    for (int k = 0; k < q; ++k) {
                        double lk = lu[k];
                        for (int b = 0; b < q; ++b) {
                            rowr[k * q + b] += lk * tmpr[b];
                            rowi[k * q + b] += lk * tmpi[b];
                        }
                    }
                }
            } else {
                memset(rowr, 0, (size_t)n_b * sizeof(double));
                memset(rowi, 0, (size_t)n_b * sizeof(double));
                if (del < 1e-6) del = 1e-6;
                double uq[MAX_SINH], wu[MAX_SINH], vq[MAX_SINH], wv[MAX_SINH];
                int nu
                    = build_sinh_1d_c(u0_p[a], del, n_sinh, sinh_pw, gl_n, gw_n,
                        uq, wu);
                int nv
                    = build_sinh_1d_c(v0_p[a], del, n_sinh, sinh_pw, gl_n, gw_n,
                        vq, wv);
                double lv_all[MAX_SINH * MAX_Q];
                double dv_all[MAX_SINH * MAX_Q];
                for (int iv = 0; iv < nv; ++iv) {
                    lagrange_1d_eval_pt(
                        q, gl_x, bary_w, vq[iv],
                        lv_all + iv * q, dv_all + iv * q
                    );
                }
                for (int iu = 0; iu < nu; ++iu) {
                    double lu[MAX_Q], du[MAX_Q];
                    lagrange_1d_eval_pt(q, gl_x, bary_w, uq[iu], lu, du);
                    double gx_l[MAX_Q], gy_l[MAX_Q], gz_l[MAX_Q];
                    double gx_d[MAX_Q], gy_d[MAX_Q], gz_d[MAX_Q];
                    for (int b = 0; b < q; ++b) {
                        double lx = 0.0, ly = 0.0, lz = 0.0;
                        double dpx = 0.0, dpy = 0.0, dpz = 0.0;
                        for (int m = 0; m < q; ++m) {
                            int idx = m * q + b;
                            double lm = lu[m], dm = du[m];
                            double px = pj[3 * idx + 0];
                            double py = pj[3 * idx + 1];
                            double pz = pj[3 * idx + 2];
                            lx += lm * px; ly += lm * py; lz += lm * pz;
                            dpx += dm * px; dpy += dm * py; dpz += dm * pz;
                        }
                        gx_l[b] = lx; gy_l[b] = ly; gz_l[b] = lz;
                        gx_d[b] = dpx; gy_d[b] = dpy; gz_d[b] = dpz;
                    }
                    double cvr[MAX_Q], cvi[MAX_Q];
                    for (int b = 0; b < q; ++b) { cvr[b] = 0.0; cvi[b] = 0.0; }
                    double w_iu = wu[iu];
                    for (int iv = 0; iv < nv; ++iv) {
                        const double *lv = lv_all + iv * q;
                        const double *dv = dv_all + iv * q;
                        double yx = 0.0, yy = 0.0, yz = 0.0;
                        double d1x = 0.0, d1y = 0.0, d1z = 0.0;
                        double d2x = 0.0, d2y = 0.0, d2z = 0.0;
                        for (int b = 0; b < q; ++b) {
                            double lb = lv[b], db = dv[b];
                            yx += lb * gx_l[b];
                            yy += lb * gy_l[b];
                            yz += lb * gz_l[b];
                            d1x += lb * gx_d[b];
                            d1y += lb * gy_d[b];
                            d1z += lb * gz_d[b];
                            d2x += db * gx_l[b];
                            d2y += db * gy_l[b];
                            d2z += db * gz_l[b];
                        }
                        double cx = d1y * d2z - d1z * d2y;
                        double cy = d1z * d2x - d1x * d2z;
                        double cz = d1x * d2y - d1y * d2x;
                        double jac = sqrt(cx * cx + cy * cy + cz * cz);
                        double inv_j = (jac > 1e-30) ? (1.0 / jac) : 0.0;
                        double kr_v, ki_v;
                        eval_kernel_c128(
                            xa - yx, ya - yy, za - yz,
                            cx * inv_j, cy * inv_j, cz * inv_j,
                            param, beta_r, beta_i, gamma_r, gamma_i,
                            &kr_v, &ki_v
                        );
                        double wt = w_iu * wv[iv] * jac;
                        double kwr = kr_v * wt, kwi = ki_v * wt;
                        for (int b = 0; b < q; ++b) {
                            cvr[b] += kwr * lv[b];
                            cvi[b] += kwi * lv[b];
                        }
                    }
                    for (int m = 0; m < q; ++m) {
                        double lm = lu[m];
                        for (int b = 0; b < q; ++b) {
                            rowr[m * q + b] += lm * cvr[b];
                            rowi[m * q + b] += lm * cvi[b];
                        }
                    }
                }
            }
        }
    }
}

void bbq_rrqr_compress_blocks_f64(
    int n_blocks,
    int n_b,
    int max_k,
    double tol,
    const int32_t *restrict do_compress,
    const double *restrict ref_norms,
    const double *restrict blocks,
    int32_t *restrict out_ranks,
    double *restrict out_u,
    double *restrict out_v,
    int n_threads
) {
    const int64_t blk_sz = (int64_t)n_b * (int64_t)n_b;
    const int64_t uv_stride = (int64_t)n_b * (int64_t)max_k;
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel num_threads(nt)
#endif
    {
        double *R = (double *)malloc((size_t)blk_sz * sizeof(double));
        double *Q = (double *)malloc((size_t)uv_stride * sizeof(double));
        double *V = (double *)malloc((size_t)uv_stride * sizeof(double));
        double *col_n2 = (double *)malloc((size_t)n_b * sizeof(double));
        double *qvec = (double *)malloc((size_t)n_b * sizeof(double));
        double *vrow = (double *)malloc((size_t)n_b * sizeof(double));
        int ok = (R && Q && V && col_n2 && qvec && vrow);

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 4)
#endif
        for (int p = 0; p < n_blocks; ++p) {
            if (!ok || !do_compress[p] || max_k <= 0) {
                out_ranks[p] = -1;
                continue;
            }
            const double thresh = tol * ref_norms[p];
            const double thresh2 = thresh * thresh;
            const double *src = blocks + (int64_t)p * blk_sz;
            memcpy(R, src, (size_t)blk_sz * sizeof(double));

            for (int j = 0; j < n_b; ++j) col_n2[j] = 0.0;
            double frob2 = 0.0;
            for (int r = 0; r < n_b; ++r) {
                const double *row = R + (int64_t)r * n_b;
                for (int j = 0; j < n_b; ++j) {
                    double v = row[j];
                    col_n2[j] += v * v;
                }
            }
            for (int j = 0; j < n_b; ++j) frob2 += col_n2[j];
            if (frob2 <= thresh2) {
                out_ranks[p] = 0;
                continue;
            }

            int k_found = -1;
            for (int k = 0; k < max_k; ++k) {
                int piv = 0;
                double max_c = col_n2[0];
                for (int j = 1; j < n_b; ++j) {
                    if (col_n2[j] > max_c) {
                        max_c = col_n2[j];
                        piv = j;
                    }
                }
                if (max_c <= 1e-300) {
                    k_found = k;
                    break;
                }
                double inv_n = 1.0 / sqrt(max_c);
                for (int r = 0; r < n_b; ++r) {
                    qvec[r] = R[(int64_t)r * n_b + piv] * inv_n;
                }
                /* Re-orthogonalize against previous Q columns */
                for (int s = 0; s < k; ++s) {
                    const double *qs = Q + (int64_t)s * n_b;
                    double dot = 0.0;
                    for (int r = 0; r < n_b; ++r) dot += qs[r] * qvec[r];
                    for (int r = 0; r < n_b; ++r) qvec[r] -= dot * qs[r];
                }
                double qn2 = 0.0;
                for (int r = 0; r < n_b; ++r) qn2 += qvec[r] * qvec[r];
                if (qn2 <= 1e-300) {
                    k_found = k;
                    break;
                }
                double inv_qn = 1.0 / sqrt(qn2);
                double *qk = Q + (int64_t)k * n_b;
                for (int r = 0; r < n_b; ++r) {
                    double val = qvec[r] * inv_qn;
                    qvec[r] = val;
                    qk[r] = val;
                }

                /* vrow = qvec^T @ R */
                for (int j = 0; j < n_b; ++j) vrow[j] = 0.0;
                for (int r = 0; r < n_b; ++r) {
                    double qr = qvec[r];
                    const double *row = R + (int64_t)r * n_b;
                    for (int j = 0; j < n_b; ++j) vrow[j] += qr * row[j];
                }
                memcpy(V + (int64_t)k * n_b, vrow, (size_t)n_b * sizeof(double));

                /* Rank-1 update R -= qvec * vrow^T and exact column norms */
                for (int j = 0; j < n_b; ++j) col_n2[j] = 0.0;
                for (int r = 0; r < n_b; ++r) {
                    double qr = qvec[r];
                    double *row = R + (int64_t)r * n_b;
                    for (int j = 0; j < n_b; ++j) {
                        double nv = row[j] - qr * vrow[j];
                        row[j] = nv;
                        col_n2[j] += nv * nv;
                    }
                }
                frob2 = 0.0;
                for (int j = 0; j < n_b; ++j) frob2 += col_n2[j];
                if (frob2 <= thresh2) {
                    k_found = k + 1;
                    break;
                }
            }

            if (k_found < 0) {
                out_ranks[p] = -1;
            } else {
                out_ranks[p] = k_found;
                if (k_found > 0) {
                    double *dst_u = out_u + (int64_t)p * uv_stride;
                    double *dst_v = out_v + (int64_t)p * uv_stride;
                    /* Pack U as row-major (n_b, k_found) */
                    for (int r = 0; r < n_b; ++r) {
                        double *ur = dst_u + (int64_t)r * k_found;
                        for (int s = 0; s < k_found; ++s) {
                            ur[s] = Q[(int64_t)s * n_b + r];
                        }
                    }
                    memcpy(
                        dst_v,
                        V,
                        (size_t)((int64_t)k_found * n_b) * sizeof(double)
                    );
                }
            }
        }
        free(R);
        free(Q);
        free(V);
        free(col_n2);
        free(qvec);
        free(vrow);
    }
}

void bbq_rrqr_compress_blocks_c128(
    int n_blocks,
    int n_b,
    int max_k,
    double tol,
    const int32_t *restrict do_compress,
    const double *restrict ref_norms,
    const double *restrict blocks_r,
    const double *restrict blocks_i,
    int32_t *restrict out_ranks,
    double *restrict out_ur,
    double *restrict out_ui,
    double *restrict out_vr,
    double *restrict out_vi,
    int n_threads
) {
    const int64_t blk_sz = (int64_t)n_b * (int64_t)n_b;
    const int64_t uv_stride = (int64_t)n_b * (int64_t)max_k;
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel num_threads(nt)
#endif
    {
        double *Rr = (double *)malloc((size_t)blk_sz * sizeof(double));
        double *Ri = (double *)malloc((size_t)blk_sz * sizeof(double));
        double *Qr = (double *)malloc((size_t)uv_stride * sizeof(double));
        double *Qi = (double *)malloc((size_t)uv_stride * sizeof(double));
        double *Vr = (double *)malloc((size_t)uv_stride * sizeof(double));
        double *Vi = (double *)malloc((size_t)uv_stride * sizeof(double));
        double *col_n2 = (double *)malloc((size_t)n_b * sizeof(double));
        double *qvr = (double *)malloc((size_t)n_b * sizeof(double));
        double *qvi = (double *)malloc((size_t)n_b * sizeof(double));
        double *vrr = (double *)malloc((size_t)n_b * sizeof(double));
        double *vri = (double *)malloc((size_t)n_b * sizeof(double));
        int ok = (
            Rr && Ri && Qr && Qi && Vr && Vi && col_n2 && qvr && qvi && vrr && vri
        );

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 4)
#endif
        for (int p = 0; p < n_blocks; ++p) {
            if (!ok || !do_compress[p] || max_k <= 0) {
                out_ranks[p] = -1;
                continue;
            }
            const double thresh = tol * ref_norms[p];
            const double thresh2 = thresh * thresh;
            size_t bbytes = (size_t)blk_sz * sizeof(double);
            memcpy(Rr, blocks_r + (int64_t)p * blk_sz, bbytes);
            memcpy(Ri, blocks_i + (int64_t)p * blk_sz, bbytes);

            for (int j = 0; j < n_b; ++j) col_n2[j] = 0.0;
            for (int r = 0; r < n_b; ++r) {
                const double *rr = Rr + (int64_t)r * n_b;
                const double *ri = Ri + (int64_t)r * n_b;
                for (int j = 0; j < n_b; ++j) {
                    col_n2[j] += rr[j] * rr[j] + ri[j] * ri[j];
                }
            }
            double frob2 = 0.0;
            for (int j = 0; j < n_b; ++j) frob2 += col_n2[j];
            if (frob2 <= thresh2) {
                out_ranks[p] = 0;
                continue;
            }

            int k_found = -1;
            for (int k = 0; k < max_k; ++k) {
                int piv = 0;
                double max_c = col_n2[0];
                for (int j = 1; j < n_b; ++j) {
                    if (col_n2[j] > max_c) {
                        max_c = col_n2[j];
                        piv = j;
                    }
                }
                if (max_c <= 1e-300) {
                    k_found = k;
                    break;
                }
                double inv_n = 1.0 / sqrt(max_c);
                for (int r = 0; r < n_b; ++r) {
                    int64_t idx = (int64_t)r * n_b + piv;
                    qvr[r] = Rr[idx] * inv_n;
                    qvi[r] = Ri[idx] * inv_n;
                }
                for (int s = 0; s < k; ++s) {
                    const double *qsr = Qr + (int64_t)s * n_b;
                    const double *qsi = Qi + (int64_t)s * n_b;
                    double dr = 0.0, di = 0.0;
                    for (int r = 0; r < n_b; ++r) {
                        dr += qsr[r] * qvr[r] + qsi[r] * qvi[r];
                        di += qsr[r] * qvi[r] - qsi[r] * qvr[r];
                    }
                    for (int r = 0; r < n_b; ++r) {
                        qvr[r] -= qsr[r] * dr - qsi[r] * di;
                        qvi[r] -= qsr[r] * di + qsi[r] * dr;
                    }
                }
                double qn2 = 0.0;
                for (int r = 0; r < n_b; ++r) {
                    qn2 += qvr[r] * qvr[r] + qvi[r] * qvi[r];
                }
                if (qn2 <= 1e-300) {
                    k_found = k;
                    break;
                }
                double inv_qn = 1.0 / sqrt(qn2);
                double *qkr = Qr + (int64_t)k * n_b;
                double *qki = Qi + (int64_t)k * n_b;
                for (int r = 0; r < n_b; ++r) {
                    qvr[r] *= inv_qn;
                    qvi[r] *= inv_qn;
                    qkr[r] = qvr[r];
                    qki[r] = qvi[r];
                }

                for (int j = 0; j < n_b; ++j) { vrr[j] = 0.0; vri[j] = 0.0; }
                for (int r = 0; r < n_b; ++r) {
                    double qr = qvr[r], qi = qvi[r];
                    const double *rr = Rr + (int64_t)r * n_b;
                    const double *ri = Ri + (int64_t)r * n_b;
                    for (int j = 0; j < n_b; ++j) {
                        vrr[j] += qr * rr[j] + qi * ri[j];
                        vri[j] += qr * ri[j] - qi * rr[j];
                    }
                }
                memcpy(Vr + (int64_t)k * n_b, vrr, (size_t)n_b * sizeof(double));
                memcpy(Vi + (int64_t)k * n_b, vri, (size_t)n_b * sizeof(double));

                for (int j = 0; j < n_b; ++j) col_n2[j] = 0.0;
                for (int r = 0; r < n_b; ++r) {
                    double qr = qvr[r], qi = qvi[r];
                    double *rr = Rr + (int64_t)r * n_b;
                    double *ri = Ri + (int64_t)r * n_b;
                    for (int j = 0; j < n_b; ++j) {
                        double nr = rr[j] - (qr * vrr[j] - qi * vri[j]);
                        double ni = ri[j] - (qr * vri[j] + qi * vrr[j]);
                        rr[j] = nr;
                        ri[j] = ni;
                        col_n2[j] += nr * nr + ni * ni;
                    }
                }
                frob2 = 0.0;
                for (int j = 0; j < n_b; ++j) frob2 += col_n2[j];
                if (frob2 <= thresh2) {
                    k_found = k + 1;
                    break;
                }
            }

            if (k_found < 0) {
                out_ranks[p] = -1;
            } else {
                out_ranks[p] = k_found;
                if (k_found > 0) {
                    double *dur = out_ur + (int64_t)p * uv_stride;
                    double *dui = out_ui + (int64_t)p * uv_stride;
                    double *dvr = out_vr + (int64_t)p * uv_stride;
                    double *dvi = out_vi + (int64_t)p * uv_stride;
                    for (int r = 0; r < n_b; ++r) {
                        double *urr = dur + (int64_t)r * k_found;
                        double *uri = dui + (int64_t)r * k_found;
                        for (int s = 0; s < k_found; ++s) {
                            urr[s] = Qr[(int64_t)s * n_b + r];
                            uri[s] = Qi[(int64_t)s * n_b + r];
                        }
                    }
                    size_t vb = (size_t)((int64_t)k_found * n_b) * sizeof(double);
                    memcpy(dvr, Vr, vb);
                    memcpy(dvi, Vi, vb);
                }
            }
        }
        free(Rr);
        free(Ri);
        free(Qr);
        free(Qi);
        free(Vr);
        free(Vi);
        free(col_n2);
        free(qvr);
        free(qvi);
        free(vrr);
        free(vri);
    }
}
"""


def _bbq_sh_func_specs() -> tuple[dict[str, Any], ...]:
    """Return C99 descriptors for the BBQ spherical-harmonic/FMM AOT bundle."""
    return (
        {"name": "bbq_init_tables", "arg_names": (), "arg_dtypes": ()},
        {
            "name": "bbq_eval_reg_basis_balls_f64",
            "arg_names": (
                "n_balls",
                "m_b",
                "order",
                "kernel_code",
                "param",
                "centers",
                "radii",
                "pts_x",
                "pts_y",
                "pts_z",
                "reg_mats",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "int32",
                "float64",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "bbq_eval_outgoing_pts_f64",
            "arg_names": (
                "n_pts",
                "order",
                "kernel_code",
                "param",
                "radius",
                "dx_arr",
                "dy_arr",
                "dz_arr",
                "out_mat",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "float64",
                "float64",
                "const double *",
                "const double *",
                "const double *",
                "double *",
            ),
        },
        {
            "name": "bbq_eval_outgoing_pts_c128",
            "arg_names": (
                "n_pts",
                "order",
                "param",
                "radius",
                "dx_arr",
                "dy_arr",
                "dz_arr",
                "out_re",
                "out_im",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "float64",
                "float64",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "double *",
            ),
        },
        {
            "name": "bbq_p2l_surface_f64",
            "arg_names": (
                "n_balls",
                "n_b",
                "order",
                "kernel_code",
                "param",
                "beta_dl",
                "gamma_sl",
                "centers",
                "radii",
                "p2l_row_ptr",
                "p2l_src_panel",
                "sx",
                "sy",
                "sz",
                "snx",
                "sny",
                "snz",
                "sw",
                "loc_coeffs",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "int32",
                "float64",
                "float64",
                "float64",
                "const double *",
                "const double *",
                "const int32_t *",
                "const int32_t *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "bbq_p2l_surface_c128",
            "arg_names": (
                "n_balls",
                "n_b",
                "order",
                "param",
                "beta_r",
                "beta_i",
                "gamma_r",
                "gamma_i",
                "centers",
                "radii",
                "p2l_row_ptr",
                "p2l_src_panel",
                "sx",
                "sy",
                "sz",
                "snx",
                "sny",
                "snz",
                "sw_r",
                "sw_i",
                "loc_r",
                "loc_i",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "float64",
                "float64",
                "float64",
                "float64",
                "float64",
                "const double *",
                "const double *",
                "const int32_t *",
                "const int32_t *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "octree_p2m_sh_f64",
            "arg_names": (
                "n_boxes",
                "n_b",
                "order",
                "kernel_code",
                "param",
                "beta_dl",
                "gamma_sl",
                "box_centers",
                "box_radius",
                "box_panel_ptr",
                "box_panels",
                "sx",
                "sy",
                "sz",
                "snx",
                "sny",
                "snz",
                "sw",
                "mult_out",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "int32",
                "float64",
                "float64",
                "float64",
                "const double *",
                "float64",
                "const int32_t *",
                "const int32_t *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "octree_p2m_sh_c128",
            "arg_names": (
                "n_boxes",
                "n_b",
                "order",
                "param",
                "beta_r",
                "beta_i",
                "gamma_r",
                "gamma_i",
                "box_centers",
                "box_radius",
                "box_panel_ptr",
                "box_panels",
                "sx",
                "sy",
                "sz",
                "snx",
                "sny",
                "snz",
                "sw_r",
                "sw_i",
                "mult_r",
                "mult_i",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "float64",
                "float64",
                "float64",
                "float64",
                "float64",
                "const double *",
                "float64",
                "const int32_t *",
                "const int32_t *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "octree_m2l_target_grouped_f64",
            "arg_names": (
                "n_tgt_boxes",
                "n_groups",
                "n_chk",
                "order",
                "kernel_code",
                "param",
                "box_radius",
                "chk_dirs",
                "group_shifts",
                "tgt_ptr",
                "pair_src",
                "pair_grp",
                "mult_in",
                "proj_mat",
                "loc_out",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "int32",
                "int32",
                "float64",
                "float64",
                "const double *",
                "const double *",
                "const int32_t *",
                "const int32_t *",
                "const int32_t *",
                "const double *",
                "const double *",
                "double *",
                "int32",
            ),
            "restype": "int32",
        },
        {
            "name": "octree_m2l_target_grouped_c128",
            "arg_names": (
                "n_tgt_boxes",
                "n_groups",
                "n_chk",
                "order",
                "param",
                "box_radius",
                "use_robin",
                "chk_dirs",
                "group_shifts",
                "tgt_ptr",
                "pair_src",
                "pair_grp",
                "mult_r",
                "mult_i",
                "proj_r",
                "proj_i",
                "loc_r",
                "loc_i",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "int32",
                "float64",
                "float64",
                "int32",
                "const double *",
                "const double *",
                "const int32_t *",
                "const int32_t *",
                "const int32_t *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "int32",
            ),
            "restype": "int32",
        },
        {
            "name": "octree_m2l_build_mats_f64",
            "arg_names": (
                "n_groups",
                "n_chk",
                "order",
                "kernel_code",
                "param",
                "box_radius",
                "chk_dirs",
                "group_shifts",
                "proj_mat",
                "t_mats_out",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "int32",
                "float64",
                "float64",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "int32",
            ),
            "restype": "int32",
        },
        {
            "name": "octree_m2l_build_mats_c128",
            "arg_names": (
                "n_groups",
                "n_chk",
                "order",
                "param",
                "box_radius",
                "use_robin",
                "chk_dirs",
                "group_shifts",
                "proj_r",
                "proj_i",
                "t_re_out",
                "t_im_out",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "float64",
                "float64",
                "int32",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "int32",
            ),
            "restype": "int32",
        },
        {
            "name": "octree_l2l_to_ball_f64",
            "arg_names": (
                "n_balls",
                "n_chk",
                "order_fmm",
                "order_ball",
                "kernel_code",
                "param",
                "box_radius",
                "ball_to_box",
                "box_centers",
                "ball_centers",
                "ball_radii",
                "chk_dirs",
                "chk_wts",
                "y_chk_mat",
                "box_loc",
                "ball_loc",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "int32",
                "int32",
                "float64",
                "float64",
                "const int32_t *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "octree_l2l_to_ball_c128",
            "arg_names": (
                "n_balls",
                "n_chk",
                "order_fmm",
                "order_ball",
                "param",
                "box_radius",
                "ball_to_box",
                "box_centers",
                "ball_centers",
                "ball_radii",
                "chk_dirs",
                "chk_wts",
                "y_chk_mat",
                "box_loc_r",
                "box_loc_i",
                "ball_loc_r",
                "ball_loc_i",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "int32",
                "float64",
                "float64",
                "const int32_t *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "octree_leaf_l2p_pts_f64",
            "arg_names": (
                "n_pts",
                "order_fmm",
                "kernel_code",
                "param",
                "box_radius",
                "pt_to_box",
                "box_centers",
                "px",
                "py",
                "pz",
                "box_loc",
                "out",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "float64",
                "float64",
                "const int32_t *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "octree_leaf_l2p_pts_c128",
            "arg_names": (
                "n_pts",
                "order_fmm",
                "param",
                "box_radius",
                "pt_to_box",
                "box_centers",
                "px",
                "py",
                "pz",
                "box_loc_r",
                "box_loc_i",
                "out_r",
                "out_i",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "float64",
                "float64",
                "const int32_t *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "bbq_build_p2l_transfers_f64",
            "arg_names": (
                "n_pairs",
                "n_b",
                "kernel_code",
                "param",
                "beta_dl",
                "gamma_sl",
                "pair_tgt",
                "pair_src",
                "pair_order",
                "pair_t_off",
                "ball_centers",
                "ball_radii",
                "sx",
                "sy",
                "sz",
                "snx",
                "sny",
                "snz",
                "sw",
                "t_data",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "float64",
                "float64",
                "float64",
                "const int32_t *",
                "const int32_t *",
                "const int32_t *",
                "const int64_t *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "bbq_build_p2l_transfers_c128",
            "arg_names": (
                "n_pairs",
                "n_b",
                "param",
                "beta_r",
                "beta_i",
                "gamma_r",
                "gamma_i",
                "pair_tgt",
                "pair_src",
                "pair_order",
                "pair_t_off",
                "ball_centers",
                "ball_radii",
                "sx",
                "sy",
                "sz",
                "snx",
                "sny",
                "snz",
                "sw",
                "t_re",
                "t_im",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "float64",
                "float64",
                "float64",
                "float64",
                "float64",
                "const int32_t *",
                "const int32_t *",
                "const int32_t *",
                "const int64_t *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "qbx_near_p2l_eval_f64",
            "arg_names": (
                "n_targets",
                "m_up",
                "order_qbx",
                "kernel_code",
                "param",
                "beta_dl",
                "gamma_sl",
                "tx",
                "ty",
                "tz",
                "qbx_cx",
                "qbx_cy",
                "qbx_cz",
                "qbx_rad",
                "near_ptr",
                "near_panels",
                "ux",
                "uy",
                "uz",
                "unx",
                "uny",
                "unz",
                "usw",
                "out",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "int32",
                "float64",
                "float64",
                "float64",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const int32_t *",
                "const int32_t *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "qbx_near_p2l_eval_c128",
            "arg_names": (
                "n_targets",
                "m_up",
                "order_qbx",
                "param",
                "beta_r",
                "beta_i",
                "gamma_r",
                "gamma_i",
                "tx",
                "ty",
                "tz",
                "qbx_cx",
                "qbx_cy",
                "qbx_cz",
                "qbx_rad",
                "near_ptr",
                "near_panels",
                "ux",
                "uy",
                "uz",
                "unx",
                "uny",
                "unz",
                "usw_r",
                "usw_i",
                "out_r",
                "out_i",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "float64",
                "float64",
                "float64",
                "float64",
                "float64",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const int32_t *",
                "const int32_t *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "bbq_target_specific_addthm_f64",
            "arg_names": (
                "n_targets",
                "m_src",
                "order",
                "kernel_code",
                "param",
                "beta_dl",
                "gamma_sl",
                "tx",
                "ty",
                "tz",
                "cx_arr",
                "cy_arr",
                "cz_arr",
                "pan_ptr",
                "pan_idx",
                "sx",
                "sy",
                "sz",
                "snx",
                "sny",
                "snz",
                "sw",
                "out",
                "kernel_eval_count",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "int32",
                "float64",
                "float64",
                "float64",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const int32_t *",
                "const int32_t *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "int64_t *",
                "int32",
            ),
        },
        {
            "name": "bbq_target_specific_addthm_c128",
            "arg_names": (
                "n_targets",
                "m_src",
                "order",
                "param",
                "beta_r",
                "beta_i",
                "gamma_r",
                "gamma_i",
                "tx",
                "ty",
                "tz",
                "cx_arr",
                "cy_arr",
                "cz_arr",
                "pan_ptr",
                "pan_idx",
                "sx",
                "sy",
                "sz",
                "snx",
                "sny",
                "snz",
                "sw_r",
                "sw_i",
                "out_r",
                "out_i",
                "kernel_eval_count",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "float64",
                "float64",
                "float64",
                "float64",
                "float64",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const int32_t *",
                "const int32_t *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "int64_t *",
                "int32",
            ),
        },
        {
            "name": "set_omp_threads_bbq_c",
            "arg_names": ("num_threads",),
            "arg_dtypes": ("int32",),
        },
    )


def _bbq_quad_func_specs() -> tuple[dict[str, Any], ...]:
    """Return C99 descriptors for the BBQ singular-quadrature/RRQR AOT bundle."""
    return (
        {
            "name": "bbq_closest_point_pairs_c",
            "arg_names": (
                "n_pairs",
                "q",
                "n_iter",
                "gl_x",
                "bary_w",
                "pair_tgt",
                "pair_src",
                "panel_nodes",
                "u_out",
                "v_out",
                "dist_out",
                "delta_out",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "const double *",
                "const double *",
                "const int32_t *",
                "const int32_t *",
                "const double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "bbq_self_apply_f64",
            "arg_names": (
                "n_panels",
                "q",
                "n_tris",
                "kernel_code",
                "param",
                "beta_dl",
                "gamma_sl",
                "tri_tgt_node",
                "tri_is_u_perp",
                "tri_n_rad",
                "tri_n_psi",
                "tri_lp_off",
                "tri_lpar_off",
                "tri_w_off",
                "all_l_perp",
                "all_d_perp",
                "all_l_par",
                "all_d_par",
                "all_w_tri",
                "panel_nodes",
                "density",
                "out",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "int32",
                "float64",
                "float64",
                "float64",
                "const int32_t *",
                "const int32_t *",
                "const int32_t *",
                "const int32_t *",
                "const int64_t *",
                "const int64_t *",
                "const int64_t *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "bbq_self_apply_c128",
            "arg_names": (
                "n_panels",
                "q",
                "n_tris",
                "param",
                "beta_r",
                "beta_i",
                "gamma_r",
                "gamma_i",
                "tri_tgt_node",
                "tri_is_u_perp",
                "tri_n_rad",
                "tri_n_psi",
                "tri_lp_off",
                "tri_lpar_off",
                "tri_w_off",
                "all_l_perp",
                "all_d_perp",
                "all_l_par",
                "all_d_par",
                "all_w_tri",
                "panel_nodes",
                "dens_r",
                "dens_i",
                "out_r",
                "out_i",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "float64",
                "float64",
                "float64",
                "float64",
                "float64",
                "const int32_t *",
                "const int32_t *",
                "const int32_t *",
                "const int32_t *",
                "const int64_t *",
                "const int64_t *",
                "const int64_t *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "bbq_build_self_blocks_f64",
            "arg_names": (
                "n_panels",
                "q",
                "n_tris",
                "kernel_code",
                "param",
                "beta_dl",
                "gamma_sl",
                "tri_tgt_node",
                "tri_is_u_perp",
                "tri_n_rad",
                "tri_n_psi",
                "tri_lp_off",
                "tri_lpar_off",
                "tri_w_off",
                "all_l_perp",
                "all_d_perp",
                "all_l_par",
                "all_d_par",
                "all_w_tri",
                "panel_nodes",
                "self_blocks",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "int32",
                "float64",
                "float64",
                "float64",
                "const int32_t *",
                "const int32_t *",
                "const int32_t *",
                "const int32_t *",
                "const int64_t *",
                "const int64_t *",
                "const int64_t *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "bbq_build_self_blocks_c128",
            "arg_names": (
                "n_panels",
                "q",
                "n_tris",
                "param",
                "beta_r",
                "beta_i",
                "gamma_r",
                "gamma_i",
                "tri_tgt_node",
                "tri_is_u_perp",
                "tri_n_rad",
                "tri_n_psi",
                "tri_lp_off",
                "tri_lpar_off",
                "tri_w_off",
                "all_l_perp",
                "all_d_perp",
                "all_l_par",
                "all_d_par",
                "all_w_tri",
                "panel_nodes",
                "self_re",
                "self_im",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "float64",
                "float64",
                "float64",
                "float64",
                "float64",
                "const int32_t *",
                "const int32_t *",
                "const int32_t *",
                "const int32_t *",
                "const int64_t *",
                "const int64_t *",
                "const int64_t *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "bbq_touching_sinh_apply_f64",
            "arg_names": (
                "n_panels",
                "q",
                "n_sinh",
                "sinh_pw",
                "kernel_code",
                "param",
                "beta_dl",
                "gamma_sl",
                "gl_x",
                "bary_w",
                "gl_n",
                "gw_n",
                "task_ptr",
                "task_tgt_local",
                "task_src_panel",
                "task_u0",
                "task_v0",
                "task_delta",
                "panel_nodes",
                "density",
                "out",
                "keval_count_out",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "float64",
                "int32",
                "float64",
                "float64",
                "float64",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const int32_t *",
                "const int32_t *",
                "const int32_t *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "int64_t *",
                "int32",
            ),
        },
        {
            "name": "bbq_touching_sinh_apply_c128",
            "arg_names": (
                "n_panels",
                "q",
                "n_sinh",
                "sinh_pw",
                "param",
                "beta_r",
                "beta_i",
                "gamma_r",
                "gamma_i",
                "gl_x",
                "bary_w",
                "gl_n",
                "gw_n",
                "task_ptr",
                "task_tgt_local",
                "task_src_panel",
                "task_u0",
                "task_v0",
                "task_delta",
                "panel_nodes",
                "dens_r",
                "dens_i",
                "out_r",
                "out_i",
                "keval_count_out",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "float64",
                "float64",
                "float64",
                "float64",
                "float64",
                "float64",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const int32_t *",
                "const int32_t *",
                "const int32_t *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "int64_t *",
                "int32",
            ),
        },
        {
            "name": "bbq_build_pair_blocks_f64",
            "arg_names": (
                "n_pairs",
                "q",
                "q_mid",
                "n_sinh",
                "sinh_pw",
                "delta_sinh_cut",
                "delta_mid_cut",
                "kernel_code",
                "param",
                "beta_dl",
                "gamma_sl",
                "gl_x",
                "bary_w",
                "gl_n",
                "gw_n",
                "pair_tgt",
                "pair_src",
                "pair_u0",
                "pair_v0",
                "pair_delta",
                "panel_nodes",
                "panel_normals",
                "panel_weights",
                "mid_nodes",
                "mid_normals",
                "mid_weights",
                "mid_l1d",
                "blocks_out",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "int32",
                "float64",
                "float64",
                "float64",
                "int32",
                "float64",
                "float64",
                "float64",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const int32_t *",
                "const int32_t *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "bbq_build_pair_blocks_c128",
            "arg_names": (
                "n_pairs",
                "q",
                "q_mid",
                "n_sinh",
                "sinh_pw",
                "delta_sinh_cut",
                "delta_mid_cut",
                "param",
                "beta_r",
                "beta_i",
                "gamma_r",
                "gamma_i",
                "gl_x",
                "bary_w",
                "gl_n",
                "gw_n",
                "pair_tgt",
                "pair_src",
                "pair_u0",
                "pair_v0",
                "pair_delta",
                "panel_nodes",
                "panel_normals",
                "panel_weights",
                "mid_nodes",
                "mid_normals",
                "mid_weights",
                "mid_l1d",
                "blocks_re",
                "blocks_im",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "int32",
                "float64",
                "float64",
                "float64",
                "float64",
                "float64",
                "float64",
                "float64",
                "float64",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const int32_t *",
                "const int32_t *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "bbq_rrqr_compress_blocks_f64",
            "arg_names": (
                "n_blocks",
                "n_b",
                "max_k",
                "tol",
                "do_compress",
                "ref_norms",
                "blocks",
                "out_ranks",
                "out_u",
                "out_v",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "float64",
                "const int32_t *",
                "const double *",
                "const double *",
                "int32_t *",
                "double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "bbq_rrqr_compress_blocks_c128",
            "arg_names": (
                "n_blocks",
                "n_b",
                "max_k",
                "tol",
                "do_compress",
                "ref_norms",
                "blocks_r",
                "blocks_i",
                "out_ranks",
                "out_ur",
                "out_ui",
                "out_vr",
                "out_vi",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "float64",
                "const int32_t *",
                "const double *",
                "const double *",
                "const double *",
                "int32_t *",
                "double *",
                "double *",
                "double *",
                "double *",
                "int32",
            ),
        },
    )


_EXT_EXTRA_CFLAGS: tuple[str, ...] = (
    "-fno-wrapv",
    "-ffp-contract=fast",
    "-fno-math-errno",
    "-fno-trapping-math",
)


class BBQAOTHelpers:
    """Unified accessor over the two SHA-256 verified BBQ AOT helper bundles."""

    def __init__(self, sh_lib: Any, quad_lib: Any, *, openmp: bool) -> None:
        self.sh = sh_lib
        self.quad = quad_lib
        self.openmp = bool(openmp)
        self._dispatch: dict[str, Any] = {}
        for name in sh_lib.external_function_names:
            self._dispatch[name] = sh_lib[name]
        for name in quad_lib.external_function_names:
            self._dispatch[name] = quad_lib[name]

    def __getitem__(self, name: str) -> Any:
        return self._dispatch[name]

    def __getattr__(self, name: str) -> Any:
        if name in self._dispatch:
            return self._dispatch[name]
        raise AttributeError(f"BBQAOTHelpers has no symbol {name!r}")

    @property
    def external_function_names(self) -> tuple[str, ...]:
        """Return all exported helper function names across both bundles."""
        return tuple(self._dispatch)


def _load_or_build_bundle(
    tag: str,
    c_source: str,
    specs: tuple[dict[str, Any], ...],
    description: str,
) -> tuple[Any | None, bool]:
    """Load a SHA-256 verified AOT external C bundle or build it once."""
    key_bytes = (c_source + "|" + " ".join(_EXT_EXTRA_CFLAGS)).encode("utf-8")
    digest = hashlib.sha256(key_bytes).hexdigest()[:16]
    lib_name = f"volumential_{tag}_{digest}"
    out_dir = default_aot_output_dir(f"{tag}_{digest}", target="native")
    so_path = out_dir / f"lib{lib_name}{_SHARED_LIB_SUFFIX}"
    manifest_path = out_dir / "manifest.json"
    if so_path.is_file() and manifest_path.is_file():
        try:
            lib = load_verified_aot_library(
                so_path, manifest_path=manifest_path, verify_sha256=True
            )
            return lib, True
        except Exception:
            pass
    for omp, march in ((True, True), (False, True), (False, False)):
        try:
            art = build_external_c_aot_library(
                lib_name,
                c_source,
                specs,
                output_dir=out_dir,
                target="native",
                extra_cflags=_EXT_EXTRA_CFLAGS,
                link_libs=("m",),
                openmp=omp,
                opt_level=3,
                march_native=march,
                description=description,
            )
            lib = load_verified_aot_library(
                Path(art.shared_lib_path),
                manifest_path=Path(art.manifest_path),
                verify_sha256=True,
            )
            return lib, omp
        except Exception:
            continue
    return None, False


_BBQ_AOT_LOCK = threading.Lock()
_BBQ_AOT_STATE: dict[str, Any] = {"initialized": False, "handle": None}


def load_bbq_aot_helpers() -> BBQAOTHelpers | None:
    """Load (or compile once with SHA-256 verification) the BBQ AOT helpers."""
    if _BBQ_AOT_STATE["initialized"]:
        return _BBQ_AOT_STATE["handle"]
    with _BBQ_AOT_LOCK:
        if _BBQ_AOT_STATE["initialized"]:
            return _BBQ_AOT_STATE["handle"]
        sh_lib, sh_omp = _load_or_build_bundle(
            "bbq_sh_ext",
            _BBQ_SH_EXT_C_SOURCE,
            _bbq_sh_func_specs(),
            (
                "Fast BBQ non-polyhedral spherical-harmonic, Bessel/Hankel, "
                "octree FMM, and addition-theorem helpers"
            ),
        )
        quad_lib, quad_omp = _load_or_build_bundle(
            "bbq_quad_ext",
            _BBQ_QUAD_EXT_C_SOURCE,
            _bbq_quad_func_specs(),
            (
                "Fast BBQ non-polyhedral closest-point Newton, polar/sinh "
                "singular quadrature, and RRQR compression helpers"
            ),
        )
        if sh_lib is not None and quad_lib is not None:
            sh_lib["bbq_init_tables"]()
            handle: BBQAOTHelpers | None = BBQAOTHelpers(
                sh_lib, quad_lib, openmp=bool(sh_omp and quad_omp)
            )
        else:
            handle = None
        _BBQ_AOT_STATE["handle"] = handle
        _BBQ_AOT_STATE["initialized"] = True
        return handle


def bbq_aot_helpers_available() -> bool:
    """Return ``True`` when both SHA-256 verified BBQ AOT bundles load."""
    return load_bbq_aot_helpers() is not None


def bbq_aot_helpers_info() -> dict[str, Any]:
    """Return sanitized metadata for the active Loopty/AOT BBQ backend."""
    h = load_bbq_aot_helpers()
    return {
        "available": h is not None,
        "compiler": "loopty_native_c+aot" if h is not None else None,
        "openmp": bool(h.openmp) if h is not None else False,
        "flags": list(_EXT_EXTRA_CFLAGS) if h is not None else [],
        "backend": "loopty_native_c+aot",
    }


__all__ = [
    "BBQAOTHelpers",
    "bbq_aot_helpers_available",
    "bbq_aot_helpers_info",
    "load_bbq_aot_helpers",
]
