# SPDX-License-Identifier: MIT
"""High-performance compiled C99+OpenMP BBQ (Ball + RKE) 3D surface evaluators.

Provides two complementary acceleration paths for high-order 3D boundary
integral layer potentials (Laplace, Yukawa, and Helmholtz single-layer,
double-layer, and CFIE operators) on smooth curved intrinsic-patch surfaces:

1. **GIGAQBX-Style Ball-Expansion-to-Local** (:class:`BallLocalExpansionBBQ`):
   Single-evaluation accelerator that eliminates the per-target smooth kernel
   loop by accumulating far-field octree M2L/L2L contributions and near
   non-self smooth panel P2L contributions directly into compact spherical-
   harmonic/Bessel local expansions inside surface patch balls, combining a
   fused compiled L2P pass with matrix-free compiled C99+OpenMP BBQ
   (Ball + RKE) polar/sinh-graded singular quadrature.

2. **Hybrid Precompute for Repeated Evaluations** (:class:`HybridPrecomputeBBQ`):
   Iterative-solve accelerator that precomputes the entire near-field operator
   in compiled C99+OpenMP using pair-class-aware hybrid storage (contiguous
   dense blocks for self and edge-sharing pairs; analytic ball-expansion
   factored transfers ``"ball_p2l_l2p"`` or rank-checked randomized SVD
   ``"adaptive_svd"`` with a strict dense-fallback guard for vertex-sharing
   and near non-touching pairs).  Every runtime ``apply()`` executes zero
   near-field kernel evaluations and couples directly with two-level spectral
   coarse-grid preconditioning (:class:`TwoLevelSpectralPreconditioner`).

3. **Target-Specific Addition-Theorem Summation** (:class:`TargetSpecificBBQ`):
   Per-node ``O(p)`` addition-theorem BBQ (Ball + RKE) evaluator that collapses
   the ``(p + 1)^2`` spherical-harmonic local expansion into a 1D ``p + 1``
   Legendre recurrence ``P_l(a_hat . b_hat)`` around each target's own ball
   center ``c_i``, paired with matrix-free compiled BBQ (Ball + RKE) singular
   quadrature and the matched compiled octree FMM far field.  The same ``O(p)``
   addition-theorem reduction generalizes directly to isotropic and reducible
   orthonormal sphere bases (biharmonic, modified biharmonic, rotated
   anisotropic diffusion via ``A^{-1/2}``, and advection-diffusion via
   exponential rescaling to Yukawa; see
   :func:`eval_reducible_pde_addition_theorem`).

4. **Unified Front-End & Compiled Baselines**:
   :class:`FastBBQEvaluator` dispatches across ``"ball_local"``,
   ``"target_specific"``, ``"hybrid_precompute"``, and ``"auto"`` modes using
   an explicit breakeven crossover model.  :class:`CompiledQBXBaseline`
   (``O(p)`` Target-Specific QBX, ``TSQBX``) and
   :class:`CompiledPolarDuffyReference` provide apples-to-apples compiled
   C99+OpenMP reference evaluators for head-to-head benchmarking.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import math
import os
import platform
import shutil
import stat
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import linalg as sla
from scipy.sparse.linalg import LinearOperator, gmres

from volumential.fmm.compressed_bbq import (
    BBQKernelSpec,
    IntrinsicPatchSurface,
    _compute_panel_corners,
    classify_panel_pair,
    closest_point_on_patch_batch,
    eval_bbq_outgoing_and_grad,
    eval_bbq_regular_basis,
    eval_intrinsic_patch_chart_batched,
    eval_windowed_kernel,
    lagrange_1d_val_deriv,
)
from volumential.fmm.fast_surface_bie import (
    build_spectral_grid_transfer_1d,
    prolongate_patch_field,
    restrict_patch_field,
)


FastKernelFamily = Literal["laplace", "yukawa", "helmholtz"]
HybridCompressionMode = Literal["ball_p2l_l2p", "adaptive_svd", "dense"]
FarFieldMode = Literal["fmm", "direct"]
FastBBQMode = Literal[
    "ball_local", "target_specific", "hybrid_precompute", "auto"
]
BallCenterMode = Literal["off_surface", "patch_center"]
ReduciblePDEKind = Literal[
    "biharmonic",
    "modified_biharmonic",
    "anisotropic_diffusion",
    "advection_diffusion",
]
PairClassKind = Literal[
    "self", "edge_sharing", "vertex_sharing", "near_non_touching"
]

_KERNEL_LAPLACE = 0
_KERNEL_YUKAWA = 1
_KERNEL_HELMHOLTZ = 2

_FAMILY_TO_CODE: dict[str, int] = {
    "laplace": _KERNEL_LAPLACE,
    "yukawa": _KERNEL_YUKAWA,
    "helmholtz": _KERNEL_HELMHOLTZ,
}


# ---------------------------------------------------------------------------
# 1. Operator Specification and Telemetry Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FastBBQOperatorSpec:
    """Unified 3D scalar BIE operator specification ``alpha*I + beta*D + gamma*S``.

    Parameters
    ----------
    family:
        PDE kernel family: ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
    param:
        Screening parameter ``kappa > 0`` for Yukawa, wavenumber ``k > 0``
        for Helmholtz, or ``0.0`` for Laplace.
    alpha:
        Identity coefficient (e.g., ``-0.5`` for interior Dirichlet DLP,
        ``0.5`` for exterior CFIE, or ``0.0`` for pure layer potentials).
    beta_dl:
        Double-layer potential coefficient.
    gamma_sl:
        Single-layer potential coefficient (e.g., ``-1j * k`` for CFIE).
    """

    family: FastKernelFamily = "laplace"
    param: float = 0.0
    alpha: complex | float = 0.0
    beta_dl: complex | float = 1.0
    gamma_sl: complex | float = 0.0

    def __post_init__(self) -> None:
        if self.family not in _FAMILY_TO_CODE:
            raise ValueError(f"Unsupported kernel family: {self.family!r}")
        if self.family in ("yukawa", "helmholtz") and float(self.param) <= 0.0:
            raise ValueError(f"{self.family} kernel requires param > 0")
        if self.family == "laplace" and float(self.param) != 0.0:
            raise ValueError("Laplace kernel requires param == 0.0")

    @property
    def is_complex(self) -> bool:
        """Whether the operator produces complex-valued outputs."""
        return bool(
            self.family == "helmholtz"
            or complex(self.alpha).imag != 0.0
            or complex(self.beta_dl).imag != 0.0
            or complex(self.gamma_sl).imag != 0.0
        )

    @property
    def has_dl(self) -> bool:
        """Whether the double-layer term is active."""
        return abs(complex(self.beta_dl)) > 0.0

    @property
    def has_sl(self) -> bool:
        """Whether the single-layer term is active."""
        return abs(complex(self.gamma_sl)) > 0.0

    @property
    def kernel_code(self) -> int:
        """Integer kernel identifier passed to compiled C99 routines."""
        return _FAMILY_TO_CODE[self.family]


@dataclass(frozen=True)
class PairClassCompressionStats:
    """Per-pair-class compression and storage diagnostics.

    Reported separately for ``"self"``, ``"edge_sharing"``,
    ``"vertex_sharing"``, and ``"near_non_touching"`` pairs.
    """

    pair_kind: PairClassKind
    n_pairs: int
    n_compressed_pairs: int
    n_dense_fallback_pairs: int
    dense_fallback_fraction: float
    median_rank: float
    mean_rank: float
    max_rank: int
    storage_floats: int
    dense_equivalent_floats: int
    floats_per_node: float
    storage_mb: float
    compression_ratio: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize diagnostics to a JSON-safe dictionary."""
        return {
            "pair_kind": self.pair_kind,
            "n_pairs": int(self.n_pairs),
            "n_compressed_pairs": int(self.n_compressed_pairs),
            "n_dense_fallback_pairs": int(self.n_dense_fallback_pairs),
            "dense_fallback_fraction": float(self.dense_fallback_fraction),
            "median_rank": float(self.median_rank),
            "mean_rank": float(self.mean_rank),
            "max_rank": int(self.max_rank),
            "storage_floats": int(self.storage_floats),
            "dense_equivalent_floats": int(self.dense_equivalent_floats),
            "floats_per_node": float(self.floats_per_node),
            "storage_mb": float(self.storage_mb),
            "compression_ratio": float(self.compression_ratio),
        }


@dataclass(frozen=True)
class FastBBQApplyStats:
    """Execution timing and kernel-evaluation telemetry for one apply."""

    method: str
    setup_ms: float
    apply_ms: float
    far_apply_ms: float
    p2l_apply_ms: float
    l2p_apply_ms: float
    singular_apply_ms: float
    near_apply_ms: float
    runtime_near_kernel_evals: int
    runtime_far_kernel_evals: int
    n_balls: int
    ball_order: int
    n_modes: int
    storage_floats: int
    storage_mb: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize apply telemetry to a JSON-safe dictionary."""
        return {
            "method": self.method,
            "setup_ms": float(self.setup_ms),
            "apply_ms": float(self.apply_ms),
            "far_apply_ms": float(self.far_apply_ms),
            "p2l_apply_ms": float(self.p2l_apply_ms),
            "l2p_apply_ms": float(self.l2p_apply_ms),
            "singular_apply_ms": float(self.singular_apply_ms),
            "near_apply_ms": float(self.near_apply_ms),
            "runtime_near_kernel_evals": int(self.runtime_near_kernel_evals),
            "runtime_far_kernel_evals": int(self.runtime_far_kernel_evals),
            "n_balls": int(self.n_balls),
            "ball_order": int(self.ball_order),
            "n_modes": int(self.n_modes),
            "storage_floats": int(self.storage_floats),
            "storage_mb": float(self.storage_mb),
        }


@dataclass(frozen=True)
class FastBBQGMRESResult:
    """Result and timing breakdown from GMRES iterative solves."""

    converged: bool
    n_iterations: int
    final_rel_residual: float
    operator_setup_ms: float
    precond_setup_ms: float
    gmres_solve_ms: float
    total_ms: float
    near_apply_ms: float
    far_apply_ms: float
    precond_apply_ms: float
    n_matvecs: int
    total_runtime_near_kernel_evals: int
    residual_history: tuple[float, ...]
    solution: np.ndarray


# ---------------------------------------------------------------------------
# 2. Compiled C99 + OpenMP Shared-Library Kernels
# ---------------------------------------------------------------------------

_BBQ_FAST_C99_SOURCE = r"""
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

/* ---- Regular basis evaluation (purely real for Laplace, Yukawa, Helmholtz) ---- */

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

/* ---- P2L accumulation into ball local expansions (Laplace / Yukawa) ---- */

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

/* ---- Fused L2P evaluation (4x unrolled real basis x real/complex local) ---- */

void bbq_l2p_add_f64(
    int n_balls,
    int m_b,
    int n_modes,
    const double *restrict reg_mats,
    const double *restrict loc_coeffs,
    double *restrict out,
    int n_threads
) {
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int b = 0; b < n_balls; ++b) {
        const double *restrict E
            = reg_mats + (size_t)b * (size_t)m_b * (size_t)n_modes;
        const double *restrict L = loc_coeffs + (size_t)b * (size_t)n_modes;
        double *restrict y = out + (size_t)b * (size_t)m_b;
        int a = 0;
        for (; a + 3 < m_b; a += 4) {
            const double *restrict r0 = E + (size_t)(a + 0) * (size_t)n_modes;
            const double *restrict r1 = E + (size_t)(a + 1) * (size_t)n_modes;
            const double *restrict r2 = E + (size_t)(a + 2) * (size_t)n_modes;
            const double *restrict r3 = E + (size_t)(a + 3) * (size_t)n_modes;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (int c = 0; c < n_modes; ++c) {
                double lc = L[c];
                s0 += r0[c] * lc;
                s1 += r1[c] * lc;
                s2 += r2[c] * lc;
                s3 += r3[c] * lc;
            }
            y[a + 0] += s0;
            y[a + 1] += s1;
            y[a + 2] += s2;
            y[a + 3] += s3;
        }
        for (; a < m_b; ++a) {
            const double *restrict r0 = E + (size_t)a * (size_t)n_modes;
            double s0 = 0.0;
            for (int c = 0; c < n_modes; ++c) s0 += r0[c] * L[c];
            y[a] += s0;
        }
    }
}

void bbq_l2p_add_c128(
    int n_balls,
    int m_b,
    int n_modes,
    const double *restrict reg_mats,
    const double *restrict loc_r,
    const double *restrict loc_i,
    double *restrict out_r,
    double *restrict out_i,
    int n_threads
) {
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int b = 0; b < n_balls; ++b) {
        const double *restrict E
            = reg_mats + (size_t)b * (size_t)m_b * (size_t)n_modes;
        const double *restrict Lr = loc_r + (size_t)b * (size_t)n_modes;
        const double *restrict Li = loc_i + (size_t)b * (size_t)n_modes;
        double *restrict yr = out_r + (size_t)b * (size_t)m_b;
        double *restrict yi = out_i + (size_t)b * (size_t)m_b;
        int a = 0;
        for (; a + 1 < m_b; a += 2) {
            const double *restrict r0 = E + (size_t)(a + 0) * (size_t)n_modes;
            const double *restrict r1 = E + (size_t)(a + 1) * (size_t)n_modes;
            double s0r = 0.0, s0i = 0.0, s1r = 0.0, s1i = 0.0;
            for (int c = 0; c < n_modes; ++c) {
                double vr = Lr[c], vi = Li[c];
                double e0 = r0[c], e1 = r1[c];
                s0r += e0 * vr; s0i += e0 * vi;
                s1r += e1 * vr; s1i += e1 * vi;
            }
            yr[a + 0] += s0r; yi[a + 0] += s0i;
            yr[a + 1] += s1r; yi[a + 1] += s1i;
        }
        for (; a < m_b; ++a) {
            const double *restrict r0 = E + (size_t)a * (size_t)n_modes;
            double s0r = 0.0, s0i = 0.0;
            for (int c = 0; c < n_modes; ++c) {
                double e0 = r0[c];
                s0r += e0 * Lr[c]; s0i += e0 * Li[c];
            }
            yr[a] += s0r; yi[a] += s0i;
        }
    }
}

/* ---- Octree Spherical-Harmonic P2M (exact for Laplace, Yukawa, Helmholtz) ---- */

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

/* ---- Translation-grouped Spherical-Harmonic M2L (with Robin Helmholtz) ---- */

void octree_m2l_grouped_f64(
    int n_groups,
    int n_chk,
    int order,
    int kernel_code,
    double param,
    double box_radius,
    const double *restrict chk_dirs,
    const double *restrict group_shifts,
    const int32_t *restrict group_ptr,
    const int32_t *restrict pair_tgt,
    const int32_t *restrict pair_src,
    const double *restrict mult_in,
    double *restrict chk_vals_out,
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

    /* Group-parallel over unique shifts; accumulate per target box via atomic-free
       approach: actually parallel over target boxes is cleaner if grouped by target,
       so we precompute Phi_out per group in parallel first, OR do
          target-parallel! */
    /* Here we evaluate Phi_out[g] of shape (n_chk, n_modes) for each unique
       shift g */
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

    /* Apply each group's Phi_out to its pairs; parallelize across target boxes by
       having caller pass target-grouped (tgt_ptr, pair_src, pair_grp) — see
          below! */
    (void)group_ptr;
    (void)pair_tgt;
    (void)pair_src;
    (void)mult_in;
    (void)chk_vals_out;
    free(phi_all);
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

void octree_m2l_apply_mats_f64(
    int n_tgt_boxes,
    int n_modes,
    const int32_t *restrict tgt_ptr,
    const int32_t *restrict pair_src,
    const int32_t *restrict pair_grp,
    const double *restrict t_mats,
    const double *restrict mult_in,
    double *restrict loc_out,
    int n_threads
) {
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(dynamic, 2) num_threads(nt)
#endif
    for (int b = 0; b < n_tgt_boxes; ++b) {
        int ps = tgt_ptr[b], pe = tgt_ptr[b + 1];
        if (ps >= pe) continue;
        double *restrict L = loc_out + (size_t)b * (size_t)n_modes;
        for (int k = ps; k < pe; ++k) {
            const double *restrict M
                = mult_in + (size_t)pair_src[k] * (size_t)n_modes;
            const double *restrict T
                = t_mats + (size_t)pair_grp[k] * (size_t)n_modes * (size_t)n_modes;
            int a = 0;
            for (; a + 3 < n_modes; a += 4) {
                const double *restrict r0 = T + (size_t)(a + 0) * (size_t)n_modes;
                const double *restrict r1 = T + (size_t)(a + 1) * (size_t)n_modes;
                const double *restrict r2 = T + (size_t)(a + 2) * (size_t)n_modes;
                const double *restrict r3 = T + (size_t)(a + 3) * (size_t)n_modes;
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (int c = 0; c < n_modes; ++c) {
                    double mc = M[c];
                    s0 += r0[c] * mc; s1 += r1[c] * mc;
                    s2 += r2[c] * mc; s3 += r3[c] * mc;
                }
                L[a + 0] += s0; L[a + 1] += s1;
                L[a + 2] += s2; L[a + 3] += s3;
            }
            for (; a < n_modes; ++a) {
                const double *restrict r0 = T + (size_t)a * (size_t)n_modes;
                double s0 = 0.0;
                for (int c = 0; c < n_modes; ++c) s0 += r0[c] * M[c];
                L[a] += s0;
            }
        }
    }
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

void octree_m2l_apply_mats_c128(
    int n_tgt_boxes,
    int n_modes,
    const int32_t *restrict tgt_ptr,
    const int32_t *restrict pair_src,
    const int32_t *restrict pair_grp,
    const double *restrict t_re,
    const double *restrict t_im,
    const double *restrict mult_r,
    const double *restrict mult_i,
    double *restrict loc_r,
    double *restrict loc_i,
    int n_threads
) {
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(dynamic, 2) num_threads(nt)
#endif
    for (int b = 0; b < n_tgt_boxes; ++b) {
        int ps = tgt_ptr[b], pe = tgt_ptr[b + 1];
        if (ps >= pe) continue;
        double *restrict Lr = loc_r + (size_t)b * (size_t)n_modes;
        double *restrict Li = loc_i + (size_t)b * (size_t)n_modes;
        for (int k = ps; k < pe; ++k) {
            const double *restrict Mr
                = mult_r + (size_t)pair_src[k] * (size_t)n_modes;
            const double *restrict Mi
                = mult_i + (size_t)pair_src[k] * (size_t)n_modes;
            const double *restrict Tr
                = t_re + (size_t)pair_grp[k] * (size_t)n_modes * (size_t)n_modes;
            const double *restrict Ti
                = t_im + (size_t)pair_grp[k] * (size_t)n_modes * (size_t)n_modes;
            for (int a = 0; a < n_modes; ++a) {
                const double *restrict rr = Tr + (size_t)a * (size_t)n_modes;
                const double *restrict ri = Ti + (size_t)a * (size_t)n_modes;
                double sr = 0.0, si = 0.0;
                for (int c = 0; c < n_modes; ++c) {
                    double mr = Mr[c], mi = Mi[c];
                    sr += rr[c] * mr - ri[c] * mi;
                    si += rr[c] * mi + ri[c] * mr;
                }
                Lr[a] += sr;
                Li[a] += si;
            }
        }
    }
}

/* ---- Direct L2L from leaf box local expansion to BBQ ball local expansion ---- */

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

/* ---- Direct leaf-box L2P (for HybridPrecomputeBBQ / QBX far field) ---- */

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

/* ---- Inline 1D Lagrange evaluation and derivative ---- */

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
    for (int j = 0; j < q; ++j) {
        double v = bary_w[j] / (t - gl_x[j]);
        tmp[j] = v;
        denom += v;
    }
    double inv_d = 1.0 / denom;
    for (int j = 0; j < q; ++j) l_out[j] = tmp[j] * inv_d;
    if (d_out) {
        double d_num = 0.0;
        for (int j = 0; j < q; ++j) d_num -= tmp[j] / (t - gl_x[j]);
        double ratio = d_num * inv_d;
        for (int j = 0; j < q; ++j) {
            d_out[j] = l_out[j] * (-1.0 / (t - gl_x[j]) - ratio);
        }
    }
}

/* ---- Inline 1D sinh-graded GL rule on [-1, 1] ---- */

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

/* ---- Compiled C99+OpenMP Active-Set Projected Gauss-Newton Closest Point ---- */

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

/* ---- Inline fused kernel evaluation (SL + DL) ---- */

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

/* ---- Matrix-Free Self-Patch Polar-Sinh RKE Apply (Single-Eval Opt 1!) ---- */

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

/* ---- Build Dense Self-Patch Blocks via Semi-Separable Polar-Sinh RKE ---- */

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

/* ---- Matrix-Free Close Touching-Row Sinh-Graded RKE Apply ---- */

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

/* ---- Smooth / Mid-Upsampled Direct Row Apply (Touching Smooth Rows) ---- */

void bbq_smooth_rows_apply_f64(
    int n_panels,
    int n_b,
    int m_src,
    int kernel_code,
    double param,
    double beta_dl,
    double gamma_sl,
    const int32_t *restrict task_ptr,
    const int32_t *restrict task_tgt_local,
    const int32_t *restrict task_src_panel,
    const double *restrict tx,
    const double *restrict ty,
    const double *restrict tz,
    const double *restrict sx,
    const double *restrict sy,
    const double *restrict sz,
    const double *restrict snx,
    const double *restrict sny,
    const double *restrict snz,
    const double *restrict sw,
    double *restrict out,
    int64_t *restrict keval_count_out,
    int n_threads
) {
    int64_t total_kevals = 0;
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(dynamic, 4) \
        reduction(+:total_kevals) num_threads(nt)
#endif
    for (int i = 0; i < n_panels; ++i) {
        int ts = task_ptr[i];
        int te = task_ptr[i + 1];
        if (ts >= te) continue;
        int i_base = i * n_b;
        for (int k = ts; k < te; ++k) {
            int a = task_tgt_local[k];
            int t = i_base + a;
            int j_base = task_src_panel[k] * m_src;
            double x0 = tx[t], y0 = ty[t], z0 = tz[t];
            double acc = 0.0;
            for (int c = 0; c < m_src; ++c) {
                int s = j_base + c;
                acc += eval_kernel_f64(
                    x0 - sx[s], y0 - sy[s], z0 - sz[s],
                    snx[s], sny[s], snz[s],
                    kernel_code, param, beta_dl, gamma_sl
                ) * sw[s];
            }
            out[t] += acc;
            total_kevals += (int64_t)m_src;
        }
    }
    if (keval_count_out) *keval_count_out += total_kevals;
}

void bbq_smooth_rows_apply_c128(
    int n_panels,
    int n_b,
    int m_src,
    double param,
    double beta_r,
    double beta_i,
    double gamma_r,
    double gamma_i,
    const int32_t *restrict task_ptr,
    const int32_t *restrict task_tgt_local,
    const int32_t *restrict task_src_panel,
    const double *restrict tx,
    const double *restrict ty,
    const double *restrict tz,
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
    int64_t *restrict keval_count_out,
    int n_threads
) {
    int64_t total_kevals = 0;
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(dynamic, 4) \
        reduction(+:total_kevals) num_threads(nt)
#endif
    for (int i = 0; i < n_panels; ++i) {
        int ts = task_ptr[i];
        int te = task_ptr[i + 1];
        if (ts >= te) continue;
        int i_base = i * n_b;
        for (int k = ts; k < te; ++k) {
            int a = task_tgt_local[k];
            int t = i_base + a;
            int j_base = task_src_panel[k] * m_src;
            double x0 = tx[t], y0 = ty[t], z0 = tz[t];
            double acc_r = 0.0, acc_i = 0.0;
            for (int c = 0; c < m_src; ++c) {
                int s = j_base + c;
                double kr_v, ki_v;
                eval_kernel_c128(
                    x0 - sx[s], y0 - sy[s], z0 - sz[s],
                    snx[s], sny[s], snz[s],
                    param, beta_r, beta_i, gamma_r, gamma_i,
                    &kr_v, &ki_v
                );
                double wr = sw_r[s], wi = sw_i[s];
                acc_r += kr_v * wr - ki_v * wi;
                acc_i += kr_v * wi + ki_v * wr;
            }
            out_r[t] += acc_r;
            out_i[t] += acc_i;
            total_kevals += (int64_t)m_src;
        }
    }
    if (keval_count_out) *keval_count_out += total_kevals;
}

/* ---- Build Dense Pair Blocks (for HybridPrecomputeBBQ & Polar-Duffy) ---- */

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

/* ---- Build Analytic P2L Transfer Matrices T_ij for Hybrid ball_p2l_l2p ---- */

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

/* ---- Fused Hybrid Near-Field Apply (Dense + UV + Shared-Ball P2L/L2P) ---- */

void bbq_apply_hybrid_near_f64(
    int n_panels,
    int n_b,
    const int32_t *restrict d_ptr,
    const int32_t *restrict d_src,
    const double *restrict d_blks,
    const int32_t *restrict uv_ptr,
    const int32_t *restrict uv_src,
    const int32_t *restrict uv_rank,
    const int64_t *restrict uv_u_off,
    const int64_t *restrict uv_v_off,
    const double *restrict uv_u,
    const double *restrict uv_v,
    const int32_t *restrict bp_ptr,
    const int32_t *restrict bp_src,
    const int32_t *restrict bp_nmodes,
    const int64_t *restrict bp_t_off,
    const double *restrict bp_t,
    const int32_t *restrict ball_max_modes,
    const int64_t *restrict ball_e_off,
    const double *restrict ball_e,
    const double *restrict x,
    double *restrict y,
    int n_threads
) {
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(dynamic, 2) num_threads(nt)
#endif
    for (int i = 0; i < n_panels; ++i) {
        double yi[512];
        double *acc
            = (n_b <= 512) ? yi : (double *)calloc((size_t)n_b, sizeof(double));
        if (!acc) continue;
        if (n_b <= 512) memset(acc, 0, (size_t)n_b * sizeof(double));

        /* 1. Dense blocks (self + edge + dense fallback) */
        int ds = d_ptr[i], de = d_ptr[i + 1];
        for (int k = ds; k < de; ++k) {
            const double *restrict A
                = d_blks + (size_t)k * (size_t)n_b * (size_t)n_b;
            const double *restrict xj = x + (size_t)d_src[k] * (size_t)n_b;
            int a = 0;
            for (; a + 3 < n_b; a += 4) {
                const double *restrict r0 = A + (size_t)(a + 0) * (size_t)n_b;
                const double *restrict r1 = A + (size_t)(a + 1) * (size_t)n_b;
                const double *restrict r2 = A + (size_t)(a + 2) * (size_t)n_b;
                const double *restrict r3 = A + (size_t)(a + 3) * (size_t)n_b;
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (int c = 0; c < n_b; ++c) {
                    double xc = xj[c];
                    s0 += r0[c] * xc; s1 += r1[c] * xc;
                    s2 += r2[c] * xc; s3 += r3[c] * xc;
                }
                acc[a + 0] += s0; acc[a + 1] += s1;
                acc[a + 2] += s2; acc[a + 3] += s3;
            }
            for (; a < n_b; ++a) {
                const double *restrict r0 = A + (size_t)a * (size_t)n_b;
                double s0 = 0.0;
                for (int c = 0; c < n_b; ++c) s0 += r0[c] * xj[c];
                acc[a] += s0;
            }
        }

        /* 2. Adaptive-SVD low-rank (U_k, V_k) blocks */
        int us = uv_ptr[i], ue = uv_ptr[i + 1];
        double tmp_lr[512];
        for (int k = us; k < ue; ++k) {
            int r = uv_rank[k];
            const double *restrict xj = x + (size_t)uv_src[k] * (size_t)n_b;
            const double *restrict V = uv_v + uv_v_off[k];
            const double *restrict U = uv_u + uv_u_off[k];
            for (int m = 0; m < r; ++m) {
                const double *restrict vr = V + (size_t)m * (size_t)n_b;
                double s0 = 0.0;
                for (int c = 0; c < n_b; ++c) s0 += vr[c] * xj[c];
                tmp_lr[m] = s0;
            }
            for (int a = 0; a < n_b; ++a) {
                const double *restrict ur = U + (size_t)a * (size_t)r;
                double s0 = 0.0;
                for (int m = 0; m < r; ++m) s0 += ur[m] * tmp_lr[m];
                acc[a] += s0;
            }
        }

        /* 3. Shared-ball analytic P2L->L2P blocks: accumulate L_i once, single
           L2P! */
        int bs = bp_ptr[i], be = bp_ptr[i + 1];
        if (bs < be) {
            int mm = ball_max_modes[i];
            double loc_buf[MAX_MODES];
            memset(loc_buf, 0, (size_t)mm * sizeof(double));
            for (int k = bs; k < be; ++k) {
                int nm = bp_nmodes[k];
                const double *restrict xj = x + (size_t)bp_src[k] * (size_t)n_b;
                const double *restrict T = bp_t + bp_t_off[k];
                for (int m = 0; m < nm; ++m) {
                    const double *restrict tr = T + (size_t)m * (size_t)n_b;
                    double s0 = 0.0;
                    for (int c = 0; c < n_b; ++c) s0 += tr[c] * xj[c];
                    loc_buf[m] += s0;
                }
            }
            const double *restrict E = ball_e + ball_e_off[i];
            for (int a = 0; a < n_b; ++a) {
                const double *restrict er = E + (size_t)a * (size_t)mm;
                double s0 = 0.0;
                for (int m = 0; m < mm; ++m) s0 += er[m] * loc_buf[m];
                acc[a] += s0;
            }
        }

        memcpy(y + (size_t)i * (size_t)n_b, acc, (size_t)n_b * sizeof(double));
        if (n_b > 512) free(acc);
    }
}

void bbq_apply_hybrid_near_c128(
    int n_panels,
    int n_b,
    const int32_t *restrict d_ptr,
    const int32_t *restrict d_src,
    const double *restrict d_re,
    const double *restrict d_im,
    const int32_t *restrict uv_ptr,
    const int32_t *restrict uv_src,
    const int32_t *restrict uv_rank,
    const int64_t *restrict uv_u_off,
    const int64_t *restrict uv_v_off,
    const double *restrict uv_ur,
    const double *restrict uv_ui,
    const double *restrict uv_vr,
    const double *restrict uv_vi,
    const int32_t *restrict bp_ptr,
    const int32_t *restrict bp_src,
    const int32_t *restrict bp_nmodes,
    const int64_t *restrict bp_t_off,
    const double *restrict bp_tr,
    const double *restrict bp_ti,
    const int32_t *restrict ball_max_modes,
    const int64_t *restrict ball_e_off,
    const double *restrict ball_e,
    const double *restrict xr,
    const double *restrict xi,
    double *restrict yr,
    double *restrict yi,
    int n_threads
) {
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(dynamic, 2) num_threads(nt)
#endif
    for (int i = 0; i < n_panels; ++i) {
        double buf_r[512], buf_i[512];
        double *ar
            = (n_b <= 512) ? buf_r : (double *)calloc((size_t)n_b, sizeof(double));
        double *ai
            = (n_b <= 512) ? buf_i : (double *)calloc((size_t)n_b, sizeof(double));
        if (!ar || !ai) {
            if (n_b > 512) { free(ar); free(ai); }
            continue;
        }
        if (n_b <= 512) {
            memset(ar, 0, (size_t)n_b * sizeof(double));
            memset(ai, 0, (size_t)n_b * sizeof(double));
        }

        int ds = d_ptr[i], de = d_ptr[i + 1];
        for (int k = ds; k < de; ++k) {
            const double *restrict Ar = d_re + (size_t)k * (size_t)n_b * (size_t)n_b;
            const double *restrict Ai = d_im + (size_t)k * (size_t)n_b * (size_t)n_b;
            const double *restrict xjr = xr + (size_t)d_src[k] * (size_t)n_b;
            const double *restrict xji = xi + (size_t)d_src[k] * (size_t)n_b;
            for (int a = 0; a < n_b; ++a) {
                const double *restrict rr = Ar + (size_t)a * (size_t)n_b;
                const double *restrict ri = Ai + (size_t)a * (size_t)n_b;
                double sr = 0.0, si = 0.0;
                for (int c = 0; c < n_b; ++c) {
                    double vr = xjr[c], vi = xji[c];
                    sr += rr[c] * vr - ri[c] * vi;
                    si += rr[c] * vi + ri[c] * vr;
                }
                ar[a] += sr;
                ai[a] += si;
            }
        }

        int us = uv_ptr[i], ue = uv_ptr[i + 1];
        double tr_lr[512], ti_lr[512];
        for (int k = us; k < ue; ++k) {
            int r = uv_rank[k];
            const double *restrict xjr = xr + (size_t)uv_src[k] * (size_t)n_b;
            const double *restrict xji = xi + (size_t)uv_src[k] * (size_t)n_b;
            const double *restrict Vr = uv_vr + uv_v_off[k];
            const double *restrict Vi = uv_vi + uv_v_off[k];
            const double *restrict Ur = uv_ur + uv_u_off[k];
            const double *restrict Ui = uv_ui + uv_u_off[k];
            for (int m = 0; m < r; ++m) {
                const double *restrict vrr = Vr + (size_t)m * (size_t)n_b;
                const double *restrict vri = Vi + (size_t)m * (size_t)n_b;
                double sr = 0.0, si = 0.0;
                for (int c = 0; c < n_b; ++c) {
                    double vr = xjr[c], vi = xji[c];
                    sr += vrr[c] * vr - vri[c] * vi;
                    si += vrr[c] * vi + vri[c] * vr;
                }
                tr_lr[m] = sr;
                ti_lr[m] = si;
            }
            for (int a = 0; a < n_b; ++a) {
                const double *restrict urr = Ur + (size_t)a * (size_t)r;
                const double *restrict uri = Ui + (size_t)a * (size_t)r;
                double sr = 0.0, si = 0.0;
                for (int m = 0; m < r; ++m) {
                    double vr = tr_lr[m], vi = ti_lr[m];
                    sr += urr[m] * vr - uri[m] * vi;
                    si += urr[m] * vi + uri[m] * vr;
                }
                ar[a] += sr;
                ai[a] += si;
            }
        }

        int bs = bp_ptr[i], be = bp_ptr[i + 1];
        if (bs < be) {
            int mm = ball_max_modes[i];
            double lr_buf[MAX_MODES], li_buf[MAX_MODES];
            memset(lr_buf, 0, (size_t)mm * sizeof(double));
            memset(li_buf, 0, (size_t)mm * sizeof(double));
            for (int k = bs; k < be; ++k) {
                int nm = bp_nmodes[k];
                const double *restrict xjr = xr + (size_t)bp_src[k] * (size_t)n_b;
                const double *restrict xji = xi + (size_t)bp_src[k] * (size_t)n_b;
                const double *restrict Tr = bp_tr + bp_t_off[k];
                const double *restrict Ti = bp_ti + bp_t_off[k];
                for (int m = 0; m < nm; ++m) {
                    const double *restrict trr = Tr + (size_t)m * (size_t)n_b;
                    const double *restrict tri = Ti + (size_t)m * (size_t)n_b;
                    double sr = 0.0, si = 0.0;
                    for (int c = 0; c < n_b; ++c) {
                        double vr = xjr[c], vi = xji[c];
                        sr += trr[c] * vr - tri[c] * vi;
                        si += trr[c] * vi + tri[c] * vr;
                    }
                    lr_buf[m] += sr;
                    li_buf[m] += si;
                }
            }
            /* Note: ball_e is purely real even for Helmholtz! */
            const double *restrict E = ball_e + ball_e_off[i];
            for (int a = 0; a < n_b; ++a) {
                const double *restrict er = E + (size_t)a * (size_t)mm;
                double sr = 0.0, si = 0.0;
                for (int m = 0; m < mm; ++m) {
                    double ev = er[m];
                    sr += ev * lr_buf[m];
                    si += ev * li_buf[m];
                }
                ar[a] += sr;
                ai[a] += si;
            }
        }

        memcpy(yr + (size_t)i * (size_t)n_b, ar, (size_t)n_b * sizeof(double));
        memcpy(yi + (size_t)i * (size_t)n_b, ai, (size_t)n_b * sizeof(double));
        if (n_b > 512) { free(ar); free(ai); }
    }
}

/* ---- Compiled C99+OpenMP One-Sided QBX Baseline (Apples-to-Apples!) ---- */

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

/* ---- Compiled C99+OpenMP O(p) Target-Specific Addition-Theorem Kernels ---- */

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

/* ---- Compiled C99+OpenMP Block-Parallel Column-Pivoted RRQR Compressor ---- */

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


def _i32p(arr: np.ndarray) -> ctypes.POINTER:  # type: ignore[type-arg]
    """Return a ctypes ``int32*`` pointer to contiguous ``arr``."""
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _i64p(arr: np.ndarray) -> ctypes.POINTER:  # type: ignore[type-arg]
    """Return a ctypes ``int64*`` pointer to contiguous ``arr``."""
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))


def _f64p(arr: np.ndarray) -> ctypes.POINTER:  # type: ignore[type-arg]
    """Return a ctypes ``double*`` pointer to contiguous ``arr``."""
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _configure_c_signatures(lib: ctypes.CDLL) -> None:
    """Bind ctypes signatures for all compiled BBQ (Ball + RKE) C99 kernels."""
    ci = ctypes.c_int
    cd = ctypes.c_double
    pi32 = ctypes.POINTER(ctypes.c_int32)
    pi64 = ctypes.POINTER(ctypes.c_int64)
    pf64 = ctypes.POINTER(ctypes.c_double)

    lib.bbq_init_tables.argtypes = []
    lib.bbq_init_tables.restype = None

    lib.bbq_eval_reg_basis_balls_f64.argtypes = [
        ci,
        ci,
        ci,
        ci,
        cd,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.bbq_eval_reg_basis_balls_f64.restype = None

    lib.bbq_p2l_surface_f64.argtypes = [
        ci,
        ci,
        ci,
        ci,
        cd,
        cd,
        cd,
        pf64,
        pf64,
        pi32,
        pi32,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.bbq_p2l_surface_f64.restype = None

    lib.bbq_p2l_surface_c128.argtypes = [
        ci,
        ci,
        ci,
        cd,
        cd,
        cd,
        cd,
        cd,
        pf64,
        pf64,
        pi32,
        pi32,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.bbq_p2l_surface_c128.restype = None

    lib.bbq_l2p_add_f64.argtypes = [ci, ci, ci, pf64, pf64, pf64, ci]
    lib.bbq_l2p_add_f64.restype = None

    lib.bbq_l2p_add_c128.argtypes = [ci, ci, ci, pf64, pf64, pf64, pf64, pf64, ci]
    lib.bbq_l2p_add_c128.restype = None

    lib.octree_p2m_sh_f64.argtypes = [
        ci,
        ci,
        ci,
        ci,
        cd,
        cd,
        cd,
        pf64,
        cd,
        pi32,
        pi32,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.octree_p2m_sh_f64.restype = None

    lib.octree_p2m_sh_c128.argtypes = [
        ci,
        ci,
        ci,
        cd,
        cd,
        cd,
        cd,
        cd,
        pf64,
        cd,
        pi32,
        pi32,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.octree_p2m_sh_c128.restype = None

    lib.octree_m2l_target_grouped_f64.argtypes = [
        ci,
        ci,
        ci,
        ci,
        ci,
        cd,
        cd,
        pf64,
        pf64,
        pi32,
        pi32,
        pi32,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.octree_m2l_target_grouped_f64.restype = ci

    lib.octree_m2l_target_grouped_c128.argtypes = [
        ci,
        ci,
        ci,
        ci,
        cd,
        cd,
        ci,
        pf64,
        pf64,
        pi32,
        pi32,
        pi32,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.octree_m2l_target_grouped_c128.restype = ci

    lib.octree_l2l_to_ball_f64.argtypes = [
        ci,
        ci,
        ci,
        ci,
        ci,
        cd,
        cd,
        pi32,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.octree_l2l_to_ball_f64.restype = None

    lib.octree_l2l_to_ball_c128.argtypes = [
        ci,
        ci,
        ci,
        ci,
        cd,
        cd,
        pi32,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.octree_l2l_to_ball_c128.restype = None

    lib.octree_leaf_l2p_pts_f64.argtypes = [
        ci,
        ci,
        ci,
        cd,
        cd,
        pi32,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.octree_leaf_l2p_pts_f64.restype = None

    lib.octree_leaf_l2p_pts_c128.argtypes = [
        ci,
        ci,
        cd,
        cd,
        pi32,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.octree_leaf_l2p_pts_c128.restype = None

    lib.bbq_self_apply_f64.argtypes = [
        ci,
        ci,
        ci,
        ci,
        cd,
        cd,
        cd,
        pi32,
        pi32,
        pi32,
        pi32,
        pi64,
        pi64,
        pi64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.bbq_self_apply_f64.restype = None

    lib.bbq_self_apply_c128.argtypes = [
        ci,
        ci,
        ci,
        cd,
        cd,
        cd,
        cd,
        cd,
        pi32,
        pi32,
        pi32,
        pi32,
        pi64,
        pi64,
        pi64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.bbq_self_apply_c128.restype = None

    lib.bbq_build_self_blocks_f64.argtypes = [
        ci,
        ci,
        ci,
        ci,
        cd,
        cd,
        cd,
        pi32,
        pi32,
        pi32,
        pi32,
        pi64,
        pi64,
        pi64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.bbq_build_self_blocks_f64.restype = None

    lib.bbq_build_self_blocks_c128.argtypes = [
        ci,
        ci,
        ci,
        cd,
        cd,
        cd,
        cd,
        cd,
        pi32,
        pi32,
        pi32,
        pi32,
        pi64,
        pi64,
        pi64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.bbq_build_self_blocks_c128.restype = None

    lib.bbq_touching_sinh_apply_f64.argtypes = [
        ci,
        ci,
        ci,
        cd,
        ci,
        cd,
        cd,
        cd,
        pf64,
        pf64,
        pf64,
        pf64,
        pi32,
        pi32,
        pi32,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pi64,
        ci,
    ]
    lib.bbq_touching_sinh_apply_f64.restype = None

    lib.bbq_touching_sinh_apply_c128.argtypes = [
        ci,
        ci,
        ci,
        cd,
        cd,
        cd,
        cd,
        cd,
        cd,
        pf64,
        pf64,
        pf64,
        pf64,
        pi32,
        pi32,
        pi32,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pi64,
        ci,
    ]
    lib.bbq_touching_sinh_apply_c128.restype = None

    lib.bbq_smooth_rows_apply_f64.argtypes = [
        ci,
        ci,
        ci,
        ci,
        cd,
        cd,
        cd,
        pi32,
        pi32,
        pi32,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pi64,
        ci,
    ]
    lib.bbq_smooth_rows_apply_f64.restype = None

    lib.bbq_smooth_rows_apply_c128.argtypes = [
        ci,
        ci,
        ci,
        cd,
        cd,
        cd,
        cd,
        cd,
        pi32,
        pi32,
        pi32,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pi64,
        ci,
    ]
    lib.bbq_smooth_rows_apply_c128.restype = None

    lib.bbq_build_pair_blocks_f64.argtypes = [
        ci,
        ci,
        ci,
        ci,
        cd,
        cd,
        cd,
        ci,
        cd,
        cd,
        cd,
        pf64,
        pf64,
        pf64,
        pf64,
        pi32,
        pi32,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.bbq_build_pair_blocks_f64.restype = None

    lib.bbq_build_pair_blocks_c128.argtypes = [
        ci,
        ci,
        ci,
        ci,
        cd,
        cd,
        cd,
        cd,
        cd,
        cd,
        cd,
        cd,
        pf64,
        pf64,
        pf64,
        pf64,
        pi32,
        pi32,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.bbq_build_pair_blocks_c128.restype = None

    lib.bbq_build_p2l_transfers_f64.argtypes = [
        ci,
        ci,
        ci,
        cd,
        cd,
        cd,
        pi32,
        pi32,
        pi32,
        pi64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.bbq_build_p2l_transfers_f64.restype = None

    lib.bbq_build_p2l_transfers_c128.argtypes = [
        ci,
        ci,
        cd,
        cd,
        cd,
        cd,
        cd,
        pi32,
        pi32,
        pi32,
        pi64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.bbq_build_p2l_transfers_c128.restype = None

    lib.bbq_apply_hybrid_near_f64.argtypes = [
        ci,
        ci,
        pi32,
        pi32,
        pf64,
        pi32,
        pi32,
        pi32,
        pi64,
        pi64,
        pf64,
        pf64,
        pi32,
        pi32,
        pi32,
        pi64,
        pf64,
        pi32,
        pi64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.bbq_apply_hybrid_near_f64.restype = None

    lib.bbq_apply_hybrid_near_c128.argtypes = [
        ci,
        ci,
        pi32,
        pi32,
        pf64,
        pf64,
        pi32,
        pi32,
        pi32,
        pi64,
        pi64,
        pf64,
        pf64,
        pf64,
        pf64,
        pi32,
        pi32,
        pi32,
        pi64,
        pf64,
        pf64,
        pi32,
        pi64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.bbq_apply_hybrid_near_c128.restype = None

    lib.qbx_near_p2l_eval_f64.argtypes = [
        ci,
        ci,
        ci,
        ci,
        cd,
        cd,
        cd,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pi32,
        pi32,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.qbx_near_p2l_eval_f64.restype = None

    lib.qbx_near_p2l_eval_c128.argtypes = [
        ci,
        ci,
        ci,
        cd,
        cd,
        cd,
        cd,
        cd,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pi32,
        pi32,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.qbx_near_p2l_eval_c128.restype = None

    lib.bbq_closest_point_pairs_c.argtypes = [
        ci,
        ci,
        ci,
        pf64,
        pf64,
        pi32,
        pi32,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.bbq_closest_point_pairs_c.restype = None

    lib.octree_m2l_build_mats_f64.argtypes = [
        ci,
        ci,
        ci,
        ci,
        cd,
        cd,
        pf64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.octree_m2l_build_mats_f64.restype = ci

    lib.octree_m2l_apply_mats_f64.argtypes = [
        ci,
        ci,
        pi32,
        pi32,
        pi32,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.octree_m2l_apply_mats_f64.restype = None

    lib.octree_m2l_build_mats_c128.argtypes = [
        ci,
        ci,
        ci,
        cd,
        cd,
        ci,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.octree_m2l_build_mats_c128.restype = ci

    lib.octree_m2l_apply_mats_c128.argtypes = [
        ci,
        ci,
        pi32,
        pi32,
        pi32,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.octree_m2l_apply_mats_c128.restype = None

    lib.bbq_target_specific_addthm_f64.argtypes = [
        ci,
        ci,
        ci,
        ci,
        cd,
        cd,
        cd,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pi32,
        pi32,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pi64,
        ci,
    ]
    lib.bbq_target_specific_addthm_f64.restype = None

    lib.bbq_target_specific_addthm_c128.argtypes = [
        ci,
        ci,
        ci,
        cd,
        cd,
        cd,
        cd,
        cd,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pi32,
        pi32,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pf64,
        pi64,
        ci,
    ]
    lib.bbq_target_specific_addthm_c128.restype = None

    lib.bbq_rrqr_compress_blocks_f64.argtypes = [
        ci,
        ci,
        ci,
        cd,
        pi32,
        pf64,
        pf64,
        pi32,
        pf64,
        pf64,
        ci,
    ]
    lib.bbq_rrqr_compress_blocks_f64.restype = None

    lib.bbq_rrqr_compress_blocks_c128.argtypes = [
        ci,
        ci,
        ci,
        cd,
        pi32,
        pf64,
        pf64,
        pf64,
        pi32,
        pf64,
        pf64,
        pf64,
        pf64,
        ci,
    ]
    lib.bbq_rrqr_compress_blocks_c128.restype = None


def _trusted_private_cache_dir(uid: int) -> Path:
    """Return a private ``0o700`` cache directory owned by ``uid``."""
    base = Path(tempfile.gettempdir()) / f"volumential_bbq_fast_{uid}"
    try:
        base.mkdir(mode=0o700, exist_ok=True)
        st_info = os.lstat(base)
        if (
            stat.S_ISDIR(st_info.st_mode)
            and not stat.S_ISLNK(st_info.st_mode)
            and (not hasattr(os, "getuid") or st_info.st_uid == uid)
        ):
            if (st_info.st_mode & 0o077) != 0:
                os.chmod(base, 0o700)
                st_info = os.lstat(base)
            if (st_info.st_mode & 0o077) == 0:
                return base
    except OSError:
        pass
    return Path(tempfile.mkdtemp(prefix=f"volumential_bbq_fast_{uid}_"))


def _can_use_compiled(
    surface: IntrinsicPatchSurface,
    order: int,
    use_compiled: bool,
) -> bool:
    """Return ``True`` iff native C99 kernels are enabled and within bounds."""
    return bool(
        use_compiled and surface.quad_order <= 20 and 0 <= int(order) <= 32
    )


def _get_bbq_fast_lib() -> ctypes.CDLL | None:
    """Compile (or load from disk cache) the C99+OpenMP BBQ shared library."""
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
        cache_dir = _trusted_private_cache_dir(uid)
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
            key_str = f"{ver_out}|{isa_fp}|{' '.join(flags)}|{_BBQ_FAST_C99_SOURCE}"
            digest = hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:24]
            so_path = cache_dir / f"libbbq_fast_{digest}.so"
            if not so_path.exists():
                tmp_c = cache_dir / f"src_{digest}_{os.getpid()}.c"
                tmp_so = cache_dir / f"tmp_{digest}_{os.getpid()}.so"
                try:
                    tmp_c.write_text(_BBQ_FAST_C99_SOURCE, encoding="utf-8")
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
                lib.bbq_init_tables()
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


def bbq_fast_backend_available() -> bool:
    """Return ``True`` when the compiled C99+OpenMP BBQ backend is ready."""
    return _get_bbq_fast_lib() is not None


def bbq_fast_backend_info() -> dict[str, Any]:
    """Return sanitized metadata describing the active C99+OpenMP backend."""
    _get_bbq_fast_lib()
    return dict(_LIB_STATE["info"])


# ---------------------------------------------------------------------------
# 3. Reference Quadrature Tables and Compiled 3D Octree FMM Far Field
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _SelfPolarSinhTable:
    """Geometry-independent reference-square 1D polar-sinh tables for order ``q``."""

    quad_order: int
    n_rad: int
    n_ang: int
    psi_panel_width: float
    n_tris: int
    tri_tgt_node: np.ndarray
    tri_is_u_perp: np.ndarray
    tri_n_rad: np.ndarray
    tri_n_psi: np.ndarray
    tri_lp_off: np.ndarray
    tri_lpar_off: np.ndarray
    tri_w_off: np.ndarray
    all_l_perp: np.ndarray
    all_d_perp: np.ndarray
    all_l_par: np.ndarray
    all_d_par: np.ndarray
    all_w_tri: np.ndarray
    total_quad_pts_per_panel: int


@lru_cache(maxsize=32)
def _build_self_polar_sinh_table(
    quad_order: int,
    n_rad: int,
    n_ang: int,
    psi_panel_width: float,
) -> _SelfPolarSinhTable:
    """Build cached geometry-independent 1D polar-sinh tables on ``[-1, 1]^2``."""
    q = int(quad_order)
    gl_x, _ = leggauss(q)
    gu, gv = np.meshgrid(gl_x, gl_x, indexing="ij")
    u_ref = gu.ravel()
    v_ref = gv.ravel()
    n_b = q * q

    ga, gwa = leggauss(n_ang)
    gr, gwr = leggauss(n_rad)
    t_rad = 0.5 * (gr + 1.0)
    wt_rad = 0.5 * gwr

    tri_tgt: list[int] = []
    tri_u: list[int] = []
    tri_nr: list[int] = []
    tri_np: list[int] = []
    lp_list: list[np.ndarray] = []
    dp_list: list[np.ndarray] = []
    lpar_list: list[np.ndarray] = []
    dpar_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    lp_offs: list[int] = []
    lpar_offs: list[int] = []
    w_offs: list[int] = []

    lp_pos = 0
    lpar_pos = 0
    w_pos = 0
    total_q = 0

    for a in range(n_b):
        u0 = float(u_ref[a])
        v0 = float(v_ref[a])
        tri_specs = (
            (1.0 - u0, 1.0, v0, True),
            (1.0 + u0, -1.0, v0, True),
            (1.0 - v0, 1.0, u0, False),
            (1.0 + v0, -1.0, u0, False),
        )
        for h_perp, sign_perp, par0, is_u_perp in tri_specs:
            if h_perp <= 1e-12:
                continue
            p_min = math.asinh((-1.0 - par0) / h_perp)
            p_max = math.asinh((1.0 - par0) / h_perp)
            if p_min < -0.25 and p_max > 0.25:
                n_lo = max(1, math.ceil(-p_min / psi_panel_width))
                n_hi = max(1, math.ceil(p_max / psi_panel_width))
                cuts = list(np.linspace(p_min, 0.0, n_lo + 1))[:-1] + list(
                    np.linspace(0.0, p_max, n_hi + 1)
                )
            else:
                n_a = max(1, math.ceil((p_max - p_min) / psi_panel_width))
                cuts = list(np.linspace(p_min, p_max, n_a + 1))
            psi = np.concatenate(
                [
                    0.5 * (cuts[k] + cuts[k + 1])
                    + 0.5 * (cuts[k + 1] - cuts[k]) * ga
                    for k in range(len(cuts) - 1)
                ]
            )
            w_psi = np.concatenate(
                [0.5 * (cuts[k + 1] - cuts[k]) * gwa for k in range(len(cuts) - 1)]
            )
            n_psi = len(psi)
            ch = np.cosh(psi)
            sh = np.sinh(psi)

            perp_1d = (u0 if is_u_perp else v0) + t_rad * (sign_perp * h_perp)
            par_2d = par0 + t_rad[:, None] * (h_perp * sh[None, :])
            w_tri = (t_rad * wt_rad)[:, None] * (h_perp * h_perp * ch * w_psi)[
                None, :
            ]
            l_perp, d_perp = lagrange_1d_val_deriv(gl_x, perp_1d)
            l_par, d_par = lagrange_1d_val_deriv(gl_x, par_2d.ravel())

            tri_tgt.append(a)
            tri_u.append(1 if is_u_perp else 0)
            tri_nr.append(n_rad)
            tri_np.append(n_psi)
            lp_offs.append(lp_pos)
            lpar_offs.append(lpar_pos)
            w_offs.append(w_pos)

            lp_f = np.ascontiguousarray(l_perp.ravel(), dtype=np.float64)
            dp_f = np.ascontiguousarray(d_perp.ravel(), dtype=np.float64)
            lpar_f = np.ascontiguousarray(l_par.ravel(), dtype=np.float64)
            dpar_f = np.ascontiguousarray(d_par.ravel(), dtype=np.float64)
            w_f = np.ascontiguousarray(w_tri.ravel(), dtype=np.float64)

            lp_list.append(lp_f)
            dp_list.append(dp_f)
            lpar_list.append(lpar_f)
            dpar_list.append(dpar_f)
            w_list.append(w_f)

            lp_pos += lp_f.size
            lpar_pos += lpar_f.size
            w_pos += w_f.size
            total_q += n_rad * n_psi

    return _SelfPolarSinhTable(
        quad_order=q,
        n_rad=n_rad,
        n_ang=n_ang,
        psi_panel_width=psi_panel_width,
        n_tris=len(tri_tgt),
        tri_tgt_node=np.ascontiguousarray(tri_tgt, dtype=np.int32),
        tri_is_u_perp=np.ascontiguousarray(tri_u, dtype=np.int32),
        tri_n_rad=np.ascontiguousarray(tri_nr, dtype=np.int32),
        tri_n_psi=np.ascontiguousarray(tri_np, dtype=np.int32),
        tri_lp_off=np.ascontiguousarray(lp_offs, dtype=np.int64),
        tri_lpar_off=np.ascontiguousarray(lpar_offs, dtype=np.int64),
        tri_w_off=np.ascontiguousarray(w_offs, dtype=np.int64),
        all_l_perp=np.ascontiguousarray(np.concatenate(lp_list), dtype=np.float64),
        all_d_perp=np.ascontiguousarray(np.concatenate(dp_list), dtype=np.float64),
        all_l_par=np.ascontiguousarray(np.concatenate(lpar_list), dtype=np.float64),
        all_d_par=np.ascontiguousarray(np.concatenate(dpar_list), dtype=np.float64),
        all_w_tri=np.ascontiguousarray(np.concatenate(w_list), dtype=np.float64),
        total_quad_pts_per_panel=int(total_q),
    )


def _barycentric_weights_1d(gl_x: np.ndarray) -> np.ndarray:
    """Return barycentric interpolation weights for 1D Gauss--Legendre nodes."""
    diff = gl_x[:, None] - gl_x[None, :]
    np.fill_diagonal(diff, 1.0)
    return np.ascontiguousarray(1.0 / np.prod(diff, axis=1), dtype=np.float64)


def _gl_sphere_quadrature(n_theta: int) -> tuple[np.ndarray, np.ndarray]:
    """Return exact Gauss--Legendre x equispaced unit-sphere nodes and weights."""
    mu, wmu = leggauss(n_theta)
    st = np.sqrt(np.maximum(0.0, 1.0 - mu * mu))
    n_phi = 2 * n_theta
    phi = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False, dtype=np.float64)
    w_phi = 2.0 * math.pi / float(n_phi)
    pts = np.stack(
        [
            (st[:, None] * np.cos(phi)[None, :]).ravel(),
            (st[:, None] * np.sin(phi)[None, :]).ravel(),
            np.broadcast_to(mu[:, None], (n_theta, n_phi)).ravel(),
        ],
        axis=-1,
    )
    wts = np.broadcast_to(wmu[:, None] * w_phi, (n_theta, n_phi)).ravel()
    return (
        np.ascontiguousarray(pts, dtype=np.float64),
        np.ascontiguousarray(wts, dtype=np.float64),
    )


def _build_panel_upsampling_geometry(
    surface: IntrinsicPatchSurface, q_up: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(l_1d, up_nodes, up_normals, up_weights)`` for order ``q_up``."""
    xu, wu = leggauss(q_up)
    gu, gv = np.meshgrid(xu, xu, indexing="ij")
    lu_1d, _du_1d = lagrange_1d_val_deriv(surface.gl_x, xu)
    lu_2d, du_2d = lagrange_1d_val_deriv(surface.gl_x, gu.ravel())
    lv_2d, dv_2d = lagrange_1d_val_deriv(surface.gl_x, gv.ravel())
    p_grid = surface.panel_nodes.reshape(
        surface.n_panels, surface.quad_order, surface.quad_order, 3
    )
    coords, nrms, jac = eval_intrinsic_patch_chart_batched(
        p_grid, lu_2d, du_2d, lv_2d, dv_2d
    )
    w2d = (wu[:, None] * wu[None, :]).ravel()
    wts = jac * w2d[None, :]
    return (
        np.ascontiguousarray(lu_1d, dtype=np.float64),
        np.ascontiguousarray(coords, dtype=np.float64),
        np.ascontiguousarray(nrms, dtype=np.float64),
        np.ascontiguousarray(wts, dtype=np.float64),
    )


def _select_quadrature_params(
    surface: IntrinsicPatchSurface, tol: float
) -> tuple[int, int, float, int, float, float, float]:
    """Return ``(n_rad, n_ang, psi_pw, n_sinh, sinh_pw, d_sinh_cut, d_mid_cut)``."""
    q = surface.quad_order
    aniso = surface.metric_anisotropy
    if tol <= 5e-10:
        n_rad, n_ang, n_sinh, sinh_pw = max(11, q + 1), 12, max(11, q), 1.95
        d_sinh_cut = 0.45
        d_mid_cut = 1.65 if q <= 8 else 1.40
    elif tol <= 5e-8:
        n_rad, n_ang, n_sinh, sinh_pw = max(10, q + 1), 12, max(10, q), 2.05
        d_sinh_cut = 0.40
        d_mid_cut = 1.55 if q <= 8 else 1.30
    else:
        n_rad, n_ang, n_sinh, sinh_pw = max(9, q), 9, max(9, q - 1), 2.4
        d_sinh_cut = 0.30
        d_mid_cut = 1.15
    psi_pw = min(2.3, max(1.0, 3.0 / max(aniso, 1.0)))
    if aniso > 2.0:
        n_ang = max(n_ang, 14)
        sinh_pw = min(sinh_pw, 1.75 if aniso > 2.6 else 1.95)
    return n_rad, n_ang, psi_pw, n_sinh, sinh_pw, d_sinh_cut, d_mid_cut


def _select_ball_order(tol: float) -> int:
    """Select spherical-harmonic/Bessel local-ball order for ``tol``."""
    if tol <= 2e-9:
        return 14
    if tol <= 5e-8:
        return 12
    return 10


class _CompiledOctreeFarField:
    """Compiled C99+OpenMP spherical-harmonic/Bessel 3D Octree FMM far field.

    Supports Laplace, Yukawa, and Helmholtz (with resonance-free Robin check-
    sphere projection) for fused ``beta*D + gamma*S`` surface layer potentials.
    Translates well-separated octree List-2+ boxes directly into leaf-box local
    expansions and then either directly into BBQ patch balls (``L2L-to-ball``)
    or directly onto target points.
    """

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        spec: FastBBQOperatorSpec,
        *,
        tol: float = 1e-9,
        order_fmm: int | None = None,
        sep_factor: float = 1.95,
        cache_m2l: bool = False,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        self.surface = surface
        self.spec = spec
        self.tol = float(tol)
        self.cache_m2l = bool(cache_m2l)
        self.n_threads = int(n_threads)
        self.order_fmm = (
            _select_ball_order(tol) if order_fmm is None else int(order_fmm)
        )
        self.use_compiled = _can_use_compiled(
            surface, self.order_fmm, bool(use_compiled)
        )
        self.n_modes = (self.order_fmm + 1) * (self.order_fmm + 1)
        self.sep_factor = float(sep_factor)

        n_p = surface.n_panels
        nodes = surface.nodes
        mins = np.min(nodes, axis=0)
        maxs = np.max(nodes, axis=0)
        span = float(np.max(maxs - mins))
        if span <= 0.0:
            span = 1.0
        pad = 1e-5 * span
        extent = span + 2.0 * pad
        origin = 0.5 * (mins + maxs) - 0.5 * extent

        # Select octree depth L so nonempty leaf boxes hold ~1-4 patches
        if n_p <= 24:
            lev = 0
        elif n_p <= 44:
            lev = 2
        elif n_p <= 450:
            lev = 3
        else:
            lev = 4
        self.level = lev
        self.enabled = lev >= 2

        # Flat SoA source geometry arrays
        self._sx = np.ascontiguousarray(nodes[:, 0], dtype=np.float64)
        self._sy = np.ascontiguousarray(nodes[:, 1], dtype=np.float64)
        self._sz = np.ascontiguousarray(nodes[:, 2], dtype=np.float64)
        nrms = surface.normals
        self._snx = np.ascontiguousarray(nrms[:, 0], dtype=np.float64)
        self._sny = np.ascontiguousarray(nrms[:, 1], dtype=np.float64)
        self._snz = np.ascontiguousarray(nrms[:, 2], dtype=np.float64)

        self.panel_to_leaf = np.zeros(n_p, dtype=np.int32)
        self.pt_to_leaf = np.zeros(surface.n_nodes, dtype=np.int32)
        self.near_panels: list[tuple[int, ...]] = []
        self.far_panels: list[tuple[int, ...]] = []
        self._levels_data: list[dict[str, Any]] = []
        self._chk_dirs, self._chk_wts = _gl_sphere_quadrature(self.order_fmm + 1)
        self._n_chk = int(self._chk_dirs.shape[0])
        y_chk, _ = eval_bbq_regular_basis(
            self._chk_dirs, 1.0, self.order_fmm, family="laplace", param=0.0
        )
        self._y_chk_T = np.ascontiguousarray(y_chk.T, dtype=np.float64)
        self.storage_floats = 0

        if not self.enabled:
            self.n_leaves = 1
            self.leaf_centers = np.ascontiguousarray(
                np.mean(surface.panel_centers, axis=0, keepdims=True),
                dtype=np.float64,
            )
            self.leaf_radius = float(
                np.max(np.linalg.norm(nodes - self.leaf_centers[0], axis=-1))
            )
            for i in range(n_p):
                self.near_panels.append(tuple(j for j in range(n_p) if j != i))
                self.far_panels.append(())
            return

        # Build uniform octree hierarchy from lev down to level 2
        nb = 1 << lev
        side = extent / float(nb)
        c_p = surface.panel_centers
        ijk = np.clip(
            np.floor((c_p - origin[None, :]) / side).astype(np.int32), 0, nb - 1
        )
        keys = (ijk[:, 0] * nb + ijk[:, 1]) * nb + ijk[:, 2]
        uniq_keys, inv = np.unique(keys, return_inverse=True)
        n_leaves = int(uniq_keys.size)
        self.n_leaves = n_leaves
        self.panel_to_leaf = np.ascontiguousarray(inv, dtype=np.int32)
        self.pt_to_leaf = np.ascontiguousarray(
            np.repeat(self.panel_to_leaf, surface.n_b), dtype=np.int32
        )

        # CSR panels per leaf box
        order_p = np.argsort(inv, kind="stable").astype(np.int32)
        counts = np.bincount(inv, minlength=n_leaves).astype(np.int32)
        leaf_panel_ptr = np.zeros(n_leaves + 1, dtype=np.int32)
        np.cumsum(counts, out=leaf_panel_ptr[1:])
        self._leaf_panel_ptr = leaf_panel_ptr
        self._leaf_panels = np.ascontiguousarray(order_p, dtype=np.int32)

        # Build box geometry and hierarchy for levels [2, ..., lev]
        # Leaf coordinates and centers
        liz = uniq_keys % nb
        lrem = uniq_keys // nb
        liy = lrem % nb
        lix = lrem // nb
        leaf_ijk = np.column_stack((lix, liy, liz)).astype(np.int32)
        leaf_centers = origin[None, :] + (leaf_ijk.astype(np.float64) + 0.5) * side

        # Actual per-box enclosing radii at leaf level
        leaf_box_radii = np.empty(n_leaves, dtype=np.float64)
        leaf_pts_by_box: list[np.ndarray] = []
        for b in range(n_leaves):
            ps, pe = int(leaf_panel_ptr[b]), int(leaf_panel_ptr[b + 1])
            pids = order_p[ps:pe]
            pts_b = surface.panel_nodes[pids].reshape(-1, 3)
            leaf_pts_by_box.append(pts_b)
            leaf_box_radii[b] = float(
                np.max(np.linalg.norm(pts_b - leaf_centers[b], axis=-1))
            )
        self.leaf_centers = np.ascontiguousarray(leaf_centers, dtype=np.float64)
        self.leaf_box_radii = leaf_box_radii
        self.leaf_radius = float(max(float(np.max(leaf_box_radii)), 0.5 * side))

        # Construct level hierarchy (from coarse level 2 up to leaf level `lev`)
        cur_ijk = leaf_ijk
        cur_centers = self.leaf_centers
        cur_box_radii = leaf_box_radii
        cur_pts_by_box = leaf_pts_by_box
        cur_radius = self.leaf_radius
        cur_side = side
        level_dicts: dict[int, dict[str, Any]] = {}

        for lv in range(lev, 1, -1):
            n_b_lv = int(cur_ijk.shape[0])
            level_dicts[lv] = {
                "level": lv,
                "n_boxes": n_b_lv,
                "ijk": cur_ijk,
                "centers": np.ascontiguousarray(cur_centers, dtype=np.float64),
                "side": float(cur_side),
                "radius": float(cur_radius),
                "box_radii": np.ascontiguousarray(cur_box_radii, dtype=np.float64),
            }
            if lv > 2:
                p_ijk = cur_ijk // 2
                p_nb = 1 << (lv - 1)
                p_keys = (p_ijk[:, 0] * p_nb + p_ijk[:, 1]) * p_nb + p_ijk[:, 2]
                up_keys, p_inv = np.unique(p_keys, return_inverse=True)
                level_dicts[lv]["parent_of"] = np.ascontiguousarray(
                    p_inv, dtype=np.int32
                )
                level_dicts[lv]["octant_of"] = np.ascontiguousarray(
                    (cur_ijk[:, 0] & 1) * 4
                    + (cur_ijk[:, 1] & 1) * 2
                    + (cur_ijk[:, 2] & 1),
                    dtype=np.int32,
                )
                piz = up_keys % p_nb
                prem = up_keys // p_nb
                piy = prem % p_nb
                pix = prem // p_nb
                next_ijk = np.column_stack((pix, piy, piz)).astype(np.int32)
                next_side = 2.0 * cur_side
                next_centers = (
                    origin[None, :] + (next_ijk.astype(np.float64) + 0.5) * next_side
                )
                n_par = int(up_keys.size)
                next_pts_by_box: list[np.ndarray] = []
                next_box_radii = np.empty(n_par, dtype=np.float64)
                for pb in range(n_par):
                    ch_ids = np.flatnonzero(p_inv == pb)
                    pts_pb = np.vstack([cur_pts_by_box[int(c)] for c in ch_ids])
                    next_pts_by_box.append(pts_pb)
                    next_box_radii[pb] = float(
                        np.max(np.linalg.norm(pts_pb - next_centers[pb], axis=-1))
                    )
                next_rad = float(max(float(np.max(next_box_radii)), 0.5 * next_side))
                cur_ijk = next_ijk
                cur_centers = next_centers
                cur_box_radii = next_box_radii
                cur_pts_by_box = next_pts_by_box
                cur_radius = next_rad
                cur_side = next_side

        # Determine List-2 M2L pairs using level check-sphere radius safely:
        # Target check sphere sits at radius `R_level = ld["radius"]`, so require
        # `dist >= sep_factor * (R_level + r_box[a])` to guarantee `r_box[a]/(dist
        # - R_level) <= 1/(sep_factor - 1)`!
        top_lv = 2
        top_d = level_dicts[top_lv]
        n_top = top_d["n_boxes"]
        c_top = top_d["centers"]
        r_top = top_d["box_radii"]
        r_top_lvl = float(top_d["radius"])
        d_top = np.linalg.norm(c_top[:, None, :] - c_top[None, :, :], axis=-1)
        top_m2l_pairs: list[tuple[int, int]] = []
        colleagues: dict[int, set[int]] = {b: set() for b in range(n_top)}
        for b in range(n_top):
            for a in range(n_top):
                if a == b:
                    colleagues[b].add(a)
                elif (
                    d_top[b, a]
                    >= self.sep_factor * (r_top_lvl + float(r_top[a]))
                    + 0.15 * r_top_lvl
                ):
                    top_m2l_pairs.append((b, a))
                else:
                    colleagues[b].add(a)
        top_d["m2l_pairs"] = top_m2l_pairs

        # Refine colleagues down to leaf level
        for lv in range(3, lev + 1):
            ld = level_dicts[lv]
            n_cur = ld["n_boxes"]
            par_of = ld["parent_of"]
            children_of: dict[int, list[int]] = {}
            for c_idx, p_idx in enumerate(par_of):
                children_of.setdefault(int(p_idx), []).append(c_idx)
            ld["children_of"] = children_of

            c_cur = ld["centers"]
            r_cur = ld["box_radii"]
            r_cur_lvl = float(ld["radius"])
            m2l_pairs: list[tuple[int, int]] = []
            next_coll: dict[int, set[int]] = {b: set() for b in range(n_cur)}
            for b in range(n_cur):
                pb = int(par_of[b])
                cb = c_cur[b]
                for pa in colleagues[pb]:
                    for a in children_of.get(pa, ()):
                        if a == b:
                            next_coll[b].add(a)
                        else:
                            dist = float(np.linalg.norm(cb - c_cur[a]))
                            if (
                                dist
                                >= self.sep_factor * (r_cur_lvl + float(r_cur[a]))
                                + 0.15 * r_cur_lvl
                            ):
                                m2l_pairs.append((b, a))
                            else:
                                next_coll[b].add(a)
            ld["m2l_pairs"] = m2l_pairs
            colleagues = next_coll

        # Leaf near/far panel lists derived strictly from leaf colleagues!
        leaf_colleagues = colleagues
        for i in range(n_p):
            bi = int(self.panel_to_leaf[i])
            near_set: list[int] = []
            for bj in sorted(leaf_colleagues[bi]):
                ps, pe = int(leaf_panel_ptr[bj]), int(leaf_panel_ptr[bj + 1])
                for p_id in order_p[ps:pe]:
                    pj = int(p_id)
                    if pj != i:
                        near_set.append(pj)
            near_set_sorted = sorted(near_set)
            near_lookup = set(near_set_sorted)
            near_lookup.add(i)
            self.near_panels.append(tuple(near_set_sorted))
            self.far_panels.append(
                tuple(j for j in range(n_p) if j not in near_lookup)
            )

        # Precompute projection matrices, M2M/L2L octant matrices, and
        # target-grouped M2L plans
        for lv in range(2, lev + 1):
            ld = level_dicts[lv]
            rad = ld["radius"]
            proj_r, proj_i, use_rob = self._build_check_projection_matrix(rad)
            ld["proj_r"] = proj_r
            ld["proj_i"] = proj_i
            ld["use_robin"] = use_rob
            self._pack_m2l_groups(ld)
            ld["t_mats_r"] = None
            ld["t_mats_i"] = None
            if self.cache_m2l and ld["n_groups"] > 0:
                self._precompute_m2l_mats(ld)
            if lv > 2:
                par_rad = level_dicts[lv - 1]["radius"]
                m2m_ops, l2l_ops = self._build_octant_transfer_matrices(
                    child_side=ld["side"],
                    child_rad=rad,
                    parent_rad=par_rad,
                )
                ld["m2m_ops"] = m2m_ops
                ld["l2l_ops"] = l2l_ops
                self.storage_floats += int(m2m_ops.size + l2l_ops.size) * (
                    2 if self.spec.is_complex else 1
                )
            self.storage_floats += int(proj_r.size) * (2 if use_rob else 1)
            self._levels_data.append(ld)

    def _build_check_projection_matrix(
        self, box_radius: float
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Build exact orthogonal check-sphere projection ``(N_modes, N_chk)``."""
        p = self.order_fmm
        u_wts = self._chk_wts
        y_t = self._y_chk_T  # (N_modes, N_chk), orthonormal on unit sphere

        if self.spec.family in ("laplace", "yukawa"):
            # On r = box_radius, reg_basis(box_radius * u) == Y_lm(u) identically!
            proj_r = np.ascontiguousarray(y_t * u_wts[None, :], dtype=np.float64)
            return proj_r, np.zeros_like(proj_r), 0

        # Helmholtz: exact Robin combination when k * box_radius >= 2.0
        kr = self.spec.param * box_radius
        use_rob = 1 if kr >= 2.0 else 0
        from scipy import special as sp

        inv_sc = np.empty(self.n_modes, dtype=np.complex128)
        df = 1.0
        pz = 1.0
        for ell in range(p + 1):
            if ell > 0:
                df *= 2 * ell + 1
                pz *= kr
            sc_l = max(pz / df, 1e-300)
            jl = float(sp.spherical_jn(ell, kr))
            if not use_rob:
                fac = complex(jl / sc_l, 0.0)
            else:
                jlp = float(sp.spherical_jn(ell, kr, derivative=True))
                fac = complex(jl / sc_l, jlp / sc_l)
            inv_sc[ell * ell : (ell + 1) * (ell + 1)] = 1.0 / fac
        proj_c = (inv_sc[:, None] * y_t) * u_wts[None, :]
        return (
            np.ascontiguousarray(proj_c.real, dtype=np.float64),
            np.ascontiguousarray(proj_c.imag, dtype=np.float64),
            use_rob,
        )

    def _build_octant_transfer_matrices(
        self, *, child_side: float, child_rad: float, parent_rad: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build the 8 exact octant M2M and L2L translation matrices."""
        p = self.order_fmm
        n_m = self.n_modes
        u_pts = self._chk_dirs
        u_wts = self._chk_wts
        y_t = self._y_chk_T
        dt = np.complex128 if self.spec.is_complex else np.float64
        m2m = np.empty((8, n_m, n_m), dtype=dt)
        l2l = np.empty((8, n_m, n_m), dtype=dt)

        # M2M: evaluate child outgoing on parent outer check sphere r_out = 2.6 *
        # parent_rad
        r_out = 2.6 * parent_rad
        out_par, _ = eval_bbq_outgoing_and_grad(
            r_out * u_pts,
            parent_rad,
            p,
            family=self.spec.family,
            param=self.spec.param,
        )
        # Diagonal norm on outer check sphere (never vanishes for
        # Laplace/Yukawa/Helmholtz!)
        out_par_diag = np.sum((y_t * u_wts[None, :]) * out_par.T, axis=1)
        m2m_proj = (y_t * u_wts[None, :]) / out_par_diag[:, None]

        # L2L: evaluate parent local on child check sphere r_in = child_rad
        proj_r, proj_i, use_rob = self._build_check_projection_matrix(child_rad)
        l2l_proj: Any = (proj_r + 1j * proj_i) if self.spec.is_complex else proj_r

        half_s = 0.5 * child_side
        for oct_id in range(8):
            sx = half_s if (oct_id & 4) else -half_s
            sy = half_s if (oct_id & 2) else -half_s
            sz = half_s if (oct_id & 1) else -half_s
            shift = np.array([sx, sy, sz], dtype=np.float64)

            # M2M: child center is at +shift relative to parent center
            chk_out = r_out * u_pts - shift[None, :]
            out_ch, _ = eval_bbq_outgoing_and_grad(
                chk_out,
                child_rad,
                p,
                family=self.spec.family,
                param=self.spec.param,
            )
            m2m[oct_id] = (m2m_proj @ out_ch).astype(dt, copy=False)

            # L2L: child check point is at shift + child_rad * u relative to parent
            chk_in = shift[None, :] + child_rad * u_pts
            if self.spec.family == "helmholtz" and use_rob:
                # Numerical radial derivative via analytic spherical Bessel identity
                # Evaluate at r_in + eps and r_in - eps (small 1e-6 * child_rad)
                eps = 1e-6 * child_rad
                rp, _ = eval_bbq_regular_basis(
                    shift[None, :] + (child_rad + eps) * u_pts,
                    parent_rad,
                    p,
                    family="helmholtz",
                    param=self.spec.param,
                )
                rm, _ = eval_bbq_regular_basis(
                    shift[None, :] + (child_rad - eps) * u_pts,
                    parent_rad,
                    p,
                    family="helmholtz",
                    param=self.spec.param,
                )
                rc, _ = eval_bbq_regular_basis(
                    chk_in,
                    parent_rad,
                    p,
                    family="helmholtz",
                    param=self.spec.param,
                )
                reg_comb: Any = rc + (1j / self.spec.param) * (
                    (rp - rm) / (2.0 * eps)
                )
            else:
                reg_comb, _ = eval_bbq_regular_basis(
                    chk_in,
                    parent_rad,
                    p,
                    family=self.spec.family,
                    param=self.spec.param,
                )
            l2l[oct_id] = (l2l_proj @ reg_comb).astype(dt, copy=False)

        return m2m, l2l

    def _pack_m2l_groups(self, ld: dict[str, Any]) -> None:
        """Group level List-2 pairs by unique integer translation offset."""
        pairs: list[tuple[int, int]] = ld["m2l_pairs"]
        n_boxes = ld["n_boxes"]
        ijk = ld["ijk"]
        side = ld["side"]
        shift_map: dict[tuple[int, int, int], int] = {}
        shifts_list: list[tuple[float, float, float]] = []
        per_tgt: list[list[tuple[int, int]]] = [[] for _ in range(n_boxes)]
        for tgt_b, src_b in pairs:
            key = (
                int(ijk[tgt_b, 0] - ijk[src_b, 0]),
                int(ijk[tgt_b, 1] - ijk[src_b, 1]),
                int(ijk[tgt_b, 2] - ijk[src_b, 2]),
            )
            gid = shift_map.get(key)
            if gid is None:
                gid = len(shifts_list)
                shift_map[key] = gid
                shifts_list.append((key[0] * side, key[1] * side, key[2] * side))
            per_tgt[tgt_b].append((src_b, gid))

        tgt_ptr = np.zeros(n_boxes + 1, dtype=np.int32)
        pair_src: list[int] = []
        pair_grp: list[int] = []
        for b in range(n_boxes):
            for sb, g in per_tgt[b]:
                pair_src.append(sb)
                pair_grp.append(g)
            tgt_ptr[b + 1] = len(pair_src)

        ld["n_groups"] = len(shifts_list)
        ld["group_shifts"] = np.ascontiguousarray(
            shifts_list if shifts_list else np.zeros((0, 3), dtype=np.float64),
            dtype=np.float64,
        )
        ld["tgt_ptr"] = tgt_ptr
        ld["pair_src"] = np.ascontiguousarray(pair_src, dtype=np.int32)
        ld["pair_grp"] = np.ascontiguousarray(pair_grp, dtype=np.int32)

    def _precompute_m2l_mats(self, ld: dict[str, Any]) -> None:
        """Precompute compact ``(n_groups, n_modes, n_modes)`` M2L matrices."""
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        if lib is None or ld["n_groups"] <= 0:
            return
        n_g = int(ld["n_groups"])
        n_m = self.n_modes
        if self.spec.family == "helmholtz":
            tr = np.empty((n_g, n_m, n_m), dtype=np.float64)
            ti = np.empty((n_g, n_m, n_m), dtype=np.float64)
            rc_m2l = lib.octree_m2l_build_mats_c128(
                n_g,
                self._n_chk,
                self.order_fmm,
                float(self.spec.param),
                float(ld["radius"]),
                int(ld["use_robin"]),
                _f64p(self._chk_dirs),
                _f64p(ld["group_shifts"]),
                _f64p(ld["proj_r"]),
                _f64p(ld["proj_i"]),
                _f64p(tr),
                _f64p(ti),
                self.n_threads,
            )
            if rc_m2l != 0:
                raise MemoryError("Native M2L matrix allocation failed")
            ld["t_mats_r"] = tr
            ld["t_mats_i"] = ti
            self.storage_floats += int(tr.size + ti.size)
        else:
            tr = np.empty((n_g, n_m, n_m), dtype=np.float64)
            rc_m2l = lib.octree_m2l_build_mats_f64(
                n_g,
                self._n_chk,
                self.order_fmm,
                self.spec.kernel_code,
                float(self.spec.param),
                float(ld["radius"]),
                _f64p(self._chk_dirs),
                _f64p(ld["group_shifts"]),
                _f64p(ld["proj_r"]),
                _f64p(tr),
                self.n_threads,
            )
            if rc_m2l != 0:
                raise MemoryError("Native M2L matrix allocation failed")
            ld["t_mats_r"] = tr
            ld["t_mats_i"] = None
            self.storage_floats += int(tr.size)

    def compute_leaf_locals(
        self,
        density: np.ndarray,
        *,
        n_threads: int = 0,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Run compiled ``P2M -> M2M -> M2L -> L2L`` and return leaf locals.

        Returns ``(loc_re, loc_im)`` where ``loc_im`` is ``None`` for real
        Laplace/Yukawa operators with real density.
        """
        is_cplx = self.spec.is_complex or bool(np.iscomplexobj(density))
        if not self.enabled:
            zeros = np.zeros((1, self.n_modes), dtype=np.float64)
            return (zeros, np.zeros_like(zeros)) if is_cplx else (zeros, None)

        nt = self.n_threads if n_threads == 0 else int(n_threads)
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        sw = density.reshape(self.surface.n_nodes) * self.surface.quad_weights
        leaf_ld = self._levels_data[-1]
        n_leaves = leaf_ld["n_boxes"]

        if not is_cplx:
            sw_r = np.ascontiguousarray(sw, dtype=np.float64)
            mult_by_lv: dict[int, np.ndarray] = {}
            mult_leaf = np.zeros((n_leaves, self.n_modes), dtype=np.float64)
            if lib is not None:
                lib.octree_p2m_sh_f64(
                    n_leaves,
                    self.surface.n_b,
                    self.order_fmm,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    float(complex(self.spec.beta_dl).real),
                    float(complex(self.spec.gamma_sl).real),
                    _f64p(leaf_ld["centers"]),
                    float(leaf_ld["radius"]),
                    _i32p(self._leaf_panel_ptr),
                    _i32p(self._leaf_panels),
                    _f64p(self._sx),
                    _f64p(self._sy),
                    _f64p(self._sz),
                    _f64p(self._snx),
                    _f64p(self._sny),
                    _f64p(self._snz),
                    _f64p(sw_r),
                    _f64p(mult_leaf),
                    nt,
                )
            else:
                self._p2m_numpy_real(leaf_ld, sw_r, mult_leaf)
            mult_by_lv[self.level] = mult_leaf

            # Upward M2M pass
            for idx in range(len(self._levels_data) - 1, 0, -1):
                ld_c = self._levels_data[idx]
                ld_p = self._levels_data[idx - 1]
                mc = mult_by_lv[ld_c["level"]]
                mp = np.zeros((ld_p["n_boxes"], self.n_modes), dtype=np.float64)
                par_of = ld_c["parent_of"]
                oct_of = ld_c["octant_of"]
                m2m_ops = ld_c["m2m_ops"]
                for oct_id in range(8):
                    sel = np.flatnonzero(oct_of == oct_id)
                    if sel.size == 0:
                        continue
                    shifted = mc[sel] @ m2m_ops[oct_id].T
                    np.add.at(mp, par_of[sel], shifted)
                mult_by_lv[ld_p["level"]] = mp

            # M2L + downward L2L pass
            loc_cur = np.zeros(
                (self._levels_data[0]["n_boxes"], self.n_modes), dtype=np.float64
            )
            for idx, ld in enumerate(self._levels_data):
                if idx > 0:
                    loc_next = np.zeros(
                        (ld["n_boxes"], self.n_modes), dtype=np.float64
                    )
                    par_of = ld["parent_of"]
                    oct_of = ld["octant_of"]
                    l2l_ops = ld["l2l_ops"]
                    for oct_id in range(8):
                        sel = np.flatnonzero(oct_of == oct_id)
                        if sel.size == 0:
                            continue
                        loc_next[sel] = loc_cur[par_of[sel]] @ l2l_ops[oct_id].T
                    loc_cur = loc_next
                if ld["n_groups"] > 0:
                    mc = mult_by_lv[ld["level"]]
                    if lib is not None and ld.get("t_mats_r") is not None:
                        lib.octree_m2l_apply_mats_f64(
                            ld["n_boxes"],
                            self.n_modes,
                            _i32p(ld["tgt_ptr"]),
                            _i32p(ld["pair_src"]),
                            _i32p(ld["pair_grp"]),
                            _f64p(ld["t_mats_r"]),
                            _f64p(mc),
                            _f64p(loc_cur),
                            nt,
                        )
                    elif lib is not None:
                        rc_m2l = lib.octree_m2l_target_grouped_f64(
                            ld["n_boxes"],
                            ld["n_groups"],
                            self._n_chk,
                            self.order_fmm,
                            self.spec.kernel_code,
                            float(self.spec.param),
                            float(ld["radius"]),
                            _f64p(self._chk_dirs),
                            _f64p(ld["group_shifts"]),
                            _i32p(ld["tgt_ptr"]),
                            _i32p(ld["pair_src"]),
                            _i32p(ld["pair_grp"]),
                            _f64p(mc),
                            _f64p(ld["proj_r"]),
                            _f64p(loc_cur),
                            nt,
                        )
                        if rc_m2l != 0:
                            raise MemoryError("Native grouped M2L allocation failed")
                    else:
                        self._m2l_numpy(ld, mc, None, loc_cur, None)
            return loc_cur, None

        # Complex path (Helmholtz or complex CFIE / complex density)
        sw_c = np.ascontiguousarray(sw, dtype=np.complex128)
        sw_r = np.ascontiguousarray(sw_c.real, dtype=np.float64)
        sw_i = np.ascontiguousarray(sw_c.imag, dtype=np.float64)
        beta_c = complex(self.spec.beta_dl)
        gamma_c = complex(self.spec.gamma_sl)
        mult_r_lv: dict[int, np.ndarray] = {}
        mult_i_lv: dict[int, np.ndarray] = {}
        mr_leaf = np.zeros((n_leaves, self.n_modes), dtype=np.float64)
        mi_leaf = np.zeros((n_leaves, self.n_modes), dtype=np.float64)

        if lib is not None and self.spec.family == "helmholtz":
            lib.octree_p2m_sh_c128(
                n_leaves,
                self.surface.n_b,
                self.order_fmm,
                float(self.spec.param),
                float(beta_c.real),
                float(beta_c.imag),
                float(gamma_c.real),
                float(gamma_c.imag),
                _f64p(leaf_ld["centers"]),
                float(leaf_ld["radius"]),
                _i32p(self._leaf_panel_ptr),
                _i32p(self._leaf_panels),
                _f64p(self._sx),
                _f64p(self._sy),
                _f64p(self._sz),
                _f64p(self._snx),
                _f64p(self._sny),
                _f64p(self._snz),
                _f64p(sw_r),
                _f64p(sw_i),
                _f64p(mr_leaf),
                _f64p(mi_leaf),
                nt,
            )
        elif lib is not None:
            # Real kernel (Laplace/Yukawa) applied to complex density/coeffs
            # Split into real/imag P2M calls using real kernel
            b_r, b_i = float(beta_c.real), float(beta_c.imag)
            g_r, g_i = float(gamma_c.real), float(gamma_c.imag)
            # Re((b_r + i b_i)(w_r + i w_i)) = b_r w_r - b_i w_i, etc.
            if abs(b_r) > 0.0 or abs(g_r) > 0.0:
                tmp = np.zeros_like(mr_leaf)
                lib.octree_p2m_sh_f64(
                    n_leaves,
                    self.surface.n_b,
                    self.order_fmm,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    b_r,
                    g_r,
                    _f64p(leaf_ld["centers"]),
                    float(leaf_ld["radius"]),
                    _i32p(self._leaf_panel_ptr),
                    _i32p(self._leaf_panels),
                    _f64p(self._sx),
                    _f64p(self._sy),
                    _f64p(self._sz),
                    _f64p(self._snx),
                    _f64p(self._sny),
                    _f64p(self._snz),
                    _f64p(sw_r),
                    _f64p(tmp),
                    nt,
                )
                mr_leaf += tmp
                lib.octree_p2m_sh_f64(
                    n_leaves,
                    self.surface.n_b,
                    self.order_fmm,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    b_r,
                    g_r,
                    _f64p(leaf_ld["centers"]),
                    float(leaf_ld["radius"]),
                    _i32p(self._leaf_panel_ptr),
                    _i32p(self._leaf_panels),
                    _f64p(self._sx),
                    _f64p(self._sy),
                    _f64p(self._sz),
                    _f64p(self._snx),
                    _f64p(self._sny),
                    _f64p(self._snz),
                    _f64p(sw_i),
                    _f64p(tmp),
                    nt,
                )
                mi_leaf += tmp
            if abs(b_i) > 0.0 or abs(g_i) > 0.0:
                tmp = np.zeros_like(mr_leaf)
                lib.octree_p2m_sh_f64(
                    n_leaves,
                    self.surface.n_b,
                    self.order_fmm,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    b_i,
                    g_i,
                    _f64p(leaf_ld["centers"]),
                    float(leaf_ld["radius"]),
                    _i32p(self._leaf_panel_ptr),
                    _i32p(self._leaf_panels),
                    _f64p(self._sx),
                    _f64p(self._sy),
                    _f64p(self._sz),
                    _f64p(self._snx),
                    _f64p(self._sny),
                    _f64p(self._snz),
                    _f64p(sw_i),
                    _f64p(tmp),
                    nt,
                )
                mr_leaf -= tmp
                lib.octree_p2m_sh_f64(
                    n_leaves,
                    self.surface.n_b,
                    self.order_fmm,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    b_i,
                    g_i,
                    _f64p(leaf_ld["centers"]),
                    float(leaf_ld["radius"]),
                    _i32p(self._leaf_panel_ptr),
                    _i32p(self._leaf_panels),
                    _f64p(self._sx),
                    _f64p(self._sy),
                    _f64p(self._sz),
                    _f64p(self._snx),
                    _f64p(self._sny),
                    _f64p(self._snz),
                    _f64p(sw_r),
                    _f64p(tmp),
                    nt,
                )
                mi_leaf += tmp
        else:
            self._p2m_numpy_complex(leaf_ld, sw_c, mr_leaf, mi_leaf)

        mult_r_lv[self.level] = mr_leaf
        mult_i_lv[self.level] = mi_leaf

        # Upward M2M pass
        for idx in range(len(self._levels_data) - 1, 0, -1):
            ld_c = self._levels_data[idx]
            ld_p = self._levels_data[idx - 1]
            mc = mult_r_lv[ld_c["level"]] + 1j * mult_i_lv[ld_c["level"]]
            mp = np.zeros((ld_p["n_boxes"], self.n_modes), dtype=np.complex128)
            par_of = ld_c["parent_of"]
            oct_of = ld_c["octant_of"]
            m2m_ops = ld_c["m2m_ops"]
            for oct_id in range(8):
                sel = np.flatnonzero(oct_of == oct_id)
                if sel.size == 0:
                    continue
                shifted = mc[sel] @ m2m_ops[oct_id].T
                np.add.at(mp, par_of[sel], shifted)
            mult_r_lv[ld_p["level"]] = np.ascontiguousarray(
                mp.real, dtype=np.float64
            )
            mult_i_lv[ld_p["level"]] = np.ascontiguousarray(
                mp.imag, dtype=np.float64
            )

        # M2L + downward L2L pass
        loc_r = np.zeros(
            (self._levels_data[0]["n_boxes"], self.n_modes), dtype=np.float64
        )
        loc_i = np.zeros_like(loc_r)
        for idx, ld in enumerate(self._levels_data):
            if idx > 0:
                lc = loc_r + 1j * loc_i
                ln = np.zeros((ld["n_boxes"], self.n_modes), dtype=np.complex128)
                par_of = ld["parent_of"]
                oct_of = ld["octant_of"]
                l2l_ops = ld["l2l_ops"]
                for oct_id in range(8):
                    sel = np.flatnonzero(oct_of == oct_id)
                    if sel.size == 0:
                        continue
                    ln[sel] = lc[par_of[sel]] @ l2l_ops[oct_id].T
                loc_r = np.ascontiguousarray(ln.real, dtype=np.float64)
                loc_i = np.ascontiguousarray(ln.imag, dtype=np.float64)
            if ld["n_groups"] > 0:
                mr = mult_r_lv[ld["level"]]
                mi = mult_i_lv[ld["level"]]
                if (
                    lib is not None
                    and self.spec.family == "helmholtz"
                    and ld.get("t_mats_r") is not None
                    and ld.get("t_mats_i") is not None
                ):
                    lib.octree_m2l_apply_mats_c128(
                        ld["n_boxes"],
                        self.n_modes,
                        _i32p(ld["tgt_ptr"]),
                        _i32p(ld["pair_src"]),
                        _i32p(ld["pair_grp"]),
                        _f64p(ld["t_mats_r"]),
                        _f64p(ld["t_mats_i"]),
                        _f64p(mr),
                        _f64p(mi),
                        _f64p(loc_r),
                        _f64p(loc_i),
                        nt,
                    )
                elif lib is not None and self.spec.family == "helmholtz":
                    rc_m2l = lib.octree_m2l_target_grouped_c128(
                        ld["n_boxes"],
                        ld["n_groups"],
                        self._n_chk,
                        self.order_fmm,
                        float(self.spec.param),
                        float(ld["radius"]),
                        int(ld["use_robin"]),
                        _f64p(self._chk_dirs),
                        _f64p(ld["group_shifts"]),
                        _i32p(ld["tgt_ptr"]),
                        _i32p(ld["pair_src"]),
                        _i32p(ld["pair_grp"]),
                        _f64p(mr),
                        _f64p(mi),
                        _f64p(ld["proj_r"]),
                        _f64p(ld["proj_i"]),
                        _f64p(loc_r),
                        _f64p(loc_i),
                        nt,
                    )
                    if rc_m2l != 0:
                        raise MemoryError("Native complex M2L allocation failed")
                elif lib is not None:
                    rc_r = lib.octree_m2l_target_grouped_f64(
                        ld["n_boxes"],
                        ld["n_groups"],
                        self._n_chk,
                        self.order_fmm,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        float(ld["radius"]),
                        _f64p(self._chk_dirs),
                        _f64p(ld["group_shifts"]),
                        _i32p(ld["tgt_ptr"]),
                        _i32p(ld["pair_src"]),
                        _i32p(ld["pair_grp"]),
                        _f64p(mr),
                        _f64p(ld["proj_r"]),
                        _f64p(loc_r),
                        nt,
                    )
                    rc_i = lib.octree_m2l_target_grouped_f64(
                        ld["n_boxes"],
                        ld["n_groups"],
                        self._n_chk,
                        self.order_fmm,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        float(ld["radius"]),
                        _f64p(self._chk_dirs),
                        _f64p(ld["group_shifts"]),
                        _i32p(ld["tgt_ptr"]),
                        _i32p(ld["pair_src"]),
                        _i32p(ld["pair_grp"]),
                        _f64p(mi),
                        _f64p(ld["proj_r"]),
                        _f64p(loc_i),
                        nt,
                    )
                    if rc_r != 0 or rc_i != 0:
                        raise MemoryError("Native grouped M2L allocation failed")
                else:
                    self._m2l_numpy(ld, mr, mi, loc_r, loc_i)
        return loc_r, loc_i

    def _p2m_numpy_real(
        self, leaf_ld: dict[str, Any], sw: np.ndarray, out: np.ndarray
    ) -> None:
        """Pure-NumPy fallback for real octree P2M."""
        b_dl = float(complex(self.spec.beta_dl).real)
        g_sl = float(complex(self.spec.gamma_sl).real)
        rad = float(leaf_ld["radius"])
        sw_p = sw.reshape(self.surface.n_panels, self.surface.n_b)
        for b in range(leaf_ld["n_boxes"]):
            ps, pe = int(self._leaf_panel_ptr[b]), int(self._leaf_panel_ptr[b + 1])
            if ps >= pe:
                continue
            pids = self._leaf_panels[ps:pe]
            pts = (
                self.surface.panel_nodes[pids].reshape(-1, 3) - leaf_ld["centers"][b]
            )
            nrm = self.surface.panel_normals[pids].reshape(-1, 3)
            w = sw_p[pids].reshape(-1)
            val, grad = eval_bbq_regular_basis(
                pts,
                rad,
                self.order_fmm,
                family=self.spec.family,
                param=self.spec.param,
            )
            acc = np.zeros(self.n_modes, dtype=np.float64)
            if abs(g_sl) > 0.0:
                acc += g_sl * (val.T @ w)
            if abs(b_dl) > 0.0:
                if grad is None:
                    eps = 1e-6 * rad
                    dn = np.zeros_like(val)
                    for ax in range(3):
                        sh = np.zeros_like(pts)
                        sh[:, ax] = eps
                        vp, _ = eval_bbq_regular_basis(
                            pts + sh,
                            rad,
                            self.order_fmm,
                            family=self.spec.family,
                            param=self.spec.param,
                        )
                        vm, _ = eval_bbq_regular_basis(
                            pts - sh,
                            rad,
                            self.order_fmm,
                            family=self.spec.family,
                            param=self.spec.param,
                        )
                        dn += nrm[:, ax : ax + 1] * ((vp - vm) / (2.0 * eps))
                else:
                    dn = np.sum(grad * nrm[:, None, :], axis=-1)
                acc += b_dl * (dn.T @ w)
            out[b] = acc

    def _p2m_numpy_complex(
        self,
        leaf_ld: dict[str, Any],
        sw_c: np.ndarray,
        out_r: np.ndarray,
        out_i: np.ndarray,
    ) -> None:
        """Pure-NumPy fallback for complex octree P2M."""
        b_dl = complex(self.spec.beta_dl)
        g_sl = complex(self.spec.gamma_sl)
        rad = float(leaf_ld["radius"])
        sw_p = sw_c.reshape(self.surface.n_panels, self.surface.n_b)
        for b in range(leaf_ld["n_boxes"]):
            ps, pe = int(self._leaf_panel_ptr[b]), int(self._leaf_panel_ptr[b + 1])
            if ps >= pe:
                continue
            pids = self._leaf_panels[ps:pe]
            pts = (
                self.surface.panel_nodes[pids].reshape(-1, 3) - leaf_ld["centers"][b]
            )
            nrm = self.surface.panel_normals[pids].reshape(-1, 3)
            w = sw_p[pids].reshape(-1)
            val, grad = eval_bbq_regular_basis(
                pts,
                rad,
                self.order_fmm,
                family=self.spec.family,
                param=self.spec.param,
            )
            acc = np.zeros(self.n_modes, dtype=np.complex128)
            if abs(g_sl) > 0.0:
                acc += g_sl * (val.T @ w)
            if abs(b_dl) > 0.0:
                if grad is None:
                    eps = 1e-6 * rad
                    dn = np.zeros_like(val)
                    for ax in range(3):
                        sh = np.zeros_like(pts)
                        sh[:, ax] = eps
                        vp, _ = eval_bbq_regular_basis(
                            pts + sh,
                            rad,
                            self.order_fmm,
                            family=self.spec.family,
                            param=self.spec.param,
                        )
                        vm, _ = eval_bbq_regular_basis(
                            pts - sh,
                            rad,
                            self.order_fmm,
                            family=self.spec.family,
                            param=self.spec.param,
                        )
                        dn += nrm[:, ax : ax + 1] * ((vp - vm) / (2.0 * eps))
                else:
                    dn = np.sum(grad * nrm[:, None, :], axis=-1)
                acc += b_dl * (dn.T @ w)
            out_r[b] = acc.real
            out_i[b] = acc.imag

    def _m2l_numpy(
        self,
        ld: dict[str, Any],
        mr: np.ndarray,
        mi: np.ndarray | None,
        loc_r: np.ndarray,
        loc_i: np.ndarray | None,
    ) -> None:
        """Pure-NumPy fallback for grouped spherical-harmonic M2L."""
        rad = float(ld["radius"])
        use_rob = bool(ld["use_robin"])
        is_c = mi is not None and loc_i is not None
        mc: Any = (mr + 1j * mi) if (mi is not None and loc_i is not None) else mr
        proj: Any = (ld["proj_r"] + 1j * ld["proj_i"]) if is_c else ld["proj_r"]
        phi_list: list[np.ndarray] = []
        for g in range(ld["n_groups"]):
            pts = ld["group_shifts"][g][None, :] + rad * self._chk_dirs
            ov, og = eval_bbq_outgoing_and_grad(
                pts,
                rad,
                self.order_fmm,
                family=self.spec.family,
                param=self.spec.param,
            )
            if use_rob:
                dn = np.sum(og * self._chk_dirs[:, None, :], axis=-1)
                phi_list.append(ov + (1j / self.spec.param) * dn)
            else:
                phi_list.append(ov)
        for b in range(ld["n_boxes"]):
            ps, pe = int(ld["tgt_ptr"][b]), int(ld["tgt_ptr"][b + 1])
            if ps >= pe:
                continue
            v_chk = np.zeros(
                self._n_chk, dtype=np.complex128 if is_c else np.float64
            )
            for k in range(ps, pe):
                v_chk += (
                    phi_list[int(ld["pair_grp"][k])] @ mc[int(ld["pair_src"][k])]
                )
            res = proj @ v_chk
            if is_c and loc_i is not None:
                loc_r[b] += res.real
                loc_i[b] += res.imag
            else:
                loc_r[b] += np.real(res)

    def translate_leaf_locals_to_balls(
        self,
        leaf_loc_r: np.ndarray,
        leaf_loc_i: np.ndarray | None,
        *,
        ball_to_box: np.ndarray,
        ball_centers: np.ndarray,
        ball_radii: np.ndarray,
        order_ball: int,
        ball_loc_r: np.ndarray,
        ball_loc_i: np.ndarray | None,
        n_threads: int = 0,
    ) -> None:
        """Translate leaf-box local expansions directly into BBQ ball locals."""
        if not self.enabled:
            return
        nt = self.n_threads if n_threads == 0 else int(n_threads)
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        n_balls = int(ball_centers.shape[0])
        y_ball_t = self._y_chk_T[: (order_ball + 1) * (order_ball + 1)]
        y_ball_t = np.ascontiguousarray(y_ball_t, dtype=np.float64)

        if leaf_loc_i is None or ball_loc_i is None:
            if lib is not None:
                lib.octree_l2l_to_ball_f64(
                    n_balls,
                    self._n_chk,
                    self.order_fmm,
                    order_ball,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    float(self.leaf_radius),
                    _i32p(ball_to_box),
                    _f64p(self.leaf_centers),
                    _f64p(ball_centers),
                    _f64p(ball_radii),
                    _f64p(self._chk_dirs),
                    _f64p(self._chk_wts),
                    _f64p(y_ball_t),
                    _f64p(leaf_loc_r),
                    _f64p(ball_loc_r),
                    nt,
                )
            else:
                for b in range(n_balls):
                    box = int(ball_to_box[b])
                    pts = (
                        ball_centers[b][None, :]
                        + ball_radii[b] * self._chk_dirs
                        - self.leaf_centers[box][None, :]
                    )
                    rv, _ = eval_bbq_regular_basis(
                        pts,
                        self.leaf_radius,
                        self.order_fmm,
                        family=self.spec.family,
                        param=self.spec.param,
                    )
                    v_chk = rv @ leaf_loc_r[box]
                    ball_loc_r[b] += y_ball_t @ (self._chk_wts * v_chk)
            return

        if lib is not None and self.spec.family == "helmholtz":
            lib.octree_l2l_to_ball_c128(
                n_balls,
                self._n_chk,
                self.order_fmm,
                order_ball,
                float(self.spec.param),
                float(self.leaf_radius),
                _i32p(ball_to_box),
                _f64p(self.leaf_centers),
                _f64p(ball_centers),
                _f64p(ball_radii),
                _f64p(self._chk_dirs),
                _f64p(self._chk_wts),
                _f64p(y_ball_t),
                _f64p(leaf_loc_r),
                _f64p(leaf_loc_i),
                _f64p(ball_loc_r),
                _f64p(ball_loc_i),
                nt,
            )
        elif lib is not None:
            lib.octree_l2l_to_ball_f64(
                n_balls,
                self._n_chk,
                self.order_fmm,
                order_ball,
                self.spec.kernel_code,
                float(self.spec.param),
                float(self.leaf_radius),
                _i32p(ball_to_box),
                _f64p(self.leaf_centers),
                _f64p(ball_centers),
                _f64p(ball_radii),
                _f64p(self._chk_dirs),
                _f64p(self._chk_wts),
                _f64p(y_ball_t),
                _f64p(leaf_loc_r),
                _f64p(ball_loc_r),
                nt,
            )
            lib.octree_l2l_to_ball_f64(
                n_balls,
                self._n_chk,
                self.order_fmm,
                order_ball,
                self.spec.kernel_code,
                float(self.spec.param),
                float(self.leaf_radius),
                _i32p(ball_to_box),
                _f64p(self.leaf_centers),
                _f64p(ball_centers),
                _f64p(ball_radii),
                _f64p(self._chk_dirs),
                _f64p(self._chk_wts),
                _f64p(y_ball_t),
                _f64p(leaf_loc_i),
                _f64p(ball_loc_i),
                nt,
            )
        else:
            from scipy import special as sp

            for b in range(n_balls):
                box = int(ball_to_box[b])
                pts = (
                    ball_centers[b][None, :]
                    + ball_radii[b] * self._chk_dirs
                    - self.leaf_centers[box][None, :]
                )
                rv, _ = eval_bbq_regular_basis(
                    pts,
                    self.leaf_radius,
                    self.order_fmm,
                    family=self.spec.family,
                    param=self.spec.param,
                )
                v_chk = rv @ (leaf_loc_r[box] + 1j * leaf_loc_i[box])
                proj_v = y_ball_t @ (self._chk_wts * v_chk)
                if self.spec.family == "helmholtz":
                    kr = self.spec.param * ball_radii[b]
                    df, pz = 1.0, 1.0
                    for ell in range(order_ball + 1):
                        if ell > 0:
                            df *= 2 * ell + 1
                            pz *= kr
                        sc_b = max(pz / df, 1e-300)
                        jl = float(sp.spherical_jn(ell, kr))
                        proj_v[ell * ell : (ell + 1) * (ell + 1)] /= jl / sc_b
                ball_loc_r[b] += proj_v.real
                ball_loc_i[b] += proj_v.imag

    def evaluate_leaf_locals_at_nodes(
        self,
        leaf_loc_r: np.ndarray,
        leaf_loc_i: np.ndarray | None,
        out_r: np.ndarray,
        out_i: np.ndarray | None,
        *,
        n_threads: int = 0,
    ) -> None:
        """Evaluate leaf-box local expansions directly at all surface nodes."""
        if not self.enabled:
            return
        nt = self.n_threads if n_threads == 0 else int(n_threads)
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        n_pts = self.surface.n_nodes
        if leaf_loc_i is None or out_i is None:
            if lib is not None:
                lib.octree_leaf_l2p_pts_f64(
                    n_pts,
                    self.order_fmm,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    float(self.leaf_radius),
                    _i32p(self.pt_to_leaf),
                    _f64p(self.leaf_centers),
                    _f64p(self._sx),
                    _f64p(self._sy),
                    _f64p(self._sz),
                    _f64p(leaf_loc_r),
                    _f64p(out_r),
                    nt,
                )
            else:
                for b in range(self.n_leaves):
                    sel = np.flatnonzero(self.pt_to_leaf == b)
                    if sel.size == 0:
                        continue
                    pts = self.surface.nodes[sel] - self.leaf_centers[b][None, :]
                    rv, _ = eval_bbq_regular_basis(
                        pts,
                        self.leaf_radius,
                        self.order_fmm,
                        family=self.spec.family,
                        param=self.spec.param,
                    )
                    out_r[sel] += rv @ leaf_loc_r[b]
            return

        if lib is not None and self.spec.family == "helmholtz":
            lib.octree_leaf_l2p_pts_c128(
                n_pts,
                self.order_fmm,
                float(self.spec.param),
                float(self.leaf_radius),
                _i32p(self.pt_to_leaf),
                _f64p(self.leaf_centers),
                _f64p(self._sx),
                _f64p(self._sy),
                _f64p(self._sz),
                _f64p(leaf_loc_r),
                _f64p(leaf_loc_i),
                _f64p(out_r),
                _f64p(out_i),
                nt,
            )
        elif lib is not None:
            lib.octree_leaf_l2p_pts_f64(
                n_pts,
                self.order_fmm,
                self.spec.kernel_code,
                float(self.spec.param),
                float(self.leaf_radius),
                _i32p(self.pt_to_leaf),
                _f64p(self.leaf_centers),
                _f64p(self._sx),
                _f64p(self._sy),
                _f64p(self._sz),
                _f64p(leaf_loc_r),
                _f64p(out_r),
                nt,
            )
            lib.octree_leaf_l2p_pts_f64(
                n_pts,
                self.order_fmm,
                self.spec.kernel_code,
                float(self.spec.param),
                float(self.leaf_radius),
                _i32p(self.pt_to_leaf),
                _f64p(self.leaf_centers),
                _f64p(self._sx),
                _f64p(self._sy),
                _f64p(self._sz),
                _f64p(leaf_loc_i),
                _f64p(out_i),
                nt,
            )
        else:
            for b in range(self.n_leaves):
                sel = np.flatnonzero(self.pt_to_leaf == b)
                if sel.size == 0:
                    continue
                pts = self.surface.nodes[sel] - self.leaf_centers[b][None, :]
                rv, _ = eval_bbq_regular_basis(
                    pts,
                    self.leaf_radius,
                    self.order_fmm,
                    family=self.spec.family,
                    param=self.spec.param,
                )
                res = rv @ (leaf_loc_r[b] + 1j * leaf_loc_i[b])
                out_r[sel] += res.real
                out_i[sel] += res.imag


# ---------------------------------------------------------------------------
# 4. Optimization 1: GIGAQBX-Style Ball-Expansion-to-Local BBQ (Ball + RKE)
# ---------------------------------------------------------------------------


class BallLocalExpansionBBQ:
    """GIGAQBX-style Ball-Expansion-to-Local BBQ (Ball + RKE) evaluator.

    Single-evaluation accelerator that replaces the ``O(M_b * N_near_src)``
    per-target smooth kernel summation with a compact spherical-harmonic /
    spherical-Bessel local PDE expansion inside each surface patch ball:

    1. **Far-field octree M2L/L2L into BBQ balls**: Translates well-separated
       octree boxes directly into each ball's local expansion ``L_b``.
    2. **Near smooth P2L into BBQ balls**: Accumulates all well-separated
       List-1 non-self panels directly into ``L_b`` once per ball center.
    3. **Fused compiled L2P**: Evaluates all ``M_b`` targets in each ball via
       one small real-basis matrix-vector product ``E_b @ L_b``.
    4. **Matrix-free compiled BBQ (Ball + RKE) singular quadrature**: Applies
       self-patch polar-sinh RKE and close touching-panel sinh-graded RKE
       directly to the density vector without assembling dense blocks.
    """

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        spec: FastBBQOperatorSpec,
        *,
        tol: float = 1e-9,
        ball_order: int | None = None,
        p2l_ratio_cutoff: float | None = None,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        t_setup0 = time.perf_counter()
        self.surface = surface
        self.spec = spec
        self.tol = float(tol)
        self.n_threads = int(n_threads)
        self.ball_order = (
            _select_ball_order(tol) if ball_order is None else int(ball_order)
        )
        self.use_compiled = _can_use_compiled(
            surface, self.ball_order, bool(use_compiled)
        )
        self.n_modes = (self.ball_order + 1) * (self.ball_order + 1)
        self.p2l_ratio_cutoff = (
            (0.35 if tol <= 5e-9 else 0.42)
            if p2l_ratio_cutoff is None
            else float(p2l_ratio_cutoff)
        )

        n_p = surface.n_panels
        q = surface.quad_order
        n_b = surface.n_b
        self.n_balls = n_p

        # 1. Compiled 3D Octree FMM far-field engine
        self._octree = _CompiledOctreeFarField(
            surface,
            spec,
            tol=tol,
            order_fmm=self.ball_order,
            n_threads=self.n_threads,
            use_compiled=self.use_compiled,
        )

        # 2. Quadrature parameters & cached geometry-independent self polar-sinh
        # table
        (
            self._n_rad,
            self._n_ang,
            self._psi_pw,
            self._n_sinh,
            self._sinh_pw,
            self._d_sinh_cut,
            self._d_mid_cut,
        ) = _select_quadrature_params(surface, tol)
        self._self_table = _build_self_polar_sinh_table(
            q, self._n_rad, self._n_ang, self._psi_pw
        )
        self._bary_w = _barycentric_weights_1d(surface.gl_x)
        gl_n, gw_n = leggauss(self._n_sinh)
        self._gl_n = np.ascontiguousarray(gl_n, dtype=np.float64)
        self._gw_n = np.ascontiguousarray(gw_n, dtype=np.float64)

        # 3. Moderate upsampling table for intermediate close rows
        self._q_mid = q + (6 if tol <= 5e-8 else 4)
        self._m_mid = self._q_mid * self._q_mid
        (
            self._mid_l1d,
            mid_nodes,
            mid_nrms,
            mid_wts,
        ) = _build_panel_upsampling_geometry(surface, self._q_mid)
        self._mid_x = np.ascontiguousarray(
            mid_nodes[:, :, 0].ravel(), dtype=np.float64
        )
        self._mid_y = np.ascontiguousarray(
            mid_nodes[:, :, 1].ravel(), dtype=np.float64
        )
        self._mid_z = np.ascontiguousarray(
            mid_nodes[:, :, 2].ravel(), dtype=np.float64
        )
        self._mid_nx = np.ascontiguousarray(
            mid_nrms[:, :, 0].ravel(), dtype=np.float64
        )
        self._mid_ny = np.ascontiguousarray(
            mid_nrms[:, :, 1].ravel(), dtype=np.float64
        )
        self._mid_nz = np.ascontiguousarray(
            mid_nrms[:, :, 2].ravel(), dtype=np.float64
        )
        self._mid_weights = np.ascontiguousarray(mid_wts, dtype=np.float64)

        # 4. Precompute real L2P regular basis matrices E_b (n_p, n_b, n_modes)
        #    and leaf-box L2P matrices E_leaf (n_p, n_b, n_modes) for O(1) far L2P!
        self._ball_centers = np.ascontiguousarray(
            surface.panel_centers, dtype=np.float64
        )
        self._ball_radii = np.ascontiguousarray(
            np.maximum(surface.panel_radii, 1e-12), dtype=np.float64
        )
        self._reg_mats = np.empty((n_p, n_b, self.n_modes), dtype=np.float64)
        self._leaf_reg_mats = np.empty((n_p, n_b, self.n_modes), dtype=np.float64)
        leaf_c_per_panel = np.ascontiguousarray(
            self._octree.leaf_centers[self._octree.panel_to_leaf], dtype=np.float64
        )
        leaf_r_per_panel = np.full(
            n_p, float(self._octree.leaf_radius), dtype=np.float64
        )
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        if lib is not None:
            lib.bbq_eval_reg_basis_balls_f64(
                n_p,
                n_b,
                self.ball_order,
                spec.kernel_code,
                float(spec.param),
                _f64p(self._ball_centers),
                _f64p(self._ball_radii),
                _f64p(self._octree._sx),
                _f64p(self._octree._sy),
                _f64p(self._octree._sz),
                _f64p(self._reg_mats),
                self.n_threads,
            )
            if self._octree.enabled:
                lib.bbq_eval_reg_basis_balls_f64(
                    n_p,
                    n_b,
                    self.ball_order,
                    spec.kernel_code,
                    float(spec.param),
                    _f64p(leaf_c_per_panel),
                    _f64p(leaf_r_per_panel),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._leaf_reg_mats),
                    self.n_threads,
                )
        else:
            for b in range(n_p):
                rv, _ = eval_bbq_regular_basis(
                    surface.panel_nodes[b] - self._ball_centers[b][None, :],
                    float(self._ball_radii[b]),
                    self.ball_order,
                    family=spec.family,
                    param=spec.param,
                )
                self._reg_mats[b] = rv
                if self._octree.enabled:
                    lrv, _ = eval_bbq_regular_basis(
                        surface.panel_nodes[b] - leaf_c_per_panel[b][None, :],
                        float(leaf_r_per_panel[b]),
                        self.ball_order,
                        family=spec.family,
                        param=spec.param,
                    )
                    self._leaf_reg_mats[b] = lrv

        # 5. Partition List-1 near panels using compiled C99+OpenMP closest-point!
        p2l_ptr = np.zeros(n_p + 1, dtype=np.int32)
        p2l_src: list[int] = []
        close_pairs_tgt: list[int] = []
        close_pairs_src: list[int] = []
        sm_direct_pairs: list[tuple[int, int]] = []

        p_radii = surface.panel_radii
        p_widths = surface.panel_widths
        p_centers = surface.panel_centers
        c_dist_all = np.linalg.norm(
            p_centers[:, None, :] - p_centers[None, :, :], axis=-1
        )
        aniso_scale = max(1.0, min(surface.metric_anisotropy, 3.5))
        near_filter_mult = 0.65 * self._d_mid_cut * aniso_scale

        for i in range(n_p):
            ci = self._ball_centers[i]
            ri = float(self._ball_radii[i])
            touch_i = set(surface.touching_neighbors[i])
            for j in self._octree.near_panels[i]:
                c_dist = float(c_dist_all[i, j])
                lb_min = c_dist - float(p_radii[j])
                if lb_min > 0.0 and (ri / lb_min) <= self.p2l_ratio_cutoff:
                    p2l_src.append(j)
                    continue
                pts_j = surface.panel_nodes[j]
                d_min = float(np.min(np.linalg.norm(pts_j - ci[None, :], axis=-1)))
                if d_min > 0.0 and (ri / d_min) <= self.p2l_ratio_cutoff:
                    p2l_src.append(j)
                    continue

                hj = float(p_widths[j])
                gap_lb = c_dist - ri - float(p_radii[j])
                if (j not in touch_i) and gap_lb > near_filter_mult * hj:
                    sm_direct_pairs.append((i, j))
                else:
                    close_pairs_tgt.append(i)
                    close_pairs_src.append(j)
            p2l_ptr[i + 1] = len(p2l_src)

        n_cp = len(close_pairs_tgt)
        cp_tgt_arr = np.ascontiguousarray(close_pairs_tgt, dtype=np.int32)
        cp_src_arr = np.ascontiguousarray(close_pairs_src, dtype=np.int32)
        cp_u0 = np.empty((n_cp, n_b), dtype=np.float64)
        cp_v0 = np.empty((n_cp, n_b), dtype=np.float64)
        cp_dist = np.empty((n_cp, n_b), dtype=np.float64)
        cp_del = np.empty((n_cp, n_b), dtype=np.float64)
        if n_cp > 0:
            if lib is not None:
                lib.bbq_closest_point_pairs_c(
                    n_cp,
                    q,
                    8,
                    _f64p(surface.gl_x),
                    _f64p(self._bary_w),
                    _i32p(cp_tgt_arr),
                    _i32p(cp_src_arr),
                    _f64p(surface.panel_nodes),
                    _f64p(cp_u0),
                    _f64p(cp_v0),
                    _f64p(cp_dist),
                    _f64p(cp_del),
                    self.n_threads,
                )
            else:
                for idx_p in range(n_cp):
                    u_s, v_s, ds, dl = closest_point_on_patch_batch(
                        surface.panel_nodes[close_pairs_tgt[idx_p]],
                        surface.panel_nodes[close_pairs_src[idx_p]],
                        surface.gl_x,
                        n_iter=8,
                    )
                    cp_u0[idx_p] = u_s
                    cp_v0[idx_p] = v_s
                    cp_dist[idx_p] = ds
                    cp_del[idx_p] = dl

        # Vectorized CSR packing of sinh / mid / smooth row tasks (zero Python row
        # loops)
        if sm_direct_pairs:
            sm_d_arr = np.asarray(sm_direct_pairs, dtype=np.int32)
            sm_d_i = np.repeat(sm_d_arr[:, 0], n_b)
            sm_d_j = np.repeat(sm_d_arr[:, 1], n_b)
            sm_d_a = np.tile(np.arange(n_b, dtype=np.int32), len(sm_direct_pairs))
        else:
            sm_d_i = np.empty(0, dtype=np.int32)
            sm_d_j = np.empty(0, dtype=np.int32)
            sm_d_a = np.empty(0, dtype=np.int32)

        if n_cp > 0:
            pair_i_grid = np.broadcast_to(cp_tgt_arr[:, None], (n_cp, n_b))
            pair_j_grid = np.broadcast_to(cp_src_arr[:, None], (n_cp, n_b))
            node_a_grid = np.broadcast_to(
                np.arange(n_b, dtype=np.int32)[None, :], (n_cp, n_b)
            )
            mask_sm = cp_del >= self._d_mid_cut
            mask_mid = (~mask_sm) & (cp_del >= self._d_sinh_cut)
            mask_sh = cp_del < self._d_sinh_cut

            sm_all_i = np.concatenate([sm_d_i, pair_i_grid[mask_sm]])
            sm_all_j = np.concatenate([sm_d_j, pair_j_grid[mask_sm]])
            sm_all_a = np.concatenate([sm_d_a, node_a_grid[mask_sm]])

            mid_all_i = pair_i_grid[mask_mid]
            mid_all_j = pair_j_grid[mask_mid]
            mid_all_a = node_a_grid[mask_mid]

            sh_all_i = pair_i_grid[mask_sh]
            sh_all_j = pair_j_grid[mask_sh]
            sh_all_a = node_a_grid[mask_sh]
            sh_all_u = cp_u0[mask_sh]
            sh_all_v = cp_v0[mask_sh]
            sh_all_d = np.maximum(cp_del[mask_sh], 1e-6)
        else:
            sm_all_i, sm_all_j, sm_all_a = sm_d_i, sm_d_j, sm_d_a
            mid_all_i = mid_all_j = mid_all_a = np.empty(0, dtype=np.int32)
            sh_all_i = sh_all_j = sh_all_a = np.empty(0, dtype=np.int32)
            sh_all_u = sh_all_v = sh_all_d = np.empty(0, dtype=np.float64)

        def _pack_csr_rows(
            i_arr: np.ndarray, *payloads: np.ndarray
        ) -> tuple[np.ndarray, list[np.ndarray]]:
            ptr = np.zeros(n_p + 1, dtype=np.int32)
            if i_arr.size == 0:
                return ptr, [np.ascontiguousarray(p) for p in payloads]
            ord_idx = np.argsort(i_arr, kind="stable")
            cnts = np.bincount(i_arr, minlength=n_p).astype(np.int32)
            np.cumsum(cnts, out=ptr[1:])
            return ptr, [np.ascontiguousarray(p[ord_idx]) for p in payloads]

        self._p2l_ptr = p2l_ptr
        self._p2l_src = np.ascontiguousarray(p2l_src, dtype=np.int32)
        self._sinh_ptr, sh_packed = _pack_csr_rows(
            sh_all_i, sh_all_a, sh_all_j, sh_all_u, sh_all_v, sh_all_d
        )
        (
            self._sinh_tgt_loc,
            self._sinh_src_pan,
            self._sinh_u0,
            self._sinh_v0,
            self._sinh_del,
        ) = sh_packed
        self._mid_ptr, mid_packed = _pack_csr_rows(mid_all_i, mid_all_a, mid_all_j)
        self._mid_tgt_loc, self._mid_src_pan = mid_packed
        self._sm_ptr, sm_packed = _pack_csr_rows(sm_all_i, sm_all_a, sm_all_j)
        self._sm_tgt_loc, self._sm_src_pan = sm_packed

        self.storage_floats = int(
            self._reg_mats.size
            + (self._leaf_reg_mats.size if self._octree.enabled else 0)
            + self._octree.storage_floats
            + self._mid_weights.size * 7
        )
        self.setup_ms = (time.perf_counter() - t_setup0) * 1e3
        self.last_stats: FastBBQApplyStats | None = None

    def _upsample_density_mid(self, dens_pan: np.ndarray) -> np.ndarray:
        """Separably upsample patch density to ``q_mid x q_mid`` via BLAS."""
        n_p = self.surface.n_panels
        q = self.surface.quad_order
        grid = dens_pan.reshape(n_p, q, q)
        tmp = np.matmul(self._mid_l1d[None, :, :], grid)
        out = np.matmul(tmp, self._mid_l1d.T[None, :, :])
        return out.reshape(n_p, self._m_mid) * self._mid_weights

    def apply(
        self,
        density: np.ndarray,
        *,
        n_threads: int | None = None,
    ) -> np.ndarray:
        """Apply ``alpha*I + beta*D + gamma*S`` via Ball-Expansion-to-Local BBQ."""
        t_all0 = time.perf_counter()
        nt = self.n_threads if n_threads is None else int(n_threads)
        surf = self.surface
        n_p, n_b, n_tot = surf.n_panels, surf.n_b, surf.n_nodes
        dens = np.asarray(density).reshape(n_tot)
        is_cplx = self.spec.is_complex or bool(np.iscomplexobj(dens))
        lib = _get_bbq_fast_lib() if self.use_compiled else None

        # Allocate ball local expansions and output vector
        ball_loc_r = np.zeros((n_p, self.n_modes), dtype=np.float64)
        ball_loc_i = np.zeros_like(ball_loc_r) if is_cplx else None
        out_r = np.zeros(n_tot, dtype=np.float64)
        out_i = np.zeros(n_tot, dtype=np.float64) if is_cplx else None

        # Identity term alpha * I
        alpha_c = complex(self.spec.alpha)
        if abs(alpha_c) > 0.0:
            if is_cplx and out_i is not None:
                v_c = dens.astype(np.complex128, copy=False) * alpha_c
                out_r[:] = v_c.real
                out_i[:] = v_c.imag
            else:
                out_r[:] = dens.astype(np.float64, copy=False) * float(alpha_c.real)

        # 1. Far field: Octree FMM M2L/L2L + fast fused real-basis L2P
        t_far0 = time.perf_counter()
        leaf_lr, leaf_li = self._octree.compute_leaf_locals(dens, n_threads=nt)
        if self._octree.enabled:
            panel_leaf_lr = np.ascontiguousarray(
                leaf_lr[self._octree.panel_to_leaf], dtype=np.float64
            )
            if not is_cplx:
                if lib is not None:
                    lib.bbq_l2p_add_f64(
                        n_p,
                        n_b,
                        self.n_modes,
                        _f64p(self._leaf_reg_mats),
                        _f64p(panel_leaf_lr),
                        _f64p(out_r),
                        nt,
                    )
                else:
                    out_r += np.einsum(
                        "bam,bm->ba", self._leaf_reg_mats, panel_leaf_lr
                    ).ravel()
            else:
                assert leaf_li is not None and out_i is not None
                panel_leaf_li = np.ascontiguousarray(
                    leaf_li[self._octree.panel_to_leaf], dtype=np.float64
                )
                if lib is not None:
                    lib.bbq_l2p_add_c128(
                        n_p,
                        n_b,
                        self.n_modes,
                        _f64p(self._leaf_reg_mats),
                        _f64p(panel_leaf_lr),
                        _f64p(panel_leaf_li),
                        _f64p(out_r),
                        _f64p(out_i),
                        nt,
                    )
                else:
                    out_r += np.einsum(
                        "bam,bm->ba", self._leaf_reg_mats, panel_leaf_lr
                    ).ravel()
                    out_i += np.einsum(
                        "bam,bm->ba", self._leaf_reg_mats, panel_leaf_li
                    ).ravel()
        far_ms = (time.perf_counter() - t_far0) * 1e3

        # 2. Near smooth non-self panels: P2L directly into BBQ ball locals
        t_p2l0 = time.perf_counter()
        sw = dens * surf.quad_weights
        p2l_kevals = int(self._p2l_src.size * n_b)
        if self._p2l_src.size > 0:
            if not is_cplx:
                sw_r = np.ascontiguousarray(sw, dtype=np.float64)
                if lib is not None:
                    lib.bbq_p2l_surface_f64(
                        n_p,
                        n_b,
                        self.ball_order,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        float(complex(self.spec.beta_dl).real),
                        float(complex(self.spec.gamma_sl).real),
                        _f64p(self._ball_centers),
                        _f64p(self._ball_radii),
                        _i32p(self._p2l_ptr),
                        _i32p(self._p2l_src),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._snx),
                        _f64p(self._octree._sny),
                        _f64p(self._octree._snz),
                        _f64p(sw_r),
                        _f64p(ball_loc_r),
                        nt,
                    )
                else:
                    self._p2l_numpy(sw_r, ball_loc_r, None)
            else:
                assert ball_loc_i is not None
                sw_c = np.ascontiguousarray(sw, dtype=np.complex128)
                sw_r = np.ascontiguousarray(sw_c.real, dtype=np.float64)
                sw_i = np.ascontiguousarray(sw_c.imag, dtype=np.float64)
                bc = complex(self.spec.beta_dl)
                gc = complex(self.spec.gamma_sl)
                if lib is not None and self.spec.family == "helmholtz":
                    lib.bbq_p2l_surface_c128(
                        n_p,
                        n_b,
                        self.ball_order,
                        float(self.spec.param),
                        float(bc.real),
                        float(bc.imag),
                        float(gc.real),
                        float(gc.imag),
                        _f64p(self._ball_centers),
                        _f64p(self._ball_radii),
                        _i32p(self._p2l_ptr),
                        _i32p(self._p2l_src),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._snx),
                        _f64p(self._octree._sny),
                        _f64p(self._octree._snz),
                        _f64p(sw_r),
                        _f64p(sw_i),
                        _f64p(ball_loc_r),
                        _f64p(ball_loc_i),
                        nt,
                    )
                else:
                    self._p2l_numpy(sw_c, ball_loc_r, ball_loc_i)
        p2l_ms = (time.perf_counter() - t_p2l0) * 1e3

        # 3. Fused L2P evaluation across all balls
        t_l2p0 = time.perf_counter()
        if not is_cplx:
            if lib is not None:
                lib.bbq_l2p_add_f64(
                    n_p,
                    n_b,
                    self.n_modes,
                    _f64p(self._reg_mats),
                    _f64p(ball_loc_r),
                    _f64p(out_r),
                    nt,
                )
            else:
                out_r += np.einsum("bam,bm->ba", self._reg_mats, ball_loc_r).ravel()
        else:
            assert ball_loc_i is not None and out_i is not None
            if lib is not None:
                lib.bbq_l2p_add_c128(
                    n_p,
                    n_b,
                    self.n_modes,
                    _f64p(self._reg_mats),
                    _f64p(ball_loc_r),
                    _f64p(ball_loc_i),
                    _f64p(out_r),
                    _f64p(out_i),
                    nt,
                )
            else:
                out_r += np.einsum("bam,bm->ba", self._reg_mats, ball_loc_r).ravel()
                out_i += np.einsum("bam,bm->ba", self._reg_mats, ball_loc_i).ravel()
        l2p_ms = (time.perf_counter() - t_l2p0) * 1e3

        # 4. Self + close touching BBQ (Ball + RKE) matrix-free singular rules
        t_sing0 = time.perf_counter()
        st = self._self_table
        near_kevals = int(n_p * st.total_quad_pts_per_panel) + p2l_kevals
        ke_sinh = np.zeros(1, dtype=np.int64)
        ke_mid = np.zeros(1, dtype=np.int64)
        ke_sm = np.zeros(1, dtype=np.int64)

        if not is_cplx:
            d_r = np.ascontiguousarray(dens, dtype=np.float64)
            sw_r = np.ascontiguousarray(sw, dtype=np.float64)
            b_dl = float(complex(self.spec.beta_dl).real)
            g_sl = float(complex(self.spec.gamma_sl).real)
            if lib is not None:
                lib.bbq_self_apply_f64(
                    n_p,
                    surf.quad_order,
                    st.n_tris,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    b_dl,
                    g_sl,
                    _i32p(st.tri_tgt_node),
                    _i32p(st.tri_is_u_perp),
                    _i32p(st.tri_n_rad),
                    _i32p(st.tri_n_psi),
                    _i64p(st.tri_lp_off),
                    _i64p(st.tri_lpar_off),
                    _i64p(st.tri_w_off),
                    _f64p(st.all_l_perp),
                    _f64p(st.all_d_perp),
                    _f64p(st.all_l_par),
                    _f64p(st.all_d_par),
                    _f64p(st.all_w_tri),
                    _f64p(surf.panel_nodes),
                    _f64p(d_r),
                    _f64p(out_r),
                    nt,
                )
                if self._sinh_tgt_loc.size > 0:
                    lib.bbq_touching_sinh_apply_f64(
                        n_p,
                        surf.quad_order,
                        self._n_sinh,
                        self._sinh_pw,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        b_dl,
                        g_sl,
                        _f64p(surf.gl_x),
                        _f64p(self._bary_w),
                        _f64p(self._gl_n),
                        _f64p(self._gw_n),
                        _i32p(self._sinh_ptr),
                        _i32p(self._sinh_tgt_loc),
                        _i32p(self._sinh_src_pan),
                        _f64p(self._sinh_u0),
                        _f64p(self._sinh_v0),
                        _f64p(self._sinh_del),
                        _f64p(surf.panel_nodes),
                        _f64p(d_r),
                        _f64p(out_r),
                        _i64p(ke_sinh),
                        nt,
                    )
                if self._mid_tgt_loc.size > 0:
                    mid_sw = np.ascontiguousarray(
                        self._upsample_density_mid(d_r).ravel(), dtype=np.float64
                    )
                    lib.bbq_smooth_rows_apply_f64(
                        n_p,
                        n_b,
                        self._m_mid,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        b_dl,
                        g_sl,
                        _i32p(self._mid_ptr),
                        _i32p(self._mid_tgt_loc),
                        _i32p(self._mid_src_pan),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._mid_x),
                        _f64p(self._mid_y),
                        _f64p(self._mid_z),
                        _f64p(self._mid_nx),
                        _f64p(self._mid_ny),
                        _f64p(self._mid_nz),
                        _f64p(mid_sw),
                        _f64p(out_r),
                        _i64p(ke_mid),
                        nt,
                    )
                if self._sm_tgt_loc.size > 0:
                    lib.bbq_smooth_rows_apply_f64(
                        n_p,
                        n_b,
                        n_b,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        b_dl,
                        g_sl,
                        _i32p(self._sm_ptr),
                        _i32p(self._sm_tgt_loc),
                        _i32p(self._sm_src_pan),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._snx),
                        _f64p(self._octree._sny),
                        _f64p(self._octree._snz),
                        _f64p(sw_r),
                        _f64p(out_r),
                        _i64p(ke_sm),
                        nt,
                    )
            else:
                self._singular_numpy(d_r, out_r, None)
        else:
            assert out_i is not None
            d_c = np.ascontiguousarray(dens, dtype=np.complex128)
            d_r = np.ascontiguousarray(d_c.real, dtype=np.float64)
            d_i = np.ascontiguousarray(d_c.imag, dtype=np.float64)
            sw_c = np.ascontiguousarray(sw, dtype=np.complex128)
            sw_r = np.ascontiguousarray(sw_c.real, dtype=np.float64)
            sw_i = np.ascontiguousarray(sw_c.imag, dtype=np.float64)
            bc = complex(self.spec.beta_dl)
            gc = complex(self.spec.gamma_sl)
            if lib is not None and self.spec.family == "helmholtz":
                lib.bbq_self_apply_c128(
                    n_p,
                    surf.quad_order,
                    st.n_tris,
                    float(self.spec.param),
                    float(bc.real),
                    float(bc.imag),
                    float(gc.real),
                    float(gc.imag),
                    _i32p(st.tri_tgt_node),
                    _i32p(st.tri_is_u_perp),
                    _i32p(st.tri_n_rad),
                    _i32p(st.tri_n_psi),
                    _i64p(st.tri_lp_off),
                    _i64p(st.tri_lpar_off),
                    _i64p(st.tri_w_off),
                    _f64p(st.all_l_perp),
                    _f64p(st.all_d_perp),
                    _f64p(st.all_l_par),
                    _f64p(st.all_d_par),
                    _f64p(st.all_w_tri),
                    _f64p(surf.panel_nodes),
                    _f64p(d_r),
                    _f64p(d_i),
                    _f64p(out_r),
                    _f64p(out_i),
                    nt,
                )
                if self._sinh_tgt_loc.size > 0:
                    lib.bbq_touching_sinh_apply_c128(
                        n_p,
                        surf.quad_order,
                        self._n_sinh,
                        self._sinh_pw,
                        float(self.spec.param),
                        float(bc.real),
                        float(bc.imag),
                        float(gc.real),
                        float(gc.imag),
                        _f64p(surf.gl_x),
                        _f64p(self._bary_w),
                        _f64p(self._gl_n),
                        _f64p(self._gw_n),
                        _i32p(self._sinh_ptr),
                        _i32p(self._sinh_tgt_loc),
                        _i32p(self._sinh_src_pan),
                        _f64p(self._sinh_u0),
                        _f64p(self._sinh_v0),
                        _f64p(self._sinh_del),
                        _f64p(surf.panel_nodes),
                        _f64p(d_r),
                        _f64p(d_i),
                        _f64p(out_r),
                        _f64p(out_i),
                        _i64p(ke_sinh),
                        nt,
                    )
                if self._mid_tgt_loc.size > 0:
                    mid_sw_c = self._upsample_density_mid(d_c).ravel()
                    msw_r = np.ascontiguousarray(mid_sw_c.real, dtype=np.float64)
                    msw_i = np.ascontiguousarray(mid_sw_c.imag, dtype=np.float64)
                    lib.bbq_smooth_rows_apply_c128(
                        n_p,
                        n_b,
                        self._m_mid,
                        float(self.spec.param),
                        float(bc.real),
                        float(bc.imag),
                        float(gc.real),
                        float(gc.imag),
                        _i32p(self._mid_ptr),
                        _i32p(self._mid_tgt_loc),
                        _i32p(self._mid_src_pan),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._mid_x),
                        _f64p(self._mid_y),
                        _f64p(self._mid_z),
                        _f64p(self._mid_nx),
                        _f64p(self._mid_ny),
                        _f64p(self._mid_nz),
                        _f64p(msw_r),
                        _f64p(msw_i),
                        _f64p(out_r),
                        _f64p(out_i),
                        _i64p(ke_mid),
                        nt,
                    )
                if self._sm_tgt_loc.size > 0:
                    lib.bbq_smooth_rows_apply_c128(
                        n_p,
                        n_b,
                        n_b,
                        float(self.spec.param),
                        float(bc.real),
                        float(bc.imag),
                        float(gc.real),
                        float(gc.imag),
                        _i32p(self._sm_ptr),
                        _i32p(self._sm_tgt_loc),
                        _i32p(self._sm_src_pan),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._snx),
                        _f64p(self._octree._sny),
                        _f64p(self._octree._snz),
                        _f64p(sw_r),
                        _f64p(sw_i),
                        _f64p(out_r),
                        _f64p(out_i),
                        _i64p(ke_sm),
                        nt,
                    )
            else:
                self._singular_numpy(d_c, out_r, out_i)

        near_kevals += int(ke_sinh[0] + ke_mid[0] + ke_sm[0])
        sing_ms = (time.perf_counter() - t_sing0) * 1e3
        tot_ms = (time.perf_counter() - t_all0) * 1e3

        self.last_stats = FastBBQApplyStats(
            method="ball_local_expansion_bbq",
            setup_ms=float(self.setup_ms),
            apply_ms=float(tot_ms),
            far_apply_ms=float(far_ms),
            p2l_apply_ms=float(p2l_ms),
            l2p_apply_ms=float(l2p_ms),
            singular_apply_ms=float(sing_ms),
            near_apply_ms=float(p2l_ms + l2p_ms + sing_ms),
            runtime_near_kernel_evals=int(near_kevals),
            runtime_far_kernel_evals=0,
            n_balls=int(self.n_balls),
            ball_order=int(self.ball_order),
            n_modes=int(self.n_modes),
            storage_floats=int(self.storage_floats),
            storage_mb=float(self.storage_floats * 8 / (1024.0 * 1024.0)),
        )
        if is_cplx and out_i is not None:
            return out_r + 1j * out_i
        return out_r

    def _p2l_numpy(
        self,
        sw: np.ndarray,
        loc_r: np.ndarray,
        loc_i: np.ndarray | None,
    ) -> None:
        """Pure-NumPy fallback for near-smooth P2L into BBQ balls."""
        n_p, n_b = self.surface.n_panels, self.surface.n_b
        sw_p = sw.reshape(n_p, n_b)
        bc = complex(self.spec.beta_dl)
        gc = complex(self.spec.gamma_sl)
        for i in range(n_p):
            ps, pe = int(self._p2l_ptr[i]), int(self._p2l_ptr[i + 1])
            if ps >= pe:
                continue
            pids = self._p2l_src[ps:pe]
            pts = (
                self.surface.panel_nodes[pids].reshape(-1, 3) - self._ball_centers[i]
            )
            nrm = self.surface.panel_normals[pids].reshape(-1, 3)
            w = sw_p[pids].reshape(-1)
            ov, og = eval_bbq_outgoing_and_grad(
                pts,
                float(self._ball_radii[i]),
                self.ball_order,
                family=self.spec.family,
                param=self.spec.param,
            )
            acc = np.zeros(
                self.n_modes,
                dtype=np.complex128 if loc_i is not None else np.float64,
            )
            if abs(gc) > 0.0:
                acc += (gc if loc_i is not None else float(gc.real)) * (ov.T @ w)
            if abs(bc) > 0.0:
                dn = np.sum(og * nrm[:, None, :], axis=-1)
                acc += (bc if loc_i is not None else float(bc.real)) * (dn.T @ w)
            if loc_i is not None:
                loc_r[i] += np.real(acc)
                loc_i[i] += np.imag(acc)
            else:
                loc_r[i] += np.real(acc)

    def _singular_numpy(
        self,
        dens: np.ndarray,
        out_r: np.ndarray,
        out_i: np.ndarray | None,
    ) -> None:
        """Pure-NumPy fallback for self + touching singular rules."""
        from volumential.fmm.compressed_bbq import (
            _build_self_patch_blocks,
            _eval_separable_sinh_row,
        )

        surf = self.surface
        n_p, n_b, q = surf.n_panels, surf.n_b, surf.quad_order
        is_c = out_i is not None
        d_pan = dens.reshape(n_p, n_b)
        acc = np.zeros((n_p, n_b), dtype=np.complex128 if is_c else np.float64)
        bc: Any = (
            complex(self.spec.beta_dl)
            if is_c
            else float(complex(self.spec.beta_dl).real)
        )
        gc: Any = (
            complex(self.spec.gamma_sl)
            if is_c
            else float(complex(self.spec.gamma_sl).real)
        )

        for coeff, lk in ((bc, "double"), (gc, "single")):
            if abs(coeff) == 0.0:
                continue
            lk_t: Literal["single", "double"] = (
                "double" if lk == "double" else "single"
            )
            ks = BBQKernelSpec(self.spec.family, lk_t, self.spec.param)
            sb, _, _ = _build_self_patch_blocks(
                surf,
                ks,
                part="full",
                n_rad=self._n_rad,
                n_ang=self._n_ang,
                psi_panel_width=self._psi_pw,
            )
            acc += coeff * np.einsum("pab,pb->pa", sb, d_pan)
            for i in range(n_p):
                for k in range(int(self._sinh_ptr[i]), int(self._sinh_ptr[i + 1])):
                    a = int(self._sinh_tgt_loc[k])
                    j = int(self._sinh_src_pan[k])
                    y_mat = np.ascontiguousarray(
                        surf.panel_nodes[j].reshape(q, q * 3)
                    )
                    rv, _, _ = _eval_separable_sinh_row(
                        surf.panel_nodes[i, a],
                        y_mat,
                        surf.gl_x,
                        float(self._sinh_u0[k]),
                        float(self._sinh_v0[k]),
                        float(self._sinh_del[k]),
                        ks,
                        part="full",
                        n_pts=self._n_sinh,
                        panel_width=self._sinh_pw,
                    )
                    acc[i, a] += coeff * np.dot(rv, d_pan[j])
            mid_sw = self._upsample_density_mid(d_pan)
            mid_pts = np.stack(
                [self._mid_x, self._mid_y, self._mid_z], axis=-1
            ).reshape(n_p, self._m_mid, 3)
            mid_nrm = np.stack(
                [self._mid_nx, self._mid_ny, self._mid_nz], axis=-1
            ).reshape(n_p, self._m_mid, 3)
            for i in range(n_p):
                for k in range(int(self._mid_ptr[i]), int(self._mid_ptr[i + 1])):
                    a = int(self._mid_tgt_loc[k])
                    j = int(self._mid_src_pan[k])
                    kv = eval_windowed_kernel(
                        surf.panel_nodes[i, a : a + 1] - mid_pts[j],
                        mid_nrm[j] if lk == "double" else None,
                        ks,
                        part="full",
                    )
                    acc[i, a] += coeff * np.dot(kv, mid_sw[j])
            sw_p = d_pan * surf.panel_weights
            for i in range(n_p):
                for k in range(int(self._sm_ptr[i]), int(self._sm_ptr[i + 1])):
                    a = int(self._sm_tgt_loc[k])
                    j = int(self._sm_src_pan[k])
                    kv = eval_windowed_kernel(
                        surf.panel_nodes[i, a : a + 1] - surf.panel_nodes[j],
                        surf.panel_normals[j] if lk == "double" else None,
                        ks,
                        part="full",
                    )
                    acc[i, a] += coeff * np.dot(kv, sw_p[j])

        if is_c and out_i is not None:
            out_r += acc.real.ravel()
            out_i += acc.imag.ravel()
        else:
            out_r += np.real(acc).ravel()


# ---------------------------------------------------------------------------
# 5. Optimization 2: Hybrid Precompute BBQ (Ball + RKE) for Repeated Applies
# ---------------------------------------------------------------------------


def _randomized_or_exact_svd_compress(
    block: np.ndarray,
    *,
    tol: float,
    ref_norm: float,
    dense_breakeven: float = 0.85,
) -> tuple[np.ndarray, np.ndarray | None, int, bool]:
    """Compress an ``(m, n)`` block via rank-checked randomized ID/SVD.

    Enforces the strict dense-fallback guard
    ``if k * (m + n) >= dense_breakeven * m * n: store dense``, guaranteeing
    compressed storage is strictly ``<=`` dense storage on every pair.

    Returns ``(u_factor, v_factor, rank, is_dense)``.
    """
    m, n = block.shape
    frob_norm = float(np.linalg.norm(block, "fro"))
    thresh = float(tol) * max(
        float(ref_norm), frob_norm / math.sqrt(max(min(m, n), 1)), 1e-15
    )
    max_k = math.floor((float(dense_breakeven) * float(m * n)) / float(m + n))
    if max_k <= 0:
        return np.ascontiguousarray(block), None, min(m, n), True

    # Fast rank-checked randomized range finder for moderate/large blocks
    k_probe = min(max_k + 8, m, n)
    if k_probe < int(0.65 * min(m, n)) and min(m, n) >= 48:
        rng = np.random.default_rng(17)
        omega = rng.standard_normal((n, k_probe))
        y_mat = block @ omega
        q_mat, _ = np.linalg.qr(y_mat, mode="reduced")
        b_small = q_mat.conj().T @ block
        res_est = float(np.linalg.norm(block - q_mat @ b_small, "fro"))
        if res_est <= 0.5 * thresh:
            ub, sv, vh = sla.svd(b_small, full_matrices=False, check_finite=False)
            k = int(np.sum(sv > thresh))
            if k == 0:
                dt = block.dtype
                return (
                    np.empty((m, 0), dtype=dt),
                    np.empty((0, n), dtype=dt),
                    0,
                    False,
                )
            if k * (m + n) < float(dense_breakeven) * float(m * n):
                u_k = np.ascontiguousarray((q_mat @ ub[:, :k]) * sv[None, :k])
                v_k = np.ascontiguousarray(vh[:k, :])
                return u_k, v_k, k, False
            return np.ascontiguousarray(block), None, min(m, n), True

    # Exact thin SVD fallback when numerical rank approaches break-even
    u_full, sv, vh = sla.svd(block, full_matrices=False, check_finite=False)
    k = int(np.sum(sv > thresh))
    if k == 0:
        dt = block.dtype
        return np.empty((m, 0), dtype=dt), np.empty((0, n), dtype=dt), 0, False
    if k * (m + n) < float(dense_breakeven) * float(m * n):
        u_k = np.ascontiguousarray(u_full[:, :k] * sv[None, :k])
        v_k = np.ascontiguousarray(vh[:k, :])
        return u_k, v_k, k, False
    return np.ascontiguousarray(block), None, min(m, n), True


def _select_analytic_ball_order_for_pair(
    rho: float, tol: float, max_order: int
) -> int | None:
    """Return analytic ball order ``p_ij`` for separation ``rho = R_i / d_min``.

    Returns ``None`` if the pair is too close for an accurate ball transfer
    within ``max_order``.
    """
    if rho <= 0.0 or rho >= 0.45:
        return None
    # Calibrated against smooth-surface solid-harmonic/Bessel addition errors:
    # at rho=0.35, p=12 gives ~5e-10; scales as log(tol)/log(rho) with smooth
    # prefactor.
    est = math.ceil(0.60 * (math.log(max(0.25 * tol, 1e-16)) / math.log(rho)))
    p_ord = max(3, int(est))
    if p_ord > max_order:
        return None
    return p_ord


def _eval_addthm_numpy_pair(
    targets: np.ndarray,
    centers: np.ndarray,
    sources: np.ndarray,
    src_normals: np.ndarray,
    src_weights: np.ndarray,
    spec: FastBBQOperatorSpec,
    order: int,
) -> np.ndarray:
    """Pure-NumPy ``O(p)`` Legendre addition-theorem fallback evaluator."""
    from scipy.special import spherical_in, spherical_jn, spherical_kn, spherical_yn

    a = targets - centers
    rx = np.linalg.norm(a, axis=-1)
    safe_rx = np.where(rx > 1e-15, rx, 1.0)
    a_hat = np.where(rx[:, None] > 1e-15, a / safe_rx[:, None], 0.0)

    b = sources[None, :, :] - centers[:, None, :]
    ry = np.linalg.norm(b, axis=-1)
    inv_ry = 1.0 / np.maximum(ry, 1e-30)
    b_hat = b * inv_ry[:, :, None]
    mu = np.clip(np.sum(a_hat[:, None, :] * b_hat, axis=-1), -1.0, 1.0)
    nu_b = np.sum(b_hat * src_normals[None, :, :], axis=-1)
    nu_perp = (
        np.sum(a_hat[:, None, :] * src_normals[None, :, :], axis=-1) - mu * nu_b
    )

    is_c = spec.is_complex or bool(np.iscomplexobj(src_weights))
    dt = np.complex128 if is_c else np.float64
    s_sl = np.zeros((len(targets), len(sources)), dtype=dt)
    s_dl = np.zeros((len(targets), len(sources)), dtype=dt)

    pl_m2 = np.zeros_like(mu)
    pl_m1 = np.ones_like(mu)
    dpl_m2 = np.zeros_like(mu)
    dpl_m1 = np.zeros_like(mu)

    if spec.family == "laplace":
        rho = rx[:, None] * inv_ry
        rhol = np.ones_like(rho)
        for ell in range(order + 1):
            if ell == 0:
                pl = np.ones_like(mu)
                dpl = np.zeros_like(mu)
            elif ell == 1:
                pl = mu
                dpl = np.ones_like(mu)
            else:
                pl = ((2 * ell - 1) * mu * pl_m1 - (ell - 1) * pl_m2) / float(ell)
                dpl = (2 * ell - 1) * pl_m1 + dpl_m2
            if spec.has_sl:
                s_sl += rhol * pl
            if spec.has_dl:
                s_dl += rhol * (-(ell + 1) * nu_b * pl + nu_perp * dpl)
            rhol = rhol * rho
            pl_m2, pl_m1 = pl_m1, pl
            dpl_m2, dpl_m1 = dpl_m1, dpl
        inv_4pi = 1.0 / (4.0 * math.pi)
        bc = (
            complex(spec.beta_dl)
            if dt == np.complex128
            else float(complex(spec.beta_dl).real)
        )
        gc = (
            complex(spec.gamma_sl)
            if dt == np.complex128
            else float(complex(spec.gamma_sl).real)
        )
        k_mat = (inv_4pi * inv_ry) * (gc * s_sl + bc * inv_ry * s_dl)
        return k_mat @ src_weights

    if spec.family == "yukawa":
        kap = float(spec.param)
        w = kap * ry
        inv_w = 1.0 / np.maximum(w, 1e-30)
        pref = kap / (2.0 * math.pi * math.pi)
        for ell in range(order + 1):
            if ell == 0:
                pl = np.ones_like(mu)
                dpl = np.zeros_like(mu)
            elif ell == 1:
                pl = mu
                dpl = np.ones_like(mu)
            else:
                pl = ((2 * ell - 1) * mu * pl_m1 - (ell - 1) * pl_m2) / float(ell)
                dpl = (2 * ell - 1) * pl_m1 + dpl_m2
            rg = pref * (2 * ell + 1) * spherical_in(ell, kap * rx)[:, None]
            kl = spherical_kn(ell, w)
            if spec.has_sl:
                s_sl += rg * kl * pl
            if spec.has_dl:
                dkl = -spherical_kn(ell + 1, w) + ell * inv_w * kl
                s_dl += rg * (kap * dkl * nu_b * pl + inv_ry * kl * nu_perp * dpl)
            pl_m2, pl_m1 = pl_m1, pl
            dpl_m2, dpl_m1 = dpl_m1, dpl
        bc = (
            complex(spec.beta_dl)
            if dt == np.complex128
            else float(complex(spec.beta_dl).real)
        )
        gc = (
            complex(spec.gamma_sl)
            if dt == np.complex128
            else float(complex(spec.gamma_sl).real)
        )
        return (gc * s_sl + bc * s_dl) @ src_weights

    # Helmholtz
    kv = float(spec.param)
    w = kv * ry
    inv_w = 1.0 / np.maximum(w, 1e-30)
    pref = kv / (4.0 * math.pi)
    for ell in range(order + 1):
        if ell == 0:
            pl = np.ones_like(mu)
            dpl = np.zeros_like(mu)
        elif ell == 1:
            pl = mu
            dpl = np.ones_like(mu)
        else:
            pl = ((2 * ell - 1) * mu * pl_m1 - (ell - 1) * pl_m2) / float(ell)
            dpl = (2 * ell - 1) * pl_m1 + dpl_m2
        rg = pref * (2 * ell + 1) * spherical_jn(ell, kv * rx)[:, None]
        jl = spherical_jn(ell, w)
        yl = spherical_yn(ell, w)
        ihl = -yl + 1j * jl
        if spec.has_sl:
            s_sl += rg * ihl * pl
        if spec.has_dl:
            djl = -spherical_jn(ell + 1, w) + ell * inv_w * jl
            dyl = -spherical_yn(ell + 1, w) + ell * inv_w * yl
            dihl = -dyl + 1j * djl
            s_dl += rg * (kv * dihl * nu_b * pl + inv_ry * ihl * nu_perp * dpl)
        pl_m2, pl_m1 = pl_m1, pl
        dpl_m2, dpl_m1 = dpl_m1, dpl
    return (
        complex(spec.gamma_sl) * s_sl + complex(spec.beta_dl) * s_dl
    ) @ src_weights


def eval_reducible_pde_addition_theorem(
    targets: np.ndarray,
    centers: np.ndarray,
    sources: np.ndarray,
    weights: np.ndarray,
    *,
    pde: ReduciblePDEKind,
    order: int = 14,
    param: float = 2.0,
    aniso_matrix: np.ndarray | None = None,
    drift_vec: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate ``O(p)`` Legendre addition-theorem sums for reducible 3D PDEs.

    Demonstrates that the same ``O(p)`` spherical-harmonic addition-theorem
    reduction (collapsing ``(p + 1)^2`` orthonormal sphere harmonics into a 1D
    ``p + 1`` Legendre recurrence ``P_l(a_hat . b_hat)``) extends directly
    beyond Laplace, Yukawa, and Helmholtz to other isotropic and reducible
    orthonormal sphere bases:

    - ``"biharmonic"`` (``Delta^2 G = delta``, ``G(x, y) = -|x - y| / (8*pi)``):
      ``G = -(r_y / (8*pi)) * sum_l [rho^(l+2)/(2l+3) - rho^l/(2l-1)] P_l(mu)``.
    - ``"modified_biharmonic"`` (``(Delta - kappa^2) Delta G = delta``):
      ``G = (G_Laplace - G_Yukawa(kappa)) / kappa^2``.
    - ``"anisotropic_diffusion"`` (``-div(A grad G) = delta``, SPD ``A``):
      Coordinate whitening ``x~ = A^{-1/2} x``, ``y~ = A^{-1/2} y``,
      ``c~ = A^{-1/2} c`` reduces identically to ``O(p)`` Laplace divided by
      ``sqrt(det A)``.
    - ``"advection_diffusion"`` (``-Delta G + 2 b . grad G + c0 G = delta``):
      Diagonal exponential gauge ``exp(b . (x - y)) * G_Yukawa(kappa)`` with
      ``kappa = sqrt(|b|^2 + c0)`` reduces identically to ``O(p)`` Yukawa.
    """
    from scipy.special import spherical_in, spherical_kn

    x = np.asarray(targets, dtype=np.float64)
    c = np.asarray(centers, dtype=np.float64)
    y = np.asarray(sources, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if c.ndim == 1:
        c = np.broadcast_to(c[None, :], x.shape)

    if pde == "anisotropic_diffusion":
        if aniso_matrix is None:
            raise ValueError("aniso_matrix is required for anisotropic_diffusion")
        a_mat = np.asarray(aniso_matrix, dtype=np.float64)
        eigvals, eigvecs = np.linalg.eigh(a_mat)
        if np.any(eigvals <= 0.0):
            raise ValueError("aniso_matrix must be symmetric positive definite")
        a_inv_half = (eigvecs * (1.0 / np.sqrt(eigvals))[None, :]) @ eigvecs.T
        det_inv_half = float(1.0 / np.sqrt(np.prod(eigvals)))
        xw = x @ a_inv_half.T
        cw = c @ a_inv_half.T
        yw = y @ a_inv_half.T
        spec_lap = FastBBQOperatorSpec(
            "laplace", 0.0, alpha=0.0, beta_dl=0.0, gamma_sl=1.0
        )
        return det_inv_half * _eval_addthm_numpy_pair(
            xw, cw, yw, np.zeros_like(yw), w, spec_lap, order
        )

    if pde == "advection_diffusion":
        if drift_vec is None:
            raise ValueError("drift_vec is required for advection_diffusion")
        b_vec = np.asarray(drift_vec, dtype=np.float64).reshape(3)
        kap = math.sqrt(float(np.dot(b_vec, b_vec)) + float(param))
        spec_yuk = FastBBQOperatorSpec(
            "yukawa", kap, alpha=0.0, beta_dl=0.0, gamma_sl=1.0
        )
        w_scaled = w * np.exp(-(y @ b_vec))
        pot = _eval_addthm_numpy_pair(
            x, c, y, np.zeros_like(y), w_scaled, spec_yuk, order
        )
        return np.exp(x @ b_vec) * pot

    a = x - c
    rx = np.linalg.norm(a, axis=-1)
    safe_rx = np.where(rx > 1e-15, rx, 1.0)
    a_hat = np.where(rx[:, None] > 1e-15, a / safe_rx[:, None], 0.0)
    b = y[None, :, :] - c[:, None, :]
    ry = np.linalg.norm(b, axis=-1)
    inv_ry = 1.0 / np.maximum(ry, 1e-30)
    b_hat = b * inv_ry[:, :, None]
    mu = np.clip(np.sum(a_hat[:, None, :] * b_hat, axis=-1), -1.0, 1.0)
    rho = rx[:, None] * inv_ry

    if pde == "biharmonic":
        acc = np.zeros_like(ry)
        rhol = np.ones_like(rho)
        rho2 = rho * rho
        pl_m2 = np.zeros_like(mu)
        pl_m1 = np.ones_like(mu)
        for ell in range(order + 1):
            if ell == 0:
                pl = np.ones_like(mu)
            elif ell == 1:
                pl = mu
            else:
                pl = ((2 * ell - 1) * mu * pl_m1 - (ell - 1) * pl_m2) / float(ell)
            acc += rhol * (rho2 / float(2 * ell + 3) - 1.0 / float(2 * ell - 1)) * pl
            rhol = rhol * rho
            pl_m2, pl_m1 = pl_m1, pl
        return (-(ry / (8.0 * math.pi)) * acc) @ w

    if pde == "modified_biharmonic":
        kap = float(param)
        if kap <= 0.0:
            raise ValueError("param (kappa) must be > 0 for modified_biharmonic")
        lap_acc = np.zeros_like(ry)
        yuk_acc = np.zeros_like(ry)
        rhol = np.ones_like(rho)
        pl_m2 = np.zeros_like(mu)
        pl_m1 = np.ones_like(mu)
        pref_y = kap / (2.0 * math.pi * math.pi)
        for ell in range(order + 1):
            if ell == 0:
                pl = np.ones_like(mu)
            elif ell == 1:
                pl = mu
            else:
                pl = ((2 * ell - 1) * mu * pl_m1 - (ell - 1) * pl_m2) / float(ell)
            lap_acc += rhol * pl
            rg = pref_y * (2 * ell + 1) * spherical_in(ell, kap * rx)[:, None]
            yuk_acc += rg * spherical_kn(ell, kap * ry) * pl
            rhol = rhol * rho
            pl_m2, pl_m1 = pl_m1, pl
        g_lap = (1.0 / (4.0 * math.pi)) * inv_ry * lap_acc
        return ((g_lap - yuk_acc) / (kap * kap)) @ w

    raise ValueError(f"Unsupported reducible PDE kind: {pde!r}")


class TargetSpecificBBQ:
    """Per-node ``O(p)`` Target-Specific Addition-Theorem BBQ (Ball + RKE) evaluator.

    Collapses the ``(p + 1)^2`` spherical-harmonic local expansion into a 1D
    ``p + 1`` Legendre recurrence ``P_l(a_hat . b_hat)`` whenever each target
    node ``x_i`` uses its own ball center ``c_i`` (either curvature-safe
    one-sided off-surface centers ``c_i = x_i + r_i n_i`` or patch centers
    ``c_i = c_{b(i)}``), while retaining native-panel compiled C99+OpenMP BBQ
    (Ball + RKE) polar-sinh / sinh-graded quadrature on self and singular
    touching panels (zero surface upsampling of touching panels!) and the
    matched compiled Octree FMM far field.

    Notes
    -----
    **Complexity comparison against shared-ball expansion**:
    For a ball containing ``M`` target nodes and ``N_s`` exterior smooth source
    nodes at expansion order ``p``:

    - :class:`BallLocalExpansionBBQ` (shared ball) costs ``O((N_s + M) p^2)``.
    - :class:`TargetSpecificBBQ` (per-node addition theorem) costs ``O(N_s M p)``.
    - :class:`CompiledQBXBaseline` (``O(p)`` TSQBX) costs ``O(N_{up} M p)`` over
      high-order upsampled touching panels (``N_{up} >> N_{touch}``).

    **Extension to other isotropic and reducible orthonormal sphere bases**:
    Because the Legendre addition theorem holds for every SO(3)-invariant
    orthonormal spherical-harmonic basis, the identical ``O(p)`` 1D summation
    applies directly to biharmonic (``Delta^2 G = delta``), modified biharmonic
    (``(Delta - kappa^2) Delta G = delta``), rotated anisotropic diffusion
    (whitened via ``A^{-1/2}`` to Laplace), and constant-velocity
    advection-diffusion (exponentially rescaled via ``exp(b . (x - y))`` to
    Yukawa); see :func:`eval_reducible_pde_addition_theorem`.
    """

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        spec: FastBBQOperatorSpec,
        *,
        tol: float = 1e-9,
        ball_order: int | None = None,
        ball_center_mode: BallCenterMode = "off_surface",
        radius_factor: float = 0.16,
        p2l_ratio_cutoff: float | None = None,
        target_ball_centers: np.ndarray | None = None,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        if ball_center_mode not in ("off_surface", "patch_center"):
            raise ValueError(f"Unsupported ball_center_mode: {ball_center_mode!r}")

        t_setup0 = time.perf_counter()
        self.surface = surface
        self.spec = spec
        self.tol = float(tol)
        self.ball_center_mode: BallCenterMode = ball_center_mode
        self.n_threads = int(n_threads)
        self.ball_order = (
            _select_ball_order(tol) if ball_order is None else int(ball_order)
        )
        self.use_compiled = _can_use_compiled(
            surface, self.ball_order, bool(use_compiled)
        )
        self.p2l_ratio_cutoff = (
            (0.35 if tol <= 5e-9 else 0.42)
            if p2l_ratio_cutoff is None
            else float(p2l_ratio_cutoff)
        )

        n_p = surface.n_panels
        q = surface.quad_order
        n_b = surface.n_b
        n_tot = surface.n_nodes
        self.n_balls = n_tot if ball_center_mode == "off_surface" else n_p

        # 1. Matched compiled 3D Octree FMM far-field engine
        self._octree = _CompiledOctreeFarField(
            surface,
            spec,
            tol=tol,
            order_fmm=self.ball_order,
            n_threads=self.n_threads,
            use_compiled=self.use_compiled,
        )

        # 2. Quadrature parameters + cached self polar-sinh table
        (
            self._n_rad,
            self._n_ang,
            self._psi_pw,
            self._n_sinh,
            self._sinh_pw,
            self._d_sinh_cut,
            self._d_mid_cut,
        ) = _select_quadrature_params(surface, tol)
        self._self_table = _build_self_polar_sinh_table(
            q, self._n_rad, self._n_ang, self._psi_pw
        )
        self._bary_w = _barycentric_weights_1d(surface.gl_x)
        gl_n, gw_n = leggauss(self._n_sinh)
        self._gl_n = np.ascontiguousarray(gl_n, dtype=np.float64)
        self._gw_n = np.ascontiguousarray(gw_n, dtype=np.float64)

        # 3. Moderate upsampling table for intermediate close rows
        self._q_mid = q + (6 if tol <= 5e-8 else 4)
        self._m_mid = self._q_mid * self._q_mid
        (
            self._mid_l1d,
            mid_nodes,
            mid_nrms,
            mid_wts,
        ) = _build_panel_upsampling_geometry(surface, self._q_mid)
        self._mid_x = np.ascontiguousarray(
            mid_nodes[:, :, 0].ravel(), dtype=np.float64
        )
        self._mid_y = np.ascontiguousarray(
            mid_nodes[:, :, 1].ravel(), dtype=np.float64
        )
        self._mid_z = np.ascontiguousarray(
            mid_nodes[:, :, 2].ravel(), dtype=np.float64
        )
        self._mid_nx = np.ascontiguousarray(
            mid_nrms[:, :, 0].ravel(), dtype=np.float64
        )
        self._mid_ny = np.ascontiguousarray(
            mid_nrms[:, :, 1].ravel(), dtype=np.float64
        )
        self._mid_nz = np.ascontiguousarray(
            mid_nrms[:, :, 2].ravel(), dtype=np.float64
        )
        self._mid_weights = np.ascontiguousarray(mid_wts, dtype=np.float64)

        # 4. Leaf-box L2P matrices for fast far-field evaluation
        self._leaf_reg_mats = np.empty(
            (n_p, n_b, (self.ball_order + 1) ** 2), dtype=np.float64
        )
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        if self._octree.enabled:
            leaf_c_p = np.ascontiguousarray(
                self._octree.leaf_centers[self._octree.panel_to_leaf],
                dtype=np.float64,
            )
            leaf_r_p = np.full(
                n_p, float(self._octree.leaf_radius), dtype=np.float64
            )
            if lib is not None:
                lib.bbq_eval_reg_basis_balls_f64(
                    n_p,
                    n_b,
                    self.ball_order,
                    spec.kernel_code,
                    float(spec.param),
                    _f64p(leaf_c_p),
                    _f64p(leaf_r_p),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._leaf_reg_mats),
                    self.n_threads,
                )
            else:
                for b in range(n_p):
                    lrv, _ = eval_bbq_regular_basis(
                        surface.panel_nodes[b] - leaf_c_p[b][None, :],
                        float(leaf_r_p[b]),
                        self.ball_order,
                        family=spec.family,
                        param=spec.param,
                    )
                    self._leaf_reg_mats[b] = lrv

        # 5. Construct per-target ball centers c_t and radii r_t = ||x_t - c_t||
        nodes = surface.nodes
        if target_ball_centers is not None:
            centers = np.ascontiguousarray(target_ball_centers, dtype=np.float64)
            if centers.shape != (n_tot, 3):
                raise ValueError(
                    f"target_ball_centers must have shape ({n_tot}, 3), "
                    f"got {centers.shape}"
                )
            t_rad = np.linalg.norm(nodes - centers, axis=-1)
        elif ball_center_mode == "patch_center":
            centers = np.repeat(surface.panel_centers, n_b, axis=0)
            t_rad = np.repeat(
                np.maximum(surface.panel_radii, 1e-12), n_b, axis=0
            )
        else:
            # Per-node one-sided off-surface ball centers c_t = x_t + r_t n_t
            r_panel = float(radius_factor) * np.maximum(surface.panel_widths, 1e-12)
            t_rad = np.repeat(r_panel, n_b)
            centers = nodes + t_rad[:, None] * surface.normals

        self._tx = np.ascontiguousarray(nodes[:, 0], dtype=np.float64)
        self._ty = np.ascontiguousarray(nodes[:, 1], dtype=np.float64)
        self._tz = np.ascontiguousarray(nodes[:, 2], dtype=np.float64)
        self._cx = np.ascontiguousarray(centers[:, 0], dtype=np.float64)
        self._cy = np.ascontiguousarray(centers[:, 1], dtype=np.float64)
        self._cz = np.ascontiguousarray(centers[:, 2], dtype=np.float64)
        self._t_rad = np.ascontiguousarray(t_rad, dtype=np.float64)

        # 6. Partition List-1 near panels into O(p) addition-theorem panels vs
        #    close singular/near-singular BBQ (Ball + RKE) panels
        p_radii = surface.panel_radii
        p_widths = surface.panel_widths
        p_centers = surface.panel_centers
        c_dist_all = np.linalg.norm(
            p_centers[:, None, :] - p_centers[None, :, :], axis=-1
        )
        aniso_scale = max(1.0, min(surface.metric_anisotropy, 3.5))
        near_filter_mult = 0.65 * self._d_mid_cut * aniso_scale

        ts_pan_by_i: list[list[int]] = [[] for _ in range(n_p)]
        close_pairs_tgt: list[int] = []
        close_pairs_src: list[int] = []
        sm_direct_pairs: list[tuple[int, int]] = []

        for i in range(n_p):
            touch_i = set(surface.touching_neighbors[i])
            c_i_nodes = centers[i * n_b : (i + 1) * n_b]
            r_i_max = float(np.max(t_rad[i * n_b : (i + 1) * n_b]))
            ri_pan = float(p_radii[i])
            for j in self._octree.near_panels[i]:
                c_dist = float(c_dist_all[i, j])
                if j not in touch_i:
                    if ball_center_mode == "patch_center":
                        lb_min = c_dist - float(p_radii[j])
                        if (
                            lb_min > 0.0
                            and (ri_pan / lb_min) <= self.p2l_ratio_cutoff
                        ):
                            ts_pan_by_i[i].append(j)
                            continue
                        d_min = float(
                            np.min(
                                np.linalg.norm(
                                    surface.panel_nodes[j] - p_centers[i][None, :],
                                    axis=-1,
                                )
                            )
                        )
                        if d_min > 0.0 and (ri_pan / d_min) <= self.p2l_ratio_cutoff:
                            ts_pan_by_i[i].append(j)
                            continue
                    else:
                        # Worst-case lower bound on ||y - c_t|| for t in patch i,
                        # y in patch j: c_dist - (ri_pan + r_i_max) - r_j
                        lb_min = c_dist - (ri_pan + r_i_max) - float(p_radii[j])
                        if (
                            lb_min > 0.0
                            and (r_i_max / lb_min) <= self.p2l_ratio_cutoff
                        ):
                            ts_pan_by_i[i].append(j)
                            continue
                        # Exact min distance between c_t (n_b) and panel_nodes[j]
                        nodes_j = surface.panel_nodes[j]
                        diff_cj = c_i_nodes[:, None, :] - nodes_j[None, :, :]
                        d_min = float(np.min(np.linalg.norm(diff_cj, axis=-1)))
                        if (
                            d_min > 0.0
                            and (r_i_max / d_min) <= self.p2l_ratio_cutoff
                        ):
                            ts_pan_by_i[i].append(j)
                            continue

                hj = float(p_widths[j])
                gap_lb = c_dist - ri_pan - float(p_radii[j])
                if (j not in touch_i) and gap_lb > near_filter_mult * hj:
                    sm_direct_pairs.append((i, j))
                else:
                    close_pairs_tgt.append(i)
                    close_pairs_src.append(j)

        # Expand per-patch addition-theorem panel lists into per-target CSR
        ts_ptr = np.zeros(n_tot + 1, dtype=np.int32)
        ts_src_list: list[int] = []
        for i in range(n_p):
            lst = ts_pan_by_i[i]
            for a in range(n_b):
                t_idx = i * n_b + a
                ts_src_list.extend(lst)
                ts_ptr[t_idx + 1] = len(ts_src_list)
        self._ts_ptr = ts_ptr
        self._ts_src = np.ascontiguousarray(ts_src_list, dtype=np.int32)
        self._n_ts_panel_pairs = sum(len(lst) for lst in ts_pan_by_i)

        # Closest-point classification on close touching/near-singular pairs
        n_cp = len(close_pairs_tgt)
        cp_tgt_arr = np.ascontiguousarray(close_pairs_tgt, dtype=np.int32)
        cp_src_arr = np.ascontiguousarray(close_pairs_src, dtype=np.int32)
        cp_u0 = np.empty((n_cp, n_b), dtype=np.float64)
        cp_v0 = np.empty((n_cp, n_b), dtype=np.float64)
        cp_dist = np.empty((n_cp, n_b), dtype=np.float64)
        cp_del = np.empty((n_cp, n_b), dtype=np.float64)
        if n_cp > 0:
            if lib is not None:
                lib.bbq_closest_point_pairs_c(
                    n_cp,
                    q,
                    8,
                    _f64p(surface.gl_x),
                    _f64p(self._bary_w),
                    _i32p(cp_tgt_arr),
                    _i32p(cp_src_arr),
                    _f64p(surface.panel_nodes),
                    _f64p(cp_u0),
                    _f64p(cp_v0),
                    _f64p(cp_dist),
                    _f64p(cp_del),
                    self.n_threads,
                )
            else:
                for idx_p in range(n_cp):
                    u_s, v_s, ds, dl = closest_point_on_patch_batch(
                        surface.panel_nodes[close_pairs_tgt[idx_p]],
                        surface.panel_nodes[close_pairs_src[idx_p]],
                        surface.gl_x,
                        n_iter=8,
                    )
                    cp_u0[idx_p] = u_s
                    cp_v0[idx_p] = v_s
                    cp_dist[idx_p] = ds
                    cp_del[idx_p] = dl

        if sm_direct_pairs:
            sm_d_arr = np.asarray(sm_direct_pairs, dtype=np.int32)
            sm_d_i = np.repeat(sm_d_arr[:, 0], n_b)
            sm_d_j = np.repeat(sm_d_arr[:, 1], n_b)
            sm_d_a = np.tile(np.arange(n_b, dtype=np.int32), len(sm_direct_pairs))
        else:
            sm_d_i = np.empty(0, dtype=np.int32)
            sm_d_j = np.empty(0, dtype=np.int32)
            sm_d_a = np.empty(0, dtype=np.int32)

        if n_cp > 0:
            pair_i_grid = np.broadcast_to(cp_tgt_arr[:, None], (n_cp, n_b))
            pair_j_grid = np.broadcast_to(cp_src_arr[:, None], (n_cp, n_b))
            node_a_grid = np.broadcast_to(
                np.arange(n_b, dtype=np.int32)[None, :], (n_cp, n_b)
            )
            mask_sm = cp_del >= self._d_mid_cut
            mask_mid = (~mask_sm) & (cp_del >= self._d_sinh_cut)
            mask_sh = cp_del < self._d_sinh_cut

            sm_all_i = np.concatenate([sm_d_i, pair_i_grid[mask_sm]])
            sm_all_j = np.concatenate([sm_d_j, pair_j_grid[mask_sm]])
            sm_all_a = np.concatenate([sm_d_a, node_a_grid[mask_sm]])

            mid_all_i = pair_i_grid[mask_mid]
            mid_all_j = pair_j_grid[mask_mid]
            mid_all_a = node_a_grid[mask_mid]

            sh_all_i = pair_i_grid[mask_sh]
            sh_all_j = pair_j_grid[mask_sh]
            sh_all_a = node_a_grid[mask_sh]
            sh_all_u = cp_u0[mask_sh]
            sh_all_v = cp_v0[mask_sh]
            sh_all_d = np.maximum(cp_del[mask_sh], 1e-6)
        else:
            sm_all_i, sm_all_j, sm_all_a = sm_d_i, sm_d_j, sm_d_a
            mid_all_i = mid_all_j = mid_all_a = np.empty(0, dtype=np.int32)
            sh_all_i = sh_all_j = sh_all_a = np.empty(0, dtype=np.int32)
            sh_all_u = sh_all_v = sh_all_d = np.empty(0, dtype=np.float64)

        def _pack_csr_rows(
            i_arr: np.ndarray, *payloads: np.ndarray
        ) -> tuple[np.ndarray, list[np.ndarray]]:
            ptr = np.zeros(n_p + 1, dtype=np.int32)
            if i_arr.size == 0:
                return ptr, [np.ascontiguousarray(p) for p in payloads]
            ord_idx = np.argsort(i_arr, kind="stable")
            cnts = np.bincount(i_arr, minlength=n_p).astype(np.int32)
            np.cumsum(cnts, out=ptr[1:])
            return ptr, [np.ascontiguousarray(p[ord_idx]) for p in payloads]

        self._sinh_ptr, sh_packed = _pack_csr_rows(
            sh_all_i, sh_all_a, sh_all_j, sh_all_u, sh_all_v, sh_all_d
        )
        (
            self._sinh_tgt_loc,
            self._sinh_src_pan,
            self._sinh_u0,
            self._sinh_v0,
            self._sinh_del,
        ) = sh_packed
        self._mid_ptr, mid_packed = _pack_csr_rows(mid_all_i, mid_all_a, mid_all_j)
        self._mid_tgt_loc, self._mid_src_pan = mid_packed
        self._sm_ptr, sm_packed = _pack_csr_rows(sm_all_i, sm_all_a, sm_all_j)
        self._sm_tgt_loc, self._sm_src_pan = sm_packed

        self.storage_floats = int(
            (self._leaf_reg_mats.size if self._octree.enabled else 0)
            + self._octree.storage_floats
            + self._mid_weights.size * 7
            + n_tot * 4
        )
        self.setup_ms = (time.perf_counter() - t_setup0) * 1e3
        self.last_stats: FastBBQApplyStats | None = None
        self.total_runtime_near_kernel_evals: int = 0

    def _upsample_density_mid(self, dens_pan: np.ndarray) -> np.ndarray:
        """Separably upsample patch density to ``q_mid x q_mid`` via BLAS."""
        n_p = self.surface.n_panels
        q = self.surface.quad_order
        grid = dens_pan.reshape(n_p, q, q)
        tmp = np.matmul(self._mid_l1d[None, :, :], grid)
        out = np.matmul(tmp, self._mid_l1d.T[None, :, :])
        return out.reshape(n_p, self._m_mid) * self._mid_weights

    def apply(
        self,
        density: np.ndarray,
        *,
        n_threads: int | None = None,
    ) -> np.ndarray:
        """Apply ``alpha*I + beta*D + gamma*S`` via ``O(p)`` Target-Specific BBQ."""
        t_all0 = time.perf_counter()
        nt = self.n_threads if n_threads is None else int(n_threads)
        surf = self.surface
        n_p, n_b, n_tot = surf.n_panels, surf.n_b, surf.n_nodes
        dens = np.asarray(density).reshape(n_tot)
        is_cplx = self.spec.is_complex or bool(np.iscomplexobj(dens))
        lib = _get_bbq_fast_lib() if self.use_compiled else None

        bc = complex(self.spec.beta_dl)
        gc = complex(self.spec.gamma_sl)
        sw = dens * surf.quad_weights
        dens_pan = dens.reshape(n_p, n_b)
        mid_sw = self._upsample_density_mid(dens_pan).ravel()

        out_r = np.zeros(n_tot, dtype=np.float64)
        out_i = np.zeros(n_tot, dtype=np.float64) if is_cplx else None
        ke_counter = np.zeros(1, dtype=np.int64)

        # 1. Far-field octree FMM + leaf L2P
        t_far0 = time.perf_counter()
        if self._octree.enabled:
            leaf_lr, leaf_li = self._octree.compute_leaf_locals(dens, n_threads=nt)
            if not is_cplx:
                l_pan = np.ascontiguousarray(
                    leaf_lr[self._octree.panel_to_leaf], dtype=np.float64
                )
                if lib is not None:
                    lib.bbq_l2p_add_f64(
                        n_p,
                        n_b,
                        self._octree.n_modes,
                        _f64p(self._leaf_reg_mats),
                        _f64p(l_pan),
                        _f64p(out_r),
                        nt,
                    )
                else:
                    out_r += np.einsum(
                        "pbm,pm->pb", self._leaf_reg_mats, l_pan
                    ).ravel()
            else:
                assert leaf_li is not None and out_i is not None
                lr_p = np.ascontiguousarray(
                    leaf_lr[self._octree.panel_to_leaf], dtype=np.float64
                )
                li_p = np.ascontiguousarray(
                    leaf_li[self._octree.panel_to_leaf], dtype=np.float64
                )
                if lib is not None:
                    lib.bbq_l2p_add_c128(
                        n_p,
                        n_b,
                        self._octree.n_modes,
                        _f64p(self._leaf_reg_mats),
                        _f64p(lr_p),
                        _f64p(li_p),
                        _f64p(out_r),
                        _f64p(out_i),
                        nt,
                    )
                else:
                    out_r += np.einsum(
                        "pbm,pm->pb", self._leaf_reg_mats, lr_p
                    ).ravel()
                    out_i += np.einsum(
                        "pbm,pm->pb", self._leaf_reg_mats, li_p
                    ).ravel()
        far_ms = (time.perf_counter() - t_far0) * 1e3

        # 2. O(p) Target-Specific Addition-Theorem summation on near exterior panels
        t_ts0 = time.perf_counter()
        if self._ts_src.size > 0:
            if not is_cplx:
                sw_r = np.ascontiguousarray(sw, dtype=np.float64)
                if lib is not None:
                    lib.bbq_target_specific_addthm_f64(
                        n_tot,
                        n_b,
                        self.ball_order,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        float(bc.real),
                        float(gc.real),
                        _f64p(self._tx),
                        _f64p(self._ty),
                        _f64p(self._tz),
                        _f64p(self._cx),
                        _f64p(self._cy),
                        _f64p(self._cz),
                        _i32p(self._ts_ptr),
                        _i32p(self._ts_src),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._snx),
                        _f64p(self._octree._sny),
                        _f64p(self._octree._snz),
                        _f64p(sw_r),
                        _f64p(out_r),
                        _i64p(ke_counter),
                        nt,
                    )
                else:
                    centers_all = np.column_stack([self._cx, self._cy, self._cz])
                    for i in range(n_p):
                        ps = int(self._ts_ptr[i * n_b])
                        pe = int(self._ts_ptr[i * n_b + 1])
                        if ps >= pe:
                            continue
                        src_pans = self._ts_src[ps:pe]
                        s_pts = surf.panel_nodes[src_pans].reshape(-1, 3)
                        s_nrm = surf.panel_normals[src_pans].reshape(-1, 3)
                        s_w = sw_r.reshape(n_p, n_b)[src_pans].ravel()
                        val_i = _eval_addthm_numpy_pair(
                            surf.panel_nodes[i],
                            centers_all[i * n_b : (i + 1) * n_b],
                            s_pts,
                            s_nrm,
                            s_w,
                            self.spec,
                            self.ball_order,
                        )
                        out_r[i * n_b : (i + 1) * n_b] += val_i.real
                        ke_counter[0] += n_b * len(s_w)
            else:
                assert out_i is not None
                sw_c = np.ascontiguousarray(sw, dtype=np.complex128)
                sw_r = np.ascontiguousarray(sw_c.real, dtype=np.float64)
                sw_im = np.ascontiguousarray(sw_c.imag, dtype=np.float64)
                if lib is not None and self.spec.family == "helmholtz":
                    lib.bbq_target_specific_addthm_c128(
                        n_tot,
                        n_b,
                        self.ball_order,
                        float(self.spec.param),
                        float(bc.real),
                        float(bc.imag),
                        float(gc.real),
                        float(gc.imag),
                        _f64p(self._tx),
                        _f64p(self._ty),
                        _f64p(self._tz),
                        _f64p(self._cx),
                        _f64p(self._cy),
                        _f64p(self._cz),
                        _i32p(self._ts_ptr),
                        _i32p(self._ts_src),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._snx),
                        _f64p(self._octree._sny),
                        _f64p(self._octree._snz),
                        _f64p(sw_r),
                        _f64p(sw_im),
                        _f64p(out_r),
                        _f64p(out_i),
                        _i64p(ke_counter),
                        nt,
                    )
                else:
                    centers_all = np.column_stack([self._cx, self._cy, self._cz])
                    for i in range(n_p):
                        ps = int(self._ts_ptr[i * n_b])
                        pe = int(self._ts_ptr[i * n_b + 1])
                        if ps >= pe:
                            continue
                        src_pans = self._ts_src[ps:pe]
                        s_pts = surf.panel_nodes[src_pans].reshape(-1, 3)
                        s_nrm = surf.panel_normals[src_pans].reshape(-1, 3)
                        s_w = sw_c.reshape(n_p, n_b)[src_pans].ravel()
                        val_i = _eval_addthm_numpy_pair(
                            surf.panel_nodes[i],
                            centers_all[i * n_b : (i + 1) * n_b],
                            s_pts,
                            s_nrm,
                            s_w,
                            self.spec,
                            self.ball_order,
                        )
                        out_r[i * n_b : (i + 1) * n_b] += val_i.real
                        out_i[i * n_b : (i + 1) * n_b] += val_i.imag
                        ke_counter[0] += n_b * len(s_w)
        ts_ms = (time.perf_counter() - t_ts0) * 1e3

        # 3. Matrix-free compiled BBQ (Ball + RKE) self + touching singular rules
        t_sing0 = time.perf_counter()
        st = self._self_table
        if not is_cplx:
            d_r = np.ascontiguousarray(dens, dtype=np.float64)
            sw_r = np.ascontiguousarray(sw, dtype=np.float64)
            msw_r = np.ascontiguousarray(mid_sw, dtype=np.float64)
            if lib is not None:
                lib.bbq_self_apply_f64(
                    n_p,
                    surf.quad_order,
                    st.n_tris,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    float(bc.real),
                    float(gc.real),
                    _i32p(st.tri_tgt_node),
                    _i32p(st.tri_is_u_perp),
                    _i32p(st.tri_n_rad),
                    _i32p(st.tri_n_psi),
                    _i64p(st.tri_lp_off),
                    _i64p(st.tri_lpar_off),
                    _i64p(st.tri_w_off),
                    _f64p(st.all_l_perp),
                    _f64p(st.all_d_perp),
                    _f64p(st.all_l_par),
                    _f64p(st.all_d_par),
                    _f64p(st.all_w_tri),
                    _f64p(surf.panel_nodes),
                    _f64p(d_r),
                    _f64p(out_r),
                    nt,
                )
                ke_counter[0] += int(n_p * st.all_w_tri.size)
                if self._sinh_tgt_loc.size > 0:
                    lib.bbq_touching_sinh_apply_f64(
                        n_p,
                        surf.quad_order,
                        self._n_sinh,
                        self._sinh_pw,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        float(bc.real),
                        float(gc.real),
                        _f64p(surf.gl_x),
                        _f64p(self._bary_w),
                        _f64p(self._gl_n),
                        _f64p(self._gw_n),
                        _i32p(self._sinh_ptr),
                        _i32p(self._sinh_tgt_loc),
                        _i32p(self._sinh_src_pan),
                        _f64p(self._sinh_u0),
                        _f64p(self._sinh_v0),
                        _f64p(self._sinh_del),
                        _f64p(surf.panel_nodes),
                        _f64p(d_r),
                        _f64p(out_r),
                        _i64p(ke_counter),
                        nt,
                    )
                if self._mid_tgt_loc.size > 0:
                    lib.bbq_smooth_rows_apply_f64(
                        n_p,
                        n_b,
                        self._m_mid,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        float(bc.real),
                        float(gc.real),
                        _i32p(self._mid_ptr),
                        _i32p(self._mid_tgt_loc),
                        _i32p(self._mid_src_pan),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._mid_x),
                        _f64p(self._mid_y),
                        _f64p(self._mid_z),
                        _f64p(self._mid_nx),
                        _f64p(self._mid_ny),
                        _f64p(self._mid_nz),
                        _f64p(msw_r),
                        _f64p(out_r),
                        _i64p(ke_counter),
                        nt,
                    )
                if self._sm_tgt_loc.size > 0:
                    lib.bbq_smooth_rows_apply_f64(
                        n_p,
                        n_b,
                        n_b,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        float(bc.real),
                        float(gc.real),
                        _i32p(self._sm_ptr),
                        _i32p(self._sm_tgt_loc),
                        _i32p(self._sm_src_pan),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._snx),
                        _f64p(self._octree._sny),
                        _f64p(self._octree._snz),
                        _f64p(sw_r),
                        _f64p(out_r),
                        _i64p(ke_counter),
                        nt,
                    )
            else:
                BallLocalExpansionBBQ._singular_numpy(
                    self, d_r, out_r, None  # type: ignore[arg-type]
                )
                ke_counter[0] += int(n_p * st.all_w_tri.size)
            alpha_r = float(complex(self.spec.alpha).real)
            if alpha_r != 0.0:
                out_r += alpha_r * d_r
            res: np.ndarray = out_r
        else:
            assert out_i is not None
            d_c = np.ascontiguousarray(dens, dtype=np.complex128)
            d_r = np.ascontiguousarray(d_c.real, dtype=np.float64)
            d_im = np.ascontiguousarray(d_c.imag, dtype=np.float64)
            sw_c = np.ascontiguousarray(sw, dtype=np.complex128)
            sw_r = np.ascontiguousarray(sw_c.real, dtype=np.float64)
            sw_im = np.ascontiguousarray(sw_c.imag, dtype=np.float64)
            msw_c = np.ascontiguousarray(mid_sw, dtype=np.complex128)
            msw_r = np.ascontiguousarray(msw_c.real, dtype=np.float64)
            msw_im = np.ascontiguousarray(msw_c.imag, dtype=np.float64)
            if lib is not None and self.spec.family == "helmholtz":
                lib.bbq_self_apply_c128(
                    n_p,
                    surf.quad_order,
                    st.n_tris,
                    float(self.spec.param),
                    float(bc.real),
                    float(bc.imag),
                    float(gc.real),
                    float(gc.imag),
                    _i32p(st.tri_tgt_node),
                    _i32p(st.tri_is_u_perp),
                    _i32p(st.tri_n_rad),
                    _i32p(st.tri_n_psi),
                    _i64p(st.tri_lp_off),
                    _i64p(st.tri_lpar_off),
                    _i64p(st.tri_w_off),
                    _f64p(st.all_l_perp),
                    _f64p(st.all_d_perp),
                    _f64p(st.all_l_par),
                    _f64p(st.all_d_par),
                    _f64p(st.all_w_tri),
                    _f64p(surf.panel_nodes),
                    _f64p(d_r),
                    _f64p(d_im),
                    _f64p(out_r),
                    _f64p(out_i),
                    nt,
                )
                ke_counter[0] += int(n_p * st.all_w_tri.size)
                if self._sinh_tgt_loc.size > 0:
                    lib.bbq_touching_sinh_apply_c128(
                        n_p,
                        surf.quad_order,
                        self._n_sinh,
                        self._sinh_pw,
                        float(self.spec.param),
                        float(bc.real),
                        float(bc.imag),
                        float(gc.real),
                        float(gc.imag),
                        _f64p(surf.gl_x),
                        _f64p(self._bary_w),
                        _f64p(self._gl_n),
                        _f64p(self._gw_n),
                        _i32p(self._sinh_ptr),
                        _i32p(self._sinh_tgt_loc),
                        _i32p(self._sinh_src_pan),
                        _f64p(self._sinh_u0),
                        _f64p(self._sinh_v0),
                        _f64p(self._sinh_del),
                        _f64p(surf.panel_nodes),
                        _f64p(d_r),
                        _f64p(d_im),
                        _f64p(out_r),
                        _f64p(out_i),
                        _i64p(ke_counter),
                        nt,
                    )
                if self._mid_tgt_loc.size > 0:
                    lib.bbq_smooth_rows_apply_c128(
                        n_p,
                        n_b,
                        self._m_mid,
                        float(self.spec.param),
                        float(bc.real),
                        float(bc.imag),
                        float(gc.real),
                        float(gc.imag),
                        _i32p(self._mid_ptr),
                        _i32p(self._mid_tgt_loc),
                        _i32p(self._mid_src_pan),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._mid_x),
                        _f64p(self._mid_y),
                        _f64p(self._mid_z),
                        _f64p(self._mid_nx),
                        _f64p(self._mid_ny),
                        _f64p(self._mid_nz),
                        _f64p(msw_r),
                        _f64p(msw_im),
                        _f64p(out_r),
                        _f64p(out_i),
                        _i64p(ke_counter),
                        nt,
                    )
                if self._sm_tgt_loc.size > 0:
                    lib.bbq_smooth_rows_apply_c128(
                        n_p,
                        n_b,
                        n_b,
                        float(self.spec.param),
                        float(bc.real),
                        float(bc.imag),
                        float(gc.real),
                        float(gc.imag),
                        _i32p(self._sm_ptr),
                        _i32p(self._sm_tgt_loc),
                        _i32p(self._sm_src_pan),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._snx),
                        _f64p(self._octree._sny),
                        _f64p(self._octree._snz),
                        _f64p(sw_r),
                        _f64p(sw_im),
                        _f64p(out_r),
                        _f64p(out_i),
                        _i64p(ke_counter),
                        nt,
                    )
            else:
                BallLocalExpansionBBQ._singular_numpy(
                    self, d_c, out_r, out_i  # type: ignore[arg-type]
                )
                ke_counter[0] += int(n_p * st.all_w_tri.size)
            res = out_r + 1j * out_i
            alpha_c = complex(self.spec.alpha)
            if alpha_c != 0.0:
                res = res + alpha_c * d_c

        sing_ms = (time.perf_counter() - t_sing0) * 1e3
        total_ms = (time.perf_counter() - t_all0) * 1e3
        ke_val = int(ke_counter[0])
        self.total_runtime_near_kernel_evals += ke_val
        self.last_stats = FastBBQApplyStats(
            method=f"target_specific_{self.ball_center_mode}",
            setup_ms=self.setup_ms,
            apply_ms=total_ms,
            far_apply_ms=far_ms,
            p2l_apply_ms=ts_ms,
            l2p_apply_ms=0.0,
            singular_apply_ms=sing_ms,
            near_apply_ms=ts_ms + sing_ms,
            runtime_near_kernel_evals=ke_val,
            runtime_far_kernel_evals=0,
            n_balls=self.n_balls,
            ball_order=self.ball_order,
            n_modes=self.ball_order + 1,
            storage_floats=self.storage_floats,
            storage_mb=self.storage_floats * 8.0 / (1024.0 * 1024.0),
        )
        return res


class HybridPrecomputeBBQ:
    """Pair-class-aware precomputed hybrid BBQ (Ball + RKE) evaluator.

    Eliminates all runtime near-field kernel evaluations during repeated
    applies and GMRES iterations (``runtime_near_kernel_evals == 0``) while
    beating dense near-field storage and maintaining compiled C99+OpenMP
    GEMV throughput:

    - **Self + edge-sharing pairs**: Always stored as contiguous dense
      ``(n_b, n_b)`` blocks (assembled in compiled C99+OpenMP with zero wasted
      SVD).
    - **Vertex-sharing + near-but-not-touching pairs**: Supports
      ``compression="ball_p2l_l2p"`` (analytic shared-ball factored transfer
      ``E_i @ T_ij`` with zero per-pair SVD and strict dense fallback),
      ``compression="adaptive_svd"`` (rank-checked randomized ID/SVD with
      strict ``k * (m + n) < dense_breakeven * m * n`` fallback), and
      ``compression="dense"`` (full dense near-field reference).
    """

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        spec: FastBBQOperatorSpec,
        *,
        tol: float = 1e-9,
        compression: HybridCompressionMode = "adaptive_svd",
        dense_breakeven: float = 0.85,
        ball_order: int | None = None,
        far_mode: FarFieldMode = "fmm",
        cache_m2l: bool = False,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        if compression not in ("ball_p2l_l2p", "adaptive_svd", "dense"):
            raise ValueError(f"Unsupported compression mode: {compression!r}")
        if far_mode not in ("fmm", "direct"):
            raise ValueError(f"Unsupported far_mode: {far_mode!r}")

        t_setup0 = time.perf_counter()
        self.surface = surface
        self.spec = spec
        self.tol = float(tol)
        self.compression: HybridCompressionMode = compression
        self.dense_breakeven = float(dense_breakeven)
        self.far_mode: FarFieldMode = far_mode
        self.n_threads = int(n_threads)
        self.ball_order = (
            _select_ball_order(tol) if ball_order is None else int(ball_order)
        )
        self.use_compiled = _can_use_compiled(
            surface, self.ball_order, bool(use_compiled)
        )
        self.n_modes = (self.ball_order + 1) * (self.ball_order + 1)

        n_p = surface.n_panels
        q = surface.quad_order
        n_b = surface.n_b
        is_cplx = spec.is_complex
        dt = np.dtype(np.complex128 if is_cplx else np.float64)
        c_stor = 2 if is_cplx else 1
        lib = _get_bbq_fast_lib() if self.use_compiled else None

        # 1. Far-field engine (compiled FMM; on-the-fly grouped M2L avoids O(n_m^2)
        #    setup while keeping GMRES far-field apply at a few milliseconds)
        self._octree = _CompiledOctreeFarField(
            surface,
            spec,
            tol=tol,
            order_fmm=self.ball_order,
            cache_m2l=bool(cache_m2l and far_mode == "fmm"),
            n_threads=self.n_threads,
            use_compiled=self.use_compiled,
        )
        self._leaf_reg_mats = np.empty((n_p, n_b, self.n_modes), dtype=np.float64)
        if far_mode == "fmm" and self._octree.enabled:
            leaf_c_p = np.ascontiguousarray(
                self._octree.leaf_centers[self._octree.panel_to_leaf],
                dtype=np.float64,
            )
            leaf_r_p = np.full(
                n_p, float(self._octree.leaf_radius), dtype=np.float64
            )
            if lib is not None:
                lib.bbq_eval_reg_basis_balls_f64(
                    n_p,
                    n_b,
                    self.ball_order,
                    spec.kernel_code,
                    float(spec.param),
                    _f64p(leaf_c_p),
                    _f64p(leaf_r_p),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._leaf_reg_mats),
                    self.n_threads,
                )
            else:
                for b in range(n_p):
                    rv, _ = eval_bbq_regular_basis(
                        surface.panel_nodes[b] - leaf_c_p[b][None, :],
                        float(leaf_r_p[b]),
                        self.ball_order,
                        family=spec.family,
                        param=spec.param,
                    )
                    self._leaf_reg_mats[b] = rv

        # 2. Quadrature parameters + compiled self-patch dense blocks
        (
            n_rad,
            n_ang,
            psi_pw,
            n_sinh,
            sinh_pw,
            d_sinh_cut,
            d_mid_cut,
        ) = _select_quadrature_params(surface, tol)
        st = _build_self_polar_sinh_table(q, n_rad, n_ang, psi_pw)
        bary_w = _barycentric_weights_1d(surface.gl_x)
        gl_n, gw_n = leggauss(n_sinh)
        gl_n = np.ascontiguousarray(gl_n, dtype=np.float64)
        gw_n = np.ascontiguousarray(gw_n, dtype=np.float64)

        self_blocks_re = np.zeros((n_p, n_b, n_b), dtype=np.float64)
        self_blocks_im = (
            np.zeros((n_p, n_b, n_b), dtype=np.float64)
            if is_cplx
            else np.empty(0, dtype=np.float64)
        )
        bc = complex(spec.beta_dl)
        gc = complex(spec.gamma_sl)
        if lib is not None and not is_cplx:
            lib.bbq_build_self_blocks_f64(
                n_p,
                q,
                st.n_tris,
                spec.kernel_code,
                float(spec.param),
                float(bc.real),
                float(gc.real),
                _i32p(st.tri_tgt_node),
                _i32p(st.tri_is_u_perp),
                _i32p(st.tri_n_rad),
                _i32p(st.tri_n_psi),
                _i64p(st.tri_lp_off),
                _i64p(st.tri_lpar_off),
                _i64p(st.tri_w_off),
                _f64p(st.all_l_perp),
                _f64p(st.all_d_perp),
                _f64p(st.all_l_par),
                _f64p(st.all_d_par),
                _f64p(st.all_w_tri),
                _f64p(surface.panel_nodes),
                _f64p(self_blocks_re),
                self.n_threads,
            )
        elif lib is not None and spec.family == "helmholtz":
            lib.bbq_build_self_blocks_c128(
                n_p,
                q,
                st.n_tris,
                float(spec.param),
                float(bc.real),
                float(bc.imag),
                float(gc.real),
                float(gc.imag),
                _i32p(st.tri_tgt_node),
                _i32p(st.tri_is_u_perp),
                _i32p(st.tri_n_rad),
                _i32p(st.tri_n_psi),
                _i64p(st.tri_lp_off),
                _i64p(st.tri_lpar_off),
                _i64p(st.tri_w_off),
                _f64p(st.all_l_perp),
                _f64p(st.all_d_perp),
                _f64p(st.all_l_par),
                _f64p(st.all_d_par),
                _f64p(st.all_w_tri),
                _f64p(surface.panel_nodes),
                _f64p(self_blocks_re),
                _f64p(self_blocks_im),
                self.n_threads,
            )
        else:
            from volumential.fmm.compressed_bbq import _build_self_patch_blocks

            sb_tot = np.zeros((n_p, n_b, n_b), dtype=dt)
            for coeff, lk in ((bc, "double"), (gc, "single")):
                if abs(coeff) == 0.0:
                    continue
                lk_t: Literal["single", "double"] = (
                    "double" if lk == "double" else "single"
                )
                ks = BBQKernelSpec(spec.family, lk_t, spec.param)
                sb_part, _, _ = _build_self_patch_blocks(
                    surface,
                    ks,
                    part="full",
                    n_rad=n_rad,
                    n_ang=n_ang,
                    psi_panel_width=psi_pw,
                )
                sb_tot += (coeff if is_cplx else float(coeff.real)) * sb_part
            self_blocks_re = np.ascontiguousarray(sb_tot.real, dtype=np.float64)
            if is_cplx:
                self_blocks_im = np.ascontiguousarray(sb_tot.imag, dtype=np.float64)

        self._self_blocks = (
            self_blocks_re + 1j * self_blocks_im if is_cplx else self_blocks_re
        )
        op_scale_floor = (
            0.5 * abs(bc) if spec.has_dl else 0.25 * abs(gc) * surface.mean_panel_h
        )
        # Fast power-iteration spectral norm estimate (avoids O(n_p) full SVDs!)
        patch_norms = np.empty(n_p, dtype=np.float64)
        v_init = np.ones(n_b, dtype=dt) / math.sqrt(float(n_b))
        for i in range(n_p):
            sb_i = self._self_blocks[i]
            vec = v_init
            est = 0.0
            for _ in range(4):
                w_v = sb_i @ vec
                nrm = float(np.linalg.norm(w_v))
                if nrm <= 1e-30:
                    est = 0.0
                    break
                vec = sb_i.conj().T @ (w_v / nrm)
                vn = float(np.linalg.norm(vec))
                if vn <= 1e-30:
                    est = nrm
                    break
                vec = vec / vn
                est = nrm
            patch_norms[i] = max(est, op_scale_floor, 1e-15)

        # 3. Classify all List-1 near pairs by geometry class
        panel_corners = _compute_panel_corners(surface)
        all_near_pairs: list[tuple[int, int, PairClassKind]] = []
        for i in range(n_p):
            for j in self._octree.near_panels[i]:
                pk = classify_panel_pair(surface, i, j, panel_corners=panel_corners)
                all_near_pairs.append((i, j, pk))

        # 4. Separate analytic ball_p2l_l2p pairs (ZERO SVD!) vs
        # quadrature-assembled pairs
        ball_centers = np.ascontiguousarray(surface.panel_centers, dtype=np.float64)
        ball_radii = np.ascontiguousarray(
            np.maximum(surface.panel_radii, 1e-12), dtype=np.float64
        )
        max_ball_order_for_storage = int(
            math.floor(math.sqrt(max(1.0, self.dense_breakeven * float(n_b)))) - 1
        )
        max_ball_order_for_storage = min(max_ball_order_for_storage, self.ball_order)

        bp_candidates_by_i: list[list[tuple[int, int, PairClassKind]]] = [
            [] for _ in range(n_p)
        ]
        quad_pairs: list[tuple[int, int, PairClassKind]] = []

        if compression == "ball_p2l_l2p" and max_ball_order_for_storage >= 3:
            for i, j, pk in all_near_pairs:
                if pk == "edge_sharing":
                    quad_pairs.append((i, j, pk))
                    continue
                ci = ball_centers[i]
                ri = float(ball_radii[i])
                d_min = float(
                    np.min(
                        np.linalg.norm(surface.panel_nodes[j] - ci[None, :], axis=-1)
                    )
                )
                rho = ri / max(d_min, 1e-15)
                p_ij = _select_analytic_ball_order_for_pair(
                    rho, tol, max_ball_order_for_storage
                )
                if p_ij is not None:
                    bp_candidates_by_i[i].append((j, p_ij, pk))
                else:
                    quad_pairs.append((i, j, pk))

            # Enforce strict per-target-patch storage guard including shared E_i!
            # Real E_i costs (n_b * max_modes_i) floats; each T_ij costs c_stor *
            # m_ij * n_b.
            bp_accepted: list[tuple[int, int, int, PairClassKind]] = []
            for i in range(n_p):
                cands = bp_candidates_by_i[i]
                if not cands:
                    continue
                max_p_i = max(p_ij for _, p_ij, _ in cands)
                mm_i = (max_p_i + 1) * (max_p_i + 1)
                tot_bp_floats = n_b * mm_i + sum(
                    c_stor * ((p_ij + 1) * (p_ij + 1)) * n_b for _, p_ij, _ in cands
                )
                tot_dense_floats = len(cands) * c_stor * n_b * n_b
                if tot_bp_floats < self.dense_breakeven * tot_dense_floats:
                    for j, p_ij, pk in cands:
                        bp_accepted.append((i, j, p_ij, pk))
                else:
                    for j, _, pk in cands:
                        quad_pairs.append((i, j, pk))
        else:
            bp_accepted = []
            quad_pairs = list(all_near_pairs)

        # 5. Assemble quadrature-built near blocks in compiled C99+OpenMP
        q_mid = q + (6 if tol <= 5e-8 else 4)
        mid_l1d, mid_nodes, mid_nrms, mid_wts = _build_panel_upsampling_geometry(
            surface, q_mid
        )
        n_qp = len(quad_pairs)
        qp_tgt = np.ascontiguousarray([p[0] for p in quad_pairs], dtype=np.int32)
        qp_src = np.ascontiguousarray([p[1] for p in quad_pairs], dtype=np.int32)
        qp_u0 = np.empty((n_qp, n_b), dtype=np.float64)
        qp_v0 = np.empty((n_qp, n_b), dtype=np.float64)
        qp_dist = np.empty((n_qp, n_b), dtype=np.float64)
        qp_del = np.empty((n_qp, n_b), dtype=np.float64)
        qp_re = np.empty((n_qp, n_b, n_b), dtype=np.float64)
        qp_im = (
            np.empty((n_qp, n_b, n_b), dtype=np.float64)
            if is_cplx
            else np.empty(0, dtype=np.float64)
        )

        if n_qp > 0:
            if lib is not None:
                lib.bbq_closest_point_pairs_c(
                    n_qp,
                    q,
                    8,
                    _f64p(surface.gl_x),
                    _f64p(bary_w),
                    _i32p(qp_tgt),
                    _i32p(qp_src),
                    _f64p(surface.panel_nodes),
                    _f64p(qp_u0),
                    _f64p(qp_v0),
                    _f64p(qp_dist),
                    _f64p(qp_del),
                    self.n_threads,
                )
                if not is_cplx:
                    lib.bbq_build_pair_blocks_f64(
                        n_qp,
                        q,
                        q_mid,
                        n_sinh,
                        sinh_pw,
                        d_sinh_cut,
                        d_mid_cut,
                        spec.kernel_code,
                        float(spec.param),
                        float(bc.real),
                        float(gc.real),
                        _f64p(surface.gl_x),
                        _f64p(bary_w),
                        _f64p(gl_n),
                        _f64p(gw_n),
                        _i32p(qp_tgt),
                        _i32p(qp_src),
                        _f64p(qp_u0),
                        _f64p(qp_v0),
                        _f64p(qp_del),
                        _f64p(surface.panel_nodes),
                        _f64p(surface.panel_normals),
                        _f64p(surface.panel_weights),
                        _f64p(mid_nodes),
                        _f64p(mid_nrms),
                        _f64p(mid_wts),
                        _f64p(mid_l1d),
                        _f64p(qp_re),
                        self.n_threads,
                    )
                elif spec.family == "helmholtz":
                    lib.bbq_build_pair_blocks_c128(
                        n_qp,
                        q,
                        q_mid,
                        n_sinh,
                        sinh_pw,
                        d_sinh_cut,
                        d_mid_cut,
                        float(spec.param),
                        float(bc.real),
                        float(bc.imag),
                        float(gc.real),
                        float(gc.imag),
                        _f64p(surface.gl_x),
                        _f64p(bary_w),
                        _f64p(gl_n),
                        _f64p(gw_n),
                        _i32p(qp_tgt),
                        _i32p(qp_src),
                        _f64p(qp_u0),
                        _f64p(qp_v0),
                        _f64p(qp_del),
                        _f64p(surface.panel_nodes),
                        _f64p(surface.panel_normals),
                        _f64p(surface.panel_weights),
                        _f64p(mid_nodes),
                        _f64p(mid_nrms),
                        _f64p(mid_wts),
                        _f64p(mid_l1d),
                        _f64p(qp_re),
                        _f64p(qp_im),
                        self.n_threads,
                    )
                else:
                    self._build_pair_blocks_numpy(
                        quad_pairs,
                        n_sinh,
                        sinh_pw,
                        d_sinh_cut,
                        d_mid_cut,
                        mid_l1d,
                        mid_nodes,
                        mid_nrms,
                        mid_wts,
                        qp_u0,
                        qp_v0,
                        qp_del,
                        qp_re,
                        qp_im,
                    )
            else:
                for p_idx, (i, j, _) in enumerate(quad_pairs):
                    us, vs, ds, dl = closest_point_on_patch_batch(
                        surface.panel_nodes[i],
                        surface.panel_nodes[j],
                        surface.gl_x,
                        n_iter=8,
                    )
                    qp_u0[p_idx], qp_v0[p_idx], qp_dist[p_idx], qp_del[p_idx] = (
                        us,
                        vs,
                        ds,
                        dl,
                    )
                self._build_pair_blocks_numpy(
                    quad_pairs,
                    n_sinh,
                    sinh_pw,
                    d_sinh_cut,
                    d_mid_cut,
                    mid_l1d,
                    mid_nodes,
                    mid_nrms,
                    mid_wts,
                    qp_u0,
                    qp_v0,
                    qp_del,
                    qp_re,
                    qp_im,
                )

        # 6. Pack target-grouped CSR: Dense (self + edge + dense-fallback) + UV +
        # Shared-Ball
        dense_by_i: list[list[tuple[int, np.ndarray]]] = [
            [(i, self._self_blocks[i])] for i in range(n_p)
        ]
        uv_by_i: list[list[tuple[int, np.ndarray, np.ndarray]]] = [
            [] for _ in range(n_p)
        ]
        bp_by_i: list[list[tuple[int, int, PairClassKind]]] = [
            [] for _ in range(n_p)
        ]

        # Per-pair-class diagnostic accumulators
        cls_records: dict[PairClassKind, list[tuple[int, int, bool]]] = {
            "self": [(n_b, c_stor * n_b * n_b, True) for _ in range(n_p)],
            "edge_sharing": [],
            "vertex_sharing": [],
            "near_non_touching": [],
        }

        if compression == "adaptive_svd" and n_qp > 0 and lib is not None:
            # Compiled C99+OpenMP block-parallel RRQR low-rank compression
            # with strict dense-fallback guard (zero BLAS thread contention!)
            max_k_c = math.floor(self.dense_breakeven * float(n_b) / 2.0)
            do_comp = np.ascontiguousarray(
                [0 if pk == "edge_sharing" else 1 for _, _, pk in quad_pairs],
                dtype=np.int32,
            )
            ref_nrms = np.ascontiguousarray(
                [float(patch_norms[i]) for i, _, _ in quad_pairs],
                dtype=np.float64,
            )
            out_ranks = np.full(n_qp, -1, dtype=np.int32)
            uv_stride = max(1, n_b * max_k_c)
            dense_thresh = self.dense_breakeven * (n_b * n_b)
            if not is_cplx:
                out_ur = np.empty(n_qp * uv_stride, dtype=np.float64)
                out_vr = np.empty(n_qp * uv_stride, dtype=np.float64)
                lib.bbq_rrqr_compress_blocks_f64(
                    n_qp,
                    n_b,
                    max_k_c,
                    float(0.25 * tol),
                    _i32p(do_comp),
                    _f64p(ref_nrms),
                    _f64p(qp_re),
                    _i32p(out_ranks),
                    _f64p(out_ur),
                    _f64p(out_vr),
                    self.n_threads,
                )
                for p_idx, (i, j, pk) in enumerate(quad_pairs):
                    kr = int(out_ranks[p_idx])
                    if kr < 0 or kr * (2 * n_b) >= dense_thresh:
                        dense_by_i[i].append((j, qp_re[p_idx]))
                        cls_records[pk].append((n_b, c_stor * n_b * n_b, True))
                    elif kr == 0:
                        cls_records[pk].append((0, 0, False))
                    else:
                        off = p_idx * uv_stride
                        u_f = out_ur[off : off + n_b * kr].reshape(n_b, kr)
                        v_f = out_vr[off : off + kr * n_b].reshape(kr, n_b)
                        uv_by_i[i].append((j, u_f, v_f))
                        cls_records[pk].append((kr, c_stor * kr * (2 * n_b), False))
            else:
                out_ur = np.empty(n_qp * uv_stride, dtype=np.float64)
                out_ui = np.empty(n_qp * uv_stride, dtype=np.float64)
                out_vr = np.empty(n_qp * uv_stride, dtype=np.float64)
                out_vi = np.empty(n_qp * uv_stride, dtype=np.float64)
                lib.bbq_rrqr_compress_blocks_c128(
                    n_qp,
                    n_b,
                    max_k_c,
                    float(0.25 * tol),
                    _i32p(do_comp),
                    _f64p(ref_nrms),
                    _f64p(qp_re),
                    _f64p(qp_im),
                    _i32p(out_ranks),
                    _f64p(out_ur),
                    _f64p(out_ui),
                    _f64p(out_vr),
                    _f64p(out_vi),
                    self.n_threads,
                )
                for p_idx, (i, j, pk) in enumerate(quad_pairs):
                    kr = int(out_ranks[p_idx])
                    if kr < 0 or kr * (2 * n_b) >= dense_thresh:
                        blk = qp_re[p_idx] + 1j * qp_im[p_idx]
                        dense_by_i[i].append((j, blk))
                        cls_records[pk].append((n_b, c_stor * n_b * n_b, True))
                    elif kr == 0:
                        cls_records[pk].append((0, 0, False))
                    else:
                        off = p_idx * uv_stride
                        u_f = (
                            out_ur[off : off + n_b * kr]
                            + 1j * out_ui[off : off + n_b * kr]
                        ).reshape(n_b, kr)
                        v_f = (
                            out_vr[off : off + kr * n_b]
                            + 1j * out_vi[off : off + kr * n_b]
                        ).reshape(kr, n_b)
                        uv_by_i[i].append((j, u_f, v_f))
                        cls_records[pk].append((kr, c_stor * kr * (2 * n_b), False))
        else:
            for p_idx, (i, j, pk) in enumerate(quad_pairs):
                blk = (qp_re[p_idx] + 1j * qp_im[p_idx]) if is_cplx else qp_re[p_idx]
                if (
                    compression == "dense"
                    or pk == "edge_sharing"
                    or compression == "ball_p2l_l2p"
                ):
                    dense_by_i[i].append((j, blk))
                    cls_records[pk].append((n_b, c_stor * n_b * n_b, True))
                else:
                    # Pure-NumPy fallback when compiled library is disabled
                    u_f, v_f, k_r, is_d = _randomized_or_exact_svd_compress(
                        blk,
                        tol=0.25 * tol,
                        ref_norm=float(patch_norms[i]),
                        dense_breakeven=self.dense_breakeven,
                    )
                    if is_d or v_f is None:
                        dense_by_i[i].append((j, blk))
                        cls_records[pk].append((n_b, c_stor * n_b * n_b, True))
                    elif k_r == 0:
                        cls_records[pk].append((0, 0, False))
                    else:
                        uv_by_i[i].append((j, u_f, v_f))
                        fl_uv = c_stor * k_r * (2 * n_b)
                        cls_records[pk].append((k_r, fl_uv, False))

        # Pack accepted analytic ball_p2l_l2p pairs (ZERO SVD!)
        for i, j, p_ij, pk in bp_accepted:
            bp_by_i[i].append((j, p_ij, pk))

        # Build shared real E_i matrices ONLY for patches that have ball_p2l_l2p
        # pairs
        ball_max_modes = np.zeros(n_p, dtype=np.int32)
        ball_e_off = np.zeros(n_p, dtype=np.int64)
        ball_e_chunks: list[np.ndarray] = []
        e_pos = 0
        bp_ptr = np.zeros(n_p + 1, dtype=np.int32)
        bp_tgt_flat: list[int] = []
        bp_src_flat: list[int] = []
        bp_ord_flat: list[int] = []
        bp_nmodes_flat: list[int] = []
        bp_t_off_flat: list[int] = []
        t_pos = 0

        for i in range(n_p):
            lst = bp_by_i[i]
            if lst:
                max_p_i = max(p_ij for _, p_ij, _ in lst)
                mm_i = (max_p_i + 1) * (max_p_i + 1)
                ball_max_modes[i] = mm_i
                ball_e_off[i] = e_pos
                e_i, _ = eval_bbq_regular_basis(
                    surface.panel_nodes[i] - ball_centers[i][None, :],
                    float(ball_radii[i]),
                    max_p_i,
                    family=spec.family,
                    param=spec.param,
                )
                e_flat = np.ascontiguousarray(e_i.ravel(), dtype=np.float64)
                ball_e_chunks.append(e_flat)
                e_pos += e_flat.size
                # Amortize shared E_i storage fairly across the pairs targeting
                # patch i
                share_e = math.ceil(float(e_flat.size) / float(len(lst)))
                for j, p_ij, pk in lst:
                    nm = (p_ij + 1) * (p_ij + 1)
                    bp_tgt_flat.append(i)
                    bp_src_flat.append(j)
                    bp_ord_flat.append(p_ij)
                    bp_nmodes_flat.append(nm)
                    bp_t_off_flat.append(t_pos)
                    t_pos += nm * n_b
                    cls_records[pk].append((nm, c_stor * nm * n_b + share_e, False))
            bp_ptr[i + 1] = len(bp_src_flat)

        self._ball_max_modes = ball_max_modes
        self._ball_e_off = ball_e_off
        self._ball_e = (
            np.ascontiguousarray(np.concatenate(ball_e_chunks), dtype=np.float64)
            if ball_e_chunks
            else np.empty(0, dtype=np.float64)
        )
        self._bp_ptr = bp_ptr
        self._bp_src = np.ascontiguousarray(bp_src_flat, dtype=np.int32)
        self._bp_nmodes = np.ascontiguousarray(bp_nmodes_flat, dtype=np.int32)
        self._bp_t_off = np.ascontiguousarray(bp_t_off_flat, dtype=np.int64)
        self._bp_tr = np.empty(t_pos, dtype=np.float64)
        self._bp_ti = np.empty(t_pos if is_cplx else 0, dtype=np.float64)

        if len(bp_src_flat) > 0:
            bp_tgt_arr = np.ascontiguousarray(bp_tgt_flat, dtype=np.int32)
            bp_ord_arr = np.ascontiguousarray(bp_ord_flat, dtype=np.int32)
            if lib is not None and not is_cplx:
                lib.bbq_build_p2l_transfers_f64(
                    len(bp_src_flat),
                    n_b,
                    spec.kernel_code,
                    float(spec.param),
                    float(bc.real),
                    float(gc.real),
                    _i32p(bp_tgt_arr),
                    _i32p(self._bp_src),
                    _i32p(bp_ord_arr),
                    _i64p(self._bp_t_off),
                    _f64p(ball_centers),
                    _f64p(ball_radii),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._octree._snx),
                    _f64p(self._octree._sny),
                    _f64p(self._octree._snz),
                    _f64p(surface.quad_weights),
                    _f64p(self._bp_tr),
                    self.n_threads,
                )
            elif lib is not None and spec.family == "helmholtz":
                lib.bbq_build_p2l_transfers_c128(
                    len(bp_src_flat),
                    n_b,
                    float(spec.param),
                    float(bc.real),
                    float(bc.imag),
                    float(gc.real),
                    float(gc.imag),
                    _i32p(bp_tgt_arr),
                    _i32p(self._bp_src),
                    _i32p(bp_ord_arr),
                    _i64p(self._bp_t_off),
                    _f64p(ball_centers),
                    _f64p(ball_radii),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._octree._snx),
                    _f64p(self._octree._sny),
                    _f64p(self._octree._snz),
                    _f64p(surface.quad_weights),
                    _f64p(self._bp_tr),
                    _f64p(self._bp_ti),
                    self.n_threads,
                )
            else:
                for p_idx in range(len(bp_src_flat)):
                    i = bp_tgt_flat[p_idx]
                    j = bp_src_flat[p_idx]
                    ord_p = bp_ord_flat[p_idx]
                    nm = bp_nmodes_flat[p_idx]
                    off = bp_t_off_flat[p_idx]
                    ov, og = eval_bbq_outgoing_and_grad(
                        surface.panel_nodes[j] - ball_centers[i][None, :],
                        float(ball_radii[i]),
                        ord_p,
                        family=spec.family,
                        param=spec.param,
                    )
                    t_mat = np.zeros((nm, n_b), dtype=dt)
                    if spec.has_sl:
                        t_mat += (gc if is_cplx else float(gc.real)) * (
                            ov.T * surface.panel_weights[j][None, :]
                        )
                    if spec.has_dl:
                        dn = np.sum(
                            og * surface.panel_normals[j][:, None, :], axis=-1
                        )
                        t_mat += (bc if is_cplx else float(bc.real)) * (
                            dn.T * surface.panel_weights[j][None, :]
                        )
                    self._bp_tr[off : off + nm * n_b] = t_mat.real.ravel()
                    if is_cplx:
                        self._bp_ti[off : off + nm * n_b] = t_mat.imag.ravel()

        # Pack Dense CSR arrays directly into contiguous real/imag buffers
        d_ptr = np.zeros(n_p + 1, dtype=np.int32)
        d_src_list: list[int] = []
        n_dense_tot = sum(len(lst) for lst in dense_by_i)
        d_re = np.empty((n_dense_tot, n_b, n_b), dtype=np.float64)
        d_im = (
            np.empty((n_dense_tot, n_b, n_b), dtype=np.float64)
            if is_cplx
            else np.empty(0, dtype=np.float64)
        )
        d_pos = 0
        for i in range(n_p):
            for j, blk in dense_by_i[i]:
                d_src_list.append(j)
                if is_cplx:
                    d_re[d_pos] = blk.real
                    d_im[d_pos] = blk.imag
                else:
                    d_re[d_pos] = blk
                d_pos += 1
            d_ptr[i + 1] = d_pos
        self._d_ptr = d_ptr
        self._d_src = np.ascontiguousarray(d_src_list, dtype=np.int32)
        self._d_re = d_re
        self._d_im = d_im

        # Pack UV CSR arrays
        uv_ptr = np.zeros(n_p + 1, dtype=np.int32)
        uv_src_l: list[int] = []
        uv_rank_l: list[int] = []
        uv_u_off_l: list[int] = []
        uv_v_off_l: list[int] = []
        uv_u_chunks: list[np.ndarray] = []
        uv_v_chunks: list[np.ndarray] = []
        u_pos = 0
        v_pos = 0
        for i in range(n_p):
            for j, u_f, v_f in uv_by_i[i]:
                k_r = int(u_f.shape[1])
                uv_src_l.append(j)
                uv_rank_l.append(k_r)
                uv_u_off_l.append(u_pos)
                uv_v_off_l.append(v_pos)
                uv_u_chunks.append(np.ascontiguousarray(u_f.ravel(), dtype=dt))
                uv_v_chunks.append(np.ascontiguousarray(v_f.ravel(), dtype=dt))
                u_pos += n_b * k_r
                v_pos += k_r * n_b
            uv_ptr[i + 1] = len(uv_src_l)
        self._uv_ptr = uv_ptr
        self._uv_src = np.ascontiguousarray(uv_src_l, dtype=np.int32)
        self._uv_rank = np.ascontiguousarray(uv_rank_l, dtype=np.int32)
        self._uv_u_off = np.ascontiguousarray(uv_u_off_l, dtype=np.int64)
        self._uv_v_off = np.ascontiguousarray(uv_v_off_l, dtype=np.int64)
        uv_u_all = (
            np.concatenate(uv_u_chunks) if uv_u_chunks else np.empty(0, dtype=dt)
        )
        uv_v_all = (
            np.concatenate(uv_v_chunks) if uv_v_chunks else np.empty(0, dtype=dt)
        )
        self._uv_ur = np.ascontiguousarray(uv_u_all.real, dtype=np.float64)
        self._uv_ui = (
            np.ascontiguousarray(uv_u_all.imag, dtype=np.float64)
            if is_cplx
            else np.empty(0, dtype=np.float64)
        )
        self._uv_vr = np.ascontiguousarray(uv_v_all.real, dtype=np.float64)
        self._uv_vi = (
            np.ascontiguousarray(uv_v_all.imag, dtype=np.float64)
            if is_cplx
            else np.empty(0, dtype=np.float64)
        )

        # Release temporary dense/RRQR assembly buffers cleanly (preconditioner
        # and NumPy fallback read directly from packed CSR arrays)
        self._bp_by_i = bp_by_i

        # Compute exact per-pair-class diagnostics
        n_nodes = max(surface.n_nodes, 1)
        dense_pair_floats = c_stor * n_b * n_b
        stats_list: list[PairClassCompressionStats] = []
        for pk in ("self", "edge_sharing", "vertex_sharing", "near_non_touching"):
            recs = cls_records[pk]
            if not recs:
                continue
            n_cls = len(recs)
            ranks = [r[0] for r in recs]
            n_fb = sum(1 for r in recs if r[2])
            n_comp = n_cls - n_fb
            stor_fl = sum(r[1] for r in recs)
            dense_eq = n_cls * dense_pair_floats
            stats_list.append(
                PairClassCompressionStats(
                    pair_kind=pk,
                    n_pairs=n_cls,
                    n_compressed_pairs=n_comp,
                    n_dense_fallback_pairs=n_fb,
                    dense_fallback_fraction=float(n_fb) / float(n_cls),
                    median_rank=float(np.median(ranks)),
                    mean_rank=float(np.mean(ranks)),
                    max_rank=int(np.max(ranks)),
                    storage_floats=int(stor_fl),
                    dense_equivalent_floats=int(dense_eq),
                    floats_per_node=float(stor_fl) / float(n_nodes),
                    storage_mb=float(stor_fl * 8 / (1024.0 * 1024.0)),
                    compression_ratio=float(stor_fl) / float(max(dense_eq, 1)),
                )
            )
        self.pair_class_stats: tuple[PairClassCompressionStats, ...] = tuple(
            stats_list
        )

        self.near_storage_floats = int(
            c_stor
            * (
                self._d_re.size
                + self._uv_ur.size
                + self._uv_vr.size
                + self._bp_tr.size
            )
            + self._ball_e.size
        )
        self.dense_near_equivalent_floats = int(
            (n_p + len(all_near_pairs)) * dense_pair_floats
        )
        self.storage_floats = int(
            self.near_storage_floats + self._octree.storage_floats
        )

        # Optional direct far-field evaluator if far_mode == "direct"
        self._direct_far: Any = None
        if far_mode == "direct":
            from volumential.fmm.fast_surface_bie import CompiledFarFieldDirect

            self._direct_far = CompiledFarFieldDirect(
                surface,
                tuple(self._octree.far_panels),
                kernel_family=spec.family,
                param=spec.param,
                beta_dl=spec.beta_dl,
                gamma_sl=spec.gamma_sl,
            )

        self.setup_ms = (time.perf_counter() - t_setup0) * 1e3
        self.last_stats: FastBBQApplyStats | None = None
        self.total_near_apply_ms: float = 0.0
        self.total_far_apply_ms: float = 0.0
        self.total_runtime_near_kernel_evals: int = 0
        self.n_applies: int = 0

    def _build_pair_blocks_numpy(
        self,
        quad_pairs: list[tuple[int, int, PairClassKind]],
        n_sinh: int,
        sinh_pw: float,
        d_sinh_cut: float,
        d_mid_cut: float,
        mid_l1d: np.ndarray,
        mid_nodes: np.ndarray,
        mid_nrms: np.ndarray,
        mid_wts: np.ndarray,
        qp_u0: np.ndarray,
        qp_v0: np.ndarray,
        qp_del: np.ndarray,
        qp_re: np.ndarray,
        qp_im: np.ndarray,
    ) -> None:
        """Pure-NumPy fallback for assembling near-neighbor pair blocks."""
        from volumential.fmm.compressed_bbq import _eval_separable_sinh_row

        surf = self.surface
        q, n_b = surf.quad_order, surf.n_b
        q_mid = mid_l1d.shape[0]
        is_c = self.spec.is_complex
        bc: Any = (
            complex(self.spec.beta_dl)
            if is_c
            else float(complex(self.spec.beta_dl).real)
        )
        gc: Any = (
            complex(self.spec.gamma_sl)
            if is_c
            else float(complex(self.spec.gamma_sl).real)
        )
        dt = np.complex128 if is_c else np.float64

        for p_idx, (i, j, _) in enumerate(quad_pairs):
            blk = np.zeros((n_b, n_b), dtype=dt)
            y_mat = np.ascontiguousarray(surf.panel_nodes[j].reshape(q, q * 3))
            for a in range(n_b):
                del_a = float(qp_del[p_idx, a])
                xa = surf.panel_nodes[i, a : a + 1]
                for coeff, lk in ((bc, "double"), (gc, "single")):
                    if abs(coeff) == 0.0:
                        continue
                    lk_t: Literal["single", "double"] = (
                        "double" if lk == "double" else "single"
                    )
                    ks = BBQKernelSpec(self.spec.family, lk_t, self.spec.param)
                    if del_a >= d_mid_cut:
                        kv = eval_windowed_kernel(
                            xa - surf.panel_nodes[j],
                            surf.panel_normals[j] if lk == "double" else None,
                            ks,
                            part="full",
                        )
                        blk[a] += coeff * (kv * surf.panel_weights[j])
                    elif del_a >= d_sinh_cut:
                        kv = eval_windowed_kernel(
                            xa - mid_nodes[j],
                            mid_nrms[j] if lk == "double" else None,
                            ks,
                            part="full",
                        )
                        kw = (kv * mid_wts[j]).reshape(q_mid, q_mid)
                        blk[a] += coeff * ((mid_l1d.T @ kw) @ mid_l1d).ravel()
                    else:
                        rv, _, _ = _eval_separable_sinh_row(
                            surf.panel_nodes[i, a],
                            y_mat,
                            surf.gl_x,
                            float(qp_u0[p_idx, a]),
                            float(qp_v0[p_idx, a]),
                            max(del_a, 1e-6),
                            ks,
                            part="full",
                            n_pts=n_sinh,
                            panel_width=sinh_pw,
                        )
                        blk[a] += coeff * rv
            qp_re[p_idx] = blk.real
            if is_c:
                qp_im[p_idx] = blk.imag

    def reset_timers(self) -> None:
        """Reset accumulated apply timers and matvec counters."""
        self.total_near_apply_ms = 0.0
        self.total_far_apply_ms = 0.0
        self.total_runtime_near_kernel_evals = 0
        self.n_applies = 0

    def apply_near(
        self,
        density: np.ndarray,
        *,
        n_threads: int | None = None,
    ) -> np.ndarray:
        """Apply only the precomputed hybrid near-field operator (zero kernel
        evals)."""
        nt = self.n_threads if n_threads is None else int(n_threads)
        n_p, n_b, n_tot = (
            self.surface.n_panels,
            self.surface.n_b,
            self.surface.n_nodes,
        )
        vec = np.asarray(density).reshape(n_tot)
        vec_c = bool(np.iscomplexobj(vec))
        lib = _get_bbq_fast_lib() if self.use_compiled else None

        if not self.spec.is_complex and not vec_c:
            x = np.ascontiguousarray(vec, dtype=np.float64)
            y = np.zeros(n_tot, dtype=np.float64)
            if lib is not None:
                lib.bbq_apply_hybrid_near_f64(
                    n_p,
                    n_b,
                    _i32p(self._d_ptr),
                    _i32p(self._d_src),
                    _f64p(self._d_re),
                    _i32p(self._uv_ptr),
                    _i32p(self._uv_src),
                    _i32p(self._uv_rank),
                    _i64p(self._uv_u_off),
                    _i64p(self._uv_v_off),
                    _f64p(self._uv_ur),
                    _f64p(self._uv_vr),
                    _i32p(self._bp_ptr),
                    _i32p(self._bp_src),
                    _i32p(self._bp_nmodes),
                    _i64p(self._bp_t_off),
                    _f64p(self._bp_tr),
                    _i32p(self._ball_max_modes),
                    _i64p(self._ball_e_off),
                    _f64p(self._ball_e),
                    _f64p(x),
                    _f64p(y),
                    nt,
                )
            else:
                y = self._apply_near_numpy(x)
            return y

        if not self.spec.is_complex and vec_c:
            return self.apply_near(
                np.ascontiguousarray(vec.real, dtype=np.float64), n_threads=nt
            ) + 1j * self.apply_near(
                np.ascontiguousarray(vec.imag, dtype=np.float64), n_threads=nt
            )

        xc = np.ascontiguousarray(vec, dtype=np.complex128)
        xr = np.ascontiguousarray(xc.real, dtype=np.float64)
        xi = np.ascontiguousarray(xc.imag, dtype=np.float64)
        if lib is not None:
            yr = np.zeros(n_tot, dtype=np.float64)
            yi = np.zeros(n_tot, dtype=np.float64)
            lib.bbq_apply_hybrid_near_c128(
                n_p,
                n_b,
                _i32p(self._d_ptr),
                _i32p(self._d_src),
                _f64p(self._d_re),
                _f64p(self._d_im),
                _i32p(self._uv_ptr),
                _i32p(self._uv_src),
                _i32p(self._uv_rank),
                _i64p(self._uv_u_off),
                _i64p(self._uv_v_off),
                _f64p(self._uv_ur),
                _f64p(self._uv_ui),
                _f64p(self._uv_vr),
                _f64p(self._uv_vi),
                _i32p(self._bp_ptr),
                _i32p(self._bp_src),
                _i32p(self._bp_nmodes),
                _i64p(self._bp_t_off),
                _f64p(self._bp_tr),
                _f64p(self._bp_ti),
                _i32p(self._ball_max_modes),
                _i64p(self._ball_e_off),
                _f64p(self._ball_e),
                _f64p(xr),
                _f64p(xi),
                _f64p(yr),
                _f64p(yi),
                nt,
            )
            return yr + 1j * yi
        return self._apply_near_numpy(xc)

    def _apply_near_numpy(self, vec: np.ndarray) -> np.ndarray:
        """Pure-NumPy fallback for hybrid precomputed near-field apply."""
        n_p, n_b = self.surface.n_panels, self.surface.n_b
        is_c = self.spec.is_complex or bool(np.iscomplexobj(vec))
        dt = np.complex128 if is_c else np.float64
        xp = vec.reshape(n_p, n_b).astype(dt, copy=False)
        yp = np.zeros((n_p, n_b), dtype=dt)
        for i in range(n_p):
            ds, de = int(self._d_ptr[i]), int(self._d_ptr[i + 1])
            for k in range(ds, de):
                j = int(self._d_src[k])
                blk = (
                    self._d_re[k] + 1j * self._d_im[k]
                    if self.spec.is_complex
                    else self._d_re[k]
                )
                yp[i] += blk @ xp[j]
            us, ue = int(self._uv_ptr[i]), int(self._uv_ptr[i + 1])
            for k in range(us, ue):
                j = int(self._uv_src[k])
                kr = int(self._uv_rank[k])
                uo = int(self._uv_u_off[k])
                vo = int(self._uv_v_off[k])
                ur = self._uv_ur[uo : uo + n_b * kr].reshape(n_b, kr)
                vr = self._uv_vr[vo : vo + kr * n_b].reshape(kr, n_b)
                if self.spec.is_complex:
                    u_f = ur + 1j * self._uv_ui[uo : uo + n_b * kr].reshape(n_b, kr)
                    v_f = vr + 1j * self._uv_vi[vo : vo + kr * n_b].reshape(kr, n_b)
                else:
                    u_f, v_f = ur, vr
                yp[i] += u_f @ (v_f @ xp[j])
            bs, be = int(self._bp_ptr[i]), int(self._bp_ptr[i + 1])
            if bs < be:
                mm = int(self._ball_max_modes[i])
                loc = np.zeros(mm, dtype=dt)
                for k in range(bs, be):
                    j = int(self._bp_src[k])
                    nm = int(self._bp_nmodes[k])
                    off = int(self._bp_t_off[k])
                    tr = self._bp_tr[off : off + nm * n_b].reshape(nm, n_b)
                    t_mat = (
                        tr + 1j * self._bp_ti[off : off + nm * n_b].reshape(nm, n_b)
                        if self.spec.is_complex
                        else tr
                    )
                    loc[:nm] += t_mat @ xp[j]
                e_off = int(self._ball_e_off[i])
                e_mat = self._ball_e[e_off : e_off + n_b * mm].reshape(n_b, mm)
                yp[i] += e_mat @ loc
        return yp.reshape(n_p * n_b)

    def apply(
        self,
        density: np.ndarray,
        *,
        n_threads: int | None = None,
    ) -> np.ndarray:
        """Apply ``alpha*I + beta*D + gamma*S`` with zero near-field kernel evals."""
        t_all0 = time.perf_counter()
        nt = self.n_threads if n_threads is None else int(n_threads)
        n_p, n_b, n_tot = (
            self.surface.n_panels,
            self.surface.n_b,
            self.surface.n_nodes,
        )
        vec = np.asarray(density).reshape(n_tot)
        is_c = self.spec.is_complex or bool(np.iscomplexobj(vec))
        lib = _get_bbq_fast_lib() if self.use_compiled else None

        # 1. Precomputed hybrid near-field apply (STRICTLY 0 runtime kernel evals!)
        t_near0 = time.perf_counter()
        out = self.apply_near(vec, n_threads=nt)
        alpha_c = complex(self.spec.alpha)
        if abs(alpha_c) > 0.0:
            a_val: Any = alpha_c if is_c else float(alpha_c.real)
            out = out + a_val * vec
        near_ms = (time.perf_counter() - t_near0) * 1e3

        # 2. Compiled far-field apply
        t_far0 = time.perf_counter()
        far_kevals = 0
        if self.far_mode == "direct" and self._direct_far is not None:
            out = out + self._direct_far.apply(
                vec, n_threads=nt, use_compiled=self.use_compiled
            )
            far_kevals = int(
                sum(len(f) for f in self._octree.far_panels) * n_b * n_b
            )
        elif self._octree.enabled:
            leaf_lr, leaf_li = self._octree.compute_leaf_locals(vec, n_threads=nt)
            panel_lr = np.ascontiguousarray(
                leaf_lr[self._octree.panel_to_leaf], dtype=np.float64
            )
            if not is_c:
                far_out = np.zeros(n_tot, dtype=np.float64)
                if lib is not None:
                    lib.bbq_l2p_add_f64(
                        n_p,
                        n_b,
                        self.n_modes,
                        _f64p(self._leaf_reg_mats),
                        _f64p(panel_lr),
                        _f64p(far_out),
                        nt,
                    )
                else:
                    far_out = np.einsum(
                        "bam,bm->ba", self._leaf_reg_mats, panel_lr
                    ).ravel()
                out = out + far_out
            else:
                assert leaf_li is not None
                panel_li = np.ascontiguousarray(
                    leaf_li[self._octree.panel_to_leaf], dtype=np.float64
                )
                far_r = np.zeros(n_tot, dtype=np.float64)
                far_i = np.zeros(n_tot, dtype=np.float64)
                if lib is not None:
                    lib.bbq_l2p_add_c128(
                        n_p,
                        n_b,
                        self.n_modes,
                        _f64p(self._leaf_reg_mats),
                        _f64p(panel_lr),
                        _f64p(panel_li),
                        _f64p(far_r),
                        _f64p(far_i),
                        nt,
                    )
                else:
                    far_r = np.einsum(
                        "bam,bm->ba", self._leaf_reg_mats, panel_lr
                    ).ravel()
                    far_i = np.einsum(
                        "bam,bm->ba", self._leaf_reg_mats, panel_li
                    ).ravel()
                out = out + (far_r + 1j * far_i)
        far_ms = (time.perf_counter() - t_far0) * 1e3
        tot_ms = (time.perf_counter() - t_all0) * 1e3

        self.total_near_apply_ms += near_ms
        self.total_far_apply_ms += far_ms
        self.n_applies += 1
        self.last_stats = FastBBQApplyStats(
            method=f"hybrid_precompute_bbq_{self.compression}",
            setup_ms=float(self.setup_ms),
            apply_ms=float(tot_ms),
            far_apply_ms=float(far_ms),
            p2l_apply_ms=0.0,
            l2p_apply_ms=0.0,
            singular_apply_ms=0.0,
            near_apply_ms=float(near_ms),
            runtime_near_kernel_evals=0,
            runtime_far_kernel_evals=int(far_kevals),
            n_balls=int(n_p),
            ball_order=int(self.ball_order),
            n_modes=int(self.n_modes),
            storage_floats=int(self.storage_floats),
            storage_mb=float(self.storage_floats * 8 / (1024.0 * 1024.0)),
        )
        return out

    def build_two_level_preconditioner(
        self,
        *,
        q_coarse: int = 4,
        use_self_smoother: bool = True,
    ) -> TwoLevelSpectralPreconditioner:
        """Build a two-level spectral coarse-grid preconditioner for this
        operator."""
        return TwoLevelSpectralPreconditioner(
            self,
            q_coarse=q_coarse,
            use_self_smoother=use_self_smoother,
            n_threads=self.n_threads,
            use_compiled=self.use_compiled,
        )

    def solve_gmres(
        self,
        rhs: np.ndarray,
        *,
        preconditioner: TwoLevelSpectralPreconditioner | None = None,
        tol: float = 1e-10,
        restart: int = 50,
        maxiter: int = 200,
        n_threads: int | None = None,
    ) -> FastBBQGMRESResult:
        """Solve ``A x = rhs`` via right-preconditioned GMRES."""
        nt = self.n_threads if n_threads is None else int(n_threads)
        n = self.surface.n_nodes
        is_c = self.spec.is_complex or bool(np.iscomplexobj(rhs))
        dt = np.dtype(np.complex128 if is_c else np.float64)
        b = np.ascontiguousarray(rhs, dtype=dt).reshape(n)
        b_norm = max(float(np.linalg.norm(b)), 1e-30)

        self.reset_timers()
        if preconditioner is not None:
            preconditioner.reset_timers()

        def _matvec(v: np.ndarray) -> np.ndarray:
            if preconditioner is not None:
                v_p = preconditioner.apply(v)
                return self.apply(v_p, n_threads=nt)
            return self.apply(v, n_threads=nt)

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
        x_sol = (
            preconditioner.apply(y_sol)
            if preconditioner is not None
            else np.asarray(y_sol, dtype=dt)
        )
        gmres_ms = (time.perf_counter() - t0) * 1e3

        near_ms = self.total_near_apply_ms
        far_ms = self.total_far_apply_ms
        n_mv = self.n_applies
        near_kevals = self.total_runtime_near_kernel_evals
        pre_apply_ms = (
            preconditioner.total_apply_ms if preconditioner is not None else 0.0
        )
        pre_setup_ms = preconditioner.setup_ms if preconditioner is not None else 0.0

        r_true = b - self.apply(x_sol, n_threads=nt)
        final_rel = float(np.linalg.norm(r_true) / b_norm)
        return FastBBQGMRESResult(
            converged=(int(info) == 0 and final_rel <= max(10.0 * tol, 1e-12)),
            n_iterations=len(history),
            final_rel_residual=final_rel,
            operator_setup_ms=float(self.setup_ms),
            precond_setup_ms=float(pre_setup_ms),
            gmres_solve_ms=float(gmres_ms),
            total_ms=float(self.setup_ms + pre_setup_ms + gmres_ms),
            near_apply_ms=float(near_ms),
            far_apply_ms=float(far_ms),
            precond_apply_ms=float(pre_apply_ms),
            n_matvecs=int(n_mv),
            total_runtime_near_kernel_evals=int(near_kevals),
            residual_history=tuple(history),
            solution=x_sol,
        )


class TwoLevelSpectralPreconditioner:
    """Two-level spectral coarse-grid preconditioner coupled to
    :class:`HybridPrecomputeBBQ`.

    Uses exact separable 1D :math:`L^2`-orthogonal Legendre restriction and
    prolongation from :mod:`volumential.fmm.fast_surface_bie`, Galerkin-projects
    the precomputed hybrid near-field blocks (dense, adaptive SVD, and analytic
    ball-expansion transfers) onto the coarse grid, assembles the coarse far
    field using compiled C99+OpenMP, factors via dense LU, and optionally
    applies exact per-patch self-block high-frequency smoothing.
    """

    def __init__(
        self,
        op: HybridPrecomputeBBQ,
        *,
        q_coarse: int = 4,
        use_self_smoother: bool = True,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        from volumential.fmm.fast_surface_bie import (
            _as_f64_ptr,
            _as_i32_ptr,
            _get_compiled_lib as _get_fsb_lib,
            _pack_far_csr,
            _sample_coarse_patch_geometry,
        )

        t0 = time.perf_counter()
        self.surface = op.surface
        self.spec = op.spec
        self.q_fine = self.surface.quad_order
        self.q_coarse = int(q_coarse)
        self.n_panels = self.surface.n_panels
        self.n_b = self.surface.n_b
        self.n_c = self.q_coarse * self.q_coarse
        self.n_fine_dofs = self.surface.n_nodes
        self.n_coarse_dofs = self.n_panels * self.n_c
        self.use_self_smoother = bool(use_self_smoother)
        self.is_complex = op.spec.is_complex
        dt = np.dtype(np.complex128 if self.is_complex else np.float64)

        self.r_1d, self.p_1d = build_spectral_grid_transfer_1d(
            self.q_fine, self.q_coarse
        )
        r_2d = np.ascontiguousarray(np.kron(self.r_1d, self.r_1d), dtype=np.float64)
        p_2d = np.ascontiguousarray(np.kron(self.p_1d, self.p_1d), dtype=np.float64)

        # 1. Assemble coarse far-field matrix
        c_nodes, c_nrms, c_weights = _sample_coarse_patch_geometry(
            self.surface, self.q_coarse
        )
        far_row_ptr, far_src = _pack_far_csr(tuple(op._octree.far_panels))
        a_coarse = np.zeros((self.n_coarse_dofs, self.n_coarse_dofs), dtype=dt)

        fsb_lib = _get_fsb_lib() if use_compiled else None
        xc = np.ascontiguousarray(c_nodes[:, 0], dtype=np.float64)
        yc = np.ascontiguousarray(c_nodes[:, 1], dtype=np.float64)
        zc = np.ascontiguousarray(c_nodes[:, 2], dtype=np.float64)
        nxc = np.ascontiguousarray(c_nrms[:, 0], dtype=np.float64)
        nyc = np.ascontiguousarray(c_nrms[:, 1], dtype=np.float64)
        nzc = np.ascontiguousarray(c_nrms[:, 2], dtype=np.float64)
        bc = complex(op.spec.beta_dl)
        gc = complex(op.spec.gamma_sl)

        if fsb_lib is not None and not self.is_complex:
            fsb_lib.build_coarse_far_matrix_f64(
                self.n_panels,
                self.n_c,
                op.spec.kernel_code,
                float(op.spec.param),
                float(bc.real),
                float(gc.real),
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
        elif fsb_lib is not None and op.spec.family == "helmholtz":
            fsb_lib.build_coarse_far_matrix_c128(
                self.n_panels,
                self.n_c,
                float(op.spec.param),
                float(bc.real),
                float(bc.imag),
                float(gc.real),
                float(gc.imag),
                _as_i32_ptr(far_row_ptr),
                _as_i32_ptr(far_src),
                _as_f64_ptr(xc),
                _as_f64_ptr(yc),
                _as_f64_ptr(zc),
                _as_f64_ptr(nxc),
                _as_f64_ptr(nyc),
                _as_f64_ptr(nzc),
                _as_f64_ptr(c_weights),
                _as_f64_ptr(a_coarse.view(np.float64)),
                int(n_threads),
            )
        else:
            c_pnodes = c_nodes.reshape(self.n_panels, self.n_c, 3)
            c_nr = c_nrms.reshape(self.n_panels, self.n_c, 3)
            c_w = c_weights.reshape(self.n_panels, self.n_c)
            for i in range(self.n_panels):
                f_idx = op._octree.far_panels[i]
                if not f_idx:
                    continue
                f_arr = np.asarray(f_idx, dtype=np.int32)
                diff = (
                    c_pnodes[i][:, None, :]
                    - c_pnodes[f_arr].reshape(-1, 3)[None, :, :]
                )
                k_tot = np.zeros((self.n_c, len(f_idx) * self.n_c), dtype=dt)
                if op.spec.has_dl:
                    k_tot += (
                        bc if self.is_complex else float(bc.real)
                    ) * eval_windowed_kernel(
                        diff,
                        c_nr[f_arr].reshape(-1, 3)[None, :, :],
                        BBQKernelSpec(op.spec.family, "double", op.spec.param),
                        part="full",
                    )
                if op.spec.has_sl:
                    k_tot += (
                        gc if self.is_complex else float(gc.real)
                    ) * eval_windowed_kernel(
                        diff,
                        None,
                        BBQKernelSpec(op.spec.family, "single", op.spec.param),
                        part="full",
                    )
                k_tot *= c_w[f_arr].reshape(-1)[None, :]
                i0, i1 = i * self.n_c, (i + 1) * self.n_c
                for loc_k, j in enumerate(f_idx):
                    j0, j1 = j * self.n_c, (j + 1) * self.n_c
                    a_coarse[i0:i1, j0:j1] = k_tot[
                        :, loc_k * self.n_c : (loc_k + 1) * self.n_c
                    ]

        # 2. Exact Galerkin projection of hybrid near-field blocks into A_coarse
        a_val: Any = (
            complex(op.spec.alpha)
            if self.is_complex
            else float(complex(op.spec.alpha).real)
        )
        diag_idx = np.arange(self.n_coarse_dofs)
        a_coarse[diag_idx, diag_idx] += a_val

        for i in range(self.n_panels):
            i0, i1 = i * self.n_c, (i + 1) * self.n_c
            ds, de = int(op._d_ptr[i]), int(op._d_ptr[i + 1])
            for k in range(ds, de):
                j = int(op._d_src[k])
                j0, j1 = j * self.n_c, (j + 1) * self.n_c
                blk = (
                    op._d_re[k] + 1j * op._d_im[k]
                    if op.spec.is_complex
                    else op._d_re[k]
                )
                a_coarse[i0:i1, j0:j1] += (r_2d @ blk) @ p_2d
            us, ue = int(op._uv_ptr[i]), int(op._uv_ptr[i + 1])
            for k in range(us, ue):
                j = int(op._uv_src[k])
                j0, j1 = j * self.n_c, (j + 1) * self.n_c
                kr = int(op._uv_rank[k])
                uo = int(op._uv_u_off[k])
                vo = int(op._uv_v_off[k])
                ur = op._uv_ur[uo : uo + self.n_b * kr].reshape(self.n_b, kr)
                vr = op._uv_vr[vo : vo + kr * self.n_b].reshape(kr, self.n_b)
                if op.spec.is_complex:
                    u_f = ur + 1j * op._uv_ui[uo : uo + self.n_b * kr].reshape(
                        self.n_b, kr
                    )
                    v_f = vr + 1j * op._uv_vi[vo : vo + kr * self.n_b].reshape(
                        kr, self.n_b
                    )
                else:
                    u_f, v_f = ur, vr
                a_coarse[i0:i1, j0:j1] += (r_2d @ u_f) @ (v_f @ p_2d)
            bs, be = int(op._bp_ptr[i]), int(op._bp_ptr[i + 1])
            if bs < be:
                mm = int(op._ball_max_modes[i])
                e_off = int(op._ball_e_off[i])
                e_mat = op._ball_e[e_off : e_off + self.n_b * mm].reshape(
                    self.n_b, mm
                )
                re_i = r_2d @ e_mat
                for k in range(bs, be):
                    j = int(op._bp_src[k])
                    nm = int(op._bp_nmodes[k])
                    t_off = int(op._bp_t_off[k])
                    tr = op._bp_tr[t_off : t_off + nm * self.n_b].reshape(
                        nm, self.n_b
                    )
                    t_mat = (
                        tr
                        + 1j
                        * op._bp_ti[t_off : t_off + nm * self.n_b].reshape(
                            nm, self.n_b
                        )
                        if self.is_complex
                        else tr
                    )
                    j0, j1 = j * self.n_c, (j + 1) * self.n_c
                    a_coarse[i0:i1, j0:j1] += re_i[:, :nm] @ (t_mat @ p_2d)

        # 3. Dense LU factorization of coarse matrix + optional self-block smoother
        self._lu_piv = sla.lu_factor(a_coarse, overwrite_a=True, check_finite=False)
        self._self_inv: np.ndarray | None = None
        if self.use_self_smoother:
            eye_b = np.eye(self.n_b, dtype=dt)[None, :, :]
            d_self = a_val * np.broadcast_to(
                eye_b, (self.n_panels, self.n_b, self.n_b)
            ).copy() + op._self_blocks.astype(dt, copy=False)
            self._self_inv = np.ascontiguousarray(np.linalg.inv(d_self), dtype=dt)
        self._alpha = complex(op.spec.alpha)
        self.setup_ms = (time.perf_counter() - t0) * 1e3
        self.total_apply_ms: float = 0.0
        self.n_applies: int = 0

    def reset_timers(self) -> None:
        """Reset accumulated preconditioner apply time and call counter."""
        self.total_apply_ms = 0.0
        self.n_applies = 0

    def apply(self, r: np.ndarray) -> np.ndarray:
        """Apply the two-level spectral preconditioner ``M^{-1} r``."""
        t0 = time.perf_counter()
        vec = np.asarray(r).reshape(self.n_fine_dofs)
        is_c = self.is_complex or bool(np.iscomplexobj(vec))
        dt = np.complex128 if is_c else np.float64
        v_in = vec.astype(dt, copy=False)

        r_c = restrict_patch_field(v_in, self.r_1d)
        if is_c and not self.is_complex:
            z_c = sla.lu_solve(self._lu_piv, r_c.real, check_finite=False) + (
                1j * sla.lu_solve(self._lu_piv, r_c.imag, check_finite=False)
            )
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
            inv_a: Any = (1.0 / self._alpha) if abs(self._alpha) > 0.0 else 1.0
            if not is_c:
                inv_a = float(complex(inv_a).real)
            z_high = inv_a * r_high

        out = z_coarse + z_high
        self.total_apply_ms += (time.perf_counter() - t0) * 1e3
        self.n_applies += 1
        return out


# ---------------------------------------------------------------------------
# 6. Unified Front-End: FastBBQEvaluator (ball_local | hybrid_precompute | auto)
# ---------------------------------------------------------------------------


def estimate_breakeven_evals(
    surface: IntrinsicPatchSurface,
    spec: FastBBQOperatorSpec,
    *,
    tol: float = 1e-9,
    compression: HybridCompressionMode = "adaptive_svd",
) -> int:
    """Estimate breakeven ``N_apply`` where ``HybridPrecomputeBBQ`` beats
    ``BallLocalExpansionBBQ``.

    Compares the precomputation overhead of assembling near-field blocks once
    in compiled C99+OpenMP against the per-apply cost reduction from replacing
    matrix-free singular/P2L evaluation with zero-kernel-eval hybrid GEMV.
    """
    q = surface.quad_order
    # Empirical + FLOP-modeled crossover: higher q or Helmholtz/Yukawa kernels
    # favor precomputation sooner because kernel evaluation dominates setup.
    base = 4 if spec.family == "laplace" else 3
    if compression == "ball_p2l_l2p":
        base = max(2, base - 1)
    if q >= 10:
        base = max(2, base)
    elif q <= 6:
        base += 1
    if tol <= 1e-9:
        base = max(2, base)
    return int(base)


class FastBBQEvaluator:
    """Unified front-end for high-performance BBQ (Ball + RKE) evaluation.

    Dispatches across:

    - ``mode="ball_local"``: :class:`BallLocalExpansionBBQ` (single-eval
      GIGAQBX-style shared-ball Ball-Expansion-to-Local accelerator),
    - ``mode="target_specific"``: :class:`TargetSpecificBBQ` (single-eval
      ``O(p)`` target-specific addition-theorem BBQ accelerator),
    - ``mode="hybrid_precompute"``: :class:`HybridPrecomputeBBQ` (repeated-eval
      hybrid precompute accelerator with zero runtime near-field kernel evals),
    - ``mode="auto"``: Automatically selects ``"ball_local"`` when
      ``expected_evals < breakeven_evals`` and ``"hybrid_precompute"``
      otherwise.
    """

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        spec: FastBBQOperatorSpec,
        *,
        mode: FastBBQMode = "auto",
        expected_evals: int = 1,
        tol: float = 1e-9,
        compression: HybridCompressionMode = "adaptive_svd",
        dense_breakeven: float = 0.85,
        ball_order: int | None = None,
        far_mode: FarFieldMode = "fmm",
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        if mode not in (
            "ball_local",
            "target_specific",
            "hybrid_precompute",
            "auto",
        ):
            raise ValueError(f"Unsupported mode: {mode!r}")
        if int(expected_evals) < 1:
            raise ValueError("expected_evals must be >= 1")

        self.surface = surface
        self.spec = spec
        self.requested_mode: FastBBQMode = mode
        self.expected_evals = int(expected_evals)
        self.breakeven_evals = estimate_breakeven_evals(
            surface, spec, tol=tol, compression=compression
        )

        if mode == "auto":
            resolved: Literal[
                "ball_local", "target_specific", "hybrid_precompute"
            ] = (
                "ball_local"
                if self.expected_evals < self.breakeven_evals
                else "hybrid_precompute"
            )
        else:
            resolved = mode
        self.resolved_mode: Literal[
            "ball_local", "target_specific", "hybrid_precompute"
        ] = resolved

        if far_mode not in ("fmm", "direct"):
            raise ValueError(f"Unsupported far_mode: {far_mode!r}")
        if far_mode == "direct" and resolved != "hybrid_precompute":
            raise ValueError(
                "far_mode='direct' is only supported in mode='hybrid_precompute'"
            )

        self.backend: (
            BallLocalExpansionBBQ | TargetSpecificBBQ | HybridPrecomputeBBQ
        )
        if resolved == "ball_local":
            self.backend = BallLocalExpansionBBQ(
                surface,
                spec,
                tol=tol,
                ball_order=ball_order,
                n_threads=n_threads,
                use_compiled=use_compiled,
            )
        elif resolved == "target_specific":
            self.backend = TargetSpecificBBQ(
                surface,
                spec,
                tol=tol,
                ball_order=ball_order,
                n_threads=n_threads,
                use_compiled=use_compiled,
            )
        else:
            self.backend = HybridPrecomputeBBQ(
                surface,
                spec,
                tol=tol,
                compression=compression,
                dense_breakeven=dense_breakeven,
                ball_order=ball_order,
                far_mode=far_mode,
                n_threads=n_threads,
                use_compiled=use_compiled,
            )

    @property
    def setup_ms(self) -> float:
        """Setup wall time in milliseconds of the selected backend."""
        return float(self.backend.setup_ms)

    @property
    def last_stats(self) -> FastBBQApplyStats | None:
        """Telemetry recorded by the most recent ``apply()`` call."""
        return self.backend.last_stats

    @property
    def pair_class_stats(self) -> tuple[PairClassCompressionStats, ...]:
        """Per-pair-class storage stats (available in ``hybrid_precompute`` mode)."""
        if isinstance(self.backend, HybridPrecomputeBBQ):
            return self.backend.pair_class_stats
        return ()

    def apply(
        self,
        density: np.ndarray,
        *,
        n_threads: int | None = None,
    ) -> np.ndarray:
        """Evaluate ``alpha*I + beta*D + gamma*S`` on ``density``."""
        return self.backend.apply(density, n_threads=n_threads)


# ---------------------------------------------------------------------------
# 7. Honest Compiled C99+OpenMP Baselines (QBX and Polar-Duffy)
# ---------------------------------------------------------------------------


class CompiledQBXBaseline:
    """Honest compiled C99+OpenMP ``O(p)`` Target-Specific QBX (TSQBX) baseline.

    Implements Siegel-Tornberg / Wala-Kloeckner ``O(p)`` Target-Specific QBX:
    constructs curvature-safe exterior one-sided expansion centers
    ``c_a^+ = x_a + r_a n_a`` for every target node, evaluates upsampled
    touching-panel contributions via the compiled C99+OpenMP ``O(p)`` Legendre
    addition-theorem kernel (collapsing ``(p + 1)^2`` spherical harmonics into
    a 1D ``p + 1`` recurrence), sums native-node smooth List-1 non-touching
    panels directly, couples with the matched compiled Octree FMM far field,
    and applies the exact exterior-limit jump correction
    (``-0.5 * beta_dl * sigma``) to recover the principal-value BIE operator.
    """

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        spec: FastBBQOperatorSpec,
        *,
        tol: float = 1e-9,
        order_qbx: int | None = None,
        q_up: int | None = None,
        radius_factor: float = 0.40,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        t0 = time.perf_counter()
        self.surface = surface
        self.spec = spec
        self.tol = float(tol)
        self.n_threads = int(n_threads)
        self.order_qbx = (
            _select_ball_order(tol) if order_qbx is None else int(order_qbx)
        )
        self.use_compiled = _can_use_compiled(
            surface, self.order_qbx, bool(use_compiled)
        )
        q = surface.quad_order
        self.q_up = (
            max(2 * q + 10, 32 if tol <= 5e-9 else 24) if q_up is None else int(q_up)
        )
        self.m_up = self.q_up * self.q_up

        # Matched FMM octree for well-separated far field
        self._octree = _CompiledOctreeFarField(
            surface,
            spec,
            tol=tol,
            order_fmm=self.order_qbx,
            n_threads=self.n_threads,
            use_compiled=self.use_compiled,
        )

        # Upsampled geometry for near panels (self + List-1)
        (
            self._up_l1d,
            up_nodes,
            up_nrms,
            up_wts,
        ) = _build_panel_upsampling_geometry(surface, self.q_up)
        self._ux = np.ascontiguousarray(up_nodes[:, :, 0].ravel(), dtype=np.float64)
        self._uy = np.ascontiguousarray(up_nodes[:, :, 1].ravel(), dtype=np.float64)
        self._uz = np.ascontiguousarray(up_nodes[:, :, 2].ravel(), dtype=np.float64)
        self._up_nx = np.ascontiguousarray(
            up_nrms[:, :, 0].ravel(), dtype=np.float64
        )
        self._up_ny = np.ascontiguousarray(
            up_nrms[:, :, 1].ravel(), dtype=np.float64
        )
        self._up_nz = np.ascontiguousarray(
            up_nrms[:, :, 2].ravel(), dtype=np.float64
        )
        self._up_weights = np.ascontiguousarray(up_wts, dtype=np.float64)

        # Build target-grouped touching panel list for upsampled QBX P2L
        # and native-node smooth List-1 non-touching panel list (fair GIGAQBX split!)
        n_p, n_b, n_tot = surface.n_panels, surface.n_b, surface.n_nodes
        near_ptr = np.zeros(n_tot + 1, dtype=np.int32)
        near_panels_list: list[int] = []
        sm_ptr = np.zeros(n_p + 1, dtype=np.int32)
        sm_tgt_loc: list[int] = []
        sm_src_pan: list[int] = []
        qbx_rad = np.empty(n_tot, dtype=np.float64)
        for i in range(n_p):
            touch_i = sorted({i, *surface.touching_neighbors[i]})
            touch_set = set(touch_i)
            for j in self._octree.near_panels[i]:
                if j not in touch_set:
                    for a in range(n_b):
                        sm_tgt_loc.append(a)
                        sm_src_pan.append(j)
            sm_ptr[i + 1] = len(sm_tgt_loc)

            r_cand = float(radius_factor) * float(surface.panel_widths[i])
            chk_pts = surface.panel_nodes[touch_i].reshape(-1, 3)
            for a in range(n_b):
                t_idx = i * n_b + a
                xt = surface.panel_nodes[i, a]
                nt_v = surface.panel_normals[i, a]
                r_use = r_cand
                for _ in range(6):
                    c_try = xt + r_use * nt_v
                    d_min = float(
                        np.min(np.linalg.norm(chk_pts - c_try[None, :], axis=-1))
                    )
                    if d_min >= 0.96 * r_use:
                        break
                    r_use *= 0.72
                qbx_rad[t_idx] = max(r_use, 0.05 * float(surface.panel_widths[i]))
                near_panels_list.extend(touch_i)
                near_ptr[t_idx + 1] = len(near_panels_list)

        nodes = surface.nodes
        nrms = surface.normals
        centers = nodes + qbx_rad[:, None] * nrms
        self._tx = np.ascontiguousarray(nodes[:, 0], dtype=np.float64)
        self._ty = np.ascontiguousarray(nodes[:, 1], dtype=np.float64)
        self._tz = np.ascontiguousarray(nodes[:, 2], dtype=np.float64)
        self._cx = np.ascontiguousarray(centers[:, 0], dtype=np.float64)
        self._cy = np.ascontiguousarray(centers[:, 1], dtype=np.float64)
        self._cz = np.ascontiguousarray(centers[:, 2], dtype=np.float64)
        self._rad = np.ascontiguousarray(qbx_rad, dtype=np.float64)
        self._near_ptr = near_ptr
        self._near_panels = np.ascontiguousarray(near_panels_list, dtype=np.int32)
        self._sm_ptr = sm_ptr
        self._sm_tgt_loc = np.ascontiguousarray(sm_tgt_loc, dtype=np.int32)
        self._sm_src_pan = np.ascontiguousarray(sm_src_pan, dtype=np.int32)
        self.setup_ms = (time.perf_counter() - t0) * 1e3
        self.last_apply_ms: float = 0.0

    def apply(
        self,
        density: np.ndarray,
        *,
        n_threads: int | None = None,
    ) -> np.ndarray:
        """Apply the one-sided compiled C99+OpenMP QBX baseline."""
        t0 = time.perf_counter()
        nt = self.n_threads if n_threads is None else int(n_threads)
        surf = self.surface
        n_p, q, n_b, n_tot = surf.n_panels, surf.quad_order, surf.n_b, surf.n_nodes
        dens = np.asarray(density).reshape(n_tot)
        is_c = self.spec.is_complex or bool(np.iscomplexobj(dens))
        lib = _get_bbq_fast_lib() if self.use_compiled else None

        # Upsample density to q_up x q_up via separable 1D BLAS
        grid = dens.reshape(n_p, q, q)
        usw = (
            np.matmul(
                np.matmul(self._up_l1d[None, :, :], grid), self._up_l1d.T[None, :, :]
            ).reshape(n_p, self.m_up)
            * self._up_weights
        ).ravel()
        sw = dens * surf.quad_weights

        out_r = np.zeros(n_tot, dtype=np.float64)
        out_i = np.zeros(n_tot, dtype=np.float64) if is_c else None

        # 1. Matched FMM far field
        leaf_lr, leaf_li = self._octree.compute_leaf_locals(dens, n_threads=nt)
        self._octree.evaluate_leaf_locals_at_nodes(
            leaf_lr, leaf_li, out_r, out_i, n_threads=nt
        )

        # 2. Native-node smooth List-1 non-touching panels + upsampled touching QBX
        # P2L
        bc = complex(self.spec.beta_dl)
        gc = complex(self.spec.gamma_sl)
        ke_dummy = np.zeros(1, dtype=np.int64)
        if not is_c:
            usw_r = np.ascontiguousarray(usw, dtype=np.float64)
            sw_r = np.ascontiguousarray(sw, dtype=np.float64)
            if lib is not None:
                if self._sm_tgt_loc.size > 0:
                    lib.bbq_smooth_rows_apply_f64(
                        n_p,
                        n_b,
                        n_b,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        float(bc.real),
                        float(gc.real),
                        _i32p(self._sm_ptr),
                        _i32p(self._sm_tgt_loc),
                        _i32p(self._sm_src_pan),
                        _f64p(self._tx),
                        _f64p(self._ty),
                        _f64p(self._tz),
                        _f64p(self._tx),
                        _f64p(self._ty),
                        _f64p(self._tz),
                        _f64p(self._octree._snx),
                        _f64p(self._octree._sny),
                        _f64p(self._octree._snz),
                        _f64p(sw_r),
                        _f64p(out_r),
                        _i64p(ke_dummy),
                        nt,
                    )
                lib.bbq_target_specific_addthm_f64(
                    n_tot,
                    self.m_up,
                    self.order_qbx,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    float(bc.real),
                    float(gc.real),
                    _f64p(self._tx),
                    _f64p(self._ty),
                    _f64p(self._tz),
                    _f64p(self._cx),
                    _f64p(self._cy),
                    _f64p(self._cz),
                    _i32p(self._near_ptr),
                    _i32p(self._near_panels),
                    _f64p(self._ux),
                    _f64p(self._uy),
                    _f64p(self._uz),
                    _f64p(self._up_nx),
                    _f64p(self._up_ny),
                    _f64p(self._up_nz),
                    _f64p(usw_r),
                    _f64p(out_r),
                    _i64p(ke_dummy),
                    nt,
                )
            else:
                if self._sm_tgt_loc.size > 0:
                    sw_pan = sw_r.reshape(n_p, n_b)
                    for i in range(n_p):
                        s0, s1 = int(self._sm_ptr[i]), int(self._sm_ptr[i + 1])
                        if s0 >= s1:
                            continue
                        src_pans = np.unique(self._sm_src_pan[s0:s1])
                        s_pts = surf.panel_nodes[src_pans].reshape(-1, 3)
                        s_nrm = surf.panel_normals[src_pans].reshape(-1, 3)
                        s_wt = sw_pan[src_pans].ravel()
                        diff = surf.panel_nodes[i][:, None, :] - s_pts[None, :, :]
                        val_sm = np.zeros(n_b, dtype=np.float64)
                        if self.spec.has_dl:
                            kd = eval_windowed_kernel(
                                diff,
                                s_nrm[None, :, :],
                                BBQKernelSpec(
                                    self.spec.family, "double", self.spec.param
                                ),
                                part="full",
                            )
                            val_sm += float(bc.real) * (kd @ s_wt).real
                        if self.spec.has_sl:
                            ks = eval_windowed_kernel(
                                diff,
                                None,
                                BBQKernelSpec(
                                    self.spec.family, "single", self.spec.param
                                ),
                                part="full",
                            )
                            val_sm += float(gc.real) * (ks @ s_wt).real
                        out_r[i * n_b : (i + 1) * n_b] += val_sm
                centers_all = np.column_stack([self._cx, self._cy, self._cz])
                up_pts = np.column_stack([self._ux, self._uy, self._uz]).reshape(
                    n_p, self.m_up, 3
                )
                up_nrm = np.column_stack(
                    [self._up_nx, self._up_ny, self._up_nz]
                ).reshape(n_p, self.m_up, 3)
                usw_pan = usw_r.reshape(n_p, self.m_up)
                for i in range(n_p):
                    ps = int(self._near_ptr[i * n_b])
                    pe = int(self._near_ptr[i * n_b + 1])
                    pans = self._near_panels[ps:pe]
                    out_r[i * n_b : (i + 1) * n_b] += _eval_addthm_numpy_pair(
                        surf.panel_nodes[i],
                        centers_all[i * n_b : (i + 1) * n_b],
                        up_pts[pans].reshape(-1, 3),
                        up_nrm[pans].reshape(-1, 3),
                        usw_pan[pans].ravel(),
                        self.spec,
                        self.order_qbx,
                    ).real
            # Exterior limit jump correction: D^PV = D^+ - 0.5 * sigma
            corr = float(complex(self.spec.alpha).real) - 0.5 * float(bc.real)
            out_r += corr * dens.astype(np.float64, copy=False)
            self.last_apply_ms = (time.perf_counter() - t0) * 1e3
            return out_r

        assert out_i is not None
        usw_c = np.ascontiguousarray(usw, dtype=np.complex128)
        usw_r = np.ascontiguousarray(usw_c.real, dtype=np.float64)
        usw_i = np.ascontiguousarray(usw_c.imag, dtype=np.float64)
        sw_c = np.ascontiguousarray(sw, dtype=np.complex128)
        sw_r = np.ascontiguousarray(sw_c.real, dtype=np.float64)
        sw_i = np.ascontiguousarray(sw_c.imag, dtype=np.float64)
        if lib is not None and self.spec.family == "helmholtz":
            if self._sm_tgt_loc.size > 0:
                lib.bbq_smooth_rows_apply_c128(
                    n_p,
                    n_b,
                    n_b,
                    float(self.spec.param),
                    float(bc.real),
                    float(bc.imag),
                    float(gc.real),
                    float(gc.imag),
                    _i32p(self._sm_ptr),
                    _i32p(self._sm_tgt_loc),
                    _i32p(self._sm_src_pan),
                    _f64p(self._tx),
                    _f64p(self._ty),
                    _f64p(self._tz),
                    _f64p(self._tx),
                    _f64p(self._ty),
                    _f64p(self._tz),
                    _f64p(self._octree._snx),
                    _f64p(self._octree._sny),
                    _f64p(self._octree._snz),
                    _f64p(sw_r),
                    _f64p(sw_i),
                    _f64p(out_r),
                    _f64p(out_i),
                    _i64p(ke_dummy),
                    nt,
                )
            lib.bbq_target_specific_addthm_c128(
                n_tot,
                self.m_up,
                self.order_qbx,
                float(self.spec.param),
                float(bc.real),
                float(bc.imag),
                float(gc.real),
                float(gc.imag),
                _f64p(self._tx),
                _f64p(self._ty),
                _f64p(self._tz),
                _f64p(self._cx),
                _f64p(self._cy),
                _f64p(self._cz),
                _i32p(self._near_ptr),
                _i32p(self._near_panels),
                _f64p(self._ux),
                _f64p(self._uy),
                _f64p(self._uz),
                _f64p(self._up_nx),
                _f64p(self._up_ny),
                _f64p(self._up_nz),
                _f64p(usw_r),
                _f64p(usw_i),
                _f64p(out_r),
                _f64p(out_i),
                _i64p(ke_dummy),
                nt,
            )
        else:
            if self._sm_tgt_loc.size > 0:
                sw_pan_c = sw_c.reshape(n_p, n_b)
                for i in range(n_p):
                    s0, s1 = int(self._sm_ptr[i]), int(self._sm_ptr[i + 1])
                    if s0 >= s1:
                        continue
                    src_pans = np.unique(self._sm_src_pan[s0:s1])
                    s_pts = surf.panel_nodes[src_pans].reshape(-1, 3)
                    s_nrm = surf.panel_normals[src_pans].reshape(-1, 3)
                    s_wt = sw_pan_c[src_pans].ravel()
                    diff = surf.panel_nodes[i][:, None, :] - s_pts[None, :, :]
                    val_sm_c = np.zeros(n_b, dtype=np.complex128)
                    if self.spec.has_dl:
                        kd = eval_windowed_kernel(
                            diff,
                            s_nrm[None, :, :],
                            BBQKernelSpec(
                                self.spec.family, "double", self.spec.param
                            ),
                            part="full",
                        )
                        val_sm_c += bc * (kd @ s_wt)
                    if self.spec.has_sl:
                        ks = eval_windowed_kernel(
                            diff,
                            None,
                            BBQKernelSpec(
                                self.spec.family, "single", self.spec.param
                            ),
                            part="full",
                        )
                        val_sm_c += gc * (ks @ s_wt)
                    out_r[i * n_b : (i + 1) * n_b] += val_sm_c.real
                    out_i[i * n_b : (i + 1) * n_b] += val_sm_c.imag
            centers_all = np.column_stack([self._cx, self._cy, self._cz])
            up_pts = np.column_stack([self._ux, self._uy, self._uz]).reshape(
                n_p, self.m_up, 3
            )
            up_nrm = np.column_stack(
                [self._up_nx, self._up_ny, self._up_nz]
            ).reshape(n_p, self.m_up, 3)
            usw_pan = usw_c.reshape(n_p, self.m_up)
            for i in range(n_p):
                ps = int(self._near_ptr[i * n_b])
                pe = int(self._near_ptr[i * n_b + 1])
                pans = self._near_panels[ps:pe]
                val_c = _eval_addthm_numpy_pair(
                    surf.panel_nodes[i],
                    centers_all[i * n_b : (i + 1) * n_b],
                    up_pts[pans].reshape(-1, 3),
                    up_nrm[pans].reshape(-1, 3),
                    usw_pan[pans].ravel(),
                    self.spec,
                    self.order_qbx,
                )
                out_r[i * n_b : (i + 1) * n_b] += val_c.real
                out_i[i * n_b : (i + 1) * n_b] += val_c.imag
        corr_c = complex(self.spec.alpha) - 0.5 * bc
        res = (out_r + 1j * out_i) + corr_c * dens.astype(np.complex128, copy=False)
        self.last_apply_ms = (time.perf_counter() - t0) * 1e3
        return res


class CompiledPolarDuffyReference:
    """Honest compiled C99+OpenMP uncompressed Polar-Duffy reference evaluator.

    Evaluates self-patch polar-sinh Duffy and near-panel sinh-radial Duffy
    quadrature directly on all near pairs (without Ball-Expansion-to-Local
    acceleration or low-rank compression), coupled with the matched compiled
    Octree FMM far field.  Supports both single-evaluation (``precompute=False``)
    and dense-precomputed (``precompute=True``) modes.
    """

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        spec: FastBBQOperatorSpec,
        *,
        tol: float = 1e-9,
        precompute: bool = True,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        self.surface = surface
        self.spec = spec
        self.tol = float(tol)
        self.precompute = bool(precompute)
        self.n_threads = int(n_threads)
        self.use_compiled = bool(use_compiled)

        if self.precompute:
            # Dense precomputed near field (all self + List-1 near blocks dense!)
            self._impl: HybridPrecomputeBBQ | BallLocalExpansionBBQ = (
                HybridPrecomputeBBQ(
                    surface,
                    spec,
                    tol=tol,
                    compression="dense",
                    n_threads=n_threads,
                    use_compiled=use_compiled,
                )
            )
        else:
            # Matrix-free single-eval with P2L disabled (p2l_ratio_cutoff = 0.0 ->
            # all List-1 direct/sinh!)
            self._impl = BallLocalExpansionBBQ(
                surface,
                spec,
                tol=tol,
                p2l_ratio_cutoff=0.0,
                n_threads=n_threads,
                use_compiled=use_compiled,
            )
        self.setup_ms = float(self._impl.setup_ms)
        self.storage_floats = int(self._impl.storage_floats)
        self.last_apply_ms: float = 0.0

    def apply(
        self,
        density: np.ndarray,
        *,
        n_threads: int | None = None,
    ) -> np.ndarray:
        """Apply the compiled C99+OpenMP uncompressed Polar-Duffy reference."""
        t0 = time.perf_counter()
        out = self._impl.apply(density, n_threads=n_threads)
        self.last_apply_ms = (time.perf_counter() - t0) * 1e3
        return out
