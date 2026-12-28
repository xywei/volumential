# SPDX-License-Identifier: MIT
"""Mesh-generic, PDE-generic, RCIP-compatible octree BIE multigrid.

Implements an :math:`O(N)` algebraic-geometric multigrid preconditioner
for boundary integral equations across all three classical operator orders
(:math:`2s = -1` first-kind single-layer, :math:`2s = 0` second-kind
double-layer / CFIE, and :math:`2s = +1` first-kind hypersingular) and
both scalar and 3D vector PDE systems (Laplace, Yukawa, Helmholtz CFIE,
3D rotated anisotropic diffusion, 3D Stokes, and 3D Navier linear
elasticity), built directly on a sparse occupied 2D quadtree or 3D octree
without any coarse surface remeshing.

Prior Literature
----------------
This module builds directly on three foundational lines of prior work:

- **FMM-box multigrid without coarse surface meshes for single-layer BIEs**:
  Steinbach (2003) and Of (2006, PhD thesis; 2007, *Bericht 0807*, TU Graz;
  2008), who introduced box-local hierarchical spaces directly on an FMM
  octree for :math:`H^{-1/2}` single-layer equations.
- **Coarse-mesh-free multigrid for hypersingular BIEs**:
  Hackbusch, L\\"ohndorf & Sauter (2005/2006), who constructed coarse-mesh-free
  multigrid hierarchies for :math:`H^{+1/2}` hypersingular operators via
  hierarchical node thinning.
- **Restricted 3D octree hat/spline functions & local surface-sheet splitting**:
  Chuang, Luo, Brown, Rusinkiewicz & Kazhdan (2009) and Chuang & Kazhdan
  (2015), who introduced restricted 3D octree trilinear/spline bases and
  local surface-sheet splitting for surface Poisson PDEs in computer graphics.

Architecture
------------
1. **Mesh-Generic Sparse Occupied Box Tree**
   (:class:`~volumential.tree.occupied.OccupiedBoxTree`):
   Partitions arbitrary boundary quadrature nodes (quad patches, unstructured
   triangles, 2D graded corner meshes, or general surface point clouds) into
   occupied Cartesian boxes with exact PDE admissibility near-neighbor
   (List-1) and well-separated interaction (List-2) lists.
2. **Unified Operator-Order Bases** (:class:`OrthonormalBoxLevel`,
   :class:`TrilinearHatLevel`, and :func:`auto_multigrid_config`):

   - *Order* :math:`2s = 0` *(SKIE)*: per-box :math:`W^{1/2}`-orthonormal
     Legendre bases :math:`Q_B` (:math:`Q_B^H Q_B = I`, or
     :math:`I_3 \\otimes Q_B` for 3D vector PDEs) with topology-general
     :math:`k_B \\ge 1` local-sheet splitting and selective algebraic List-1
     strong-coupling smoothing.
   - *Order* :math:`2s = -1` *(Single-layer FKIE)*: per-box
     :math:`S_{BB}`-energy-orthonormal bases (:math:`Q_B^T S_{BB} Q_B = I`)
     with Lanczos-damped symmetric W-cycles for PCG.
   - *Order* :math:`2s = +1` *(Hypersingular FKIE)*: :math:`C^0`-conforming
     sheet-split trilinear octree hats (:class:`TrilinearHatLevel`) with exact
     dyadic ``1, 1/2, 1/4, 1/8`` refinement stencils, coupled per-vertex
     :math:`k_v \\times k_v` sheet-block smoothing, and zero overlapping
     Schwarz.
3. **Dipole-Separated Skeleton List-2 Interactions**:
   Double-layer kernels :math:`\\nabla_y G(\\mathbf{x}-\\mathbf{y}) \\cdot
   \\mathbf{n}(\\mathbf{y})` and 3D vector stresslet / traction kernels
   :math:`\\mathcal{D}_{ija}(\\mathbf{x}-\\mathbf{y}) n_a(\\mathbf{y})` are
   factored into smooth coordinate tensors multiplied by per-box dipole
   moment matrices, remaining accurate even when a coarse box straddles a
   sharp corner, edge, or vertex.
4. **PDE-Genericity & RCIP Corner/Edge/Vertex Coupling**:
   Supports scalar Laplace, Yukawa, Helmholtz CFIE, non-classical 3D rotated
   anisotropic diffusion (:mod:`volumential.fmm.nonclassical_pde_fmm`), 3D
   vector Stokes (Stokeslet + Stresslet), and 3D Navier linear elasticity
   (Kelvinlet + Traction), and couples directly to RCIP-compressed corner,
   curved-edge, and vertex systems (:mod:`volumential.fmm.recursive_3d_rcip`).
"""

from __future__ import annotations

import ctypes
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import linalg as sla, sparse as sps
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.spatial import KDTree

from volumential._runtime.native_compile import (
    DEFAULT_OPENMP_UNROLL_FLAGS,
    CachedNativeLibrary,
    as_f64_ptr as _mg_as_f64_ptr,
    as_i32_ptr as _mg_as_i32_ptr,
    as_i64_ptr as _mg_as_i64_ptr,
)
from volumential.fmm.adaptive_native_fmm import AdaptiveNativeFMM
from volumential.fmm.classical_kernels_native import AdaptiveStokes3DFMM
from volumential.fmm.compressed_bbq import (
    CompressedBBQOperator,
    CompressedBlock,
    IntrinsicPatchSurface,
    build_polar_sinh_rule,
    eval_intrinsic_patch_chart_batched,
    lagrange_1d_val_deriv,
)
from volumential.fmm.fast_surface_bie import (
    _FAMILY_TO_CODE as _FAST_FAMILY_TO_CODE,
    _as_f64_ptr as _fast_f64_ptr,
    _as_i32_ptr as _fast_i32_ptr,
    _get_compiled_lib as _fast_compiled_lib,
)
from volumential.fmm.nonclassical_pde_fmm import (
    NonClassicalPDESpec,
    make_anisotropic_diffusion_pde,
)
from volumential.fmm.recursive_3d_rcip import (
    PolygonCurve2D,
    RecursiveVertexDomain3D,
    SphericalLens3D,
    _build_2side_step_ops,
    _compress_cluster_3d,
    _compress_single_corner_2d_fast,
    _dlp_axi_3d,
    _eval_corner_shell_2d,
    _eval_face_quad_block,
    _eval_face_quad_nodes,
    _solve_3d_lens_recursive_rcip,
    dlp_kernel_2d,
    free_space_green_2d,
    free_space_green_3d,
    gl_panel,
    make_2d_lshape,
    make_2d_sharp_wedge,
    make_recursive_cube_domain,
    schur_rcip_step,
)
from volumential.kernels.greens import (
    eval_scalar_dl_grad_y,
    eval_scalar_sl_greens,
    eval_vector_dl_greens_3d,
    eval_vector_dl_tensor_3d,
    eval_vector_sl_greens_3d,
)
from volumential.kernels.special_functions import (
    build_legendre_child_to_parent_shifts as _build_child_to_parent_shifts,
    eval_orthonormal_legendre_basis as _eval_legendre_poly_basis,
    total_degree_multi_indices as _total_degree_multi_indices,
)
from volumential.tree.occupied import (
    BoxTreeLevel,
    OccupiedBoxTree,
    build_occupied_box_tree_from_offsets,
)


MGKernelFamily = Literal[
    "laplace",
    "yukawa",
    "helmholtz",
    "anisotropic_diffusion",
    "stokes",
    "navier_elasticity",
]
OperatorOrder = Literal[-1, 0, 1]
CycleType = Literal["V", "W"]
CycleMode = Literal[
    "vcycle", "wcycle", "symmetric_vcycle", "symmetric_wcycle", "bpx"
]
SmootherMode = Literal[
    "block_jacobi",
    "damped_jacobi",
    "jacobi",
    "vertex_sheet_block",
    "overlapping_schwarz",
    "list1_strong_coupling",
    "sym_gauss_seidel",
]
BasisMode = Literal["box_legendre", "box_l2", "trilinear_hat"]
StrongCouplingNorm = Literal["spectral", "frobenius"]
SchwarzVariant = Literal["auto", "as", "ras"]
SheetSplitMode = bool | Literal["auto", "topology", "normal"]
TopLevelMode = Literal["additive", "multiplicative"]
List2BuildMode = Literal["skeleton", "exact_galerkin"]
MatvecBackendMode = Literal["auto", "dense", "direct", "fmm"]

_VALID_MG_FAMILIES: frozenset[str] = frozenset(
    {
        "laplace",
        "yukawa",
        "helmholtz",
        "anisotropic_diffusion",
        "stokes",
        "navier_elasticity",
    }
)
_VECTOR_MG_FAMILIES: frozenset[str] = frozenset(
    {"stokes", "navier_elasticity"}
)
_VALID_CYCLE_MODES: frozenset[str] = frozenset(
    {"vcycle", "wcycle", "symmetric_vcycle", "symmetric_wcycle", "bpx"}
)
_SPD_CYCLE_MODES: frozenset[str] = frozenset(
    {"bpx", "symmetric_vcycle", "symmetric_wcycle"}
)
_VALID_SMOOTHER_MODES: frozenset[str] = frozenset(
    {
        "block_jacobi",
        "damped_jacobi",
        "jacobi",
        "vertex_sheet_block",
        "overlapping_schwarz",
        "list1_strong_coupling",
        "sym_gauss_seidel",
    }
)
_VALID_BASIS_MODES: frozenset[str] = frozenset(
    {"box_legendre", "box_l2", "trilinear_hat"}
)
_VALID_STRONG_NORMS: frozenset[str] = frozenset({"spectral", "frobenius"})
_VALID_SCHWARZ_VARIANTS: frozenset[str] = frozenset({"auto", "as", "ras"})
_VALID_SHEET_SPLIT_STRS: frozenset[str] = frozenset({"auto", "topology", "normal"})

# ---------------------------------------------------------------------------
# 0. Self-Contained C99 + OpenMP Leaf Projection & Duffy Assembly Runtime
# ---------------------------------------------------------------------------

_MG_C99_SOURCE = r"""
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

static inline int32_t lower_bound_i32(
    const int32_t *arr, int32_t lo, int32_t hi, int32_t val
) {
    while (lo < hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < val) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static inline double eval_kernel_pair_f64(
    int family_code,
    double param,
    double beta,
    double gamma,
    double dx,
    double dy,
    double dz,
    double nsx,
    double nsy,
    double nsz,
    const double *a_inv,
    double aniso_pref
) {
    double r2 = dx * dx + dy * dy + dz * dz;
    if (r2 <= 1e-28) {
        return 0.0;
    }
    double val = 0.0;
    if (family_code == 3) {
        double q = dx * (a_inv[0] * dx + a_inv[1] * dy + a_inv[2] * dz)
                 + dy * (a_inv[3] * dx + a_inv[4] * dy + a_inv[5] * dz)
                 + dz * (a_inv[6] * dx + a_inv[7] * dy + a_inv[8] * dz);
        if (q <= 1e-28) {
            return 0.0;
        }
        double inv_sq = 1.0 / sqrt(q);
        if (gamma != 0.0) {
            val += gamma * aniso_pref * inv_sq;
        }
        if (beta != 0.0) {
            double dot_n = dx * nsx + dy * nsy + dz * nsz;
            val += beta * aniso_pref * dot_n * (inv_sq / q);
        }
        return val;
    }
    double r = sqrt(r2);
    double inv_4pi_r = (1.0 / (4.0 * M_PI)) / r;
    if (family_code == 0) {
        if (gamma != 0.0) {
            val += gamma * inv_4pi_r;
        }
        if (beta != 0.0) {
            double dot_n = dx * nsx + dy * nsy + dz * nsz;
            val += beta * (inv_4pi_r / r2) * dot_n;
        }
    } else if (family_code == 1) {
        double kr = param * r;
        double e = exp(-kr);
        if (gamma != 0.0) {
            val += gamma * inv_4pi_r * e;
        }
        if (beta != 0.0) {
            double dot_n = dx * nsx + dy * nsy + dz * nsz;
            val += beta * (inv_4pi_r / r2) * (1.0 + kr) * e * dot_n;
        }
    }
    return val;
}

int mg_project_leaf_list1_f64(
    int family_code,
    double param,
    double alpha,
    double beta,
    double gamma,
    int use_weight_scaling,
    const double *a_inv,
    double aniso_pref,
    int n_pairs,
    int r_pad,
    const int64_t *list1_tgt,
    const int64_t *list1_src,
    const int64_t *leaf_starts,
    const int64_t *leaf_ends,
    const double *x_p,
    const double *y_p,
    const double *z_p,
    const double *nx_p,
    const double *ny_p,
    const double *nz_p,
    const double *w_p,
    const double *sw_p,
    const double *isw_p,
    const double *q_flat,
    const int64_t *q_offsets,
    const int64_t *leaf_ranks,
    int has_delta_csr,
    const int32_t *d_indptr,
    const int32_t *d_indices,
    const double *d_data,
    const int64_t *diag_offsets,
    double *diag_out,
    int store_fine_l1,
    const int64_t *fine_l1_offsets,
    double *fine_l1_out,
    double *list1_out,
    int n_threads
) {
    int err = 0;
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    int has_nrm = (nx_p != NULL && ny_p != NULL && nz_p != NULL);
    size_t rp_sq = (size_t)r_pad * (size_t)r_pad;

    #pragma omp parallel
    {
        size_t mat_cap = 0;
        size_t tmp_cap = 0;
        double *mat = NULL;
        double *tmp = NULL;

        #pragma omp for schedule(dynamic, 8)
        for (int kp = 0; kp < n_pairs; ++kp) {
            int cur_err = 0;
            #pragma omp atomic read
            cur_err = err;
            if (cur_err) {
                continue;
            }
            int64_t bt = list1_tgt[kp];
            int64_t bs = list1_src[kp];
            int64_t s0_t = leaf_starts[bt];
            int64_t s1_t = leaf_ends[bt];
            int64_t s0_s = leaf_starts[bs];
            int64_t s1_s = leaf_ends[bs];
            int64_t nt = s1_t - s0_t;
            int64_t ns = s1_s - s0_s;
            int64_t rt = leaf_ranks[bt];
            int64_t rs = leaf_ranks[bs];

            size_t need_m = (size_t)nt * (size_t)ns;
            if (need_m > mat_cap) {
                size_t alloc_m = need_m ? need_m : 1;
                double *nm = (double *)realloc(mat, alloc_m * sizeof(double));
                if (!nm) {
                    #pragma omp atomic write
                    err = 1;
                    continue;
                }
                mat = nm;
                mat_cap = need_m;
            }
            size_t need_t = (size_t)nt * (size_t)rs;
            if (need_t > tmp_cap) {
                size_t alloc_t = need_t ? need_t : 1;
                double *nt_buf = (double *)realloc(tmp, alloc_t * sizeof(double));
                if (!nt_buf) {
                    #pragma omp atomic write
                    err = 1;
                    continue;
                }
                tmp = nt_buf;
                tmp_cap = need_t;
            }

            /* 1. Smooth kernel baseline */
            for (int64_t i = 0; i < nt; ++i) {
                int64_t gi = s0_t + i;
                double xt = x_p[gi], yt = y_p[gi], zt = z_p[gi];
                double *row = mat + (size_t)i * (size_t)ns;
                for (int64_t j = 0; j < ns; ++j) {
                    int64_t gj = s0_s + j;
                    double dx = xt - x_p[gj];
                    double dy = yt - y_p[gj];
                    double dz = zt - z_p[gj];
                    double nsx = has_nrm ? nx_p[gj] : 0.0;
                    double nsy = has_nrm ? ny_p[gj] : 0.0;
                    double nsz = has_nrm ? nz_p[gj] : 0.0;
                    row[j] = eval_kernel_pair_f64(
                        family_code, param, beta, gamma,
                        dx, dy, dz, nsx, nsy, nsz, a_inv, aniso_pref
                    ) * w_p[gj];
                }
            }

            /* 2. Add sparse near-field singular correction delta_perm_csr */
            if (has_delta_csr) {
                int32_t s0_s32 = (int32_t)s0_s;
                int32_t s1_s32 = (int32_t)s1_s;
                for (int64_t i = 0; i < nt; ++i) {
                    int64_t gi = s0_t + i;
                    int32_t p0 = d_indptr[gi];
                    int32_t p1 = d_indptr[gi + 1];
                    int32_t pos = lower_bound_i32(d_indices, p0, p1, s0_s32);
                    double *row = mat + (size_t)i * (size_t)ns;
                    while (pos < p1 && d_indices[pos] < s1_s32) {
                        row[d_indices[pos] - s0_s32] += d_data[pos];
                        ++pos;
                    }
                }
            }

            /* 3. Diagonal alpha */
            if (bt == bs && alpha != 0.0) {
                for (int64_t i = 0; i < nt; ++i) {
                    mat[(size_t)i * (size_t)ns + (size_t)i] += alpha;
                }
            }

            /* 4. Similarity weight scaling W^{1/2} mat W^{-1/2} */
            if (use_weight_scaling) {
                for (int64_t i = 0; i < nt; ++i) {
                    double swt = sw_p[s0_t + i];
                    double *row = mat + (size_t)i * (size_t)ns;
                    for (int64_t j = 0; j < ns; ++j) {
                        row[j] *= swt * isw_p[s0_s + j];
                    }
                }
            }

            /* 5. Store diagonal leaf block and optional fine L1 block */
            if (bt == bs && diag_out != NULL) {
                memcpy(
                    diag_out + (size_t)diag_offsets[bt],
                    mat,
                    need_m * sizeof(double)
                );
            }
            if (store_fine_l1 && fine_l1_out != NULL) {
                memcpy(
                    fine_l1_out + (size_t)fine_l1_offsets[kp],
                    mat,
                    need_m * sizeof(double)
                );
            }

            /* 6. Galerkin projection: out[kp, :rt, :rs] = Qt^T @ mat @ Qs */
            const double *qt = q_flat + (size_t)q_offsets[bt];
            const double *qs = q_flat + (size_t)q_offsets[bs];
            double *out_b = list1_out + (size_t)kp * rp_sq;
            memset(out_b, 0, rp_sq * sizeof(double));

            for (int64_t i = 0; i < nt; ++i) {
                const double *mrow = mat + (size_t)i * (size_t)ns;
                double *trow = tmp + (size_t)i * (size_t)rs;
                for (int64_t c = 0; c < rs; ++c) {
                    trow[c] = 0.0;
                }
                for (int64_t j = 0; j < ns; ++j) {
                    double mv = mrow[j];
                    const double *qrow = qs + (size_t)j * (size_t)rs;
                    for (int64_t c = 0; c < rs; ++c) {
                        trow[c] += mv * qrow[c];
                    }
                }
            }

            for (int64_t i = 0; i < nt; ++i) {
                const double *qtrow = qt + (size_t)i * (size_t)rt;
                const double *trow = tmp + (size_t)i * (size_t)rs;
                for (int64_t r = 0; r < rt; ++r) {
                    double qv = qtrow[r];
                    double *orow = out_b + (size_t)r * (size_t)r_pad;
                    for (int64_t c = 0; c < rs; ++c) {
                        orow[c] += qv * trow[c];
                    }
                }
            }
        }

        free(mat);
        free(tmp);
    }
    return err;
}

void mg_eval_tri_near_pairs_f64(
    int family_code,
    double param,
    double beta,
    double gamma,
    int n_pairs,
    int n_q,
    int n_hi,
    const int64_t *pair_t,
    const int64_t *pair_s,
    const double *tgt_xyz,
    const double *hi_xyz,
    const double *hi_nrm,
    const double *hi_wts,
    const double *l_hi,
    double *out_blocks,
    int n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    size_t blk_sz = (size_t)n_q * (size_t)n_q;
    #pragma omp parallel for schedule(dynamic, 32)
    for (int p = 0; p < n_pairs; ++p) {
        int64_t ti = pair_t[p];
        int64_t tj = pair_s[p];
        const double *xt = tgt_xyz + (size_t)ti * (size_t)n_q * 3;
        const double *xh = hi_xyz + (size_t)tj * (size_t)n_hi * 3;
        const double *nh = hi_nrm + (size_t)tj * (size_t)n_hi * 3;
        const double *wh = hi_wts + (size_t)tj * (size_t)n_hi;
        double *blk = out_blocks + (size_t)p * blk_sz;
        for (size_t z = 0; z < blk_sz; ++z) {
            blk[z] = 0.0;
        }
        for (int a = 0; a < n_q; ++a) {
            double ax = xt[3 * a + 0];
            double ay = xt[3 * a + 1];
            double az = xt[3 * a + 2];
            double *brow = blk + (size_t)a * (size_t)n_q;
            for (int h = 0; h < n_hi; ++h) {
                double dx = ax - xh[3 * h + 0];
                double dy = ay - xh[3 * h + 1];
                double dz = az - xh[3 * h + 2];
                double kv = eval_kernel_pair_f64(
                    family_code, param, beta, gamma,
                    dx, dy, dz,
                    nh[3 * h + 0], nh[3 * h + 1], nh[3 * h + 2],
                    NULL, 0.0
                ) * wh[h];
                const double *lrow = l_hi + (size_t)h * (size_t)n_q;
                for (int b = 0; b < n_q; ++b) {
                    brow[b] += kv * lrow[b];
                }
            }
        }
    }
}

void mg_eval_maue_pairs_f64(
    int n_pairs,
    int n_loc,
    int n_qt,
    int n_qs,
    const int64_t *pair_t,
    const int64_t *pair_s,
    const double *t_xyz,
    const double *t_curl,
    const double *s_xyz,
    const double *s_curl,
    double *out_blocks,
    int n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    size_t blk_sz = (size_t)n_loc * (size_t)n_loc;
    double inv_4pi = 1.0 / (4.0 * M_PI);
    #pragma omp parallel for schedule(dynamic, 32)
    for (int p = 0; p < n_pairs; ++p) {
        int64_t ti = pair_t[p];
        int64_t tj = pair_s[p];
        const double *xt = t_xyz + (size_t)ti * (size_t)n_qt * 3;
        const double *ct = t_curl + (size_t)ti * (size_t)n_qt * (size_t)n_loc * 3;
        const double *xs = s_xyz + (size_t)tj * (size_t)n_qs * 3;
        const double *cs = s_curl + (size_t)tj * (size_t)n_qs * (size_t)n_loc * 3;
        double *blk = out_blocks + (size_t)p * blk_sz;
        for (size_t z = 0; z < blk_sz; ++z) {
            blk[z] = 0.0;
        }
        for (int iq = 0; iq < n_qt; ++iq) {
            double ax = xt[3 * iq + 0];
            double ay = xt[3 * iq + 1];
            double az = xt[3 * iq + 2];
            const double *cti = ct + (size_t)iq * (size_t)n_loc * 3;
            for (int jq = 0; jq < n_qs; ++jq) {
                double dx = ax - xs[3 * jq + 0];
                double dy = ay - xs[3 * jq + 1];
                double dz = az - xs[3 * jq + 2];
                double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 <= 1e-28) {
                    continue;
                }
                double g = inv_4pi / sqrt(r2);
                const double *csj = cs + (size_t)jq * (size_t)n_loc * 3;
                for (int a = 0; a < n_loc; ++a) {
                    double cx0 = cti[3 * a + 0] * g;
                    double cy0 = cti[3 * a + 1] * g;
                    double cz0 = cti[3 * a + 2] * g;
                    double *brow = blk + (size_t)a * (size_t)n_loc;
                    for (int b = 0; b < n_loc; ++b) {
                        brow[b] += cx0 * csj[3 * b + 0]
                                 + cy0 * csj[3 * b + 1]
                                 + cz0 * csj[3 * b + 2];
                    }
                }
            }
        }
    }
}

void mg_compute_block_norms_f64(
    int n_blocks,
    const int64_t *nrows,
    const int64_t *ncols,
    const int64_t *offsets,
    const double *data,
    int norm_mode,
    double *out_norms,
    int n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    #pragma omp parallel
    {
        size_t vec_cap = 0;
        double *v = NULL;
        double *w = NULL;

        #pragma omp for schedule(dynamic, 32)
        for (int b = 0; b < n_blocks; ++b) {
            int64_t m = nrows[b];
            int64_t n = ncols[b];
            if (m <= 0 || n <= 0) {
                out_norms[b] = 0.0;
                continue;
            }
            const double *a = data + (size_t)offsets[b];
            if (norm_mode == 0) {
                /* Exact Frobenius norm */
                double s2 = 0.0;
                size_t sz = (size_t)m * (size_t)n;
                for (size_t k = 0; k < sz; ++k) {
                    s2 += a[k] * a[k];
                }
                out_norms[b] = sqrt(s2);
                continue;
            }
            /* Power-iteration spectral / operator norm sigma_max(A) */
            size_t need = (size_t)(m > n ? m : n);
            if (need > vec_cap) {
                double *nv = (double *)realloc(v, need * sizeof(double));
                double *nw = (double *)realloc(w, need * sizeof(double));
                if (!nv || !nw) {
                    if (nv) v = nv;
                    if (nw) w = nw;
                    out_norms[b] = 0.0;
                    continue;
                }
                v = nv;
                w = nw;
                vec_cap = need;
            }
            /* Seed with column of largest squared norm (avoids nullspace) */
            int64_t best_j = 0;
            double best_c2 = -1.0;
            for (int64_t j = 0; j < n; ++j) {
                double c2 = 0.0;
                for (int64_t i = 0; i < m; ++i) {
                    double val = a[(size_t)i * (size_t)n + (size_t)j];
                    c2 += val * val;
                }
                if (c2 > best_c2) {
                    best_c2 = c2;
                    best_j = j;
                }
            }
            if (best_c2 <= 1e-300) {
                out_norms[b] = 0.0;
                continue;
            }
            for (int64_t j = 0; j < n; ++j) {
                v[j] = (j == best_j) ? 1.0 : 0.0;
            }
            double sigma = 0.0;
            for (int it = 0; it < 10; ++it) {
                double wn2 = 0.0;
                for (int64_t i = 0; i < m; ++i) {
                    const double *row = a + (size_t)i * (size_t)n;
                    double acc = 0.0;
                    for (int64_t j = 0; j < n; ++j) {
                        acc += row[j] * v[j];
                    }
                    w[i] = acc;
                    wn2 += acc * acc;
                }
                if (wn2 <= 1e-300) {
                    sigma = 0.0;
                    break;
                }
                double inv_w = 1.0 / sqrt(wn2);
                for (int64_t i = 0; i < m; ++i) {
                    w[i] *= inv_w;
                }
                double vn2 = 0.0;
                for (int64_t j = 0; j < n; ++j) {
                    double acc = 0.0;
                    for (int64_t i = 0; i < m; ++i) {
                        acc += a[(size_t)i * (size_t)n + (size_t)j] * w[i];
                    }
                    v[j] = acc;
                    vn2 += acc * acc;
                }
                if (vn2 <= 1e-300) {
                    sigma = 0.0;
                    break;
                }
                sigma = sqrt(vn2);
                double inv_v = 1.0 / sigma;
                for (int64_t j = 0; j < n; ++j) {
                    v[j] *= inv_v;
                }
            }
            out_norms[b] = sigma;
        }
        free(v);
        free(w);
    }
}

static int mg_blocked_lu_f64(double *lu, int64_t *piv, int64_t n) {
    const int64_t nb = 32;
    const int64_t jb_col = 128;
    for (int64_t jb = 0; jb < n; jb += nb) {
        int64_t j_end = (jb + nb < n) ? (jb + nb) : n;
        /* 1. Panel factorization on cols jb .. j_end - 1 */
        for (int64_t col = jb; col < j_end; ++col) {
            int64_t p_row = col;
            double max_a = fabs(lu[(size_t)col * (size_t)n + (size_t)col]);
            for (int64_t r = col + 1; r < n; ++r) {
                double v = fabs(lu[(size_t)r * (size_t)n + (size_t)col]);
                if (v > max_a) {
                    max_a = v;
                    p_row = r;
                }
            }
            if (!(max_a > 1e-13)) {
                return 1;
            }
            if (p_row != col) {
                double *r1 = lu + (size_t)col * (size_t)n;
                double *r2 = lu + (size_t)p_row * (size_t)n;
                for (int64_t j = 0; j < n; ++j) {
                    double t = r1[j]; r1[j] = r2[j]; r2[j] = t;
                }
                int64_t tp = piv[col]; piv[col] = piv[p_row]; piv[p_row] = tp;
            }
            const double *rc = lu + (size_t)col * (size_t)n;
            double inv_p = 1.0 / rc[col];
            for (int64_t r = col + 1; r < n; ++r) {
                double *rr = lu + (size_t)r * (size_t)n;
                double f = rr[col] * inv_p;
                rr[col] = f;
                if (f != 0.0) {
                    for (int64_t j = col + 1; j < j_end; ++j) {
                        rr[j] -= f * rc[j];
                    }
                }
            }
        }
        if (j_end >= n) break;
        /* 2. Right panel TRSM: L11 * U12 = A12 */
        for (int64_t i = jb + 1; i < j_end; ++i) {
            double *ri = lu + (size_t)i * (size_t)n;
            for (int64_t k = jb; k < i; ++k) {
                double lik = ri[k];
                if (lik == 0.0) continue;
                const double *rk = lu + (size_t)k * (size_t)n;
                for (int64_t j = j_end; j < n; ++j) {
                    ri[j] -= lik * rk[j];
                }
            }
        }
        /* 3. L1-tiled 4-row-unrolled trailing GEMM: A22 -= L21 * U12 */
        for (int64_t j0 = j_end; j0 < n; j0 += jb_col) {
            int64_t j1 = (j0 + jb_col < n) ? (j0 + jb_col) : n;
            int64_t r = j_end;
            for (; r + 4 <= n; r += 4) {
                double *a0 = lu + (size_t)(r + 0) * (size_t)n;
                double *a1 = lu + (size_t)(r + 1) * (size_t)n;
                double *a2 = lu + (size_t)(r + 2) * (size_t)n;
                double *a3 = lu + (size_t)(r + 3) * (size_t)n;
                for (int64_t k = jb; k < j_end; ++k) {
                    double l0 = a0[k];
                    double l1 = a1[k];
                    double l2 = a2[k];
                    double l3 = a3[k];
                    const double *uk = lu + (size_t)k * (size_t)n;
                    for (int64_t j = j0; j < j1; ++j) {
                        double u = uk[j];
                        a0[j] -= l0 * u;
                        a1[j] -= l1 * u;
                        a2[j] -= l2 * u;
                        a3[j] -= l3 * u;
                    }
                }
            }
            for (; r < n; ++r) {
                double *ar = lu + (size_t)r * (size_t)n;
                for (int64_t k = jb; k < j_end; ++k) {
                    double lr = ar[k];
                    if (lr == 0.0) continue;
                    const double *uk = lu + (size_t)k * (size_t)n;
                    for (int64_t j = j0; j < j1; ++j) {
                        ar[j] -= lr * uk[j];
                    }
                }
            }
        }
    }
    return 0;
}

void mg_batch_invert_blocks_f64(
    int n_blocks,
    const int64_t *sizes,
    const int64_t *offsets,
    const double *in_blocks,
    double *out_inv,
    int32_t *status_flags,
    int symmetrize,
    int n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    #pragma omp parallel
    {
        size_t lu_cap = 0;
        size_t piv_cap = 0;
        double *lu = NULL;
        int64_t *piv = NULL;
        #pragma omp for schedule(dynamic, 16)
        for (int b = 0; b < n_blocks; ++b) {
            int64_t n = sizes[b];
            if (n <= 0) {
                status_flags[b] = 0;
                continue;
            }
            size_t nn = (size_t)n * (size_t)n;
            if (nn > lu_cap) {
                double *nlu = (double *)realloc(lu, nn * sizeof(double));
                if (!nlu) {
                    status_flags[b] = 1;
                    continue;
                }
                lu = nlu;
                lu_cap = nn;
            }
            if ((size_t)n > piv_cap) {
                int64_t *npiv = (int64_t *)realloc(piv, (size_t)n * sizeof(int64_t));
                if (!npiv) {
                    status_flags[b] = 1;
                    continue;
                }
                piv = npiv;
                piv_cap = (size_t)n;
            }
            const double *src = in_blocks + (size_t)offsets[b];
            double *inv = out_inv + (size_t)offsets[b];
            if (symmetrize) {
                for (int64_t i = 0; i < n; ++i) {
                    for (int64_t j = 0; j < n; ++j) {
                        lu[(size_t)i * (size_t)n + (size_t)j] = 0.5 * (
                            src[(size_t)i * (size_t)n + (size_t)j]
                            + src[(size_t)j * (size_t)n + (size_t)i]
                        );
                    }
                }
            } else {
                memcpy(lu, src, nn * sizeof(double));
            }
            for (int64_t i = 0; i < n; ++i) {
                piv[i] = i;
            }
            /* Blocked partial-pivoted LU factorization (P * A = L * U) */
            int fail = mg_blocked_lu_f64(lu, piv, n);
            if (!fail) {
                memset(inv, 0, nn * sizeof(double));
                for (int64_t i = 0; i < n; ++i) {
                    inv[(size_t)i * (size_t)n + (size_t)piv[i]] = 1.0;
                }
                /* Forward solve L * Y = P * I */
                for (int64_t i = 1; i < n; ++i) {
                    const double *lrow = lu + (size_t)i * (size_t)n;
                    double *irow = inv + (size_t)i * (size_t)n;
                    for (int64_t k = 0; k < i; ++k) {
                        double lik = lrow[k];
                        if (lik == 0.0) continue;
                        const double *krow = inv + (size_t)k * (size_t)n;
                        for (int64_t j = 0; j < n; ++j) {
                            irow[j] -= lik * krow[j];
                        }
                    }
                }
                /* Backward solve U * X = Y */
                for (int64_t i = n - 1; i >= 0; --i) {
                    const double *urow = lu + (size_t)i * (size_t)n;
                    double *irow = inv + (size_t)i * (size_t)n;
                    for (int64_t k = i + 1; k < n; ++k) {
                        double uik = urow[k];
                        if (uik == 0.0) continue;
                        const double *krow = inv + (size_t)k * (size_t)n;
                        for (int64_t j = 0; j < n; ++j) {
                            irow[j] -= uik * krow[j];
                        }
                    }
                    double inv_d = 1.0 / urow[i];
                    for (int64_t j = 0; j < n; ++j) {
                        irow[j] *= inv_d;
                    }
                }
                if (symmetrize) {
                    for (int64_t i = 0; i < n; ++i) {
                        for (int64_t j = i + 1; j < n; ++j) {
                            double avg = 0.5 * (
                                inv[(size_t)i * (size_t)n + (size_t)j]
                                + inv[(size_t)j * (size_t)n + (size_t)i]
                            );
                            inv[(size_t)i * (size_t)n + (size_t)j] = avg;
                            inv[(size_t)j * (size_t)n + (size_t)i] = avg;
                        }
                    }
                }
            }
            status_flags[b] = fail;
        }
        free(lu);
        free(piv);
    }
}

void mg_batch_ras_own_rows_f64(
    int n_patches,
    const int64_t *sizes,
    const int64_t *own_starts,
    const int64_t *own_ends,
    const int64_t *in_offsets,
    const int64_t *out_offsets,
    const double *in_mats,
    double *out_rows,
    int32_t *status_flags,
    int n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    #pragma omp parallel
    {
        size_t lu_cap = 0;
        size_t rhs_cap = 0;
        size_t piv_cap = 0;
        double *lu = NULL;
        double *rhs = NULL;
        int64_t *piv = NULL;
        #pragma omp for schedule(dynamic, 1)
        for (int p = 0; p < n_patches; ++p) {
            int64_t n = sizes[p];
            int64_t o0 = own_starts[p];
            int64_t o1 = own_ends[p];
            int64_t n_own = o1 - o0;
            if (n <= 0 || n_own <= 0) {
                status_flags[p] = 0;
                continue;
            }
            size_t nn = (size_t)n * (size_t)n;
            size_t nr = (size_t)n * (size_t)n_own;
            if (nn > lu_cap) {
                double *nlu = (double *)realloc(lu, nn * sizeof(double));
                if (!nlu) {
                    status_flags[p] = 1;
                    continue;
                }
                lu = nlu;
                lu_cap = nn;
            }
            if (nr > rhs_cap) {
                double *nrhs = (double *)realloc(rhs, nr * sizeof(double));
                if (!nrhs) {
                    status_flags[p] = 1;
                    continue;
                }
                rhs = nrhs;
                rhs_cap = nr;
            }
            if ((size_t)n > piv_cap) {
                int64_t *npiv = (int64_t *)realloc(piv, (size_t)n * sizeof(int64_t));
                if (!npiv) {
                    status_flags[p] = 1;
                    continue;
                }
                piv = npiv;
                piv_cap = (size_t)n;
            }
            /* Transpose A into lu so we solve A^T X = E_own */
            const double *src = in_mats + (size_t)in_offsets[p];
            for (int64_t i = 0; i < n; ++i) {
                for (int64_t j = 0; j < n; ++j) {
                    lu[(size_t)i * (size_t)n + (size_t)j] =
                        src[(size_t)j * (size_t)n + (size_t)i];
                }
                piv[i] = i;
            }
            int fail = mg_blocked_lu_f64(lu, piv, n);
            if (!fail) {
                memset(rhs, 0, nr * sizeof(double));
                int64_t first_nz = n;
                for (int64_t i = 0; i < n; ++i) {
                    int64_t orig_r = piv[i];
                    if (orig_r >= o0 && orig_r < o1) {
                        rhs[(size_t)i * (size_t)n_own + (size_t)(orig_r - o0)] = 1.0;
                        if (i < first_nz) first_nz = i;
                    }
                }
                /* Forward solve L * Y = P * E_own (skip leading zero rows) */
                for (int64_t i = first_nz + 1; i < n; ++i) {
                    const double *lrow = lu + (size_t)i * (size_t)n;
                    double *rrow = rhs + (size_t)i * (size_t)n_own;
                    for (int64_t k = first_nz; k < i; ++k) {
                        double lik = lrow[k];
                        if (lik == 0.0) continue;
                        const double *krow = rhs + (size_t)k * (size_t)n_own;
                        for (int64_t c = 0; c < n_own; ++c) {
                            rrow[c] -= lik * krow[c];
                        }
                    }
                }
                /* Backward solve U * X = Y */
                for (int64_t i = n - 1; i >= 0; --i) {
                    const double *urow = lu + (size_t)i * (size_t)n;
                    double *rrow = rhs + (size_t)i * (size_t)n_own;
                    for (int64_t k = i + 1; k < n; ++k) {
                        double uik = urow[k];
                        if (uik == 0.0) continue;
                        const double *krow = rhs + (size_t)k * (size_t)n_own;
                        for (int64_t c = 0; c < n_own; ++c) {
                            rrow[c] -= uik * krow[c];
                        }
                    }
                    double inv_d = 1.0 / urow[i];
                    for (int64_t c = 0; c < n_own; ++c) {
                        rrow[c] *= inv_d;
                    }
                }
                /* Transpose X (n x n_own) into out_rows (n_own x n) */
                double *dst = out_rows + (size_t)out_offsets[p];
                for (int64_t c = 0; c < n_own; ++c) {
                    double *drow = dst + (size_t)c * (size_t)n;
                    for (int64_t i = 0; i < n; ++i) {
                        double val = rhs[(size_t)i * (size_t)n_own + (size_t)c];
                        if (!isfinite(val)) {
                            fail = 1;
                        }
                        drow[i] = val;
                    }
                }
            }
            status_flags[p] = fail;
        }
        free(lu);
        free(rhs);
        free(piv);
    }
}

void mg_csr_gs_sweep_f64(
    int n,
    const int32_t *indptr,
    const int32_t *indices,
    const double *data,
    const double *diag_inv,
    double omega,
    int direction,
    const double *rhs,
    double *u
) {
    if (direction >= 0) {
        for (int i = 0; i < n; ++i) {
            double di = diag_inv[i];
            if (di == 0.0) {
                u[i] = 0.0;
                continue;
            }
            double acc = rhs[i];
            int32_t p0 = indptr[i];
            int32_t p1 = indptr[i + 1];
            for (int32_t p = p0; p < p1; ++p) {
                int32_t j = indices[p];
                if (j < i) {
                    acc -= data[p] * u[j];
                }
            }
            u[i] = omega * di * acc;
        }
    } else {
        for (int i = n - 1; i >= 0; --i) {
            double di = diag_inv[i];
            if (di == 0.0) {
                u[i] = 0.0;
                continue;
            }
            double acc = rhs[i];
            int32_t p0 = indptr[i];
            int32_t p1 = indptr[i + 1];
            for (int32_t p = p0; p < p1; ++p) {
                int32_t j = indices[p];
                if (j > i) {
                    acc -= data[p] * u[j];
                }
            }
            u[i] = omega * di * acc;
        }
    }
}

void mg_project_maue_leaf_list1_f64(
    int n_pairs,
    int r_pad,
    const int64_t *list1_tgt,
    const int64_t *list1_src,
    const int64_t *rev_pair_idx,
    const int64_t *leaf_ranks,
    const int64_t *leaf_starts,
    const int64_t *leaf_ends,
    const int64_t *aq_starts,
    const int64_t *aq_ends,
    const double *aq_xyz,
    const int64_t *cproj_offsets,
    const double *cproj0,
    const double *cproj1,
    const double *cproj2,
    int has_delta_csr,
    const int32_t *d_indptr,
    const int32_t *d_indices,
    const double *d_data,
    const double *q_flat,
    const int64_t *q_offsets,
    int r1_n_comp,
    double stab_alpha,
    const double *sv_proj_flat,
    const int64_t *sv_proj_offsets,
    double *list1_out,
    int n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    double inv_4pi = 1.0 / (4.0 * M_PI);
    size_t rp_sq = (size_t)r_pad * (size_t)r_pad;
    #pragma omp parallel
    {
        size_t tmp_cap = 0;
        size_t xs_cap = 0;
        double *tmp0 = NULL;
        double *tmp1 = NULL;
        double *tmp2 = NULL;
        double *xs_x = NULL;
        double *xs_y = NULL;
        double *xs_z = NULL;

        #pragma omp for schedule(dynamic, 8)
        for (int kp = 0; kp < n_pairs; ++kp) {
            int64_t bt = list1_tgt[kp];
            int64_t bs = list1_src[kp];
            int64_t rev_kp = (rev_pair_idx != NULL) ? rev_pair_idx[kp] : -1;
            if (rev_kp >= 0 && bt > bs) {
                continue;
            }
            int64_t rt = leaf_ranks[bt];
            int64_t rs = leaf_ranks[bs];
            int64_t q0_t = aq_starts[bt];
            int64_t q1_t = aq_ends[bt];
            int64_t q0_s = aq_starts[bs];
            int64_t q1_s = aq_ends[bs];
            int64_t nqt = q1_t - q0_t;
            int64_t nqs = q1_s - q0_s;
            double *out_b = list1_out + (size_t)kp * rp_sq;
            memset(out_b, 0, rp_sq * sizeof(double));
            if (rt <= 0 || rs <= 0) {
                if (rev_kp >= 0 && bt < bs) {
                    double *orv = list1_out + (size_t)rev_kp * rp_sq;
                    memset(orv, 0, rp_sq * sizeof(double));
                }
                continue;
            }
            if (nqt > 0 && nqs > 0) {
                size_t need = (size_t)nqt * (size_t)rs;
                if (need > tmp_cap) {
                    double *t0 = (double *)realloc(tmp0, need * sizeof(double));
                    double *t1 = (double *)realloc(tmp1, need * sizeof(double));
                    double *t2 = (double *)realloc(tmp2, need * sizeof(double));
                    if (!t0 || !t1 || !t2) {
                        if (t0) tmp0 = t0;
                        if (t1) tmp1 = t1;
                        if (t2) tmp2 = t2;
                        continue;
                    }
                    tmp0 = t0; tmp1 = t1; tmp2 = t2;
                    tmp_cap = need;
                }
                if ((size_t)nqs > xs_cap) {
                    size_t nsz = (size_t)nqs * sizeof(double);
                    double *nx = (double *)realloc(xs_x, nsz);
                    double *ny = (double *)realloc(xs_y, nsz);
                    double *nz = (double *)realloc(xs_z, nsz);
                    if (!nx || !ny || !nz) {
                        if (nx) xs_x = nx;
                        if (ny) xs_y = ny;
                        if (nz) xs_z = nz;
                        continue;
                    }
                    xs_x = nx; xs_y = ny; xs_z = nz;
                    xs_cap = (size_t)nqs;
                }
                const double *xt = aq_xyz + (size_t)q0_t * 3;
                const double *xs = aq_xyz + (size_t)q0_s * 3;
                for (int64_t j = 0; j < nqs; ++j) {
                    xs_x[j] = xs[3 * j + 0];
                    xs_y[j] = xs[3 * j + 1];
                    xs_z[j] = xs[3 * j + 2];
                }
                const double *ct0 = cproj0 + (size_t)cproj_offsets[bt];
                const double *ct1 = cproj1 + (size_t)cproj_offsets[bt];
                const double *ct2 = cproj2 + (size_t)cproj_offsets[bt];
                const double *cs0 = cproj0 + (size_t)cproj_offsets[bs];
                const double *cs1 = cproj1 + (size_t)cproj_offsets[bs];
                const double *cs2 = cproj2 + (size_t)cproj_offsets[bs];

                /* tmp_a[i, c] = sum_j G(xt[i], xs[j]) * cs_a[j, c] */
                for (int64_t i = 0; i < nqt; ++i) {
                    double ax = xt[3 * i + 0];
                    double ay = xt[3 * i + 1];
                    double az = xt[3 * i + 2];
                    double *r0 = tmp0 + (size_t)i * (size_t)rs;
                    double *r1 = tmp1 + (size_t)i * (size_t)rs;
                    double *r2 = tmp2 + (size_t)i * (size_t)rs;
                    if (rs == 8) {
                        double a0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                        double a1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                        double a2[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                        for (int64_t j0 = 0; j0 < nqs; j0 += 64) {
                            int64_t jb = (nqs - j0 < 64) ? (nqs - j0) : 64;
                            double g_buf[64];
                            for (int64_t jj = 0; jj < jb; ++jj) {
                                double dx = ax - xs_x[j0 + jj];
                                double dy = ay - xs_y[j0 + jj];
                                double dz = az - xs_z[j0 + jj];
                                double r2v = dx * dx + dy * dy + dz * dz;
                                double r2s = (r2v > 1e-28) ? r2v : 1.0;
                                double gv = inv_4pi / sqrt(r2s);
                                g_buf[jj] = (r2v > 1e-28) ? gv : 0.0;
                            }
                            for (int64_t jj = 0; jj < jb; ++jj) {
                                double g = g_buf[jj];
                                const double *s0 = cs0 + (size_t)(j0 + jj) * 8;
                                const double *s1 = cs1 + (size_t)(j0 + jj) * 8;
                                const double *s2 = cs2 + (size_t)(j0 + jj) * 8;
                                for (int c = 0; c < 8; ++c) {
                                    a0[c] += g * s0[c];
                                    a1[c] += g * s1[c];
                                    a2[c] += g * s2[c];
                                }
                            }
                        }
                        for (int c = 0; c < 8; ++c) {
                            r0[c] = a0[c];
                            r1[c] = a1[c];
                            r2[c] = a2[c];
                        }
                    } else {
                        for (int64_t c = 0; c < rs; ++c) {
                            r0[c] = 0.0; r1[c] = 0.0; r2[c] = 0.0;
                        }
                        for (int64_t j0 = 0; j0 < nqs; j0 += 64) {
                            int64_t jb = (nqs - j0 < 64) ? (nqs - j0) : 64;
                            double g_buf[64];
                            for (int64_t jj = 0; jj < jb; ++jj) {
                                double dx = ax - xs_x[j0 + jj];
                                double dy = ay - xs_y[j0 + jj];
                                double dz = az - xs_z[j0 + jj];
                                double r2v = dx * dx + dy * dy + dz * dz;
                                double r2s = (r2v > 1e-28) ? r2v : 1.0;
                                double gv = inv_4pi / sqrt(r2s);
                                g_buf[jj] = (r2v > 1e-28) ? gv : 0.0;
                            }
                            for (int64_t jj = 0; jj < jb; ++jj) {
                                double g = g_buf[jj];
                                size_t off = (size_t)(j0 + jj) * (size_t)rs;
                                const double *s0 = cs0 + off;
                                const double *s1 = cs1 + off;
                                const double *s2 = cs2 + off;
                                for (int64_t c = 0; c < rs; ++c) {
                                    r0[c] += g * s0[c];
                                    r1[c] += g * s1[c];
                                    r2[c] += g * s2[c];
                                }
                            }
                        }
                    }
                }
                /* out_b[r, c] = sum_{a,i} ct_a[i, r] * tmp_a[i, c] */
                for (int64_t i = 0; i < nqt; ++i) {
                    const double *t0r = tmp0 + (size_t)i * (size_t)rs;
                    const double *t1r = tmp1 + (size_t)i * (size_t)rs;
                    const double *t2r = tmp2 + (size_t)i * (size_t)rs;
                    const double *p0r = ct0 + (size_t)i * (size_t)rt;
                    const double *p1r = ct1 + (size_t)i * (size_t)rt;
                    const double *p2r = ct2 + (size_t)i * (size_t)rt;
                    for (int64_t r = 0; r < rt; ++r) {
                        double q0v = p0r[r];
                        double q1v = p1r[r];
                        double q2v = p2r[r];
                        double *orow = out_b + (size_t)r * (size_t)r_pad;
                        for (int64_t c = 0; c < rs; ++c) {
                            orow[c] += q0v * t0r[c] + q1v * t1r[c]
                                     + q2v * t2r[c];
                        }
                    }
                }
            }
            /* Inline sparse delta_perm projection */
            if (has_delta_csr && leaf_starts != NULL && leaf_ends != NULL
                && q_flat != NULL && q_offsets != NULL) {
                int64_t s0_t = leaf_starts[bt];
                int64_t s1_t = leaf_ends[bt];
                int64_t s0_s = leaf_starts[bs];
                int64_t s1_s = leaf_ends[bs];
                int32_t s0_s32 = (int32_t)s0_s;
                int32_t s1_s32 = (int32_t)s1_s;
                const double *qt = q_flat + (size_t)q_offsets[bt];
                const double *qs = q_flat + (size_t)q_offsets[bs];
                for (int64_t i = s0_t; i < s1_t; ++i) {
                    int32_t p0 = d_indptr[i];
                    int32_t p1 = d_indptr[i + 1];
                    int32_t pos = lower_bound_i32(d_indices, p0, p1, s0_s32);
                    if (pos >= p1 || d_indices[pos] >= s1_s32) {
                        continue;
                    }
                    const double *qti = qt + (size_t)(i - s0_t) * (size_t)rt;
                    while (pos < p1 && d_indices[pos] < s1_s32) {
                        double dv = d_data[pos];
                        size_t j_off = (size_t)(d_indices[pos] - s0_s32);
                        const double *qsj = qs + j_off * (size_t)rs;
                        for (int64_t r = 0; r < rt; ++r) {
                            double qv = qti[r] * dv;
                            double *orow = out_b + (size_t)r * (size_t)r_pad;
                            for (int64_t c = 0; c < rs; ++c) {
                                orow[c] += qv * qsj[c];
                            }
                        }
                        ++pos;
                    }
                }
            }
            /* Inline rank-1 stabilization */
            if (r1_n_comp > 0 && stab_alpha != 0.0 && sv_proj_flat != NULL) {
                const double *svt = sv_proj_flat + (size_t)sv_proj_offsets[bt];
                const double *svs = sv_proj_flat + (size_t)sv_proj_offsets[bs];
                for (int k = 0; k < r1_n_comp; ++k) {
                    const double *vt = svt + (size_t)k * (size_t)rt;
                    const double *vs = svs + (size_t)k * (size_t)rs;
                    for (int64_t r = 0; r < rt; ++r) {
                        double vtr = stab_alpha * vt[r];
                        double *orow = out_b + (size_t)r * (size_t)r_pad;
                        for (int64_t c = 0; c < rs; ++c) {
                            orow[c] += vtr * vs[c];
                        }
                    }
                }
            }
            /* Mirror symmetric transpose partner (bs, bt) */
            if (rev_kp >= 0 && bt < bs) {
                double *out_rev = list1_out + (size_t)rev_kp * rp_sq;
                memset(out_rev, 0, rp_sq * sizeof(double));
                for (int64_t r = 0; r < rt; ++r) {
                    const double *orow = out_b + (size_t)r * (size_t)r_pad;
                    for (int64_t c = 0; c < rs; ++c) {
                        out_rev[(size_t)c * (size_t)r_pad + (size_t)r] = orow[c];
                    }
                }
            }
        }
        free(tmp0);
        free(tmp1);
        free(tmp2);
        free(xs_x);
        free(xs_y);
        free(xs_z);
    }
}

void mg_project_maue_leaf_diag_sparse_f64(
    int n_leaves,
    const int64_t *leaf_starts,
    const int64_t *leaf_ends,
    const int64_t *aq_starts,
    const int64_t *aq_ends,
    const double *aq_xyz,
    const int64_t *c_row_ptr,
    const int32_t *c_col_idx,
    const double *c_v0,
    const double *c_v1,
    const double *c_v2,
    const int32_t *d_indptr,
    const int32_t *d_indices,
    const double *d_data,
    int r1_n_comp,
    double stab_alpha,
    const double *sv_leaf_flat,
    const int64_t *sv_leaf_offsets,
    const int64_t *diag_offsets,
    double *diag_out,
    int n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    double inv_4pi = 1.0 / (4.0 * M_PI);
    #pragma omp parallel
    {
        size_t q_cap = 0;
        size_t nb_cap = 0;
        double *qx = NULL;
        double *qy = NULL;
        double *qz = NULL;
        double *g_row = NULL;
        double *acc0 = NULL;
        double *acc1 = NULL;
        double *acc2 = NULL;

        #pragma omp for schedule(dynamic, 4)
        for (int b = 0; b < n_leaves; ++b) {
            int64_t s0 = leaf_starts[b];
            int64_t s1 = leaf_ends[b];
            int64_t nb = s1 - s0;
            if (nb <= 0) continue;
            double *mat = diag_out + (size_t)diag_offsets[b];
            size_t nn = (size_t)nb * (size_t)nb;
            memset(mat, 0, nn * sizeof(double));

            int64_t q0 = aq_starts[b];
            int64_t q1 = aq_ends[b];
            int64_t nq = q1 - q0;
            if (nq > 0) {
                if ((size_t)nq > q_cap) {
                    size_t nsz = (size_t)nq * sizeof(double);
                    double *nx = (double *)realloc(qx, nsz);
                    double *ny = (double *)realloc(qy, nsz);
                    double *nz = (double *)realloc(qz, nsz);
                    double *ng = (double *)realloc(g_row, nsz);
                    if (!nx || !ny || !nz || !ng) {
                        if (nx) qx = nx;
                        if (ny) qy = ny;
                        if (nz) qz = nz;
                        if (ng) g_row = ng;
                        continue;
                    }
                    qx = nx; qy = ny; qz = nz; g_row = ng;
                    q_cap = (size_t)nq;
                }
                if ((size_t)nb > nb_cap) {
                    size_t bsz = (size_t)nb * sizeof(double);
                    double *a0 = (double *)realloc(acc0, bsz);
                    double *a1 = (double *)realloc(acc1, bsz);
                    double *a2 = (double *)realloc(acc2, bsz);
                    if (!a0 || !a1 || !a2) {
                        if (a0) acc0 = a0;
                        if (a1) acc1 = a1;
                        if (a2) acc2 = a2;
                        continue;
                    }
                    acc0 = a0; acc1 = a1; acc2 = a2;
                    nb_cap = (size_t)nb;
                }
                const double *xyz = aq_xyz + (size_t)q0 * 3;
                for (int64_t iq = 0; iq < nq; ++iq) {
                    qx[iq] = xyz[3 * iq + 0];
                    qy[iq] = xyz[3 * iq + 1];
                    qz[iq] = xyz[3 * iq + 2];
                }
                /* Two-step upper-triangle accumulation: M + M^T */
                for (int64_t iq = 0; iq < nq - 1; ++iq) {
                    int64_t pt0 = c_row_ptr[q0 + iq];
                    int64_t pt1 = c_row_ptr[q0 + iq + 1];
                    if (pt0 >= pt1) continue;
                    double ax = qx[iq];
                    double ay = qy[iq];
                    double az = qz[iq];
                    for (int64_t jq = iq + 1; jq < nq; ++jq) {
                        double dx = ax - qx[jq];
                        double dy = ay - qy[jq];
                        double dz = az - qz[jq];
                        double r2v = dx * dx + dy * dy + dz * dz;
                        double r2s = (r2v > 1e-28) ? r2v : 1.0;
                        double gv = inv_4pi / sqrt(r2s);
                        g_row[jq] = (r2v > 1e-28) ? gv : 0.0;
                    }
                    for (int64_t c = 0; c < nb; ++c) {
                        acc0[c] = 0.0; acc1[c] = 0.0; acc2[c] = 0.0;
                    }
                    for (int64_t jq = iq + 1; jq < nq; ++jq) {
                        double g = g_row[jq];
                        if (g == 0.0) continue;
                        int64_t ps0 = c_row_ptr[q0 + jq];
                        int64_t ps1 = c_row_ptr[q0 + jq + 1];
                        for (int64_t is = ps0; is < ps1; ++is) {
                            int32_t cs = c_col_idx[is];
                            acc0[cs] += g * c_v0[is];
                            acc1[cs] += g * c_v1[is];
                            acc2[cs] += g * c_v2[is];
                        }
                    }
                    for (int64_t it = pt0; it < pt1; ++it) {
                        int32_t ct = c_col_idx[it];
                        double v0 = c_v0[it];
                        double v1 = c_v1[it];
                        double v2 = c_v2[it];
                        double *mrow = mat + (size_t)ct * (size_t)nb;
                        for (int64_t c = 0; c < nb; ++c) {
                            mrow[c] += v0 * acc0[c] + v1 * acc1[c]
                                     + v2 * acc2[c];
                        }
                    }
                }
                /* Symmetrize M -> M + M^T */
                for (int64_t r = 0; r < nb; ++r) {
                    mat[(size_t)r * (size_t)nb + (size_t)r] *= 2.0;
                    for (int64_t c = r + 1; c < nb; ++c) {
                        double v = mat[(size_t)r * (size_t)nb + (size_t)c]
                                 + mat[(size_t)c * (size_t)nb + (size_t)r];
                        mat[(size_t)r * (size_t)nb + (size_t)c] = v;
                        mat[(size_t)c * (size_t)nb + (size_t)r] = v;
                    }
                }
            }
            /* Add sparse delta_perm[s0:s1, s0:s1] */
            if (d_indptr != NULL) {
                int32_t s0_32 = (int32_t)s0;
                int32_t s1_32 = (int32_t)s1;
                for (int64_t i = 0; i < nb; ++i) {
                    int64_t gi = s0 + i;
                    int32_t p0 = d_indptr[gi];
                    int32_t p1 = d_indptr[gi + 1];
                    int32_t pos = lower_bound_i32(d_indices, p0, p1, s0_32);
                    double *mrow = mat + (size_t)i * (size_t)nb;
                    while (pos < p1 && d_indices[pos] < s1_32) {
                        mrow[d_indices[pos] - s0_32] += d_data[pos];
                        ++pos;
                    }
                }
            }
            /* Add rank-1 stabilization */
            if (r1_n_comp > 0 && stab_alpha != 0.0 && sv_leaf_flat != NULL) {
                const double *sv = sv_leaf_flat + (size_t)sv_leaf_offsets[b];
                for (int k = 0; k < r1_n_comp; ++k) {
                    const double *vk = sv + (size_t)k * (size_t)nb;
                    for (int64_t r = 0; r < nb; ++r) {
                        double vr = stab_alpha * vk[r];
                        double *mrow = mat + (size_t)r * (size_t)nb;
                        for (int64_t c = 0; c < nb; ++c) {
                            mrow[c] += vr * vk[c];
                        }
                    }
                }
            }
            /* Exact symmetrization */
            for (int64_t i = 0; i < nb; ++i) {
                for (int64_t j = i + 1; j < nb; ++j) {
                    double avg = 0.5 * (
                        mat[(size_t)i * (size_t)nb + (size_t)j]
                        + mat[(size_t)j * (size_t)nb + (size_t)i]
                    );
                    mat[(size_t)i * (size_t)nb + (size_t)j] = avg;
                    mat[(size_t)j * (size_t)nb + (size_t)i] = avg;
                }
            }
        }
        free(qx);
        free(qy);
        free(qz);
        free(g_row);
        free(acc0);
        free(acc1);
        free(acc2);
    }
}

static inline void eval_vec_kernel_pair_f64(
    int vec_family,
    double mu,
    double nu,
    double beta,
    double gamma,
    double dx,
    double dy,
    double dz,
    double nsx,
    double nsy,
    double nsz,
    double out9[9]
) {
    double r2 = dx * dx + dy * dy + dz * dz;
    if (r2 <= 1e-28) {
        for (int k = 0; k < 9; ++k) out9[k] = 0.0;
        return;
    }
    double r = sqrt(r2);
    double ir = 1.0 / r;
    double ir3 = ir / r2;
    double ir5 = ir3 / r2;
    double rv[3] = {dx, dy, dz};
    double nv[3] = {nsx, nsy, nsz};
    for (int k = 0; k < 9; ++k) out9[k] = 0.0;

    if (vec_family == 0) {
        /* 3D Stokes: Stokeslet SL + Stresslet DL */
        if (gamma != 0.0) {
            double c_sl = gamma / (8.0 * M_PI * mu);
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    double v = rv[i] * rv[j] * ir3;
                    if (i == j) v += ir;
                    out9[3 * i + j] += c_sl * v;
                }
            }
        }
        if (beta != 0.0) {
            double rdn = dx * nsx + dy * nsy + dz * nsz;
            double c_dl = beta * (3.0 / (4.0 * M_PI)) * rdn * ir5;
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    out9[3 * i + j] += c_dl * rv[i] * rv[j];
                }
            }
        }
    } else {
        /* 3D Navier linear elasticity: Kelvinlet SL + Traction DL */
        double om = 1.0 - nu;
        double om2 = 1.0 - 2.0 * nu;
        if (gamma != 0.0) {
            double c_sl = gamma / (16.0 * M_PI * mu * om);
            double kap = 3.0 - 4.0 * nu;
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    double v = rv[i] * rv[j] * ir3;
                    if (i == j) v += kap * ir;
                    out9[3 * i + j] += c_sl * v;
                }
            }
        }
        if (beta != 0.0) {
            double rdn = dx * nsx + dy * nsy + dz * nsz;
            double c_dl = beta / (8.0 * M_PI * om);
            double c_d1 = c_dl * om2 * rdn * ir3;
            double c_d3 = c_dl * 3.0 * rdn * ir5;
            double c_as = c_dl * om2 * ir3;
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    double v = c_d3 * rv[i] * rv[j]
                             + c_as * (nv[i] * rv[j] - rv[i] * nv[j]);
                    if (i == j) v += c_d1;
                    out9[3 * i + j] += v;
                }
            }
        }
    }
}

void mg_eval_vec_tri_near_pairs_f64(
    int vec_family,
    double mu,
    double nu,
    double beta,
    double gamma,
    int n_pairs,
    int n_q,
    int n_hi,
    const int64_t *pair_t,
    const int64_t *pair_s,
    const double *tgt_xyz,
    const double *hi_xyz,
    const double *hi_nrm,
    const double *hi_wts,
    const double *l_hi,
    double *out_blocks,
    int n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    int n3 = 3 * n_q;
    size_t blk_sz = (size_t)n3 * (size_t)n3;
    #pragma omp parallel for schedule(dynamic, 16)
    for (int p = 0; p < n_pairs; ++p) {
        int64_t ti = pair_t[p];
        int64_t tj = pair_s[p];
        const double *xt = tgt_xyz + (size_t)ti * (size_t)n_q * 3;
        const double *xh = hi_xyz + (size_t)tj * (size_t)n_hi * 3;
        const double *nh = hi_nrm + (size_t)tj * (size_t)n_hi * 3;
        const double *wh = hi_wts + (size_t)tj * (size_t)n_hi;
        double *blk = out_blocks + (size_t)p * blk_sz;
        memset(blk, 0, blk_sz * sizeof(double));
        for (int a = 0; a < n_q; ++a) {
            double ax = xt[3 * a + 0];
            double ay = xt[3 * a + 1];
            double az = xt[3 * a + 2];
            for (int h = 0; h < n_hi; ++h) {
                double dx = ax - xh[3 * h + 0];
                double dy = ay - xh[3 * h + 1];
                double dz = az - xh[3 * h + 2];
                double k9[9];
                eval_vec_kernel_pair_f64(
                    vec_family, mu, nu, beta, gamma,
                    dx, dy, dz,
                    nh[3 * h + 0], nh[3 * h + 1], nh[3 * h + 2],
                    k9
                );
                double wv = wh[h];
                for (int k = 0; k < 9; ++k) k9[k] *= wv;
                const double *lrow = l_hi + (size_t)h * (size_t)n_q;
                for (int ci = 0; ci < 3; ++ci) {
                    double *brow = blk + (size_t)(3 * a + ci) * (size_t)n3;
                    double k0 = k9[3 * ci + 0];
                    double k1 = k9[3 * ci + 1];
                    double k2 = k9[3 * ci + 2];
                    for (int b = 0; b < n_q; ++b) {
                        double lb = lrow[b];
                        brow[3 * b + 0] += k0 * lb;
                        brow[3 * b + 1] += k1 * lb;
                        brow[3 * b + 2] += k2 * lb;
                    }
                }
            }
        }
    }
}

void mg_apply_vec_far_direct_f64(
    int vec_family,
    double mu,
    double nu,
    double beta,
    double gamma,
    int n_nodes,
    const double *xyz,
    const double *nrm,
    const double *sw_vec,
    double *out_vec,
    int n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n_nodes; ++i) {
        double ax = xyz[3 * i + 0];
        double ay = xyz[3 * i + 1];
        double az = xyz[3 * i + 2];
        double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0;
        for (int j = 0; j < n_nodes; ++j) {
            double dx = ax - xyz[3 * j + 0];
            double dy = ay - xyz[3 * j + 1];
            double dz = az - xyz[3 * j + 2];
            double k9[9];
            eval_vec_kernel_pair_f64(
                vec_family, mu, nu, beta, gamma,
                dx, dy, dz,
                nrm[3 * j + 0], nrm[3 * j + 1], nrm[3 * j + 2],
                k9
            );
            double s0 = sw_vec[3 * j + 0];
            double s1 = sw_vec[3 * j + 1];
            double s2 = sw_vec[3 * j + 2];
            acc0 += k9[0] * s0 + k9[1] * s1 + k9[2] * s2;
            acc1 += k9[3] * s0 + k9[4] * s1 + k9[5] * s2;
            acc2 += k9[6] * s0 + k9[7] * s1 + k9[8] * s2;
        }
        out_vec[3 * i + 0] = acc0;
        out_vec[3 * i + 1] = acc1;
        out_vec[3 * i + 2] = acc2;
    }
}

int mg_project_vec_leaf_list1_f64(
    int vec_family,
    double mu,
    double nu,
    double alpha,
    double beta,
    double gamma,
    double rank1_alpha,
    int use_weight_scaling,
    int n_pairs,
    int r_pad,
    const int64_t *list1_tgt,
    const int64_t *list1_src,
    const int64_t *leaf_starts,
    const int64_t *leaf_ends,
    const double *xyz_p,
    const double *nrm_p,
    const double *w_p,
    const double *sw_p,
    const double *isw_p,
    const double *q_flat,
    const int64_t *q_offsets,
    const int64_t *leaf_ranks,
    int has_delta_csr,
    const int32_t *d_indptr,
    const int32_t *d_indices,
    const double *d_data,
    const int64_t *diag_offsets,
    double *diag_out,
    int store_fine_l1,
    const int64_t *fine_l1_offsets,
    double *fine_l1_out,
    double *list1_out,
    int n_threads
) {
    int err = 0;
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    size_t rp_sq = (size_t)r_pad * (size_t)r_pad;
    #pragma omp parallel
    {
        size_t mat_cap = 0;
        size_t tmp_cap = 0;
        double *mat = NULL;
        double *tmp = NULL;
        #pragma omp for schedule(dynamic, 4)
        for (int kp = 0; kp < n_pairs; ++kp) {
            int cur_err = 0;
            #pragma omp atomic read
            cur_err = err;
            if (cur_err) continue;

            int64_t bt = list1_tgt[kp];
            int64_t bs = list1_src[kp];
            int64_t s0_t = leaf_starts[bt];
            int64_t s1_t = leaf_ends[bt];
            int64_t s0_s = leaf_starts[bs];
            int64_t s1_s = leaf_ends[bs];
            int64_t nt = s1_t - s0_t;
            int64_t ns = s1_s - s0_s;
            int64_t nt3 = 3 * nt;
            int64_t ns3 = 3 * ns;
            int64_t rt = leaf_ranks[bt];
            int64_t rs = leaf_ranks[bs];

            size_t need_m = (size_t)nt3 * (size_t)ns3;
            if (need_m > mat_cap) {
                size_t alloc_m = need_m ? need_m : 1;
                double *nm = (double *)realloc(mat, alloc_m * sizeof(double));
                if (!nm) {
                    #pragma omp atomic write
                    err = 1;
                    continue;
                }
                mat = nm;
                mat_cap = need_m;
            }
            size_t need_t = (size_t)nt3 * (size_t)rs;
            if (need_t > tmp_cap) {
                size_t alloc_t = need_t ? need_t : 1;
                double *nt_b = (double *)realloc(tmp, alloc_t * sizeof(double));
                if (!nt_b) {
                    #pragma omp atomic write
                    err = 1;
                    continue;
                }
                tmp = nt_b;
                tmp_cap = need_t;
            }

            /* 1. Smooth 3x3 vector kernel baseline (+ optional rank-1 normal) */
            for (int64_t i = 0; i < nt; ++i) {
                int64_t gi = s0_t + i;
                double ax = xyz_p[3 * gi + 0];
                double ay = xyz_p[3 * gi + 1];
                double az = xyz_p[3 * gi + 2];
                double nti0 = nrm_p[3 * gi + 0];
                double nti1 = nrm_p[3 * gi + 1];
                double nti2 = nrm_p[3 * gi + 2];
                double *r0 = mat + (size_t)(3 * i + 0) * (size_t)ns3;
                double *r1 = mat + (size_t)(3 * i + 1) * (size_t)ns3;
                double *r2 = mat + (size_t)(3 * i + 2) * (size_t)ns3;
                for (int64_t j = 0; j < ns; ++j) {
                    int64_t gj = s0_s + j;
                    double dx = ax - xyz_p[3 * gj + 0];
                    double dy = ay - xyz_p[3 * gj + 1];
                    double dz = az - xyz_p[3 * gj + 2];
                    double nsj0 = nrm_p[3 * gj + 0];
                    double nsj1 = nrm_p[3 * gj + 1];
                    double nsj2 = nrm_p[3 * gj + 2];
                    double k9[9];
                    eval_vec_kernel_pair_f64(
                        vec_family, mu, nu, beta, gamma,
                        dx, dy, dz, nsj0, nsj1, nsj2, k9
                    );
                    if (rank1_alpha != 0.0) {
                        k9[0] += rank1_alpha * nti0 * nsj0;
                        k9[1] += rank1_alpha * nti0 * nsj1;
                        k9[2] += rank1_alpha * nti0 * nsj2;
                        k9[3] += rank1_alpha * nti1 * nsj0;
                        k9[4] += rank1_alpha * nti1 * nsj1;
                        k9[5] += rank1_alpha * nti1 * nsj2;
                        k9[6] += rank1_alpha * nti2 * nsj0;
                        k9[7] += rank1_alpha * nti2 * nsj1;
                        k9[8] += rank1_alpha * nti2 * nsj2;
                    }
                    double wj = w_p[gj];
                    r0[3 * j + 0] = k9[0] * wj;
                    r0[3 * j + 1] = k9[1] * wj;
                    r0[3 * j + 2] = k9[2] * wj;
                    r1[3 * j + 0] = k9[3] * wj;
                    r1[3 * j + 1] = k9[4] * wj;
                    r1[3 * j + 2] = k9[5] * wj;
                    r2[3 * j + 0] = k9[6] * wj;
                    r2[3 * j + 1] = k9[7] * wj;
                    r2[3 * j + 2] = k9[8] * wj;
                }
            }

            /* 2. Add sparse near-field singular correction delta_perm_csr */
            if (has_delta_csr) {
                int32_t c0_s32 = (int32_t)(3 * s0_s);
                int32_t c1_s32 = (int32_t)(3 * s1_s);
                for (int64_t r = 0; r < nt3; ++r) {
                    int64_t gr = 3 * s0_t + r;
                    int32_t p0 = d_indptr[gr];
                    int32_t p1 = d_indptr[gr + 1];
                    int32_t pos = lower_bound_i32(d_indices, p0, p1, c0_s32);
                    double *row = mat + (size_t)r * (size_t)ns3;
                    while (pos < p1 && d_indices[pos] < c1_s32) {
                        row[d_indices[pos] - c0_s32] += d_data[pos];
                        ++pos;
                    }
                }
            }

            /* 3. Diagonal alpha */
            if (bt == bs && alpha != 0.0) {
                for (int64_t r = 0; r < nt3; ++r) {
                    mat[(size_t)r * (size_t)ns3 + (size_t)r] += alpha;
                }
            }

            /* 4. Similarity weight scaling W^{1/2} mat W^{-1/2} */
            if (use_weight_scaling) {
                for (int64_t i = 0; i < nt; ++i) {
                    double swt = sw_p[s0_t + i];
                    for (int ci = 0; ci < 3; ++ci) {
                        double *row = mat + (size_t)(3 * i + ci) * (size_t)ns3;
                        for (int64_t j = 0; j < ns; ++j) {
                            double fac = swt * isw_p[s0_s + j];
                            row[3 * j + 0] *= fac;
                            row[3 * j + 1] *= fac;
                            row[3 * j + 2] *= fac;
                        }
                    }
                }
            }

            /* 5. Store diagonal leaf block and optional fine L1 block */
            if (bt == bs && diag_out != NULL) {
                memcpy(
                    diag_out + (size_t)diag_offsets[bt],
                    mat,
                    need_m * sizeof(double)
                );
            }
            if (store_fine_l1 && fine_l1_out != NULL) {
                memcpy(
                    fine_l1_out + (size_t)fine_l1_offsets[kp],
                    mat,
                    need_m * sizeof(double)
                );
            }

            /* 6. Galerkin projection: out[kp, :rt, :rs] = Qt^T @ mat @ Qs */
            const double *qt = q_flat + (size_t)q_offsets[bt];
            const double *qs = q_flat + (size_t)q_offsets[bs];
            double *out_b = list1_out + (size_t)kp * rp_sq;
            memset(out_b, 0, rp_sq * sizeof(double));
            int64_t rt_sc = rt / 3;
            int64_t rs_sc = rs / 3;
            /* Exploit Q = Q_scalar kron I_3 (interleaved mode-major) */
            for (int64_t r = 0; r < nt3; ++r) {
                const double *mrow = mat + (size_t)r * (size_t)ns3;
                double *trow = tmp + (size_t)r * (size_t)rs;
                memset(trow, 0, (size_t)rs * sizeof(double));
                for (int64_t j = 0; j < ns; ++j) {
                    double m0 = mrow[3 * j + 0];
                    double m1 = mrow[3 * j + 1];
                    double m2 = mrow[3 * j + 2];
                    const double *qrow = qs + (size_t)j * (size_t)rs_sc;
                    for (int64_t ms = 0; ms < rs_sc; ++ms) {
                        double qv = qrow[ms];
                        trow[3 * ms + 0] += m0 * qv;
                        trow[3 * ms + 1] += m1 * qv;
                        trow[3 * ms + 2] += m2 * qv;
                    }
                }
            }
            for (int64_t i = 0; i < nt; ++i) {
                const double *qtrow = qt + (size_t)i * (size_t)rt_sc;
                const double *t0 = tmp + (size_t)(3 * i + 0) * (size_t)rs;
                const double *t1 = tmp + (size_t)(3 * i + 1) * (size_t)rs;
                const double *t2 = tmp + (size_t)(3 * i + 2) * (size_t)rs;
                for (int64_t mt = 0; mt < rt_sc; ++mt) {
                    double qv = qtrow[mt];
                    double *or0 = out_b + (size_t)(3 * mt + 0) * (size_t)r_pad;
                    double *or1 = out_b + (size_t)(3 * mt + 1) * (size_t)r_pad;
                    double *or2 = out_b + (size_t)(3 * mt + 2) * (size_t)r_pad;
                    for (int64_t c = 0; c < rs; ++c) {
                        or0[c] += qv * t0[c];
                        or1[c] += qv * t1[c];
                        or2[c] += qv * t2[c];
                    }
                }
            }
        }
        free(mat);
        free(tmp);
    }
    return err;
}

static void eval_1d_ortho_legendre(double x, int deg, double *out) {
    out[0] = 1.0;
    if (deg >= 1) {
        out[1] = x;
    }
    for (int k = 2; k <= deg; ++k) {
        double c1 = (double)(2 * k - 1) * x * out[k - 1];
        double c2 = (double)(k - 1) * out[k - 2];
        out[k] = (c1 - c2) / (double)k;
    }
    for (int k = 0; k <= deg; ++k) {
        out[k] *= sqrt(0.5 * (double)(2 * k + 1));
    }
}

static int factor_piv_and_solve_t(
    int64_t m,
    int64_t n_pts,
    int64_t rank,
    const double *a0_cm,
    const int64_t *piv,
    double *work_cm,
    double *t_rm,
    double *out_min_d,
    double *out_max_d,
    double *out_log_det
) {
    /* Copy A0[:, piv[:n_pts]] into column-major work_cm (m x n_pts) */
    for (int64_t j = 0; j < n_pts; ++j) {
        memcpy(
            work_cm + (size_t)j * (size_t)m,
            a0_cm + (size_t)piv[j] * (size_t)m,
            (size_t)m * sizeof(double)
        );
    }
    /* Apply rank Householder reflections to all columns */
    for (int64_t k = 0; k < rank; ++k) {
        double *ck = work_cm + (size_t)k * (size_t)m;
        double n2 = 0.0;
        for (int64_t i = k; i < m; ++i) {
            n2 += ck[i] * ck[i];
        }
        double nrm = sqrt(n2);
        if (nrm <= 1e-300) {
            *out_min_d = 0.0;
            *out_max_d = 0.0;
            *out_log_det = -1e300;
            return 1;
        }
        double alpha = (ck[k] >= 0.0) ? -nrm : nrm;
        double v0 = ck[k] - alpha;
        ck[k] = alpha;
        double inv_v0 = 1.0 / v0;
        double vn2 = 1.0;
        for (int64_t i = k + 1; i < m; ++i) {
            ck[i] *= inv_v0;
            vn2 += ck[i] * ck[i];
        }
        double beta = 2.0 / vn2;
        for (int64_t j = k + 1; j < n_pts; ++j) {
            double *cj = work_cm + (size_t)j * (size_t)m;
            double dot = cj[k];
            for (int64_t i = k + 1; i < m; ++i) {
                dot += ck[i] * cj[i];
            }
            double s = beta * dot;
            cj[k] -= s;
            for (int64_t i = k + 1; i < m; ++i) {
                cj[i] -= s * ck[i];
            }
        }
    }
    double min_d = 1e300;
    double max_d = 0.0;
    double ldet = 0.0;
    for (int64_t k = 0; k < rank; ++k) {
        double d = fabs(work_cm[(size_t)k * (size_t)m + (size_t)k]);
        if (d < min_d) min_d = d;
        if (d > max_d) max_d = d;
        ldet += log(d > 1e-300 ? d : 1e-300);
    }
    *out_min_d = min_d;
    *out_max_d = max_d;
    *out_log_det = ldet;
    if (min_d <= 1e-13 * (max_d > 1e-30 ? max_d : 1e-30)) {
        return 1;
    }
    /* Back-substitute R11 * T = R12 into row-major t_rm (rank x n_rem) */
    int64_t n_rem = n_pts - rank;
    for (int64_t j = 0; j < n_rem; ++j) {
        const double *r12_col = work_cm + (size_t)(rank + j) * (size_t)m;
        for (int64_t i = rank - 1; i >= 0; --i) {
            double acc = r12_col[i];
            for (int64_t k = i + 1; k < rank; ++k) {
                acc -= work_cm[(size_t)k * (size_t)m + (size_t)i]
                     * t_rm[(size_t)k * (size_t)n_rem + (size_t)j];
            }
            double diag = work_cm[(size_t)i * (size_t)m + (size_t)i];
            if (fabs(diag) <= 1e-300) return 1;
            t_rm[(size_t)i * (size_t)n_rem + (size_t)j] = acc / diag;
        }
    }
    return 0;
}

void mg_batched_bounded_skel_id_f64(
    int n_boxes,
    int dim,
    int s_deg,
    int n_poly,
    const int32_t *multi_idx,
    const int64_t *pts_starts,
    const int64_t *pts_ends,
    const double *pts_xyz,
    double tol,
    double max_entry,
    int max_rank,
    int s_pad_cap,
    int64_t *out_ranks,
    int64_t *out_skel_idx,
    const int64_t *interp_offsets,
    double *out_interp,
    double *out_max_entry,
    int n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    double f_bound = (max_entry > 1.05) ? max_entry : 1.05;
    double global_max_e = 0.0;

    #pragma omp parallel
    {
        size_t a_cap = 0;
        size_t w_cap = 0;
        size_t p_cap = 0;
        double *a0 = NULL;
        double *work = NULL;
        double *t_mat = NULL;
        double *t_cand = NULL;
        double *cn2 = NULL;
        double *cn2_orig = NULL;
        int64_t *piv = NULL;
        int64_t *piv_init = NULL;
        int64_t *cand_piv = NULL;
        double leg_buf[3][24];
        double local_max_e = 0.0;

        #pragma omp for schedule(dynamic, 4)
        for (int b = 0; b < n_boxes; ++b) {
            int64_t p0 = pts_starts[b];
            int64_t p1 = pts_ends[b];
            int64_t n_pts = p1 - p0;
            int64_t *sk_out = out_skel_idx + (size_t)b * (size_t)s_pad_cap;
            double *ip_out = out_interp + (size_t)interp_offsets[b];
            if (n_pts <= 0) {
                out_ranks[b] = 0;
                continue;
            }
            if (n_pts == 1 || n_poly <= 0) {
                out_ranks[b] = 1;
                sk_out[0] = 0;
                for (int64_t i = 0; i < n_pts; ++i) {
                    ip_out[i] = 1.0;
                }
                if (1.0 > local_max_e) local_max_e = 1.0;
                continue;
            }
            int64_t m = (int64_t)n_poly;
            size_t mn = (size_t)m * (size_t)n_pts;
            if (mn > a_cap) {
                double *na0 = (double *)realloc(a0, mn * sizeof(double));
                double *nw = (double *)realloc(work, mn * sizeof(double));
                if (!na0 || !nw) {
                    if (na0) a0 = na0;
                    if (nw) work = nw;
                    out_ranks[b] = 0;
                    continue;
                }
                a0 = na0;
                work = nw;
                a_cap = mn;
            }
            if (mn > w_cap) {
                double *nt1 = (double *)realloc(t_mat, mn * sizeof(double));
                double *nt2 = (double *)realloc(t_cand, mn * sizeof(double));
                if (!nt1 || !nt2) {
                    if (nt1) t_mat = nt1;
                    if (nt2) t_cand = nt2;
                    out_ranks[b] = 0;
                    continue;
                }
                t_mat = nt1;
                t_cand = nt2;
                w_cap = mn;
            }
            if ((size_t)n_pts > p_cap) {
                size_t pd = (size_t)n_pts * sizeof(double);
                size_t pi = (size_t)n_pts * sizeof(int64_t);
                double *nc1 = (double *)realloc(cn2, pd);
                double *nc2 = (double *)realloc(cn2_orig, pd);
                int64_t *np1 = (int64_t *)realloc(piv, pi);
                int64_t *np2 = (int64_t *)realloc(piv_init, pi);
                int64_t *np3 = (int64_t *)realloc(cand_piv, pi);
                if (!nc1 || !nc2 || !np1 || !np2 || !np3) {
                    if (nc1) cn2 = nc1;
                    if (nc2) cn2_orig = nc2;
                    if (np1) piv = np1;
                    if (np2) piv_init = np2;
                    if (np3) cand_piv = np3;
                    out_ranks[b] = 0;
                    continue;
                }
                cn2 = nc1;
                cn2_orig = nc2;
                piv = np1;
                piv_init = np2;
                cand_piv = np3;
                p_cap = (size_t)n_pts;
            }

            /* 1. Isotropic tight-bbox scaling */
            const double *xb = pts_xyz + (size_t)p0 * (size_t)dim;
            double pmin[3] = {
                xb[0], (dim > 1) ? xb[1] : 0.0, (dim > 2) ? xb[2] : 0.0
            };
            double pmax[3] = {pmin[0], pmin[1], pmin[2]};
            for (int64_t i = 1; i < n_pts; ++i) {
                for (int a = 0; a < dim; ++a) {
                    double v = xb[(size_t)i * (size_t)dim + (size_t)a];
                    if (v < pmin[a]) pmin[a] = v;
                    if (v > pmax[a]) pmax[a] = v;
                }
            }
            double ctr[3] = {0.0, 0.0, 0.0};
            double half_iso = 1e-12;
            for (int a = 0; a < dim; ++a) {
                ctr[a] = 0.5 * (pmin[a] + pmax[a]);
                double h = 0.5 * (pmax[a] - pmin[a]);
                if (h > half_iso) half_iso = h;
            }
            double inv_h = 1.0 / half_iso;

            /* 2. Build column-major A0 = V^T (m x n_pts) */
            for (int64_t j = 0; j < n_pts; ++j) {
                const double *xj = xb + (size_t)j * (size_t)dim;
                for (int a = 0; a < dim; ++a) {
                    double xi = (xj[a] - ctr[a]) * inv_h;
                    eval_1d_ortho_legendre(xi, s_deg, leg_buf[a]);
                }
                double *col = a0 + (size_t)j * (size_t)m;
                double s2 = 0.0;
                if (dim == 2) {
                    for (int64_t c = 0; c < m; ++c) {
                        double val = leg_buf[0][multi_idx[2 * c + 0]]
                                   * leg_buf[1][multi_idx[2 * c + 1]];
                        col[c] = val;
                        s2 += val * val;
                    }
                } else {
                    for (int64_t c = 0; c < m; ++c) {
                        double val = leg_buf[0][multi_idx[3 * c + 0]]
                                   * leg_buf[1][multi_idx[3 * c + 1]]
                                   * leg_buf[2][multi_idx[3 * c + 2]];
                        col[c] = val;
                        s2 += val * val;
                    }
                }
                cn2[j] = s2;
                cn2_orig[j] = s2;
                piv[j] = j;
            }

            /* 3. Column-pivoted Householder QR on work = copy(a0) */
            memcpy(work, a0, mn * sizeof(double));
            int64_t k_max = (m < n_pts) ? m : n_pts;
            int64_t k_done = 0;
            for (int64_t k = 0; k < k_max; ++k) {
                int64_t best_j = k;
                double best_n2 = cn2[k];
                for (int64_t j = k + 1; j < n_pts; ++j) {
                    if (cn2[j] > best_n2) {
                        best_n2 = cn2[j];
                        best_j = j;
                    }
                }
                if (best_j != k) {
                    double *c1 = work + (size_t)k * (size_t)m;
                    double *c2 = work + (size_t)best_j * (size_t)m;
                    for (int64_t i = 0; i < m; ++i) {
                        double t = c1[i]; c1[i] = c2[i]; c2[i] = t;
                    }
                    int64_t tp = piv[k]; piv[k] = piv[best_j]; piv[best_j] = tp;
                    double tc = cn2[k]; cn2[k] = cn2[best_j]; cn2[best_j] = tc;
                    double to = cn2_orig[k];
                    cn2_orig[k] = cn2_orig[best_j];
                    cn2_orig[best_j] = to;
                }
                double *ck = work + (size_t)k * (size_t)m;
                double n2 = 0.0;
                for (int64_t i = k; i < m; ++i) {
                    n2 += ck[i] * ck[i];
                }
                double nrm = sqrt(n2);
                if (nrm <= 1e-300) {
                    break;
                }
                double alpha = (ck[k] >= 0.0) ? -nrm : nrm;
                double v0 = ck[k] - alpha;
                ck[k] = alpha;
                double inv_v0 = 1.0 / v0;
                double vn2 = 1.0;
                for (int64_t i = k + 1; i < m; ++i) {
                    ck[i] *= inv_v0;
                    vn2 += ck[i] * ck[i];
                }
                double beta = 2.0 / vn2;
                for (int64_t j = k + 1; j < n_pts; ++j) {
                    double *cj = work + (size_t)j * (size_t)m;
                    double dot = cj[k];
                    for (int64_t i = k + 1; i < m; ++i) {
                        dot += ck[i] * cj[i];
                    }
                    double s = beta * dot;
                    cj[k] -= s;
                    for (int64_t i = k + 1; i < m; ++i) {
                        cj[i] -= s * ck[i];
                    }
                    double rem = cn2[j] - cj[k] * cj[k];
                    if (rem <= 1e-6 * cn2_orig[j]) {
                        double exact = 0.0;
                        for (int64_t i = k + 1; i < m; ++i) {
                            exact += cj[i] * cj[i];
                        }
                        cn2[j] = exact;
                    } else {
                        cn2[j] = rem;
                    }
                }
                k_done = k + 1;
            }

            double r00 = (k_done > 0) ? fabs(work[0]) : 0.0;
            if (r00 <= 0.0) {
                out_ranks[b] = 1;
                sk_out[0] = 0;
                for (int64_t i = 0; i < n_pts; ++i) {
                    ip_out[i] = 1.0;
                }
                if (1.0 > local_max_e) local_max_e = 1.0;
                continue;
            }
            int64_t rank = 0;
            for (int64_t i = 0; i < k_done; ++i) {
                if (fabs(work[(size_t)i * (size_t)m + (size_t)i]) > tol * r00) {
                    ++rank;
                }
            }
            if (rank < 1) rank = 1;
            if (max_rank > 0 && rank > (int64_t)max_rank) rank = (int64_t)max_rank;
            if (rank > (int64_t)s_pad_cap) rank = (int64_t)s_pad_cap;
            if (rank > n_pts) rank = n_pts;
            if (rank > m) rank = m;

            if (rank >= n_pts) {
                out_ranks[b] = n_pts;
                memset(ip_out, 0, (size_t)n_pts * (size_t)n_pts * sizeof(double));
                for (int64_t i = 0; i < n_pts; ++i) {
                    sk_out[i] = i;
                    ip_out[(size_t)i * (size_t)n_pts + (size_t)i] = 1.0;
                }
                if (1.0 > local_max_e) local_max_e = 1.0;
                continue;
            }

            memcpy(piv_init, piv, (size_t)n_pts * sizeof(int64_t));

            /* Fast path: solve R11 * T = R12 directly from initial QRCP */
            int64_t n_rem = n_pts - rank;
            double max_t = 0.0;
            int need_rrqr = 0;
            double min_d0 = 1e300;
            double max_d0 = 0.0;
            double log_det_cur = 0.0;
            for (int64_t i = 0; i < rank; ++i) {
                double d = fabs(work[(size_t)i * (size_t)m + (size_t)i]);
                if (d < min_d0) min_d0 = d;
                if (d > max_d0) max_d0 = d;
                log_det_cur += log(d > 1e-300 ? d : 1e-300);
            }
            if (min_d0 <= 1e-13 * (max_d0 > 1e-30 ? max_d0 : 1e-30)) {
                need_rrqr = 1;
            } else {
                for (int64_t j = 0; j < n_rem; ++j) {
                    const double *r12_col = work + (size_t)(rank + j) * (size_t)m;
                    for (int64_t i = rank - 1; i >= 0; --i) {
                        double acc = r12_col[i];
                        for (int64_t k = i + 1; k < rank; ++k) {
                            acc -= work[(size_t)k * (size_t)m + (size_t)i]
                                 * t_mat[(size_t)k * (size_t)n_rem + (size_t)j];
                        }
                        double val = acc / work[(size_t)i * (size_t)m + (size_t)i];
                        t_mat[(size_t)i * (size_t)n_rem + (size_t)j] = val;
                        double av = fabs(val);
                        if (av > max_t) max_t = av;
                    }
                }
                if (max_t > f_bound) {
                    need_rrqr = 1;
                }
            }

            if (need_rrqr) {
                int first_iter = 1;
                while (rank >= 1) {
                    if (rank >= n_pts) {
                        break;
                    }
                    n_rem = n_pts - rank;
                    if (!first_iter) {
                        memcpy(piv, piv_init, (size_t)n_pts * sizeof(int64_t));
                        double md = 0.0, xd = 0.0;
                        int rc_f = factor_piv_and_solve_t(
                            m, n_pts, rank, a0, piv, work, t_mat,
                            &md, &xd, &log_det_cur
                        );
                        if (rc_f != 0) {
                            --rank;
                            continue;
                        }
                        max_t = 0.0;
                        for (int64_t idx = 0; idx < rank * n_rem; ++idx) {
                            double av = fabs(t_mat[idx]);
                            if (av > max_t) max_t = av;
                        }
                        if (max_t <= f_bound) {
                            break;
                        }
                    } else if (min_d0 <= 1e-13 * (max_d0 > 1e-30 ? max_d0 : 1e-30)) {
                        first_iter = 0;
                        --rank;
                        continue;
                    }
                    first_iter = 0;

                    int swapped_ok = 0;
                    int64_t max_swaps = (4 * rank > 8) ? (4 * rank) : 8;
                    for (int64_t sw = 0; sw < max_swaps; ++sw) {
                        int64_t best_i = 0, best_j = 0;
                        double cur_max = 0.0;
                        for (int64_t i = 0; i < rank; ++i) {
                            const double *tr = t_mat + (size_t)i * (size_t)n_rem;
                            for (int64_t j = 0; j < n_rem; ++j) {
                                double av = fabs(tr[j]);
                                if (av > cur_max) {
                                    cur_max = av;
                                    best_i = i;
                                    best_j = j;
                                }
                            }
                        }
                        if (cur_max <= f_bound) {
                            swapped_ok = 1;
                            max_t = cur_max;
                            break;
                        }
                        memcpy(cand_piv, piv, (size_t)n_pts * sizeof(int64_t));
                        int64_t tmp_p = cand_piv[best_i];
                        cand_piv[best_i] = cand_piv[rank + best_j];
                        cand_piv[rank + best_j] = tmp_p;

                        double md_n = 0.0, xd_n = 0.0, ldet_n = 0.0;
                        int rc_c = factor_piv_and_solve_t(
                            m, n_pts, rank, a0, cand_piv, work, t_cand,
                            &md_n, &xd_n, &ldet_n
                        );
                        if (rc_c != 0 || ldet_n <= log_det_cur + 1e-10) {
                            break;
                        }
                        memcpy(piv, cand_piv, (size_t)n_pts * sizeof(int64_t));
                        size_t t_nb = (size_t)rank * (size_t)n_rem;
                        memcpy(t_mat, t_cand, t_nb * sizeof(double));
                        log_det_cur = ldet_n;
                        cur_max = 0.0;
                        for (int64_t idx = 0; idx < rank * n_rem; ++idx) {
                            double av = fabs(t_mat[idx]);
                            if (av > cur_max) cur_max = av;
                        }
                        max_t = cur_max;
                        if (cur_max <= f_bound) {
                            swapped_ok = 1;
                            break;
                        }
                    }
                    if (swapped_ok || max_t <= f_bound) {
                        break;
                    }
                    --rank;
                }
            }

            if (rank < 1) rank = 1;
            out_ranks[b] = rank;
            if (rank >= n_pts) {
                memset(ip_out, 0, (size_t)n_pts * (size_t)n_pts * sizeof(double));
                for (int64_t i = 0; i < n_pts; ++i) {
                    sk_out[i] = i;
                    ip_out[(size_t)i * (size_t)n_pts + (size_t)i] = 1.0;
                }
                if (1.0 > local_max_e) local_max_e = 1.0;
            } else {
                memset(ip_out, 0, (size_t)n_pts * (size_t)rank * sizeof(double));
                for (int64_t i = 0; i < rank; ++i) {
                    sk_out[i] = piv[i];
                    ip_out[(size_t)piv[i] * (size_t)rank + (size_t)i] = 1.0;
                }
                n_rem = n_pts - rank;
                double box_max = 1.0;
                for (int64_t j = 0; j < n_rem; ++j) {
                    double *dst_r = ip_out + (size_t)piv[rank + j] * (size_t)rank;
                    for (int64_t i = 0; i < rank; ++i) {
                        double val = t_mat[(size_t)i * (size_t)n_rem + (size_t)j];
                        dst_r[i] = val;
                        double av = fabs(val);
                        if (av > box_max) box_max = av;
                    }
                }
                if (box_max > local_max_e) local_max_e = box_max;
            }
        }
        #pragma omp critical
        {
            if (local_max_e > global_max_e) {
                global_max_e = local_max_e;
            }
        }
        free(a0);
        free(work);
        free(t_mat);
        free(t_cand);
        free(cn2);
        free(cn2_orig);
        free(piv);
        free(piv_init);
        free(cand_piv);
    }
    if (out_max_entry != NULL) {
        *out_max_entry = global_max_e;
    }
}

void mg_eval_list2_scalar_f64(
    int dim,
    int family_code,
    double param,
    const double *a_inv,
    double aniso_pref,
    double beta,
    double gamma,
    int use_hyper,
    int r1_n_comp,
    double r1_alpha,
    int n_pairs,
    int r_pad,
    int s_pad,
    const int64_t *tgt_idx,
    const int64_t *src_idx,
    const int64_t *rev_pair_idx,
    const double *skel_coords,
    const double *mono_tgt,
    const double *mono_src,
    const double *dip_src,
    const double *curl_m,
    const double *r1_vecs,
    double *out_blocks,
    int n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    double inv_4pi = 1.0 / (4.0 * M_PI);
    double inv_2pi = 1.0 / (2.0 * M_PI);
    size_t rp_sq = (size_t)r_pad * (size_t)r_pad;
    size_t sp_sq = (size_t)s_pad * (size_t)s_pad;
    size_t rs_sz = (size_t)r_pad * (size_t)s_pad;
    int use_sl = (gamma != 0.0);
    int use_dl = (beta != 0.0);

    #pragma omp parallel
    {
        double *k_sl = (use_sl || use_hyper)
            ? (double *)malloc(sp_sq * sizeof(double))
            : NULL;
        double *k_dl = use_dl
            ? (double *)malloc((size_t)dim * sp_sq * sizeof(double))
            : NULL;
        double *tmp = (double *)malloc(rs_sz * sizeof(double));

        #pragma omp for schedule(dynamic, 16)
        for (int kp = 0; kp < n_pairs; ++kp) {
            int64_t bt = tgt_idx[kp];
            int64_t bs = src_idx[kp];
            int64_t rev_kp = (rev_pair_idx != NULL) ? rev_pair_idx[kp] : -1;
            if (rev_kp >= 0 && bt > bs) {
                continue;
            }
            double *out_b = out_blocks + (size_t)kp * rp_sq;
            memset(out_b, 0, rp_sq * sizeof(double));

            size_t sk_str = (size_t)s_pad * (size_t)dim;
            const double *xt = skel_coords + (size_t)bt * sk_str;
            const double *ys = skel_coords + (size_t)bs * sk_str;

            if (use_sl || use_hyper || use_dl) {
                for (int is = 0; is < s_pad; ++is) {
                    const double *xi = xt + (size_t)is * (size_t)dim;
                    for (int js = 0; js < s_pad; ++js) {
                        const double *yj = ys + (size_t)js * (size_t)dim;
                        double dx = xi[0] - yj[0];
                        double dy = xi[1] - yj[1];
                        double dz = (dim == 3) ? (xi[2] - yj[2]) : 0.0;
                        double r2 = dx * dx + dy * dy + dz * dz;
                        double sl_v = 0.0;
                        double dl_f = 0.0;
                        if (r2 > 1e-28) {
                            if (dim == 3) {
                                if (family_code == 3) {
                                    double qx = a_inv[0] * dx + a_inv[1] * dy
                                              + a_inv[2] * dz;
                                    double qy = a_inv[3] * dx + a_inv[4] * dy
                                              + a_inv[5] * dz;
                                    double qz = a_inv[6] * dx + a_inv[7] * dy
                                              + a_inv[8] * dz;
                                    double q = dx * qx + dy * qy + dz * qz;
                                    if (q > 1e-28) {
                                        double inv_sq = 1.0 / sqrt(q);
                                        sl_v = aniso_pref * inv_sq;
                                        dl_f = aniso_pref * inv_sq / q;
                                    }
                                } else {
                                    double r = sqrt(r2);
                                    double base = inv_4pi / r;
                                    if (family_code == 0) {
                                        sl_v = base;
                                        dl_f = base / r2;
                                    } else if (family_code == 1) {
                                        double kr = param * r;
                                        double e = exp(-kr);
                                        sl_v = base * e;
                                        dl_f = (base / r2) * (1.0 + kr) * e;
                                    }
                                }
                            } else {
                                /* dim == 2, laplace */
                                double r = sqrt(r2);
                                sl_v = -log(r) * inv_2pi;
                                dl_f = inv_2pi / r2;
                            }
                        }
                        if (k_sl != NULL) {
                            k_sl[(size_t)is * (size_t)s_pad + (size_t)js] = sl_v;
                        }
                        if (k_dl != NULL) {
                            size_t off_ij = (size_t)is * (size_t)s_pad + (size_t)js;
                            k_dl[0 * sp_sq + off_ij] = dx * dl_f;
                            k_dl[1 * sp_sq + off_ij] = dy * dl_f;
                            if (dim == 3) {
                                k_dl[2 * sp_sq + off_ij] = dz * dl_f;
                            }
                        }
                    }
                }
            }

            if (use_sl && k_sl != NULL) {
                const double *mt = mono_tgt + (size_t)bt * rs_sz;
                const double *ms = mono_src + (size_t)bs * rs_sz;
                for (int r = 0; r < r_pad; ++r) {
                    const double *mtr = mt + (size_t)r * (size_t)s_pad;
                    double *tr = tmp + (size_t)r * (size_t)s_pad;
                    for (int js = 0; js < s_pad; ++js) tr[js] = 0.0;
                    for (int is = 0; is < s_pad; ++is) {
                        double mv = mtr[is];
                        if (mv == 0.0) continue;
                        const double *kr = k_sl + (size_t)is * (size_t)s_pad;
                        for (int js = 0; js < s_pad; ++js) {
                            tr[js] += mv * kr[js];
                        }
                    }
                    double *orow = out_b + (size_t)r * (size_t)r_pad;
                    for (int c = 0; c < r_pad; ++c) {
                        const double *msr = ms + (size_t)c * (size_t)s_pad;
                        double acc = 0.0;
                        for (int js = 0; js < s_pad; ++js) {
                            acc += tr[js] * msr[js];
                        }
                        orow[c] += gamma * acc;
                    }
                }
            }

            if (use_hyper && k_sl != NULL && curl_m != NULL) {
                for (int a = 0; a < dim; ++a) {
                    size_t ot = ((size_t)bt * (size_t)dim + (size_t)a) * rs_sz;
                    size_t os = ((size_t)bs * (size_t)dim + (size_t)a) * rs_sz;
                    const double *cmt = curl_m + ot;
                    const double *cms = curl_m + os;
                    for (int r = 0; r < r_pad; ++r) {
                        const double *mtr = cmt + (size_t)r * (size_t)s_pad;
                        double *tr = tmp + (size_t)r * (size_t)s_pad;
                        for (int js = 0; js < s_pad; ++js) tr[js] = 0.0;
                        for (int is = 0; is < s_pad; ++is) {
                            double mv = mtr[is];
                            if (mv == 0.0) continue;
                            const double *kr = k_sl + (size_t)is * (size_t)s_pad;
                            for (int js = 0; js < s_pad; ++js) {
                                tr[js] += mv * kr[js];
                            }
                        }
                        double *orow = out_b + (size_t)r * (size_t)r_pad;
                        for (int c = 0; c < r_pad; ++c) {
                            const double *msr = cms + (size_t)c * (size_t)s_pad;
                            double acc = 0.0;
                            for (int js = 0; js < s_pad; ++js) {
                                acc += tr[js] * msr[js];
                            }
                            orow[c] += acc;
                        }
                    }
                }
            }

            if (use_dl && k_dl != NULL && dip_src != NULL) {
                const double *mt = mono_tgt + (size_t)bt * rs_sz;
                for (int a = 0; a < dim; ++a) {
                    const double *ka = k_dl + (size_t)a * sp_sq;
                    size_t ods = ((size_t)bs * (size_t)dim + (size_t)a) * rs_sz;
                    const double *ds = dip_src + ods;
                    for (int r = 0; r < r_pad; ++r) {
                        const double *mtr = mt + (size_t)r * (size_t)s_pad;
                        double *tr = tmp + (size_t)r * (size_t)s_pad;
                        for (int js = 0; js < s_pad; ++js) tr[js] = 0.0;
                        for (int is = 0; is < s_pad; ++is) {
                            double mv = mtr[is];
                            if (mv == 0.0) continue;
                            const double *kr = ka + (size_t)is * (size_t)s_pad;
                            for (int js = 0; js < s_pad; ++js) {
                                tr[js] += mv * kr[js];
                            }
                        }
                        double *orow = out_b + (size_t)r * (size_t)r_pad;
                        for (int c = 0; c < r_pad; ++c) {
                            const double *dsr = ds + (size_t)c * (size_t)s_pad;
                            double acc = 0.0;
                            for (int js = 0; js < s_pad; ++js) {
                                acc += tr[js] * dsr[js];
                            }
                            orow[c] += beta * acc;
                        }
                    }
                }
            }

            if (r1_n_comp > 0 && r1_alpha != 0.0 && r1_vecs != NULL) {
                size_t r1_str = (size_t)r1_n_comp * (size_t)r_pad;
                const double *vt = r1_vecs + (size_t)bt * r1_str;
                const double *vs = r1_vecs + (size_t)bs * r1_str;
                for (int k = 0; k < r1_n_comp; ++k) {
                    const double *vtk = vt + (size_t)k * (size_t)r_pad;
                    const double *vsk = vs + (size_t)k * (size_t)r_pad;
                    for (int r = 0; r < r_pad; ++r) {
                        double vtr = r1_alpha * vtk[r];
                        double *orow = out_b + (size_t)r * (size_t)r_pad;
                        for (int c = 0; c < r_pad; ++c) {
                            orow[c] += vtr * vsk[c];
                        }
                    }
                }
            }

            if (rev_kp >= 0 && bt < bs) {
                double *out_rev = out_blocks + (size_t)rev_kp * rp_sq;
                for (int r = 0; r < r_pad; ++r) {
                    const double *orow = out_b + (size_t)r * (size_t)r_pad;
                    for (int c = 0; c < r_pad; ++c) {
                        out_rev[(size_t)c * (size_t)r_pad + (size_t)r] = orow[c];
                    }
                }
            }
        }
        free(k_sl);
        free(k_dl);
        free(tmp);
    }
}

void mg_eval_list2_vec_f64(
    int vec_family,
    double mu,
    double nu,
    double beta,
    double gamma,
    int use_vec_m,
    int r1_n_comp,
    double r1_alpha,
    int n_pairs,
    int r_vec,
    int r_sc,
    int s_pad,
    const int64_t *tgt_idx,
    const int64_t *src_idx,
    const double *skel_coords,
    const double *mono_sc_tgt,
    const double *mono_sc_src,
    const double *dip_sc_src,
    const double *vec_mono_tgt,
    const double *vec_mono_src,
    const double *r1_vecs,
    double *out_blocks,
    int n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    size_t rv_sq = (size_t)r_vec * (size_t)r_vec;
    size_t rs_sc = (size_t)r_sc * (size_t)s_pad;
    size_t rs_vec = (size_t)r_vec * (size_t)s_pad;
    size_t sp_sq = (size_t)s_pad * (size_t)s_pad;
    int use_sl = (gamma != 0.0);
    int use_dl = (beta != 0.0);

    double c_sl_stokes = gamma / (8.0 * M_PI * mu);
    double om = 1.0 - nu;
    double om2 = 1.0 - 2.0 * nu;
    double c_sl_nav = gamma / (16.0 * M_PI * mu * om);
    double kap_nav = 3.0 - 4.0 * nu;
    double c_dl_stokes = beta * (3.0 / (4.0 * M_PI));
    double c_dl_nav = beta / (8.0 * M_PI * om);

    #pragma omp parallel
    {
        size_t s_rv = (size_t)s_pad * (size_t)r_vec;
        size_t g_dl_sz = 9 * (size_t)s_pad * (size_t)r_sc;
        double *k_sl = use_sl
            ? (double *)malloc(sp_sq * 9 * sizeof(double))
            : NULL;
        double *tmp_vec = (use_sl && use_vec_m)
            ? (double *)malloc(s_rv * sizeof(double))
            : NULL;
        double *tmp_sc = (use_sl && !use_vec_m)
            ? (double *)malloc(rs_sc * sizeof(double))
            : NULL;
        double *g_dl = use_dl
            ? (double *)malloc(g_dl_sz * sizeof(double))
            : NULL;

        #pragma omp for schedule(dynamic, 8)
        for (int kp = 0; kp < n_pairs; ++kp) {
            int64_t bt = tgt_idx[kp];
            int64_t bs = src_idx[kp];
            double *out_b = out_blocks + (size_t)kp * rv_sq;
            memset(out_b, 0, rv_sq * sizeof(double));
            const double *xt = skel_coords + (size_t)bt * (size_t)s_pad * 3;
            const double *ys = skel_coords + (size_t)bs * (size_t)s_pad * 3;

            if (use_sl && k_sl != NULL) {
                for (int is = 0; is < s_pad; ++is) {
                    double ax = xt[3 * is + 0];
                    double ay = xt[3 * is + 1];
                    double az = xt[3 * is + 2];
                    for (int js = 0; js < s_pad; ++js) {
                        double dx = ax - ys[3 * js + 0];
                        double dy = ay - ys[3 * js + 1];
                        double dz = az - ys[3 * js + 2];
                        size_t off_k = ((size_t)is * (size_t)s_pad + (size_t)js) * 9;
                        double *k9 = k_sl + off_k;
                        double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 <= 1e-28) {
                            for (int q = 0; q < 9; ++q) k9[q] = 0.0;
                            continue;
                        }
                        double ir = 1.0 / sqrt(r2);
                        double ir3 = ir / r2;
                        double rv[3] = {dx, dy, dz};
                        if (vec_family == 0) {
                            for (int ci = 0; ci < 3; ++ci) {
                                for (int cj = 0; cj < 3; ++cj) {
                                    double v = rv[ci] * rv[cj] * ir3;
                                    if (ci == cj) v += ir;
                                    k9[3 * ci + cj] = c_sl_stokes * v;
                                }
                            }
                        } else {
                            for (int ci = 0; ci < 3; ++ci) {
                                for (int cj = 0; cj < 3; ++cj) {
                                    double v = rv[ci] * rv[cj] * ir3;
                                    if (ci == cj) v += kap_nav * ir;
                                    k9[3 * ci + cj] = c_sl_nav * v;
                                }
                            }
                        }
                    }
                }
                if (use_vec_m && tmp_vec != NULL) {
                    const double *vmt = vec_mono_tgt + (size_t)bt * 3 * rs_vec;
                    const double *vms = vec_mono_src + (size_t)bs * 3 * rs_vec;
                    for (int ci = 0; ci < 3; ++ci) {
                        memset(tmp_vec, 0, s_rv * sizeof(double));
                        for (int is = 0; is < s_pad; ++is) {
                            double *trow = tmp_vec + (size_t)is * (size_t)r_vec;
                            for (int js = 0; js < s_pad; ++js) {
                                size_t ko = (size_t)is * (size_t)s_pad + (size_t)js;
                                const double *k9 = k_sl + ko * 9;
                                double k0 = k9[3 * ci + 0];
                                double k1 = k9[3 * ci + 1];
                                double k2 = k9[3 * ci + 2];
                                const double *s0 = vms + 0 * rs_vec;
                                const double *s1 = vms + 1 * rs_vec;
                                const double *s2 = vms + 2 * rs_vec;
                                for (int c = 0; c < r_vec; ++c) {
                                    size_t co = (size_t)c * (size_t)s_pad
                                              + (size_t)js;
                                    trow[c] += k0 * s0[co] + k1 * s1[co]
                                             + k2 * s2[co];
                                }
                            }
                        }
                        const double *mt_ci = vmt + (size_t)ci * rs_vec;
                        for (int r = 0; r < r_vec; ++r) {
                            const double *mtr = mt_ci + (size_t)r * (size_t)s_pad;
                            double *orow = out_b + (size_t)r * (size_t)r_vec;
                            for (int is = 0; is < s_pad; ++is) {
                                double mv = mtr[is];
                                if (mv == 0.0) continue;
                                const double *trv = tmp_vec
                                    + (size_t)is * (size_t)r_vec;
                                for (int c = 0; c < r_vec; ++c) {
                                    orow[c] += mv * trv[c];
                                }
                            }
                        }
                    }
                } else if (tmp_sc != NULL) {
                    const double *mt = mono_sc_tgt + (size_t)bt * rs_sc;
                    const double *ms = mono_sc_src + (size_t)bs * rs_sc;
                    for (int ci = 0; ci < 3; ++ci) {
                        for (int cj = 0; cj < 3; ++cj) {
                            int kij = 3 * ci + cj;
                            for (int r = 0; r < r_sc; ++r) {
                                const double *mtr = mt + (size_t)r * (size_t)s_pad;
                                double *tr = tmp_sc + (size_t)r * (size_t)s_pad;
                                for (int js = 0; js < s_pad; ++js) tr[js] = 0.0;
                                for (int is = 0; is < s_pad; ++is) {
                                    double mv = mtr[is];
                                    if (mv == 0.0) continue;
                                    size_t kof = (size_t)is * (size_t)s_pad * 9
                                               + (size_t)kij;
                                    const double *krow = k_sl + kof;
                                    for (int js = 0; js < s_pad; ++js) {
                                        tr[js] += mv * krow[(size_t)js * 9];
                                    }
                                }
                                size_t ro = (size_t)(3 * r + ci) * (size_t)r_vec;
                                double *orow = out_b + ro;
                                for (int c = 0; c < r_sc; ++c) {
                                    const double *msr =
                                        ms + (size_t)c * (size_t)s_pad;
                                    double acc = 0.0;
                                    for (int js = 0; js < s_pad; ++js) {
                                        acc += tr[js] * msr[js];
                                    }
                                    orow[3 * c + cj] += acc;
                                }
                            }
                        }
                    }
                }
            }

            if (use_dl && g_dl != NULL && dip_sc_src != NULL) {
                const double *mt = mono_sc_tgt + (size_t)bt * rs_sc;
                const double *ds0 = dip_sc_src + ((size_t)bs * 3 + 0) * rs_sc;
                const double *ds1 = dip_sc_src + ((size_t)bs * 3 + 1) * rs_sc;
                const double *ds2 = dip_sc_src + ((size_t)bs * 3 + 2) * rs_sc;
                size_t g_stride = (size_t)s_pad * (size_t)r_sc;
                memset(g_dl, 0, 9 * g_stride * sizeof(double));
                for (int is = 0; is < s_pad; ++is) {
                    double ax = xt[3 * is + 0];
                    double ay = xt[3 * is + 1];
                    double az = xt[3 * is + 2];
                    for (int js = 0; js < s_pad; ++js) {
                        double dx = ax - ys[3 * js + 0];
                        double dy = ay - ys[3 * js + 1];
                        double dz = az - ys[3 * js + 2];
                        double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 <= 1e-28) continue;
                        double ir = 1.0 / sqrt(r2);
                        double ir3 = ir / r2;
                        double ir5 = ir3 / r2;
                        double rv[3] = {dx, dy, dz};
                        if (vec_family == 0) {
                            double fac5 = c_dl_stokes * ir5;
                            for (int c = 0; c < r_sc; ++c) {
                                size_t co = (size_t)c * (size_t)s_pad + (size_t)js;
                                double ddot = dx * ds0[co] + dy * ds1[co]
                                            + dz * ds2[co];
                                double f = fac5 * ddot;
                                size_t ic = (size_t)is * (size_t)r_sc + (size_t)c;
                                for (int ci = 0; ci < 3; ++ci) {
                                    double f_i = f * rv[ci];
                                    for (int cj = 0; cj < 3; ++cj) {
                                        size_t go = (size_t)(3 * ci + cj)
                                                  * g_stride + ic;
                                        g_dl[go] += f_i * rv[cj];
                                    }
                                }
                            }
                        } else {
                            double f5 = c_dl_nav * 3.0 * ir5;
                            double f3 = c_dl_nav * om2 * ir3;
                            for (int c = 0; c < r_sc; ++c) {
                                size_t co = (size_t)c * (size_t)s_pad + (size_t)js;
                                double d0 = ds0[co];
                                double d1 = ds1[co];
                                double d2 = ds2[co];
                                double dv[3] = {d0, d1, d2};
                                double rdot = dx * d0 + dy * d1 + dz * d2;
                                double c_diag = f3 * rdot;
                                double c_rr = f5 * rdot;
                                size_t ic = (size_t)is * (size_t)r_sc + (size_t)c;
                                for (int ci = 0; ci < 3; ++ci) {
                                    for (int cj = 0; cj < 3; ++cj) {
                                        double asy = dv[ci] * rv[cj]
                                                   - rv[ci] * dv[cj];
                                        double val = c_rr * rv[ci] * rv[cj]
                                                   + f3 * asy;
                                        if (ci == cj) val += c_diag;
                                        size_t go = (size_t)(3 * ci + cj)
                                                  * g_stride + ic;
                                        g_dl[go] += val;
                                    }
                                }
                            }
                        }
                    }
                }
                for (int ci = 0; ci < 3; ++ci) {
                    for (int cj = 0; cj < 3; ++cj) {
                        const double *gij = g_dl + (size_t)(3 * ci + cj) * g_stride;
                        for (int r = 0; r < r_sc; ++r) {
                            const double *mtr = mt + (size_t)r * (size_t)s_pad;
                            size_t ro = (size_t)(3 * r + ci) * (size_t)r_vec;
                            double *orow = out_b + ro;
                            for (int is = 0; is < s_pad; ++is) {
                                double mv = mtr[is];
                                if (mv == 0.0) continue;
                                const double *grow = gij + (size_t)is * (size_t)r_sc;
                                for (int c = 0; c < r_sc; ++c) {
                                    orow[3 * c + cj] += mv * grow[c];
                                }
                            }
                        }
                    }
                }
            }

            if (r1_n_comp > 0 && r1_alpha != 0.0 && r1_vecs != NULL) {
                size_t r1_str = (size_t)r1_n_comp * (size_t)r_vec;
                const double *vt = r1_vecs + (size_t)bt * r1_str;
                const double *vs = r1_vecs + (size_t)bs * r1_str;
                for (int k = 0; k < r1_n_comp; ++k) {
                    const double *vtk = vt + (size_t)k * (size_t)r_vec;
                    const double *vsk = vs + (size_t)k * (size_t)r_vec;
                    for (int r = 0; r < r_vec; ++r) {
                        double vtr = r1_alpha * vtk[r];
                        double *orow = out_b + (size_t)r * (size_t)r_vec;
                        for (int c = 0; c < r_vec; ++c) {
                            orow[c] += vtr * vsk[c];
                        }
                    }
                }
            }
        }
        free(k_sl);
        free(tmp_vec);
        free(tmp_sc);
        free(g_dl);
    }
}

void mg_eval_vec_leaf_pairs_f64(
    int vec_family,
    double mu,
    double nu,
    double beta,
    double gamma,
    int use_weight_scaling,
    int r1_n_comp,
    double r1_alpha,
    int n_pairs,
    const int64_t *pair_tgt,
    const int64_t *pair_src,
    const int64_t *leaf_starts,
    const int64_t *leaf_ends,
    const double *xyz_p,
    const double *nrm_p,
    const double *w_p,
    const double *sw_p,
    const double *isw_p,
    const double *r1_vecs_p,
    int64_t n_fine_dofs,
    const int64_t *out_offsets,
    double *out_flat,
    int n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    #pragma omp parallel for schedule(dynamic, 8)
    for (int kp = 0; kp < n_pairs; ++kp) {
        int64_t bt = pair_tgt[kp];
        int64_t bs = pair_src[kp];
        int64_t s0_t = leaf_starts[bt];
        int64_t s1_t = leaf_ends[bt];
        int64_t s0_s = leaf_starts[bs];
        int64_t s1_s = leaf_ends[bs];
        int64_t nt = s1_t - s0_t;
        int64_t ns = s1_s - s0_s;
        int64_t nt3 = 3 * nt;
        int64_t ns3 = 3 * ns;
        double *mat = out_flat + (size_t)out_offsets[kp];
        for (int64_t i = 0; i < nt; ++i) {
            int64_t gi = s0_t + i;
            double ax = xyz_p[3 * gi + 0];
            double ay = xyz_p[3 * gi + 1];
            double az = xyz_p[3 * gi + 2];
            double swt = use_weight_scaling ? sw_p[gi] : 1.0;
            double *r0 = mat + (size_t)(3 * i + 0) * (size_t)ns3;
            double *r1 = mat + (size_t)(3 * i + 1) * (size_t)ns3;
            double *r2 = mat + (size_t)(3 * i + 2) * (size_t)ns3;
            for (int64_t j = 0; j < ns; ++j) {
                int64_t gj = s0_s + j;
                double dx = ax - xyz_p[3 * gj + 0];
                double dy = ay - xyz_p[3 * gj + 1];
                double dz = az - xyz_p[3 * gj + 2];
                double k9[9];
                eval_vec_kernel_pair_f64(
                    vec_family, mu, nu, beta, gamma,
                    dx, dy, dz,
                    nrm_p[3 * gj + 0], nrm_p[3 * gj + 1], nrm_p[3 * gj + 2],
                    k9
                );
                double sw_f = use_weight_scaling ? (swt * isw_p[gj]) : 1.0;
                double fac = w_p[gj] * sw_f;
                r0[3 * j + 0] = k9[0] * fac;
                r0[3 * j + 1] = k9[1] * fac;
                r0[3 * j + 2] = k9[2] * fac;
                r1[3 * j + 0] = k9[3] * fac;
                r1[3 * j + 1] = k9[4] * fac;
                r1[3 * j + 2] = k9[5] * fac;
                r2[3 * j + 0] = k9[6] * fac;
                r2[3 * j + 1] = k9[7] * fac;
                r2[3 * j + 2] = k9[8] * fac;
            }
        }
        if (r1_n_comp > 0 && r1_alpha != 0.0 && r1_vecs_p != NULL) {
            int64_t ds0_t = 3 * s0_t;
            int64_t ds0_s = 3 * s0_s;
            for (int k = 0; k < r1_n_comp; ++k) {
                const double *vk = r1_vecs_p + (size_t)k * (size_t)n_fine_dofs;
                for (int64_t rt = 0; rt < nt3; ++rt) {
                    double swt = use_weight_scaling ? sw_p[s0_t + (rt / 3)] : 1.0;
                    double vtr = r1_alpha * vk[ds0_t + rt] * swt;
                    double *mrow = mat + (size_t)rt * (size_t)ns3;
                    for (int64_t cs = 0; cs < ns3; ++cs) {
                        double sws = use_weight_scaling
                            ? sw_p[s0_s + (cs / 3)]
                            : 1.0;
                        mrow[cs] += vtr * vk[ds0_s + cs] * sws;
                    }
                }
            }
        }
    }
}

void mg_galerkin_upward_l1_f64(
    int n_parent_pairs,
    int r_p,
    int r_c,
    const int64_t *group_ptr,
    const int64_t *child_tgt,
    const int64_t *child_src,
    const int64_t *child_blk_idx,
    const double *t_mat,
    const double *c_blocks,
    double *p_l1_out,
    int n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    size_t rp_sq = (size_t)r_p * (size_t)r_p;
    size_t rc_sq = (size_t)r_c * (size_t)r_c;
    size_t tr_sz = (size_t)r_p * (size_t)r_c;

    #pragma omp parallel
    {
        double *tmp = (double *)malloc(tr_sz * sizeof(double));
        #pragma omp for schedule(dynamic, 16)
        for (int pidx = 0; pidx < n_parent_pairs; ++pidx) {
            int64_t g0 = group_ptr[pidx];
            int64_t g1 = group_ptr[pidx + 1];
            double *out_b = p_l1_out + (size_t)pidx * rp_sq;
            for (int64_t g = g0; g < g1; ++g) {
                int64_t ct = child_tgt[g];
                int64_t cs = child_src[g];
                int64_t bk = child_blk_idx[g];
                const double *tt = t_mat + (size_t)ct * tr_sz;
                const double *ts = t_mat + (size_t)cs * tr_sz;
                const double *cb = c_blocks + (size_t)bk * rc_sq;
                /* tmp = tt (r_p x r_c) @ cb (r_c x r_c) */
                for (int r = 0; r < r_p; ++r) {
                    const double *ttr = tt + (size_t)r * (size_t)r_c;
                    double *tr = tmp + (size_t)r * (size_t)r_c;
                    for (int j = 0; j < r_c; ++j) tr[j] = 0.0;
                    for (int k = 0; k < r_c; ++k) {
                        double tv = ttr[k];
                        if (tv == 0.0) continue;
                        const double *cbr = cb + (size_t)k * (size_t)r_c;
                        for (int j = 0; j < r_c; ++j) {
                            tr[j] += tv * cbr[j];
                        }
                    }
                    double *orow = out_b + (size_t)r * (size_t)r_p;
                    for (int c = 0; c < r_p; ++c) {
                        const double *tsr = ts + (size_t)c * (size_t)r_c;
                        double acc = 0.0;
                        for (int j = 0; j < r_c; ++j) {
                            acc += tr[j] * tsr[j];
                        }
                        orow[c] += acc;
                    }
                }
            }
        }
        free(tmp);
    }
}

void mg_apply_vertex_sheet_block_f64(
    int n_verts,
    int n_unsplit,
    const int32_t *unsplit_idx,
    const double *unsplit_diag_inv,
    int n_split,
    const int32_t *split_grp_offsets,
    const int32_t *split_grp_vids,
    const int64_t *split_inv_offsets,
    const double *split_inv_data,
    double omega,
    const double *rhs,
    double *out
) {
    memset(out, 0, (size_t)n_verts * sizeof(double));
    for (int i = 0; i < n_unsplit; ++i) {
        int32_t v = unsplit_idx[i];
        out[v] = omega * unsplit_diag_inv[i] * rhs[v];
    }
    for (int g = 0; g < n_split; ++g) {
        int32_t o0 = split_grp_offsets[g];
        int32_t o1 = split_grp_offsets[g + 1];
        int32_t kv = o1 - o0;
        const int32_t *vids = split_grp_vids + o0;
        const double *inv = split_inv_data + (size_t)split_inv_offsets[g];
        for (int32_t i = 0; i < kv; ++i) {
            const double *irow = inv + (size_t)i * (size_t)kv;
            double acc = 0.0;
            for (int32_t j = 0; j < kv; ++j) {
                acc += irow[j] * rhs[vids[j]];
            }
            out[vids[i]] = omega * acc;
        }
    }
}

void mg_apply_leaf_block_jacobi_f64(
    int n_leaves,
    const int64_t *starts,
    const int64_t *ends,
    const int64_t *inv_offsets,
    const double *inv_data,
    double omega,
    const double *rhs,
    double *out,
    int n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    #pragma omp parallel for schedule(dynamic, 4) if(n_leaves >= 16)
    for (int b = 0; b < n_leaves; ++b) {
        int64_t s0 = starts[b];
        int64_t s1 = ends[b];
        int64_t nb = s1 - s0;
        const double *inv = inv_data + (size_t)inv_offsets[b];
        const double *rb = rhs + s0;
        double *ob = out + s0;
        int64_t i = 0;
        for (; i + 4 <= nb; i += 4) {
            const double *r0 = inv + (size_t)(i + 0) * (size_t)nb;
            const double *r1 = inv + (size_t)(i + 1) * (size_t)nb;
            const double *r2 = inv + (size_t)(i + 2) * (size_t)nb;
            const double *r3 = inv + (size_t)(i + 3) * (size_t)nb;
            double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
            for (int64_t j = 0; j < nb; ++j) {
                double xj = rb[j];
                a0 += r0[j] * xj;
                a1 += r1[j] * xj;
                a2 += r2[j] * xj;
                a3 += r3[j] * xj;
            }
            ob[i + 0] = omega * a0;
            ob[i + 1] = omega * a1;
            ob[i + 2] = omega * a2;
            ob[i + 3] = omega * a3;
        }
        for (; i < nb; ++i) {
            const double *irow = inv + (size_t)i * (size_t)nb;
            double acc = 0.0;
            for (int64_t j = 0; j < nb; ++j) {
                acc += irow[j] * rb[j];
            }
            ob[i] = omega * acc;
        }
    }
}

void mg_apply_leaf_ras_f64(
    int n_leaves,
    const int64_t *starts,
    const int64_t *ends,
    const int32_t *is_coupled,
    const int64_t *d0_inv_offsets,
    const double *d0_inv_data,
    const int64_t *patch_idx_offsets,
    const int64_t *patch_idx_data,
    const int64_t *patch_inv_offsets,
    const double *patch_inv_data,
    double omega,
    const double *rhs,
    double *out,
    int n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    #pragma omp parallel if(n_leaves >= 8)
    {
        size_t r_cap = 0;
        double *tmp_r = NULL;
        #pragma omp for schedule(dynamic, 2)
        for (int b = 0; b < n_leaves; ++b) {
            int64_t s0 = starts[b];
            int64_t s1 = ends[b];
            int64_t nb = s1 - s0;
            double *ob = out + s0;
            if (is_coupled[b]) {
                int64_t p0 = patch_idx_offsets[b];
                int64_t p1 = patch_idx_offsets[b + 1];
                int64_t np = p1 - p0;
                const int64_t *pidx = patch_idx_data + p0;
                const double *inv =
                    patch_inv_data + (size_t)patch_inv_offsets[b];
                if ((size_t)np > r_cap) {
                    double *nr = (double *)realloc(
                        tmp_r, (size_t)np * sizeof(double)
                    );
                    if (!nr) continue;
                    tmp_r = nr;
                    r_cap = (size_t)np;
                }
                for (int64_t j = 0; j < np; ++j) {
                    tmp_r[j] = rhs[pidx[j]];
                }
                int64_t i = 0;
                for (; i + 4 <= nb; i += 4) {
                    const double *r0 = inv + (size_t)(i + 0) * (size_t)np;
                    const double *r1 = inv + (size_t)(i + 1) * (size_t)np;
                    const double *r2 = inv + (size_t)(i + 2) * (size_t)np;
                    const double *r3 = inv + (size_t)(i + 3) * (size_t)np;
                    double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
                    for (int64_t j = 0; j < np; ++j) {
                        double xj = tmp_r[j];
                        a0 += r0[j] * xj;
                        a1 += r1[j] * xj;
                        a2 += r2[j] * xj;
                        a3 += r3[j] * xj;
                    }
                    ob[i + 0] = omega * a0;
                    ob[i + 1] = omega * a1;
                    ob[i + 2] = omega * a2;
                    ob[i + 3] = omega * a3;
                }
                for (; i < nb; ++i) {
                    const double *irow = inv + (size_t)i * (size_t)np;
                    double acc = 0.0;
                    for (int64_t j = 0; j < np; ++j) {
                        acc += irow[j] * tmp_r[j];
                    }
                    ob[i] = omega * acc;
                }
            } else {
                const double *inv = d0_inv_data + (size_t)d0_inv_offsets[b];
                const double *rb = rhs + s0;
                int64_t i = 0;
                for (; i + 4 <= nb; i += 4) {
                    const double *r0 = inv + (size_t)(i + 0) * (size_t)nb;
                    const double *r1 = inv + (size_t)(i + 1) * (size_t)nb;
                    const double *r2 = inv + (size_t)(i + 2) * (size_t)nb;
                    const double *r3 = inv + (size_t)(i + 3) * (size_t)nb;
                    double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
                    for (int64_t j = 0; j < nb; ++j) {
                        double xj = rb[j];
                        a0 += r0[j] * xj;
                        a1 += r1[j] * xj;
                        a2 += r2[j] * xj;
                        a3 += r3[j] * xj;
                    }
                    ob[i + 0] = omega * a0;
                    ob[i + 1] = omega * a1;
                    ob[i + 2] = omega * a2;
                    ob[i + 3] = omega * a3;
                }
                for (; i < nb; ++i) {
                    const double *irow = inv + (size_t)i * (size_t)nb;
                    double acc = 0.0;
                    for (int64_t j = 0; j < nb; ++j) {
                        acc += irow[j] * rb[j];
                    }
                    ob[i] = omega * acc;
                }
            }
        }
        free(tmp_r);
    }
}

void mg_apply_bsr_matvec_f64(
    int n_row_boxes,
    int r_row,
    int r_col,
    const int32_t *indptr,
    const int32_t *indices,
    const double *data,
    const double *x,
    double *y,
    int add_to_y,
    int n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    size_t blk_sz = (size_t)r_row * (size_t)r_col;
    #pragma omp parallel for schedule(dynamic, 16) if(n_row_boxes >= 32)
    for (int b = 0; b < n_row_boxes; ++b) {
        double *yb = y + (size_t)b * (size_t)r_row;
        if (!add_to_y) {
            for (int r = 0; r < r_row; ++r) yb[r] = 0.0;
        }
        int32_t p0 = indptr[b];
        int32_t p1 = indptr[b + 1];
        for (int32_t p = p0; p < p1; ++p) {
            const double *xb = x + (size_t)indices[p] * (size_t)r_col;
            const double *blk = data + (size_t)p * blk_sz;
            for (int r = 0; r < r_row; ++r) {
                const double *brow = blk + (size_t)r * (size_t)r_col;
                double acc = 0.0;
                for (int c = 0; c < r_col; ++c) {
                    acc += brow[c] * xb[c];
                }
                yb[r] += acc;
            }
        }
    }
}

void mg_apply_box_l12_f64(
    int n_boxes,
    int r_pad,
    const int64_t *ranks,
    const int32_t *l1_indptr,
    const int32_t *l1_indices,
    const double *l1_data,
    const int32_t *l2_indptr,
    const int32_t *l2_indices,
    const double *l2_data,
    const double *u_box,
    double *y_box,
    int n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    size_t blk_sz = (size_t)r_pad * (size_t)r_pad;
    #pragma omp parallel for schedule(dynamic, 16) if(n_boxes >= 32)
    for (int b = 0; b < n_boxes; ++b) {
        double *yb = y_box + (size_t)b * (size_t)r_pad;
        for (int r = 0; r < r_pad; ++r) yb[r] = 0.0;
        int rt = (ranks != NULL) ? (int)ranks[b] : r_pad;
        if (rt <= 0) continue;
        int32_t p0 = l1_indptr[b];
        int32_t p1 = l1_indptr[b + 1];
        for (int32_t p = p0; p < p1; ++p) {
            int32_t bs = l1_indices[p];
            int rs = (ranks != NULL) ? (int)ranks[bs] : r_pad;
            const double *xb = u_box + (size_t)bs * (size_t)r_pad;
            const double *blk = l1_data + (size_t)p * blk_sz;
            for (int r = 0; r < rt; ++r) {
                const double *brow = blk + (size_t)r * (size_t)r_pad;
                double acc = 0.0;
                for (int c = 0; c < rs; ++c) {
                    acc += brow[c] * xb[c];
                }
                yb[r] += acc;
            }
        }
        if (l2_indptr != NULL) {
            int32_t q0 = l2_indptr[b];
            int32_t q1 = l2_indptr[b + 1];
            for (int32_t p = q0; p < q1; ++p) {
                int32_t bs = l2_indices[p];
                int rs = (ranks != NULL) ? (int)ranks[bs] : r_pad;
                const double *xb = u_box + (size_t)bs * (size_t)r_pad;
                const double *blk = l2_data + (size_t)p * blk_sz;
                for (int r = 0; r < rt; ++r) {
                    const double *brow = blk + (size_t)r * (size_t)r_pad;
                    double acc = 0.0;
                    for (int c = 0; c < rs; ++c) {
                        acc += brow[c] * xb[c];
                    }
                    yb[r] += acc;
                }
            }
        }
    }
}

void mg_apply_hat_local_op_f64(
    int n_boxes,
    int r_pad,
    int n_verts,
    const int64_t *ranks,
    const int64_t *box_vert_ids,
    const int32_t *l1_indptr,
    const int32_t *l1_indices,
    const double *l1_data,
    const int32_t *l2_indptr,
    const int32_t *l2_indices,
    const double *l2_data,
    const double *u_vert,
    double *u_box_buf,
    double *y_box_buf,
    double *y_vert_out,
    int scatter_to_vert,
    int n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    /* 1. Gather u_box[b, m] = u_vert[box_vert_ids[b, m]] */
    size_t tot_bm = (size_t)n_boxes * (size_t)r_pad;
    for (size_t idx = 0; idx < tot_bm; ++idx) {
        int64_t vid = box_vert_ids[idx];
        u_box_buf[idx] = (vid >= 0) ? u_vert[vid] : 0.0;
    }
    /* 2. Apply rank-aware L1 + L2 in OpenMP parallel */
    mg_apply_box_l12_f64(
        n_boxes, r_pad, ranks,
        l1_indptr, l1_indices, l1_data,
        l2_indptr, l2_indices, l2_data,
        u_box_buf, y_box_buf, n_threads
    );
    /* 3. Optional scatter-add y_box -> y_vert_out */
    if (scatter_to_vert && y_vert_out != NULL) {
        memset(y_vert_out, 0, (size_t)n_verts * sizeof(double));
        for (size_t idx = 0; idx < tot_bm; ++idx) {
            int64_t vid = box_vert_ids[idx];
            if (vid >= 0) {
                y_vert_out[vid] += y_box_buf[idx];
            }
        }
    }
}

void mg_hat_scatter_add_f64(
    int n_boxes,
    int r_pad,
    int n_verts,
    const int64_t *box_vert_ids,
    const double *y_box,
    double *y_vert_out
) {
    memset(y_vert_out, 0, (size_t)n_verts * sizeof(double));
    size_t tot_bm = (size_t)n_boxes * (size_t)r_pad;
    for (size_t idx = 0; idx < tot_bm; ++idx) {
        int64_t vid = box_vert_ids[idx];
        if (vid >= 0) {
            y_vert_out[vid] += y_box[idx];
        }
    }
}

void mg_apply_bsr_matvec_k_f64(
    int k_ch,
    int n_row_boxes,
    int n_col_boxes,
    int r_row,
    int r_col,
    const int64_t *row_ranks,
    const int64_t *col_ranks,
    const int32_t *indptr,
    const int32_t *indices,
    const double *data,
    const double *x_ch,
    double *y_ch,
    int add_to_y,
    int n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    size_t blk_sz = (size_t)r_row * (size_t)r_col;
    size_t x_stride = (size_t)n_col_boxes * (size_t)r_col;
    size_t y_stride = (size_t)n_row_boxes * (size_t)r_row;
    #pragma omp parallel for schedule(dynamic, 8) if(n_row_boxes >= 16)
    for (int b = 0; b < n_row_boxes; ++b) {
        int rt = (row_ranks != NULL) ? (int)row_ranks[b] : r_row;
        if (!add_to_y) {
            for (int ch = 0; ch < k_ch; ++ch) {
                double *yb = y_ch + (size_t)ch * y_stride
                           + (size_t)b * (size_t)r_row;
                for (int r = 0; r < r_row; ++r) yb[r] = 0.0;
            }
        }
        if (rt <= 0) continue;
        int32_t p0 = indptr[b];
        int32_t p1 = indptr[b + 1];
        if (k_ch == 3) {
            double *y0 = y_ch + (size_t)b * (size_t)r_row;
            double *y1 = y0 + y_stride;
            double *y2 = y1 + y_stride;
            for (int32_t p = p0; p < p1; ++p) {
                int32_t bs = indices[p];
                int rs = (col_ranks != NULL) ? (int)col_ranks[bs] : r_col;
                const double *x0 = x_ch + (size_t)bs * (size_t)r_col;
                const double *x1 = x0 + x_stride;
                const double *x2 = x1 + x_stride;
                const double *blk = data + (size_t)p * blk_sz;
                for (int r = 0; r < rt; ++r) {
                    const double *brow = blk + (size_t)r * (size_t)r_col;
                    double a0 = 0.0, a1 = 0.0, a2 = 0.0;
                    for (int c = 0; c < rs; ++c) {
                        double bv = brow[c];
                        a0 += bv * x0[c];
                        a1 += bv * x1[c];
                        a2 += bv * x2[c];
                    }
                    y0[r] += a0;
                    y1[r] += a1;
                    y2[r] += a2;
                }
            }
        } else {
            for (int32_t p = p0; p < p1; ++p) {
                int32_t bs = indices[p];
                int rs = (col_ranks != NULL) ? (int)col_ranks[bs] : r_col;
                const double *blk = data + (size_t)p * blk_sz;
                for (int ch = 0; ch < k_ch; ++ch) {
                    const double *xb = x_ch + (size_t)ch * x_stride
                                     + (size_t)bs * (size_t)r_col;
                    double *yb = y_ch + (size_t)ch * y_stride
                               + (size_t)b * (size_t)r_row;
                    for (int r = 0; r < rt; ++r) {
                        const double *brow = blk + (size_t)r * (size_t)r_col;
                        double acc = 0.0;
                        for (int c = 0; c < rs; ++c) {
                            acc += brow[c] * xb[c];
                        }
                        yb[r] += acc;
                    }
                }
            }
        }
    }
}

void mg_csr_matvec_f64(
    int n_rows,
    const int32_t *indptr,
    const int32_t *indices,
    const double *data,
    const double *x,
    double *y,
    int n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    #pragma omp parallel for schedule(static) if(n_rows >= 4096)
    for (int r = 0; r < n_rows; ++r) {
        int32_t p0 = indptr[r];
        int32_t p1 = indptr[r + 1];
        double acc = 0.0;
        for (int32_t p = p0; p < p1; ++p) {
            acc += data[p] * x[indices[p]];
        }
        y[r] = acc;
    }
}

void mg_symmetrize_box_pairs_inplace_f64(
    int n_pairs,
    int r_pad,
    const int64_t *rev_idx,
    double *blocks,
    int n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    size_t rp_sq = (size_t)r_pad * (size_t)r_pad;
    #pragma omp parallel for schedule(static) if(n_pairs >= 64)
    for (int kp = 0; kp < n_pairs; ++kp) {
        int64_t rk = rev_idx[kp];
        if (rk < kp) continue;
        double *b1 = blocks + (size_t)kp * rp_sq;
        if (rk == kp) {
            for (int r = 0; r < r_pad; ++r) {
                for (int c = r + 1; c < r_pad; ++c) {
                    size_t i1 = (size_t)r * (size_t)r_pad + (size_t)c;
                    size_t i2 = (size_t)c * (size_t)r_pad + (size_t)r;
                    double v = 0.5 * (b1[i1] + b1[i2]);
                    b1[i1] = v;
                    b1[i2] = v;
                }
            }
        } else {
            double *b2 = blocks + (size_t)rk * rp_sq;
            for (int r = 0; r < r_pad; ++r) {
                for (int c = 0; c < r_pad; ++c) {
                    size_t i1 = (size_t)r * (size_t)r_pad + (size_t)c;
                    size_t i2 = (size_t)c * (size_t)r_pad + (size_t)r;
                    double v = 0.5 * (b1[i1] + b2[i2]);
                    b1[i1] = v;
                    b2[i2] = v;
                }
            }
        }
    }
}

typedef struct {
    uint64_t key;
    double v0;
    double v1;
    double v2;
} mg_curl_entry_t;

static void mg_heapsort_curl_entries(mg_curl_entry_t *arr, int64_t n) {
    for (int64_t start = (n - 2) / 2; start >= 0; --start) {
        int64_t root = start;
        while (2 * root + 1 < n) {
            int64_t child = 2 * root + 1;
            int64_t sw = root;
            if (arr[sw].key < arr[child].key) sw = child;
            if (child + 1 < n && arr[sw].key < arr[child + 1].key) {
                sw = child + 1;
            }
            if (sw == root) break;
            mg_curl_entry_t tmp = arr[root];
            arr[root] = arr[sw];
            arr[sw] = tmp;
            root = sw;
        }
    }
    for (int64_t end = n - 1; end > 0; --end) {
        mg_curl_entry_t tmp = arr[end];
        arr[end] = arr[0];
        arr[0] = tmp;
        int64_t root = 0;
        while (2 * root + 1 < end) {
            int64_t child = 2 * root + 1;
            int64_t sw = root;
            if (arr[sw].key < arr[child].key) sw = child;
            if (child + 1 < end && arr[sw].key < arr[child + 1].key) {
                sw = child + 1;
            }
            if (sw == root) break;
            mg_curl_entry_t t2 = arr[root];
            arr[root] = arr[sw];
            arr[sw] = t2;
            root = sw;
        }
    }
}

void mg_extract_leaf_curl_csr_f64(
    int phase,
    int same_pattern,
    int n_leaves,
    const int64_t *leaf_starts,
    const int64_t *leaf_ends,
    const int64_t *perm,
    const int32_t *c0_ip,
    const int32_t *c0_ix,
    const double *c0_dt,
    const int32_t *c1_ip,
    const int32_t *c1_ix,
    const double *c1_dt,
    const int32_t *c2_ip,
    const int32_t *c2_ix,
    const double *c2_dt,
    int64_t *aq_starts,
    int64_t *aq_ends,
    int64_t *nnz_starts,
    int64_t *nnz_ends,
    int64_t *out_aq_idx,
    int64_t *out_row_counts,
    int32_t *out_col_idx,
    double *out_v0,
    double *out_v1,
    double *out_v2,
    int n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    #pragma omp parallel
    {
        size_t cap = 0;
        mg_curl_entry_t *buf = NULL;
        #pragma omp for schedule(dynamic, 8)
        for (int b = 0; b < n_leaves; ++b) {
            int64_t s0 = leaf_starts[b];
            int64_t s1 = leaf_ends[b];
            int64_t nb = s1 - s0;
            int64_t raw_cnt = 0;
            for (int64_t j = 0; j < nb; ++j) {
                int64_t gc = perm[s0 + j];
                raw_cnt += (int64_t)(c0_ip[gc + 1] - c0_ip[gc]);
                if (!same_pattern) {
                    raw_cnt += (int64_t)(c1_ip[gc + 1] - c1_ip[gc]);
                    raw_cnt += (int64_t)(c2_ip[gc + 1] - c2_ip[gc]);
                }
            }
            if (raw_cnt == 0) {
                if (phase == 0) {
                    aq_starts[b] = 0;
                    nnz_starts[b] = 0;
                }
                continue;
            }
            if ((size_t)raw_cnt > cap) {
                mg_curl_entry_t *nbuf = (mg_curl_entry_t *)realloc(
                    buf, (size_t)raw_cnt * sizeof(mg_curl_entry_t)
                );
                if (!nbuf) continue;
                buf = nbuf;
                cap = (size_t)raw_cnt;
            }
            int64_t pos = 0;
            if (same_pattern) {
                for (int64_t j = 0; j < nb; ++j) {
                    int64_t gc = perm[s0 + j];
                    int32_t p0 = c0_ip[gc];
                    int32_t p1 = c0_ip[gc + 1];
                    uint64_t ju = (uint64_t)(uint32_t)j;
                    for (int32_t p = p0; p < p1; ++p) {
                        uint64_t ru = (uint64_t)(uint32_t)c0_ix[p];
                        buf[pos].key = (ru << 32) | ju;
                        buf[pos].v0 = c0_dt[p];
                        buf[pos].v1 = c1_dt[p];
                        buf[pos].v2 = c2_dt[p];
                        ++pos;
                    }
                }
            } else {
                for (int64_t j = 0; j < nb; ++j) {
                    int64_t gc = perm[s0 + j];
                    uint64_t ju = (uint64_t)(uint32_t)j;
                    for (int32_t p = c0_ip[gc]; p < c0_ip[gc + 1]; ++p) {
                        uint64_t ru = (uint64_t)(uint32_t)c0_ix[p];
                        buf[pos].key = (ru << 32) | ju;
                        buf[pos].v0 = c0_dt[p];
                        buf[pos].v1 = 0.0;
                        buf[pos].v2 = 0.0;
                        ++pos;
                    }
                    for (int32_t p = c1_ip[gc]; p < c1_ip[gc + 1]; ++p) {
                        uint64_t ru = (uint64_t)(uint32_t)c1_ix[p];
                        buf[pos].key = (ru << 32) | ju;
                        buf[pos].v0 = 0.0;
                        buf[pos].v1 = c1_dt[p];
                        buf[pos].v2 = 0.0;
                        ++pos;
                    }
                    for (int32_t p = c2_ip[gc]; p < c2_ip[gc + 1]; ++p) {
                        uint64_t ru = (uint64_t)(uint32_t)c2_ix[p];
                        buf[pos].key = (ru << 32) | ju;
                        buf[pos].v0 = 0.0;
                        buf[pos].v1 = 0.0;
                        buf[pos].v2 = c2_dt[p];
                        ++pos;
                    }
                }
            }
            mg_heapsort_curl_entries(buf, pos);
            /* Merge duplicate keys & count unique rows/entries */
            int64_t n_u = 0;
            int64_t n_rows = 0;
            int64_t prev_r = -1;
            int64_t q_base = (phase == 1) ? aq_starts[b] : 0;
            int64_t z_base = (phase == 1) ? nnz_starts[b] : 0;
            int64_t i = 0;
            while (i < pos) {
                uint64_t k = buf[i].key;
                double a0 = buf[i].v0;
                double a1 = buf[i].v1;
                double a2 = buf[i].v2;
                ++i;
                while (i < pos && buf[i].key == k) {
                    a0 += buf[i].v0;
                    a1 += buf[i].v1;
                    a2 += buf[i].v2;
                    ++i;
                }
                if (a0 == 0.0 && a1 == 0.0 && a2 == 0.0) continue;
                int64_t r_id = (int64_t)(k >> 32);
                int32_t c_id = (int32_t)(k & 0xFFFFFFFFULL);
                if (r_id != prev_r) {
                    if (phase == 1) {
                        out_aq_idx[q_base + n_rows] = r_id;
                        out_row_counts[q_base + n_rows] = 0;
                    }
                    prev_r = r_id;
                    ++n_rows;
                }
                if (phase == 1) {
                    out_row_counts[q_base + n_rows - 1] += 1;
                    out_col_idx[z_base + n_u] = c_id;
                    out_v0[z_base + n_u] = a0;
                    out_v1[z_base + n_u] = a1;
                    out_v2[z_base + n_u] = a2;
                }
                ++n_u;
            }
            if (phase == 0) {
                aq_starts[b] = n_rows;
                nnz_starts[b] = n_u;
            } else {
                (void)aq_ends;
                (void)nnz_ends;
            }
        }
        free(buf);
    }
}

void mg_leaf_curl_spmm_f64(
    int n_leaves,
    const int64_t *aq_starts,
    const int64_t *aq_ends,
    const int64_t *c_row_ptr,
    const int32_t *c_col_idx,
    const double *c_v0,
    const double *c_v1,
    const double *c_v2,
    const int64_t *leaf_ranks,
    const int64_t *q_offsets,
    const double *q_flat,
    const int64_t *cproj_offsets,
    double *cp0_out,
    double *cp1_out,
    double *cp2_out,
    int n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    #pragma omp parallel for schedule(dynamic, 8)
    for (int b = 0; b < n_leaves; ++b) {
        int64_t q0 = aq_starts[b];
        int64_t q1 = aq_ends[b];
        int64_t rb = leaf_ranks[b];
        if (q1 <= q0 || rb <= 0) continue;
        const double *qb = q_flat + (size_t)q_offsets[b];
        double *o0 = cp0_out + (size_t)cproj_offsets[b];
        double *o1 = cp1_out + (size_t)cproj_offsets[b];
        double *o2 = cp2_out + (size_t)cproj_offsets[b];
        for (int64_t iq = q0; iq < q1; ++iq) {
            size_t roff = (size_t)(iq - q0) * (size_t)rb;
            double *r0 = o0 + roff;
            double *r1 = o1 + roff;
            double *r2 = o2 + roff;
            for (int64_t c = 0; c < rb; ++c) {
                r0[c] = 0.0; r1[c] = 0.0; r2[c] = 0.0;
            }
            int64_t p0 = c_row_ptr[iq];
            int64_t p1 = c_row_ptr[iq + 1];
            for (int64_t p = p0; p < p1; ++p) {
                const double *qrow = qb + (size_t)c_col_idx[p] * (size_t)rb;
                double v0 = c_v0[p];
                double v1 = c_v1[p];
                double v2 = c_v2[p];
                for (int64_t c = 0; c < rb; ++c) {
                    double qv = qrow[c];
                    r0[c] += v0 * qv;
                    r1[c] += v1 * qv;
                    r2[c] += v2 * qv;
                }
            }
        }
    }
}

void mg_batched_leaf_topo_bfs_i32(
    int n_leaves,
    int n_entities,
    const int64_t *leaf_starts,
    const int64_t *leaf_ends,
    const int64_t *perm,
    const int32_t *nbr_indptr,
    const int32_t *nbr_indices,
    const int64_t *node_elem,
    const int64_t *comp_ids,
    const int8_t *straddling_flags,
    int32_t *out_sheet_id,
    int32_t *out_leaf_n_sheets,
    int8_t *out_is_boundary
) {
    int32_t *stamp = (int32_t *)calloc((size_t)n_entities, sizeof(int32_t));
    int32_t *ent_label = (int32_t *)malloc((size_t)n_entities * sizeof(int32_t));
    int32_t *ent_comp = (int32_t *)malloc((size_t)n_entities * sizeof(int32_t));
    int32_t *queue = (int32_t *)malloc((size_t)n_entities * sizeof(int32_t));
    int32_t *loc_ents = (int32_t *)malloc((size_t)n_entities * sizeof(int32_t));
    if (!stamp || !ent_label || !ent_comp || !queue || !loc_ents) {
        free(stamp); free(ent_label); free(ent_comp);
        free(queue); free(loc_ents);
        return;
    }
    for (int b = 0; b < n_leaves; ++b) {
        int64_t s0 = leaf_starts[b];
        int64_t s1 = leaf_ends[b];
        int64_t m = s1 - s0;
        int32_t st = b + 1;
        int32_t n_loc_e = 0;
        for (int64_t p = 0; p < m; ++p) {
            int64_t gi = perm[s0 + p];
            int32_t ent = (node_elem != NULL) ? (int32_t)node_elem[gi] : (int32_t)gi;
            if (stamp[ent] != st) {
                stamp[ent] = st;
                ent_label[ent] = -1;
                ent_comp[ent] = (comp_ids != NULL) ? (int32_t)comp_ids[gi] : -1;
                loc_ents[n_loc_e++] = ent;
            }
        }
        int32_t cur_sh = 0;
        for (int32_t idx = 0; idx < n_loc_e; ++idx) {
            int32_t e0 = loc_ents[idx];
            if (ent_label[e0] != -1) continue;
            ent_label[e0] = cur_sh;
            int32_t c0 = ent_comp[e0];
            int32_t qh = 0, qt = 0;
            queue[qt++] = e0;
            while (qh < qt) {
                int32_t ec = queue[qh++];
                int32_t p0 = nbr_indptr[ec];
                int32_t p1 = nbr_indptr[ec + 1];
                for (int32_t p = p0; p < p1; ++p) {
                    int32_t en = nbr_indices[p];
                    if (stamp[en] != st || ent_label[en] != -1) continue;
                    if (comp_ids != NULL && ent_comp[en] != c0) continue;
                    ent_label[en] = cur_sh;
                    queue[qt++] = en;
                }
            }
            ++cur_sh;
        }
        out_leaf_n_sheets[b] = cur_sh;
        for (int64_t p = 0; p < m; ++p) {
            int64_t gi = perm[s0 + p];
            int32_t ent = (node_elem != NULL) ? (int32_t)node_elem[gi] : (int32_t)gi;
            int32_t lbl = ent_label[ent];
            out_sheet_id[s0 + p] = lbl;
            int8_t is_b = (straddling_flags != NULL && straddling_flags[ent])
                ? 1
                : 0;
            if (!is_b) {
                int32_t p0 = nbr_indptr[ent];
                int32_t p1 = nbr_indptr[ent + 1];
                for (int32_t q = p0; q < p1; ++q) {
                    int32_t en = nbr_indices[q];
                    if (stamp[en] != st || ent_label[en] != lbl) {
                        is_b = 1;
                        break;
                    }
                }
            }
            out_is_boundary[s0 + p] = is_b;
        }
    }
    free(stamp);
    free(ent_label);
    free(ent_comp);
    free(queue);
    free(loc_ents);
}

void mg_modal_to_skel_f64(
    int n_boxes,
    int r_pad,
    int s_pad,
    const double *m_arr,
    const double *u_box,
    double *q_skel,
    int n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    size_t rs = (size_t)r_pad * (size_t)s_pad;
    #pragma omp parallel for schedule(static) if(n_boxes >= 64)
    for (int b = 0; b < n_boxes; ++b) {
        const double *mb = m_arr + (size_t)b * rs;
        const double *ub = u_box + (size_t)b * (size_t)r_pad;
        double *qb = q_skel + (size_t)b * (size_t)s_pad;
        for (int s = 0; s < s_pad; ++s) qb[s] = 0.0;
        for (int r = 0; r < r_pad; ++r) {
            double uv = ub[r];
            if (uv == 0.0) continue;
            const double *mr = mb + (size_t)r * (size_t)s_pad;
            for (int s = 0; s < s_pad; ++s) {
                qb[s] += mr[s] * uv;
            }
        }
    }
}

void mg_skel_to_modal_add_f64(
    int n_boxes,
    int r_pad,
    int s_pad,
    double scale,
    const double *m_arr,
    const double *loc_skel,
    double *y_box,
    int n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    size_t rs = (size_t)r_pad * (size_t)s_pad;
    #pragma omp parallel for schedule(static) if(n_boxes >= 64)
    for (int b = 0; b < n_boxes; ++b) {
        const double *mb = m_arr + (size_t)b * rs;
        const double *lb = loc_skel + (size_t)b * (size_t)s_pad;
        double *yb = y_box + (size_t)b * (size_t)r_pad;
        for (int r = 0; r < r_pad; ++r) {
            const double *mr = mb + (size_t)r * (size_t)s_pad;
            double acc = 0.0;
            for (int s = 0; s < s_pad; ++s) {
                acc += mr[s] * lb[s];
            }
            yb[r] += scale * acc;
        }
    }
}
"""

def _configure_mg_c_signatures(lib: ctypes.CDLL) -> None:
    """Attach strict ctypes argtypes/restype signatures to the MG C library."""
    c_int = ctypes.c_int
    c_f64 = ctypes.c_double
    p_f64 = ctypes.POINTER(ctypes.c_double)
    p_i64 = ctypes.POINTER(ctypes.c_int64)
    p_i32 = ctypes.POINTER(ctypes.c_int32)

    lib.mg_project_leaf_list1_f64.argtypes = [
        c_int, c_f64, c_f64, c_f64, c_f64, c_int, p_f64, c_f64,
        c_int, c_int, p_i64, p_i64, p_i64, p_i64,
        p_f64, p_f64, p_f64, p_f64, p_f64, p_f64, p_f64, p_f64, p_f64,
        p_f64, p_i64, p_i64,
        c_int, p_i32, p_i32, p_f64,
        p_i64, p_f64, c_int, p_i64, p_f64, p_f64, c_int,
    ]
    lib.mg_project_leaf_list1_f64.restype = c_int

    lib.mg_eval_tri_near_pairs_f64.argtypes = [
        c_int, c_f64, c_f64, c_f64, c_int, c_int, c_int,
        p_i64, p_i64, p_f64, p_f64, p_f64, p_f64, p_f64, p_f64, c_int,
    ]
    lib.mg_eval_tri_near_pairs_f64.restype = None

    lib.mg_eval_maue_pairs_f64.argtypes = [
        c_int, c_int, c_int, c_int, p_i64, p_i64,
        p_f64, p_f64, p_f64, p_f64, p_f64, c_int,
    ]
    lib.mg_eval_maue_pairs_f64.restype = None

    lib.mg_compute_block_norms_f64.argtypes = [
        c_int, p_i64, p_i64, p_i64, p_f64, c_int, p_f64, c_int,
    ]
    lib.mg_compute_block_norms_f64.restype = None

    lib.mg_batch_invert_blocks_f64.argtypes = [
        c_int, p_i64, p_i64, p_f64, p_f64, p_i32, c_int, c_int,
    ]
    lib.mg_batch_invert_blocks_f64.restype = None

    lib.mg_batch_ras_own_rows_f64.argtypes = [
        c_int, p_i64, p_i64, p_i64, p_i64, p_i64, p_f64, p_f64, p_i32, c_int,
    ]
    lib.mg_batch_ras_own_rows_f64.restype = None

    lib.mg_csr_gs_sweep_f64.argtypes = [
        c_int, p_i32, p_i32, p_f64, p_f64, c_f64, c_int, p_f64, p_f64,
    ]
    lib.mg_csr_gs_sweep_f64.restype = None

    lib.mg_project_maue_leaf_list1_f64.argtypes = [
        c_int, c_int, p_i64, p_i64, p_i64, p_i64, p_i64, p_i64,
        p_i64, p_i64, p_f64, p_i64, p_f64, p_f64, p_f64,
        c_int, p_i32, p_i32, p_f64, p_f64, p_i64,
        c_int, c_f64, p_f64, p_i64, p_f64, c_int,
    ]
    lib.mg_project_maue_leaf_list1_f64.restype = None

    lib.mg_project_maue_leaf_diag_sparse_f64.argtypes = [
        c_int, p_i64, p_i64, p_i64, p_i64, p_f64,
        p_i64, p_i32, p_f64, p_f64, p_f64,
        p_i32, p_i32, p_f64,
        c_int, c_f64, p_f64, p_i64, p_i64, p_f64, c_int,
    ]
    lib.mg_project_maue_leaf_diag_sparse_f64.restype = None

    lib.mg_eval_vec_tri_near_pairs_f64.argtypes = [
        c_int, c_f64, c_f64, c_f64, c_f64, c_int, c_int, c_int,
        p_i64, p_i64, p_f64, p_f64, p_f64, p_f64, p_f64, p_f64, c_int,
    ]
    lib.mg_eval_vec_tri_near_pairs_f64.restype = None

    lib.mg_apply_vec_far_direct_f64.argtypes = [
        c_int, c_f64, c_f64, c_f64, c_f64, c_int,
        p_f64, p_f64, p_f64, p_f64, c_int,
    ]
    lib.mg_apply_vec_far_direct_f64.restype = None

    lib.mg_project_vec_leaf_list1_f64.argtypes = [
        c_int, c_f64, c_f64, c_f64, c_f64, c_f64, c_f64, c_int,
        c_int, c_int, p_i64, p_i64, p_i64, p_i64,
        p_f64, p_f64, p_f64, p_f64, p_f64,
        p_f64, p_i64, p_i64,
        c_int, p_i32, p_i32, p_f64,
        p_i64, p_f64, c_int, p_i64, p_f64, p_f64, c_int,
    ]
    lib.mg_project_vec_leaf_list1_f64.restype = c_int

    lib.mg_batched_bounded_skel_id_f64.argtypes = [
        c_int, c_int, c_int, c_int, p_i32,
        p_i64, p_i64, p_f64, c_f64, c_f64, c_int, c_int,
        p_i64, p_i64, p_i64, p_f64, p_f64, c_int,
    ]
    lib.mg_batched_bounded_skel_id_f64.restype = None

    lib.mg_eval_list2_scalar_f64.argtypes = [
        c_int, c_int, c_f64, p_f64, c_f64, c_f64, c_f64, c_int,
        c_int, c_f64, c_int, c_int, c_int,
        p_i64, p_i64, p_i64,
        p_f64, p_f64, p_f64, p_f64, p_f64, p_f64, p_f64, c_int,
    ]
    lib.mg_eval_list2_scalar_f64.restype = None

    lib.mg_eval_list2_vec_f64.argtypes = [
        c_int, c_f64, c_f64, c_f64, c_f64, c_int,
        c_int, c_f64, c_int, c_int, c_int, c_int,
        p_i64, p_i64, p_f64, p_f64, p_f64, p_f64, p_f64, p_f64, p_f64,
        p_f64, c_int,
    ]
    lib.mg_eval_list2_vec_f64.restype = None

    lib.mg_eval_vec_leaf_pairs_f64.argtypes = [
        c_int, c_f64, c_f64, c_f64, c_f64, c_int, c_int, c_f64,
        c_int, p_i64, p_i64, p_i64, p_i64,
        p_f64, p_f64, p_f64, p_f64, p_f64, p_f64, ctypes.c_int64,
        p_i64, p_f64, c_int,
    ]
    lib.mg_eval_vec_leaf_pairs_f64.restype = None

    lib.mg_galerkin_upward_l1_f64.argtypes = [
        c_int, c_int, c_int, p_i64, p_i64, p_i64, p_i64,
        p_f64, p_f64, p_f64, c_int,
    ]
    lib.mg_galerkin_upward_l1_f64.restype = None

    lib.mg_apply_vertex_sheet_block_f64.argtypes = [
        c_int, c_int, p_i32, p_f64,
        c_int, p_i32, p_i32, p_i64, p_f64,
        c_f64, p_f64, p_f64,
    ]
    lib.mg_apply_vertex_sheet_block_f64.restype = None

    lib.mg_apply_leaf_block_jacobi_f64.argtypes = [
        c_int, p_i64, p_i64, p_i64, p_f64, c_f64, p_f64, p_f64, c_int,
    ]
    lib.mg_apply_leaf_block_jacobi_f64.restype = None

    lib.mg_apply_leaf_ras_f64.argtypes = [
        c_int, p_i64, p_i64, p_i32, p_i64, p_f64,
        p_i64, p_i64, p_i64, p_f64, c_f64, p_f64, p_f64, c_int,
    ]
    lib.mg_apply_leaf_ras_f64.restype = None

    lib.mg_apply_bsr_matvec_f64.argtypes = [
        c_int, c_int, c_int, p_i32, p_i32, p_f64, p_f64, p_f64, c_int, c_int,
    ]
    lib.mg_apply_bsr_matvec_f64.restype = None

    p_i8 = ctypes.POINTER(ctypes.c_int8)
    lib.mg_apply_box_l12_f64.argtypes = [
        c_int, c_int, p_i64, p_i32, p_i32, p_f64, p_i32, p_i32, p_f64,
        p_f64, p_f64, c_int,
    ]
    lib.mg_apply_box_l12_f64.restype = None

    lib.mg_apply_hat_local_op_f64.argtypes = [
        c_int, c_int, c_int, p_i64, p_i64,
        p_i32, p_i32, p_f64, p_i32, p_i32, p_f64,
        p_f64, p_f64, p_f64, p_f64, c_int, c_int,
    ]
    lib.mg_apply_hat_local_op_f64.restype = None

    lib.mg_hat_scatter_add_f64.argtypes = [
        c_int, c_int, c_int, p_i64, p_f64, p_f64,
    ]
    lib.mg_hat_scatter_add_f64.restype = None

    lib.mg_apply_bsr_matvec_k_f64.argtypes = [
        c_int, c_int, c_int, c_int, c_int, p_i64, p_i64,
        p_i32, p_i32, p_f64, p_f64, p_f64, c_int, c_int,
    ]
    lib.mg_apply_bsr_matvec_k_f64.restype = None

    lib.mg_csr_matvec_f64.argtypes = [
        c_int, p_i32, p_i32, p_f64, p_f64, p_f64, c_int,
    ]
    lib.mg_csr_matvec_f64.restype = None

    lib.mg_symmetrize_box_pairs_inplace_f64.argtypes = [
        c_int, c_int, p_i64, p_f64, c_int,
    ]
    lib.mg_symmetrize_box_pairs_inplace_f64.restype = None

    lib.mg_extract_leaf_curl_csr_f64.argtypes = [
        c_int, c_int, c_int, p_i64, p_i64, p_i64,
        p_i32, p_i32, p_f64, p_i32, p_i32, p_f64, p_i32, p_i32, p_f64,
        p_i64, p_i64, p_i64, p_i64, p_i64, p_i64, p_i32,
        p_f64, p_f64, p_f64, c_int,
    ]
    lib.mg_extract_leaf_curl_csr_f64.restype = None

    lib.mg_leaf_curl_spmm_f64.argtypes = [
        c_int, p_i64, p_i64, p_i64, p_i32, p_f64, p_f64, p_f64,
        p_i64, p_i64, p_f64, p_i64, p_f64, p_f64, p_f64, c_int,
    ]
    lib.mg_leaf_curl_spmm_f64.restype = None

    lib.mg_batched_leaf_topo_bfs_i32.argtypes = [
        c_int, c_int, p_i64, p_i64, p_i64, p_i32, p_i32,
        p_i64, p_i64, p_i8, p_i32, p_i32, p_i8,
    ]
    lib.mg_batched_leaf_topo_bfs_i32.restype = None

    lib.mg_modal_to_skel_f64.argtypes = [
        c_int, c_int, c_int, p_f64, p_f64, p_f64, c_int,
    ]
    lib.mg_modal_to_skel_f64.restype = None

    lib.mg_skel_to_modal_add_f64.argtypes = [
        c_int, c_int, c_int, c_f64, p_f64, p_f64, p_f64, c_int,
    ]
    lib.mg_skel_to_modal_add_f64.restype = None


_MG_NATIVE_LIB = CachedNativeLibrary(
    source=_MG_C99_SOURCE,
    lib_prefix="liboctree_mg",
    cache_namespace="octree_mg",
    bind_signatures=_configure_mg_c_signatures,
    flag_candidates=DEFAULT_OPENMP_UNROLL_FLAGS,
    timeout_s=60.0,
)


def _get_mg_compiled_lib() -> ctypes.CDLL | None:
    """Compile (or load from private ``0o700`` cache) the C99+OpenMP MG library."""
    return _MG_NATIVE_LIB.load()


def _mg_as_i8_ptr(arr: np.ndarray | None) -> Any:
    """Return a ``ctypes.POINTER(c_int8)`` view or ``None`` for ``None``."""
    if arr is None:
        return None
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))


# ---------------------------------------------------------------------------
# 1. PDE-Generic Kernel Specification & Evaluators (2D & 3D)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MultigridKernelSpec:
    """Unified 2D/3D scalar & vector PDE kernel spec for :class:`OctreeBIEMultigrid`.

    Parameters
    ----------
    family:
        One of ``"laplace"``, ``"yukawa"``, ``"helmholtz"``,
        ``"anisotropic_diffusion"``, ``"stokes"``, or ``"navier_elasticity"``.
    dim:
        Ambient spatial dimension (``2`` or ``3``).
    param:
        Screening parameter :math:`\\kappa > 0` for Yukawa, wavenumber
        :math:`k > 0` for Helmholtz, or ``0.0`` for Laplace, anisotropic
        diffusion, Stokes, and Navier linear elasticity.
    aniso_pde:
        Optional :class:`~volumential.fmm.nonclassical_pde_fmm.NonClassicalPDESpec`
        for 3D rotated anisotropic diffusion; defaults to
        :func:`~volumential.fmm.nonclassical_pde_fmm.make_anisotropic_diffusion_pde`.
    viscosity:
        Positive dynamic viscosity :math:`\\mu > 0` for 3D Stokes
        (default ``1.0``).
    shear_modulus:
        Positive Lam\\'e shear modulus :math:`\\mu > 0` for 3D Navier linear
        elasticity (default ``1.0``).
    poisson_ratio:
        Poisson ratio :math:`\\nu \\in (-1, 0.5)` for 3D Navier linear
        elasticity (default ``0.3``).
    """

    family: MGKernelFamily = "laplace"
    dim: Literal[2, 3] = 3
    param: float = 0.0
    aniso_pde: NonClassicalPDESpec | None = None
    viscosity: float = 1.0
    shear_modulus: float = 1.0
    poisson_ratio: float = 0.3

    def __post_init__(self) -> None:
        if self.family not in _VALID_MG_FAMILIES:
            raise ValueError(f"Unsupported kernel family: {self.family!r}")
        if self.dim not in (2, 3):
            raise ValueError(f"dim must be 2 or 3, got {self.dim!r}")
        if self.family in ("yukawa", "helmholtz") and self.param <= 0.0:
            raise ValueError(f"{self.family} kernel requires param > 0")
        if self.family == "anisotropic_diffusion" and self.dim != 3:
            raise ValueError("anisotropic_diffusion is supported in 3D only")
        if self.family in _VECTOR_MG_FAMILIES and self.dim != 3:
            raise ValueError(f"{self.family} is supported in 3D only")
        if self.family == "stokes" and self.viscosity <= 0.0:
            raise ValueError(f"viscosity must be > 0, got {self.viscosity!r}")
        if self.family == "navier_elasticity":
            if self.shear_modulus <= 0.0:
                raise ValueError(
                    f"shear_modulus must be > 0, got {self.shear_modulus!r}"
                )
            if not (-1.0 < float(self.poisson_ratio) < 0.5):
                raise ValueError(
                    "poisson_ratio must lie in (-1, 0.5), "
                    f"got {self.poisson_ratio!r}"
                )

    @property
    def n_components(self) -> int:
        """Number of coupled PDE solution components per spatial node."""
        return 3 if self.family in _VECTOR_MG_FAMILIES else 1

    @property
    def is_vector(self) -> bool:
        """Whether this kernel represents a coupled 3D vector PDE system."""
        return self.family in _VECTOR_MG_FAMILIES

    @property
    def is_complex(self) -> bool:
        """Whether the free-space kernel is complex-valued."""
        return self.family == "helmholtz"

    @property
    def resolved_aniso_pde(self) -> NonClassicalPDESpec:
        """Return the resolved 3D anisotropic diffusion PDE descriptor."""
        if self.family != "anisotropic_diffusion":
            raise ValueError(
                "resolved_aniso_pde is only valid for anisotropic_diffusion"
            )
        if self.aniso_pde is not None:
            return self.aniso_pde
        return make_anisotropic_diffusion_pde()


def _aniso_inv_and_pref(spec: MultigridKernelSpec) -> tuple[np.ndarray, float]:
    """Return ``(A_inv, 1 / (4*pi*sqrt(det A)))`` for anisotropic diffusion."""
    pde = spec.resolved_aniso_pde
    assert pde.metric_inv is not None
    a_inv = np.asarray(pde.metric_inv, dtype=np.float64)
    det_a_inv = float(np.linalg.det(a_inv))
    inv_pref = math.sqrt(det_a_inv) / (4.0 * math.pi)
    return a_inv, inv_pref


def eval_multigrid_sl_kernel(
    x_tgt: np.ndarray,
    y_src: np.ndarray,
    spec: MultigridKernelSpec,
) -> np.ndarray:
    """Evaluate single-layer kernel :math:`G(\\mathbf{x} - \\mathbf{y})`.

    Parameters
    ----------
    x_tgt:
        Target coordinates of shape ``(..., nt, d)``.
    y_src:
        Source coordinates of shape ``(..., ns, d)``.
    spec:
        :class:`MultigridKernelSpec`.

    Returns
    -------
    np.ndarray
        Kernel array of shape ``(..., nt, ns)`` with zero on exact diagonals.
    """
    diff = x_tgt[..., :, None, :] - y_src[..., None, :, :]
    a_inv, inv_pref = (
        _aniso_inv_and_pref(spec)
        if spec.family == "anisotropic_diffusion"
        else (None, None)
    )
    return eval_scalar_sl_greens(
        diff,
        dim=spec.dim,
        family=spec.family,
        param=spec.param,
        aniso_metric_inv=a_inv,
        aniso_prefactor=inv_pref,
    )


def eval_multigrid_dl_grad_y(
    x_tgt: np.ndarray,
    y_src: np.ndarray,
    spec: MultigridKernelSpec,
) -> np.ndarray:
    """Evaluate dipole gradient :math:`\\nabla_y G` (or conormal gradient).

    Dotting the returned array along its last axis with outward source unit
    normals :math:`\\mathbf{n}(\\mathbf{y})` yields the exact double-layer
    kernel :math:`\\partial_{\\nu_y} G(\\mathbf{x} - \\mathbf{y})`.

    Parameters
    ----------
    x_tgt:
        Target coordinates of shape ``(..., nt, d)``.
    y_src:
        Source coordinates of shape ``(..., ns, d)``.
    spec:
        :class:`MultigridKernelSpec`.

    Returns
    -------
    np.ndarray
        Gradient array of shape ``(..., nt, ns, d)``.
    """
    diff = x_tgt[..., :, None, :] - y_src[..., None, :, :]
    a_inv, inv_pref = (
        _aniso_inv_and_pref(spec)
        if spec.family == "anisotropic_diffusion"
        else (None, None)
    )
    return eval_scalar_dl_grad_y(
        diff,
        dim=spec.dim,
        family=spec.family,
        param=spec.param,
        aniso_metric_inv=a_inv,
        aniso_prefactor=inv_pref,
    )


def eval_multigrid_dl_kernel(
    x_tgt: np.ndarray,
    y_src: np.ndarray,
    n_src: np.ndarray,
    spec: MultigridKernelSpec,
) -> np.ndarray:
    """Evaluate the double-layer kernel ``dG(x - y) / d(nu_y)``."""
    grad_y = eval_multigrid_dl_grad_y(x_tgt, y_src, spec)
    return np.sum(grad_y * n_src[..., None, :, :], axis=-1)


def eval_multigrid_vec_sl_kernel(
    x_tgt: np.ndarray,
    y_src: np.ndarray,
    spec: MultigridKernelSpec,
) -> np.ndarray:
    """Evaluate 3D vector single-layer tensor kernel (Stokeslet or Kelvinlet).

    Parameters
    ----------
    x_tgt:
        Target coordinates of shape ``(..., nt, 3)``.
    y_src:
        Source coordinates of shape ``(..., ns, 3)``.
    spec:
        :class:`MultigridKernelSpec` with ``family`` in
        ``{"stokes", "navier_elasticity"}``.

    Returns
    -------
    np.ndarray
        Tensor array of shape ``(..., nt, ns, 3, 3)`` with zero on exact
        diagonals.
    """
    if not spec.is_vector:
        raise ValueError(
            "eval_multigrid_vec_sl_kernel requires a vector kernel, "
            f"got {spec.family!r}"
        )
    diff = x_tgt[..., :, None, :] - y_src[..., None, :, :]
    mu = float(spec.viscosity if spec.family == "stokes" else spec.shear_modulus)
    return eval_vector_sl_greens_3d(
        diff, family=spec.family, mu=mu, nu=float(spec.poisson_ratio)
    )


def eval_multigrid_vec_dl_tensor(
    x_tgt: np.ndarray,
    y_src: np.ndarray,
    spec: MultigridKernelSpec,
) -> np.ndarray:
    """Evaluate dipole-separated 3D vector DL tensor :math:`\\mathcal{D}_{ija}`.

    Contracting the last axis ``a`` with outward unit source normals
    :math:`\\mathbf{n}(\\mathbf{y})` yields the exact 3D Stokes Stresslet or
    3D Navier linear-elasticity traction double-layer kernel
    :math:`T_{ij}(\\mathbf{x}, \\mathbf{y})`.

    Returns
    -------
    np.ndarray
        Coordinate-only tensor of shape ``(..., nt, ns, 3, 3, 3)`` indexed as
        ``(..., t, s, i, j, a)``.
    """
    if not spec.is_vector:
        raise ValueError(
            "eval_multigrid_vec_dl_tensor requires a vector kernel, "
            f"got {spec.family!r}"
        )
    diff = x_tgt[..., :, None, :] - y_src[..., None, :, :]
    return eval_vector_dl_tensor_3d(
        diff, family=spec.family, nu=float(spec.poisson_ratio)
    )


def eval_multigrid_vec_dl_kernel(
    x_tgt: np.ndarray,
    y_src: np.ndarray,
    n_src: np.ndarray,
    spec: MultigridKernelSpec,
) -> np.ndarray:
    """Evaluate 3D vector double-layer kernel (Stokes Stresslet / Navier Traction).

    Returns
    -------
    np.ndarray
        Tensor array of shape ``(..., nt, ns, 3, 3)`` with zero on exact
        diagonals.
    """
    if not spec.is_vector:
        raise ValueError(
            "eval_multigrid_vec_dl_kernel requires a vector kernel, "
            f"got {spec.family!r}"
        )
    diff = x_tgt[..., :, None, :] - y_src[..., None, :, :]
    return eval_vector_dl_greens_3d(
        diff,
        n_src[..., None, :, :],
        family=spec.family,
        nu=float(spec.poisson_ratio),
    )


# ---------------------------------------------------------------------------
# 2. Polynomial Basis & Exact Child-to-Parent Legendre Shifts
# ---------------------------------------------------------------------------


def _rank_revealing_orthonormal_basis(
    mat: np.ndarray,
    *,
    tol: float = 1e-10,
    max_rank: int | None = None,
) -> np.ndarray:
    """Compute thin orthonormal basis ``Q`` (``Q.T @ Q = I``) via SVD truncation."""
    if mat.shape[0] == 0 or mat.shape[1] == 0:
        return np.zeros((mat.shape[0], 0), dtype=np.float64)
    u, s, _ = sla.svd(mat, full_matrices=False, check_finite=False)
    if s.size == 0 or s[0] <= 0.0:
        return np.zeros((mat.shape[0], 0), dtype=np.float64)
    rank = int(np.sum(s > tol * s[0]))
    rank = max(1, rank)
    if max_rank is not None:
        rank = min(rank, int(max_rank))
    rank = min(rank, u.shape[1])
    return np.ascontiguousarray(u[:, :rank], dtype=np.float64)


def _scale_points_isotropically(pts: np.ndarray) -> np.ndarray:
    """Isotropically map ``pts`` into ``[-1, 1]^d`` around their tight bbox.

    Using a single isotropic half-extent guarantees ``|xi| <= 1`` for every
    point (preventing exterior polynomial extrapolation) while preserving thin
    normal-to-surface aspect ratios so un-whitened QR truncation matches
    harmonic kernel decay instead of amplifying normal-direction noise.
    """
    if pts.shape[0] <= 1:
        return np.zeros_like(pts, dtype=np.float64)
    p_min = np.min(pts, axis=0)
    p_max = np.max(pts, axis=0)
    center = 0.5 * (p_min + p_max)
    half_iso = max(float(np.max(0.5 * (p_max - p_min))), 1e-12)
    return (pts - center[None, :]) / half_iso


def _bounded_skeleton_id(
    v_mat: np.ndarray,
    *,
    tol: float = 1e-4,
    max_entry: float = 2.0,
    max_rank: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a Strong-RRQR bounded-weight interpolative decomposition of ``v_mat``.

    Operates directly on the **un-whitened** polynomial matrix ``v_mat`` of
    shape ``(n_pts, m)`` so tiny thin-cluster / normal-to-surface singular
    values below ``tol * |R_00|`` are cleanly truncated rather than rescaled
    to unit norm. For small clusters (``n_pts <= r``), retains all points as
    exact skeletons (``interp = I``). Otherwise applies Gu--Eisenstat
    Strong-RRQR column swaps on ``R[:r, :r]^{-1} R[:r, r:]`` until every entry
    of the interpolation matrix satisfies ``|interp[i, j]| <= max_entry``.

    Returns ``(skel_rows, interp)`` with ``interp.shape == (n_pts, s)``,
    ``interp[skel_rows, :] == I_s``, ``interp @ v_mat[skel_rows, :] ≈ v_mat``,
    and ``max(abs(interp)) <= max_entry``.
    """
    n_pts, m = v_mat.shape
    if n_pts == 0:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.float64)
    if n_pts == 1 or m == 0:
        return (
            np.array([0], dtype=np.int64),
            np.ones((n_pts, 1), dtype=np.float64),
        )

    a_t = np.ascontiguousarray(v_mat.T, dtype=np.float64)  # (m, n_pts)
    qr_res: Any = sla.qr(
        a_t, pivoting=True, mode="economic", check_finite=False
    )
    r_init = qr_res[1]
    piv = np.asarray(qr_res[2], dtype=np.int64).copy()
    diag_r = np.abs(np.diag(r_init))
    if diag_r.size == 0 or float(diag_r[0]) <= 0.0:
        return (
            np.array([0], dtype=np.int64),
            np.ones((n_pts, 1), dtype=np.float64),
        )

    rank = int(np.sum(diag_r > float(tol) * float(diag_r[0])))
    rank = max(1, rank)
    if max_rank is not None:
        rank = min(rank, int(max_rank))
    rank = min(rank, n_pts, m)

    if rank >= n_pts:
        idx = np.arange(n_pts, dtype=np.int64)
        return idx, np.eye(n_pts, dtype=np.float64)

    f_bound = max(1.05, float(max_entry))
    t_mat = np.zeros((rank, n_pts - rank), dtype=np.float64)
    # Fast path: solve R[:rank, :rank] T = R[:rank, rank:] directly from r_init
    r11_0 = r_init[:rank, :rank]
    diag11_0 = np.abs(np.diag(r11_0))
    fast_done = False
    if float(np.min(diag11_0)) > 1e-13 * max(float(diag11_0[0]), 1e-30):
        try:
            t_try = sla.solve_triangular(
                r11_0, r_init[:rank, rank:], lower=False, check_finite=False
            )
            if t_try.size == 0 or float(np.max(np.abs(t_try))) <= f_bound:
                t_mat = t_try
                fast_done = True
        except sla.LinAlgError:
            pass

    while (not fast_done) and rank >= 1:
        if rank >= n_pts:
            idx = np.arange(n_pts, dtype=np.int64)
            return idx, np.eye(n_pts, dtype=np.float64)
        qr_sub: Any = sla.qr(
            a_t[:, piv[:rank]], mode="economic", check_finite=False
        )
        q1, r11 = qr_sub[0], qr_sub[1]
        diag11 = np.abs(np.diag(r11))
        if float(np.min(diag11)) <= 1e-13 * max(float(diag11[0]), 1e-30):
            rank -= 1
            if rank >= 1:
                qr_re: Any = sla.qr(
                    a_t, pivoting=True, mode="economic", check_finite=False
                )
                piv = np.asarray(qr_re[2], dtype=np.int64).copy()
            continue
        r12 = q1.T @ a_t[:, piv[rank:]]
        try:
            t_mat = sla.solve_triangular(
                r11, r12, lower=False, check_finite=False
            )
        except sla.LinAlgError:
            rank -= 1
            continue
        max_t = float(np.max(np.abs(t_mat))) if t_mat.size > 0 else 0.0
        if max_t <= f_bound:
            break

        # Gu-Eisenstat Strong-RRQR swaps to maximize |det(R11)|
        log_det_cur = float(np.sum(np.log(np.maximum(diag11, 1e-300))))
        swapped_ok = False
        max_swaps = max(8, 4 * rank)
        n_rem = n_pts - rank
        for _ in range(max_swaps):
            flat_idx = int(np.argmax(np.abs(t_mat)))
            i_swap, j_swap = divmod(flat_idx, n_rem)
            if abs(float(t_mat[i_swap, j_swap])) <= f_bound:
                swapped_ok = True
                break
            cand_piv = piv.copy()
            cand_piv[i_swap], cand_piv[rank + j_swap] = (
                cand_piv[rank + j_swap],
                cand_piv[i_swap],
            )
            qr_cand: Any = sla.qr(
                a_t[:, cand_piv[:rank]], mode="economic", check_finite=False
            )
            q1_n, r11_n = qr_cand[0], qr_cand[1]
            diag11_n = np.abs(np.diag(r11_n))
            if float(np.min(diag11_n)) <= 1e-13 * max(float(diag11_n[0]), 1e-30):
                break
            log_det_new = float(np.sum(np.log(np.maximum(diag11_n, 1e-300))))
            if log_det_new <= log_det_cur + 1e-10:
                break
            piv = cand_piv
            log_det_cur = log_det_new
            r12_n = q1_n.T @ a_t[:, piv[rank:]]
            try:
                t_mat = sla.solve_triangular(
                    r11_n, r12_n, lower=False, check_finite=False
                )
            except sla.LinAlgError:
                break
            if float(np.max(np.abs(t_mat))) <= f_bound:
                swapped_ok = True
                break

        if swapped_ok or (
            t_mat.size > 0 and float(np.max(np.abs(t_mat))) <= f_bound
        ):
            break
        rank -= 1
        if rank >= 1:
            qr_re = sla.qr(
                a_t, pivoting=True, mode="economic", check_finite=False
            )
            piv = np.asarray(qr_re[2], dtype=np.int64).copy()

    skel = np.ascontiguousarray(piv[:rank], dtype=np.int64)
    interp = np.zeros((n_pts, rank), dtype=np.float64)
    interp[skel, np.arange(rank)] = 1.0
    if rank < n_pts:
        interp[piv[rank:], :] = t_mat.T
    return skel, np.ascontiguousarray(interp, dtype=np.float64)


def _batched_bounded_skeleton_id(
    pts_list: Sequence[np.ndarray],
    s_idx: tuple[tuple[int, ...], ...],
    s_deg: int,
    *,
    tol: float = 1e-4,
    max_entry: float = 2.0,
    max_rank: int | None = None,
    use_compiled_c: bool = True,
    n_threads: int = 0,
) -> tuple[list[np.ndarray], list[np.ndarray], float]:
    """Run Strong-RRQR bounded-weight skeleton ID across a batch of boxes.

    Uses the compiled C99+OpenMP kernel ``mg_batched_bounded_skel_id_f64``
    when available, falling back seamlessly to :func:`_bounded_skeleton_id`.
    """
    n_b = len(pts_list)
    if n_b == 0:
        return [], [], 0.0
    dim = int(pts_list[0].shape[1]) if pts_list[0].ndim == 2 else 3
    n_poly = len(s_idx)
    eff_max_r = n_poly if max_rank is None else min(int(max_rank), n_poly)
    lib_c = (
        _get_mg_compiled_lib()
        if (use_compiled_c and s_deg <= 20 and dim in (2, 3) and n_b >= 4)
        else None
    )
    if lib_c is not None:
        counts = np.array([int(p.shape[0]) for p in pts_list], dtype=np.int64)
        pts_starts = np.zeros(n_b, dtype=np.int64)
        if n_b > 1:
            np.cumsum(counts[:-1], out=pts_starts[1:])
        pts_ends = pts_starts + counts
        tot_pts = int(pts_ends[-1])
        pts_xyz = (
            np.ascontiguousarray(
                np.vstack([p for p in pts_list if p.shape[0] > 0]),
                dtype=np.float64,
            )
            if tot_pts > 0
            else np.zeros((1, dim), dtype=np.float64)
        )
        s_pad_cap = max(1, eff_max_r)
        interp_sizes = counts * np.minimum(counts, s_pad_cap)
        interp_offsets = np.zeros(n_b, dtype=np.int64)
        if n_b > 1:
            np.cumsum(interp_sizes[:-1], out=interp_offsets[1:])
        tot_interp = int(np.sum(interp_sizes))
        out_interp = np.zeros(max(1, tot_interp), dtype=np.float64)
        out_ranks = np.zeros(n_b, dtype=np.int64)
        out_skel = np.zeros((n_b, s_pad_cap), dtype=np.int64)
        multi_arr = np.ascontiguousarray(s_idx, dtype=np.int32).ravel()
        max_e_buf = np.zeros(1, dtype=np.float64)

        lib_c.mg_batched_bounded_skel_id_f64(
            int(n_b),
            int(dim),
            int(s_deg),
            int(n_poly),
            _mg_as_i32_ptr(multi_arr),
            _mg_as_i64_ptr(pts_starts),
            _mg_as_i64_ptr(pts_ends),
            _mg_as_f64_ptr(pts_xyz),
            float(tol),
            float(max_entry),
            int(eff_max_r),
            int(s_pad_cap),
            _mg_as_i64_ptr(out_ranks),
            _mg_as_i64_ptr(out_skel),
            _mg_as_i64_ptr(interp_offsets),
            _mg_as_f64_ptr(out_interp),
            _mg_as_f64_ptr(max_e_buf),
            int(n_threads),
        )
        sk_list: list[np.ndarray] = []
        ip_list: list[np.ndarray] = []
        for b in range(n_b):
            nb = int(counts[b])
            rb = int(out_ranks[b])
            if nb == 0 or rb == 0:
                sk_list.append(np.zeros(0, dtype=np.int64))
                ip_list.append(np.zeros((0, 0), dtype=np.float64))
            else:
                sk_list.append(out_skel[b, :rb].copy())
                o0 = int(interp_offsets[b])
                ip_list.append(
                    out_interp[o0 : o0 + nb * rb].reshape(nb, rb).copy()
                )
        return sk_list, ip_list, float(max_e_buf[0])

    sk_out: list[np.ndarray] = []
    ip_out: list[np.ndarray] = []
    max_e = 0.0
    for xb in pts_list:
        if xb.shape[0] == 0:
            sk_out.append(np.zeros(0, dtype=np.int64))
            ip_out.append(np.zeros((0, 0), dtype=np.float64))
            continue
        xi_b = _scale_points_isotropically(xb)
        v_b = _eval_legendre_poly_basis(xi_b, s_idx, s_deg)
        sk, ip = _bounded_skeleton_id(
            v_b, tol=tol, max_entry=max_entry, max_rank=eff_max_r
        )
        if ip.size > 0:
            max_e = max(max_e, float(np.max(np.abs(ip))))
        sk_out.append(sk)
        ip_out.append(ip)
    return sk_out, ip_out, max_e


def _select_qr_skeletons(u_basis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Select well-conditioned skeleton rows of orthonormal ``u_basis``.

    Returns ``(skel_rows, u_skel_inv)`` where ``u_basis[skel_rows, :]`` is
    invertible and ``u_basis @ u_skel_inv`` is the stable interpolation matrix
    from the skeleton nodes to all rows of ``u_basis``.
    """
    n_pts, r = u_basis.shape
    if r == 0:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.float64)
    if r >= n_pts:
        idx = np.arange(n_pts, dtype=np.int64)
        inv_u = sla.pinv(u_basis, check_finite=False)
        return idx, np.ascontiguousarray(inv_u, dtype=np.float64)
    qr_res: Any = sla.qr(
        u_basis.T, pivoting=True, mode="economic", check_finite=False
    )
    piv = qr_res[2]
    skel = np.asarray(piv[:r], dtype=np.int64)
    u_sub = u_basis[skel, :]
    try:
        inv_sub = sla.inv(u_sub, check_finite=False)
    except sla.LinAlgError:
        inv_sub = sla.pinv(u_sub, check_finite=False)
    return skel, np.ascontiguousarray(inv_sub, dtype=np.float64)


# ---------------------------------------------------------------------------
# 3. Sparse Occupied 2D Quadtree / 3D Octree Hierarchy
# ---------------------------------------------------------------------------


def _near_offsets_for_spec(spec: MultigridKernelSpec) -> np.ndarray:
    """Return integer near-neighbor offsets respecting PDE admissibility."""
    if spec.dim == 2:
        return np.array(
            [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)],
            dtype=np.int64,
        )
    if spec.family != "anisotropic_diffusion":
        return np.array(
            [
                (dx, dy, dz)
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for dz in (-1, 0, 1)
            ],
            dtype=np.int64,
        )
    pde = spec.resolved_aniso_pde
    assert pde.metric_inv is not None
    r_a = pde.box_circumradius_metric()
    eig_min_inv = float(np.min(np.linalg.eigvalsh(pde.metric_inv)))
    max_k = max(2, math.ceil(pde.mac_ratio * r_a / math.sqrt(eig_min_inv)) + 1)
    near: list[tuple[int, int, int]] = []
    for dx in range(-max_k, max_k + 1):
        for dy in range(-max_k, max_k + 1):
            for dz in range(-max_k, max_k + 1):
                if not pde.is_well_separated(
                    np.array([dx, dy, dz], dtype=np.float64)
                ):
                    near.append((dx, dy, dz))
    return np.asarray(near, dtype=np.int64)


def build_occupied_box_tree(
    nodes: np.ndarray,
    spec: MultigridKernelSpec,
    *,
    max_leaf_nodes: int = 64,
    max_bottom_boxes: int = 64,
    max_tree_depth: int = 8,
    leaf_depth: int | None = None,
    min_coarse_levels: int = 1,
) -> OccupiedBoxTree:
    """Build a sparse occupied 2D quadtree or 3D octree over boundary *nodes*.

    Parameters
    ----------
    nodes:
        Surface/curve node coordinates of shape ``(N, dim)``.
    spec:
        :class:`MultigridKernelSpec` governing dimension and near-field
        admissibility (including rotated anisotropic diffusion metric).
    max_leaf_nodes:
        Target maximum average number of nodes per occupied leaf box.
    max_bottom_boxes:
        Stop coarsening once the number of occupied boxes is at most this cap.
    max_tree_depth:
        Upper bound on uniform octree/quadtree leaf depth.
    leaf_depth:
        Optional explicit leaf depth override.
    min_coarse_levels:
        Minimum number of box-tree levels (``>= 1``).

    Returns
    -------
    OccupiedBoxTree
        Sparse occupied tree with exact List-1 and List-2 box pairs per level.
    """
    return build_occupied_box_tree_from_offsets(
        nodes,
        dim=spec.dim,
        near_offsets=_near_offsets_for_spec(spec),
        max_leaf_nodes=max_leaf_nodes,
        max_bottom_boxes=max_bottom_boxes,
        max_tree_depth=max_tree_depth,
        leaf_depth=leaf_depth,
        min_coarse_levels=min_coarse_levels,
    )


# ---------------------------------------------------------------------------
# 4. Multilevel Orthonormal Bases, Hierarchical Operators & OctreeBIEMultigrid
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OctreeMultigridConfig:
    """Configuration for :class:`OctreeBIEMultigrid`.

    Parameters
    ----------
    poly_degree:
        Total degree :math:`p` of the per-box orthonormal polynomial basis
        (default ``2``: up to 6--10 surface modes/box in 3D, 3--6 in 2D).
    skel_degree:
        Polynomial degree for well-separated List-2 skeleton quadrature
        (defaults to ``max(3, poly_degree)`` when ``None``).
    skel_tol:
        Relative QR truncation tolerance for un-whitened Strong-RRQR List-2
        skeleton interpolative decomposition (defaults to ``1e-4`` when
        ``None``, decoupled from ``basis_tol`` to prevent whitening thin-cluster
        normal modes).
    max_leaf_nodes:
        Target average number of fine nodes per occupied leaf box.
    max_bottom_dofs:
        Stop coarsening once total coarse DOFs drop to or below this bound so
        the bottom dense LU remains fast (:math:`< 5\\,\\mathrm{ms}`).
    max_tree_depth:
        Maximum octree/quadtree leaf depth.
    leaf_depth:
        Optional fixed leaf depth override.
    min_coarse_levels:
        Minimum number of coarse box levels (``1`` gives a 2-level hierarchy;
        ``>= 2`` enforces a genuine 3+ level V-cycle when boxes permit).
    cycle_type:
        ``"V"`` (default) or ``"W"`` cycle on coarse levels when
        ``cycle="vcycle"``.
    cycle:
        Multigrid cycle family: ``"vcycle"`` (multiplicative V/W-cycle for
        GMRES), ``"wcycle"`` (multiplicative W-cycle with 2 recursive coarse
        calls per level for GMRES), ``"symmetric_vcycle"`` (strictly SPD
        multiplicative V-cycle for PCG), ``"symmetric_wcycle"`` (strictly SPD
        multiplicative W-cycle with 2 recursive coarse calls per level for
        PCG), or ``"bpx"`` (strictly SPD additive BPX for PCG on first-kind
        single-layer and hypersingular operators).
    smoother:
        Local smoother type: ``"block_jacobi"`` (per-box exact inverse),
        ``"damped_jacobi"`` / ``"jacobi"`` (scalar diagonal Jacobi),
        ``"vertex_sheet_block"`` (coupled per-vertex :math:`k_v \\times k_v`
        SPD sheet-block smoother for sheet-split ``basis="trilinear_hat"``:
        reduces to scalar diagonal Jacobi on unsplit vertices
        :math:`k_v = 1` and inverts the tiny :math:`k_v \\times k_v`
        cross-gap submatrix on split vertices :math:`k_v > 1` with zero
        overlapping Schwarz),
        ``"overlapping_schwarz"`` (full 1-ring box Schwarz: symmetric
        overlap-weighted AS for SPD cycles, RAS for ``"vcycle"``/``"wcycle"``),
        ``"list1_strong_coupling"`` (algebraic selective FMM List-1 strong-
        coupling smoother: cheap single-box Jacobi on smooth boxes and tiny
        coupled patches only where ``||A_{BB'}|| / ||A_{BB}|| >
        strong_coupling_tol``), or ``"sym_gauss_seidel"`` (forward/backward
        block or point Gauss--Seidel).
    basis:
        Multilevel coarse basis family: ``"box_legendre"`` / ``"box_l2"``
        (default per-box orthonormal Legendre polynomials with topology-general
        local-sheet splitting, extending Steinbach 2003 and Of 2006/2007/2008)
        or ``"trilinear_hat"`` (continuous 3D/2D octree trilinear/bilinear hat
        functions restricted to the embedded surface with optional local
        surface-sheet splitting, extending Chuang et al. 2009 and Chuang &
        Kazhdan 2015, strictly :math:`C^0` along each sheet with exact
        ``1, 1/2, 1/4, 1/8`` refinement stencils and zero overlapping Schwarz).
    strong_coupling_tol:
        Algebraic block-norm ratio threshold :math:`\\tau > 0` for
        ``smoother="list1_strong_coupling"`` (default ``0.2``).
    strong_coupling_norm:
        Matrix norm used to evaluate ``||A_{BB'}|| / ||A_{BB}||`` in
        ``smoother="list1_strong_coupling"``: ``"spectral"`` (default, operator
        2-norm) or ``"frobenius"``.
    energy_orthonormal:
        When ``True`` (with ``basis="box_legendre"`` on real SPD operators such
        as single-layer :math:`S`), orthonormalize each leaf box basis in the
        local energy inner product :math:`Q_B^T S_{BB} Q_B = I` via per-box
        Cholesky and build energy-orthogonal parent-block detail smoothers with
        zero overlapping Schwarz.
    auto_bottom_dof_guard:
        When ``True`` (default), automatically preserve adequate bottom-level
        box resolution on high-aspect-ratio slender bodies (e.g. ``100:1``
        spheroids) so normal-aware sheet splitting does not over-coarsen the
        slender axis.
    schwarz_variant:
        Overlapping Schwarz mode: ``"auto"`` (uses symmetric overlap-weighted
        ``"as"`` for ``"bpx"`` and ``"symmetric_vcycle"``, and restricted
        ``"ras"`` for ``"vcycle"``), ``"as"``, or ``"ras"``.
    leaf_schwarz_max_dofs:
        Maximum fine-level 1-ring Schwarz patch size per leaf box; larger
        1-rings prioritize closest List-1 neighbors by bounding-box distance.
    sheet_split:
        Local-sheet partitioning strategy for multi-sheet topologies, slender
        bodies, and close-to-touching surfaces:

        - ``"auto"`` (default), ``"topology"``, or ``True``: topology-general
          :math:`k_B \\ge 1` local-sheet partitioning via box-local mesh
          connectivity BFS (when element/node adjacency or component IDs are
          provided) or a local 6D :math:`(\\mathbf{x}, \\mathbf{n})` proximity
          and coplanarity graph (for pure point clouds), with connected-sheet
          upward coarsening across child-box faces. Separates arbitrary
          :math:`k`-way close touches, stacked parallel/concentric sheets with
          identical normals, and multi-fiber bundles while keeping
          :math:`Q_B^T Q_B = I`.
        - ``"normal"``: binary/quadrant normal-hemisphere splitting based only
          on opposite-facing normals
          (:math:`\\mathbf{n}_i \\cdot \\mathbf{n}_j <`
          ``sheet_normal_threshold``).
        - ``False``: disables sheet splitting (one basis per occupied box).
    sheet_normal_threshold:
        Dot-product threshold below which opposite-facing normals trigger
        hemisphere sub-splitting inside a single connected sheet or in
        ``sheet_split="normal"`` mode (default ``-0.3``).
    sheet_crease_cos:
        Cosine threshold :math:`\\cos\\theta_{\\mathrm{split}}` for splitting
        sharply creased edges in mesh-connectivity BFS and for requiring
        aligned normals :math:`\\mathbf{n}_i \\cdot \\mathbf{n}_j >`
        ``sheet_crease_cos`` in the 6D point-cloud graph (default ``0.5``,
        i.e. :math:`60^\\circ`).
    max_sheet_splits:
        Maximum recursive 2-means normal-hemisphere split rounds applied to
        any wrapped single sheet or in ``sheet_split="normal"`` mode (default
        ``2``: yields 2 sheets on parallel gaps/ribbons and up to 4 quadrants
        around thin circular cross-sections).
    symmetrize_operator:
        When ``True``, enforce exact symmetry ``0.5 * (B + B^T)`` on assembled
        List-1/List-2 blocks and fine diagonal blocks in scaled variables.
    use_compiled_c:
        Use the compiled C99+OpenMP leaf List-1 projection kernel when
        available (falls back to pure NumPy when ``False`` or unavailable).
    n_threads:
        OpenMP thread count for compiled C99 leaf setup (``0`` uses runtime
        default / ``OMP_NUM_THREADS``).
    n_pre_smooth:
        Pre-smoothing iterations per coarse level (default ``1``).
    n_post_smooth:
        Post-smoothing iterations per coarse level (default ``1``).
    n_cycles:
        Number of consecutive top-level coarse cycles per preconditioner apply
        (default ``1``; e.g. ``n_cycles=2`` applies a ``2xV`` multi-V cycle,
        strictly SPD for ``"symmetric_vcycle"`` / ``"symmetric_wcycle"``).
    omega:
        Smoother relaxation/damping factor (default ``1.0``).
    top_level_mode:
        ``"additive"`` (default; zero fine matvecs inside preconditioner apply)
        or ``"multiplicative"`` (full V-cycle starting from level 0).
    use_weight_scaling:
        Use :math:`W^{1/2}`-weighted :math:`L^2(\\Gamma)`-orthonormal bases.
    basis_tol:
        Relative singular-value cutoff for rank-revealing per-box SVD.
    list2_mode:
        ``"skeleton"`` (true :math:`O(N)` dipole/monopole skeleton evaluation)
        or ``"exact_galerkin"`` (for explicit matrix inputs).
    """

    poly_degree: int = 2
    skel_degree: int | None = None
    max_leaf_nodes: int = 64
    max_bottom_dofs: int = 512
    max_tree_depth: int = 8
    leaf_depth: int | None = None
    min_coarse_levels: int = 1
    cycle_type: CycleType = "V"
    cycle: CycleMode = "vcycle"
    smoother: SmootherMode = "block_jacobi"
    basis: BasisMode = "box_legendre"
    strong_coupling_tol: float = 0.2
    strong_coupling_norm: StrongCouplingNorm = "spectral"
    energy_orthonormal: bool = False
    auto_bottom_dof_guard: bool = True
    schwarz_variant: SchwarzVariant = "auto"
    leaf_schwarz_max_dofs: int = 256
    sheet_split: SheetSplitMode = "auto"
    sheet_normal_threshold: float = -0.3
    sheet_crease_cos: float = 0.5
    max_sheet_splits: int = 2
    symmetrize_operator: bool = False
    use_compiled_c: bool = True
    n_threads: int = 0
    n_pre_smooth: int = 1
    n_post_smooth: int = 1
    n_cycles: int = 1
    omega: float = 1.0
    top_level_mode: TopLevelMode = "additive"
    use_weight_scaling: bool = True
    basis_tol: float = 1e-10
    skel_tol: float | None = None
    list2_mode: List2BuildMode = "skeleton"

    def __post_init__(self) -> None:
        if self.poly_degree < 0:
            raise ValueError(f"poly_degree must be >= 0, got {self.poly_degree!r}")
        if self.max_leaf_nodes < 2:
            raise ValueError(
                f"max_leaf_nodes must be >= 2, got {self.max_leaf_nodes!r}"
            )
        if self.max_bottom_dofs < 4:
            raise ValueError(
                f"max_bottom_dofs must be >= 4, got {self.max_bottom_dofs!r}"
            )
        if self.cycle_type not in ("V", "W"):
            raise ValueError(
                f"cycle_type must be 'V' or 'W', got {self.cycle_type!r}"
            )
        if self.cycle not in _VALID_CYCLE_MODES:
            raise ValueError(
                f"cycle must be one of {sorted(_VALID_CYCLE_MODES)}, "
                f"got {self.cycle!r}"
            )
        if self.smoother not in _VALID_SMOOTHER_MODES:
            raise ValueError(
                f"smoother must be one of {sorted(_VALID_SMOOTHER_MODES)}, "
                f"got {self.smoother!r}"
            )
        if self.smoother == "jacobi":
            object.__setattr__(self, "smoother", "damped_jacobi")
        if self.basis not in _VALID_BASIS_MODES:
            raise ValueError(
                f"basis must be one of {sorted(_VALID_BASIS_MODES)}, "
                f"got {self.basis!r}"
            )
        if self.basis == "box_l2":
            object.__setattr__(self, "basis", "box_legendre")
        if self.strong_coupling_tol <= 0.0:
            raise ValueError(
                "strong_coupling_tol must be > 0, "
                f"got {self.strong_coupling_tol!r}"
            )
        if self.strong_coupling_norm not in _VALID_STRONG_NORMS:
            raise ValueError(
                "strong_coupling_norm must be one of "
                f"{sorted(_VALID_STRONG_NORMS)}, got {self.strong_coupling_norm!r}"
            )
        if self.energy_orthonormal and self.basis == "trilinear_hat":
            raise ValueError(
                "energy_orthonormal=True is only supported with "
                "basis='box_legendre'"
            )
        if self.schwarz_variant not in _VALID_SCHWARZ_VARIANTS:
            raise ValueError(
                f"schwarz_variant must be one of {sorted(_VALID_SCHWARZ_VARIANTS)}, "
                f"got {self.schwarz_variant!r}"
            )
        if (
            self.smoother in ("overlapping_schwarz", "list1_strong_coupling")
            and self.schwarz_variant == "ras"
            and self.cycle in _SPD_CYCLE_MODES
        ):
            raise ValueError(
                "schwarz_variant='ras' is non-symmetric and unsupported for "
                f"SPD cycle={self.cycle!r}; use 'as' or 'auto' instead."
            )
        if not (
            isinstance(self.sheet_split, bool)
            or (
                isinstance(self.sheet_split, str)
                and self.sheet_split in _VALID_SHEET_SPLIT_STRS
            )
        ):
            raise ValueError(
                "sheet_split must be True, False, 'auto', 'topology', or 'normal', "
                f"got {self.sheet_split!r}"
            )
        if not (-1.0 <= float(self.sheet_crease_cos) < 1.0):
            raise ValueError(
                "sheet_crease_cos must lie in [-1.0, 1.0), "
                f"got {self.sheet_crease_cos!r}"
            )
        if self.max_sheet_splits < 1:
            raise ValueError(
                f"max_sheet_splits must be >= 1, got {self.max_sheet_splits!r}"
            )
        if self.leaf_schwarz_max_dofs < 4:
            raise ValueError(
                "leaf_schwarz_max_dofs must be >= 4, "
                f"got {self.leaf_schwarz_max_dofs!r}"
            )
        if self.top_level_mode not in ("additive", "multiplicative"):
            raise ValueError(f"Unsupported top_level_mode: {self.top_level_mode!r}")
        if self.n_pre_smooth < 1:
            raise ValueError("n_pre_smooth must be >= 1")
        if self.n_post_smooth < 0:
            raise ValueError("n_post_smooth must be >= 0")
        if self.n_cycles < 1:
            raise ValueError(f"n_cycles must be >= 1, got {self.n_cycles!r}")
        if self.skel_tol is not None and float(self.skel_tol) <= 0.0:
            raise ValueError(
                f"skel_tol must be > 0 when set, got {self.skel_tol!r}"
            )

    @property
    def sheet_split_enabled(self) -> bool:
        """Whether local-sheet splitting is active."""
        return self.sheet_split is not False

    @property
    def resolved_sheet_split_mode(self) -> Literal["off", "normal", "topology"]:
        """Resolve ``sheet_split`` to ``"off"``, ``"normal"``, or ``"topology"``."""
        if self.sheet_split is False:
            return "off"
        if self.sheet_split == "normal":
            return "normal"
        return "topology"

    @property
    def is_spd_cycle(self) -> bool:
        """Whether ``cycle`` is a strictly SPD preconditioner cycle for PCG."""
        return self.cycle in _SPD_CYCLE_MODES

    @property
    def resolved_schwarz_variant(self) -> Literal["as", "ras"]:
        """Resolve ``"auto"`` into symmetric ``"as"`` (SPD cycles) or ``"ras"``."""
        if self.schwarz_variant != "auto":
            return self.schwarz_variant
        if self.is_spd_cycle:
            return "as"
        return "ras"


def auto_multigrid_config(
    operator_order: OperatorOrder,
    *,
    n_levels_est: int = 3,
    is_non_normal: bool = False,
    poly_degree: int = 2,
    max_leaf_nodes: int = 64,
    max_bottom_dofs: int = 512,
    min_coarse_levels: int = 2,
    use_compiled_c: bool = True,
    n_threads: int = 0,
) -> OctreeMultigridConfig:
    """Return the fixed zero-knob :class:`OctreeMultigridConfig` by operator order.

    Implements a single deterministic selection rule indexed solely by the
    pseudodifferential order :math:`2s \\in \\{-1, 0, +1\\}` of the BIE:

    - ``operator_order = 0`` (second-kind BIE, e.g., DLP / CFIE / Stokes
      Stresslet / Navier Elasticity Traction):
      ``basis="box_legendre"``, ``sheet_split="auto"``,
      ``smoother="list1_strong_coupling"`` (``strong_coupling_tol=0.2``),
      and ``cycle="wcycle"`` when ``n_levels_est >= 3`` or ``is_non_normal``
      else ``"vcycle"``.
    - ``operator_order = -1`` (first-kind single-layer BIE, e.g., Laplace /
      Yukawa / Stokeslet / Kelvinlet):
      ``basis="box_legendre"``, ``energy_orthonormal=True``
      (:math:`S_{BB}`-Cholesky), ``sheet_split="auto"``,
      ``smoother="block_jacobi"``, ``cycle="symmetric_wcycle"`` (Lanczos-damped
      SPD for PCG), and ``symmetrize_operator=True``.
    - ``operator_order = +1`` (first-kind hypersingular BIE :math:`N`):
      ``basis="trilinear_hat"``, ``sheet_split="auto"`` (sheet-split
      :math:`C^0` octree hats), ``smoother="vertex_sheet_block"`` (exact
      diagonal Jacobi on unsplit vertices and tiny :math:`k_v \\times k_v`
      SPD block inversion on split vertices, zero overlapping Schwarz),
      ``cycle="symmetric_vcycle"`` (Lanczos-damped SPD for PCG), and
      ``symmetrize_operator=True``.

    Builds on Steinbach (2003), Of (2006/2007/2008), Hackbusch, L\\"ohndorf &
    Sauter (2005/2006), Chuang et al. (2009), and Chuang & Kazhdan (2015).
    """
    order_i = int(operator_order)
    if order_i not in (-1, 0, 1):
        raise ValueError(
            f"operator_order must be -1, 0, or +1, got {operator_order!r}"
        )
    if order_i == 0:
        cyc: CycleMode = (
            "wcycle" if (int(n_levels_est) >= 3 or bool(is_non_normal)) else "vcycle"
        )
        return OctreeMultigridConfig(
            basis="box_legendre",
            sheet_split="auto",
            smoother="list1_strong_coupling",
            strong_coupling_tol=0.2,
            cycle=cyc,
            poly_degree=poly_degree,
            max_leaf_nodes=max_leaf_nodes,
            max_bottom_dofs=max_bottom_dofs,
            min_coarse_levels=min_coarse_levels,
            use_compiled_c=use_compiled_c,
            n_threads=n_threads,
        )
    if order_i == -1:
        return OctreeMultigridConfig(
            basis="box_legendre",
            energy_orthonormal=True,
            sheet_split="auto",
            smoother="block_jacobi",
            cycle="symmetric_wcycle",
            symmetrize_operator=True,
            poly_degree=poly_degree,
            max_leaf_nodes=max_leaf_nodes,
            max_bottom_dofs=max_bottom_dofs,
            min_coarse_levels=min_coarse_levels,
            use_compiled_c=use_compiled_c,
            n_threads=n_threads,
        )
    return OctreeMultigridConfig(
        basis="trilinear_hat",
        sheet_split="auto",
        smoother="vertex_sheet_block",
        cycle="symmetric_vcycle",
        symmetrize_operator=True,
        poly_degree=poly_degree,
        max_leaf_nodes=max_leaf_nodes,
        max_bottom_dofs=max_bottom_dofs,
        min_coarse_levels=min_coarse_levels,
        use_compiled_c=use_compiled_c,
        n_threads=n_threads,
    )


@dataclass
class OrthonormalBoxLevel:
    """Per-level orthonormal bases, sparse List-1/List-2 blocks, and smoothers.

    Indexing matches :class:`~volumential.tree.occupied.OccupiedBoxTree`:
    ``level = 0`` is the finest compressed box level (one box per occupied leaf
    box, with ``r_pad`` modal DOFs per box), and ``level = n_levels - 1`` is the
    coarsest bottom level.
    """

    level: int
    n_boxes: int
    r_pad: int
    ranks: np.ndarray
    dof_starts: np.ndarray
    dof_ends: np.ndarray
    total_dofs: int
    # Transfer from this level's children (level - 1) to this level:
    # For level > 0: shape (n_children, r_pad_parent, r_pad_child)
    transfer_to_parent: np.ndarray | None
    # Skeleton geometry & moments for O(N) List-2 evaluation
    s_pad: int
    skel_counts: np.ndarray
    skel_coords: np.ndarray
    monopole_m: np.ndarray
    dipole_m: np.ndarray
    # Sparse List-1 and List-2 operator blocks: shape (n_pairs, r_pad, r_pad)
    list1_tgt: np.ndarray
    list1_src: np.ndarray
    list1_blocks: np.ndarray
    list2_tgt: np.ndarray
    list2_src: np.ndarray
    list2_blocks: np.ndarray
    # Compiled SciPy BSR views for O(N) C++-speed matvecs & transfers
    list1_bsr: sps.bsr_matrix
    list2_bsr: sps.bsr_matrix
    restrict_bsr: sps.bsr_matrix | None
    prolong_bsr: sps.bsr_matrix | None
    # Exact per-box diagonal smoother inverses: shape (n_boxes, r_pad, r_pad)
    diag_box_inv: np.ndarray
    # Scalar diagonal smoother inverses: shape (n_boxes, r_pad)
    diag_scalar_inv: np.ndarray
    # Diagonal blocks for symmetric Gauss-Seidel: shape (n_boxes, r_pad, r_pad)
    diag_blocks: np.ndarray
    # Lower/upper List-1 off-diagonal blocks grouped by target box for block GS
    gs_lower: tuple[tuple[tuple[int, np.ndarray], ...], ...] = ()
    gs_upper: tuple[tuple[tuple[int, np.ndarray], ...], ...] = ()
    # Overlapping 1-ring or selective List-1 Schwarz smoother data
    schwarz_mode: Literal["as", "ras"] = "ras"
    schwarz_patches: tuple[tuple[np.ndarray, np.ndarray], ...] = ()
    schwarz_inv_blocks: tuple[np.ndarray, ...] = ()
    schwarz_ov_scale: np.ndarray | None = None
    coupled_box_mask: np.ndarray | None = None
    # Exact skeleton-space M2M/M2L/L2L data for non-L2-orthonormal bases
    # (trilinear_hat & energy_orthonormal) so Galerkin nesting holds to <1e-15
    monopole_src_m: np.ndarray | None = None
    curl_m: np.ndarray | None = None
    rank1_v: np.ndarray | None = None
    skel_restrict_bsr: sps.bsr_matrix | None = None
    skel_prolong_bsr: sps.bsr_matrix | None = None
    list2_skel_sl_bsr: sps.bsr_matrix | None = None
    list2_skel_dl_bsr: tuple[sps.bsr_matrix, ...] | None = None
    vec_mono_m: np.ndarray | None = None
    vec_mono_src_m: np.ndarray | None = None
    list2_skel_vec_sl_bsr: tuple[tuple[sps.bsr_matrix, ...], ...] | None = None
    list2_adj_csr: sps.csr_matrix | None = None
    exact_dense_op: np.ndarray | None = None


@dataclass
class TrilinearHatLevel:
    """One level of a continuous :math:`C^0(\\Gamma) \\subset H^{+1/2}(\\Gamma)`
    octree/quadtree multilinear-hat hierarchy with optional local surface-sheet
    splitting (extending Chuang et al. 2009 and Chuang & Kazhdan 2015).

    Vertex DOFs live on sheet-tagged integer corners ``(v, s)`` of occupied
    boxes at ``level`` (collapsing to one DOF per geometric corner on smooth
    single-sheet regions and splitting into :math:`k_v > 1` independent sheet
    DOFs across close gaps or narrow ligaments). Prolongation ``prolong_v``
    uses the exact ``1, 1/2, 1/4, 1/8`` dyadic stencil strictly within
    connected sheets, and ``near_csr = E^T A_{\\mathrm{List1}}^{\\mathrm{box}} E``
    supplies the exact diagonal, sparse near-field matrix, and coupled
    per-vertex :math:`k_v \\times k_v` sheet blocks for cheap Jacobi,
    vertex-sheet-block, and point symmetric Gauss--Seidel smoothers without
    overlapping Schwarz.
    """

    level: int
    n_boxes: int
    n_verts: int
    n_corners: int
    vert_coords: np.ndarray
    box_vert_ids: np.ndarray
    e_mat: sps.csr_matrix
    e_mat_t: sps.csr_matrix
    prolong_v: sps.csr_matrix | None
    restrict_v: sps.csr_matrix | None
    near_csr: sps.csr_matrix
    diag_vals: np.ndarray
    diag_inv: np.ndarray
    # Cached contiguous CSR views for fast compiled C99 point Gauss-Seidel
    near_indptr: np.ndarray
    near_indices: np.ndarray
    near_data: np.ndarray
    # Coupled per-vertex k_v x k_v SPD sheet-block smoother data
    r_pad: int = 8
    vertex_sheet_groups: tuple[np.ndarray, ...] = ()
    vertex_sheet_inv_blocks: tuple[np.ndarray, ...] = ()
    unsplit_vert_idx: np.ndarray | None = None
    unsplit_diag_inv: np.ndarray | None = None
    n_split_verts: int = 0
    max_sheets_per_vert: int = 1
    # Packed contiguous views for compiled C99 vertex_sheet_block smoother
    vs_unsplit_idx_i32: np.ndarray | None = None
    vs_split_grp_offsets: np.ndarray | None = None
    vs_split_grp_vids: np.ndarray | None = None
    vs_split_inv_offsets: np.ndarray | None = None
    vs_split_inv_data: np.ndarray | None = None


@dataclass(frozen=True)
class OctreeMultigridStats:
    """Setup timing, hierarchy profile, and exact algebraic diagnostics."""

    n_fine_dofs: int
    n_coarse_levels: int
    level_n_boxes: tuple[int, ...]
    level_n_dofs: tuple[int, ...]
    level_n_list1_pairs: tuple[int, ...]
    level_n_list2_pairs: tuple[int, ...]
    bottom_dofs: int
    dof_reduction_ratio: float
    tree_setup_ms: float
    basis_setup_ms: float
    near_project_ms: float
    list2_setup_ms: float
    bottom_lu_ms: float
    smoother_setup_ms: float
    total_setup_ms: float
    orthonormality_max_err: float
    galerkin_nesting_err: float
    coarse_storage_mb: float
    n_sheet_split_boxes: tuple[int, ...] = ()
    max_sheets_per_box: tuple[int, ...] = ()
    sheet_split_counts_by_level: tuple[dict[int, int], ...] = ()
    sheet_split_mode_used: str = "off"
    compiled_c_used: bool = False
    basis_kind: str = "box_legendre"
    leaf_coupled_box_fraction: float = 0.0
    level_coupled_box_fractions: tuple[float, ...] = ()
    energy_orthonormal_max_err: float = 0.0
    max_skel_interp_entry: float = 0.0


def _partition_normal_sheets(
    normals_arr: np.ndarray,
    *,
    threshold: float = -0.3,
    max_splits: int = 2,
) -> list[np.ndarray]:
    """Partition unit normal vectors into coherent hemisphere/quadrant sheets.

    Whenever a group contains opposite-facing normals
    (``min(n_i . n_j) < threshold``), splits the group via deterministic
    spherical 2-means seeded by the most anti-parallel normal pair. Repeats up
    to ``max_splits`` rounds so parallel gaps and flat ribbons split into 2
    sheets while circular thin cross-sections split into up to 4 quadrants.
    """
    m = int(normals_arr.shape[0])
    if m <= 1:
        return [np.arange(m, dtype=np.int64)]
    norms = np.linalg.norm(normals_arr, axis=1, keepdims=True)
    u_nrm = normals_arr / np.maximum(norms, 1e-30)

    groups: list[np.ndarray] = [np.arange(m, dtype=np.int64)]
    for _ in range(int(max_splits)):
        next_groups: list[np.ndarray] = []
        changed = False
        for g in groups:
            if g.size < 2:
                next_groups.append(g)
                continue
            ng = u_nrm[g]
            mean_n = np.sum(ng, axis=0)
            mean_norm = float(np.linalg.norm(mean_n))
            if mean_norm > 1e-14:
                cos_cap = (
                    math.sqrt(max(0.0, 0.5 * (1.0 + float(threshold)))) + 1e-12
                )
                if float(np.min(ng @ (mean_n / mean_norm))) >= cos_cap:
                    next_groups.append(g)
                    continue
            dots = ng @ ng.T
            flat_min = int(np.argmin(dots))
            i0, j0 = divmod(flat_min, int(g.size))
            if float(dots[i0, j0]) >= float(threshold):
                next_groups.append(g)
                continue

            c0 = ng[i0].copy()
            c1 = ng[j0].copy()
            mask = np.ones(g.size, dtype=bool)
            for _it in range(6):
                d0 = ng @ c0
                d1 = ng @ c1
                new_mask = d0 >= d1
                if not np.any(new_mask) or np.all(new_mask):
                    break
                if _it > 0 and np.array_equal(new_mask, mask):
                    break
                mask = new_mask
                m0 = np.sum(ng[mask], axis=0)
                m1 = np.sum(ng[~mask], axis=0)
                n0 = float(np.linalg.norm(m0))
                n1 = float(np.linalg.norm(m1))
                if n0 > 1e-14:
                    c0 = m0 / n0
                if n1 > 1e-14:
                    c1 = m1 / n1

            if not np.any(mask) or np.all(mask):
                next_groups.append(g)
                continue

            g0 = g[mask]
            g1 = g[~mask]
            # Canonical deterministic ordering
            diff_c = c0 - c1
            lead = int(np.argmax(np.abs(diff_c)))
            if float(diff_c[lead]) < 0.0:
                g0, g1 = g1, g0
            next_groups.append(g0)
            next_groups.append(g1)
            changed = True
        groups = next_groups
        if not changed:
            break
    return groups


@dataclass
class _LocalSheetMeta:
    """Per-sheet modal slice, Legendre moments, and connectivity state."""

    col_start: int
    col_end: int
    m_poly: np.ndarray
    mean_nrm: np.ndarray
    w_sum: float
    elem_ids: frozenset[int] = frozenset()
    boundary_elem_ids: frozenset[int] = frozenset()
    comp_id: int = -1
    node_idx: np.ndarray | None = None
    spacing: float = 0.0
    dn_cap: float = math.inf


def _prefilter_entity_neighbors_csr(
    entity_neighbors: Sequence[Sequence[int]],
    entity_normals: np.ndarray | None,
    crease_cos: float,
) -> tuple[Sequence[Sequence[int]], np.ndarray, np.ndarray]:
    """Pre-filter mesh entity adjacency by crease alignment into tuple + CSR.

    Returns ``(filtered_neighbors, indptr_i32, indices_i32)`` while avoiding
    per-edge Python loops on large meshes.
    """
    n_ent = len(entity_neighbors)
    deg = np.fromiter(
        (len(nbrs) for nbrs in entity_neighbors), dtype=np.int64, count=n_ent
    )
    tot_e = int(np.sum(deg))
    if tot_e == 0:
        empty_t = tuple(() for _ in range(n_ent))
        return (
            empty_t,
            np.zeros(n_ent + 1, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
        )
    dst_e = np.fromiter(
        (int(nb) for nbrs in entity_neighbors for nb in nbrs),
        dtype=np.int32,
        count=tot_e,
    )
    if entity_normals is None:
        indptr = np.zeros(n_ent + 1, dtype=np.int32)
        np.cumsum(deg, out=indptr[1:])
        nbrs_t = (
            entity_neighbors
            if (
                isinstance(entity_neighbors, tuple)
                and (n_ent == 0 or isinstance(entity_neighbors[0], tuple))
            )
            else tuple(tuple(int(nb) for nb in r) for r in entity_neighbors)
        )
        return nbrs_t, indptr, np.ascontiguousarray(dst_e, dtype=np.int32)
    src_e = np.repeat(np.arange(n_ent, dtype=np.int64), deg)
    dots = np.einsum("ij,ij->i", entity_normals[src_e], entity_normals[dst_e])
    keep = dots >= float(crease_cos)
    if bool(np.all(keep)):
        indptr = np.zeros(n_ent + 1, dtype=np.int32)
        np.cumsum(deg, out=indptr[1:])
        nbrs_t = (
            entity_neighbors
            if (
                isinstance(entity_neighbors, tuple)
                and (n_ent == 0 or isinstance(entity_neighbors[0], tuple))
            )
            else tuple(tuple(int(nb) for nb in r) for r in entity_neighbors)
        )
        return nbrs_t, indptr, np.ascontiguousarray(dst_e, dtype=np.int32)
    kept_src = src_e[keep]
    kept_dst = np.ascontiguousarray(dst_e[keep], dtype=np.int32)
    counts = np.bincount(kept_src, minlength=n_ent)
    indptr = np.zeros(n_ent + 1, dtype=np.int32)
    np.cumsum(counts, out=indptr[1:])
    dst_list = kept_dst.tolist()
    ip_list = indptr.tolist()
    nbrs_out = tuple(
        tuple(dst_list[ip_list[i] : ip_list[i + 1]]) for i in range(n_ent)
    )
    return nbrs_out, indptr, kept_dst


def _prefilter_entity_neighbors(
    entity_neighbors: Sequence[Sequence[int]],
    entity_normals: np.ndarray | None,
    crease_cos: float,
) -> Sequence[Sequence[int]]:
    """Pre-filter mesh entity adjacency by crease normal alignment once.

    Eliminates millions of repeated Python ``np.dot`` calls during leaf sheet
    BFS, upward child-sheet merging, and sheet-split vertex connectivity.
    """
    return _prefilter_entity_neighbors_csr(
        entity_neighbors, entity_normals, crease_cos
    )[0]


def _compute_boundary_entities(
    elem_ids: frozenset[int],
    filtered_neighbors: Sequence[Sequence[int]] | None,
    straddling_entities: frozenset[int] = frozenset(),
) -> frozenset[int]:
    """Return subset of ``elem_ids`` adjacent to entities outside the sheet."""
    if not elem_ids or filtered_neighbors is None:
        return elem_ids
    b_ids: list[int] = []
    for e_id in elem_ids:
        if e_id in straddling_entities:
            b_ids.append(e_id)
            continue
        for nb in filtered_neighbors[e_id]:
            if nb not in elem_ids:
                b_ids.append(e_id)
                break
    return frozenset(b_ids)


def _compute_element_normals(
    node_elem: np.ndarray,
    normals: np.ndarray,
    weights: np.ndarray,
    n_elems: int,
) -> np.ndarray:
    """Compute area-weighted unit normal vector for each mesh element."""
    dim = int(normals.shape[1])
    acc = np.zeros((n_elems, dim), dtype=np.float64)
    wn = normals * weights[:, None]
    np.add.at(acc, node_elem, wn)
    norms = np.linalg.norm(acc, axis=1, keepdims=True)
    # Fallback for any zero-weight element
    zero_mask = norms[:, 0] <= 1e-30
    if np.any(zero_mask):
        np.add.at(acc, node_elem, normals)
        norms = np.linalg.norm(acc, axis=1, keepdims=True)
    return acc / np.maximum(norms, 1e-30)


def _refine_component_normal_wrap(
    g_idx: np.ndarray,
    normals_loc: np.ndarray | None,
    *,
    normal_threshold: float,
    max_splits: int,
) -> list[np.ndarray]:
    """Split a connected sheet only when it wraps around opposite normals."""
    if normals_loc is None or g_idx.size < 2:
        return [g_idx]
    sub = _partition_normal_sheets(
        normals_loc[g_idx], threshold=normal_threshold, max_splits=max_splits
    )
    if len(sub) <= 1:
        return [g_idx]
    return [g_idx[sg] for sg in sub]


def _partition_mesh_topology_sheets(
    orig_idx: np.ndarray,
    normals_loc: np.ndarray | None,
    *,
    node_elem: np.ndarray | None,
    element_neighbors: Sequence[Sequence[int]] | None,
    elem_normals: np.ndarray | None,
    node_neighbors: Sequence[Sequence[int]] | None,
    surface_component_ids: np.ndarray | None,
    crease_cos: float,
    normal_threshold: float,
    max_splits: int,
) -> list[tuple[np.ndarray, frozenset[int], int]]:
    """Partition leaf-box nodes into topological surface sheets via box-local BFS.

    Uses element-level adjacency (when ``node_elem`` and ``element_neighbors``
    are provided) or direct node-level adjacency (``node_neighbors``),
    respecting optional ``surface_component_ids`` and crease angle threshold
    ``crease_cos``. Any connected sheet that still wraps around opposite
    normals (``n_i . n_j < normal_threshold``) is further split so thin
    closed tubes and ribbons separate cleanly.

    Returns a list of ``(local_node_indices, entity_id_set, comp_id)``.
    """
    m = int(orig_idx.size)
    if m == 0:
        return []
    u_nrm: np.ndarray | None = None
    if normals_loc is not None:
        norms = np.linalg.norm(normals_loc, axis=1, keepdims=True)
        u_nrm = normals_loc / np.maximum(norms, 1e-30)

    raw_components: list[tuple[np.ndarray, frozenset[int], int]] = []

    if node_elem is not None and element_neighbors is not None:
        e_loc = node_elem[orig_idx]
        elem_to_pos: dict[int, list[int]] = {}
        for pos in range(m):
            elem_to_pos.setdefault(int(e_loc[pos]), []).append(pos)
        local_elems = sorted(elem_to_pos.keys())
        local_set = set(local_elems)

        comp_of_elem: dict[int, int] = {}
        if surface_component_ids is not None:
            for e_id, pos_l in elem_to_pos.items():
                comp_of_elem[e_id] = int(surface_component_ids[orig_idx[pos_l[0]]])

        visited_e: set[int] = set()
        for e0 in local_elems:
            if e0 in visited_e:
                continue
            visited_e.add(e0)
            queue = [e0]
            comp_elems: list[int] = []
            c0 = comp_of_elem.get(e0, -1)
            while queue:
                ec = queue.pop()
                comp_elems.append(ec)
                for en in element_neighbors[ec]:
                    en_i = int(en)
                    if en_i in visited_e or en_i not in local_set:
                        continue
                    if surface_component_ids is not None and (
                        comp_of_elem.get(en_i, -1) != c0
                    ):
                        continue
                    if elem_normals is not None:
                        dot_e = float(np.dot(elem_normals[ec], elem_normals[en_i]))
                        if dot_e < crease_cos:
                            continue
                    visited_e.add(en_i)
                    queue.append(en_i)
            pos_all: list[int] = []
            for ec in comp_elems:
                pos_all.extend(elem_to_pos[ec])
            pos_all.sort()
            raw_components.append(
                (np.asarray(pos_all, dtype=np.int64), frozenset(comp_elems), c0)
            )
    elif node_neighbors is not None:
        orig_to_pos: dict[int, int] = {
            int(orig_idx[pos]): pos for pos in range(m)
        }
        visited_n = np.zeros(m, dtype=bool)
        for p0 in range(m):
            if visited_n[p0]:
                continue
            visited_n[p0] = True
            queue = [p0]
            comp_pos: list[int] = []
            c0 = (
                int(surface_component_ids[orig_idx[p0]])
                if surface_component_ids is not None
                else -1
            )
            while queue:
                pc = queue.pop()
                comp_pos.append(pc)
                gc = int(orig_idx[pc])
                for gn in node_neighbors[gc]:
                    pn = orig_to_pos.get(int(gn))
                    if pn is None or visited_n[pn]:
                        continue
                    if surface_component_ids is not None and (
                        int(surface_component_ids[int(gn)]) != c0
                    ):
                        continue
                    if (
                        u_nrm is not None
                        and float(np.dot(u_nrm[pc], u_nrm[pn])) < crease_cos
                    ):
                        continue
                    visited_n[pn] = True
                    queue.append(pn)
            comp_pos.sort()
            pos_arr = np.asarray(comp_pos, dtype=np.int64)
            ent_set = frozenset(int(orig_idx[i]) for i in comp_pos)
            raw_components.append((pos_arr, ent_set, c0))
    elif surface_component_ids is not None:
        c_loc = surface_component_ids[orig_idx]
        for cid in np.unique(c_loc):
            pos_arr = np.nonzero(c_loc == cid)[0].astype(np.int64)
            raw_components.append((pos_arr, frozenset(), int(cid)))
    else:
        raw_components.append((np.arange(m, dtype=np.int64), frozenset(), -1))

    # Refine any single topological component that wraps around opposite normals
    out: list[tuple[np.ndarray, frozenset[int], int]] = []
    for pos_arr, ent_set, cid in raw_components:
        sub_groups = _refine_component_normal_wrap(
            pos_arr,
            u_nrm,
            normal_threshold=normal_threshold,
            max_splits=max_splits,
        )
        if len(sub_groups) == 1:
            out.append((pos_arr, ent_set, cid))
        else:
            for sg in sub_groups:
                if node_elem is not None and element_neighbors is not None:
                    sg_ent = frozenset(int(node_elem[orig_idx[i]]) for i in sg)
                elif node_neighbors is not None:
                    sg_ent = frozenset(int(orig_idx[i]) for i in sg)
                else:
                    sg_ent = ent_set
                out.append((sg, sg_ent, cid))

    out.sort(key=lambda item: int(item[0][0]) if item[0].size > 0 else -1)
    return out


def _partition_point_cloud_6d_sheets(
    coords_loc: np.ndarray,
    normals_loc: np.ndarray,
    box_extent: float,
    *,
    cos_tol: float = 0.5,
    normal_threshold: float = -0.3,
    max_splits: int = 2,
) -> tuple[list[np.ndarray], float, float]:
    """Partition leaf-box point cloud into local sheets via a 6D ``(x, n)`` graph.

    Connects nodes ``(i, j)`` inside a leaf box iff they are spatially local,
    normal-aligned (``n_i . n_j > cos_tol``), and midpoint-normal coplanar
    (automatically detecting stacked parallel or concentric sheets with
    identical outward normals via steep normal-aligned pairs).

    Returns ``(sheet_groups, est_local_spacing, est_dn_cap)``.
    """
    m = int(coords_loc.shape[0])
    if m <= 1:
        return [np.arange(m, dtype=np.int64)], float(box_extent), math.inf

    norms = np.linalg.norm(normals_loc, axis=1, keepdims=True)
    u_nrm = normals_loc / np.maximum(norms, 1e-30)

    diff = coords_loc[None, :, :] - coords_loc[:, None, :]
    dist = np.linalg.norm(diff, axis=-1)
    cdot = np.clip(u_nrm @ u_nrm.T, -1.0, 1.0)
    nsum = u_nrm[:, None, :] + u_nrm[None, :, :]
    nnorm = np.linalg.norm(nsum, axis=-1, keepdims=True)
    nmid = nsum / np.maximum(nnorm, 1e-12)
    dn = np.abs(np.sum(diff * nmid, axis=-1))
    emid = dn / np.maximum(dist, 1e-30)

    eye_mask = ~np.eye(m, dtype=bool)
    aligned = (cdot > float(cos_tol)) & eye_mask

    # Detect normal-stacked sheets (parallel/concentric shells with n_i . n_j ~ +1)
    stacked = aligned & (emid > 0.65) & (dist > 1e-12)
    dn_cap = math.inf
    if np.any(stacked):
        stacked_dn = np.where(stacked, dn, np.inf)
        min_per_node = np.min(stacked_dn, axis=1)
        valid_gaps = min_per_node[np.isfinite(min_per_node)]
        if valid_gaps.size > 0:
            delta_est = float(np.percentile(valid_gaps, 25))
            dn_cap = 0.45 * delta_est

    # Tangent-plane coplanar & normal-aligned candidate edges
    valid = aligned & (emid <= 0.45)
    if math.isfinite(dn_cap):
        valid = valid & (dn <= dn_cap)

    valid_dist = np.where(valid, dist, np.inf)
    nn1 = np.min(valid_dist, axis=1)
    fin = nn1[np.isfinite(nn1)]
    if fin.size > 0:
        est_spacing = float(np.percentile(fin, 90))
        r_loc = min(0.75 * float(box_extent), max(3.0 * est_spacing, 1e-12))
    else:
        est_spacing = 0.25 * float(box_extent)
        r_loc = 0.5 * float(box_extent)

    adj = valid & (dist <= r_loc)
    adj = adj | adj.T

    visited = np.zeros(m, dtype=bool)
    groups: list[np.ndarray] = []
    for start in range(m):
        if visited[start]:
            continue
        visited[start] = True
        stack = [start]
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            nbrs = np.nonzero(adj[u] & (~visited))[0]
            for v in nbrs:
                vi = int(v)
                visited[vi] = True
                stack.append(vi)
        comp.sort()
        g = np.asarray(comp, dtype=np.int64)
        groups.extend(
            _refine_component_normal_wrap(
                g,
                u_nrm,
                normal_threshold=normal_threshold,
                max_splits=max_splits,
            )
        )

    groups.sort(key=lambda arr: int(arr[0]) if arr.size > 0 else -1)
    return groups, est_spacing, dn_cap


def _group_child_sheets_topology(
    child_entries: list[tuple[int, _LocalSheetMeta]],
    *,
    child_grid_coords: np.ndarray,
    child_centers: np.ndarray,
    child_box_extent: float,
    pts_p: np.ndarray,
    nrms_p: np.ndarray | None,
    has_mesh_adj: bool,
    entity_neighbors: Sequence[Sequence[int]] | None,
    entity_normals: np.ndarray | None,
    has_comp_ids: bool,
    crease_cos: float,
    normal_threshold: float,
    max_splits: int,
) -> list[np.ndarray]:
    """Merge sibling child sheets into connected parent sheets.

    Two child sheets merge inside a parent box ONLY when they lie in distinct
    child boxes and connect across the shared child-box boundary via mesh
    adjacency (or 6D boundary proximity + aligned-normal coplanarity for point
    clouds). Sheets that were already disconnected inside a child box or belong
    to disjoint surface components are never fused.
    """
    n_ent = len(child_entries)
    if n_ent <= 1:
        return [np.arange(n_ent, dtype=np.int64)]

    adj_list: list[set[int]] = [set() for _ in range(n_ent)]

    if has_mesh_adj and entity_neighbors is not None:
        # O(sum |dE_c| * deg) cross-child-face mesh adjacency on boundary entities
        ent_to_sheets: dict[int, list[int]] = {}
        b_sets: list[frozenset[int]] = []
        for ei, (_, meta) in enumerate(child_entries):
            be = meta.boundary_elem_ids if meta.boundary_elem_ids else meta.elem_ids
            b_sets.append(be)
            for ent_id in be:
                ent_to_sheets.setdefault(ent_id, []).append(ei)

        for ei, (ci, meta_i) in enumerate(child_entries):
            for ent_id in b_sets[ei]:
                # Shared straddling element across child-box boundary
                for ej in ent_to_sheets.get(ent_id, ()):
                    if ej <= ei:
                        continue
                    cj, meta_j = child_entries[ej]
                    if cj == ci:
                        continue
                    if has_comp_ids and meta_i.comp_id != meta_j.comp_id:
                        continue
                    adj_list[ei].add(ej)
                    adj_list[ej].add(ei)
                # Touching neighbor elements across child-box boundary
                for nb_ent in entity_neighbors[ent_id]:
                    targets = ent_to_sheets.get(nb_ent)
                    if not targets:
                        continue
                    if entity_normals is not None:
                        dot_e = float(
                            np.dot(entity_normals[ent_id], entity_normals[nb_ent])
                        )
                        if dot_e < crease_cos:
                            continue
                    for ej in targets:
                        if ej == ei:
                            continue
                        cj, meta_j = child_entries[ej]
                        if cj == ci:
                            continue
                        if has_comp_ids and meta_i.comp_id != meta_j.comp_id:
                            continue
                        adj_list[ei].add(ej)
                        adj_list[ej].add(ei)
    elif nrms_p is not None:
        # Point-cloud 6D boundary-strip continuity check across sibling faces
        parent_dn_cap = min((m.dn_cap for _, m in child_entries), default=math.inf)
        # Also detect newly visible normal-stacked sheets across child boundaries
        # if no finite dn_cap was inherited yet
        dim = int(pts_p.shape[1])
        for ei in range(n_ent):
            ci, meta_i = child_entries[ei]
            idx_i = meta_i.node_idx
            if idx_i is None or idx_i.size == 0:
                continue
            for ej in range(ei + 1, n_ent):
                cj, meta_j = child_entries[ej]
                if cj == ci:
                    continue
                if has_comp_ids and meta_i.comp_id != meta_j.comp_id:
                    continue
                idx_j = meta_j.node_idx
                if idx_j is None or idx_j.size == 0:
                    continue

                sp_max = max(meta_i.spacing, meta_j.spacing, 1e-12)
                r_merge = min(0.75 * float(child_box_extent), 3.0 * sp_max)

                # Filter to boundary strip along shared child-box planes
                g_diff = child_grid_coords[ci] != child_grid_coords[cj]
                xi = pts_p[idx_i]
                xj = pts_p[idx_j]
                mask_i = np.ones(idx_i.size, dtype=bool)
                mask_j = np.ones(idx_j.size, dtype=bool)
                for ax in range(dim):
                    if g_diff[ax]:
                        mid_ax = 0.5 * (
                            float(child_centers[ci, ax])
                            + float(child_centers[cj, ax])
                        )
                        mask_i &= np.abs(xi[:, ax] - mid_ax) <= r_merge
                        mask_j &= np.abs(xj[:, ax] - mid_ax) <= r_merge
                if not np.any(mask_i) or not np.any(mask_j):
                    continue

                si = idx_i[mask_i]
                sj = idx_j[mask_j]
                # Cap extreme strip sizes deterministically for O(1) cost
                if si.size > 128:
                    si = si[np.linspace(0, si.size - 1, 128, dtype=np.int64)]
                if sj.size > 128:
                    sj = sj[np.linspace(0, sj.size - 1, 128, dtype=np.int64)]

                pi = pts_p[si]
                pj = pts_p[sj]
                ni_raw = nrms_p[si]
                nj_raw = nrms_p[sj]
                ni = ni_raw / np.maximum(
                    np.linalg.norm(ni_raw, axis=1, keepdims=True), 1e-30
                )
                nj = nj_raw / np.maximum(
                    np.linalg.norm(nj_raw, axis=1, keepdims=True), 1e-30
                )

                diff = pj[None, :, :] - pi[:, None, :]
                dist = np.linalg.norm(diff, axis=-1)
                close = dist <= r_merge
                if not np.any(close):
                    continue
                cdot = np.clip(ni @ nj.T, -1.0, 1.0)
                nsum = ni[:, None, :] + nj[None, :, :]
                nnorm = np.linalg.norm(nsum, axis=-1, keepdims=True)
                nmid = nsum / np.maximum(nnorm, 1e-12)
                dn = np.abs(np.sum(diff * nmid, axis=-1))
                emid = dn / np.maximum(dist, 1e-30)

                pair_cap = min(meta_i.dn_cap, meta_j.dn_cap, parent_dn_cap)
                stacked_pair = close & (cdot > crease_cos) & (emid > 0.65) & (
                    dist > 1e-12
                )
                if np.any(stacked_pair):
                    pair_stack_cap = 0.45 * float(
                        np.percentile(dn[stacked_pair], 25)
                    )
                    pair_cap = min(pair_cap, pair_stack_cap)
                ok = close & (cdot > crease_cos) & (emid <= 0.45)
                if math.isfinite(pair_cap):
                    ok = ok & (dn <= pair_cap)
                if np.any(ok):
                    adj_list[ei].add(ej)
                    adj_list[ej].add(ei)
    elif has_comp_ids:
        # Component IDs only (without normals or mesh adjacency): merge matching IDs
        for ei in range(n_ent):
            ci, meta_i = child_entries[ei]
            for ej in range(ei + 1, n_ent):
                cj, meta_j = child_entries[ej]
                if cj != ci and meta_i.comp_id == meta_j.comp_id:
                    adj_list[ei].add(ej)
                    adj_list[ej].add(ei)

    # BFS connected components of child sheets
    visited = np.zeros(n_ent, dtype=bool)
    groups: list[np.ndarray] = []
    cs_nrms = (
        np.vstack([m.mean_nrm for _, m in child_entries])
        if nrms_p is not None
        else None
    )
    for start in range(n_ent):
        if visited[start]:
            continue
        visited[start] = True
        stack = [start]
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj_list[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        comp.sort()
        g = np.asarray(comp, dtype=np.int64)
        # Never allow a merged coarse sheet to wrap around opposite normals
        if cs_nrms is not None and g.size >= 2:
            sub_g = _partition_normal_sheets(
                cs_nrms[g], threshold=normal_threshold, max_splits=max_splits
            )
            for sg in sub_g:
                groups.append(g[sg])
        else:
            groups.append(g)

    groups.sort(key=lambda arr: int(arr[0]) if arr.size > 0 else -1)
    return groups


def _safe_ras_own_rows(
    mat: np.ndarray, own_start: int, own_end: int
) -> np.ndarray:
    """Compute ``inv(mat)[own_start:own_end, :]`` via LU solve on ``mat.T``."""
    n = mat.shape[0]
    n_own = own_end - own_start
    if n == 0 or n_own <= 0:
        return np.zeros((max(n_own, 0), n), dtype=mat.dtype)
    rhs = np.zeros((n, n_own), dtype=mat.dtype)
    rhs[own_start:own_end, :] = np.eye(n_own, dtype=mat.dtype)
    try:
        sol = sla.solve(mat.T, rhs, check_finite=False)
        if np.all(np.isfinite(sol)):
            return np.ascontiguousarray(sol.T)
    except sla.LinAlgError:
        pass
    inv = np.asarray(sla.pinv(mat, rtol=1e-12, check_finite=False))
    return np.ascontiguousarray(inv[own_start:own_end, :])


def _batch_ras_own_rows(
    mats: Sequence[np.ndarray],
    own_slices: Sequence[tuple[int, int]],
    *,
    use_compiled_c: bool = True,
    n_threads: int = 0,
) -> list[np.ndarray]:
    """Compute ``inv(mat)[o0:o1, :]`` for a batch of patches via C99+OpenMP."""
    n_p = len(mats)
    if n_p == 0:
        return []
    is_real_f64 = all(
        (not np.iscomplexobj(m)) and m.ndim == 2 and m.shape[0] == m.shape[1]
        for m in mats
    )
    lib_c = _get_mg_compiled_lib() if (use_compiled_c and is_real_f64) else None
    if lib_c is not None and n_p >= 2:
        sizes = np.array([int(m.shape[0]) for m in mats], dtype=np.int64)
        own_s = np.array([int(sl[0]) for sl in own_slices], dtype=np.int64)
        own_e = np.array([int(sl[1]) for sl in own_slices], dtype=np.int64)
        n_owns = np.maximum(own_e - own_s, 0)
        in_offs = np.zeros(n_p, dtype=np.int64)
        out_offs = np.zeros(n_p, dtype=np.int64)
        if n_p > 1:
            np.cumsum(sizes[:-1] * sizes[:-1], out=in_offs[1:])
            np.cumsum(n_owns[:-1] * sizes[:-1], out=out_offs[1:])
        tot_in = int(np.sum(sizes * sizes))
        tot_out = int(np.sum(n_owns * sizes))
        in_flat = np.empty(max(1, tot_in), dtype=np.float64)
        for p, m in enumerate(mats):
            sz = int(sizes[p])
            if sz > 0:
                o0 = int(in_offs[p])
                in_flat[o0 : o0 + sz * sz] = np.ascontiguousarray(
                    m, dtype=np.float64
                ).ravel()
        out_flat = np.empty(max(1, tot_out), dtype=np.float64)
        flags = np.zeros(n_p, dtype=np.int32)
        lib_c.mg_batch_ras_own_rows_f64(
            int(n_p),
            _mg_as_i64_ptr(sizes),
            _mg_as_i64_ptr(own_s),
            _mg_as_i64_ptr(own_e),
            _mg_as_i64_ptr(in_offs),
            _mg_as_i64_ptr(out_offs),
            _mg_as_f64_ptr(in_flat),
            _mg_as_f64_ptr(out_flat),
            _mg_as_i32_ptr(flags),
            int(n_threads),
        )
        out: list[np.ndarray] = []
        for p, m in enumerate(mats):
            sz = int(sizes[p])
            no = int(n_owns[p])
            if sz == 0 or no == 0:
                out.append(np.zeros((no, sz), dtype=np.float64))
            elif int(flags[p]) == 0:
                o0 = int(out_offs[p])
                out.append(out_flat[o0 : o0 + no * sz].reshape(no, sz).copy())
            else:
                out.append(_safe_ras_own_rows(m, int(own_s[p]), int(own_e[p])))
        return out
    return [
        _safe_ras_own_rows(m, sl[0], sl[1])
        for m, sl in zip(mats, own_slices, strict=True)
    ]


def _safe_invert_small_block(
    mat: np.ndarray, *, symmetrize: bool = False
) -> np.ndarray:
    """Invert a small dense block with SVD pseudoinverse fallback if singular."""
    if mat.shape[0] == 0:
        return np.zeros_like(mat)
    work = 0.5 * (mat + mat.T) if (symmetrize and not np.iscomplexobj(mat)) else mat
    try:
        inv = sla.inv(work, check_finite=False)
        if np.all(np.isfinite(inv)):
            if symmetrize and not np.iscomplexobj(inv):
                return 0.5 * (inv + inv.T)
            return inv
    except sla.LinAlgError:
        pass
    inv = np.asarray(sla.pinv(work, rtol=1e-12, check_finite=False))
    if symmetrize and not np.iscomplexobj(inv):
        return 0.5 * (inv + inv.T)
    return inv


def _safe_invert_spd_block(mat: np.ndarray) -> np.ndarray:
    """Invert a real symmetric block with Cholesky/spectral SPD guarantee."""
    if mat.shape[0] == 0:
        return np.zeros_like(mat)
    work = 0.5 * (mat + mat.T)
    try:
        cho = sla.cho_factor(work, lower=True, check_finite=False)
        inv = sla.cho_solve(
            cho, np.eye(work.shape[0], dtype=np.float64), check_finite=False
        )
        if np.all(np.isfinite(inv)):
            return 0.5 * (inv + inv.T)
    except sla.LinAlgError:
        pass
    eigvals, eigvecs = sla.eigh(work, check_finite=False)
    max_ev = float(np.max(np.abs(eigvals))) if eigvals.size > 0 else 1.0
    floor = max(1e-12 * max(max_ev, 1.0), 1e-15)
    safe_ev = np.maximum(eigvals, floor)
    inv = (eigvecs / safe_ev[None, :]) @ eigvecs.T
    return 0.5 * (inv + inv.T)


def _safe_invert_spd_pinv_block(
    mat: np.ndarray, *, rtol: float = 1e-11
) -> np.ndarray:
    """Return symmetric positive-semidefinite pseudoinverse of ``mat``.

    Drops eigenvalues below ``rtol * max_eig`` so rank-deficient bottom-level
    systems (e.g. empty corners in an embedded trilinear-hat hierarchy) yield
    a bounded, strictly symmetric positive-semidefinite coarse solver.
    """
    if mat.shape[0] == 0:
        return np.zeros_like(mat)
    work = 0.5 * (mat + mat.T)
    eigvals, eigvecs = sla.eigh(work, check_finite=False)
    max_ev = float(np.max(eigvals)) if eigvals.size > 0 else 0.0
    if max_ev <= 1e-30:
        return np.zeros_like(work)
    cutoff = max(float(rtol) * max_ev, 1e-15)
    inv_ev = np.where(eigvals > cutoff, 1.0 / np.maximum(eigvals, cutoff), 0.0)
    inv = (eigvecs * inv_ev[None, :]) @ eigvecs.T
    return 0.5 * (inv + inv.T)


def _safe_spd_cholesky_factor(mat: np.ndarray) -> np.ndarray:
    """Return lower-triangular ``L`` with ``L @ L.T == mat`` (SPD fallback)."""
    n = int(mat.shape[0])
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    work = 0.5 * (mat + mat.T)
    try:
        l_mat = sla.cholesky(work, lower=True, check_finite=False)
        if np.all(np.isfinite(l_mat)):
            return l_mat
    except sla.LinAlgError:
        pass
    eigvals, eigvecs = sla.eigh(work, check_finite=False)
    max_ev = float(np.max(np.abs(eigvals))) if eigvals.size > 0 else 1.0
    floor = max(1e-12 * max(max_ev, 1.0), 1e-15)
    safe_ev = np.maximum(eigvals, floor)
    spd = (eigvecs * safe_ev[None, :]) @ eigvecs.T
    spd = 0.5 * (spd + spd.T)
    return sla.cholesky(spd, lower=True, check_finite=False)


def _compute_block_norm(
    blk: np.ndarray, norm_kind: StrongCouplingNorm
) -> float:
    """Compute Frobenius or spectral operator norm of a dense block."""
    if blk.size == 0:
        return 0.0
    if norm_kind == "frobenius":
        return float(np.linalg.norm(blk, ord="fro"))
    return float(np.linalg.norm(blk, ord=2))


def _batch_invert_blocks(
    blocks: Sequence[np.ndarray],
    *,
    symmetrize: bool = False,
    use_compiled_c: bool = True,
    n_threads: int = 0,
) -> list[np.ndarray]:
    """Invert a sequence of small square blocks using compiled C99+OpenMP."""
    n_b = len(blocks)
    if n_b == 0:
        return []
    is_real_f64 = all(
        (not np.iscomplexobj(blk)) and blk.ndim == 2 and blk.shape[0] == blk.shape[1]
        for blk in blocks
    )
    lib_c = _get_mg_compiled_lib() if (use_compiled_c and is_real_f64) else None
    if lib_c is not None and n_b >= 4:
        sizes = np.array([int(blk.shape[0]) for blk in blocks], dtype=np.int64)
        offsets = np.zeros(n_b, dtype=np.int64)
        if n_b > 1:
            np.cumsum(sizes[:-1] * sizes[:-1], out=offsets[1:])
        tot = int(np.sum(sizes * sizes))
        in_flat = np.empty(max(1, tot), dtype=np.float64)
        for b, blk in enumerate(blocks):
            sz = int(sizes[b])
            if sz > 0:
                o0 = int(offsets[b])
                in_flat[o0 : o0 + sz * sz] = np.ascontiguousarray(
                    blk, dtype=np.float64
                ).ravel()
        out_flat = np.empty_like(in_flat)
        flags = np.zeros(n_b, dtype=np.int32)
        lib_c.mg_batch_invert_blocks_f64(
            int(n_b),
            _mg_as_i64_ptr(sizes),
            _mg_as_i64_ptr(offsets),
            _mg_as_f64_ptr(in_flat),
            _mg_as_f64_ptr(out_flat),
            _mg_as_i32_ptr(flags),
            1 if symmetrize else 0,
            int(n_threads),
        )
        out: list[np.ndarray] = []
        for b, blk in enumerate(blocks):
            sz = int(sizes[b])
            if sz == 0:
                out.append(np.zeros((0, 0), dtype=np.float64))
            elif int(flags[b]) == 0:
                o0 = int(offsets[b])
                inv_b = out_flat[o0 : o0 + sz * sz].reshape(sz, sz).copy()
                if symmetrize:
                    inv_b = 0.5 * (inv_b + inv_b.T)
                out.append(inv_b)
            else:
                out.append(
                    _safe_invert_spd_block(blk)
                    if symmetrize
                    else _safe_invert_small_block(blk, symmetrize=False)
                )
        return out
    return [
        _safe_invert_small_block(blk, symmetrize=symmetrize) for blk in blocks
    ]


def _apply_csr_gs_sweep(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    diag_inv: np.ndarray,
    rhs: np.ndarray,
    omega: float,
    direction: int,
    *,
    use_compiled_c: bool = True,
) -> np.ndarray:
    """Apply a forward (``+1``) or backward (``-1``) CSR point GS sweep."""
    n = int(rhs.shape[0])
    if n == 0:
        return np.zeros(0, dtype=rhs.dtype)
    if (
        use_compiled_c
        and not np.iscomplexobj(rhs)
        and not np.iscomplexobj(data)
    ):
        lib_c = _get_mg_compiled_lib()
        if lib_c is not None:
            r_c = np.ascontiguousarray(rhs, dtype=np.float64)
            u_c = np.zeros(n, dtype=np.float64)
            lib_c.mg_csr_gs_sweep_f64(
                int(n),
                _mg_as_i32_ptr(indptr),
                _mg_as_i32_ptr(indices),
                _mg_as_f64_ptr(data),
                _mg_as_f64_ptr(diag_inv),
                float(omega),
                int(direction),
                _mg_as_f64_ptr(r_c),
                _mg_as_f64_ptr(u_c),
            )
            return u_c
    u = np.zeros(n, dtype=rhs.dtype)
    rng_i = range(n) if direction >= 0 else range(n - 1, -1, -1)
    for i in rng_i:
        di = float(diag_inv[i])
        if di == 0.0:
            continue
        p0, p1 = int(indptr[i]), int(indptr[i + 1])
        acc = rhs[i]
        for p in range(p0, p1):
            j = int(indices[p])
            if (direction >= 0 and j < i) or (direction < 0 and j > i):
                acc = acc - data[p] * u[j]
        u[i] = omega * di * acc
    return u


def _slender_bottom_box_guard(
    pts: np.ndarray,
    cfg: OctreeMultigridConfig,
    base_max_bot_boxes: int,
) -> tuple[int, int]:
    """Adjust ``(max_bot_boxes, eff_max_bottom_dofs)`` for slender 3D bodies.

    When ``cfg.auto_bottom_dof_guard`` is enabled and the surface has high
    principal-axis aspect ratio (> 15), preserves enough bottom boxes along
    the slender axis so normal-aware sheet splitting does not over-coarsen
    long filaments while keeping the bottom dense LU tiny (<= 768 DOFs).
    """
    eff_bot_dofs = int(cfg.max_bottom_dofs)
    max_bot_boxes = int(base_max_bot_boxes)
    if not cfg.auto_bottom_dof_guard or pts.shape[0] < 32 or pts.shape[1] != 3:
        return max_bot_boxes, eff_bot_dofs
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    cov = (centered.T @ centered) / float(pts.shape[0])
    eigvals = np.maximum(sla.eigvalsh(cov, check_finite=False), 0.0)
    s_max = math.sqrt(float(eigvals[-1]))
    s_min = math.sqrt(float(eigvals[0]))
    ar = s_max / max(s_min, 1e-12)
    if ar > 15.0:
        min_slender_boxes = min(64, max(32, round(ar * 0.5)))
        max_bot_boxes = max(max_bot_boxes, min_slender_boxes)
        eff_bot_dofs = max(eff_bot_dofs, min(768, max(512, round(ar * 6.0))))
    return max_bot_boxes, eff_bot_dofs


def _trilinear_corner_offsets(dim: int) -> np.ndarray:
    """Return canonical ``(2^dim, dim)`` binary corner offsets in ``{0, 1}^dim``."""
    if dim == 2:
        return np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int64)
    return np.array(
        [
            [0, 0, 0],
            [0, 0, 1],
            [0, 1, 0],
            [0, 1, 1],
            [1, 0, 0],
            [1, 0, 1],
            [1, 1, 0],
            [1, 1, 1],
        ],
        dtype=np.int64,
    )


def _eval_trilinear_local_basis(
    xi: np.ndarray, dim: int
) -> np.ndarray:
    """Evaluate local ``2^dim`` multilinear corner hats on ``[0, 1]^dim``."""
    x = np.clip(np.asarray(xi, dtype=np.float64), 0.0, 1.0)
    corners = _trilinear_corner_offsets(dim)
    n_pts = int(x.shape[0])
    n_c = int(corners.shape[0])
    out = np.ones((n_pts, n_c), dtype=np.float64)
    for c in range(n_c):
        for a in range(dim):
            out[:, c] *= x[:, a] if corners[c, a] == 1 else (1.0 - x[:, a])
    return out


def _build_trilinear_child_to_parent_shifts(
    dim: int,
) -> dict[tuple[int, ...], np.ndarray]:
    """Build exact ``2^dim x 2^dim`` box-local multilinear shift matrices.

    Entry ``S[orth][c_p, c_c]`` equals the value of parent corner hat ``c_p``
    at child corner ``c_c`` inside orthant ``orth``, with exact dyadic weights
    in ``{1, 1/2, 1/4, 1/8, 0}``.
    """
    corners = _trilinear_corner_offsets(dim)
    n_c = int(corners.shape[0])
    shifts: dict[tuple[int, ...], np.ndarray] = {}
    for o_row in corners:
        orth = tuple(int(v) for v in o_row)
        u_child = 0.5 * (
            o_row[None, :].astype(np.float64) + corners.astype(np.float64)
        )
        # Parent corner hats evaluated at child corners: (n_c_child, n_c_parent)
        vals = _eval_trilinear_local_basis(u_child, dim)
        shifts[orth] = np.ascontiguousarray(vals.T, dtype=np.float64)
        assert shifts[orth].shape == (n_c, n_c)
    return shifts


def _build_trilinear_hat_topology(
    tree: OccupiedBoxTree,
    n_eff_levels: int,
) -> tuple[
    list[np.ndarray],
    list[np.ndarray],
    list[sps.csr_matrix],
    list[sps.csr_matrix],
    list[sps.csr_matrix | None],
    list[sps.csr_matrix | None],
]:
    """Build vertex grids, box-to-vertex maps, and exact dyadic prolongations.

    Returns ``(vert_coords, box_vert_ids, e_mats, e_mats_t, prolong_v, restrict_v)``
    for ``lev = 0 .. n_eff_levels - 1``.
    """
    dim = tree.dim
    corners = _trilinear_corner_offsets(dim)
    n_c = int(corners.shape[0])

    vert_coords_l: list[np.ndarray] = []
    box_vert_ids_l: list[np.ndarray] = []
    e_mats: list[sps.csr_matrix] = []
    e_mats_t: list[sps.csr_matrix] = []
    vert_maps: list[dict[tuple[int, ...], int]] = []

    for lev in range(n_eff_levels):
        t_lev = tree.levels[lev]
        n_b = t_lev.n_boxes
        v_all = (
            t_lev.grid_coords[:, None, :] + corners[None, :, :]
        ).reshape(-1, dim)
        # Lexicographic unique vertex coordinates
        base = int(1 << (t_lev.tree_depth + 1)) + 2
        if dim == 2:
            keys = v_all[:, 0] * base + v_all[:, 1]
        else:
            keys = (v_all[:, 0] * base + v_all[:, 1]) * base + v_all[:, 2]
        _, first_idx, inv = np.unique(
            keys, return_index=True, return_inverse=True
        )
        v_uniq = np.ascontiguousarray(v_all[first_idx], dtype=np.int64)
        n_v = int(v_uniq.shape[0])
        b_vids = np.ascontiguousarray(inv.reshape(n_b, n_c), dtype=np.int64)

        rows_e = np.arange(n_b * n_c, dtype=np.int32)
        cols_e = b_vids.ravel().astype(np.int32)
        data_e = np.ones(n_b * n_c, dtype=np.float64)
        e_csr = sps.csr_matrix(
            (data_e, (rows_e, cols_e)), shape=(n_b * n_c, n_v)
        )
        vert_coords_l.append(v_uniq)
        box_vert_ids_l.append(b_vids)
        e_mats.append(e_csr)
        e_mats_t.append(e_csr.T.tocsr())
        vert_maps.append(
            {tuple(int(c) for c in v_uniq[i]): i for i in range(n_v)}
        )

    prolong_v_l: list[sps.csr_matrix | None] = []
    restrict_v_l: list[sps.csr_matrix | None] = []
    for lev in range(n_eff_levels):
        if lev == n_eff_levels - 1:
            prolong_v_l.append(None)
            restrict_v_l.append(None)
            continue
        vc = vert_coords_l[lev]
        n_vc = int(vc.shape[0])
        n_vp = int(vert_coords_l[lev + 1].shape[0])
        pmap = vert_maps[lev + 1]
        p_rows: list[int] = []
        p_cols: list[int] = []
        p_vals: list[float] = []
        for vi in range(n_vc):
            axis_terms: list[list[tuple[int, float]]] = []
            for a in range(dim):
                ka = int(vc[vi, a])
                if (ka & 1) == 0:
                    axis_terms.append([(ka >> 1, 1.0)])
                else:
                    axis_terms.append([(ka >> 1, 0.5), ((ka >> 1) + 1, 0.5)])
            if dim == 2:
                for p0, w0 in axis_terms[0]:
                    for p1, w1 in axis_terms[1]:
                        pid = pmap[(p0, p1)]
                        p_rows.append(vi)
                        p_cols.append(pid)
                        p_vals.append(w0 * w1)
            else:
                for p0, w0 in axis_terms[0]:
                    for p1, w1 in axis_terms[1]:
                        for p2, w2 in axis_terms[2]:
                            pid = pmap[(p0, p1, p2)]
                            p_rows.append(vi)
                            p_cols.append(pid)
                            p_vals.append(w0 * w1 * w2)
        p_csr = sps.csr_matrix(
            (
                np.asarray(p_vals, dtype=np.float64),
                (
                    np.asarray(p_rows, dtype=np.int32),
                    np.asarray(p_cols, dtype=np.int32),
                ),
            ),
            shape=(n_vc, n_vp),
        )
        prolong_v_l.append(p_csr)
        restrict_v_l.append(p_csr.T.tocsr())

    return (
        vert_coords_l,
        box_vert_ids_l,
        e_mats,
        e_mats_t,
        prolong_v_l,
        restrict_v_l,
    )


def _sheets_connected_at_vertex(
    meta_i: _LocalSheetMeta,
    meta_j: _LocalSheetMeta,
    *,
    sheet_mode: str,
    box_extent: float,
    pts_p: np.ndarray,
    nrms_p: np.ndarray | None,
    has_mesh_adj: bool,
    entity_neighbors: Sequence[Sequence[int]] | None,
    entity_normals: np.ndarray | None,
    has_comp_ids: bool,
    crease_cos: float,
    normal_threshold: float,
) -> bool:
    """Return True if two incident box-sheets belong to the same surface sheet."""
    if has_comp_ids and meta_i.comp_id != meta_j.comp_id:
        return False
    if (
        nrms_p is not None
        and float(np.dot(meta_i.mean_nrm, meta_j.mean_nrm))
        < float(normal_threshold)
    ):
        return False
    if sheet_mode == "normal":
        return True
    if has_mesh_adj and entity_neighbors is not None:
        bi_e = (
            meta_i.boundary_elem_ids
            if meta_i.boundary_elem_ids
            else meta_i.elem_ids
        )
        bj_e = (
            meta_j.boundary_elem_ids
            if meta_j.boundary_elem_ids
            else meta_j.elem_ids
        )
        if not bi_e or not bj_e:
            return False
        # Fast overlap check (shared straddling entity)
        if not bi_e.isdisjoint(bj_e):
            return True
        # Iterate over the smaller boundary entity set for O(min(|dE|) * deg)
        if len(bi_e) <= len(bj_e):
            small_e, other_e = bi_e, bj_e
        else:
            small_e, other_e = bj_e, bi_e
        for ent_id in small_e:
            for nb_ent in entity_neighbors[ent_id]:
                if nb_ent not in other_e:
                    continue
                if entity_normals is not None:
                    dot_e = float(
                        np.dot(entity_normals[ent_id], entity_normals[nb_ent])
                    )
                    if dot_e < crease_cos:
                        continue
                return True
        return False
    if nrms_p is not None:
        idx_i = meta_i.node_idx
        idx_j = meta_j.node_idx
        if (
            idx_i is None
            or idx_j is None
            or idx_i.size == 0
            or idx_j.size == 0
        ):
            return False
        si = (
            idx_i[np.linspace(0, idx_i.size - 1, 96, dtype=np.int64)]
            if idx_i.size > 96
            else idx_i
        )
        sj = (
            idx_j[np.linspace(0, idx_j.size - 1, 96, dtype=np.int64)]
            if idx_j.size > 96
            else idx_j
        )
        pi = pts_p[si]
        pj = pts_p[sj]
        ni_raw = nrms_p[si]
        nj_raw = nrms_p[sj]
        ni = ni_raw / np.maximum(
            np.linalg.norm(ni_raw, axis=1, keepdims=True), 1e-30
        )
        nj = nj_raw / np.maximum(
            np.linalg.norm(nj_raw, axis=1, keepdims=True), 1e-30
        )
        sp_max = max(meta_i.spacing, meta_j.spacing, 1e-12)
        r_merge = min(0.75 * float(box_extent), 3.0 * sp_max)
        diff = pj[None, :, :] - pi[:, None, :]
        dist = np.linalg.norm(diff, axis=-1)
        close = dist <= r_merge
        if not np.any(close):
            return False
        cdot = np.clip(ni @ nj.T, -1.0, 1.0)
        nsum = ni[:, None, :] + nj[None, :, :]
        nnorm = np.linalg.norm(nsum, axis=-1, keepdims=True)
        nmid = nsum / np.maximum(nnorm, 1e-12)
        dn = np.abs(np.sum(diff * nmid, axis=-1))
        emid = dn / np.maximum(dist, 1e-30)
        pair_cap = min(meta_i.dn_cap, meta_j.dn_cap)
        ok = close & (cdot > crease_cos) & (emid <= 0.45)
        if math.isfinite(pair_cap):
            ok = ok & (dn <= pair_cap)
        return bool(np.any(ok))
    if has_comp_ids:
        return meta_i.comp_id == meta_j.comp_id
    return True


def _build_sheet_split_trilinear_hat_topology(
    tree: OccupiedBoxTree,
    n_eff_levels: int,
    *,
    level_sheets: list[list[list[_LocalSheetMeta]]],
    child_to_parent_sheet: list[dict[tuple[int, int], int]],
    r_pad_list: list[int],
    sheet_mode: str,
    pts_p: np.ndarray,
    nrms_p: np.ndarray | None,
    has_mesh_adj: bool,
    entity_neighbors: Sequence[Sequence[int]] | None,
    entity_normals: np.ndarray | None,
    has_comp_ids: bool,
    crease_cos: float,
    normal_threshold: float,
) -> tuple[
    list[np.ndarray],
    list[np.ndarray],
    list[sps.csr_matrix],
    list[sps.csr_matrix],
    list[sps.csr_matrix | None],
    list[sps.csr_matrix | None],
    dict[tuple[int, int, int], int],
]:
    """Build sheet-split :math:`C^0` trilinear-hat topology and dyadic transfers.

    Splits any geometric octree vertex :math:`v` touched by :math:`k_v > 1`
    disconnected local surface sheets into :math:`k_v` independent sheet-tagged
    vertex DOFs :math:`(v, s)` and applies top-down parent-stencil compatibility
    refinement so that:

    - every prolongation weight lies strictly in ``{1, 1/2, 1/4, 1/8}``,
    - every row of ``prolong_v`` sums to ``1.0`` (exact partition of unity),
    - exact commuting nesting :math:`P_{\\mathrm{box}} E_{\\ell+1} =
      E_\\ell P_\\ell^v` holds to machine precision, guaranteeing
      :math:`A_{\\ell+1}^{\\mathrm{hat}} = (P_\\ell^v)^T A_\\ell^{\\mathrm{hat}}
      P_\\ell^v` to :math:`\\le 10^{-14}` with zero cross-gap leakage.
    """
    dim = tree.dim
    corners = _trilinear_corner_offsets(dim)
    n_c = int(corners.shape[0])

    # Pass 1: At each level, find natural connected sheet components at each vertex
    level_vcoord_inc: list[dict[tuple[int, ...], list[tuple[int, int, int]]]] = []
    level_nat_comp: list[dict[tuple[int, int, int], int]] = []
    for lev in range(n_eff_levels):
        t_lev = tree.levels[lev]
        n_b = t_lev.n_boxes
        box_ext = float(t_lev.box_extent)
        sheets_l = level_sheets[lev]
        v_inc: dict[tuple[int, ...], list[tuple[int, int, int]]] = {}
        for b in range(n_b):
            gc = t_lev.grid_coords[b]
            k_b = len(sheets_l[b])
            for c_i in range(n_c):
                if dim == 2:
                    vt: tuple[int, ...] = (
                        int(gc[0] + corners[c_i, 0]),
                        int(gc[1] + corners[c_i, 1]),
                    )
                else:
                    vt = (
                        int(gc[0] + corners[c_i, 0]),
                        int(gc[1] + corners[c_i, 1]),
                        int(gc[2] + corners[c_i, 2]),
                    )
                lst = v_inc.setdefault(vt, [])
                for s_i in range(k_b):
                    lst.append((b, s_i, c_i))

        nat_map: dict[tuple[int, int, int], int] = {}
        pair_conn_cache: dict[tuple[int, int, int, int], bool] = {}
        for inc in v_inc.values():
            m_inc = len(inc)
            if m_inc == 1:
                nat_map[inc[0]] = 0
                continue
            adj: list[list[int]] = [[] for _ in range(m_inc)]
            for i in range(m_inc):
                bi, si, _ = inc[i]
                mi = sheets_l[bi][si]
                for j in range(i + 1, m_inc):
                    bj, sj, _ = inc[j]
                    if bi == bj:
                        # Distinct sheets inside the same box never glue
                        continue
                    pk = (
                        (bi, si, bj, sj)
                        if (bi, si) < (bj, sj)
                        else (bj, sj, bi, si)
                    )
                    conn = pair_conn_cache.get(pk)
                    if conn is None:
                        mj = sheets_l[bj][sj]
                        conn = _sheets_connected_at_vertex(
                            mi,
                            mj,
                            sheet_mode=sheet_mode,
                            box_extent=box_ext,
                            pts_p=pts_p,
                            nrms_p=nrms_p,
                            has_mesh_adj=has_mesh_adj,
                            entity_neighbors=entity_neighbors,
                            entity_normals=entity_normals,
                            has_comp_ids=has_comp_ids,
                            crease_cos=crease_cos,
                            normal_threshold=normal_threshold,
                        )
                        pair_conn_cache[pk] = conn
                    if conn:
                        adj[i].append(j)
                        adj[j].append(i)
            comp_id_cur = 0
            vis = [-1] * m_inc
            for start in range(m_inc):
                if vis[start] != -1:
                    continue
                vis[start] = comp_id_cur
                stack = [start]
                while stack:
                    u = stack.pop()
                    for w in adj[u]:
                        if vis[w] == -1:
                            vis[w] = comp_id_cur
                            stack.append(w)
                comp_id_cur += 1
            for i, key in enumerate(inc):
                nat_map[key] = vis[i]

        level_vcoord_inc.append(v_inc)
        level_nat_comp.append(nat_map)

    # Pass 2: Top-down compatibility refinement for exact P_box E_{l+1} = E_l P_l^v
    vert_coords_l: list[np.ndarray] = [
        np.zeros((0, dim), dtype=np.int64) for _ in range(n_eff_levels)
    ]
    box_sheet_vid: list[dict[tuple[int, int, int], int]] = [
        {} for _ in range(n_eff_levels)
    ]
    prolong_v_l: list[sps.csr_matrix | None] = [None] * n_eff_levels
    restrict_v_l: list[sps.csr_matrix | None] = [None] * n_eff_levels

    # Coarsest level (n_eff_levels - 1): direct assignment from natural components
    top_lev = n_eff_levels - 1
    top_vcoords: list[tuple[int, ...]] = []
    top_vid_map = box_sheet_vid[top_lev]
    top_nat = level_nat_comp[top_lev]
    for vt in sorted(level_vcoord_inc[top_lev].keys()):
        inc = level_vcoord_inc[top_lev][vt]
        groups_t: dict[int, list[tuple[int, int, int]]] = {}
        for item in inc:
            groups_t.setdefault(top_nat[item], []).append(item)
        for cid in sorted(groups_t.keys()):
            vid = len(top_vcoords)
            top_vcoords.append(vt)
            for item in groups_t[cid]:
                top_vid_map[item] = vid
    vert_coords_l[top_lev] = np.asarray(top_vcoords, dtype=np.int64).reshape(-1, dim)

    # Descend from top_lev - 1 down to 0
    for lev in range(top_lev - 1, -1, -1):
        t_lev = tree.levels[lev]
        p_lev = tree.levels[lev + 1]
        p_of = t_lev.parent_of
        assert p_of is not None
        p_grid = p_lev.grid_coords
        c2p_s = child_to_parent_sheet[lev]
        p_vid_map = box_sheet_vid[lev + 1]
        c_vid_map = box_sheet_vid[lev]
        c_nat = level_nat_comp[lev]

        cur_vcoords: list[tuple[int, ...]] = []
        p_rows: list[int] = []
        p_cols: list[int] = []
        p_vals: list[float] = []

        for vt in sorted(level_vcoord_inc[lev].keys()):
            inc = level_vcoord_inc[lev][vt]
            # Exact dyadic parent stencil support for geometric vertex vt
            axis_terms: list[list[tuple[int, float]]] = []
            for a in range(dim):
                ka = vt[a]
                if (ka & 1) == 0:
                    axis_terms.append([(ka >> 1, 1.0)])
                else:
                    axis_terms.append([(ka >> 1, 0.5), ((ka >> 1) + 1, 0.5)])
            supp: list[tuple[tuple[int, ...], float]] = []
            if dim == 2:
                for p0, w0 in axis_terms[0]:
                    for p1, w1 in axis_terms[1]:
                        supp.append(((p0, p1), w0 * w1))
            else:
                for p0, w0 in axis_terms[0]:
                    for p1, w1 in axis_terms[1]:
                        for p2, w2 in axis_terms[2]:
                            supp.append(((p0, p1, p2), w0 * w1 * w2))

            # Group incident box-sheets by (natural_component, parent_sig)
            refined_groups: dict[
                tuple[int, tuple[int, ...]], list[tuple[int, int, int]]
            ] = {}
            for b, s_i, c_i in inc:
                pb = int(p_of[b])
                ps = c2p_s[(b, s_i)]
                pg = p_grid[pb]
                sig_list: list[int] = []
                for pvt, _ in supp:
                    if dim == 2:
                        pc_idx = ((pvt[0] - int(pg[0])) << 1) | (
                            pvt[1] - int(pg[1])
                        )
                    else:
                        pc_idx = (
                            ((pvt[0] - int(pg[0])) << 2)
                            | ((pvt[1] - int(pg[1])) << 1)
                            | (pvt[2] - int(pg[2]))
                        )
                    sig_list.append(p_vid_map[(pb, ps, pc_idx)])
                sig = tuple(sig_list)
                gkey = (c_nat[(b, s_i, c_i)], sig)
                refined_groups.setdefault(gkey, []).append((b, s_i, c_i))

            for gkey in sorted(refined_groups.keys()):
                _, sig = gkey
                vid = len(cur_vcoords)
                cur_vcoords.append(vt)
                for item in refined_groups[gkey]:
                    c_vid_map[item] = vid
                for p_vid, (_, w_val) in zip(sig, supp, strict=True):
                    p_rows.append(vid)
                    p_cols.append(p_vid)
                    p_vals.append(w_val)

        n_vc = len(cur_vcoords)
        n_vp = int(vert_coords_l[lev + 1].shape[0])
        vert_coords_l[lev] = np.asarray(cur_vcoords, dtype=np.int64).reshape(
            -1, dim
        )
        p_csr = sps.csr_matrix(
            (
                np.asarray(p_vals, dtype=np.float64),
                (
                    np.asarray(p_rows, dtype=np.int32),
                    np.asarray(p_cols, dtype=np.int32),
                ),
            ),
            shape=(n_vc, n_vp),
        )
        prolong_v_l[lev] = p_csr
        restrict_v_l[lev] = p_csr.T.tocsr()

    # Pass 3: Build box-to-vertex matrices E_l of shape (n_b * r_pad, n_verts)
    box_vert_ids_l: list[np.ndarray] = []
    e_mats: list[sps.csr_matrix] = []
    e_mats_t: list[sps.csr_matrix] = []
    for lev in range(n_eff_levels):
        t_lev = tree.levels[lev]
        n_b = t_lev.n_boxes
        r_p = int(r_pad_list[lev])
        n_v = int(vert_coords_l[lev].shape[0])
        vid_map = box_sheet_vid[lev]
        sheets_l = level_sheets[lev]
        b_vids = np.full((n_b, r_p), -1, dtype=np.int64)
        e_rows: list[int] = []
        e_cols: list[int] = []
        for b in range(n_b):
            k_b = len(sheets_l[b])
            base_row = b * r_p
            for s_i in range(k_b):
                s_off = s_i * n_c
                for c_i in range(n_c):
                    vid = vid_map[(b, s_i, c_i)]
                    b_vids[b, s_off + c_i] = vid
                    e_rows.append(base_row + s_off + c_i)
                    e_cols.append(vid)
        e_csr = sps.csr_matrix(
            (
                np.ones(len(e_rows), dtype=np.float64),
                (
                    np.asarray(e_rows, dtype=np.int32),
                    np.asarray(e_cols, dtype=np.int32),
                ),
            ),
            shape=(n_b * r_p, n_v),
        )
        box_vert_ids_l.append(b_vids)
        e_mats.append(e_csr)
        e_mats_t.append(e_csr.T.tocsr())

    return (
        vert_coords_l,
        box_vert_ids_l,
        e_mats,
        e_mats_t,
        prolong_v_l,
        restrict_v_l,
        box_sheet_vid[0],
    )


def _estimate_spd_smoother_omega(
    n_dim: int,
    apply_a: Callable[[np.ndarray], np.ndarray],
    apply_s_unit: Callable[[np.ndarray], np.ndarray],
    omega_req: float,
    *,
    max_steps: int = 16,
    seed: int = 1729,
) -> float:
    """Bound ``lambda_max(S_unit A)`` to keep symmetric V-cycles strictly SPD.

    Runs reorthogonalized ``A``-inner-product Lanczos on ``S_unit A`` and caps
    ``omega <= 1.8 / lambda_bound < 2 / lambda_max`` so that the symmetrized
    smoother ``W + W^T - W^T A W`` remains strictly positive definite.
    """
    if n_dim <= 0:
        return float(omega_req)
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(n_dim)
    av = np.asarray(apply_a(v), dtype=np.float64).ravel()
    nrm_a = float(np.dot(v, av))
    if not np.isfinite(nrm_a) or nrm_a <= 1e-30:
        return float(omega_req)
    inv_nrm = 1.0 / math.sqrt(nrm_a)
    q_cur = v * inv_nrm
    aq_cur = av * inv_nrm
    q_basis: list[np.ndarray] = [q_cur]
    aq_basis: list[np.ndarray] = [aq_cur]
    beta_prev = 0.0
    alphas: list[float] = []
    betas: list[float] = []
    steps = min(max_steps, n_dim)
    for _ in range(steps):
        z = np.asarray(apply_s_unit(aq_cur), dtype=np.float64).ravel()
        alpha_k = float(np.dot(aq_cur, z))
        if not np.isfinite(alpha_k) or alpha_k <= 0.0:
            break
        alphas.append(alpha_k)
        q_prev = q_basis[-2] if len(q_basis) >= 2 else None
        r = z - alpha_k * q_cur
        if q_prev is not None:
            r = r - beta_prev * q_prev
        for qj, aqj in zip(q_basis, aq_basis, strict=True):
            r = r - float(np.dot(aqj, r)) * qj
        ar = np.asarray(apply_a(r), dtype=np.float64).ravel()
        nr_sq = float(np.dot(r, ar))
        if not np.isfinite(nr_sq) or nr_sq <= 1e-26 * max(alpha_k * alpha_k, 1.0):
            break
        beta_k = math.sqrt(nr_sq)
        betas.append(beta_k)
        q_cur = r / beta_k
        aq_cur = ar / beta_k
        q_basis.append(q_cur)
        aq_basis.append(aq_cur)
        beta_prev = beta_k
    if not alphas:
        return float(omega_req)
    m_sz = len(alphas)
    t_mat = np.diag(np.asarray(alphas, dtype=np.float64))
    if m_sz > 1:
        off = np.asarray(betas[: m_sz - 1], dtype=np.float64)
        t_mat += np.diag(off, 1) + np.diag(off, -1)
    lam_ritz = float(np.max(sla.eigvalsh(t_mat, check_finite=False)))
    tail = betas[m_sz - 1] if len(betas) >= m_sz else 0.0
    margin = 1.15 if m_sz < n_dim else 1.02
    lam_bound = max(lam_ritz * margin + 0.25 * tail, 1.0)
    return float(min(omega_req, 1.6 / lam_bound))


def _build_reverse_pair_map(
    tgt_idx: np.ndarray,
    src_idx: np.ndarray,
) -> np.ndarray:
    """Return ``rev[k] = index of (src[k], tgt[k])`` or ``-1`` if absent."""
    n_p = int(tgt_idx.size)
    if n_p == 0:
        return np.zeros(0, dtype=np.int64)
    t_arr = np.asarray(tgt_idx, dtype=np.int64)
    s_arr = np.asarray(src_idx, dtype=np.int64)
    stride = int(max(int(np.max(t_arr)), int(np.max(s_arr)))) + 1
    keys = t_arr * stride + s_arr
    order = np.argsort(keys)
    sorted_keys = keys[order]
    rev_keys = s_arr * stride + t_arr
    pos = np.searchsorted(sorted_keys, rev_keys)
    valid = (pos < n_p) & (sorted_keys[np.minimum(pos, n_p - 1)] == rev_keys)
    rev = np.full(n_p, -1, dtype=np.int64)
    rev[valid] = order[pos[valid]]
    return rev


def _symmetrize_box_pair_blocks(
    tgt_idx: np.ndarray,
    src_idx: np.ndarray,
    blocks: np.ndarray,
    *,
    in_place: bool = False,
    use_compiled_c: bool = True,
    n_threads: int = 0,
) -> np.ndarray:
    """Enforce exact block symmetry ``B(t, s) = 0.5 * (B(t, s) + B(s, t)^T)``."""
    n_p = int(tgt_idx.size)
    if n_p == 0:
        return blocks if in_place else blocks.copy()
    rev = _build_reverse_pair_map(tgt_idx, src_idx)
    lib_c = (
        _get_mg_compiled_lib()
        if (
            use_compiled_c
            and not np.iscomplexobj(blocks)
            and blocks.dtype == np.float64
            and blocks.ndim == 3
            and blocks.shape[1] == blocks.shape[2]
        )
        else None
    )
    if lib_c is not None:
        out_c = (
            np.ascontiguousarray(blocks, dtype=np.float64)
            if in_place
            else np.ascontiguousarray(blocks, dtype=np.float64).copy()
        )
        lib_c.mg_symmetrize_box_pairs_inplace_f64(
            n_p,
            int(out_c.shape[1]),
            _mg_as_i64_ptr(rev),
            _mg_as_f64_ptr(out_c),
            int(n_threads),
        )
        return out_c
    out = blocks.copy()
    has_rev = rev >= 0
    if np.any(has_rev):
        idx_v = np.nonzero(has_rev)[0]
        rev_v = rev[idx_v]
        out[idx_v] = 0.5 * (
            blocks[idx_v] + np.swapaxes(blocks[rev_v], -1, -2)
        )
    return out


def _build_bsr_from_box_pairs(
    blocks: np.ndarray,
    tgt_idx: np.ndarray,
    src_idx: np.ndarray,
    n_row_boxes: int,
    n_col_boxes: int,
    r_row: int,
    r_col: int,
) -> sps.bsr_matrix:
    """Pack block list ``(P, r_row, r_col)`` into a compiled SciPy BSR matrix."""
    n_rows = n_row_boxes * r_row
    n_cols = n_col_boxes * r_col
    n_pairs = int(tgt_idx.size)
    if n_pairs == 0:
        return sps.bsr_matrix(
            (
                np.zeros((0, r_row, r_col), dtype=blocks.dtype),
                np.zeros(0, dtype=np.int32),
                np.zeros(n_row_boxes + 1, dtype=np.int32),
            ),
            shape=(n_rows, n_cols),
        )
    order = np.lexsort((src_idx, tgt_idx))
    t_sorted = tgt_idx[order]
    s_sorted = np.ascontiguousarray(src_idx[order], dtype=np.int32)
    b_sorted = np.ascontiguousarray(blocks[order])
    counts = np.bincount(t_sorted, minlength=n_row_boxes)
    indptr = np.zeros(n_row_boxes + 1, dtype=np.int32)
    np.cumsum(counts, out=indptr[1:])
    return sps.bsr_matrix((b_sorted, s_sorted, indptr), shape=(n_rows, n_cols))


def _eval_list2_skel_kernels(
    skel_coords: np.ndarray,
    tgt_idx: np.ndarray,
    src_idx: np.ndarray,
    n_boxes: int,
    spec: MultigridKernelSpec,
    *,
    need_sl: bool,
    need_dl: bool,
    dt: np.dtype[Any],
    chunk_size: int = 1024,
) -> tuple[sps.bsr_matrix | None, tuple[sps.bsr_matrix, ...] | None]:
    """Build sparse BSR skeleton-space List-2 kernel matrices ``G_skel``."""
    n_pairs = int(tgt_idx.size)
    s_pad = int(skel_coords.shape[1])
    dim = spec.dim
    sl_bsr: sps.bsr_matrix | None = None
    dl_bsr: tuple[sps.bsr_matrix, ...] | None = None
    if need_sl:
        sl_blks = np.zeros((n_pairs, s_pad, s_pad), dtype=dt)
        for c0 in range(0, n_pairs, chunk_size):
            c1 = min(n_pairs, c0 + chunk_size)
            xt = skel_coords[tgt_idx[c0:c1]]
            ys = skel_coords[src_idx[c0:c1]]
            sl_blks[c0:c1] = eval_multigrid_sl_kernel(xt, ys, spec)
        sl_bsr = _build_bsr_from_box_pairs(
            sl_blks, tgt_idx, src_idx, n_boxes, n_boxes, s_pad, s_pad
        )
    if need_dl:
        dl_blks = [
            np.zeros((n_pairs, s_pad, s_pad), dtype=dt) for _ in range(dim)
        ]
        for c0 in range(0, n_pairs, chunk_size):
            c1 = min(n_pairs, c0 + chunk_size)
            xt = skel_coords[tgt_idx[c0:c1]]
            ys = skel_coords[src_idx[c0:c1]]
            grad_y = eval_multigrid_dl_grad_y(xt, ys, spec)
            for a in range(dim):
                dl_blks[a][c0:c1] = grad_y[..., a]
        dl_bsr = tuple(
            _build_bsr_from_box_pairs(
                dl_blks[a], tgt_idx, src_idx, n_boxes, n_boxes, s_pad, s_pad
            )
            for a in range(dim)
        )
    return sl_bsr, dl_bsr


def _eval_list2_blocks_batched(
    skel_coords: np.ndarray,
    monopole_tgt_m: np.ndarray,
    monopole_src_m: np.ndarray,
    dipole_m: np.ndarray,
    tgt_idx: np.ndarray,
    src_idx: np.ndarray,
    spec: MultigridKernelSpec,
    beta: complex,
    gamma: complex,
    dt: np.dtype[Any],
    *,
    chunk_size: int = 1024,
    hypersingular_curl_m: np.ndarray | None = None,
    rank1_vec_levels: np.ndarray | None = None,
    rank1_alpha: float = 0.0,
    use_compiled_c: bool = True,
    n_threads: int = 0,
) -> np.ndarray:
    """Evaluate List-2 blocks ``(P, r_pad, r_pad)`` in C99+OpenMP or chunks."""
    n_pairs = int(tgt_idx.size)
    r_pad = int(monopole_tgt_m.shape[1])
    out = np.zeros((n_pairs, r_pad, r_pad), dtype=dt)
    use_hyper = hypersingular_curl_m is not None
    use_r1 = rank1_vec_levels is not None and abs(rank1_alpha) > 0.0
    if n_pairs == 0 or (
        abs(beta) == 0.0 and abs(gamma) == 0.0 and not use_hyper and not use_r1
    ):
        return out

    use_dl = abs(beta) > 0.0
    use_sl = abs(gamma) > 0.0
    c_fam_map = {"laplace": 0, "yukawa": 1, "anisotropic_diffusion": 3}
    c_ok = (
        use_compiled_c
        and (not np.issubdtype(dt, np.complexfloating))
        and spec.family in c_fam_map
        and (spec.dim == 3 or (spec.dim == 2 and spec.family == "laplace"))
    )
    lib_c = _get_mg_compiled_lib() if c_ok else None
    if lib_c is not None:
        s_pad = int(skel_coords.shape[1])
        sc_c = np.ascontiguousarray(skel_coords, dtype=np.float64)
        mt_c = np.ascontiguousarray(monopole_tgt_m, dtype=np.float64)
        ms_c = np.ascontiguousarray(monopole_src_m, dtype=np.float64)
        dp_c = (
            np.ascontiguousarray(dipole_m, dtype=np.float64)
            if use_dl
            else None
        )
        cm_c = (
            np.ascontiguousarray(hypersingular_curl_m, dtype=np.float64)
            if use_hyper and hypersingular_curl_m is not None
            else None
        )
        r1_c = (
            np.ascontiguousarray(rank1_vec_levels, dtype=np.float64)
            if use_r1 and rank1_vec_levels is not None
            else None
        )
        r1_nc = (
            int(rank1_vec_levels.shape[1])
            if (r1_c is not None and rank1_vec_levels is not None)
            else 0
        )
        a_inv_c: np.ndarray | None = None
        aniso_pref = 0.0
        if spec.family == "anisotropic_diffusion":
            a_inv_mat, aniso_pref = _aniso_inv_and_pref(spec)
            a_inv_c = np.ascontiguousarray(a_inv_mat.ravel(), dtype=np.float64)
        ti_c = np.ascontiguousarray(tgt_idx, dtype=np.int64)
        si_c = np.ascontiguousarray(src_idx, dtype=np.int64)
        # Exploit exact (bt, bs) <-> (bs, bt) transpose symmetry when symmetric
        can_sym = (not use_dl) and (
            (not use_sl) or bool(np.array_equal(mt_c, ms_c))
        )
        rev_c = _build_reverse_pair_map(ti_c, si_c) if can_sym else None
        lib_c.mg_eval_list2_scalar_f64(
            int(spec.dim),
            int(c_fam_map[spec.family]),
            float(spec.param),
            _mg_as_f64_ptr(a_inv_c),
            float(aniso_pref),
            float(beta.real),
            float(gamma.real),
            1 if use_hyper else 0,
            int(r1_nc),
            float(rank1_alpha),
            int(n_pairs),
            int(r_pad),
            int(s_pad),
            _mg_as_i64_ptr(ti_c),
            _mg_as_i64_ptr(si_c),
            _mg_as_i64_ptr(rev_c),
            _mg_as_f64_ptr(sc_c),
            _mg_as_f64_ptr(mt_c),
            _mg_as_f64_ptr(ms_c),
            _mg_as_f64_ptr(dp_c),
            _mg_as_f64_ptr(cm_c),
            _mg_as_f64_ptr(r1_c),
            _mg_as_f64_ptr(out),
            int(n_threads),
        )
        return out

    b_val: Any = beta if np.issubdtype(dt, np.complexfloating) else float(beta.real)
    g_val: Any = (
        gamma if np.issubdtype(dt, np.complexfloating) else float(gamma.real)
    )
    dim = spec.dim

    for c0 in range(0, n_pairs, chunk_size):
        c1 = min(n_pairs, c0 + chunk_size)
        ti = tgt_idx[c0:c1]
        si = src_idx[c0:c1]
        xt = skel_coords[ti]  # (C, s_pad, d)
        ys = skel_coords[si]  # (C, s_pad, d)
        mt = monopole_tgt_m[ti]  # (C, r_pad, s_pad)

        acc = np.zeros((c1 - c0, r_pad, r_pad), dtype=dt)
        if use_sl or use_hyper:
            k_sl = eval_multigrid_sl_kernel(xt, ys, spec)  # (C, s_pad, s_pad)
            if use_sl:
                ms = monopole_src_m[si]  # (C, r_pad, s_pad)
                tmp = np.matmul(mt, k_sl)
                acc += g_val * np.matmul(tmp, np.swapaxes(ms, -1, -2))
            if use_hyper:
                assert hypersingular_curl_m is not None
                cm_t = hypersingular_curl_m[ti]  # (C, d, r_pad, s_pad)
                cm_s = hypersingular_curl_m[si]  # (C, d, r_pad, s_pad)
                for a in range(dim):
                    tmp = np.matmul(cm_t[:, a, :, :], k_sl)
                    acc += np.matmul(tmp, np.swapaxes(cm_s[:, a, :, :], -1, -2))
        if use_dl:
            grad_y = eval_multigrid_dl_grad_y(xt, ys, spec)  # (C, s_pad, s_pad, d)
            dm_s = dipole_m[si]  # (C, d, r_pad, s_pad)
            for a in range(dim):
                tmp = np.matmul(mt, grad_y[..., a])
                acc += b_val * np.matmul(tmp, np.swapaxes(dm_s[:, a, :, :], -1, -2))
        if use_r1:
            assert rank1_vec_levels is not None
            vt = rank1_vec_levels[ti]  # (C, n_comp, r_pad)
            vs = rank1_vec_levels[si]  # (C, n_comp, r_pad)
            acc += rank1_alpha * np.einsum("bki,bkj->bij", vt, vs, optimize=True)
        out[c0:c1] = acc
    return out


def _eval_vec_list2_skel_kernels(
    skel_coords: np.ndarray,
    tgt_idx: np.ndarray,
    src_idx: np.ndarray,
    n_boxes: int,
    spec: MultigridKernelSpec,
    *,
    chunk_size: int = 512,
) -> tuple[tuple[sps.bsr_matrix, ...], ...]:
    """Build 3x3 grid of sparse BSR skeleton-space List-2 SL vector kernels."""
    n_pairs = int(tgt_idx.size)
    s_pad = int(skel_coords.shape[1])
    sl_blks = [
        [np.zeros((n_pairs, s_pad, s_pad), dtype=np.float64) for _ in range(3)]
        for _ in range(3)
    ]
    for c0 in range(0, n_pairs, chunk_size):
        c1 = min(n_pairs, c0 + chunk_size)
        xt = skel_coords[tgt_idx[c0:c1]]
        ys = skel_coords[src_idx[c0:c1]]
        k_vec = eval_multigrid_vec_sl_kernel(xt, ys, spec)  # (C, s, s, 3, 3)
        for ci in range(3):
            for cj in range(3):
                sl_blks[ci][cj][c0:c1] = k_vec[..., ci, cj]
    return tuple(
        tuple(
            _build_bsr_from_box_pairs(
                sl_blks[ci][cj],
                tgt_idx,
                src_idx,
                n_boxes,
                n_boxes,
                s_pad,
                s_pad,
            )
            for cj in range(3)
        )
        for ci in range(3)
    )


def _eval_vec_list2_blocks_batched(
    skel_coords: np.ndarray,
    mono_sc_tgt: np.ndarray,
    mono_sc_src: np.ndarray,
    dip_sc: np.ndarray,
    tgt_idx: np.ndarray,
    src_idx: np.ndarray,
    spec: MultigridKernelSpec,
    beta: float,
    gamma: float,
    *,
    vec_mono_tgt: np.ndarray | None = None,
    vec_mono_src: np.ndarray | None = None,
    rank1_vec_levels: np.ndarray | None = None,
    rank1_alpha: float = 0.0,
    chunk_size: int = 512,
    use_compiled_c: bool = True,
    n_threads: int = 0,
) -> np.ndarray:
    """Evaluate 3D vector List-2 blocks ``(P, r_vec, r_vec)`` in C99 or chunks.

    Supports both component-replicated bases ``Q_scalar kron I_3`` (fast path
    using scalar moments) and coupled ``energy_orthonormal`` bases (using
    per-component vector moments ``vec_mono_tgt`` / ``vec_mono_src``).
    """
    n_pairs = int(tgt_idx.size)
    use_vec_m = vec_mono_tgt is not None and vec_mono_src is not None
    r_sc = int(mono_sc_tgt.shape[1])
    if use_vec_m:
        assert vec_mono_tgt is not None
        r_vec = int(vec_mono_tgt.shape[2])
    else:
        r_vec = 3 * r_sc
    out = np.zeros((n_pairs, r_vec, r_vec), dtype=np.float64)
    use_r1 = rank1_vec_levels is not None and abs(rank1_alpha) > 0.0
    if n_pairs == 0 or (abs(beta) == 0.0 and abs(gamma) == 0.0 and not use_r1):
        return out

    use_sl = abs(gamma) > 0.0
    use_dl = abs(beta) > 0.0
    lib_c = _get_mg_compiled_lib() if use_compiled_c else None
    if lib_c is not None:
        s_pad = int(skel_coords.shape[1])
        vec_fam = 0 if spec.family == "stokes" else 1
        mu_v = (
            float(spec.viscosity)
            if spec.family == "stokes"
            else float(spec.shear_modulus)
        )
        nu_v = float(spec.poisson_ratio)
        sc_c = np.ascontiguousarray(skel_coords, dtype=np.float64)
        mt_c = np.ascontiguousarray(mono_sc_tgt, dtype=np.float64)
        ms_c = np.ascontiguousarray(mono_sc_src, dtype=np.float64)
        dp_c = np.ascontiguousarray(dip_sc, dtype=np.float64) if use_dl else None
        vmt_c = (
            np.ascontiguousarray(vec_mono_tgt, dtype=np.float64)
            if use_vec_m and vec_mono_tgt is not None
            else None
        )
        vms_c = (
            np.ascontiguousarray(vec_mono_src, dtype=np.float64)
            if use_vec_m and vec_mono_src is not None
            else None
        )
        r1_c = (
            np.ascontiguousarray(rank1_vec_levels, dtype=np.float64)
            if use_r1 and rank1_vec_levels is not None
            else None
        )
        r1_nc = (
            int(rank1_vec_levels.shape[1])
            if (r1_c is not None and rank1_vec_levels is not None)
            else 0
        )
        ti_c = np.ascontiguousarray(tgt_idx, dtype=np.int64)
        si_c = np.ascontiguousarray(src_idx, dtype=np.int64)
        lib_c.mg_eval_list2_vec_f64(
            int(vec_fam),
            float(mu_v),
            float(nu_v),
            float(beta),
            float(gamma),
            1 if use_vec_m else 0,
            int(r1_nc),
            float(rank1_alpha),
            int(n_pairs),
            int(r_vec),
            int(r_sc),
            int(s_pad),
            _mg_as_i64_ptr(ti_c),
            _mg_as_i64_ptr(si_c),
            _mg_as_f64_ptr(sc_c),
            _mg_as_f64_ptr(mt_c),
            _mg_as_f64_ptr(ms_c),
            _mg_as_f64_ptr(dp_c),
            _mg_as_f64_ptr(vmt_c),
            _mg_as_f64_ptr(vms_c),
            _mg_as_f64_ptr(r1_c),
            _mg_as_f64_ptr(out),
            int(n_threads),
        )
        return out

    for c0 in range(0, n_pairs, chunk_size):
        c1 = min(n_pairs, c0 + chunk_size)
        ti = tgt_idx[c0:c1]
        si = src_idx[c0:c1]
        xt = skel_coords[ti]
        ys = skel_coords[si]
        c_len = c1 - c0
        acc = np.zeros((c_len, r_vec, r_vec), dtype=np.float64)

        if use_sl:
            k_sl = eval_multigrid_vec_sl_kernel(xt, ys, spec)  # (C, s, s, 3, 3)
            if use_vec_m:
                assert vec_mono_tgt is not None and vec_mono_src is not None
                vmt = vec_mono_tgt[ti]  # (C, 3, r_vec, s)
                vms = vec_mono_src[si]  # (C, 3, r_vec, s)
                for ci in range(3):
                    for cj in range(3):
                        tmp = np.matmul(vmt[:, ci, :, :], k_sl[..., ci, cj])
                        acc += gamma * np.matmul(
                            tmp, np.swapaxes(vms[:, cj, :, :], -1, -2)
                        )
            else:
                mt = mono_sc_tgt[ti]  # (C, r_sc, s)
                ms = mono_sc_src[si]  # (C, r_sc, s)
                ms_t = np.swapaxes(ms, -1, -2)
                for ci in range(3):
                    for cj in range(3):
                        blk_ij = gamma * np.matmul(
                            np.matmul(mt, k_sl[..., ci, cj]), ms_t
                        )
                        acc[:, ci::3, cj::3] += blk_ij

        if use_dl:
            d_ten = eval_multigrid_vec_dl_tensor(
                xt, ys, spec
            )  # (C, s, s, 3, 3, 3)
            mt = mono_sc_tgt[ti]  # (C, r_sc, s)
            ds = dip_sc[si]  # (C, 3, r_sc, s)
            for ci in range(3):
                for cj in range(3):
                    blk_ij = np.zeros(
                        (c_len, mt.shape[1], mt.shape[1]), dtype=np.float64
                    )
                    for a in range(3):
                        tmp = np.matmul(mt, d_ten[..., ci, cj, a])
                        blk_ij += np.matmul(
                            tmp, np.swapaxes(ds[:, a, :, :], -1, -2)
                        )
                    acc[:, ci::3, cj::3] += beta * blk_ij

        if use_r1:
            assert rank1_vec_levels is not None
            vt = rank1_vec_levels[ti]
            vs = rank1_vec_levels[si]
            acc += rank1_alpha * np.einsum("bki,bkj->bij", vt, vs, optimize=True)

        out[c0:c1] = acc
    return out


class OctreeBIEMultigrid:
    """Mesh-generic, PDE-generic, RCIP-compatible octree BIE preconditioner.

    Constructs an :math:`O(N)` multilevel hierarchy over an occupied 2D quadtree
    or 3D octree using :math:`L^2`-orthonormal or :math:`S_{BB}`-energy-
    orthonormal per-box polynomial bases :math:`Q_B` (or :math:`I_3 \\otimes
    Q_B` for 3D vector PDEs) or :math:`C^0`-conforming sheet-split trilinear
    octree hats, topology-general local-sheet splitting for slender bodies,
    close-to-touching surfaces, and perforated plates, exact Galerkin List-1
    near blocks, dipole/curl-separated skeleton List-2 far blocks, local
    block-Jacobi / coupled vertex-sheet-block / selective List-1 strong-
    coupling / overlapping 1-ring Schwarz / symmetric Gauss--Seidel smoothers,
    V/W-cycle, Lanczos-damped symmetric V/W-cycle, and additive BPX cycles,
    plus a small bottom-level dense LU or SPD pseudoinverse.

    Builds on Steinbach (2003) and Of (2006/2007 *Bericht 0807*/2008) for
    coarse-mesh-free FMM-box single-layer multigrid, Hackbusch, L\\"ohndorf &
    Sauter (2005/2006) for coarse-mesh-free hypersingular multigrid, and
    Chuang et al. (2009) & Chuang & Kazhdan (2015) for restricted 3D octree
    hat bases with local surface-sheet splitting.
    """

    def __init__(
        self,
        *,
        nodes: np.ndarray,
        normals: np.ndarray | None,
        weights: np.ndarray,
        spec: MultigridKernelSpec,
        alpha: complex | float,
        beta: complex | float,
        gamma: complex | float,
        config: OctreeMultigridConfig,
        tree: OccupiedBoxTree,
        leaf_q_list: list[np.ndarray],
        leaf_d0_inv: list[np.ndarray],
        levels: list[OrthonormalBoxLevel],
        bottom_lu: tuple[np.ndarray, np.ndarray],
        bottom_active_map: tuple[np.ndarray, np.ndarray],
        stats: OctreeMultigridStats,
        is_complex: bool,
        fine_matvec: Callable[[np.ndarray], np.ndarray] | None = None,
        leaf_d0_blocks: list[np.ndarray] | None = None,
        leaf_diag_scalar_inv: np.ndarray | None = None,
        leaf_gs_lower: tuple[tuple[tuple[int, np.ndarray], ...], ...] = (),
        leaf_gs_upper: tuple[tuple[tuple[int, np.ndarray], ...], ...] = (),
        leaf_schwarz_mode: Literal["as", "ras"] = "ras",
        leaf_schwarz_patches: tuple[np.ndarray, ...] = (),
        leaf_schwarz_inv_blocks: tuple[np.ndarray, ...] = (),
        leaf_schwarz_ov_scale: np.ndarray | None = None,
        leaf_coupled_mask: np.ndarray | None = None,
        hat_levels: tuple[TrilinearHatLevel, ...] = (),
        hat_p_fine_0: sps.csr_matrix | None = None,
        hat_r_0_fine: sps.csr_matrix | None = None,
        hat_bottom_pinv: np.ndarray | None = None,
        hat_fine_near_csr: sps.csr_matrix | None = None,
        energy_orthonormal: bool = False,
        energy_parent_detail: tuple[
            tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...],
            ...,
        ] = (),
        detail_project_coarse_sym: bool = False,
        rank1_stab_alpha: float = 0.0,
        use_skel_far: bool = False,
        n_components: int = 1,
    ) -> None:
        self.nodes = nodes
        self.normals = normals
        self.weights = weights
        self.spec = spec
        self.alpha = complex(alpha)
        self.beta = complex(beta)
        self.gamma = complex(gamma)
        self.config = config
        self.tree = tree
        self.n_components = int(n_components)
        self.n_fine_dofs = int(nodes.shape[0]) * self.n_components
        self.is_complex = bool(is_complex)
        self.dtype = np.dtype(np.complex128 if self.is_complex else np.float64)
        self._leaf_q_list = leaf_q_list
        self._leaf_d0_inv = leaf_d0_inv
        self._leaf_d0_blocks = leaf_d0_blocks
        self._leaf_diag_scalar_inv = leaf_diag_scalar_inv
        self._leaf_gs_lower = leaf_gs_lower
        self._leaf_gs_upper = leaf_gs_upper
        self._leaf_schwarz_mode = leaf_schwarz_mode
        self._leaf_schwarz_patches = leaf_schwarz_patches
        self._leaf_schwarz_inv_blocks = leaf_schwarz_inv_blocks
        self._leaf_schwarz_ov_scale = leaf_schwarz_ov_scale
        self._leaf_coupled_mask = leaf_coupled_mask
        self.hat_levels = tuple(hat_levels)
        self._hat_p_fine_0 = hat_p_fine_0
        self._hat_r_0_fine = hat_r_0_fine
        self._hat_bottom_pinv = hat_bottom_pinv
        self._hat_fine_near_csr = hat_fine_near_csr
        if hat_fine_near_csr is not None:
            csr_f = hat_fine_near_csr.tocsr()
            csr_f.sort_indices()
            self._hat_fine_near_csr = csr_f
            self._hat_fine_near_indptr: np.ndarray | None = np.ascontiguousarray(
                csr_f.indptr, dtype=np.int32
            )
            self._hat_fine_near_indices: np.ndarray | None = np.ascontiguousarray(
                csr_f.indices, dtype=np.int32
            )
            self._hat_fine_near_data: np.ndarray | None = np.ascontiguousarray(
                csr_f.data, dtype=np.float64
            )
            dg_f = np.asarray(csr_f.diagonal(), dtype=np.float64)
            max_dg = float(np.max(np.abs(dg_f))) if dg_f.size > 0 else 1.0
            self._hat_fine_diag_vals: np.ndarray | None = dg_f
            self._hat_fine_diag_inv: np.ndarray | None = np.where(
                np.abs(dg_f) > 1e-14 * max(max_dg, 1.0),
                1.0 / np.where(np.abs(dg_f) > 1e-14 * max(max_dg, 1.0), dg_f, 1.0),
                0.0,
            )
        else:
            self._hat_fine_near_indptr = None
            self._hat_fine_near_indices = None
            self._hat_fine_near_data = None
            self._hat_fine_diag_vals = None
            self._hat_fine_diag_inv = None
        self._energy_orthonormal = bool(energy_orthonormal)
        self._energy_parent_detail = energy_parent_detail
        self._detail_project_coarse_sym = bool(detail_project_coarse_sym)
        self._rank1_stab_alpha = float(rank1_stab_alpha)
        self._use_skel_far = bool(use_skel_far)
        self.levels = tuple(levels)
        self._bottom_lu = bottom_lu
        self._bottom_box_idx, self._bottom_mode_idx = bottom_active_map
        self.stats = stats
        self._fine_matvec = fine_matvec

        if self.n_components == 1:
            self._dof_perm = self.tree.perm
            self._dof_inv_perm = self.tree.inv_perm
            self._dof_leaf_starts = self.tree.leaf_starts
            self._dof_leaf_ends = self.tree.leaf_ends
        else:
            c_rng = np.arange(self.n_components, dtype=np.int64)
            self._dof_perm = np.ascontiguousarray(
                (
                    self.n_components * self.tree.perm[:, None]
                    + c_rng[None, :]
                ).ravel(),
                dtype=np.int64,
            )
            self._dof_inv_perm = np.ascontiguousarray(
                (
                    self.n_components * self.tree.inv_perm[:, None]
                    + c_rng[None, :]
                ).ravel(),
                dtype=np.int64,
            )
            self._dof_leaf_starts = np.ascontiguousarray(
                self.n_components * self.tree.leaf_starts, dtype=np.int64
            )
            self._dof_leaf_ends = np.ascontiguousarray(
                self.n_components * self.tree.leaf_ends, dtype=np.int64
            )

        if config.use_weight_scaling:
            w_safe = np.maximum(np.asarray(weights, dtype=np.float64), 1e-30)
            sw_node = np.sqrt(w_safe)
            self._sqrt_w = (
                sw_node
                if self.n_components == 1
                else np.repeat(sw_node, self.n_components)
            )
            self._inv_sqrt_w = 1.0 / self._sqrt_w
        else:
            self._sqrt_w = np.ones(self.n_fine_dofs, dtype=np.float64)
            self._inv_sqrt_w = np.ones(self.n_fine_dofs, dtype=np.float64)
        self._sqrt_w_perm = self._sqrt_w[self._dof_perm]
        self._leaf_sym_omega: float = float(config.omega)
        self._coarse_sym_omegas: list[float] = [
            float(config.omega) for _ in self.levels
        ]

        # Precompute whether any strictly coarser level k > lev has List-2 pairs
        n_levs_tot = len(self.levels)
        has_far = [False] * n_levs_tot
        seen_l2 = False
        for k in range(n_levs_tot - 1, -1, -1):
            has_far[k] = seen_l2
            if int(self.levels[k].list2_tgt.size) > 0:
                seen_l2 = True
        self._has_far_list2: tuple[bool, ...] = tuple(has_far)

        # Cache contiguous BSR views & flat leaf smoother buffers for C99 apply
        self._c_lib: ctypes.CDLL | None = (
            _get_mg_compiled_lib()
            if (config.use_compiled_c and not self.is_complex)
            else None
        )
        self._leaf_d0_inv_offsets: np.ndarray | None = None
        self._leaf_d0_inv_flat: np.ndarray | None = None
        self._leaf_ras_coupled_i32: np.ndarray | None = None
        self._leaf_ras_idx_offsets: np.ndarray | None = None
        self._leaf_ras_idx_flat: np.ndarray | None = None
        self._leaf_ras_inv_offsets: np.ndarray | None = None
        self._leaf_ras_inv_flat: np.ndarray | None = None
        if self._c_lib is not None and self._leaf_d0_inv:
            n_lf = len(self._leaf_d0_inv)
            lf_ns = self._dof_leaf_ends - self._dof_leaf_starts
            d0_offs = np.zeros(n_lf, dtype=np.int64)
            if n_lf > 1:
                np.cumsum(lf_ns[:-1] * lf_ns[:-1], out=d0_offs[1:])
            tot_d0 = int(np.sum(lf_ns * lf_ns))
            d0_flat = np.empty(max(1, tot_d0), dtype=np.float64)
            for b, inv_b in enumerate(self._leaf_d0_inv):
                nb = int(lf_ns[b])
                if nb > 0 and inv_b.shape == (nb, nb):
                    o0 = int(d0_offs[b])
                    d0_flat[o0 : o0 + nb * nb] = np.ascontiguousarray(
                        inv_b, dtype=np.float64
                    ).ravel()
            self._leaf_d0_inv_offsets = d0_offs
            self._leaf_d0_inv_flat = d0_flat

            if (
                config.smoother == "list1_strong_coupling"
                and self._leaf_schwarz_mode == "ras"
                and self._leaf_coupled_mask is not None
                and len(self._leaf_schwarz_patches) == n_lf
            ):
                coup_i32 = np.ascontiguousarray(
                    self._leaf_coupled_mask.astype(np.int32)
                )
                p_lens = np.array(
                    [
                        int(self._leaf_schwarz_patches[b].size)
                        if coup_i32[b]
                        else 0
                        for b in range(n_lf)
                    ],
                    dtype=np.int64,
                )
                p_idx_offs = np.zeros(n_lf + 1, dtype=np.int64)
                np.cumsum(p_lens, out=p_idx_offs[1:])
                p_inv_sizes = lf_ns * p_lens
                p_inv_offs = np.zeros(n_lf, dtype=np.int64)
                if n_lf > 1:
                    np.cumsum(p_inv_sizes[:-1], out=p_inv_offs[1:])
                p_idx_flat = np.empty(max(1, int(p_idx_offs[-1])), dtype=np.int64)
                p_inv_flat = np.empty(
                    max(1, int(np.sum(p_inv_sizes))), dtype=np.float64
                )
                for b in range(n_lf):
                    if coup_i32[b]:
                        p0, p1 = int(p_idx_offs[b]), int(p_idx_offs[b + 1])
                        p_idx_flat[p0:p1] = self._leaf_schwarz_patches[b]
                        io0 = int(p_inv_offs[b])
                        isz = int(p_inv_sizes[b])
                        p_inv_flat[io0 : io0 + isz] = np.ascontiguousarray(
                            self._leaf_schwarz_inv_blocks[b], dtype=np.float64
                        ).ravel()
                self._leaf_ras_coupled_i32 = coup_i32
                self._leaf_ras_idx_offsets = p_idx_offs
                self._leaf_ras_idx_flat = p_idx_flat
                self._leaf_ras_inv_offsets = p_inv_offs
                self._leaf_ras_inv_flat = p_inv_flat

        # Precompute contiguous BSR & skeleton views per level for C99 matvecs
        self._level_bsr_c: list[
            tuple[
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray | None,
                np.ndarray | None,
                np.ndarray | None,
                np.ndarray,
            ]
        ] = []
        self._level_skel_c: list[
            tuple[
                tuple[np.ndarray, ...] | None,
                tuple[np.ndarray, np.ndarray, np.ndarray] | None,
                tuple[np.ndarray, np.ndarray, np.ndarray] | None,
                tuple[np.ndarray, np.ndarray, np.ndarray] | None,
                np.ndarray,
            ]
        ] = []
        if self._c_lib is not None:
            for lv in self.levels:
                l1_ip = np.ascontiguousarray(lv.list1_bsr.indptr, dtype=np.int32)
                l1_ix = np.ascontiguousarray(lv.list1_bsr.indices, dtype=np.int32)
                l1_dt = np.ascontiguousarray(lv.list1_bsr.data, dtype=np.float64)
                if lv.list2_bsr.nnz > 0:
                    l2_ip: np.ndarray | None = np.ascontiguousarray(
                        lv.list2_bsr.indptr, dtype=np.int32
                    )
                    l2_ix: np.ndarray | None = np.ascontiguousarray(
                        lv.list2_bsr.indices, dtype=np.int32
                    )
                    l2_dt: np.ndarray | None = np.ascontiguousarray(
                        lv.list2_bsr.data, dtype=np.float64
                    )
                else:
                    l2_ip, l2_ix, l2_dt = None, None, None
                rk_c = np.ascontiguousarray(lv.ranks, dtype=np.int64)
                self._level_bsr_c.append(
                    (l1_ip, l1_ix, l1_dt, l2_ip, l2_ix, l2_dt, rk_c)
                )
                cm_c: tuple[np.ndarray, ...] | None = (
                    tuple(
                        np.ascontiguousarray(
                            lv.curl_m[:, a, :, :], dtype=np.float64
                        )
                        for a in range(self.spec.dim)
                    )
                    if lv.curl_m is not None
                    else None
                )
                sr_c: tuple[np.ndarray, np.ndarray, np.ndarray] | None = (
                    (
                        np.ascontiguousarray(
                            lv.skel_restrict_bsr.indptr, dtype=np.int32
                        ),
                        np.ascontiguousarray(
                            lv.skel_restrict_bsr.indices, dtype=np.int32
                        ),
                        np.ascontiguousarray(
                            lv.skel_restrict_bsr.data, dtype=np.float64
                        ),
                    )
                    if lv.skel_restrict_bsr is not None
                    else None
                )
                sp_c: tuple[np.ndarray, np.ndarray, np.ndarray] | None = (
                    (
                        np.ascontiguousarray(
                            lv.skel_prolong_bsr.indptr, dtype=np.int32
                        ),
                        np.ascontiguousarray(
                            lv.skel_prolong_bsr.indices, dtype=np.int32
                        ),
                        np.ascontiguousarray(
                            lv.skel_prolong_bsr.data, dtype=np.float64
                        ),
                    )
                    if lv.skel_prolong_bsr is not None
                    else None
                )
                sl_c: tuple[np.ndarray, np.ndarray, np.ndarray] | None = (
                    (
                        np.ascontiguousarray(
                            lv.list2_skel_sl_bsr.indptr, dtype=np.int32
                        ),
                        np.ascontiguousarray(
                            lv.list2_skel_sl_bsr.indices, dtype=np.int32
                        ),
                        np.ascontiguousarray(
                            lv.list2_skel_sl_bsr.data, dtype=np.float64
                        ),
                    )
                    if (
                        lv.list2_skel_sl_bsr is not None
                        and lv.list2_skel_sl_bsr.nnz > 0
                    )
                    else None
                )
                sk_cnt = np.ascontiguousarray(lv.skel_counts, dtype=np.int64)
                self._level_skel_c.append((cm_c, sr_c, sp_c, sl_c, sk_cnt))

        self.total_apply_ms: float = 0.0
        self.n_applies: int = 0

    def reset_timers(self) -> None:
        """Reset accumulated preconditioner apply time and call counter."""
        self.total_apply_ms = 0.0
        self.n_applies = 0

    # ---- Transfer & level-operator primitives ----

    def _restrict_fine_to_level0(self, v_tilde_perm: np.ndarray) -> np.ndarray:
        """Restrict fine permuted vector ``v_tilde_perm`` to coarse level 0."""
        lev0 = self.levels[0]
        dt = v_tilde_perm.dtype
        out = np.zeros((lev0.n_boxes, lev0.r_pad), dtype=dt)
        starts = self._dof_leaf_starts
        ends = self._dof_leaf_ends
        for b in range(lev0.n_boxes):
            q_b = self._leaf_q_list[b]
            r_b = q_b.shape[1]
            if r_b > 0:
                out[b, :r_b] = q_b.T @ v_tilde_perm[starts[b] : ends[b]]
        return out

    def _prolongate_level0_to_fine(self, u0: np.ndarray) -> np.ndarray:
        """Prolongate coarse level-0 modal vector ``u0`` to fine permuted nodes."""
        lev0 = self.levels[0]
        dt = u0.dtype
        out = np.zeros(self.n_fine_dofs, dtype=dt)
        starts = self._dof_leaf_starts
        ends = self._dof_leaf_ends
        for b in range(lev0.n_boxes):
            q_b = self._leaf_q_list[b]
            r_b = q_b.shape[1]
            if r_b > 0:
                out[starts[b] : ends[b]] = q_b @ u0[b, :r_b]
        return out

    def _restrict_coarse(self, lev: int, u_child: np.ndarray) -> np.ndarray:
        """Restrict modal vector from coarse level ``lev`` to ``lev + 1``."""
        parent_lev = self.levels[lev + 1]
        r_bsr = parent_lev.restrict_bsr
        assert r_bsr is not None
        out_flat = r_bsr @ u_child.ravel()
        return out_flat.reshape(parent_lev.n_boxes, parent_lev.r_pad)

    def _prolongate_coarse(self, lev: int, u_parent: np.ndarray) -> np.ndarray:
        """Prolongate modal vector from coarse level ``lev + 1`` to ``lev``."""
        parent_lev = self.levels[lev + 1]
        child_lev = self.levels[lev]
        p_bsr = parent_lev.prolong_bsr
        assert p_bsr is not None
        out_flat = p_bsr @ u_parent.ravel()
        return out_flat.reshape(child_lev.n_boxes, child_lev.r_pad)

    def _apply_skel_far_curl_c(
        self, lev: int, u_box_c: np.ndarray, y_box_c: np.ndarray
    ) -> None:
        """Accumulate multi-level hypersingular curl far-field in C99+OpenMP.

        Batches all ``dim`` curl channels together in ``mg_apply_bsr_matvec_k_f64``
        so every List-2 skeleton block is read from DRAM once instead of ``dim``
        times.
        """
        lib_c = self._c_lib
        assert lib_c is not None
        n_levs = len(self.levels)
        l_base = self.levels[lev]
        dim = self.spec.dim
        n_th = int(self.config.n_threads)
        cm_c = self._level_skel_c[lev][0]
        assert cm_c is not None
        q_cur = np.empty((dim, l_base.n_boxes, l_base.s_pad), dtype=np.float64)
        for a in range(dim):
            lib_c.mg_modal_to_skel_f64(
                int(l_base.n_boxes),
                int(l_base.r_pad),
                int(l_base.s_pad),
                _mg_as_f64_ptr(cm_c[a]),
                _mg_as_f64_ptr(u_box_c),
                _mg_as_f64_ptr(q_cur[a]),
                n_th,
            )
        up_q: list[np.ndarray] = [q_cur]
        for k in range(lev, n_levs - 1):
            lk = self.levels[k]
            lp = self.levels[k + 1]
            sr_c = self._level_skel_c[k + 1][1]
            assert sr_c is not None
            q_nxt = np.empty((dim, lp.n_boxes, lp.s_pad), dtype=np.float64)
            lib_c.mg_apply_bsr_matvec_k_f64(
                int(dim),
                int(lp.n_boxes),
                int(lk.n_boxes),
                int(lp.s_pad),
                int(lk.s_pad),
                _mg_as_i64_ptr(self._level_skel_c[k + 1][4]),
                _mg_as_i64_ptr(self._level_skel_c[k][4]),
                _mg_as_i32_ptr(sr_c[0]),
                _mg_as_i32_ptr(sr_c[1]),
                _mg_as_f64_ptr(sr_c[2]),
                _mg_as_f64_ptr(q_cur),
                _mg_as_f64_ptr(q_nxt),
                0,
                n_th,
            )
            q_cur = q_nxt
            up_q.append(q_cur)

        top = self.levels[n_levs - 1]
        sl_top = self._level_skel_c[n_levs - 1][3]
        loc_f = np.zeros((dim, top.n_boxes, top.s_pad), dtype=np.float64)
        if sl_top is not None:
            sk_top = self._level_skel_c[n_levs - 1][4]
            lib_c.mg_apply_bsr_matvec_k_f64(
                int(dim),
                int(top.n_boxes),
                int(top.n_boxes),
                int(top.s_pad),
                int(top.s_pad),
                _mg_as_i64_ptr(sk_top),
                _mg_as_i64_ptr(sk_top),
                _mg_as_i32_ptr(sl_top[0]),
                _mg_as_i32_ptr(sl_top[1]),
                _mg_as_f64_ptr(sl_top[2]),
                _mg_as_f64_ptr(up_q[-1]),
                _mg_as_f64_ptr(loc_f),
                0,
                n_th,
            )

        for k in range(n_levs - 2, lev, -1):
            lk = self.levels[k]
            lp = self.levels[k + 1]
            sp_c = self._level_skel_c[k + 1][2]
            assert sp_c is not None
            loc_nxt = np.empty((dim, lk.n_boxes, lk.s_pad), dtype=np.float64)
            lib_c.mg_apply_bsr_matvec_k_f64(
                int(dim),
                int(lk.n_boxes),
                int(lp.n_boxes),
                int(lk.s_pad),
                int(lp.s_pad),
                _mg_as_i64_ptr(self._level_skel_c[k][4]),
                _mg_as_i64_ptr(self._level_skel_c[k + 1][4]),
                _mg_as_i32_ptr(sp_c[0]),
                _mg_as_i32_ptr(sp_c[1]),
                _mg_as_f64_ptr(sp_c[2]),
                _mg_as_f64_ptr(loc_f),
                _mg_as_f64_ptr(loc_nxt),
                0,
                n_th,
            )
            sl_k = self._level_skel_c[k][3]
            if sl_k is not None:
                sk_k = self._level_skel_c[k][4]
                lib_c.mg_apply_bsr_matvec_k_f64(
                    int(dim),
                    int(lk.n_boxes),
                    int(lk.n_boxes),
                    int(lk.s_pad),
                    int(lk.s_pad),
                    _mg_as_i64_ptr(sk_k),
                    _mg_as_i64_ptr(sk_k),
                    _mg_as_i32_ptr(sl_k[0]),
                    _mg_as_i32_ptr(sl_k[1]),
                    _mg_as_f64_ptr(sl_k[2]),
                    _mg_as_f64_ptr(up_q[k - lev]),
                    _mg_as_f64_ptr(loc_nxt),
                    1,
                    n_th,
                )
            loc_f = loc_nxt

        sp0 = self._level_skel_c[lev + 1][2]
        assert sp0 is not None
        lp0 = self.levels[lev + 1]
        loc_base = np.empty((dim, l_base.n_boxes, l_base.s_pad), dtype=np.float64)
        lib_c.mg_apply_bsr_matvec_k_f64(
            int(dim),
            int(l_base.n_boxes),
            int(lp0.n_boxes),
            int(l_base.s_pad),
            int(lp0.s_pad),
            _mg_as_i64_ptr(self._level_skel_c[lev][4]),
            _mg_as_i64_ptr(self._level_skel_c[lev + 1][4]),
            _mg_as_i32_ptr(sp0[0]),
            _mg_as_i32_ptr(sp0[1]),
            _mg_as_f64_ptr(sp0[2]),
            _mg_as_f64_ptr(loc_f),
            _mg_as_f64_ptr(loc_base),
            0,
            n_th,
        )
        for a in range(dim):
            lib_c.mg_skel_to_modal_add_f64(
                int(l_base.n_boxes),
                int(l_base.r_pad),
                int(l_base.s_pad),
                1.0,
                _mg_as_f64_ptr(cm_c[a]),
                _mg_as_f64_ptr(loc_base[a]),
                _mg_as_f64_ptr(y_box_c),
                n_th,
            )

    def _apply_rank1_far_add(
        self, lev: int, u_lev: np.ndarray, y_box: np.ndarray
    ) -> np.ndarray:
        """Add coarser-level rank-1 stabilization far-field term to ``y_box``."""
        l_base = self.levels[lev]
        if l_base.rank1_v is None or abs(self._rank1_stab_alpha) == 0.0:
            return y_box
        n_levs = len(self.levels)
        dt_u = u_lev.dtype
        s_cur = np.einsum("bkr,br->bk", l_base.rank1_v, u_lev)
        up_s: list[np.ndarray] = [s_cur]
        for k in range(lev, n_levs - 1):
            p_of = self.tree.levels[k].parent_of
            assert p_of is not None
            s_nxt = np.zeros(
                (self.levels[k + 1].n_boxes, s_cur.shape[1]), dtype=dt_u
            )
            np.add.at(s_nxt, p_of, s_cur)
            s_cur = s_nxt
            up_s.append(s_cur)
        top = self.levels[n_levs - 1]
        loc_r1 = np.asarray(
            self._rank1_stab_alpha * (top.list2_adj_csr @ up_s[-1])
            if top.list2_adj_csr is not None
            else np.zeros_like(up_s[-1]),
            dtype=dt_u,
        )
        for k in range(n_levs - 2, lev, -1):
            p_of = self.tree.levels[k].parent_of
            assert p_of is not None
            lk = self.levels[k]
            if lk.list2_adj_csr is not None:
                add_k = np.asarray(
                    self._rank1_stab_alpha
                    * (lk.list2_adj_csr @ up_s[k - lev]),
                    dtype=dt_u,
                )
                loc_r1 = loc_r1[p_of] + add_k
            else:
                loc_r1 = loc_r1[p_of]
        p_of0 = self.tree.levels[lev].parent_of
        assert p_of0 is not None
        loc_r1_lev = loc_r1[p_of0]
        y_box += np.einsum("bkr,bk->br", l_base.rank1_v, loc_r1_lev)
        return y_box

    def apply_level_operator(self, lev: int, u_lev: np.ndarray) -> np.ndarray:
        """Apply the exact hierarchical :math:`O(N_\\ell)` operator :math:`A_\\ell`.

        Parameters
        ----------
        lev:
            Coarse level index in ``0 .. n_coarse_levels - 1``.
        u_lev:
            Modal array of shape ``(n_boxes_lev, r_pad_lev)``.

        Returns
        -------
        np.ndarray
            Result of shape ``(n_boxes_lev, r_pad_lev)``.
        """
        n_levs = len(self.levels)
        l_base = self.levels[lev]
        if self._use_skel_far:
            if l_base.exact_dense_op is not None:
                out_e = np.zeros_like(u_lev)
                act = np.concatenate(
                    [
                        u_lev[b, : int(l_base.ranks[b])]
                        for b in range(l_base.n_boxes)
                    ]
                )
                y_act = l_base.exact_dense_op @ act
                for b in range(l_base.n_boxes):
                    rb = int(l_base.ranks[b])
                    if rb > 0:
                        s0 = int(l_base.dof_starts[b])
                        out_e[b, :rb] = y_act[s0 : s0 + rb]
                return out_e
            # Local List-1 + same-level List-2
            lib_c = (
                self._c_lib
                if (
                    self._c_lib is not None
                    and not np.iscomplexobj(u_lev)
                    and lev < len(self._level_bsr_c)
                )
                else None
            )
            if lib_c is not None:
                (
                    l1_ip,
                    l1_ix,
                    l1_dt,
                    l2_ip,
                    l2_ix,
                    l2_dt,
                    rk_c,
                ) = self._level_bsr_c[lev]
                u_c = np.ascontiguousarray(u_lev, dtype=np.float64)
                out = np.empty((l_base.n_boxes, l_base.r_pad), dtype=np.float64)
                lib_c.mg_apply_box_l12_f64(
                    int(l_base.n_boxes),
                    int(l_base.r_pad),
                    _mg_as_i64_ptr(rk_c),
                    _mg_as_i32_ptr(l1_ip),
                    _mg_as_i32_ptr(l1_ix),
                    _mg_as_f64_ptr(l1_dt),
                    _mg_as_i32_ptr(l2_ip),
                    _mg_as_i32_ptr(l2_ix),
                    _mg_as_f64_ptr(l2_dt),
                    _mg_as_f64_ptr(u_c),
                    _mg_as_f64_ptr(out),
                    int(self.config.n_threads),
                )
            else:
                out = (
                    (l_base.list1_bsr @ u_lev.ravel())
                    + (l_base.list2_bsr @ u_lev.ravel())
                ).reshape(l_base.n_boxes, l_base.r_pad)
            if lev == n_levs - 1 or not self._has_far_list2[lev]:
                return out
            # Exact skeleton-space M2M -> M2L -> L2L for all coarser levels k > lev
            dt_u = u_lev.dtype
            dim = self.spec.dim

            def _run_skel_far_channel(
                q_lev_flat: np.ndarray,
                get_m2l: Callable[[OrthonormalBoxLevel, np.ndarray], np.ndarray],
            ) -> np.ndarray:
                up_q: list[np.ndarray] = [q_lev_flat]
                q_c = q_lev_flat
                for k in range(lev, n_levs - 1):
                    sr = self.levels[k + 1].skel_restrict_bsr
                    assert sr is not None
                    q_c = np.asarray(sr @ q_c, dtype=dt_u)
                    up_q.append(q_c)
                top = self.levels[n_levs - 1]
                loc_f = get_m2l(top, up_q[-1])
                for k in range(n_levs - 2, lev, -1):
                    lk = self.levels[k]
                    sp = self.levels[k + 1].skel_prolong_bsr
                    assert sp is not None
                    loc_f = np.asarray(sp @ loc_f, dtype=dt_u) + get_m2l(
                        lk, up_q[k - lev]
                    )
                sp0 = self.levels[lev + 1].skel_prolong_bsr
                assert sp0 is not None
                return np.asarray(sp0 @ loc_f, dtype=dt_u).reshape(
                    l_base.n_boxes, l_base.s_pad
                )

            if l_base.curl_m is not None:
                if lib_c is not None and lev < len(self._level_skel_c):
                    u_c_f = np.ascontiguousarray(u_lev, dtype=np.float64)
                    self._apply_skel_far_curl_c(lev, u_c_f, out)
                else:
                    for a in range(dim):
                        q_a = np.einsum(
                            "brs,br->bs", l_base.curl_m[:, a, :, :], u_lev
                        ).ravel()
                        loc_a = _run_skel_far_channel(
                            q_a,
                            lambda lv_k, qv: (
                                np.asarray(lv_k.list2_skel_sl_bsr @ qv, dtype=dt_u)
                                if lv_k.list2_skel_sl_bsr is not None
                                else np.zeros_like(qv)
                            ),
                        )
                        out = out + np.einsum(
                            "brs,bs->br", l_base.curl_m[:, a, :, :], loc_a
                        )

            if (
                self.n_components == 3
                and abs(self.gamma) > 0.0
                and l_base.vec_mono_m is not None
                and l_base.vec_mono_src_m is not None
            ):
                g_val_v = float(self.gamma.real)
                # Upward M2M for 3 skeleton channels
                up_q_v: list[list[np.ndarray]] = [[], [], []]
                for cj in range(3):
                    q_c = np.einsum(
                        "brs,br->bs", l_base.vec_mono_src_m[:, cj, :, :], u_lev
                    ).ravel()
                    up_q_v[cj].append(q_c)
                    for k in range(lev, n_levs - 1):
                        sr = self.levels[k + 1].skel_restrict_bsr
                        assert sr is not None
                        q_c = np.asarray(sr @ q_c, dtype=dt_u)
                        up_q_v[cj].append(q_c)
                # M2L + L2L for 3 target channels
                top = self.levels[n_levs - 1]
                for ci in range(3):
                    loc_f = np.zeros_like(up_q_v[0][-1])
                    if top.list2_skel_vec_sl_bsr is not None:
                        for cj in range(3):
                            loc_f = loc_f + np.asarray(
                                top.list2_skel_vec_sl_bsr[ci][cj]
                                @ up_q_v[cj][-1],
                                dtype=dt_u,
                            )
                    for k in range(n_levs - 2, lev, -1):
                        lk = self.levels[k]
                        sp = self.levels[k + 1].skel_prolong_bsr
                        assert sp is not None
                        loc_f = np.asarray(sp @ loc_f, dtype=dt_u)
                        if lk.list2_skel_vec_sl_bsr is not None:
                            for cj in range(3):
                                loc_f = loc_f + np.asarray(
                                    lk.list2_skel_vec_sl_bsr[ci][cj]
                                    @ up_q_v[cj][k - lev],
                                    dtype=dt_u,
                                )
                    sp0 = self.levels[lev + 1].skel_prolong_bsr
                    assert sp0 is not None
                    loc_i = np.asarray(sp0 @ loc_f, dtype=dt_u).reshape(
                        l_base.n_boxes, l_base.s_pad
                    )
                    out = out + g_val_v * np.einsum(
                        "brs,bs->br", l_base.vec_mono_m[:, ci, :, :], loc_i
                    )
            elif abs(self.gamma) > 0.0 and l_base.monopole_src_m is not None:
                g_val: Any = (
                    self.gamma
                    if np.issubdtype(dt_u, np.complexfloating)
                    else float(self.gamma.real)
                )
                q_m = np.einsum(
                    "brs,br->bs", l_base.monopole_src_m, u_lev
                ).ravel()
                loc_m = _run_skel_far_channel(
                    q_m,
                    lambda lv_k, qv: (
                        np.asarray(lv_k.list2_skel_sl_bsr @ qv, dtype=dt_u)
                        if lv_k.list2_skel_sl_bsr is not None
                        else np.zeros_like(qv)
                    ),
                )
                out = out + g_val * np.einsum(
                    "brs,bs->br", l_base.monopole_m, loc_m
                )

            if abs(self.beta) > 0.0:
                b_val: Any = (
                    self.beta
                    if np.issubdtype(dt_u, np.complexfloating)
                    else float(self.beta.real)
                )
                loc_dl = np.zeros(
                    (l_base.n_boxes, l_base.s_pad), dtype=dt_u
                )
                for a in range(dim):
                    q_d = np.einsum(
                        "brs,br->bs", l_base.dipole_m[:, a, :, :], u_lev
                    ).ravel()
                    loc_dl = loc_dl + _run_skel_far_channel(
                        q_d,
                        lambda lv_k, qv, _a=a: (
                            np.asarray(
                                lv_k.list2_skel_dl_bsr[_a] @ qv, dtype=dt_u
                            )
                            if lv_k.list2_skel_dl_bsr is not None
                            else np.zeros_like(qv)
                        ),
                    )
                out = out + b_val * np.einsum(
                    "brs,bs->br", l_base.monopole_m, loc_dl
                )

            if (
                l_base.rank1_v is not None
                and abs(self._rank1_stab_alpha) > 0.0
            ):
                out = self._apply_rank1_far_add(lev, u_lev, out)
            return out

        # 1. Upward M2M pass from lev to n_levs - 1 (L2-orthonormal: R P = I)
        up: list[np.ndarray] = [u_lev]
        cur = u_lev
        for k in range(lev, n_levs - 1):
            cur = self._restrict_coarse(k, cur)
            up.append(cur)

        # 2. Interaction pass (List-2 M2L) + downward L2L pass
        top_lev = self.levels[n_levs - 1]
        loc = (top_lev.list2_bsr @ up[-1].ravel()).reshape(
            top_lev.n_boxes, top_lev.r_pad
        )
        for k in range(n_levs - 2, lev - 1, -1):
            lk = self.levels[k]
            loc = self._prolongate_coarse(k, loc) + (
                lk.list2_bsr @ up[k - lev].ravel()
            ).reshape(lk.n_boxes, lk.r_pad)

        # 3. Add local List-1 near-field at level lev
        near = (l_base.list1_bsr @ u_lev.ravel()).reshape(
            l_base.n_boxes, l_base.r_pad
        )
        return near + loc

    def apply_hat_level_operator(self, lev: int, u_vert: np.ndarray) -> np.ndarray:
        """Apply the exact :math:`O(N_\\ell)` conforming trilinear-hat operator.

        Evaluates ``E_l^T A_l^{box} E_l u`` satisfying exact Galerkin nesting
        ``A_{l+1}^{hat} = P_l^T A_l^{hat} P_l`` for both unsplit and
        sheet-split trilinear-hat hierarchies.
        """
        hl = self.hat_levels[lev]
        lv = self.levels[lev]
        u_arr = np.asarray(u_vert)
        lib_c = (
            self._c_lib
            if (
                self._c_lib is not None
                and not np.iscomplexobj(u_arr)
                and lv.exact_dense_op is None
                and lev < len(self._level_bsr_c)
            )
            else None
        )
        can_c_far = bool(
            (not self._has_far_list2[lev])
            or (
                self._use_skel_far
                and lv.curl_m is not None
                and abs(self.gamma) == 0.0
                and abs(self.beta) == 0.0
                and lev < len(self._level_skel_c)
            )
        )
        if lib_c is not None and can_c_far:
            # Fast fused C99+OpenMP path: gather -> (L1 + L2 + far) -> scatter
            (
                l1_ip,
                l1_ix,
                l1_dt,
                l2_ip,
                l2_ix,
                l2_dt,
                rk_c,
            ) = self._level_bsr_c[lev]
            u_c = np.ascontiguousarray(u_arr, dtype=np.float64)
            u_box_c = np.empty((hl.n_boxes, lv.r_pad), dtype=np.float64)
            y_box_c = np.empty((hl.n_boxes, lv.r_pad), dtype=np.float64)
            y_vert_c = np.empty(hl.n_verts, dtype=np.float64)
            has_far = self._has_far_list2[lev] and lev < len(self.levels) - 1
            lib_c.mg_apply_hat_local_op_f64(
                int(hl.n_boxes),
                int(lv.r_pad),
                int(hl.n_verts),
                _mg_as_i64_ptr(rk_c),
                _mg_as_i64_ptr(hl.box_vert_ids),
                _mg_as_i32_ptr(l1_ip),
                _mg_as_i32_ptr(l1_ix),
                _mg_as_f64_ptr(l1_dt),
                _mg_as_i32_ptr(l2_ip),
                _mg_as_i32_ptr(l2_ix),
                _mg_as_f64_ptr(l2_dt),
                _mg_as_f64_ptr(u_c),
                _mg_as_f64_ptr(u_box_c),
                _mg_as_f64_ptr(y_box_c),
                _mg_as_f64_ptr(y_vert_c),
                0 if has_far else 1,
                int(self.config.n_threads),
            )
            if has_far:
                self._apply_skel_far_curl_c(lev, u_box_c, y_box_c)
                if lv.rank1_v is not None and abs(self._rank1_stab_alpha) > 0.0:
                    y_box_c = self._apply_rank1_far_add(lev, u_box_c, y_box_c)
                lib_c.mg_hat_scatter_add_f64(
                    int(hl.n_boxes),
                    int(lv.r_pad),
                    int(hl.n_verts),
                    _mg_as_i64_ptr(hl.box_vert_ids),
                    _mg_as_f64_ptr(y_box_c),
                    _mg_as_f64_ptr(y_vert_c),
                )
            return y_vert_c
        u_box = np.asarray(hl.e_mat @ u_arr).reshape(hl.n_boxes, lv.r_pad)
        y_box = self.apply_level_operator(lev, u_box)
        return np.asarray(hl.e_mat_t @ y_box.ravel(), dtype=y_box.dtype)

    def _solve_hat_bottom(self, f_bot: np.ndarray) -> np.ndarray:
        """Solve the coarsest trilinear-hat system via SPD pseudoinverse."""
        assert self._hat_bottom_pinv is not None
        return np.asarray(self._hat_bottom_pinv @ f_bot, dtype=f_bot.dtype)

    def _apply_hat_smoother(
        self,
        lev: int,
        r_vert: np.ndarray,
        *,
        direction: Literal["forward", "backward", "sym"] = "sym",
        omega: float | None = None,
    ) -> np.ndarray:
        """Apply Jacobi, coupled vertex-sheet-block, or point SymGS smoother."""
        hl = self.hat_levels[lev]
        w = self.config.omega if omega is None else float(omega)
        if self.config.smoother == "vertex_sheet_block":
            if not hl.vertex_sheet_groups:
                return w * (hl.diag_inv * r_vert)
            if (
                self._c_lib is not None
                and not np.iscomplexobj(r_vert)
                and hl.vs_unsplit_idx_i32 is not None
                and hl.unsplit_diag_inv is not None
                and hl.vs_split_grp_offsets is not None
                and hl.vs_split_grp_vids is not None
                and hl.vs_split_inv_offsets is not None
                and hl.vs_split_inv_data is not None
            ):
                r_c = np.ascontiguousarray(r_vert, dtype=np.float64)
                out_c = np.empty(hl.n_verts, dtype=np.float64)
                self._c_lib.mg_apply_vertex_sheet_block_f64(
                    int(hl.n_verts),
                    int(hl.vs_unsplit_idx_i32.size),
                    _mg_as_i32_ptr(hl.vs_unsplit_idx_i32),
                    _mg_as_f64_ptr(hl.unsplit_diag_inv),
                    int(hl.n_split_verts),
                    _mg_as_i32_ptr(hl.vs_split_grp_offsets),
                    _mg_as_i32_ptr(hl.vs_split_grp_vids),
                    _mg_as_i64_ptr(hl.vs_split_inv_offsets),
                    _mg_as_f64_ptr(hl.vs_split_inv_data),
                    float(w),
                    _mg_as_f64_ptr(r_c),
                    _mg_as_f64_ptr(out_c),
                )
                return out_c
            out = np.zeros_like(r_vert)
            if (
                hl.unsplit_vert_idx is not None
                and hl.unsplit_diag_inv is not None
                and hl.unsplit_vert_idx.size > 0
            ):
                out[hl.unsplit_vert_idx] = (
                    hl.unsplit_diag_inv * r_vert[hl.unsplit_vert_idx]
                )
            for grp, inv_b in zip(
                hl.vertex_sheet_groups, hl.vertex_sheet_inv_blocks, strict=True
            ):
                out[grp] = inv_b @ r_vert[grp]
            return w * out
        if self.config.smoother == "sym_gauss_seidel":
            use_c = self.config.use_compiled_c
            if direction == "forward":
                w_gs = min(max(w, 1e-4), 1.95)
                return _apply_csr_gs_sweep(
                    hl.near_indptr,
                    hl.near_indices,
                    hl.near_data,
                    hl.diag_inv,
                    r_vert,
                    w_gs,
                    +1,
                    use_compiled_c=use_c,
                )
            if direction == "backward":
                w_gs = min(max(w, 1e-4), 1.95)
                return _apply_csr_gs_sweep(
                    hl.near_indptr,
                    hl.near_indices,
                    hl.near_data,
                    hl.diag_inv,
                    r_vert,
                    w_gs,
                    -1,
                    use_compiled_c=use_c,
                )
            # Strictly SPD symmetric point Gauss-Seidel scaled by outer omega:
            # omega * (D + U)^{-1} D (D + L)^{-1}
            z1 = _apply_csr_gs_sweep(
                hl.near_indptr,
                hl.near_indices,
                hl.near_data,
                hl.diag_inv,
                r_vert,
                1.0,
                +1,
                use_compiled_c=use_c,
            )
            mid = hl.diag_vals * z1
            z2 = _apply_csr_gs_sweep(
                hl.near_indptr,
                hl.near_indices,
                hl.near_data,
                hl.diag_inv,
                mid,
                1.0,
                -1,
                use_compiled_c=use_c,
            )
            return w * z2
        # Cheap diagonal Jacobi (NO overlapping Schwarz)
        return w * (hl.diag_inv * r_vert)

    def _apply_hat_fine_smoother(
        self,
        r_tilde_perm: np.ndarray,
        *,
        direction: Literal["forward", "backward", "sym"] = "sym",
        omega: float | None = None,
    ) -> np.ndarray:
        """Apply cheap fine-level Jacobi or sparse point SymGS (zero Schwarz)."""
        w = self.config.omega if omega is None else float(omega)
        sm = self.config.smoother
        if (
            sm == "sym_gauss_seidel"
            and self._hat_fine_near_indptr is not None
            and self._hat_fine_near_indices is not None
            and self._hat_fine_near_data is not None
            and self._hat_fine_diag_vals is not None
            and self._hat_fine_diag_inv is not None
        ):
            use_c = self.config.use_compiled_c
            if direction == "forward":
                w_gs = min(max(w, 1e-4), 1.95)
                return _apply_csr_gs_sweep(
                    self._hat_fine_near_indptr,
                    self._hat_fine_near_indices,
                    self._hat_fine_near_data,
                    self._hat_fine_diag_inv,
                    r_tilde_perm,
                    w_gs,
                    +1,
                    use_compiled_c=use_c,
                )
            if direction == "backward":
                w_gs = min(max(w, 1e-4), 1.95)
                return _apply_csr_gs_sweep(
                    self._hat_fine_near_indptr,
                    self._hat_fine_near_indices,
                    self._hat_fine_near_data,
                    self._hat_fine_diag_inv,
                    r_tilde_perm,
                    w_gs,
                    -1,
                    use_compiled_c=use_c,
                )
            z1 = _apply_csr_gs_sweep(
                self._hat_fine_near_indptr,
                self._hat_fine_near_indices,
                self._hat_fine_near_data,
                self._hat_fine_diag_inv,
                r_tilde_perm,
                1.0,
                +1,
                use_compiled_c=use_c,
            )
            mid = self._hat_fine_diag_vals * z1
            z2 = _apply_csr_gs_sweep(
                self._hat_fine_near_indptr,
                self._hat_fine_near_indices,
                self._hat_fine_near_data,
                self._hat_fine_diag_inv,
                mid,
                1.0,
                -1,
                use_compiled_c=use_c,
            )
            return w * z2
        if sm in ("block_jacobi", "vertex_sheet_block") and self._leaf_d0_inv:
            if (
                self._c_lib is not None
                and not np.iscomplexobj(r_tilde_perm)
                and self._leaf_d0_inv_offsets is not None
                and self._leaf_d0_inv_flat is not None
            ):
                r_c = np.ascontiguousarray(r_tilde_perm, dtype=np.float64)
                out_c = np.empty_like(r_c)
                self._c_lib.mg_apply_leaf_block_jacobi_f64(
                    len(self._leaf_d0_inv),
                    _mg_as_i64_ptr(self._dof_leaf_starts),
                    _mg_as_i64_ptr(self._dof_leaf_ends),
                    _mg_as_i64_ptr(self._leaf_d0_inv_offsets),
                    _mg_as_f64_ptr(self._leaf_d0_inv_flat),
                    float(w),
                    _mg_as_f64_ptr(r_c),
                    _mg_as_f64_ptr(out_c),
                    int(self.config.n_threads),
                )
                return out_c
            out = np.empty_like(r_tilde_perm)
            starts = self._dof_leaf_starts
            ends = self._dof_leaf_ends
            for b, inv_b in enumerate(self._leaf_d0_inv):
                s0, s1 = int(starts[b]), int(ends[b])
                out[s0:s1] = inv_b @ r_tilde_perm[s0:s1]
            return w * out
        # Point diagonal Jacobi
        if self._hat_fine_diag_inv is not None:
            return w * (self._hat_fine_diag_inv * r_tilde_perm)
        if self._leaf_diag_scalar_inv is not None:
            return w * (self._leaf_diag_scalar_inv * r_tilde_perm)
        return w * r_tilde_perm

    def _solve_bottom(self, f_bot: np.ndarray) -> np.ndarray:
        """Solve the coarsest bottom-level dense system via cached LU."""
        rhs_active = f_bot[self._bottom_box_idx, self._bottom_mode_idx]
        is_cplx_vec = bool(np.iscomplexobj(rhs_active))
        if is_cplx_vec and not self.is_complex:
            sol_active = sla.lu_solve(
                self._bottom_lu, np.real(rhs_active), check_finite=False
            ) + 1j * sla.lu_solve(
                self._bottom_lu, np.imag(rhs_active), check_finite=False
            )
        else:
            sol_active = sla.lu_solve(
                self._bottom_lu,
                rhs_active.astype(self.dtype, copy=False),
                check_finite=False,
            )
        out = np.zeros_like(f_bot, dtype=sol_active.dtype)
        out[self._bottom_box_idx, self._bottom_mode_idx] = sol_active
        return out

    # ---- Local smoothers (coarse & leaf) ----

    def _apply_coarse_gs_forward(
        self, lev: int, r_lev: np.ndarray, omega: float
    ) -> np.ndarray:
        """Apply forward block Gauss--Seidel ``(D/omega + L)^{-1} r``."""
        lv = self.levels[lev]
        u = np.zeros_like(r_lev)
        d_inv = lv.diag_box_inv
        ranks = lv.ranks
        for b in range(lv.n_boxes):
            rb = int(ranks[b])
            if rb == 0:
                continue
            rhs_b = r_lev[b, :rb].copy()
            for bs, blk in lv.gs_lower[b]:
                rs = int(ranks[bs])
                if rs > 0:
                    rhs_b = rhs_b - blk @ u[bs, :rs]
            u[b, :rb] = omega * (d_inv[b, :rb, :rb] @ rhs_b)
        return u

    def _apply_coarse_gs_backward(
        self, lev: int, r_lev: np.ndarray, omega: float
    ) -> np.ndarray:
        """Apply backward block Gauss--Seidel ``(D/omega + U)^{-1} r``."""
        lv = self.levels[lev]
        u = np.zeros_like(r_lev)
        d_inv = lv.diag_box_inv
        ranks = lv.ranks
        for b in range(lv.n_boxes - 1, -1, -1):
            rb = int(ranks[b])
            if rb == 0:
                continue
            rhs_b = r_lev[b, :rb].copy()
            for bs, blk in lv.gs_upper[b]:
                rs = int(ranks[bs])
                if rs > 0:
                    rhs_b = rhs_b - blk @ u[bs, :rs]
            u[b, :rb] = omega * (d_inv[b, :rb, :rb] @ rhs_b)
        return u

    def _apply_coarse_smoother(
        self,
        lev: int,
        r_lev: np.ndarray,
        *,
        direction: Literal["forward", "backward", "sym"] = "sym",
        omega: float | None = None,
    ) -> np.ndarray:
        """Apply configured smoother at coarse level ``lev``."""
        lv = self.levels[lev]
        sm = self.config.smoother
        w = self.config.omega if omega is None else float(omega)

        if sm == "block_jacobi":
            return w * np.einsum("bij,bj->bi", lv.diag_box_inv, r_lev, optimize=True)
        if sm == "damped_jacobi":
            return w * (lv.diag_scalar_inv * r_lev)
        if sm == "list1_strong_coupling":
            mask = lv.coupled_box_mask
            if lv.schwarz_mode == "as":
                ov = lv.schwarz_ov_scale
                assert ov is not None
                r_s = r_lev * ov
                out = np.zeros_like(r_lev)
                if mask is None:
                    out = np.einsum(
                        "bij,bj->bi", lv.diag_box_inv, r_s, optimize=True
                    )
                else:
                    sm_idx = np.nonzero(~mask)[0]
                    if sm_idx.size > 0:
                        out[sm_idx] = np.einsum(
                            "bij,bj->bi",
                            lv.diag_box_inv[sm_idx],
                            r_s[sm_idx],
                            optimize=True,
                        )
                    for b in np.nonzero(mask)[0]:
                        bi = int(b)
                        b_idx, m_idx = lv.schwarz_patches[bi]
                        inv_p = lv.schwarz_inv_blocks[bi]
                        if inv_p.size > 0:
                            out[b_idx, m_idx] += inv_p @ r_s[b_idx, m_idx]
                return w * (out * ov)
            # Selective RAS: cheap single-box Jacobi on smooth boxes,
            # tiny coupled patch only on strongly coupled boxes
            out = np.zeros_like(r_lev)
            if mask is None:
                out = np.einsum(
                    "bij,bj->bi", lv.diag_box_inv, r_lev, optimize=True
                )
            else:
                sm_idx = np.nonzero(~mask)[0]
                if sm_idx.size > 0:
                    out[sm_idx] = np.einsum(
                        "bij,bj->bi",
                        lv.diag_box_inv[sm_idx],
                        r_lev[sm_idx],
                        optimize=True,
                    )
                ranks = lv.ranks
                for b in np.nonzero(mask)[0]:
                    bi = int(b)
                    rb = int(ranks[bi])
                    b_idx, m_idx = lv.schwarz_patches[bi]
                    inv_own = lv.schwarz_inv_blocks[bi]
                    if rb > 0 and inv_own.size > 0:
                        out[bi, :rb] = inv_own @ r_lev[b_idx, m_idx]
            return w * out

        if sm == "overlapping_schwarz":
            if not lv.schwarz_inv_blocks:
                return w * np.einsum(
                    "bij,bj->bi", lv.diag_box_inv, r_lev, optimize=True
                )
            if lv.schwarz_mode == "as":
                ov = lv.schwarz_ov_scale
                assert ov is not None
                r_s = r_lev * ov
                out = np.zeros_like(r_lev)
                for (b_idx, m_idx), inv_p in zip(
                    lv.schwarz_patches, lv.schwarz_inv_blocks, strict=True
                ):
                    if inv_p.size > 0:
                        out[b_idx, m_idx] += inv_p @ r_s[b_idx, m_idx]
                return w * (out * ov)
            # Restricted additive Schwarz (RAS)
            out = np.zeros_like(r_lev)
            ranks = lv.ranks
            for b, ((b_idx, m_idx), inv_own) in enumerate(
                zip(lv.schwarz_patches, lv.schwarz_inv_blocks, strict=True)
            ):
                rb = int(ranks[b])
                if rb > 0 and inv_own.size > 0:
                    out[b, :rb] = inv_own @ r_lev[b_idx, m_idx]
            return w * out

        # sym_gauss_seidel
        w_gs = min(max(w, 1e-4), 1.95)
        if direction == "forward":
            return self._apply_coarse_gs_forward(lev, r_lev, w_gs)
        if direction == "backward":
            return self._apply_coarse_gs_backward(lev, r_lev, w_gs)
        # Strictly SPD symmetric Gauss-Seidel:
        # omega * (D + U)^{-1} D (D + L)^{-1} when used with Lanczos damping,
        # or SSOR (D/w + U)^{-1} ((2-w)/w D) (D/w + L)^{-1} when w != 1
        if self.config.cycle in ("symmetric_vcycle", "symmetric_wcycle"):
            z1 = self._apply_coarse_gs_forward(lev, r_lev, 1.0)
            mid = np.einsum("bij,bj->bi", lv.diag_blocks, z1, optimize=True)
            return w * self._apply_coarse_gs_backward(lev, mid, 1.0)
        z1 = self._apply_coarse_gs_forward(lev, r_lev, w_gs)
        mid = ((2.0 - w_gs) / w_gs) * np.einsum(
            "bij,bj->bi", lv.diag_blocks, z1, optimize=True
        )
        return self._apply_coarse_gs_backward(lev, mid, w_gs)

    def _apply_leaf_gs_forward(
        self, r_tilde_perm: np.ndarray, omega: float
    ) -> np.ndarray:
        """Apply forward leaf-box block Gauss--Seidel in permuted variables."""
        out = np.zeros_like(r_tilde_perm)
        starts = self._dof_leaf_starts
        ends = self._dof_leaf_ends
        for b, inv_b in enumerate(self._leaf_d0_inv):
            s0, s1 = int(starts[b]), int(ends[b])
            rhs_b = r_tilde_perm[s0:s1].copy()
            if b < len(self._leaf_gs_lower):
                for bs, blk in self._leaf_gs_lower[b]:
                    j0, j1 = int(starts[bs]), int(ends[bs])
                    rhs_b = rhs_b - blk @ out[j0:j1]
            out[s0:s1] = omega * (inv_b @ rhs_b)
        return out

    def _apply_leaf_gs_backward(
        self, r_tilde_perm: np.ndarray, omega: float
    ) -> np.ndarray:
        """Apply backward leaf-box block Gauss--Seidel in permuted variables."""
        out = np.zeros_like(r_tilde_perm)
        starts = self._dof_leaf_starts
        ends = self._dof_leaf_ends
        n_leaves = len(self._leaf_d0_inv)
        for b in range(n_leaves - 1, -1, -1):
            s0, s1 = int(starts[b]), int(ends[b])
            rhs_b = r_tilde_perm[s0:s1].copy()
            if b < len(self._leaf_gs_upper):
                for bs, blk in self._leaf_gs_upper[b]:
                    j0, j1 = int(starts[bs]), int(ends[bs])
                    rhs_b = rhs_b - blk @ out[j0:j1]
            out[s0:s1] = omega * (self._leaf_d0_inv[b] @ rhs_b)
        return out

    def _apply_leaf_smoother(
        self,
        r_tilde_perm: np.ndarray,
        *,
        direction: Literal["forward", "backward", "sym"] = "sym",
        omega: float | None = None,
    ) -> np.ndarray:
        """Apply configured fine-level leaf smoother in scaled permuted variables."""
        sm = self.config.smoother
        w = self.config.omega if omega is None else float(omega)
        starts = self._dof_leaf_starts
        ends = self._dof_leaf_ends

        if sm == "damped_jacobi" and self._leaf_diag_scalar_inv is not None:
            return w * (self._leaf_diag_scalar_inv * r_tilde_perm)

        if sm == "list1_strong_coupling":
            mask_f = self._leaf_coupled_mask
            if self._leaf_schwarz_mode == "as":
                ov = self._leaf_schwarz_ov_scale
                assert ov is not None
                r_s = r_tilde_perm * ov
                out = np.zeros_like(r_tilde_perm)
                for b, inv_b in enumerate(self._leaf_d0_inv):
                    if mask_f is not None and bool(mask_f[b]):
                        p_idx = self._leaf_schwarz_patches[b]
                        inv_p = self._leaf_schwarz_inv_blocks[b]
                        if p_idx.size > 0:
                            out[p_idx] += inv_p @ r_s[p_idx]
                    else:
                        s0, s1 = int(starts[b]), int(ends[b])
                        out[s0:s1] += inv_b @ r_s[s0:s1]
                return w * (out * ov)
            if (
                self._c_lib is not None
                and not np.iscomplexobj(r_tilde_perm)
                and self._leaf_d0_inv_offsets is not None
                and self._leaf_d0_inv_flat is not None
                and self._leaf_ras_coupled_i32 is not None
                and self._leaf_ras_idx_offsets is not None
                and self._leaf_ras_idx_flat is not None
                and self._leaf_ras_inv_offsets is not None
                and self._leaf_ras_inv_flat is not None
            ):
                r_c = np.ascontiguousarray(r_tilde_perm, dtype=np.float64)
                out_c = np.empty_like(r_c)
                self._c_lib.mg_apply_leaf_ras_f64(
                    len(self._leaf_d0_inv),
                    _mg_as_i64_ptr(self._dof_leaf_starts),
                    _mg_as_i64_ptr(self._dof_leaf_ends),
                    _mg_as_i32_ptr(self._leaf_ras_coupled_i32),
                    _mg_as_i64_ptr(self._leaf_d0_inv_offsets),
                    _mg_as_f64_ptr(self._leaf_d0_inv_flat),
                    _mg_as_i64_ptr(self._leaf_ras_idx_offsets),
                    _mg_as_i64_ptr(self._leaf_ras_idx_flat),
                    _mg_as_i64_ptr(self._leaf_ras_inv_offsets),
                    _mg_as_f64_ptr(self._leaf_ras_inv_flat),
                    float(w),
                    _mg_as_f64_ptr(r_c),
                    _mg_as_f64_ptr(out_c),
                    int(self.config.n_threads),
                )
                return out_c
            out = np.empty_like(r_tilde_perm)
            for b, inv_b in enumerate(self._leaf_d0_inv):
                s0, s1 = int(starts[b]), int(ends[b])
                if mask_f is not None and bool(mask_f[b]):
                    p_idx = self._leaf_schwarz_patches[b]
                    inv_own = self._leaf_schwarz_inv_blocks[b]
                    out[s0:s1] = inv_own @ r_tilde_perm[p_idx]
                else:
                    out[s0:s1] = inv_b @ r_tilde_perm[s0:s1]
            return (w * out) if w != 1.0 else out

        if sm == "overlapping_schwarz" and self._leaf_schwarz_inv_blocks:
            if self._leaf_schwarz_mode == "as":
                ov = self._leaf_schwarz_ov_scale
                assert ov is not None
                r_s = r_tilde_perm * ov
                out = np.zeros_like(r_tilde_perm)
                for p_idx, inv_p in zip(
                    self._leaf_schwarz_patches,
                    self._leaf_schwarz_inv_blocks,
                    strict=True,
                ):
                    if p_idx.size > 0:
                        out[p_idx] += inv_p @ r_s[p_idx]
                return w * (out * ov)
            out = np.zeros_like(r_tilde_perm)
            for b, (p_idx, inv_own) in enumerate(
                zip(
                    self._leaf_schwarz_patches,
                    self._leaf_schwarz_inv_blocks,
                    strict=True,
                )
            ):
                s0, s1 = int(starts[b]), int(ends[b])
                if p_idx.size > 0:
                    out[s0:s1] = inv_own @ r_tilde_perm[p_idx]
            return w * out

        if sm == "sym_gauss_seidel" and self._leaf_d0_blocks is not None:
            w_gs = min(max(w, 1e-4), 1.95)
            if direction == "forward":
                return self._apply_leaf_gs_forward(r_tilde_perm, w_gs)
            if direction == "backward":
                return self._apply_leaf_gs_backward(r_tilde_perm, w_gs)
            z1 = self._apply_leaf_gs_forward(r_tilde_perm, w_gs)
            mid = np.empty_like(z1)
            fac = (2.0 - w_gs) / w_gs
            for b, d_blk in enumerate(self._leaf_d0_blocks):
                s0, s1 = int(starts[b]), int(ends[b])
                mid[s0:s1] = fac * (d_blk @ z1[s0:s1])
            return self._apply_leaf_gs_backward(mid, w_gs)

        # Default block_jacobi
        if (
            self._c_lib is not None
            and not np.iscomplexobj(r_tilde_perm)
            and self._leaf_d0_inv_offsets is not None
            and self._leaf_d0_inv_flat is not None
        ):
            r_c = np.ascontiguousarray(r_tilde_perm, dtype=np.float64)
            out_c = np.empty_like(r_c)
            self._c_lib.mg_apply_leaf_block_jacobi_f64(
                len(self._leaf_d0_inv),
                _mg_as_i64_ptr(self._dof_leaf_starts),
                _mg_as_i64_ptr(self._dof_leaf_ends),
                _mg_as_i64_ptr(self._leaf_d0_inv_offsets),
                _mg_as_f64_ptr(self._leaf_d0_inv_flat),
                float(w),
                _mg_as_f64_ptr(r_c),
                _mg_as_f64_ptr(out_c),
                int(self.config.n_threads),
            )
            return out_c
        out = np.empty_like(r_tilde_perm)
        for b, inv_b in enumerate(self._leaf_d0_inv):
            s0, s1 = int(starts[b]), int(ends[b])
            out[s0:s1] = inv_b @ r_tilde_perm[s0:s1]
        return (w * out) if w != 1.0 else out

    # ---- Multigrid cycles ----

    def _apply_energy_parent_detail(
        self, lev: int, r_lev: np.ndarray
    ) -> np.ndarray:
        """Apply exact parent-block energy-orthogonal detail smoother
        :math:`A_{\\mathrm{ch}(P)}^{-1} - P_P P_P^T` (zero overlapping Schwarz).
        """
        out = np.zeros_like(r_lev)
        for b_idx, m_idx, a_ch_inv, p_mat in self._energy_parent_detail[lev]:
            rp = r_lev[b_idx, m_idx]
            out[b_idx, m_idx] = (a_ch_inv @ rp) - (p_mat @ (p_mat.T @ rp))
        return out

    def _apply_coarse_sym_unit(
        self, lev: int, r_lev: np.ndarray
    ) -> np.ndarray:
        """Apply unit-scaled symmetric coarse smoother for SPD V/W-cycles."""
        if self._energy_orthonormal and lev < len(self._energy_parent_detail):
            return self._apply_energy_parent_detail(lev, r_lev)
        if self._detail_project_coarse_sym:
            r_in = r_lev - self._prolongate_coarse(
                lev, self._restrict_coarse(lev, r_lev)
            )
            z = self._apply_coarse_smoother(
                lev, r_in, direction="sym", omega=1.0
            )
            return z - self._prolongate_coarse(
                lev, self._restrict_coarse(lev, z)
            )
        return self._apply_coarse_smoother(
            lev, r_lev, direction="sym", omega=1.0
        )

    def _vcycle_coarse(
        self, lev: int, f_lev: np.ndarray, *, n_coarse_calls: int = 1
    ) -> np.ndarray:
        """Recursive V-cycle (``gamma=1``) or W-cycle (``gamma=2``) coarse solve."""
        if lev == len(self.levels) - 1:
            return self._solve_bottom(f_lev)

        # Pre-smooth starting from u = 0 (first step needs zero matvec)
        u = self._apply_coarse_smoother(lev, f_lev, direction="forward")
        for _ in range(self.config.n_pre_smooth - 1):
            r = f_lev - self.apply_level_operator(lev, u)
            u = u + self._apply_coarse_smoother(lev, r, direction="forward")

        # Residual & restrict
        r = f_lev - self.apply_level_operator(lev, u)
        f_next = self._restrict_coarse(lev, r)

        # Coarse-grid solve (gamma=1 for V-cycle, gamma=2 for W-cycle)
        e_next = self._vcycle_coarse(
            lev + 1, f_next, n_coarse_calls=n_coarse_calls
        )
        if n_coarse_calls >= 2 and lev + 1 < len(self.levels) - 1:
            r_next = f_next - self.apply_level_operator(lev + 1, e_next)
            e_next = e_next + self._vcycle_coarse(
                lev + 1, r_next, n_coarse_calls=n_coarse_calls
            )

        # Prolongate & update
        u = u + self._prolongate_coarse(lev, e_next)

        # Post-smooth
        for _ in range(self.config.n_post_smooth):
            r = f_lev - self.apply_level_operator(lev, u)
            u = u + self._apply_coarse_smoother(lev, r, direction="backward")
        return u

    def _symmetric_vcycle_coarse(
        self, lev: int, f_lev: np.ndarray, *, n_coarse_calls: int = 1
    ) -> np.ndarray:
        """Strictly SPD multiplicative V-cycle (``gamma=1``) or W-cycle."""
        if lev == len(self.levels) - 1:
            return self._solve_bottom(f_lev)

        n_sm = max(1, int(self.config.n_pre_smooth))
        w_lev = self._coarse_sym_omegas[lev]
        # Pre-smooth with strictly SPD Lanczos-damped smoother w_lev * S_unit
        u = w_lev * self._apply_coarse_sym_unit(lev, f_lev)
        for _ in range(n_sm - 1):
            r = f_lev - self.apply_level_operator(lev, u)
            u = u + w_lev * self._apply_coarse_sym_unit(lev, r)

        # Coarse-grid correction (1 call for SymV, 2 calls for SymW)
        r = f_lev - self.apply_level_operator(lev, u)
        f_next = self._restrict_coarse(lev, r)
        e_next = self._symmetric_vcycle_coarse(
            lev + 1, f_next, n_coarse_calls=n_coarse_calls
        )
        if n_coarse_calls >= 2 and lev + 1 < len(self.levels) - 1:
            r_next = f_next - self.apply_level_operator(lev + 1, e_next)
            e_next = e_next + self._symmetric_vcycle_coarse(
                lev + 1, r_next, n_coarse_calls=n_coarse_calls
            )
        u = u + self._prolongate_coarse(lev, e_next)

        # Adjoint post-smooth (identical symmetric smoother, matching count)
        for _ in range(n_sm):
            r = f_lev - self.apply_level_operator(lev, u)
            u = u + w_lev * self._apply_coarse_sym_unit(lev, r)
        return u

    def _apply_bpx_scaled_perm(self, r_tilde_perm: np.ndarray) -> np.ndarray:
        """Apply strictly SPD additive BPX in permuted space.

        Supports both :math:`L^2`-orthonormal detail-projected BPX and
        :math:`S_{BB}`-energy-orthonormal BPX (zero overlapping Schwarz).
        """
        n_levs = len(self.levels)
        r_levs: list[np.ndarray] = [self._restrict_fine_to_level0(r_tilde_perm)]

        if self._energy_orthonormal:
            for lev in range(n_levs - 1):
                r_levs.append(self._restrict_coarse(lev, r_levs[lev]))
            u = self._solve_bottom(r_levs[-1])
            for lev in range(n_levs - 2, -1, -1):
                s_det = self._apply_energy_parent_detail(lev, r_levs[lev])
                u = self._prolongate_coarse(lev, u) + s_det
            # Exact S_{BB}-orthogonal leaf high-frequency correction:
            # z_hi = (S_{BB}^{-1} - Q_B^{(E)} Q_B^{(E)T}) r_B
            starts = self._dof_leaf_starts
            ends = self._dof_leaf_ends
            z_hi = np.empty_like(r_tilde_perm)
            r0 = r_levs[0]
            for b, inv_b in enumerate(self._leaf_d0_inv):
                s0, s1 = int(starts[b]), int(ends[b])
                q_b = self._leaf_q_list[b]
                rb = q_b.shape[1]
                z_hi[s0:s1] = (inv_b @ r_tilde_perm[s0:s1]) - (
                    q_b @ r0[b, :rb]
                )
            return self._prolongate_level0_to_fine(u) + z_hi

        r_hi_fine = r_tilde_perm - self._prolongate_level0_to_fine(r_levs[0])

        r_details: list[np.ndarray] = []
        for lev in range(n_levs - 1):
            r_next = self._restrict_coarse(lev, r_levs[lev])
            r_levs.append(r_next)
            r_details.append(r_levs[lev] - self._prolongate_coarse(lev, r_next))

        u = self._solve_bottom(r_levs[-1])
        for lev in range(n_levs - 2, -1, -1):
            s_det = self._apply_coarse_smoother(
                lev, r_details[lev], direction="sym"
            )
            # Symmetric two-sided projection Pi_lev S_lev Pi_lev
            s_det = s_det - self._prolongate_coarse(
                lev, self._restrict_coarse(lev, s_det)
            )
            u = self._prolongate_coarse(lev, u) + s_det

        z_hi = self._apply_leaf_smoother(r_hi_fine, direction="sym")
        z_hi = z_hi - self._prolongate_level0_to_fine(
            self._restrict_fine_to_level0(z_hi)
        )
        return self._prolongate_level0_to_fine(u) + z_hi

    def _hat_vcycle_coarse(
        self, lev: int, f_v: np.ndarray, *, n_coarse_calls: int = 1
    ) -> np.ndarray:
        """Recursive V/W-cycle on conforming trilinear-hat vertex levels."""
        if lev == len(self.hat_levels) - 1:
            return self._solve_hat_bottom(f_v)
        hl = self.hat_levels[lev]
        assert hl.restrict_v is not None and hl.prolong_v is not None
        u = self._apply_hat_smoother(lev, f_v, direction="forward")
        for _ in range(self.config.n_pre_smooth - 1):
            r = f_v - self.apply_hat_level_operator(lev, u)
            u = u + self._apply_hat_smoother(lev, r, direction="forward")
        r = f_v - self.apply_hat_level_operator(lev, u)
        f_next = np.asarray(hl.restrict_v @ r, dtype=r.dtype)
        e_next = self._hat_vcycle_coarse(
            lev + 1, f_next, n_coarse_calls=n_coarse_calls
        )
        if n_coarse_calls >= 2 and lev + 1 < len(self.hat_levels) - 1:
            r_next = f_next - self.apply_hat_level_operator(lev + 1, e_next)
            e_next = e_next + self._hat_vcycle_coarse(
                lev + 1, r_next, n_coarse_calls=n_coarse_calls
            )
        u = u + np.asarray(hl.prolong_v @ e_next, dtype=u.dtype)
        for _ in range(self.config.n_post_smooth):
            r = f_v - self.apply_hat_level_operator(lev, u)
            u = u + self._apply_hat_smoother(lev, r, direction="backward")
        return u

    def _hat_symmetric_cycle_coarse(
        self, lev: int, f_v: np.ndarray, *, n_coarse_calls: int = 1
    ) -> np.ndarray:
        """Strictly SPD Lanczos-damped SymV (``gamma=1``) or SymW (``gamma=2``)
        on conforming :math:`H^{+1/2}` trilinear-hat vertex levels.
        """
        if lev == len(self.hat_levels) - 1:
            return self._solve_hat_bottom(f_v)
        hl = self.hat_levels[lev]
        assert hl.restrict_v is not None and hl.prolong_v is not None
        n_sm = max(1, int(self.config.n_pre_smooth))
        w_lev = self._coarse_sym_omegas[lev]
        u = self._apply_hat_smoother(lev, f_v, direction="sym", omega=w_lev)
        for _ in range(n_sm - 1):
            r = f_v - self.apply_hat_level_operator(lev, u)
            u = u + self._apply_hat_smoother(
                lev, r, direction="sym", omega=w_lev
            )
        r = f_v - self.apply_hat_level_operator(lev, u)
        f_next = np.asarray(hl.restrict_v @ r, dtype=r.dtype)
        e_next = self._hat_symmetric_cycle_coarse(
            lev + 1, f_next, n_coarse_calls=n_coarse_calls
        )
        if n_coarse_calls >= 2 and lev + 1 < len(self.hat_levels) - 1:
            r_next = f_next - self.apply_hat_level_operator(lev + 1, e_next)
            e_next = e_next + self._hat_symmetric_cycle_coarse(
                lev + 1, r_next, n_coarse_calls=n_coarse_calls
            )
        u = u + np.asarray(hl.prolong_v @ e_next, dtype=u.dtype)
        for _ in range(n_sm):
            r = f_v - self.apply_hat_level_operator(lev, u)
            u = u + self._apply_hat_smoother(
                lev, r, direction="sym", omega=w_lev
            )
        return u

    def _apply_hat_scaled_perm(self, r_tilde_perm: np.ndarray) -> np.ndarray:
        """Apply :math:`H^{+1/2}`-conforming trilinear-hat preconditioner."""
        assert self._hat_p_fine_0 is not None and self._hat_r_0_fine is not None
        cyc = self.config.cycle
        n_levs = len(self.hat_levels)

        if cyc == "bpx":
            # Classic Tran-Stephan / BPX additive multilevel preconditioner on
            # nested C^0 trilinear-hat spaces (zero overlapping Schwarz!)
            r_vs: list[np.ndarray] = [
                np.asarray(
                    self._hat_r_0_fine @ r_tilde_perm, dtype=r_tilde_perm.dtype
                )
            ]
            for lev in range(n_levs - 1):
                r_mat = self.hat_levels[lev].restrict_v
                assert r_mat is not None
                r_vs.append(np.asarray(r_mat @ r_vs[lev], dtype=r_tilde_perm.dtype))
            u = self._solve_hat_bottom(r_vs[-1])
            for lev in range(n_levs - 2, -1, -1):
                p_mat = self.hat_levels[lev].prolong_v
                assert p_mat is not None
                s_lev = self._apply_hat_smoother(
                    lev,
                    r_vs[lev],
                    direction="sym",
                    omega=self._coarse_sym_omegas[lev],
                )
                u = np.asarray(p_mat @ u, dtype=r_tilde_perm.dtype) + s_lev
            z_f = self._apply_hat_fine_smoother(
                r_tilde_perm, direction="sym", omega=self._leaf_sym_omega
            )
            return np.asarray(self._hat_p_fine_0 @ u, dtype=r_tilde_perm.dtype) + z_f

        if cyc in ("symmetric_vcycle", "symmetric_wcycle"):
            n_calls = 2 if cyc == "symmetric_wcycle" else 1
            n_rep = int(self.config.n_cycles)
            if self.config.top_level_mode == "additive" or self._fine_matvec is None:
                r0 = np.asarray(
                    self._hat_r_0_fine @ r_tilde_perm, dtype=r_tilde_perm.dtype
                )
                z0 = self._hat_symmetric_cycle_coarse(
                    0, r0, n_coarse_calls=n_calls
                )
                for _ in range(n_rep - 1):
                    r0_res = r0 - self.apply_hat_level_operator(0, z0)
                    z0 = z0 + self._hat_symmetric_cycle_coarse(
                        0, r0_res, n_coarse_calls=n_calls
                    )
                z_f = self._apply_hat_fine_smoother(
                    r_tilde_perm, direction="sym", omega=self._leaf_sym_omega
                )
                return (
                    np.asarray(self._hat_p_fine_0 @ z0, dtype=r_tilde_perm.dtype)
                    + z_f
                )

            n_sm = max(1, int(self.config.n_pre_smooth))
            w_f = self._leaf_sym_omega
            u_p = self._apply_hat_fine_smoother(
                r_tilde_perm, direction="sym", omega=w_f
            )
            for _ in range(n_sm - 1):
                u_orig = self._inv_sqrt_w * u_p[self._dof_inv_perm]
                r_p = r_tilde_perm - (self._sqrt_w * self._fine_matvec(u_orig))[
                    self._dof_perm
                ]
                u_p = u_p + self._apply_hat_fine_smoother(
                    r_p, direction="sym", omega=w_f
                )
            u_orig = self._inv_sqrt_w * u_p[self._dof_inv_perm]
            r_p = r_tilde_perm - (self._sqrt_w * self._fine_matvec(u_orig))[
                self._dof_perm
            ]
            r0_p = np.asarray(self._hat_r_0_fine @ r_p, dtype=r_p.dtype)
            e0 = self._hat_symmetric_cycle_coarse(
                0, r0_p, n_coarse_calls=n_calls
            )
            for _ in range(n_rep - 1):
                r0_res = r0_p - self.apply_hat_level_operator(0, e0)
                e0 = e0 + self._hat_symmetric_cycle_coarse(
                    0, r0_res, n_coarse_calls=n_calls
                )
            u_p = u_p + np.asarray(self._hat_p_fine_0 @ e0, dtype=u_p.dtype)
            for _ in range(n_sm):
                u_orig = self._inv_sqrt_w * u_p[self._dof_inv_perm]
                r_p = r_tilde_perm - (self._sqrt_w * self._fine_matvec(u_orig))[
                    self._dof_perm
                ]
                u_p = u_p + self._apply_hat_fine_smoother(
                    r_p, direction="sym", omega=w_f
                )
            return u_p

        # Standard V/W-cycle on hat hierarchy
        n_calls = 2 if (cyc == "wcycle" or self.config.cycle_type == "W") else 1
        n_rep = int(self.config.n_cycles)
        r0 = np.asarray(self._hat_r_0_fine @ r_tilde_perm, dtype=r_tilde_perm.dtype)
        z0 = self._hat_vcycle_coarse(0, r0, n_coarse_calls=n_calls)
        for _ in range(n_rep - 1):
            r0_res = r0 - self.apply_hat_level_operator(0, z0)
            z0 = z0 + self._hat_vcycle_coarse(0, r0_res, n_coarse_calls=n_calls)
        z_f = self._apply_hat_fine_smoother(r_tilde_perm, direction="sym")
        return np.asarray(self._hat_p_fine_0 @ z0, dtype=r_tilde_perm.dtype) + z_f

    def _apply_scaled_perm(self, r_tilde_perm: np.ndarray) -> np.ndarray:
        """Apply preconditioner in scaled leaf-permuted coordinates."""
        if self.config.basis == "trilinear_hat":
            return self._apply_hat_scaled_perm(r_tilde_perm)

        cyc = self.config.cycle
        if cyc == "bpx":
            return self._apply_bpx_scaled_perm(r_tilde_perm)

        if cyc in ("symmetric_vcycle", "symmetric_wcycle"):
            n_calls = 2 if cyc == "symmetric_wcycle" else 1
            n_rep = int(self.config.n_cycles)
            if self.config.top_level_mode == "additive" or self._fine_matvec is None:
                r_c = self._restrict_fine_to_level0(r_tilde_perm)
                z_c = self._symmetric_vcycle_coarse(
                    0, r_c, n_coarse_calls=n_calls
                )
                for _ in range(n_rep - 1):
                    r_c_res = r_c - self.apply_level_operator(0, z_c)
                    z_c = z_c + self._symmetric_vcycle_coarse(
                        0, r_c_res, n_coarse_calls=n_calls
                    )
                z_coarse_perm = self._prolongate_level0_to_fine(z_c)
                if self._energy_orthonormal:
                    starts = self._dof_leaf_starts
                    ends = self._dof_leaf_ends
                    z_hi_perm = np.empty_like(r_tilde_perm)
                    for b, inv_b in enumerate(self._leaf_d0_inv):
                        s0, s1 = int(starts[b]), int(ends[b])
                        q_b = self._leaf_q_list[b]
                        rb = q_b.shape[1]
                        z_hi_perm[s0:s1] = (
                            inv_b @ r_tilde_perm[s0:s1]
                        ) - (q_b @ r_c[b, :rb])
                    return z_coarse_perm + z_hi_perm
                r_hi_perm = r_tilde_perm - self._prolongate_level0_to_fine(r_c)
                z_hi_raw = self._apply_leaf_smoother(r_hi_perm, direction="sym")
                z_hi_perm = z_hi_raw - self._prolongate_level0_to_fine(
                    self._restrict_fine_to_level0(z_hi_raw)
                )
                return z_coarse_perm + z_hi_perm

            # Full multiplicative symmetric V/W-cycle including fine level
            n_sm = max(1, int(self.config.n_pre_smooth))
            w_f = self._leaf_sym_omega
            u_p = self._apply_leaf_smoother(
                r_tilde_perm, direction="sym", omega=w_f
            )
            for _ in range(n_sm - 1):
                u_orig = self._inv_sqrt_w * u_p[self._dof_inv_perm]
                r_p = r_tilde_perm - (self._sqrt_w * self._fine_matvec(u_orig))[
                    self._dof_perm
                ]
                u_p = u_p + self._apply_leaf_smoother(
                    r_p, direction="sym", omega=w_f
                )

            u_orig = self._inv_sqrt_w * u_p[self._dof_inv_perm]
            r_p = r_tilde_perm - (self._sqrt_w * self._fine_matvec(u_orig))[
                self._dof_perm
            ]
            r0_c = self._restrict_fine_to_level0(r_p)
            e_c = self._symmetric_vcycle_coarse(
                0, r0_c, n_coarse_calls=n_calls
            )
            for _ in range(n_rep - 1):
                r0_res = r0_c - self.apply_level_operator(0, e_c)
                e_c = e_c + self._symmetric_vcycle_coarse(
                    0, r0_res, n_coarse_calls=n_calls
                )
            u_p = u_p + self._prolongate_level0_to_fine(e_c)

            for _ in range(n_sm):
                u_orig = self._inv_sqrt_w * u_p[self._dof_inv_perm]
                r_p = r_tilde_perm - (self._sqrt_w * self._fine_matvec(u_orig))[
                    self._dof_perm
                ]
                u_p = u_p + self._apply_leaf_smoother(
                    r_p, direction="sym", omega=w_f
                )
            return u_p

        # Standard V/W-cycle (cycle in ("vcycle", "wcycle"))
        n_calls = 2 if (cyc == "wcycle" or self.config.cycle_type == "W") else 1
        n_rep = int(self.config.n_cycles)
        if self.config.top_level_mode == "additive" or self._fine_matvec is None:
            r_c = self._restrict_fine_to_level0(r_tilde_perm)
            z_c = self._vcycle_coarse(0, r_c, n_coarse_calls=n_calls)
            for _ in range(n_rep - 1):
                r_c_res = r_c - self.apply_level_operator(0, z_c)
                z_c = z_c + self._vcycle_coarse(
                    0, r_c_res, n_coarse_calls=n_calls
                )
            z_coarse_perm = self._prolongate_level0_to_fine(z_c)
            r_hi_perm = r_tilde_perm - self._prolongate_level0_to_fine(r_c)
            z_hi_perm = self._apply_leaf_smoother(r_hi_perm, direction="sym")
            return z_coarse_perm + z_hi_perm

        u_tilde_perm = self._apply_leaf_smoother(r_tilde_perm, direction="forward")
        u_orig = self._inv_sqrt_w * u_tilde_perm[self._dof_inv_perm]
        r_orig = (self._inv_sqrt_w * r_tilde_perm[self._dof_inv_perm]) - (
            self._fine_matvec(u_orig)
        )
        res_tilde_perm = (self._sqrt_w * r_orig)[self._dof_perm]
        r0_c = self._restrict_fine_to_level0(res_tilde_perm)
        e_c = self._vcycle_coarse(0, r0_c, n_coarse_calls=n_calls)
        for _ in range(n_rep - 1):
            r0_res = r0_c - self.apply_level_operator(0, e_c)
            e_c = e_c + self._vcycle_coarse(0, r0_res, n_coarse_calls=n_calls)
        u_tilde_perm = u_tilde_perm + self._prolongate_level0_to_fine(e_c)
        if self.config.n_post_smooth > 0:
            u_orig = self._inv_sqrt_w * u_tilde_perm[self._dof_inv_perm]
            r_orig = (self._inv_sqrt_w * r_tilde_perm[self._dof_inv_perm]) - (
                self._fine_matvec(u_orig)
            )
            res_tilde_perm = (self._sqrt_w * r_orig)[self._dof_perm]
            u_tilde_perm = u_tilde_perm + self._apply_leaf_smoother(
                res_tilde_perm, direction="backward"
            )
        return u_tilde_perm

    def apply_scaled(self, r_tilde: np.ndarray) -> np.ndarray:
        """Apply scaled preconditioner :math:`\\tilde{M}^{-1} \\tilde{r}`.

        Acts directly in the :math:`W^{1/2}`-similarity-scaled space
        :math:`\\tilde{A} = W^{1/2} A W^{-1/2}` so that ``apply_scaled`` is
        strictly Euclidean SPD whenever ``cycle in ("bpx", "symmetric_vcycle")``
        and :math:`\\tilde{A}` is SPD.
        """
        t0 = time.perf_counter()
        vec = np.asarray(r_tilde).reshape(self.n_fine_dofs)
        is_cplx = self.is_complex or bool(np.iscomplexobj(vec))
        dt = np.complex128 if is_cplx else np.float64
        v_in = vec.astype(dt, copy=False)
        z_tilde_perm = self._apply_scaled_perm(v_in[self._dof_perm])
        out = z_tilde_perm[self._dof_inv_perm]
        self.total_apply_ms += (time.perf_counter() - t0) * 1e3
        self.n_applies += 1
        return out

    def apply_galerkin(self, r_gal: np.ndarray) -> np.ndarray:
        """Apply Euclidean-SPD Galerkin preconditioner
        :math:`W^{-1/2} \\tilde{M}^{-1} W^{-1/2} r`.
        """
        t0 = time.perf_counter()
        vec = np.asarray(r_gal).reshape(self.n_fine_dofs)
        is_cplx = self.is_complex or bool(np.iscomplexobj(vec))
        dt = np.complex128 if is_cplx else np.float64
        v_in = vec.astype(dt, copy=False)
        r_tilde_perm = (self._inv_sqrt_w * v_in)[self._dof_perm]
        z_tilde_perm = self._apply_scaled_perm(r_tilde_perm)
        out = self._inv_sqrt_w * z_tilde_perm[self._dof_inv_perm]
        self.total_apply_ms += (time.perf_counter() - t0) * 1e3
        self.n_applies += 1
        return out

    def apply(self, r: np.ndarray) -> np.ndarray:
        """Apply the octree BIE multigrid preconditioner :math:`M^{-1} r`.

        Parameters
        ----------
        r:
            Residual vector of length ``n_fine_dofs``.

        Returns
        -------
        np.ndarray
            Preconditioned vector :math:`M^{-1} r` of length ``n_fine_dofs``.
        """
        t0 = time.perf_counter()
        vec = np.asarray(r).reshape(self.n_fine_dofs)
        is_cplx = self.is_complex or bool(np.iscomplexobj(vec))
        dt = np.complex128 if is_cplx else np.float64
        v_in = vec.astype(dt, copy=False)

        r_tilde_perm = (self._sqrt_w * v_in)[self._dof_perm]
        z_tilde_perm = self._apply_scaled_perm(r_tilde_perm)
        out = self._inv_sqrt_w * z_tilde_perm[self._dof_inv_perm]
        self.total_apply_ms += (time.perf_counter() - t0) * 1e3
        self.n_applies += 1
        return out

    def verify_symmetry(self, n_probes: int = 8, seed: int = 0) -> float:
        """Estimate relative symmetry error of :math:`\\tilde{M}^{-1}`.

        Evaluates exact Frobenius norm when ``n_fine_dofs <= 256`` and
        randomized bilinear form checks ``|x^T M^{-1} y - y^T M^{-1} x|``
        otherwise.
        """
        n = self.n_fine_dofs
        if n <= 256 and not self.is_complex:
            eye = np.eye(n, dtype=np.float64)
            cols = np.column_stack([self.apply_scaled(eye[:, j]) for j in range(n)])
            denom = max(float(np.linalg.norm(cols, ord="fro")), 1e-30)
            return float(np.linalg.norm(cols - cols.T, ord="fro") / denom)
        rng = np.random.default_rng(seed)
        max_err = 0.0
        for _ in range(int(n_probes)):
            x = rng.standard_normal(n)
            y = rng.standard_normal(n)
            mx = self.apply_scaled(x)
            my = self.apply_scaled(y)
            lhs = float(np.dot(x, my))
            rhs = float(np.dot(y, mx))
            scale = max(
                float(np.linalg.norm(x) * np.linalg.norm(my)),
                float(np.linalg.norm(y) * np.linalg.norm(mx)),
                1e-30,
            )
            max_err = max(max_err, abs(lhs - rhs) / scale)
        return max_err

    # ---- Mathematical verification helpers ----

    def verify_energy_orthonormality(self) -> float:
        """Return max ``||Q_B^T S_{BB} Q_B - I||_inf`` across all leaf boxes."""
        if not self._energy_orthonormal or self._leaf_d0_blocks is None:
            return 0.0
        max_err = 0.0
        for q_b, s_bb in zip(
            self._leaf_q_list, self._leaf_d0_blocks, strict=True
        ):
            r_b = int(q_b.shape[1])
            if r_b > 0:
                gram = q_b.T @ s_bb @ q_b
                err = float(np.max(np.abs(gram - np.eye(r_b))))
                max_err = max(max_err, err)
        return max_err

    def verify_orthonormality(self) -> float:
        """Return basis-condition error across all transfer levels.

        Checks ``||R_l P_l - I||_inf`` for :math:`L^2`-orthonormal box bases,
        ``||Q_B^T S_{BB} Q_B - I||_inf`` for ``energy_orthonormal=True``, and
        exact two-scale partition of unity ``||P_l 1 - 1||_inf`` for
        ``basis="trilinear_hat"``.
        """
        if self.config.basis == "trilinear_hat":
            max_err = 0.0
            if self._hat_p_fine_0 is not None:
                p0_shape = self._hat_p_fine_0.shape
                assert p0_shape is not None
                ones0 = np.ones(int(p0_shape[1]), dtype=np.float64)
                err0 = float(
                    np.max(np.abs(np.asarray(self._hat_p_fine_0 @ ones0) - 1.0))
                )
                max_err = max(max_err, err0)
            for hl in self.hat_levels[:-1]:
                assert hl.prolong_v is not None
                pv_shape = hl.prolong_v.shape
                assert pv_shape is not None
                ones_p = np.ones(int(pv_shape[1]), dtype=np.float64)
                err_l = float(
                    np.max(np.abs(np.asarray(hl.prolong_v @ ones_p) - 1.0))
                )
                max_err = max(max_err, err_l)
            return max_err

        if self._energy_orthonormal:
            return self.verify_energy_orthonormality()

        max_err = 0.0
        for q_b in self._leaf_q_list:
            r_b = q_b.shape[1]
            if r_b > 0:
                err = float(np.max(np.abs(q_b.T @ q_b - np.eye(r_b))))
                max_err = max(max_err, err)
        for lev in range(len(self.levels) - 1):
            p_lev = self.levels[lev + 1]
            t_mat = p_lev.transfer_to_parent
            assert t_mat is not None
            c_ptr = self.tree.levels[lev + 1].children_ptr
            c_ids = self.tree.levels[lev + 1].children_ids
            assert c_ptr is not None and c_ids is not None
            for p in range(p_lev.n_boxes):
                rp = int(p_lev.ranks[p])
                if rp == 0:
                    continue
                gram = np.zeros((rp, rp), dtype=np.float64)
                for idx in range(int(c_ptr[p]), int(c_ptr[p + 1])):
                    c = int(c_ids[idx])
                    rc = int(self.levels[lev].ranks[c])
                    tc = t_mat[c, :rp, :rc]
                    gram += tc @ tc.T
                err = float(np.max(np.abs(gram - np.eye(rp))))
                max_err = max(max_err, err)
        return max_err

    def verify_galerkin_nesting(self, seed: int = 0) -> float:
        """Verify ``A_{l+1} u == R_l A_l P_l u`` across all coarse levels."""
        if self.config.basis == "trilinear_hat":
            if len(self.hat_levels) < 2:
                return 0.0
            rng = np.random.default_rng(seed)
            max_rel = 0.0
            for lev in range(len(self.hat_levels) - 1):
                hl_c = self.hat_levels[lev]
                hl_p = self.hat_levels[lev + 1]
                assert hl_c.prolong_v is not None and hl_c.restrict_v is not None
                u_p = rng.standard_normal(hl_p.n_verts)
                if self.is_complex:
                    u_p = u_p + 1j * rng.standard_normal(hl_p.n_verts)
                lhs = self.apply_hat_level_operator(lev + 1, u_p)
                rhs = np.asarray(
                    hl_c.restrict_v
                    @ self.apply_hat_level_operator(
                        lev, np.asarray(hl_c.prolong_v @ u_p)
                    )
                )
                rel = float(
                    np.linalg.norm(lhs - rhs)
                    / max(float(np.linalg.norm(lhs)), 1e-30)
                )
                max_rel = max(max_rel, rel)
            return max_rel

        if len(self.levels) < 2:
            return 0.0
        rng = np.random.default_rng(seed)
        max_rel = 0.0
        for lev in range(len(self.levels) - 1):
            p_lev = self.levels[lev + 1]
            u_p = np.zeros((p_lev.n_boxes, p_lev.r_pad), dtype=self.dtype)
            for b in range(p_lev.n_boxes):
                rb = int(p_lev.ranks[b])
                if rb > 0:
                    v = rng.standard_normal(rb)
                    if self.is_complex:
                        v = v + 1j * rng.standard_normal(rb)
                    u_p[b, :rb] = v
            lhs = self.apply_level_operator(lev + 1, u_p)
            rhs = self._restrict_coarse(
                lev,
                self.apply_level_operator(lev, self._prolongate_coarse(lev, u_p)),
            )
            rel = float(
                np.linalg.norm(lhs - rhs) / max(float(np.linalg.norm(lhs)), 1e-30)
            )
            max_rel = max(max_rel, rel)
        return max_rel

    # ---- Unified hierarchy assembly ----

    @classmethod
    def _assemble_from_leaf_near_blocks(
        cls,
        *,
        nodes: np.ndarray,
        normals: np.ndarray | None,
        weights: np.ndarray,
        spec: MultigridKernelSpec,
        alpha: complex | float,
        beta: complex | float,
        gamma: complex | float,
        config: OctreeMultigridConfig,
        tree: OccupiedBoxTree,
        t_tree_ms: float,
        leaf_near_builder: Callable[
            [
                OccupiedBoxTree,
                list[np.ndarray],
                np.ndarray,
                np.ndarray,
                int,
                np.dtype[Any],
            ],
            tuple[
                np.ndarray,
                list[np.ndarray],
                dict[tuple[int, int], np.ndarray] | None,
                bool,
            ],
        ],
        is_complex: bool,
        r_rcip_leaf_blocks: list[np.ndarray] | None = None,
        exact_galerkin_matrix: np.ndarray | None = None,
        fine_matvec: Callable[[np.ndarray], np.ndarray] | None = None,
        leaf_hypersingular_curl_builder: Callable[
            [
                OccupiedBoxTree,
                list[np.ndarray],
                tuple[tuple[int, ...], ...],
                int,
                float,
            ],
            tuple[np.ndarray, list[np.ndarray], float],
        ]
        | None = None,
        rank1_stab_vec: np.ndarray | None = None,
        rank1_stab_alpha: float = 0.0,
        leaf_far_pair_eval: Callable[[int, int], np.ndarray] | None = None,
        eff_max_bottom_dofs: int | None = None,
        fine_near_csr: sps.csr_matrix | None = None,
        node_elem: np.ndarray | None = None,
        element_neighbors: Sequence[Sequence[int]] | None = None,
        node_neighbors: Sequence[Sequence[int]] | None = None,
        surface_component_ids: np.ndarray | None = None,
    ) -> OctreeBIEMultigrid:
        """Build the complete multilevel orthonormal or trilinear-hat hierarchy."""
        t_all0 = time.perf_counter()
        dt = np.dtype(np.complex128 if is_complex else np.float64)
        dim = spec.dim
        n_comp = spec.n_components
        is_vec = n_comp > 1
        use_hat = config.basis == "trilinear_hat"
        if use_hat and is_vec:
            raise ValueError(
                "basis='trilinear_hat' is currently supported for scalar PDEs only"
            )
        use_energy_ortho = bool(
            config.energy_orthonormal and not is_complex and not use_hat
        )
        eff_bot_cap = (
            int(config.max_bottom_dofs)
            if eff_max_bottom_dofs is None
            else int(eff_max_bottom_dofs)
        )
        deg = config.poly_degree
        s_deg = (
            max(3, deg)
            if config.skel_degree is None
            else max(deg, int(config.skel_degree))
        )
        skel_tol_eff = (
            1e-4 if config.skel_tol is None else float(config.skel_tol)
        )
        max_skel_interp_entry = 0.0
        m_idx = _total_degree_multi_indices(dim, deg)
        s_idx = _total_degree_multi_indices(dim, s_deg)
        n_poly = len(m_idx)
        n_skel_poly = len(s_idx)
        shifts = (
            _build_trilinear_child_to_parent_shifts(dim)
            if use_hat
            else _build_child_to_parent_shifts(dim, deg, m_idx)
        )
        sheet_mode = config.resolved_sheet_split_mode
        has_elem_adj = node_elem is not None and element_neighbors is not None
        has_node_adj = (not has_elem_adj) and (node_neighbors is not None)
        has_mesh_adj = has_elem_adj or has_node_adj
        has_comp_ids = surface_component_ids is not None
        do_sheet_split = False
        sheet_mode_used = "off"
        if sheet_mode == "normal" and normals is not None:
            do_sheet_split = True
            sheet_mode_used = "normal"
        elif sheet_mode == "topology":
            if has_mesh_adj or has_comp_ids:
                do_sheet_split = True
                sheet_mode_used = "topology_mesh"
            elif normals is not None:
                do_sheet_split = True
                sheet_mode_used = "topology_point_cloud"
        sym_enforce = bool(
            (config.symmetrize_operator or use_energy_ortho)
            and not is_complex
        )

        pts = np.ascontiguousarray(nodes, dtype=np.float64)
        n_nodes_tot = int(pts.shape[0])
        n_fine_dofs_tot = n_nodes_tot * n_comp
        nrms = (
            None
            if normals is None
            else np.ascontiguousarray(normals, dtype=np.float64)
        )
        wts = np.ascontiguousarray(weights, dtype=np.float64)
        sqrt_w = (
            np.sqrt(np.maximum(wts, 1e-30))
            if config.use_weight_scaling
            else np.ones_like(wts)
        )
        inv_sqrt_w = 1.0 / sqrt_w

        pts_p = pts[tree.perm]
        nrms_p = None if nrms is None else nrms[tree.perm]
        wts_p = wts[tree.perm]
        sqrt_w_p = sqrt_w[tree.perm]
        inv_sqrt_w_p = inv_sqrt_w[tree.perm]
        if n_comp == 1:
            dof_perm = tree.perm
            dof_leaf_starts = tree.leaf_starts
            dof_leaf_ends = tree.leaf_ends
            dof_sqrt_w_p = sqrt_w_p
        else:
            c_rng_a = np.arange(n_comp, dtype=np.int64)
            dof_perm = np.ascontiguousarray(
                (n_comp * tree.perm[:, None] + c_rng_a[None, :]).ravel(),
                dtype=np.int64,
            )
            dof_leaf_starts = np.ascontiguousarray(
                n_comp * tree.leaf_starts, dtype=np.int64
            )
            dof_leaf_ends = np.ascontiguousarray(
                n_comp * tree.leaf_ends, dtype=np.int64
            )
            dof_sqrt_w_p = np.repeat(sqrt_w_p, n_comp)

        entity_neighbors: Sequence[Sequence[int]] | None = None
        entity_normals: np.ndarray | None = None
        ent_nbr_ip: np.ndarray | None = None
        ent_nbr_ix: np.ndarray | None = None
        straddling_entities: frozenset[int] = frozenset()
        straddling_flags: np.ndarray | None = None
        if do_sheet_split and sheet_mode == "topology":
            if has_elem_adj:
                assert node_elem is not None and element_neighbors is not None
                raw_ent_nbrs: Sequence[Sequence[int]] = element_neighbors
                raw_ent_nrms = (
                    _compute_element_normals(
                        node_elem, nrms, wts, len(element_neighbors)
                    )
                    if nrms is not None
                    else None
                )
                entity_neighbors, ent_nbr_ip, ent_nbr_ix = (
                    _prefilter_entity_neighbors_csr(
                        raw_ent_nbrs, raw_ent_nrms, config.sheet_crease_cos
                    )
                )
                entity_normals = None
                # Identify elements whose nodes span >1 leaf box (straddling)
                box_of_node = np.empty(n_nodes_tot, dtype=np.int64)
                for b_id in range(tree.levels[0].n_boxes):
                    box_of_node[
                        tree.perm[
                            int(tree.leaf_starts[b_id]) : int(tree.leaf_ends[b_id])
                        ]
                    ] = b_id
                n_el_tot = len(element_neighbors)
                min_b = np.full(n_el_tot, n_nodes_tot + 1, dtype=np.int64)
                max_b = np.full(n_el_tot, -1, dtype=np.int64)
                np.minimum.at(min_b, node_elem, box_of_node)
                np.maximum.at(max_b, node_elem, box_of_node)
                strad_mask = max_b > min_b
                straddling_flags = np.ascontiguousarray(strad_mask, dtype=np.int8)
                straddling_entities = frozenset(np.nonzero(strad_mask)[0].tolist())
            elif has_node_adj:
                assert node_neighbors is not None
                raw_ent_nrms_n: np.ndarray | None = None
                if nrms is not None:
                    n_len = np.maximum(
                        np.linalg.norm(nrms, axis=1, keepdims=True), 1e-30
                    )
                    raw_ent_nrms_n = nrms / n_len
                entity_neighbors, ent_nbr_ip, ent_nbr_ix = (
                    _prefilter_entity_neighbors_csr(
                        node_neighbors, raw_ent_nrms_n, config.sheet_crease_cos
                    )
                )
                entity_normals = None

        # Pre-run batched C99 leaf topology BFS once for all leaves
        c_bfs_sheet_id: np.ndarray | None = None
        c_bfs_n_sheets: np.ndarray | None = None
        c_bfs_is_bnd: np.ndarray | None = None
        if (
            do_sheet_split
            and sheet_mode == "topology"
            and has_mesh_adj
            and ent_nbr_ip is not None
            and ent_nbr_ix is not None
            and config.use_compiled_c
        ):
            lib_c_bfs = _get_mg_compiled_lib()
            if lib_c_bfs is not None:
                n_ent_bfs = int(ent_nbr_ip.size) - 1
                c_bfs_sheet_id = np.empty(n_nodes_tot, dtype=np.int32)
                c_bfs_n_sheets = np.empty(tree.levels[0].n_boxes, dtype=np.int32)
                c_bfs_is_bnd = np.empty(n_nodes_tot, dtype=np.int8)
                ne_c = (
                    np.ascontiguousarray(node_elem, dtype=np.int64)
                    if (has_elem_adj and node_elem is not None)
                    else None
                )
                cid_c = (
                    np.ascontiguousarray(surface_component_ids, dtype=np.int64)
                    if (has_comp_ids and surface_component_ids is not None)
                    else None
                )
                lib_c_bfs.mg_batched_leaf_topo_bfs_i32(
                    int(tree.levels[0].n_boxes),
                    n_ent_bfs,
                    _mg_as_i64_ptr(tree.leaf_starts),
                    _mg_as_i64_ptr(tree.leaf_ends),
                    _mg_as_i64_ptr(tree.perm),
                    _mg_as_i32_ptr(ent_nbr_ip),
                    _mg_as_i32_ptr(ent_nbr_ix),
                    _mg_as_i64_ptr(ne_c),
                    _mg_as_i64_ptr(cid_c),
                    _mg_as_i8_ptr(straddling_flags),
                    _mg_as_i32_ptr(c_bfs_sheet_id),
                    _mg_as_i32_ptr(c_bfs_n_sheets),
                    _mg_as_i8_ptr(c_bfs_is_bnd),
                )

        # ------------------------------------------------------------------
        # Stage 1: Exact nested bases (orthonormal box or C^0 trilinear-hat)
        # ------------------------------------------------------------------
        t_basis0 = time.perf_counter()
        lev0_tree = tree.levels[0]
        n_leaves = lev0_tree.n_boxes
        h0_half = 0.5 * lev0_tree.box_extent
        h0_full = float(lev0_tree.box_extent)
        tree_origin = tree.root_center - 0.5 * tree.root_extent
        n_corners = 1 << dim

        leaf_q_list: list[np.ndarray] = []
        leaf_q_sc_list: list[np.ndarray] = []
        # Per-box local sheet descriptors (arbitrary k >= 1 sheets per box)
        cur_sheets: list[list[_LocalSheetMeta]] = []
        all_level_sheets: list[list[list[_LocalSheetMeta]]] = []
        child_to_parent_sheet: list[dict[tuple[int, int], int]] = []
        leaf_ranks = np.zeros(n_leaves, dtype=np.int64)
        leaf_sc_ranks = np.zeros(n_leaves, dtype=np.int64)
        n_split_per_level: list[int] = []
        max_sheets_per_level: list[int] = []
        sheet_counts_per_level: list[dict[int, int]] = []

        leaf_skel_coords_list: list[np.ndarray] = []
        leaf_interp_list: list[np.ndarray] = []
        leaf_mono_list: list[np.ndarray] = []
        leaf_mono_src_list: list[np.ndarray] = []
        leaf_dip_list: list[np.ndarray] = []
        leaf_skel_counts = np.zeros(n_leaves, dtype=np.int64)

        eye_comp = np.eye(n_comp, dtype=np.float64)
        n_leaf_split = 0
        leaf_max_k = 0
        leaf_k_counts: dict[int, int] = {}
        for b in range(n_leaves):
            s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
            n_loc = s1 - s0
            xb = pts_p[s0:s1]
            swb = sqrt_w_p[s0:s1]
            wb = wts_p[s0:s1]
            v_b = (
                np.empty((0, 0), dtype=np.float64)
                if use_hat
                else _eval_legendre_poly_basis(
                    (xb - lev0_tree.centers[b][None, :]) / h0_half, m_idx, deg
                )
            )
            nb_loc = None if nrms_p is None else nrms_p[s0:s1]
            orig_b = tree.perm[s0:s1]

            # Partition leaf nodes into k_B >= 1 local surface sheets
            # (shared by BOTH box_legendre and C^0 trilinear_hat bases!)
            sheet_specs: list[
                tuple[
                    np.ndarray,
                    frozenset[int],
                    frozenset[int] | None,
                    int,
                    float,
                    float,
                ]
            ] = []
            if do_sheet_split and n_loc >= 2:
                if sheet_mode == "normal":
                    assert nb_loc is not None
                    n_grps = _partition_normal_sheets(
                        nb_loc,
                        threshold=config.sheet_normal_threshold,
                        max_splits=config.max_sheet_splits,
                    )
                    sheet_specs = [
                        (g, frozenset(), None, -1, 0.0, math.inf) for g in n_grps
                    ]
                elif (
                    has_mesh_adj
                    and c_bfs_sheet_id is not None
                    and c_bfs_n_sheets is not None
                    and c_bfs_is_bnd is not None
                ):
                    sh_ids_b = c_bfs_sheet_id[s0:s1]
                    bnd_b = c_bfs_is_bnd[s0:s1]
                    n_sh_b = int(c_bfs_n_sheets[b])
                    u_nrm_b: np.ndarray | None = None
                    if nb_loc is not None:
                        nrm_len = np.linalg.norm(nb_loc, axis=1, keepdims=True)
                        u_nrm_b = nb_loc / np.maximum(nrm_len, 1e-30)
                    ent_of_pos = (
                        node_elem[orig_b]
                        if (has_elem_adj and node_elem is not None)
                        else orig_b
                    )
                    for sid in range(n_sh_b):
                        pos_arr = (
                            np.arange(n_loc, dtype=np.int64)
                            if n_sh_b == 1
                            else np.nonzero(sh_ids_b == sid)[0].astype(np.int64)
                        )
                        if pos_arr.size == 0:
                            continue
                        cid_s = (
                            int(surface_component_ids[orig_b[int(pos_arr[0])]])
                            if (has_comp_ids and surface_component_ids is not None)
                            else -1
                        )
                        sub_g = _refine_component_normal_wrap(
                            pos_arr,
                            u_nrm_b,
                            normal_threshold=config.sheet_normal_threshold,
                            max_splits=config.max_sheet_splits,
                        )
                        if len(sub_g) == 1:
                            ent_s = frozenset(ent_of_pos[pos_arr].tolist())
                            bnd_s = frozenset(
                                ent_of_pos[pos_arr[bnd_b[pos_arr] != 0]].tolist()
                            )
                            sheet_specs.append(
                                (pos_arr, ent_s, bnd_s, cid_s, 0.0, math.inf)
                            )
                        else:
                            for sg in sub_g:
                                sg_ent = frozenset(ent_of_pos[sg].tolist())
                                sheet_specs.append(
                                    (sg, sg_ent, None, cid_s, 0.0, math.inf)
                                )
                    if len(sheet_specs) > 1:
                        sheet_specs.sort(
                            key=lambda it: int(it[0][0]) if it[0].size > 0 else -1
                        )
                elif has_mesh_adj or has_comp_ids:
                    topo_grps = _partition_mesh_topology_sheets(
                        orig_b,
                        nb_loc,
                        node_elem=node_elem,
                        element_neighbors=(
                            entity_neighbors if has_elem_adj else None
                        ),
                        elem_normals=None,
                        node_neighbors=(
                            entity_neighbors if has_node_adj else None
                        ),
                        surface_component_ids=surface_component_ids,
                        crease_cos=config.sheet_crease_cos,
                        normal_threshold=config.sheet_normal_threshold,
                        max_splits=config.max_sheet_splits,
                    )
                    if (not has_mesh_adj) and (nb_loc is not None):
                        # Component IDs only + normals: refine each component
                        # with 6D point-cloud graph for intra-component folds
                        for g_c, ent_c, cid_c in topo_grps:
                            (
                                sub_g,
                                sp_c,
                                cap_c,
                            ) = _partition_point_cloud_6d_sheets(
                                xb[g_c],
                                nb_loc[g_c],
                                h0_full,
                                cos_tol=config.sheet_crease_cos,
                                normal_threshold=config.sheet_normal_threshold,
                                max_splits=config.max_sheet_splits,
                            )
                            for sg in sub_g:
                                sheet_specs.append(
                                    (g_c[sg], ent_c, None, cid_c, sp_c, cap_c)
                                )
                    else:
                        sheet_specs = [
                            (g_c, ent_c, None, cid_c, 0.0, math.inf)
                            for g_c, ent_c, cid_c in topo_grps
                        ]
                else:
                    assert nb_loc is not None
                    pc_grps, sp_b, cap_b = _partition_point_cloud_6d_sheets(
                        xb,
                        nb_loc,
                        h0_full,
                        cos_tol=config.sheet_crease_cos,
                        normal_threshold=config.sheet_normal_threshold,
                        max_splits=config.max_sheet_splits,
                    )
                    sheet_specs = [
                        (g, frozenset(), None, -1, sp_b, cap_b) for g in pc_grps
                    ]
            else:
                ent_all = (
                    frozenset(int(node_elem[i]) for i in orig_b)
                    if has_elem_adj and node_elem is not None
                    else (
                        frozenset(int(i) for i in orig_b)
                        if has_node_adj
                        else frozenset()
                    )
                )
                cid_all = (
                    int(surface_component_ids[orig_b[0]])
                    if has_comp_ids
                    and surface_component_ids is not None
                    and n_loc > 0
                    else -1
                )
                sheet_specs = [
                    (
                        np.arange(n_loc, dtype=np.int64),
                        ent_all,
                        None,
                        cid_all,
                        0.25 * h0_full,
                        math.inf,
                    )
                ]

            need_pc_nodes = (
                do_sheet_split
                and sheet_mode == "topology"
                and (not has_mesh_adj)
            )
            if use_hat:
                box_lo = (
                    tree_origin
                    + lev0_tree.grid_coords[b].astype(np.float64) * h0_full
                )
                xi_01 = (xb - box_lo[None, :]) / h0_full
                q_tri_all = _eval_trilinear_local_basis(xi_01, dim)
                if config.use_weight_scaling:
                    q_tri_all = swb[:, None] * q_tri_all
                k_b = len(sheet_specs)
                if k_b > 1:
                    n_leaf_split += 1
                q_b_sc = np.zeros((n_loc, k_b * n_corners), dtype=np.float64)
                box_sheets_h: list[_LocalSheetMeta] = []
                for s_idx_b, (
                    g_idx,
                    ent_g,
                    bnd_g,
                    cid_g,
                    sp_g,
                    cap_g,
                ) in enumerate(sheet_specs):
                    c0_s = s_idx_b * n_corners
                    c1_s = c0_s + n_corners
                    q_b_sc[g_idx, c0_s:c1_s] = q_tri_all[g_idx]
                    w_g = float(np.sum(wb[g_idx]))
                    if nb_loc is not None and g_idx.size > 0:
                        mn = np.sum(nb_loc[g_idx] * wb[g_idx, None], axis=0)
                        mn_norm = float(np.linalg.norm(mn))
                        mean_n = (
                            mn / mn_norm
                            if mn_norm > 1e-14
                            else nb_loc[int(g_idx[0])].copy()
                        )
                    else:
                        mean_n = np.zeros(dim, dtype=np.float64)
                    box_sheets_h.append(
                        _LocalSheetMeta(
                            col_start=c0_s,
                            col_end=c1_s,
                            m_poly=np.zeros((0, 0), dtype=np.float64),
                            mean_nrm=mean_n,
                            w_sum=w_g,
                            elem_ids=ent_g,
                            boundary_elem_ids=(
                                bnd_g
                                if bnd_g is not None
                                else _compute_boundary_entities(
                                    ent_g, entity_neighbors, straddling_entities
                                )
                            ),
                            comp_id=cid_g,
                            node_idx=(
                                (s0 + g_idx).astype(np.int64)
                                if need_pc_nodes
                                else None
                            ),
                            spacing=sp_g,
                            dn_cap=cap_g,
                        )
                    )
                cur_sheets.append(box_sheets_h)
                r_b_sc = int(q_b_sc.shape[1])
            else:
                wv_b = swb[:, None] * v_b
                if len(sheet_specs) > 1:
                    n_leaf_split += 1
                    q_parts: list[tuple[np.ndarray, np.ndarray]] = []
                    box_sheets: list[_LocalSheetMeta] = []
                    col_cur = 0
                    for g_idx, ent_g, bnd_g, cid_g, sp_g, cap_g in sheet_specs:
                        q_g = _rank_revealing_orthonormal_basis(
                            wv_b[g_idx], tol=config.basis_tol
                        )
                        r_g = int(q_g.shape[1])
                        if r_g == 0:
                            continue
                        m_g = q_g.T @ wv_b[g_idx]
                        w_g = float(np.sum(wb[g_idx]))
                        if nb_loc is not None:
                            mn = np.sum(
                                nb_loc[g_idx] * wb[g_idx, None], axis=0
                            )
                            mn_norm = float(np.linalg.norm(mn))
                            mean_n = (
                                mn / mn_norm
                                if mn_norm > 1e-14
                                else nb_loc[int(g_idx[0])].copy()
                            )
                        else:
                            mean_n = np.zeros(dim, dtype=np.float64)
                        q_parts.append((g_idx, q_g))
                        box_sheets.append(
                            _LocalSheetMeta(
                                col_start=col_cur,
                                col_end=col_cur + r_g,
                                m_poly=m_g,
                                mean_nrm=mean_n,
                                w_sum=w_g,
                                elem_ids=ent_g,
                                boundary_elem_ids=(
                                    bnd_g
                                    if bnd_g is not None
                                    else _compute_boundary_entities(
                                        ent_g,
                                        entity_neighbors,
                                        straddling_entities,
                                    )
                                ),
                                comp_id=cid_g,
                                node_idx=(
                                    (s0 + g_idx).astype(np.int64)
                                    if need_pc_nodes
                                    else None
                                ),
                                spacing=sp_g,
                                dn_cap=cap_g,
                            )
                        )
                        col_cur += r_g
                    q_b_sc = np.zeros((n_loc, col_cur), dtype=np.float64)
                    c0_q = 0
                    for g_idx, q_g in q_parts:
                        rg = int(q_g.shape[1])
                        q_b_sc[g_idx, c0_q : c0_q + rg] = q_g
                        c0_q += rg
                    cur_sheets.append(box_sheets)
                    k_b = len(box_sheets)
                else:
                    (
                        g_only,
                        ent_only,
                        bnd_only,
                        cid_only,
                        sp_only,
                        cap_only,
                    ) = sheet_specs[0]
                    q_b_sc = _rank_revealing_orthonormal_basis(
                        wv_b, tol=config.basis_tol
                    )
                    r_b_sc = int(q_b_sc.shape[1])
                    m_b = q_b_sc.T @ wv_b
                    w_b = float(np.sum(wb))
                    if nb_loc is not None and n_loc > 0:
                        mn = np.sum(nb_loc * wb[:, None], axis=0)
                        mn_norm = float(np.linalg.norm(mn))
                        mean_n = (
                            mn / mn_norm if mn_norm > 1e-14 else nb_loc[0].copy()
                        )
                    else:
                        mean_n = np.zeros(dim, dtype=np.float64)
                    cur_sheets.append(
                        [
                            _LocalSheetMeta(
                                col_start=0,
                                col_end=r_b_sc,
                                m_poly=m_b,
                                mean_nrm=mean_n,
                                w_sum=w_b,
                                elem_ids=ent_only,
                                boundary_elem_ids=(
                                    bnd_only
                                    if bnd_only is not None
                                    else _compute_boundary_entities(
                                        ent_only,
                                        entity_neighbors,
                                        straddling_entities,
                                    )
                                ),
                                comp_id=cid_only,
                                node_idx=(
                                    (s0 + g_only).astype(np.int64)
                                    if need_pc_nodes
                                    else None
                                ),
                                spacing=sp_only,
                                dn_cap=cap_only,
                            )
                        ]
                    )
                    k_b = 1
                r_b_sc = int(q_b_sc.shape[1])

            q_b = (
                q_b_sc
                if n_comp == 1
                else np.ascontiguousarray(
                    np.kron(q_b_sc, eye_comp), dtype=np.float64
                )
            )
            r_b = int(q_b.shape[1])
            leaf_max_k = max(leaf_max_k, k_b)
            leaf_k_counts[k_b] = leaf_k_counts.get(k_b, 0) + 1
            leaf_q_list.append(q_b)
            leaf_q_sc_list.append(q_b_sc)
            leaf_ranks[b] = r_b
            leaf_sc_ranks[b] = r_b_sc

        # Batched skeleton quadrature basis for List-2 far interactions
        # (skip unused DOF-node ID when leaf_hypersingular_curl_builder overrides)
        if leaf_hypersingular_curl_builder is None:
            leaf_pts_batch = [
                pts_p[int(tree.leaf_starts[b]) : int(tree.leaf_ends[b])]
                for b in range(n_leaves)
            ]
            sk_l0_list, ip_l0_list, max_e_l0 = _batched_bounded_skeleton_id(
                leaf_pts_batch,
                s_idx,
                s_deg,
                tol=skel_tol_eff,
                max_entry=2.0,
                max_rank=n_skel_poly,
                use_compiled_c=config.use_compiled_c,
                n_threads=config.n_threads,
            )
            max_skel_interp_entry = max(max_skel_interp_entry, max_e_l0)
            for b in range(n_leaves):
                s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
                xb = leaf_pts_batch[b]
                swb = sqrt_w_p[s0:s1]
                wb = wts_p[s0:s1]
                q_b_sc = leaf_q_sc_list[b]
                r_b_sc = int(q_b_sc.shape[1])
                skel_idx = sk_l0_list[b]
                interp_b = ip_l0_list[b]
                s_b = int(skel_idx.size)
                leaf_skel_counts[b] = s_b
                leaf_skel_coords_list.append(xb[skel_idx])
                leaf_interp_list.append(interp_b)

                q_w_tgt = (
                    (q_b_sc.T * swb[None, :])
                    if config.use_weight_scaling
                    else q_b_sc.T
                )
                mono_b = q_w_tgt @ interp_b  # (r_b_sc, s_b)
                leaf_mono_list.append(mono_b)

                if r_rcip_leaf_blocks is not None:
                    r_blk = r_rcip_leaf_blocks[b]
                    p_unscaled = inv_sqrt_w_p[s0:s1, None] * q_b_sc
                    rp = r_blk @ p_unscaled  # (n_b, r_b_sc)
                    mono_src_b = (rp.T * wb[None, :]) @ interp_b
                elif config.use_weight_scaling:
                    mono_src_b = mono_b.astype(dt, copy=False)
                else:
                    mono_src_b = ((q_b_sc.T * wb[None, :]) @ interp_b).astype(
                        dt, copy=False
                    )
                leaf_mono_src_list.append(mono_src_b)

                dip_b = np.zeros((dim, r_b_sc, s_b), dtype=dt)
                if nrms_p is not None:
                    nb = nrms_p[s0:s1]
                    if r_rcip_leaf_blocks is not None:
                        r_blk = r_rcip_leaf_blocks[b]
                        p_unscaled = inv_sqrt_w_p[s0:s1, None] * q_b_sc
                        rp = r_blk @ p_unscaled  # (n_b, r_b_sc)
                        for a in range(dim):
                            dip_b[a] = (
                                rp.T * (wb * nb[:, a])[None, :]
                            ) @ interp_b
                    else:
                        for a in range(dim):
                            q_wa = (
                                q_b_sc.T * (swb * nb[:, a])[None, :]
                                if config.use_weight_scaling
                                else q_b_sc.T * (wb * nb[:, a])[None, :]
                            )
                            dip_b[a] = q_wa @ interp_b
                leaf_dip_list.append(dip_b)

        all_level_sheets.append(cur_sheets)
        n_split_per_level.append(n_leaf_split)
        max_sheets_per_level.append(leaf_max_k)
        sheet_counts_per_level.append(dict(sorted(leaf_k_counts.items())))

        # Pack level-0 padded skeleton & moment arrays
        r_pad_list: list[int] = [max(1, int(np.max(leaf_ranks)))]
        r_sc_pad_list: list[int] = [max(1, int(np.max(leaf_sc_ranks)))]
        s_pad_list: list[int] = [
            max(1, int(np.max(leaf_skel_counts))) if leaf_skel_counts.size > 0 else 1
        ]
        ranks_list: list[np.ndarray] = [leaf_ranks]
        sc_ranks_list: list[np.ndarray] = [leaf_sc_ranks]
        skel_counts_list: list[np.ndarray] = [leaf_skel_counts]

        skel_coords_0 = np.zeros((n_leaves, s_pad_list[0], dim), dtype=np.float64)
        mono_0 = np.zeros(
            (n_leaves, r_sc_pad_list[0], s_pad_list[0]), dtype=np.float64
        )
        mono_src_0 = np.zeros(
            (n_leaves, r_sc_pad_list[0], s_pad_list[0]), dtype=dt
        )
        dip_0 = np.zeros(
            (n_leaves, dim, r_sc_pad_list[0], s_pad_list[0]), dtype=dt
        )
        vec_mono_levels: list[np.ndarray] | None = None
        vec_mono_src_levels: list[np.ndarray] | None = None
        if leaf_hypersingular_curl_builder is None:
            if is_vec and use_energy_ortho:
                vm_0 = np.zeros(
                    (n_leaves, n_comp, r_pad_list[0], s_pad_list[0]),
                    dtype=np.float64,
                )
                vms_0 = np.zeros(
                    (n_leaves, n_comp, r_pad_list[0], s_pad_list[0]),
                    dtype=np.float64,
                )
                for b in range(n_leaves):
                    rb_sc = int(leaf_sc_ranks[b])
                    sb = int(leaf_skel_counts[b])
                    for ci in range(n_comp):
                        vm_0[b, ci, ci : n_comp * rb_sc : n_comp, :sb] = (
                            leaf_mono_list[b]
                        )
                        vms_0[b, ci, ci : n_comp * rb_sc : n_comp, :sb] = (
                            leaf_mono_src_list[b]
                        )
                vec_mono_levels = [vm_0]
                vec_mono_src_levels = [vms_0]
            for b in range(n_leaves):
                rb_sc = int(leaf_sc_ranks[b])
                sb = int(leaf_skel_counts[b])
                skel_coords_0[b, :sb, :] = leaf_skel_coords_list[b]
                mono_0[b, :rb_sc, :sb] = leaf_mono_list[b]
                mono_src_0[b, :rb_sc, :sb] = leaf_mono_src_list[b]
                dip_0[b, :, :rb_sc, :sb] = leaf_dip_list[b]

        skel_coords_levels: list[np.ndarray] = [skel_coords_0]
        mono_levels: list[np.ndarray] = [mono_0]
        mono_src_levels: list[np.ndarray] = [mono_src_0]
        dip_levels: list[np.ndarray] = [dip_0]
        transfer_levels: list[np.ndarray | None] = [None]
        skel_j_levels: list[np.ndarray | None] = [None]

        # Optional Maue hypersingular curl moments & rank-1 stabilization vector
        curl_levels: list[np.ndarray] | None = None
        if leaf_hypersingular_curl_builder is not None:
            curl_0, curl_skel_coords_l, max_curl_interp = (
                leaf_hypersingular_curl_builder(
                    tree, leaf_q_list, s_idx, s_deg, skel_tol_eff
                )
            )
            curl_levels = [curl_0]
            # Replace leaf skeleton coords with exact quadrature-node skeletons
            # from curl_0 (zero exterior vertex-to-quadrature extrapolation!)
            leaf_skel_coords_list = curl_skel_coords_l
            leaf_skel_counts = np.array(
                [int(sc.shape[0]) for sc in curl_skel_coords_l], dtype=np.int64
            )
            s_pad_0_curl = max(1, int(np.max(leaf_skel_counts)))
            skel_coords_0 = np.zeros(
                (n_leaves, s_pad_0_curl, dim), dtype=np.float64
            )
            for b in range(n_leaves):
                sb = int(leaf_skel_counts[b])
                if sb > 0:
                    skel_coords_0[b, :sb, :] = curl_skel_coords_l[b]
            s_pad_list[0] = s_pad_0_curl
            skel_counts_list[0] = leaf_skel_counts
            skel_coords_levels[0] = skel_coords_0
            mono_levels[0] = np.zeros(
                (n_leaves, r_sc_pad_list[0], s_pad_0_curl), dtype=np.float64
            )
            mono_src_levels[0] = np.zeros(
                (n_leaves, r_sc_pad_list[0], s_pad_0_curl), dtype=dt
            )
            dip_levels[0] = np.zeros(
                (n_leaves, dim, r_sc_pad_list[0], s_pad_0_curl), dtype=dt
            )
            max_skel_interp_entry = float(max_curl_interp)

        r1_levels: list[np.ndarray] | None = None
        r1_n_comp = 0
        r1_vecs_p: np.ndarray | None = None
        if rank1_stab_vec is not None and abs(rank1_stab_alpha) > 0.0:
            v_arr = np.asarray(rank1_stab_vec, dtype=np.float64)
            if v_arr.ndim == 1:
                v_arr = v_arr[None, :]
            r1_n_comp = int(v_arr.shape[0])
            r1_vecs_p = v_arr[:, dof_perm]
            r1_0 = np.zeros((n_leaves, r1_n_comp, r_pad_list[0]), dtype=np.float64)
            for b in range(n_leaves):
                ds0, ds1 = int(dof_leaf_starts[b]), int(dof_leaf_ends[b])
                rb = int(leaf_ranks[b])
                if rb > 0:
                    vb = (
                        r1_vecs_p[:, ds0:ds1] * dof_sqrt_w_p[None, ds0:ds1]
                        if config.use_weight_scaling
                        else r1_vecs_p[:, ds0:ds1]
                    )
                    r1_0[b, :, :rb] = vb @ leaf_q_list[b]
            r1_levels = [r1_0]

        # Propagate orthonormal bases (sheet-aware!) & skeleton moments upward
        for lev in range(1, tree.n_levels):
            t_lev = tree.levels[lev]
            c_lev = tree.levels[lev - 1]
            n_p = t_lev.n_boxes
            n_c = c_lev.n_boxes
            c_ptr = t_lev.children_ptr
            c_ids = t_lev.children_ids
            c_orth = c_lev.child_orthants
            assert c_ptr is not None and c_ids is not None and c_orth is not None

            c_ranks = ranks_list[lev - 1]
            c_sc_ranks = sc_ranks_list[lev - 1]
            r_pad_c = r_pad_list[lev - 1]

            p_ranks = np.zeros(n_p, dtype=np.int64)
            p_sc_ranks = np.zeros(n_p, dtype=np.int64)
            p_skel_counts = np.zeros(n_p, dtype=np.int64)
            next_sheets: list[list[_LocalSheetMeta]] = []
            c2p_sheet_lev: dict[tuple[int, int], int] = {}
            p_q_blocks: list[tuple[np.ndarray, np.ndarray]] = []
            p_j_blocks: list[list[tuple[int, np.ndarray]]] = []
            p_skel_coords_l: list[np.ndarray] = []
            p_mono_l: list[np.ndarray] = []
            p_mono_src_l: list[np.ndarray] = []
            p_dip_l: list[np.ndarray] = []
            p_vec_mono_l: list[np.ndarray] = []
            p_vec_mono_src_l: list[np.ndarray] = []
            p_curl_l: list[np.ndarray] = []
            p_r1_l: list[np.ndarray] = []

            prev_sc = skel_coords_levels[lev - 1]
            prev_skc = skel_counts_list[lev - 1]
            prev_mono = mono_levels[lev - 1]
            prev_mono_src = mono_src_levels[lev - 1]
            prev_dip = dip_levels[lev - 1]
            prev_vm = (
                None if vec_mono_levels is None else vec_mono_levels[lev - 1]
            )
            prev_vms = (
                None
                if vec_mono_src_levels is None
                else vec_mono_src_levels[lev - 1]
            )
            prev_curl = None if curl_levels is None else curl_levels[lev - 1]
            prev_r1 = None if r1_levels is None else r1_levels[lev - 1]

            # Pre-batch all parent skeleton IDs at level lev via C99+OpenMP
            p_all_c_pts_l: list[np.ndarray] = []
            for p_s in range(n_p):
                kids_s = c_ids[int(c_ptr[p_s]) : int(c_ptr[p_s + 1])]
                k_pts_s = [
                    prev_sc[int(c_i), : int(prev_skc[c_i]), :]
                    for c_i in kids_s
                    if int(prev_skc[c_i]) > 0
                ]
                p_all_c_pts_l.append(
                    np.vstack(k_pts_s)
                    if k_pts_s
                    else np.zeros((0, dim), dtype=np.float64)
                )
            p_sk_idx_batch, p_j_all_batch, p_max_e_lev = (
                _batched_bounded_skeleton_id(
                    p_all_c_pts_l,
                    s_idx,
                    s_deg,
                    tol=skel_tol_eff,
                    max_entry=2.0,
                    max_rank=n_skel_poly,
                    use_compiled_c=config.use_compiled_c,
                    n_threads=config.n_threads,
                )
            )
            max_skel_interp_entry = max(max_skel_interp_entry, p_max_e_lev)

            n_p_split = 0
            p_max_k = 0
            p_k_counts: dict[int, int] = {}
            for p in range(n_p):
                kids = c_ids[int(c_ptr[p]) : int(c_ptr[p + 1])]
                kid_offsets_sc: list[tuple[int, int, int]] = []
                # Collect child sheet entries:
                # (child_id, child_sheet_idx, row0_sc, row1_sc, m_shift, meta)
                child_sheet_entries: list[
                    tuple[int, int, int, int, np.ndarray, _LocalSheetMeta]
                ] = []
                off_sc = 0
                for c in kids:
                    ci = int(c)
                    rc_sc = int(c_sc_ranks[ci])
                    orth_key = tuple(int(v) for v in c_orth[ci])
                    s_mat = shifts[orth_key]
                    for s_ci, sh in enumerate(cur_sheets[ci]):
                        m_sh = (
                            s_mat.T if use_hat else (sh.m_poly @ s_mat)
                        )
                        child_sheet_entries.append(
                            (
                                ci,
                                s_ci,
                                off_sc + sh.col_start,
                                off_sc + sh.col_end,
                                m_sh,
                                sh,
                            )
                        )
                    kid_offsets_sc.append((ci, off_sc, off_sc + rc_sc))
                    off_sc += rc_sc
                tot_child_rows_sc = off_sc

                if do_sheet_split and len(child_sheet_entries) >= 2:
                    if sheet_mode == "normal":
                        cs_nrms = np.vstack(
                            [e[5].mean_nrm for e in child_sheet_entries]
                        )
                        p_groups = _partition_normal_sheets(
                            cs_nrms,
                            threshold=config.sheet_normal_threshold,
                            max_splits=config.max_sheet_splits,
                        )
                    else:
                        p_groups = _group_child_sheets_topology(
                            [(e[0], e[5]) for e in child_sheet_entries],
                            child_grid_coords=c_lev.grid_coords,
                            child_centers=c_lev.centers,
                            child_box_extent=float(c_lev.box_extent),
                            pts_p=pts_p,
                            nrms_p=nrms_p,
                            has_mesh_adj=has_mesh_adj,
                            entity_neighbors=entity_neighbors,
                            entity_normals=entity_normals,
                            has_comp_ids=has_comp_ids,
                            crease_cos=config.sheet_crease_cos,
                            normal_threshold=config.sheet_normal_threshold,
                            max_splits=config.max_sheet_splits,
                        )
                else:
                    p_groups = [
                        np.arange(len(child_sheet_entries), dtype=np.int64)
                    ]

                def _merge_sheet_meta(
                    grp_idx: np.ndarray,
                    c0_m: int,
                    c1_m: int,
                    m_poly_m: np.ndarray,
                    mean_n_m: np.ndarray,
                    w_m: float,
                    entries: list[
                        tuple[int, int, int, int, np.ndarray, _LocalSheetMeta]
                    ] = child_sheet_entries,
                ) -> _LocalSheetMeta:
                    elem_u: set[int] = set()
                    bnd_cand: set[int] = set()
                    node_parts: list[np.ndarray] = []
                    sp_max = 0.0
                    cap_min = math.inf
                    cid_m = (
                        entries[int(grp_idx[0])][5].comp_id
                        if grp_idx.size > 0
                        else -1
                    )
                    for ei_m in grp_idx:
                        sh_m = entries[int(ei_m)][5]
                        if sh_m.elem_ids:
                            elem_u.update(sh_m.elem_ids)
                        if sh_m.boundary_elem_ids:
                            bnd_cand.update(sh_m.boundary_elem_ids)
                        elif sh_m.elem_ids:
                            bnd_cand.update(sh_m.elem_ids)
                        if sh_m.node_idx is not None:
                            node_parts.append(sh_m.node_idx)
                        sp_max = max(sp_max, sh_m.spacing)
                        cap_min = min(cap_min, sh_m.dn_cap)
                    elem_f = frozenset(elem_u)
                    if entity_neighbors is not None and bnd_cand:
                        bnd_keep: list[int] = []
                        for e_id in bnd_cand:
                            if e_id in straddling_entities:
                                bnd_keep.append(e_id)
                                continue
                            for nb in entity_neighbors[e_id]:
                                if nb not in elem_f:
                                    bnd_keep.append(e_id)
                                    break
                        bnd_f = frozenset(bnd_keep)
                    else:
                        bnd_f = frozenset(bnd_cand)
                    merged_nodes = (
                        np.concatenate(node_parts) if node_parts else None
                    )
                    return _LocalSheetMeta(
                        col_start=c0_m,
                        col_end=c1_m,
                        m_poly=m_poly_m,
                        mean_nrm=mean_n_m,
                        w_sum=w_m,
                        elem_ids=elem_f,
                        boundary_elem_ids=bnd_f,
                        comp_id=cid_m,
                        node_idx=merged_nodes,
                        spacing=sp_max,
                        dn_cap=cap_min,
                    )

                if use_hat:
                    k_p_box = len(p_groups)
                    if k_p_box > 1:
                        n_p_split += 1
                    q_p_sc = np.zeros(
                        (tot_child_rows_sc, k_p_box * n_corners),
                        dtype=np.float64,
                    )
                    p_sheet_list_h: list[_LocalSheetMeta] = []
                    for s_pi, grp in enumerate(p_groups):
                        c0_p = s_pi * n_corners
                        c1_p = c0_p + n_corners
                        n_acc = np.zeros(dim, dtype=np.float64)
                        w_acc = 0.0
                        for ei in grp:
                            ci_e, sci_e, r0_e, r1_e, m_e, sh_e = (
                                child_sheet_entries[int(ei)]
                            )
                            q_p_sc[r0_e:r1_e, c0_p:c1_p] = m_e
                            c2p_sheet_lev[(ci_e, sci_e)] = s_pi
                            n_acc += sh_e.w_sum * sh_e.mean_nrm
                            w_acc += sh_e.w_sum
                        n_norm = float(np.linalg.norm(n_acc))
                        mean_n = (
                            n_acc / n_norm
                            if n_norm > 1e-14
                            else child_sheet_entries[int(grp[0])][
                                5
                            ].mean_nrm.copy()
                        )
                        p_sheet_list_h.append(
                            _merge_sheet_meta(
                                grp,
                                c0_p,
                                c1_p,
                                np.zeros((0, 0), dtype=np.float64),
                                mean_n,
                                w_acc,
                            )
                        )
                    next_sheets.append(p_sheet_list_h)
                elif len(p_groups) > 1:
                    n_p_split += 1
                    p_sheet_list: list[_LocalSheetMeta] = []
                    qp_parts: list[tuple[list[int], np.ndarray]] = []
                    col_cur = 0
                    for s_pi, grp in enumerate(p_groups):
                        row_list: list[int] = []
                        h_blocks: list[np.ndarray] = []
                        n_acc = np.zeros(dim, dtype=np.float64)
                        w_acc = 0.0
                        for ei in grp:
                            ci_e, sci_e, r0_e, r1_e, m_e, sh_e = (
                                child_sheet_entries[int(ei)]
                            )
                            c2p_sheet_lev[(ci_e, sci_e)] = s_pi
                            row_list.extend(range(r0_e, r1_e))
                            h_blocks.append(m_e)
                            n_acc += sh_e.w_sum * sh_e.mean_nrm
                            w_acc += sh_e.w_sum
                        h_g = (
                            np.vstack(h_blocks)
                            if h_blocks
                            else np.zeros((0, n_poly))
                        )
                        q_g = _rank_revealing_orthonormal_basis(
                            h_g, tol=config.basis_tol
                        )
                        rg = int(q_g.shape[1])
                        if rg == 0:
                            continue
                        n_norm = float(np.linalg.norm(n_acc))
                        mean_n = (
                            n_acc / n_norm
                            if n_norm > 1e-14
                            else child_sheet_entries[int(grp[0])][
                                5
                            ].mean_nrm.copy()
                        )
                        qp_parts.append((row_list, q_g))
                        p_sheet_list.append(
                            _merge_sheet_meta(
                                grp,
                                col_cur,
                                col_cur + rg,
                                q_g.T @ h_g,
                                mean_n,
                                w_acc,
                            )
                        )
                        col_cur += rg
                    q_p_sc = np.zeros(
                        (tot_child_rows_sc, col_cur), dtype=np.float64
                    )
                    c0_q = 0
                    for row_list, q_g in qp_parts:
                        rg = int(q_g.shape[1])
                        rows_g = np.asarray(row_list, dtype=np.int64)
                        q_p_sc[rows_g, c0_q : c0_q + rg] = q_g
                        c0_q += rg
                    next_sheets.append(p_sheet_list)
                    k_p_box = len(p_sheet_list)
                else:
                    grp0 = p_groups[0]
                    for ei in grp0:
                        ci_e, sci_e = (
                            child_sheet_entries[int(ei)][0],
                            child_sheet_entries[int(ei)][1],
                        )
                        c2p_sheet_lev[(ci_e, sci_e)] = 0
                    h_mat = (
                        np.vstack([e[4] for e in child_sheet_entries])
                        if child_sheet_entries
                        else np.zeros((0, n_poly))
                    )
                    q_p_sc = _rank_revealing_orthonormal_basis(
                        h_mat, tol=config.basis_tol
                    )
                    rp_loc = int(q_p_sc.shape[1])
                    n_acc = np.zeros(dim, dtype=np.float64)
                    w_acc = 0.0
                    for _, _, _, _, _, sh_e in child_sheet_entries:
                        n_acc += sh_e.w_sum * sh_e.mean_nrm
                        w_acc += sh_e.w_sum
                    n_norm = float(np.linalg.norm(n_acc))
                    mean_n = (
                        n_acc / n_norm
                        if n_norm > 1e-14
                        else (
                            child_sheet_entries[0][5].mean_nrm.copy()
                            if child_sheet_entries
                            else np.zeros(dim, dtype=np.float64)
                        )
                    )
                    next_sheets.append(
                        [
                            _merge_sheet_meta(
                                grp0,
                                0,
                                rp_loc,
                                q_p_sc.T @ h_mat,
                                mean_n,
                                w_acc,
                            )
                        ]
                    )
                    k_p_box = 1

                p_max_k = max(p_max_k, k_p_box)
                p_k_counts[k_p_box] = p_k_counts.get(k_p_box, 0) + 1
                rp_sc = int(q_p_sc.shape[1])
                rp = rp_sc * n_comp
                p_sc_ranks[p] = rp_sc
                p_ranks[p] = rp
                p_q_blocks.append((kids, q_p_sc))

                # Retrieve batched parent skeleton ID for box p
                all_c_pts = p_all_c_pts_l[p]
                sk_idx = p_sk_idx_batch[p]
                j_all = p_j_all_batch[p]
                sp = int(sk_idx.size)
                if sp > 0:
                    p_skel_coords_l.append(all_c_pts[sk_idx])
                else:
                    p_skel_coords_l.append(np.zeros((0, dim), dtype=np.float64))
                p_skel_counts[p] = sp

                mono_p = np.zeros((rp_sc, sp), dtype=np.float64)
                mono_src_p = np.zeros((rp_sc, sp), dtype=dt)
                dip_p = np.zeros((dim, rp_sc, sp), dtype=dt)
                vm_p = (
                    np.zeros((n_comp, rp, sp), dtype=np.float64)
                    if prev_vm is not None
                    else None
                )
                vms_p = (
                    np.zeros((n_comp, rp, sp), dtype=np.float64)
                    if prev_vms is not None
                    else None
                )
                curl_p = (
                    np.zeros((dim, rp, sp), dtype=dt)
                    if prev_curl is not None
                    else None
                )
                r1_p = (
                    np.zeros((r1_n_comp, rp), dtype=np.float64)
                    if prev_r1 is not None
                    else None
                )
                s_off = 0
                kid_j_list: list[tuple[int, np.ndarray]] = []
                for c, r0_sc, r1_sc in kid_offsets_sc:
                    sc = int(prev_skc[c])
                    rc_sc = r1_sc - r0_sc
                    q_pc_sc = q_p_sc[r0_sc:r1_sc, :]  # (rc_sc, rp_sc)
                    j_c = j_all[s_off : s_off + sc, :]  # (sc, sp)
                    kid_j_list.append((c, j_c))
                    mono_p += q_pc_sc.T @ prev_mono[c, :rc_sc, :sc] @ j_c
                    mono_src_p += q_pc_sc.T @ prev_mono_src[c, :rc_sc, :sc] @ j_c
                    for a in range(dim):
                        dip_p[a] += q_pc_sc.T @ prev_dip[c, a, :rc_sc, :sc] @ j_c
                        if curl_p is not None and prev_curl is not None:
                            curl_p[a] += (
                                q_pc_sc.T @ prev_curl[c, a, :rc_sc, :sc] @ j_c
                            )
                    if (
                        vm_p is not None
                        and vms_p is not None
                        and prev_vm is not None
                        and prev_vms is not None
                    ):
                        q_pc_v = np.kron(q_pc_sc, eye_comp)
                        rc_v = rc_sc * n_comp
                        for ci in range(n_comp):
                            vm_p[ci] += (
                                q_pc_v.T @ prev_vm[c, ci, :rc_v, :sc] @ j_c
                            )
                            vms_p[ci] += (
                                q_pc_v.T @ prev_vms[c, ci, :rc_v, :sc] @ j_c
                            )
                    if r1_p is not None and prev_r1 is not None:
                        q_pc_r1 = (
                            q_pc_sc
                            if n_comp == 1
                            else np.kron(q_pc_sc, eye_comp)
                        )
                        rc_v = rc_sc * n_comp
                        r1_p += prev_r1[c, :, :rc_v] @ q_pc_r1
                    s_off += sc
                p_j_blocks.append(kid_j_list)
                p_mono_l.append(mono_p)
                p_mono_src_l.append(mono_src_p)
                p_dip_l.append(dip_p)
                if vm_p is not None and vms_p is not None:
                    p_vec_mono_l.append(vm_p)
                    p_vec_mono_src_l.append(vms_p)
                if curl_p is not None:
                    p_curl_l.append(curl_p)
                if r1_p is not None:
                    p_r1_l.append(r1_p)

            all_level_sheets.append(next_sheets)
            child_to_parent_sheet.append(c2p_sheet_lev)
            n_split_per_level.append(n_p_split)
            max_sheets_per_level.append(p_max_k)
            sheet_counts_per_level.append(dict(sorted(p_k_counts.items())))
            r_pad_p = max(1, int(np.max(p_ranks)))
            r_sc_pad_p = max(1, int(np.max(p_sc_ranks)))
            s_pad_p = max(1, int(np.max(p_skel_counts)))
            s_pad_c = s_pad_list[lev - 1]
            t_mat = np.zeros((n_c, r_pad_p, r_pad_c), dtype=np.float64)
            j_mat = np.zeros((n_c, s_pad_p, s_pad_c), dtype=np.float64)
            for p in range(n_p):
                kids, q_p_sc = p_q_blocks[p]
                rp = int(p_ranks[p])
                sp = int(p_skel_counts[p])
                off_sc = 0
                for c in kids:
                    rc_sc = int(c_sc_ranks[c])
                    rc = int(c_ranks[c])
                    q_blk_sc = q_p_sc[off_sc : off_sc + rc_sc, :]
                    t_mat[int(c), :rp, :rc] = (
                        q_blk_sc.T
                        if n_comp == 1
                        else np.kron(q_blk_sc.T, eye_comp)
                    )
                    off_sc += rc_sc
                for c_id, j_c in p_j_blocks[p]:
                    sc_id = int(j_c.shape[0])
                    j_mat[c_id, :sp, :sc_id] = j_c.T

            sc_p = np.zeros((n_p, s_pad_p, dim), dtype=np.float64)
            mp_arr = np.zeros((n_p, r_sc_pad_p, s_pad_p), dtype=np.float64)
            mps_arr = np.zeros((n_p, r_sc_pad_p, s_pad_p), dtype=dt)
            dp_arr = np.zeros((n_p, dim, r_sc_pad_p, s_pad_p), dtype=dt)
            vmp_arr = (
                np.zeros((n_p, n_comp, r_pad_p, s_pad_p), dtype=np.float64)
                if vec_mono_levels is not None
                else None
            )
            vmsp_arr = (
                np.zeros((n_p, n_comp, r_pad_p, s_pad_p), dtype=np.float64)
                if vec_mono_src_levels is not None
                else None
            )
            cp_arr = (
                np.zeros((n_p, dim, r_pad_p, s_pad_p), dtype=dt)
                if curl_levels is not None
                else None
            )
            r1p_arr = (
                np.zeros((n_p, r1_n_comp, r_pad_p), dtype=np.float64)
                if r1_levels is not None
                else None
            )
            for p in range(n_p):
                rp = int(p_ranks[p])
                rp_sc = int(p_sc_ranks[p])
                sp = int(p_skel_counts[p])
                sc_p[p, :sp, :] = p_skel_coords_l[p]
                mp_arr[p, :rp_sc, :sp] = p_mono_l[p]
                mps_arr[p, :rp_sc, :sp] = p_mono_src_l[p]
                dp_arr[p, :, :rp_sc, :sp] = p_dip_l[p]
                if vmp_arr is not None and vmsp_arr is not None:
                    vmp_arr[p, :, :rp, :sp] = p_vec_mono_l[p]
                    vmsp_arr[p, :, :rp, :sp] = p_vec_mono_src_l[p]
                if cp_arr is not None:
                    cp_arr[p, :, :rp, :sp] = p_curl_l[p]
                if r1p_arr is not None:
                    r1p_arr[p, :, :rp] = p_r1_l[p]

            r_pad_list.append(r_pad_p)
            r_sc_pad_list.append(r_sc_pad_p)
            s_pad_list.append(s_pad_p)
            ranks_list.append(p_ranks)
            sc_ranks_list.append(p_sc_ranks)
            skel_counts_list.append(p_skel_counts)
            skel_coords_levels.append(sc_p)
            mono_levels.append(mp_arr)
            mono_src_levels.append(mps_arr)
            dip_levels.append(dp_arr)
            if vec_mono_levels is not None and vmp_arr is not None:
                vec_mono_levels.append(vmp_arr)
            if vec_mono_src_levels is not None and vmsp_arr is not None:
                vec_mono_src_levels.append(vmsp_arr)
            if curl_levels is not None and cp_arr is not None:
                curl_levels.append(cp_arr)
            if r1_levels is not None and r1p_arr is not None:
                r1_levels.append(r1p_arr)
            transfer_levels.append(t_mat)
            skel_j_levels.append(j_mat)
            cur_sheets = next_sheets

        # Determine effective top level where total DOFs <= eff_bot_cap
        n_eff_levels = tree.n_levels
        if use_hat:
            corners_d = _trilinear_corner_offsets(dim)
            for lev in range(tree.n_levels):
                t_lv = tree.levels[lev]
                v_all = (
                    t_lv.grid_coords[:, None, :] + corners_d[None, :, :]
                ).reshape(-1, dim)
                base_k = int(1 << (t_lv.tree_depth + 1)) + 2
                if dim == 2:
                    vk = v_all[:, 0] * base_k + v_all[:, 1]
                else:
                    vk = (v_all[:, 0] * base_k + v_all[:, 1]) * base_k + v_all[:, 2]
                n_v_l = int(np.unique(vk).size)
                if (
                    n_v_l <= eff_bot_cap
                    and (lev + 1) >= config.min_coarse_levels
                ):
                    n_eff_levels = lev + 1
                    break
        else:
            for lev in range(tree.n_levels):
                dofs_l = int(np.sum(ranks_list[lev]))
                if (
                    dofs_l <= eff_bot_cap
                    and (lev + 1) >= config.min_coarse_levels
                ):
                    n_eff_levels = lev + 1
                    break

        # If we stopped early, recompute bottom level's List-2 to include all
        # non-List-1 pairs at n_eff_levels - 1
        eff_tree_levels = list(tree.levels[:n_eff_levels])
        if n_eff_levels < tree.n_levels:
            last = eff_tree_levels[-1]
            near_map: dict[int, set[int]] = {b: set() for b in range(last.n_boxes)}
            for ti, si in zip(last.list1_tgt, last.list1_src, strict=True):
                near_map[int(ti)].add(int(si))
            l2_t_all: list[int] = []
            l2_s_all: list[int] = []
            for b in range(last.n_boxes):
                nb_set = near_map[b]
                for nb in range(last.n_boxes):
                    if nb not in nb_set:
                        l2_t_all.append(b)
                        l2_s_all.append(nb)
            eff_tree_levels[-1] = BoxTreeLevel(
                level=last.level,
                tree_depth=last.tree_depth,
                box_extent=last.box_extent,
                grid_coords=last.grid_coords,
                centers=last.centers,
                parent_of=None,
                child_orthants=None,
                children_ptr=last.children_ptr,
                children_ids=last.children_ids,
                list1_tgt=last.list1_tgt,
                list1_src=last.list1_src,
                list2_tgt=np.asarray(l2_t_all, dtype=np.int64),
                list2_src=np.asarray(l2_s_all, dtype=np.int64),
            )
            tree = OccupiedBoxTree(
                dim=tree.dim,
                root_center=tree.root_center,
                root_extent=tree.root_extent,
                n_nodes=tree.n_nodes,
                leaf_depth=tree.leaf_depth,
                perm=tree.perm,
                inv_perm=tree.inv_perm,
                leaf_starts=tree.leaf_starts,
                leaf_ends=tree.leaf_ends,
                levels=tuple(eff_tree_levels),
            )

        hat_vert_coords: list[np.ndarray] = []
        hat_box_vids: list[np.ndarray] = []
        hat_e_mats: list[sps.csr_matrix] = []
        hat_e_mats_t: list[sps.csr_matrix] = []
        hat_prolong_v: list[sps.csr_matrix | None] = []
        hat_restrict_v: list[sps.csr_matrix | None] = []
        hat_p_fine_0: sps.csr_matrix | None = None
        hat_r_0_fine: sps.csr_matrix | None = None
        if use_hat:
            if do_sheet_split:
                (
                    hat_vert_coords,
                    hat_box_vids,
                    hat_e_mats,
                    hat_e_mats_t,
                    hat_prolong_v,
                    hat_restrict_v,
                    hat_vid0_map,
                ) = _build_sheet_split_trilinear_hat_topology(
                    tree,
                    n_eff_levels,
                    level_sheets=all_level_sheets[:n_eff_levels],
                    child_to_parent_sheet=child_to_parent_sheet[
                        : max(n_eff_levels - 1, 0)
                    ],
                    r_pad_list=r_pad_list[:n_eff_levels],
                    sheet_mode=sheet_mode,
                    pts_p=pts_p,
                    nrms_p=nrms_p,
                    has_mesh_adj=has_mesh_adj,
                    entity_neighbors=entity_neighbors,
                    entity_normals=entity_normals,
                    has_comp_ids=has_comp_ids,
                    crease_cos=config.sheet_crease_cos,
                    normal_threshold=config.sheet_normal_threshold,
                )
                # Build sparse P_fine_0 (N_fine x n_verts_0) strictly per sheet
                pf_rows_s: list[np.ndarray] = []
                pf_cols_s: list[np.ndarray] = []
                pf_vals_s: list[np.ndarray] = []
                sheets_0 = all_level_sheets[0]
                for b in range(n_leaves):
                    s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
                    n_loc = s1 - s0
                    if n_loc <= 0:
                        continue
                    qb = leaf_q_list[b]
                    k_b = len(sheets_0[b])
                    for s_i in range(k_b):
                        c0_s = s_i * n_corners
                        sub_q = qb[:, c0_s : c0_s + n_corners]
                        nz_rows = np.nonzero(np.any(sub_q != 0.0, axis=1))[0]
                        if nz_rows.size == 0:
                            continue
                        vids_s = np.array(
                            [
                                hat_vid0_map[(b, s_i, c_i)]
                                for c_i in range(n_corners)
                            ],
                            dtype=np.int32,
                        )
                        rr_b = np.repeat(
                            (s0 + nz_rows).astype(np.int32), n_corners
                        )
                        cc_b = np.tile(vids_s, int(nz_rows.size))
                        pf_rows_s.append(rr_b)
                        pf_cols_s.append(cc_b)
                        pf_vals_s.append(sub_q[nz_rows].ravel())
                hat_p_fine_0 = sps.csr_matrix(
                    (
                        np.concatenate(pf_vals_s),
                        (np.concatenate(pf_rows_s), np.concatenate(pf_cols_s)),
                    ),
                    shape=(int(pts.shape[0]), int(hat_vert_coords[0].shape[0])),
                )
                hat_r_0_fine = hat_p_fine_0.T.tocsr()
            else:
                (
                    hat_vert_coords,
                    hat_box_vids,
                    hat_e_mats,
                    hat_e_mats_t,
                    hat_prolong_v,
                    hat_restrict_v,
                ) = _build_trilinear_hat_topology(tree, n_eff_levels)
                # Build sparse P_fine_0 (N_fine x n_verts_0) in leaf-permuted order
                pf_rows: list[np.ndarray] = []
                pf_cols: list[np.ndarray] = []
                pf_vals: list[np.ndarray] = []
                b_vids0 = hat_box_vids[0]
                for b in range(n_leaves):
                    s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
                    n_loc = s1 - s0
                    if n_loc <= 0:
                        continue
                    qb = leaf_q_list[b]
                    rr_b = np.repeat(np.arange(s0, s1, dtype=np.int32), n_corners)
                    cc_b = np.tile(b_vids0[b].astype(np.int32), n_loc)
                    pf_rows.append(rr_b)
                    pf_cols.append(cc_b)
                    pf_vals.append(qb.ravel())
                hat_p_fine_0 = sps.csr_matrix(
                    (
                        np.concatenate(pf_vals),
                        (np.concatenate(pf_rows), np.concatenate(pf_cols)),
                    ),
                    shape=(int(pts.shape[0]), int(hat_vert_coords[0].shape[0])),
                )
                hat_r_0_fine = hat_p_fine_0.T.tocsr()

        basis_ms = (time.perf_counter() - t_basis0) * 1e3

        # ------------------------------------------------------------------
        # Stage 2: Exact Galerkin projection of Level-0 near blocks + D_box_0
        # ------------------------------------------------------------------
        t_near0 = time.perf_counter()
        list1_blocks_0, leaf_d0_blocks, leaf_l1_fine, compiled_c_used = (
            leaf_near_builder(
                tree, leaf_q_list, sqrt_w_p, inv_sqrt_w_p, r_pad_list[0], dt
            )
        )
        if sym_enforce:
            list1_blocks_0 = _symmetrize_box_pair_blocks(
                tree.levels[0].list1_tgt,
                tree.levels[0].list1_src,
                list1_blocks_0,
                in_place=True,
                use_compiled_c=config.use_compiled_c,
                n_threads=config.n_threads,
            )
            leaf_d0_blocks = [0.5 * (blk + blk.T) for blk in leaf_d0_blocks]
            if leaf_l1_fine is not None:
                sym_fine: dict[tuple[int, int], np.ndarray] = {}
                for (bt, bs), blk in leaf_l1_fine.items():
                    if bt == bs:
                        sym_fine[(bt, bs)] = 0.5 * (blk + blk.T)
                    elif (bs, bt) in leaf_l1_fine:
                        if bt < bs:
                            avg = 0.5 * (blk + leaf_l1_fine[(bs, bt)].T)
                            sym_fine[(bt, bs)] = avg
                            sym_fine[(bs, bt)] = avg.T
                    else:
                        sym_fine[(bt, bs)] = blk
                leaf_l1_fine = sym_fine

        # Optional S_{BB}-energy-orthonormalization of leaf box bases via Cholesky:
        # Q_B^{(E)} = Q_B^{(L2)} L_B^{-T} so (Q_B^{(E)})^T S_{BB} Q_B^{(E)} = I
        if use_energy_ortho:
            lev0_t_e = tree.levels[0]
            l_leaf_list: list[np.ndarray] = []
            c_leaf_list: list[np.ndarray] = []
            diag_idx_0: dict[int, int] = {}
            for kp_d in range(lev0_t_e.n_list1_pairs):
                bt_d = int(lev0_t_e.list1_tgt[kp_d])
                bs_d = int(lev0_t_e.list1_src[kp_d])
                if bt_d == bs_d:
                    diag_idx_0[bt_d] = kp_d
            for b in range(n_leaves):
                rb = int(ranks_list[0][b])
                if rb <= 0:
                    l_leaf_list.append(np.zeros((0, 0), dtype=np.float64))
                    c_leaf_list.append(np.zeros((0, 0), dtype=np.float64))
                    continue
                g_b = list1_blocks_0[diag_idx_0[b], :rb, :rb]
                l_b = _safe_spd_cholesky_factor(g_b)
                c_b = sla.solve_triangular(
                    l_b, np.eye(rb, dtype=np.float64), lower=True, check_finite=False
                )
                l_leaf_list.append(l_b)
                c_leaf_list.append(c_b)
                leaf_q_list[b] = np.ascontiguousarray(
                    leaf_q_list[b] @ c_b.T, dtype=np.float64
                )
                sb = int(skel_counts_list[0][b])
                if is_vec:
                    assert (
                        vec_mono_levels is not None
                        and vec_mono_src_levels is not None
                    )
                    for ci in range(n_comp):
                        vec_mono_levels[0][b, ci, :rb, :sb] = (
                            c_b @ vec_mono_levels[0][b, ci, :rb, :sb]
                        )
                        vec_mono_src_levels[0][b, ci, :rb, :sb] = (
                            c_b @ vec_mono_src_levels[0][b, ci, :rb, :sb]
                        )
                else:
                    mono_levels[0][b, :rb, :sb] = (
                        c_b @ mono_levels[0][b, :rb, :sb]
                    )
                    mono_src_levels[0][b, :rb, :sb] = (
                        c_b @ mono_src_levels[0][b, :rb, :sb]
                    )
                    for a in range(dim):
                        dip_levels[0][b, a, :rb, :sb] = (
                            c_b @ dip_levels[0][b, a, :rb, :sb]
                        )
                        if curl_levels is not None:
                            curl_levels[0][b, a, :rb, :sb] = (
                                c_b @ curl_levels[0][b, a, :rb, :sb]
                            )
                if r1_levels is not None:
                    r1_levels[0][b, :, :rb] = r1_levels[0][b, :, :rb] @ c_b.T
            for kp_d in range(lev0_t_e.n_list1_pairs):
                bt_d = int(lev0_t_e.list1_tgt[kp_d])
                bs_d = int(lev0_t_e.list1_src[kp_d])
                rt_d = int(ranks_list[0][bt_d])
                rs_d = int(ranks_list[0][bs_d])
                if rt_d > 0 and rs_d > 0:
                    blk_e = (
                        c_leaf_list[bt_d]
                        @ list1_blocks_0[kp_d, :rt_d, :rs_d]
                        @ c_leaf_list[bs_d].T
                    )
                    if bt_d == bs_d:
                        blk_e = 0.5 * (blk_e + blk_e.T)
                    list1_blocks_0[kp_d, :rt_d, :rs_d] = blk_e
            if sym_enforce:
                list1_blocks_0 = _symmetrize_box_pair_blocks(
                    lev0_t_e.list1_tgt,
                    lev0_t_e.list1_src,
                    list1_blocks_0,
                    in_place=True,
                    use_compiled_c=config.use_compiled_c,
                    n_threads=config.n_threads,
                )
            if n_eff_levels > 1 and transfer_levels[1] is not None:
                t1 = transfer_levels[1].copy()
                p_of_0 = tree.levels[0].parent_of
                assert p_of_0 is not None
                for c in range(n_leaves):
                    rc = int(ranks_list[0][c])
                    rp = int(ranks_list[1][int(p_of_0[c])])
                    if rc > 0 and rp > 0:
                        t1[c, :rp, :rc] = t1[c, :rp, :rc] @ l_leaf_list[c]
                transfer_levels[1] = t1
        near_ms = (time.perf_counter() - t_near0) * 1e3

        # ------------------------------------------------------------------
        # Stage 3: List-2 M2L blocks + upward exact Galerkin near assembly
        # ------------------------------------------------------------------
        t_l2_0 = time.perf_counter()
        list1_blocks_levels: list[np.ndarray] = [list1_blocks_0]
        list2_blocks_levels: list[np.ndarray] = []

        a_tilde_perm: np.ndarray | None = None
        if (
            exact_galerkin_matrix is not None
            and config.list2_mode == "exact_galerkin"
        ):
            a_p = exact_galerkin_matrix[np.ix_(tree.perm, tree.perm)].astype(
                dt, copy=False
            )
            if config.use_weight_scaling:
                a_tilde_perm = (sqrt_w_p[:, None] * a_p) * inv_sqrt_w_p[None, :]
            else:
                a_tilde_perm = a_p
            if sym_enforce:
                a_tilde_perm = 0.5 * (a_tilde_perm + a_tilde_perm.T)

        fine_to_lev_q: list[list[np.ndarray]] | None = None
        if a_tilde_perm is not None:
            fine_to_lev_q = [leaf_q_list]
            box_node_idx: list[list[np.ndarray]] = [
                [
                    np.arange(int(tree.leaf_starts[b]), int(tree.leaf_ends[b]))
                    for b in range(n_leaves)
                ]
            ]

        for lev in range(n_eff_levels):
            t_lev = tree.levels[lev]
            if lev > 0:
                c_lev = tree.levels[lev - 1]
                p_of = c_lev.parent_of
                assert p_of is not None
                t_mat = transfer_levels[lev]
                assert t_mat is not None
                r_p = r_pad_list[lev]

                pair_to_idx: dict[tuple[int, int], int] = {
                    (int(ti), int(si)): idx
                    for idx, (ti, si) in enumerate(
                        zip(t_lev.list1_tgt, t_lev.list1_src, strict=True)
                    )
                }
                p_l1 = np.zeros((t_lev.n_list1_pairs, r_p, r_p), dtype=dt)
                lib_c_up = (
                    _get_mg_compiled_lib()
                    if (config.use_compiled_c and not is_complex)
                    else None
                )
                n_p_boxes = int(t_lev.n_boxes)
                p_pair_keys = (
                    t_lev.list1_tgt.astype(np.int64) * n_p_boxes
                    + t_lev.list1_src.astype(np.int64)
                )
                p_pair_ord = np.argsort(p_pair_keys)
                p_pair_sorted = p_pair_keys[p_pair_ord]

                for c_tgts, c_srcs, c_blks in (
                    (c_lev.list1_tgt, c_lev.list1_src, list1_blocks_levels[lev - 1]),
                    (c_lev.list2_tgt, c_lev.list2_src, list2_blocks_levels[lev - 1]),
                ):
                    if c_tgts.size == 0:
                        continue
                    pt = p_of[c_tgts]
                    ps = p_of[c_srcs]
                    c_pkeys = pt.astype(np.int64) * n_p_boxes + ps.astype(np.int64)
                    pidx_arr = p_pair_ord[np.searchsorted(p_pair_sorted, c_pkeys)]
                    if lib_c_up is not None:
                        ord_g = np.argsort(pidx_arr, kind="mergesort")
                        pidx_s = pidx_arr[ord_g]
                        counts_g = np.bincount(
                            pidx_s, minlength=int(t_lev.n_list1_pairs)
                        )
                        g_ptr = np.zeros(
                            int(t_lev.n_list1_pairs) + 1, dtype=np.int64
                        )
                        np.cumsum(counts_g, out=g_ptr[1:])
                        ct_g = np.ascontiguousarray(c_tgts[ord_g], dtype=np.int64)
                        cs_g = np.ascontiguousarray(c_srcs[ord_g], dtype=np.int64)
                        bk_g = np.ascontiguousarray(ord_g, dtype=np.int64)
                        t_mat_c = np.ascontiguousarray(t_mat, dtype=np.float64)
                        c_blks_c = np.ascontiguousarray(c_blks, dtype=np.float64)
                        lib_c_up.mg_galerkin_upward_l1_f64(
                            int(t_lev.n_list1_pairs),
                            int(r_p),
                            int(r_pad_list[lev - 1]),
                            _mg_as_i64_ptr(g_ptr),
                            _mg_as_i64_ptr(ct_g),
                            _mg_as_i64_ptr(cs_g),
                            _mg_as_i64_ptr(bk_g),
                            _mg_as_f64_ptr(t_mat_c),
                            _mg_as_f64_ptr(c_blks_c),
                            _mg_as_f64_ptr(p_l1),
                            int(config.n_threads),
                        )
                    else:
                        proj = np.matmul(
                            np.matmul(t_mat[c_tgts], c_blks),
                            np.swapaxes(t_mat[c_srcs], -1, -2),
                        )
                        np.add.at(p_l1, pidx_arr, proj)
                if sym_enforce:
                    p_l1 = _symmetrize_box_pair_blocks(
                        t_lev.list1_tgt,
                        t_lev.list1_src,
                        p_l1,
                        in_place=True,
                        use_compiled_c=config.use_compiled_c,
                        n_threads=config.n_threads,
                    )
                if use_energy_ortho:
                    # Energy-orthonormalize parent box bases at level lev via
                    # Cholesky of diagonal block p_l1[(p, p)] so T_p A T_p^T = I
                    n_p_e = t_lev.n_boxes
                    l_p_list: list[np.ndarray] = []
                    c_p_list: list[np.ndarray] = []
                    t_cur = t_mat.copy()
                    c_ptr_e = t_lev.children_ptr
                    c_ids_e = t_lev.children_ids
                    assert c_ptr_e is not None and c_ids_e is not None
                    for p_b in range(n_p_e):
                        rp_b = int(ranks_list[lev][p_b])
                        if rp_b <= 0:
                            l_p_list.append(np.zeros((0, 0), dtype=np.float64))
                            c_p_list.append(np.zeros((0, 0), dtype=np.float64))
                            continue
                        g_p = p_l1[pair_to_idx[(p_b, p_b)], :rp_b, :rp_b]
                        l_p = _safe_spd_cholesky_factor(g_p)
                        c_p = sla.solve_triangular(
                            l_p,
                            np.eye(rp_b, dtype=np.float64),
                            lower=True,
                            check_finite=False,
                        )
                        l_p_list.append(l_p)
                        c_p_list.append(c_p)
                        for idx_ch in range(
                            int(c_ptr_e[p_b]), int(c_ptr_e[p_b + 1])
                        ):
                            cid = int(c_ids_e[idx_ch])
                            rc_id = int(ranks_list[lev - 1][cid])
                            if rc_id > 0:
                                t_cur[cid, :rp_b, :rc_id] = (
                                    c_p @ t_cur[cid, :rp_b, :rc_id]
                                )
                        sp_b = int(skel_counts_list[lev][p_b])
                        if is_vec:
                            assert (
                                vec_mono_levels is not None
                                and vec_mono_src_levels is not None
                            )
                            for ci in range(n_comp):
                                vec_mono_levels[lev][p_b, ci, :rp_b, :sp_b] = (
                                    c_p
                                    @ vec_mono_levels[lev][
                                        p_b, ci, :rp_b, :sp_b
                                    ]
                                )
                                vec_mono_src_levels[lev][
                                    p_b, ci, :rp_b, :sp_b
                                ] = (
                                    c_p
                                    @ vec_mono_src_levels[lev][
                                        p_b, ci, :rp_b, :sp_b
                                    ]
                                )
                        else:
                            mono_levels[lev][p_b, :rp_b, :sp_b] = (
                                c_p @ mono_levels[lev][p_b, :rp_b, :sp_b]
                            )
                            mono_src_levels[lev][p_b, :rp_b, :sp_b] = (
                                c_p @ mono_src_levels[lev][p_b, :rp_b, :sp_b]
                            )
                            for a in range(dim):
                                dip_levels[lev][p_b, a, :rp_b, :sp_b] = (
                                    c_p @ dip_levels[lev][p_b, a, :rp_b, :sp_b]
                                )
                                if curl_levels is not None:
                                    curl_levels[lev][p_b, a, :rp_b, :sp_b] = (
                                        c_p
                                        @ curl_levels[lev][
                                            p_b, a, :rp_b, :sp_b
                                        ]
                                    )
                        if r1_levels is not None:
                            r1_levels[lev][p_b, :, :rp_b] = (
                                r1_levels[lev][p_b, :, :rp_b] @ c_p.T
                            )
                    transfer_levels[lev] = t_cur
                    t_mat = t_cur
                    for kp_e in range(t_lev.n_list1_pairs):
                        bt_e = int(t_lev.list1_tgt[kp_e])
                        bs_e = int(t_lev.list1_src[kp_e])
                        rt_e = int(ranks_list[lev][bt_e])
                        rs_e = int(ranks_list[lev][bs_e])
                        if rt_e > 0 and rs_e > 0:
                            blk_pe = (
                                c_p_list[bt_e]
                                @ p_l1[kp_e, :rt_e, :rs_e]
                                @ c_p_list[bs_e].T
                            )
                            if bt_e == bs_e:
                                blk_pe = 0.5 * (blk_pe + blk_pe.T)
                            p_l1[kp_e, :rt_e, :rs_e] = blk_pe
                    if sym_enforce:
                        p_l1 = _symmetrize_box_pair_blocks(
                            t_lev.list1_tgt,
                            t_lev.list1_src,
                            p_l1,
                            in_place=True,
                            use_compiled_c=config.use_compiled_c,
                            n_threads=config.n_threads,
                        )
                    t_nxt_raw = (
                        transfer_levels[lev + 1]
                        if lev + 1 < n_eff_levels
                        else None
                    )
                    if t_nxt_raw is not None:
                        t_nxt = t_nxt_raw.copy()
                        p_of_cur = t_lev.parent_of
                        assert p_of_cur is not None
                        for p_b in range(n_p_e):
                            rp_b = int(ranks_list[lev][p_b])
                            r_gp = int(ranks_list[lev + 1][int(p_of_cur[p_b])])
                            if rp_b > 0 and r_gp > 0:
                                t_nxt[p_b, :r_gp, :rp_b] = (
                                    t_nxt[p_b, :r_gp, :rp_b] @ l_p_list[p_b]
                                )
                        transfer_levels[lev + 1] = t_nxt
                list1_blocks_levels.append(p_l1)

                if fine_to_lev_q is not None:
                    prev_q = fine_to_lev_q[lev - 1]
                    prev_idx = box_node_idx[lev - 1]
                    c_ptr = t_lev.children_ptr
                    c_ids = t_lev.children_ids
                    assert c_ptr is not None and c_ids is not None
                    cur_q_list: list[np.ndarray] = []
                    cur_idx_list: list[np.ndarray] = []
                    for p in range(t_lev.n_boxes):
                        kids = c_ids[int(c_ptr[p]) : int(c_ptr[p + 1])]
                        rp = int(ranks_list[lev][p])
                        idx_cat = np.concatenate([prev_idx[int(c)] for c in kids])
                        q_pieces = [
                            prev_q[int(c)]
                            @ t_mat[
                                int(c), :rp, : int(ranks_list[lev - 1][int(c)])
                            ].T
                            for c in kids
                        ]
                        cur_idx_list.append(idx_cat)
                        cur_q_list.append(np.vstack(q_pieces))
                    fine_to_lev_q.append(cur_q_list)
                    box_node_idx.append(cur_idx_list)

            # Build List-2 blocks at this level
            if a_tilde_perm is not None and fine_to_lev_q is not None:
                r_cur = r_pad_list[lev]
                l2_blks = np.zeros((t_lev.n_list2_pairs, r_cur, r_cur), dtype=dt)
                cur_q = fine_to_lev_q[lev]
                cur_idx = box_node_idx[lev]
                for k_p in range(t_lev.n_list2_pairs):
                    bt = int(t_lev.list2_tgt[k_p])
                    bs = int(t_lev.list2_src[k_p])
                    qt = cur_q[bt]
                    qs = cur_q[bs]
                    rt = qt.shape[1]
                    rs = qs.shape[1]
                    sub = a_tilde_perm[np.ix_(cur_idx[bt], cur_idx[bs])]
                    l2_blks[k_p, :rt, :rs] = qt.T @ sub @ qs
                if sym_enforce:
                    l2_blks = _symmetrize_box_pair_blocks(
                        t_lev.list2_tgt,
                        t_lev.list2_src,
                        l2_blks,
                        in_place=True,
                        use_compiled_c=config.use_compiled_c,
                        n_threads=config.n_threads,
                    )
                list2_blocks_levels.append(l2_blks)
            elif is_vec:
                l2_blks = _eval_vec_list2_blocks_batched(
                    skel_coords_levels[lev],
                    mono_levels[lev],
                    mono_src_levels[lev],
                    dip_levels[lev],
                    t_lev.list2_tgt,
                    t_lev.list2_src,
                    spec,
                    float(complex(beta).real),
                    float(complex(gamma).real),
                    vec_mono_tgt=(
                        None
                        if vec_mono_levels is None
                        else vec_mono_levels[lev]
                    ),
                    vec_mono_src=(
                        None
                        if vec_mono_src_levels is None
                        else vec_mono_src_levels[lev]
                    ),
                    rank1_vec_levels=(
                        None if r1_levels is None else r1_levels[lev]
                    ),
                    rank1_alpha=rank1_stab_alpha,
                    use_compiled_c=config.use_compiled_c,
                    n_threads=config.n_threads,
                )
                if sym_enforce:
                    l2_blks = _symmetrize_box_pair_blocks(
                        t_lev.list2_tgt,
                        t_lev.list2_src,
                        l2_blks,
                        in_place=True,
                        use_compiled_c=config.use_compiled_c,
                        n_threads=config.n_threads,
                    )
                list2_blocks_levels.append(l2_blks)
            else:
                l2_blks = _eval_list2_blocks_batched(
                    skel_coords_levels[lev],
                    mono_levels[lev],
                    mono_src_levels[lev],
                    dip_levels[lev],
                    t_lev.list2_tgt,
                    t_lev.list2_src,
                    spec,
                    complex(beta),
                    complex(gamma),
                    dt,
                    hypersingular_curl_m=(
                        None if curl_levels is None else curl_levels[lev]
                    ),
                    rank1_vec_levels=(
                        None if r1_levels is None else r1_levels[lev]
                    ),
                    rank1_alpha=rank1_stab_alpha,
                    use_compiled_c=config.use_compiled_c,
                    n_threads=config.n_threads,
                )
                if sym_enforce:
                    l2_blks = _symmetrize_box_pair_blocks(
                        t_lev.list2_tgt,
                        t_lev.list2_src,
                        l2_blks,
                        in_place=True,
                        use_compiled_c=config.use_compiled_c,
                        n_threads=config.n_threads,
                    )
                list2_blocks_levels.append(l2_blks)

        list2_ms = (time.perf_counter() - t_l2_0) * 1e3

        # ------------------------------------------------------------------
        # Stage 4: Local smoothers (Jacobi / Schwarz / List-1 Strong / SGS / Hat)
        # ------------------------------------------------------------------
        t_sm0 = time.perf_counter()
        schwarz_mode = config.resolved_schwarz_variant
        want_schwarz = (not use_hat) and config.smoother == "overlapping_schwarz"
        want_strong_l1 = (
            (not use_hat) and config.smoother == "list1_strong_coupling"
        )
        want_sgs = config.smoother == "sym_gauss_seidel"
        strong_tol = float(config.strong_coupling_tol)
        strong_norm = config.strong_coupling_norm

        if use_hat and config.smoother in ("damped_jacobi", "sym_gauss_seidel"):
            leaf_d0_inv: list[np.ndarray] = []
        else:
            leaf_d0_inv = _batch_invert_blocks(
                leaf_d0_blocks,
                symmetrize=sym_enforce,
                use_compiled_c=config.use_compiled_c,
                n_threads=config.n_threads,
            )
        leaf_diag_scalar_inv = np.ones(n_fine_dofs_tot, dtype=dt)
        for b, blk in enumerate(leaf_d0_blocks):
            ds0, ds1 = int(dof_leaf_starts[b]), int(dof_leaf_ends[b])
            if blk.shape[0] == (ds1 - ds0):
                diag_b = np.diag(blk)
                safe_d = np.where(np.abs(diag_b) > 1e-14, diag_b, 1.0)
                leaf_diag_scalar_inv[ds0:ds1] = 1.0 / safe_d

        # Leaf-level GS lower/upper lists (if fine List-1 blocks available)
        leaf_gs_lower_list: list[tuple[tuple[int, np.ndarray], ...]] = []
        leaf_gs_upper_list: list[tuple[tuple[int, np.ndarray], ...]] = []
        if want_sgs and (not use_hat) and leaf_l1_fine is not None:
            l_lo: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(n_leaves)]
            l_hi: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(n_leaves)]
            for (bt, bs), blk in leaf_l1_fine.items():
                if bs < bt:
                    l_lo[bt].append((bs, blk))
                elif bs > bt:
                    l_hi[bt].append((bs, blk))
            leaf_gs_lower_list = [tuple(row) for row in l_lo]
            leaf_gs_upper_list = [tuple(row) for row in l_hi]

        # Leaf overlapping 1-ring Schwarz OR selective List-1 strong-coupling patches
        leaf_schwarz_patches: list[np.ndarray] = []
        leaf_schwarz_invs: list[np.ndarray] = []
        leaf_schwarz_ov_scale: np.ndarray | None = None
        leaf_coupled_mask: np.ndarray | None = None
        leaf_coupled_frac: float = 0.0

        def _assemble_leaf_patch_matrix(
            cands: list[int],
            center_b: int,
        ) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
            """Assemble dense fine patch matrix over leaf box list ``cands``."""
            idx_parts: list[np.ndarray] = []
            box_slices: list[tuple[int, int, int]] = []
            p_off = 0
            own_slice = (0, 0)
            for nb in cands:
                ds0_n, ds1_n = int(dof_leaf_starts[nb]), int(dof_leaf_ends[nb])
                n_n = ds1_n - ds0_n
                idx_parts.append(np.arange(ds0_n, ds1_n, dtype=np.int64))
                box_slices.append((nb, p_off, p_off + n_n))
                if nb == center_b:
                    own_slice = (p_off, p_off + n_n)
                p_off += n_n
            p_idx = np.concatenate(idx_parts)
            a_patch = np.zeros((p_off, p_off), dtype=dt)
            assert leaf_l1_fine is not None
            for bt_n, r0_n, r1_n in box_slices:
                s0_t = int(tree.leaf_starts[bt_n])
                s1_t = int(tree.leaf_ends[bt_n])
                ds0_t = int(dof_leaf_starts[bt_n])
                ds1_t = int(dof_leaf_ends[bt_n])
                for bs_n, c0_n, c1_n in box_slices:
                    blk_pair = leaf_l1_fine.get((bt_n, bs_n))
                    if blk_pair is not None:
                        a_patch[r0_n:r1_n, c0_n:c1_n] = blk_pair
                    elif bt_n == bs_n:
                        a_patch[r0_n:r1_n, c0_n:c1_n] = leaf_d0_blocks[bt_n]
                    elif a_tilde_perm is not None:
                        ds0_s = int(dof_leaf_starts[bs_n])
                        ds1_s = int(dof_leaf_ends[bs_n])
                        a_patch[r0_n:r1_n, c0_n:c1_n] = a_tilde_perm[
                            ds0_t:ds1_t, ds0_s:ds1_s
                        ]
                    elif leaf_far_pair_eval is not None:
                        a_patch[r0_n:r1_n, c0_n:c1_n] = leaf_far_pair_eval(
                            bt_n, bs_n
                        )
                    elif is_vec:
                        s0_s = int(tree.leaf_starts[bs_n])
                        s1_s = int(tree.leaf_ends[bs_n])
                        ds0_s = int(dof_leaf_starts[bs_n])
                        ds1_s = int(dof_leaf_ends[bs_n])
                        nt_p = s1_t - s0_t
                        ns_p = s1_s - s0_s
                        sub_t = np.zeros((nt_p, ns_p, 3, 3), dtype=np.float64)
                        if abs(gamma) > 0.0:
                            sub_t += float(complex(gamma).real) * (
                                eval_multigrid_vec_sl_kernel(
                                    pts_p[s0_t:s1_t], pts_p[s0_s:s1_s], spec
                                )
                                * wts_p[None, s0_s:s1_s, None, None]
                            )
                        if abs(beta) > 0.0 and nrms_p is not None:
                            sub_t += float(complex(beta).real) * (
                                eval_multigrid_vec_dl_kernel(
                                    pts_p[s0_t:s1_t],
                                    pts_p[s0_s:s1_s],
                                    nrms_p[s0_s:s1_s],
                                    spec,
                                )
                                * wts_p[None, s0_s:s1_s, None, None]
                            )
                        sub_b = sub_t.transpose(0, 2, 1, 3).reshape(
                            3 * nt_p, 3 * ns_p
                        )
                        if config.use_weight_scaling:
                            sw_t_v = np.repeat(sqrt_w_p[s0_t:s1_t], 3)
                            isw_s_v = np.repeat(inv_sqrt_w_p[s0_s:s1_s], 3)
                            sub_b = sw_t_v[:, None] * sub_b * isw_s_v[None, :]
                        if (
                            r1_vecs_p is not None
                            and abs(rank1_stab_alpha) > 0.0
                        ):
                            vt_f = r1_vecs_p[:, ds0_t:ds1_t]
                            vs_f = r1_vecs_p[:, ds0_s:ds1_s]
                            if config.use_weight_scaling:
                                vt_f = vt_f * dof_sqrt_w_p[None, ds0_t:ds1_t]
                                vs_f = vs_f * dof_sqrt_w_p[None, ds0_s:ds1_s]
                            sub_b += rank1_stab_alpha * (vt_f.T @ vs_f)
                        a_patch[r0_n:r1_n, c0_n:c1_n] = sub_b
                    else:
                        s0_s = int(tree.leaf_starts[bs_n])
                        s1_s = int(tree.leaf_ends[bs_n])
                        sub_b = np.zeros((s1_t - s0_t, s1_s - s0_s), dtype=dt)
                        if abs(gamma) > 0.0:
                            g_mat = eval_multigrid_sl_kernel(
                                pts_p[s0_t:s1_t], pts_p[s0_s:s1_s], spec
                            )
                            g_val: Any = (
                                gamma
                                if is_complex
                                else float(complex(gamma).real)
                            )
                            sub_b += g_val * (g_mat * wts_p[None, s0_s:s1_s])
                        if abs(beta) > 0.0 and nrms_p is not None:
                            d_mat = eval_multigrid_dl_kernel(
                                pts_p[s0_t:s1_t],
                                pts_p[s0_s:s1_s],
                                nrms_p[s0_s:s1_s],
                                spec,
                            )
                            b_val: Any = (
                                beta
                                if is_complex
                                else float(complex(beta).real)
                            )
                            sub_b += b_val * (d_mat * wts_p[None, s0_s:s1_s])
                        if config.use_weight_scaling:
                            sub_b = (
                                sqrt_w_p[s0_t:s1_t, None]
                                * sub_b
                                * inv_sqrt_w_p[None, s0_s:s1_s]
                            )
                        if (
                            r1_vecs_p is not None
                            and abs(rank1_stab_alpha) > 0.0
                        ):
                            vt_f = r1_vecs_p[:, s0_t:s1_t]
                            vs_f = r1_vecs_p[:, s0_s:s1_s]
                            if config.use_weight_scaling:
                                vt_f = vt_f * sqrt_w_p[None, s0_t:s1_t]
                                vs_f = vs_f * sqrt_w_p[None, s0_s:s1_s]
                            sub_b += rank1_stab_alpha * (vt_f.T @ vs_f)
                        a_patch[r0_n:r1_n, c0_n:c1_n] = sub_b
            return p_idx, a_patch, own_slice

        if want_strong_l1 and leaf_l1_fine is not None:
            lev0_t = tree.levels[0]
            # Purely algebraic FMM List-1 strong-coupling scan:
            # ||A_{BB'}|| / ||A_{BB}|| > strong_coupling_tol
            n_l1_0 = lev0_t.n_list1_pairs
            pair_norms = np.zeros(n_l1_0, dtype=np.float64)
            lib_c_n = (
                _get_mg_compiled_lib()
                if (config.use_compiled_c and not is_complex)
                else None
            )
            if lib_c_n is not None and n_l1_0 > 0:
                nrows_a = np.empty(n_l1_0, dtype=np.int64)
                ncols_a = np.empty(n_l1_0, dtype=np.int64)
                offs_a = np.zeros(n_l1_0, dtype=np.int64)
                blks_flat_l: list[np.ndarray] = []
                cur_o = 0
                for kp_n in range(n_l1_0):
                    bt_n = int(lev0_t.list1_tgt[kp_n])
                    bs_n = int(lev0_t.list1_src[kp_n])
                    blk_n = np.ascontiguousarray(
                        leaf_l1_fine[(bt_n, bs_n)], dtype=np.float64
                    )
                    nrows_a[kp_n] = blk_n.shape[0]
                    ncols_a[kp_n] = blk_n.shape[1]
                    offs_a[kp_n] = cur_o
                    blks_flat_l.append(blk_n.ravel())
                    cur_o += int(blk_n.size)
                data_flat = (
                    np.concatenate(blks_flat_l)
                    if blks_flat_l
                    else np.zeros(1, dtype=np.float64)
                )
                lib_c_n.mg_compute_block_norms_f64(
                    int(n_l1_0),
                    _mg_as_i64_ptr(nrows_a),
                    _mg_as_i64_ptr(ncols_a),
                    _mg_as_i64_ptr(offs_a),
                    _mg_as_f64_ptr(data_flat),
                    0 if strong_norm == "frobenius" else 1,
                    _mg_as_f64_ptr(pair_norms),
                    int(config.n_threads),
                )
            else:
                for kp_n in range(n_l1_0):
                    bt_n = int(lev0_t.list1_tgt[kp_n])
                    bs_n = int(lev0_t.list1_src[kp_n])
                    pair_norms[kp_n] = _compute_block_norm(
                        leaf_l1_fine[(bt_n, bs_n)], strong_norm
                    )

            diag_norms_f = np.zeros(n_leaves, dtype=np.float64)
            for kp_n in range(n_l1_0):
                bt_n = int(lev0_t.list1_tgt[kp_n])
                bs_n = int(lev0_t.list1_src[kp_n])
                if bt_n == bs_n:
                    diag_norms_f[bt_n] = pair_norms[kp_n]

            strong_neigh_f: list[list[tuple[float, int]]] = [
                [] for _ in range(n_leaves)
            ]
            pair_nrm_map_f: dict[tuple[int, int], float] = {
                (int(lev0_t.list1_tgt[k]), int(lev0_t.list1_src[k])): float(
                    pair_norms[k]
                )
                for k in range(n_l1_0)
            }
            for kp_n in range(n_l1_0):
                bt_n = int(lev0_t.list1_tgt[kp_n])
                bs_n = int(lev0_t.list1_src[kp_n])
                if bt_n == bs_n:
                    continue
                r_fwd = pair_norms[kp_n] / max(diag_norms_f[bt_n], 1e-30)
                r_rev = pair_nrm_map_f.get((bs_n, bt_n), 0.0) / max(
                    diag_norms_f[bs_n], 1e-30
                )
                ratio = max(r_fwd, r_rev)
                if ratio > strong_tol:
                    strong_neigh_f[bt_n].append((ratio, bs_n))

            leaf_coupled_mask = np.zeros(n_leaves, dtype=bool)
            ov_counts_f = np.zeros(n_fine_dofs_tot, dtype=np.float64)
            cap_f = int(config.leaf_schwarz_max_dofs) * n_comp
            chosen_per_b: list[list[int] | None] = [None] * n_leaves
            for b in range(n_leaves):
                ds0, ds1 = int(dof_leaf_starts[b]), int(dof_leaf_ends[b])
                sn = strong_neigh_f[b]
                if not sn:
                    continue
                leaf_coupled_mask[b] = True
                sn.sort(key=lambda item: (-item[0], item[1]))
                chosen = [b]
                cur_sz = ds1 - ds0
                for _, nb in sn:
                    nsz = int(dof_leaf_ends[nb] - dof_leaf_starts[nb])
                    if cur_sz + nsz <= cap_f or len(chosen) == 1:
                        chosen.append(nb)
                        cur_sz += nsz
                chosen_per_b[b] = chosen

            # Batch-evaluate missing off-List-1 3D vector leaf pairs in C99
            if (
                is_vec
                and config.use_compiled_c
                and not is_complex
                and a_tilde_perm is None
                and leaf_far_pair_eval is None
                and nrms_p is not None
            ):
                missing_pairs_set: set[tuple[int, int]] = set()
                for chosen in chosen_per_b:
                    if chosen is None:
                        continue
                    for bt_n in chosen:
                        for bs_n in chosen:
                            if bt_n != bs_n and (bt_n, bs_n) not in leaf_l1_fine:
                                missing_pairs_set.add((bt_n, bs_n))
                lib_c_vp = _get_mg_compiled_lib() if missing_pairs_set else None
                if lib_c_vp is not None and missing_pairs_set:
                    mp_list = sorted(missing_pairs_set)
                    n_mp = len(mp_list)
                    mp_t = np.array([p[0] for p in mp_list], dtype=np.int64)
                    mp_s = np.array([p[1] for p in mp_list], dtype=np.int64)
                    lf_ns3 = 3 * (tree.leaf_ends - tree.leaf_starts)
                    mp_sz = lf_ns3[mp_t] * lf_ns3[mp_s]
                    mp_offs = np.zeros(n_mp, dtype=np.int64)
                    if n_mp > 1:
                        np.cumsum(mp_sz[:-1], out=mp_offs[1:])
                    mp_flat = np.empty(max(1, int(np.sum(mp_sz))), dtype=np.float64)
                    pts_p_c = np.ascontiguousarray(pts_p, dtype=np.float64)
                    nrms_p_c = np.ascontiguousarray(nrms_p, dtype=np.float64)
                    wts_p_c = np.ascontiguousarray(wts_p, dtype=np.float64)
                    sw_p_c = np.ascontiguousarray(sqrt_w_p, dtype=np.float64)
                    isw_p_c = np.ascontiguousarray(inv_sqrt_w_p, dtype=np.float64)
                    r1_p_c = (
                        np.ascontiguousarray(r1_vecs_p, dtype=np.float64)
                        if (r1_vecs_p is not None and abs(rank1_stab_alpha) > 0.0)
                        else None
                    )
                    vec_fam = 0 if spec.family == "stokes" else 1
                    mu_v = (
                        float(spec.viscosity)
                        if spec.family == "stokes"
                        else float(spec.shear_modulus)
                    )
                    lib_c_vp.mg_eval_vec_leaf_pairs_f64(
                        int(vec_fam),
                        float(mu_v),
                        float(spec.poisson_ratio),
                        float(complex(beta).real),
                        float(complex(gamma).real),
                        1 if config.use_weight_scaling else 0,
                        int(r1_n_comp) if r1_p_c is not None else 0,
                        float(rank1_stab_alpha),
                        int(n_mp),
                        _mg_as_i64_ptr(mp_t),
                        _mg_as_i64_ptr(mp_s),
                        _mg_as_i64_ptr(tree.leaf_starts),
                        _mg_as_i64_ptr(tree.leaf_ends),
                        _mg_as_f64_ptr(pts_p_c),
                        _mg_as_f64_ptr(nrms_p_c),
                        _mg_as_f64_ptr(wts_p_c),
                        _mg_as_f64_ptr(sw_p_c),
                        _mg_as_f64_ptr(isw_p_c),
                        _mg_as_f64_ptr(r1_p_c),
                        int(n_fine_dofs_tot),
                        _mg_as_i64_ptr(mp_offs),
                        _mg_as_f64_ptr(mp_flat),
                        int(config.n_threads),
                    )
                    for idx_mp, (bt_n, bs_n) in enumerate(mp_list):
                        o0 = int(mp_offs[idx_mp])
                        nt3 = int(lf_ns3[bt_n])
                        ns3 = int(lf_ns3[bs_n])
                        leaf_l1_fine[(bt_n, bs_n)] = mp_flat[
                            o0 : o0 + nt3 * ns3
                        ].reshape(nt3, ns3)

            ras_b_ids: list[int] = []
            ras_mats: list[np.ndarray] = []
            ras_owns: list[tuple[int, int]] = []
            for b in range(n_leaves):
                ds0, ds1 = int(dof_leaf_starts[b]), int(dof_leaf_ends[b])
                chosen = chosen_per_b[b]
                if chosen is None:
                    # Smooth box: ZERO patch assembly, reuse single-box A_{BB}^{-1}!
                    leaf_schwarz_patches.append(np.empty(0, dtype=np.int64))
                    leaf_schwarz_invs.append(np.empty((0, 0), dtype=dt))
                    if schwarz_mode == "as":
                        ov_counts_f[ds0:ds1] += 1.0
                    continue
                p_idx, a_patch, own_slice = _assemble_leaf_patch_matrix(
                    chosen, b
                )
                leaf_schwarz_patches.append(p_idx)
                if schwarz_mode == "as":
                    inv_p = (
                        _safe_invert_spd_block(a_patch)
                        if not is_complex
                        else _safe_invert_small_block(a_patch, symmetrize=False)
                    )
                    leaf_schwarz_invs.append(inv_p)
                    ov_counts_f[p_idx] += 1.0
                else:
                    leaf_schwarz_invs.append(np.empty((0, 0), dtype=dt))
                    ras_b_ids.append(b)
                    ras_mats.append(a_patch)
                    ras_owns.append(own_slice)
            if ras_mats:
                ras_sols = _batch_ras_own_rows(
                    ras_mats,
                    ras_owns,
                    use_compiled_c=config.use_compiled_c,
                    n_threads=config.n_threads,
                )
                for b_id, sol_r in zip(ras_b_ids, ras_sols, strict=True):
                    leaf_schwarz_invs[b_id] = sol_r
            if schwarz_mode == "as":
                leaf_schwarz_ov_scale = 1.0 / np.sqrt(np.maximum(ov_counts_f, 1.0))
            leaf_coupled_frac = (
                float(np.mean(leaf_coupled_mask)) if n_leaves > 0 else 0.0
            )

        elif want_schwarz and leaf_l1_fine is not None:
            lev0_t = tree.levels[0]
            neigh_0: list[list[int]] = [[] for _ in range(n_leaves)]
            for ti, si in zip(lev0_t.list1_tgt, lev0_t.list1_src, strict=True):
                neigh_0[int(ti)].append(int(si))
            # Precompute leaf bounding boxes for O(1) closest-neighbor prioritization
            leaf_lo = np.empty((n_leaves, dim), dtype=np.float64)
            leaf_hi = np.empty((n_leaves, dim), dtype=np.float64)
            for b in range(n_leaves):
                s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
                leaf_lo[b] = np.min(pts_p[s0:s1], axis=0)
                leaf_hi[b] = np.max(pts_p[s0:s1], axis=0)

            ov_counts_f = np.zeros(n_fine_dofs_tot, dtype=np.float64)
            cap_f = int(config.leaf_schwarz_max_dofs) * n_comp
            for b in range(n_leaves):
                cands = sorted(set(neigh_0[b]))
                if b not in cands:
                    cands.insert(0, b)
                else:
                    cands.remove(b)
                    cands.insert(0, b)
                tot_n = sum(
                    int(dof_leaf_ends[nb] - dof_leaf_starts[nb])
                    for nb in cands
                )
                if tot_n > cap_f and len(cands) > 1:
                    # Sort non-self neighbors by bounding-box minimum distance
                    def _box_gap(nb: int, _b: int = b) -> float:
                        d_gap = np.maximum(
                            0.0,
                            np.maximum(
                                leaf_lo[_b] - leaf_hi[nb],
                                leaf_lo[nb] - leaf_hi[_b],
                            ),
                        )
                        return float(np.dot(d_gap, d_gap))

                    rest = sorted(cands[1:], key=_box_gap)
                    chosen = [b]
                    cur_sz = int(dof_leaf_ends[b] - dof_leaf_starts[b])
                    for nb in rest:
                        nsz = int(dof_leaf_ends[nb] - dof_leaf_starts[nb])
                        if cur_sz + nsz <= cap_f or len(chosen) == 1:
                            chosen.append(nb)
                            cur_sz += nsz
                    cands = chosen

                p_idx, a_patch, own_slice = _assemble_leaf_patch_matrix(cands, b)
                leaf_schwarz_patches.append(p_idx)
                if schwarz_mode == "as":
                    inv_p = (
                        _safe_invert_spd_block(a_patch)
                        if not is_complex
                        else _safe_invert_small_block(a_patch, symmetrize=False)
                    )
                    leaf_schwarz_invs.append(inv_p)
                    ov_counts_f[p_idx] += 1.0
                else:
                    leaf_schwarz_invs.append(
                        _safe_ras_own_rows(a_patch, own_slice[0], own_slice[1])
                    )
            if schwarz_mode == "as":
                leaf_schwarz_ov_scale = 1.0 / np.sqrt(np.maximum(ov_counts_f, 1.0))
            leaf_coupled_frac = 1.0 if n_leaves > 0 else 0.0

        # Coarse-level smoothers (+ TrilinearHatLevel & energy parent detail)
        ortho_levels: list[OrthonormalBoxLevel] = []
        hat_levels_out: list[TrilinearHatLevel] = []
        level_coupled_fracs: list[float] = []
        energy_parent_detail_levels: list[
            tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...]
        ] = []

        for lev in range(n_eff_levels):
            t_lev = tree.levels[lev]
            n_b = t_lev.n_boxes
            r_p = r_pad_list[lev]
            ranks = ranks_list[lev]
            ends = np.cumsum(ranks, dtype=np.int64)
            starts = ends - ranks
            l1_blks = list1_blocks_levels[lev]

            d_inv = np.zeros((n_b, r_p, r_p), dtype=dt)
            d_blks = np.zeros((n_b, r_p, r_p), dtype=dt)
            d_scal_inv = np.zeros((n_b, r_p), dtype=dt)
            l1_map: dict[tuple[int, int], np.ndarray] = {}
            gs_lo: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(n_b)]
            gs_hi: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(n_b)]
            neigh_c: list[list[int]] = [[] for _ in range(n_b)]

            for k_p in range(t_lev.n_list1_pairs):
                bt = int(t_lev.list1_tgt[k_p])
                bs = int(t_lev.list1_src[k_p])
                rt = int(ranks[bt])
                rs = int(ranks[bs])
                blk_act = l1_blks[k_p, :rt, :rs]
                l1_map[(bt, bs)] = blk_act
                neigh_c[bt].append(bs)
                if bt == bs:
                    if rt > 0:
                        d_blks[bt, :rt, :rt] = blk_act
                        if not use_hat:
                            d_inv[bt, :rt, :rt] = _safe_invert_small_block(
                                blk_act, symmetrize=sym_enforce
                            )
                        dg = np.diag(blk_act)
                        d_scal_inv[bt, :rt] = 1.0 / np.where(
                            np.abs(dg) > 1e-14, dg, 1.0
                        )
                elif want_sgs and not use_hat:
                    if bs < bt:
                        gs_lo[bt].append((bs, blk_act))
                    else:
                        gs_hi[bt].append((bs, blk_act))

            # Build coarse overlapping Schwarz OR selective List-1 strong-coupling
            c_sw_patches: list[tuple[np.ndarray, np.ndarray]] = []
            c_sw_invs: list[np.ndarray] = []
            c_sw_ov: np.ndarray | None = None
            c_coupled_mask: np.ndarray | None = None
            if (want_schwarz or want_strong_l1) and lev < n_eff_levels - 1:
                l2_blks_lev = list2_blocks_levels[lev]
                l2_map: dict[tuple[int, int], np.ndarray] = {}
                for k_p2 in range(t_lev.n_list2_pairs):
                    bt2 = int(t_lev.list2_tgt[k_p2])
                    bs2 = int(t_lev.list2_src[k_p2])
                    l2_map[(bt2, bs2)] = l2_blks_lev[
                        k_p2, : int(ranks[bt2]), : int(ranks[bs2])
                    ]

                strong_c: list[list[int]] = [[] for _ in range(n_b)]
                if want_strong_l1:
                    n_l1_c = int(t_lev.n_list1_pairs)
                    c_pair_norms = np.zeros(n_l1_c, dtype=np.float64)
                    lib_c_cn = (
                        _get_mg_compiled_lib()
                        if (config.use_compiled_c and not is_complex)
                        else None
                    )
                    if lib_c_cn is not None and n_l1_c > 0:
                        cn_rows = np.empty(n_l1_c, dtype=np.int64)
                        cn_cols = np.empty(n_l1_c, dtype=np.int64)
                        cn_offs = np.zeros(n_l1_c, dtype=np.int64)
                        cn_parts: list[np.ndarray] = []
                        cn_cur = 0
                        for k_p in range(n_l1_c):
                            bt_c = int(t_lev.list1_tgt[k_p])
                            bs_c = int(t_lev.list1_src[k_p])
                            blk_c = np.ascontiguousarray(
                                l1_map[(bt_c, bs_c)], dtype=np.float64
                            )
                            cn_rows[k_p] = blk_c.shape[0]
                            cn_cols[k_p] = blk_c.shape[1]
                            cn_offs[k_p] = cn_cur
                            cn_parts.append(blk_c.ravel())
                            cn_cur += int(blk_c.size)
                        cn_data = (
                            np.concatenate(cn_parts)
                            if cn_parts
                            else np.zeros(1, dtype=np.float64)
                        )
                        lib_c_cn.mg_compute_block_norms_f64(
                            int(n_l1_c),
                            _mg_as_i64_ptr(cn_rows),
                            _mg_as_i64_ptr(cn_cols),
                            _mg_as_i64_ptr(cn_offs),
                            _mg_as_f64_ptr(cn_data),
                            0 if strong_norm == "frobenius" else 1,
                            _mg_as_f64_ptr(c_pair_norms),
                            int(config.n_threads),
                        )
                    else:
                        for k_p in range(n_l1_c):
                            bt_c = int(t_lev.list1_tgt[k_p])
                            bs_c = int(t_lev.list1_src[k_p])
                            c_pair_norms[k_p] = _compute_block_norm(
                                l1_map[(bt_c, bs_c)], strong_norm
                            )
                    diag_nrm_c = np.zeros(n_b, dtype=np.float64)
                    c_nrm_map: dict[tuple[int, int], float] = {}
                    for k_p in range(n_l1_c):
                        bt_c = int(t_lev.list1_tgt[k_p])
                        bs_c = int(t_lev.list1_src[k_p])
                        if bt_c == bs_c:
                            diag_nrm_c[bt_c] = float(c_pair_norms[k_p])
                        else:
                            c_nrm_map[(bt_c, bs_c)] = float(c_pair_norms[k_p])
                    for (bt_c, bs_c), nrm_off in c_nrm_map.items():
                        r_fwd = nrm_off / max(diag_nrm_c[bt_c], 1e-30)
                        r_rev = c_nrm_map.get((bs_c, bt_c), 0.0) / max(
                            diag_nrm_c[bs_c], 1e-30
                        )
                        if max(r_fwd, r_rev) > strong_tol:
                            strong_c[bt_c].append(bs_c)
                    c_coupled_mask = np.zeros(n_b, dtype=bool)

                ov_c = np.zeros((n_b, r_p), dtype=np.float64)
                c_ras_b_ids: list[int] = []
                c_ras_mats: list[np.ndarray] = []
                c_ras_owns: list[tuple[int, int]] = []
                for b in range(n_b):
                    if want_strong_l1:
                        assert c_coupled_mask is not None
                        if not strong_c[b]:
                            # Smooth coarse box: reuse diag_box_inv[b]!
                            c_sw_patches.append(
                                (
                                    np.empty(0, dtype=np.int64),
                                    np.empty(0, dtype=np.int64),
                                )
                            )
                            c_sw_invs.append(np.empty((0, 0), dtype=dt))
                            if schwarz_mode == "as":
                                ov_c[b, : int(ranks[b])] += 1.0
                            continue
                        c_coupled_mask[b] = True
                        cands = [b, *sorted(set(strong_c[b]))]
                    else:
                        cands = sorted(set(neigh_c[b]))
                        if b not in cands:
                            cands.insert(0, b)

                    b_ids_l: list[int] = []
                    m_ids_l: list[int] = []
                    box_sl: list[tuple[int, int, int]] = []
                    p_off = 0
                    own_sl = (0, 0)
                    for nb in cands:
                        rn = int(ranks[nb])
                        if rn == 0:
                            continue
                        b_ids_l.extend([nb] * rn)
                        m_ids_l.extend(range(rn))
                        box_sl.append((nb, p_off, p_off + rn))
                        if nb == b:
                            own_sl = (p_off, p_off + rn)
                        p_off += rn
                    b_arr = np.asarray(b_ids_l, dtype=np.int64)
                    m_arr = np.asarray(m_ids_l, dtype=np.int64)
                    a_p = np.zeros((p_off, p_off), dtype=dt)
                    for bt_n, r0_n, r1_n in box_sl:
                        for bs_n, c0_n, c1_n in box_sl:
                            blk_pair = l1_map.get((bt_n, bs_n))
                            if blk_pair is None:
                                blk_pair = l2_map.get((bt_n, bs_n))
                            if blk_pair is not None:
                                a_p[r0_n:r1_n, c0_n:c1_n] = blk_pair
                            elif (
                                a_tilde_perm is not None
                                and fine_to_lev_q is not None
                            ):
                                qt_n = fine_to_lev_q[lev][bt_n]
                                qs_n = fine_to_lev_q[lev][bs_n]
                                sub_n = a_tilde_perm[
                                    np.ix_(
                                        box_node_idx[lev][bt_n],
                                        box_node_idx[lev][bs_n],
                                    )
                                ]
                                a_p[r0_n:r1_n, c0_n:c1_n] = qt_n.T @ sub_n @ qs_n
                            elif is_vec:
                                blk_far = _eval_vec_list2_blocks_batched(
                                    skel_coords_levels[lev],
                                    mono_levels[lev],
                                    mono_src_levels[lev],
                                    dip_levels[lev],
                                    np.array([bt_n], dtype=np.int64),
                                    np.array([bs_n], dtype=np.int64),
                                    spec,
                                    float(complex(beta).real),
                                    float(complex(gamma).real),
                                    vec_mono_tgt=(
                                        None
                                        if vec_mono_levels is None
                                        else vec_mono_levels[lev]
                                    ),
                                    vec_mono_src=(
                                        None
                                        if vec_mono_src_levels is None
                                        else vec_mono_src_levels[lev]
                                    ),
                                    rank1_vec_levels=(
                                        None
                                        if r1_levels is None
                                        else r1_levels[lev]
                                    ),
                                    rank1_alpha=rank1_stab_alpha,
                                )
                                a_p[r0_n:r1_n, c0_n:c1_n] = blk_far[
                                    0, : (r1_n - r0_n), : (c1_n - c0_n)
                                ]
                            else:
                                blk_far = _eval_list2_blocks_batched(
                                    skel_coords_levels[lev],
                                    mono_levels[lev],
                                    mono_src_levels[lev],
                                    dip_levels[lev],
                                    np.array([bt_n], dtype=np.int64),
                                    np.array([bs_n], dtype=np.int64),
                                    spec,
                                    complex(beta),
                                    complex(gamma),
                                    dt,
                                    hypersingular_curl_m=(
                                        None
                                        if curl_levels is None
                                        else curl_levels[lev]
                                    ),
                                    rank1_vec_levels=(
                                        None
                                        if r1_levels is None
                                        else r1_levels[lev]
                                    ),
                                    rank1_alpha=rank1_stab_alpha,
                                )
                                a_p[r0_n:r1_n, c0_n:c1_n] = blk_far[
                                    0, : (r1_n - r0_n), : (c1_n - c0_n)
                                ]
                    c_sw_patches.append((b_arr, m_arr))
                    if schwarz_mode == "as":
                        inv_p = (
                            _safe_invert_spd_block(a_p)
                            if not is_complex
                            else _safe_invert_small_block(a_p, symmetrize=False)
                        )
                        c_sw_invs.append(inv_p)
                        ov_c[b_arr, m_arr] += 1.0
                    else:
                        c_sw_invs.append(np.empty((0, 0), dtype=dt))
                        c_ras_b_ids.append(b)
                        c_ras_mats.append(a_p)
                        c_ras_owns.append(own_sl)
                if c_ras_mats:
                    c_ras_sols = _batch_ras_own_rows(
                        c_ras_mats,
                        c_ras_owns,
                        use_compiled_c=config.use_compiled_c,
                        n_threads=config.n_threads,
                    )
                    for b_id, sol_r in zip(c_ras_b_ids, c_ras_sols, strict=True):
                        c_sw_invs[b_id] = sol_r
                if schwarz_mode == "as":
                    c_sw_ov = 1.0 / np.sqrt(np.maximum(ov_c, 1.0))
                if want_strong_l1 and c_coupled_mask is not None:
                    level_coupled_fracs.append(
                        float(np.mean(c_coupled_mask)) if n_b > 0 else 0.0
                    )
                elif want_schwarz:
                    level_coupled_fracs.append(1.0 if n_b > 0 else 0.0)
            elif lev < n_eff_levels - 1:
                level_coupled_fracs.append(0.0)

            # Build parent-block energy-orthogonal detail smoothers
            if use_energy_ortho and lev < n_eff_levels - 1:
                p_tree_lev = tree.levels[lev + 1]
                c_ptr_p = p_tree_lev.children_ptr
                c_ids_p = p_tree_lev.children_ids
                t_nxt_e = transfer_levels[lev + 1]
                assert (
                    c_ptr_p is not None
                    and c_ids_p is not None
                    and t_nxt_e is not None
                )
                p_det_list: list[
                    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
                ] = []
                for p_i in range(p_tree_lev.n_boxes):
                    kids_p = c_ids_p[int(c_ptr_p[p_i]) : int(c_ptr_p[p_i + 1])]
                    rp_i = int(ranks_list[lev + 1][p_i])
                    b_l_p: list[int] = []
                    m_l_p: list[int] = []
                    c_sl_p: list[tuple[int, int, int]] = []
                    off_p = 0
                    for cid in kids_p:
                        c_int = int(cid)
                        rc_i = int(ranks[c_int])
                        if rc_i <= 0:
                            continue
                        b_l_p.extend([c_int] * rc_i)
                        m_l_p.extend(range(rc_i))
                        c_sl_p.append((c_int, off_p, off_p + rc_i))
                        off_p += rc_i
                    if off_p == 0:
                        continue
                    a_ch = np.zeros((off_p, off_p), dtype=np.float64)
                    p_mat = np.zeros((off_p, rp_i), dtype=np.float64)
                    for ct, r0_c, r1_c in c_sl_p:
                        p_mat[r0_c:r1_c, :] = t_nxt_e[
                            ct, :rp_i, : (r1_c - r0_c)
                        ].T
                        for cs, c0_c, c1_c in c_sl_p:
                            a_ch[r0_c:r1_c, c0_c:c1_c] = l1_map[(ct, cs)]
                    a_ch = 0.5 * (a_ch + a_ch.T)
                    a_ch_inv = _safe_invert_spd_block(a_ch)
                    p_det_list.append(
                        (
                            np.asarray(b_l_p, dtype=np.int64),
                            np.asarray(m_l_p, dtype=np.int64),
                            a_ch_inv,
                            p_mat,
                        )
                    )
                energy_parent_detail_levels.append(tuple(p_det_list))

            l1_bsr = _build_bsr_from_box_pairs(
                l1_blks, t_lev.list1_tgt, t_lev.list1_src, n_b, n_b, r_p, r_p
            )
            l2_bsr = _build_bsr_from_box_pairs(
                list2_blocks_levels[lev],
                t_lev.list2_tgt,
                t_lev.list2_src,
                n_b,
                n_b,
                r_p,
                r_p,
            )
            r_bsr: sps.bsr_matrix | None = None
            p_bsr: sps.bsr_matrix | None = None
            if lev > 0:
                t_mat = transfer_levels[lev]
                assert t_mat is not None
                c_lev_t = tree.levels[lev - 1]
                p_of_c = c_lev_t.parent_of
                assert p_of_c is not None
                n_c = c_lev_t.n_boxes
                r_c = r_pad_list[lev - 1]
                c_idx = np.arange(n_c, dtype=np.int64)
                r_bsr = _build_bsr_from_box_pairs(
                    t_mat, p_of_c, c_idx, n_b, n_c, r_p, r_c
                )
                p_bsr = _build_bsr_from_box_pairs(
                    np.swapaxes(t_mat, -1, -2), c_idx, p_of_c, n_c, n_b, r_c, r_p
                )

            if use_hat:
                e_l = hat_e_mats[lev]
                et_l = hat_e_mats_t[lev]
                near_hat = (et_l @ l1_bsr.tocsr() @ e_l).tocsr()
                if sym_enforce:
                    near_hat = (0.5 * (near_hat + near_hat.T)).tocsr()
                near_hat.sort_indices()
                dg_v = np.asarray(near_hat.diagonal(), dtype=np.float64)
                max_dg_v = float(np.max(np.abs(dg_v))) if dg_v.size > 0 else 1.0
                # Grazing-vertex stability cutoff: zero out roundoff-grazing corners
                safe_mask_v = np.abs(dg_v) > 1e-9 * max(max_dg_v, 1.0)
                dg_inv_v = np.where(
                    safe_mask_v,
                    1.0 / np.where(safe_mask_v, dg_v, 1.0),
                    0.0,
                )

                # Group sheet-tagged vertices sharing each geometric corner v
                # via vectorized integer-key sorting and direct CSR extraction
                vc_l = hat_vert_coords[lev]
                n_v_l = int(vc_l.shape[0])
                vs_groups: list[np.ndarray] = []
                vs_invs: list[np.ndarray] = []
                max_kv = 1
                nh_ip = np.ascontiguousarray(near_hat.indptr, dtype=np.int32)
                nh_ix = np.ascontiguousarray(near_hat.indices, dtype=np.int32)
                nh_dt = np.ascontiguousarray(near_hat.data, dtype=np.float64)
                if n_v_l > 0:
                    vc_min = np.min(vc_l, axis=0)
                    vc_sh = vc_l - vc_min[None, :]
                    base_g = int(np.max(vc_sh)) + 2
                    if dim == 2:
                        v_keys = vc_sh[:, 0] * base_g + vc_sh[:, 1]
                    else:
                        v_keys = (
                            vc_sh[:, 0] * base_g + vc_sh[:, 1]
                        ) * base_g + vc_sh[:, 2]
                    ord_v = np.argsort(v_keys, kind="mergesort")
                    sk_v = v_keys[ord_v]
                    splits = np.nonzero(np.diff(sk_v) != 0)[0] + 1
                    starts_g = np.concatenate(([0], splits))
                    ends_g = np.concatenate((splits, [n_v_l]))
                    sizes_g = ends_g - starts_g
                    singles = np.nonzero(sizes_g == 1)[0]
                    if singles.size > 0:
                        unsplit_arr = np.sort(
                            ord_v[starts_g[singles]].astype(np.int64)
                        )
                    else:
                        unsplit_arr = np.zeros(0, dtype=np.int64)
                    multis = np.nonzero(sizes_g > 1)[0]
                    for m_i in multis:
                        grp_arr = np.sort(
                            ord_v[int(starts_g[m_i]) : int(ends_g[m_i])].astype(
                                np.int64
                            )
                        )
                        kv = int(grp_arr.size)
                        max_kv = max(max_kv, kv)
                        blk_v = np.zeros((kv, kv), dtype=np.float64)
                        for ri_v in range(kv):
                            row_id = int(grp_arr[ri_v])
                            p0_v = int(nh_ip[row_id])
                            p1_v = int(nh_ip[row_id + 1])
                            row_cols = nh_ix[p0_v:p1_v]
                            pos_v = np.searchsorted(row_cols, grp_arr)
                            n_rc = p1_v - p0_v
                            if n_rc > 0:
                                ok_v = (pos_v < n_rc) & (
                                    row_cols[np.minimum(pos_v, n_rc - 1)]
                                    == grp_arr
                                )
                                blk_v[ri_v, ok_v] = nh_dt[p0_v + pos_v[ok_v]]
                        blk_v = 0.5 * (blk_v + blk_v.T)
                        inv_v = _safe_invert_spd_pinv_block(blk_v, rtol=1e-8)
                        vs_groups.append(grp_arr)
                        vs_invs.append(inv_v)
                else:
                    unsplit_arr = np.zeros(0, dtype=np.int64)
                unsplit_inv = (
                    np.ascontiguousarray(dg_inv_v[unsplit_arr], dtype=np.float64)
                    if unsplit_arr.size > 0
                    else np.zeros(0, dtype=np.float64)
                )
                # Pack contiguous arrays for compiled C99 vertex_sheet_block smoother
                vs_unsplit_i32 = np.ascontiguousarray(unsplit_arr, dtype=np.int32)
                n_sp_v = len(vs_groups)
                if n_sp_v > 0:
                    sp_lens = np.array(
                        [int(g.size) for g in vs_groups], dtype=np.int32
                    )
                    sp_grp_offs = np.zeros(n_sp_v + 1, dtype=np.int32)
                    np.cumsum(sp_lens, out=sp_grp_offs[1:])
                    sp_grp_vids = np.ascontiguousarray(
                        np.concatenate(vs_groups), dtype=np.int32
                    )
                    sp_inv_offs = np.zeros(n_sp_v, dtype=np.int64)
                    if n_sp_v > 1:
                        np.cumsum(
                            sp_lens[:-1].astype(np.int64) ** 2,
                            out=sp_inv_offs[1:],
                        )
                    sp_inv_data = np.ascontiguousarray(
                        np.concatenate([inv.ravel() for inv in vs_invs]),
                        dtype=np.float64,
                    )
                else:
                    sp_grp_offs = np.zeros(1, dtype=np.int32)
                    sp_grp_vids = np.zeros(0, dtype=np.int32)
                    sp_inv_offs = np.zeros(0, dtype=np.int64)
                    sp_inv_data = np.zeros(0, dtype=np.float64)

                hat_levels_out.append(
                    TrilinearHatLevel(
                        level=lev,
                        n_boxes=n_b,
                        n_verts=n_v_l,
                        n_corners=n_corners,
                        vert_coords=vc_l,
                        box_vert_ids=hat_box_vids[lev],
                        e_mat=e_l,
                        e_mat_t=et_l,
                        prolong_v=hat_prolong_v[lev],
                        restrict_v=hat_restrict_v[lev],
                        near_csr=near_hat,
                        diag_vals=dg_v,
                        diag_inv=dg_inv_v,
                        near_indptr=nh_ip,
                        near_indices=nh_ix,
                        near_data=nh_dt,
                        r_pad=r_p,
                        vertex_sheet_groups=tuple(vs_groups),
                        vertex_sheet_inv_blocks=tuple(vs_invs),
                        unsplit_vert_idx=unsplit_arr,
                        unsplit_diag_inv=unsplit_inv,
                        n_split_verts=n_sp_v,
                        max_sheets_per_vert=max_kv,
                        vs_unsplit_idx_i32=vs_unsplit_i32,
                        vs_split_grp_offsets=sp_grp_offs,
                        vs_split_grp_vids=sp_grp_vids,
                        vs_split_inv_offsets=sp_inv_offs,
                        vs_split_inv_data=sp_inv_data,
                    )
                )

            use_skel_far = use_hat or use_energy_ortho
            sr_bsr: sps.bsr_matrix | None = None
            sp_bsr: sps.bsr_matrix | None = None
            l2_sk_sl: sps.bsr_matrix | None = None
            l2_sk_dl: tuple[sps.bsr_matrix, ...] | None = None
            l2_sk_vec_sl: tuple[tuple[sps.bsr_matrix, ...], ...] | None = None
            l2_adj: sps.csr_matrix | None = None
            exact_op_l: np.ndarray | None = None
            if use_skel_far:
                if a_tilde_perm is not None and fine_to_lev_q is not None:
                    n_d_l = int(ends[-1]) if n_b > 0 else 0
                    cur_q_l = fine_to_lev_q[lev]
                    cur_i_l = box_node_idx[lev]
                    ex_mat = np.zeros((n_d_l, n_d_l), dtype=dt)
                    for bt_e in range(n_b):
                        r0_e, r1_e = int(starts[bt_e]), int(ends[bt_e])
                        qt_e = cur_q_l[bt_e]
                        for bs_e in range(n_b):
                            c0_e, c1_e = int(starts[bs_e]), int(ends[bs_e])
                            qs_e = cur_q_l[bs_e]
                            sub_e = a_tilde_perm[
                                np.ix_(cur_i_l[bt_e], cur_i_l[bs_e])
                            ]
                            ex_mat[r0_e:r1_e, c0_e:c1_e] = qt_e.T @ sub_e @ qs_e
                    if sym_enforce:
                        ex_mat = 0.5 * (ex_mat + ex_mat.T)
                    exact_op_l = ex_mat
                else:
                    if lev > 0:
                        j_mat_l = skel_j_levels[lev]
                        assert j_mat_l is not None
                        c_lev_t2 = tree.levels[lev - 1]
                        p_of_c2 = c_lev_t2.parent_of
                        assert p_of_c2 is not None
                        n_c2 = c_lev_t2.n_boxes
                        s_c2 = s_pad_list[lev - 1]
                        s_p2 = s_pad_list[lev]
                        c_idx2 = np.arange(n_c2, dtype=np.int64)
                        sr_bsr = _build_bsr_from_box_pairs(
                            j_mat_l, p_of_c2, c_idx2, n_b, n_c2, s_p2, s_c2
                        )
                        sp_bsr = _build_bsr_from_box_pairs(
                            np.swapaxes(j_mat_l, -1, -2),
                            c_idx2,
                            p_of_c2,
                            n_c2,
                            n_b,
                            s_c2,
                            s_p2,
                        )
                    need_sk_sl = (abs(gamma) > 0.0) or (curl_levels is not None)
                    need_sk_dl = abs(beta) > 0.0
                    if lev > 0 and is_vec and need_sk_sl:
                        l2_sk_vec_sl = _eval_vec_list2_skel_kernels(
                            skel_coords_levels[lev],
                            t_lev.list2_tgt,
                            t_lev.list2_src,
                            n_b,
                            spec,
                        )
                    elif lev > 0 and (need_sk_sl or need_sk_dl):
                        l2_sk_sl, l2_sk_dl = _eval_list2_skel_kernels(
                            skel_coords_levels[lev],
                            t_lev.list2_tgt,
                            t_lev.list2_src,
                            n_b,
                            spec,
                            need_sl=need_sk_sl,
                            need_dl=need_sk_dl,
                            dt=dt,
                        )
                    if (
                        lev > 0
                        and r1_levels is not None
                        and abs(rank1_stab_alpha) > 0.0
                    ):
                        l2_adj = sps.csr_matrix(
                            (
                                np.ones(t_lev.n_list2_pairs, dtype=np.float64),
                                (
                                    t_lev.list2_tgt.astype(np.int32),
                                    t_lev.list2_src.astype(np.int32),
                                ),
                            ),
                            shape=(n_b, n_b),
                        )

            ortho_levels.append(
                OrthonormalBoxLevel(
                    level=lev,
                    n_boxes=n_b,
                    r_pad=r_p,
                    ranks=ranks,
                    dof_starts=starts,
                    dof_ends=ends,
                    total_dofs=int(ends[-1]) if n_b > 0 else 0,
                    transfer_to_parent=transfer_levels[lev],
                    s_pad=s_pad_list[lev],
                    skel_counts=skel_counts_list[lev],
                    skel_coords=skel_coords_levels[lev],
                    monopole_m=mono_levels[lev],
                    dipole_m=dip_levels[lev],
                    list1_tgt=t_lev.list1_tgt,
                    list1_src=t_lev.list1_src,
                    list1_blocks=l1_blks,
                    list2_tgt=t_lev.list2_tgt,
                    list2_src=t_lev.list2_src,
                    list2_blocks=list2_blocks_levels[lev],
                    list1_bsr=l1_bsr,
                    list2_bsr=l2_bsr,
                    restrict_bsr=r_bsr,
                    prolong_bsr=p_bsr,
                    diag_box_inv=d_inv,
                    diag_scalar_inv=d_scal_inv,
                    diag_blocks=d_blks,
                    gs_lower=(
                        tuple(tuple(row) for row in gs_lo)
                        if (want_sgs and not use_hat)
                        else ()
                    ),
                    gs_upper=(
                        tuple(tuple(row) for row in gs_hi)
                        if (want_sgs and not use_hat)
                        else ()
                    ),
                    schwarz_mode=schwarz_mode,
                    schwarz_patches=tuple(c_sw_patches),
                    schwarz_inv_blocks=tuple(c_sw_invs),
                    schwarz_ov_scale=c_sw_ov,
                    coupled_box_mask=c_coupled_mask,
                    monopole_src_m=(
                        mono_src_levels[lev] if use_skel_far else None
                    ),
                    curl_m=(
                        None
                        if (curl_levels is None or not use_skel_far)
                        else curl_levels[lev]
                    ),
                    rank1_v=(
                        None
                        if (r1_levels is None or not use_skel_far)
                        else r1_levels[lev]
                    ),
                    skel_restrict_bsr=sr_bsr,
                    skel_prolong_bsr=sp_bsr,
                    list2_skel_sl_bsr=l2_sk_sl,
                    list2_skel_dl_bsr=l2_sk_dl,
                    vec_mono_m=(
                        None
                        if (vec_mono_levels is None or not use_skel_far)
                        else vec_mono_levels[lev]
                    ),
                    vec_mono_src_m=(
                        None
                        if (vec_mono_src_levels is None or not use_skel_far)
                        else vec_mono_src_levels[lev]
                    ),
                    list2_skel_vec_sl_bsr=l2_sk_vec_sl,
                    list2_adj_csr=l2_adj,
                    exact_dense_op=exact_op_l,
                )
            )
        smoother_ms = (time.perf_counter() - t_sm0) * 1e3

        # ------------------------------------------------------------------
        # Stage 5: Dense LU / SPD pseudoinverse at coarsest bottom level
        # ------------------------------------------------------------------
        t_lu0 = time.perf_counter()
        bot = ortho_levels[-1]
        n_bot_box = bot.total_dofs
        a_bot = np.zeros((n_bot_box, n_bot_box), dtype=dt)
        box_idx_list: list[int] = []
        mode_idx_list: list[int] = []
        for b in range(bot.n_boxes):
            for m in range(int(bot.ranks[b])):
                box_idx_list.append(b)
                mode_idx_list.append(m)
        bot_box_idx = np.asarray(box_idx_list, dtype=np.int64)
        bot_mode_idx = np.asarray(mode_idx_list, dtype=np.int64)

        for tgts, srcs, blks in (
            (bot.list1_tgt, bot.list1_src, bot.list1_blocks),
            (bot.list2_tgt, bot.list2_src, bot.list2_blocks),
        ):
            for k_p in range(tgts.size):
                bt = int(tgts[k_p])
                bs = int(srcs[k_p])
                rt = int(bot.ranks[bt])
                rs = int(bot.ranks[bs])
                i0, i1 = int(bot.dof_starts[bt]), int(bot.dof_ends[bt])
                j0, j1 = int(bot.dof_starts[bs]), int(bot.dof_ends[bs])
                a_bot[i0:i1, j0:j1] += blks[k_p, :rt, :rs]
        if sym_enforce:
            a_bot = 0.5 * (a_bot + a_bot.T)

        hat_bottom_pinv: np.ndarray | None = None
        if use_hat:
            hl_bot = hat_levels_out[-1]
            active_bot_rows = bot_box_idx * bot.r_pad + bot_mode_idx
            e_bot_d = hl_bot.e_mat[active_bot_rows, :].toarray()
            a_bot_hat = e_bot_d.T @ a_bot @ e_bot_d
            if sym_enforce:
                a_bot_hat = 0.5 * (a_bot_hat + a_bot_hat.T)
                hat_bottom_pinv = _safe_invert_spd_pinv_block(a_bot_hat)
            else:
                hat_bottom_pinv = np.asarray(
                    sla.pinv(a_bot_hat, rtol=1e-11, check_finite=False),
                    dtype=dt,
                )
            n_bot = hl_bot.n_verts
            bot_lu = (
                np.eye(1, dtype=dt),
                np.zeros(1, dtype=np.int32),
            )
        else:
            n_bot = n_bot_box
            bot_lu = sla.lu_factor(a_bot, overwrite_a=True, check_finite=False)
        bottom_lu_ms = (time.perf_counter() - t_lu0) * 1e3

        total_setup_ms = t_tree_ms + (time.perf_counter() - t_all0) * 1e3

        storage_bytes = (
            sum(
                lv.list1_blocks.nbytes
                + lv.list2_blocks.nbytes
                + lv.diag_box_inv.nbytes
                + sum(blk.nbytes for blk in lv.schwarz_inv_blocks)
                + (
                    0
                    if lv.transfer_to_parent is None
                    else lv.transfer_to_parent.nbytes
                )
                for lv in ortho_levels
            )
            + sum(blk.nbytes for blk in leaf_d0_inv)
            + sum(blk.nbytes for blk in leaf_schwarz_invs)
            + (
                hat_bottom_pinv.nbytes
                if hat_bottom_pinv is not None
                else a_bot.nbytes
            )
        )

        # Auto-enable detail-space coarse smoothing for order -1 single-layer S
        # in box_legendre symmetric V/W-cycles so lambda_max stays O(1)
        detail_proj_sym = bool(
            (not use_hat)
            and (not use_energy_ortho)
            and config.cycle in ("symmetric_vcycle", "symmetric_wcycle")
            and abs(complex(alpha)) == 0.0
            and abs(complex(beta)) == 0.0
            and abs(complex(gamma)) > 0.0
        )

        # Fallback fine sparse CSR from leaf_d0_blocks only if hat + SGS/Jacobi
        fine_near_perm_csr: sps.csr_matrix | None = fine_near_csr
        if (
            use_hat
            and config.smoother in ("sym_gauss_seidel", "damped_jacobi")
            and fine_near_perm_csr is None
            and leaf_d0_blocks
        ):
            blk_mats = [
                sps.csr_matrix(blk)
                for blk in leaf_d0_blocks
                if blk.size > 0
            ]
            if blk_mats:
                fine_near_perm_csr = sps.csr_matrix(
                    sps.block_diag(blk_mats, format="csr")
                )

        level_dofs_tuple = (
            tuple(hl.n_verts for hl in hat_levels_out)
            if use_hat
            else tuple(lv.total_dofs for lv in ortho_levels)
        )

        dummy_stats = OctreeMultigridStats(
            n_fine_dofs=n_fine_dofs_tot,
            n_coarse_levels=len(ortho_levels),
            level_n_boxes=tuple(lv.n_boxes for lv in ortho_levels),
            level_n_dofs=level_dofs_tuple,
            level_n_list1_pairs=tuple(int(lv.list1_tgt.size) for lv in ortho_levels),
            level_n_list2_pairs=tuple(int(lv.list2_tgt.size) for lv in ortho_levels),
            bottom_dofs=n_bot,
            dof_reduction_ratio=float(n_fine_dofs_tot) / max(float(n_bot), 1.0),
            tree_setup_ms=float(t_tree_ms),
            basis_setup_ms=float(basis_ms),
            near_project_ms=float(near_ms),
            list2_setup_ms=float(list2_ms),
            bottom_lu_ms=float(bottom_lu_ms),
            smoother_setup_ms=float(smoother_ms),
            total_setup_ms=float(total_setup_ms),
            orthonormality_max_err=0.0,
            galerkin_nesting_err=0.0,
            coarse_storage_mb=float(storage_bytes) / (1024.0 * 1024.0),
            n_sheet_split_boxes=tuple(n_split_per_level[:n_eff_levels]),
            max_sheets_per_box=tuple(max_sheets_per_level[:n_eff_levels]),
            sheet_split_counts_by_level=tuple(
                sheet_counts_per_level[:n_eff_levels]
            ),
            sheet_split_mode_used=sheet_mode_used,
            compiled_c_used=bool(compiled_c_used),
            basis_kind=str(config.basis),
            leaf_coupled_box_fraction=float(leaf_coupled_frac),
            level_coupled_box_fractions=tuple(level_coupled_fracs),
            energy_orthonormal_max_err=0.0,
            max_skel_interp_entry=float(max_skel_interp_entry),
        )

        obj = cls(
            nodes=pts,
            normals=nrms,
            weights=wts,
            spec=spec,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            config=config,
            tree=tree,
            leaf_q_list=leaf_q_list,
            leaf_d0_inv=leaf_d0_inv,
            levels=ortho_levels,
            bottom_lu=bot_lu,
            bottom_active_map=(bot_box_idx, bot_mode_idx),
            stats=dummy_stats,
            is_complex=is_complex,
            fine_matvec=fine_matvec,
            leaf_d0_blocks=(
                leaf_d0_blocks if (want_sgs or use_energy_ortho) else None
            ),
            leaf_diag_scalar_inv=leaf_diag_scalar_inv,
            leaf_gs_lower=tuple(leaf_gs_lower_list),
            leaf_gs_upper=tuple(leaf_gs_upper_list),
            leaf_schwarz_mode=schwarz_mode,
            leaf_schwarz_patches=tuple(leaf_schwarz_patches),
            leaf_schwarz_inv_blocks=tuple(leaf_schwarz_invs),
            leaf_schwarz_ov_scale=leaf_schwarz_ov_scale,
            leaf_coupled_mask=leaf_coupled_mask,
            hat_levels=tuple(hat_levels_out),
            hat_p_fine_0=hat_p_fine_0,
            hat_r_0_fine=hat_r_0_fine,
            hat_bottom_pinv=hat_bottom_pinv,
            hat_fine_near_csr=fine_near_perm_csr,
            energy_orthonormal=use_energy_ortho,
            energy_parent_detail=tuple(energy_parent_detail_levels),
            detail_project_coarse_sym=detail_proj_sym,
            rank1_stab_alpha=rank1_stab_alpha,
            use_skel_far=(use_hat or use_energy_ortho),
            n_components=n_comp,
        )

        # Stage 6: Automatic Lanczos omega_l damping for all SPD V/W-cycles
        if (
            config.cycle in ("symmetric_vcycle", "symmetric_wcycle")
            and not is_complex
        ):
            if use_hat:
                for lev_c in range(len(obj.hat_levels) - 1):
                    hl_c = obj.hat_levels[lev_c]
                    n_act_v = hl_c.n_verts
                    if n_act_v <= 0:
                        continue

                    def _apply_ah(
                        x_vec: np.ndarray, _lev: int = lev_c
                    ) -> np.ndarray:
                        return obj.apply_hat_level_operator(_lev, x_vec)

                    def _apply_sh(
                        x_vec: np.ndarray, _lev: int = lev_c
                    ) -> np.ndarray:
                        return obj._apply_hat_smoother(
                            _lev, x_vec, direction="sym", omega=1.0
                        )

                    obj._coarse_sym_omegas[lev_c] = _estimate_spd_smoother_omega(
                        n_act_v,
                        _apply_ah,
                        _apply_sh,
                        float(config.omega),
                        seed=1729 + lev_c,
                    )
                if (
                    config.top_level_mode == "multiplicative"
                    and obj._fine_matvec is not None
                ):
                    fmv_h = obj._fine_matvec

                    def _apply_af_h(x_p: np.ndarray) -> np.ndarray:
                        u_orig = obj._inv_sqrt_w * x_p[obj._dof_inv_perm]
                        return (obj._sqrt_w * fmv_h(u_orig))[obj._dof_perm]

                    def _apply_sf_h(x_p: np.ndarray) -> np.ndarray:
                        return obj._apply_hat_fine_smoother(
                            x_p, direction="sym", omega=1.0
                        )

                    obj._leaf_sym_omega = _estimate_spd_smoother_omega(
                        obj.n_fine_dofs,
                        _apply_af_h,
                        _apply_sf_h,
                        float(config.omega),
                        max_steps=12,
                        seed=1728,
                    )
            else:
                for lev_c in range(len(obj.levels) - 1):
                    lv_c = obj.levels[lev_c]
                    n_act = lv_c.total_dofs
                    if n_act <= 0:
                        continue
                    b_idx_l: list[int] = []
                    m_idx_l: list[int] = []
                    for bi in range(lv_c.n_boxes):
                        for mi in range(int(lv_c.ranks[bi])):
                            b_idx_l.append(bi)
                            m_idx_l.append(mi)
                    b_act = np.asarray(b_idx_l, dtype=np.int64)
                    m_act = np.asarray(m_idx_l, dtype=np.int64)

                    def _apply_ac(
                        x_vec: np.ndarray,
                        _lev: int = lev_c,
                        _nb: int = lv_c.n_boxes,
                        _rp: int = lv_c.r_pad,
                        _box_act: np.ndarray = b_act,
                        _ma: np.ndarray = m_act,
                    ) -> np.ndarray:
                        arr = np.zeros((_nb, _rp), dtype=np.float64)
                        arr[_box_act, _ma] = x_vec
                        y_arr = obj.apply_level_operator(_lev, arr)
                        return y_arr[_box_act, _ma]

                    def _apply_sc(
                        x_vec: np.ndarray,
                        _lev: int = lev_c,
                        _nb: int = lv_c.n_boxes,
                        _rp: int = lv_c.r_pad,
                        _box_act: np.ndarray = b_act,
                        _ma: np.ndarray = m_act,
                    ) -> np.ndarray:
                        arr = np.zeros((_nb, _rp), dtype=np.float64)
                        arr[_box_act, _ma] = x_vec
                        y_arr = obj._apply_coarse_sym_unit(_lev, arr)
                        return y_arr[_box_act, _ma]

                    obj._coarse_sym_omegas[lev_c] = _estimate_spd_smoother_omega(
                        n_act,
                        _apply_ac,
                        _apply_sc,
                        float(config.omega),
                        seed=1729 + lev_c,
                    )

                if (
                    config.top_level_mode == "multiplicative"
                    and obj._fine_matvec is not None
                ):
                    fmv = obj._fine_matvec

                    def _apply_af(x_p: np.ndarray) -> np.ndarray:
                        u_orig = obj._inv_sqrt_w * x_p[obj._dof_inv_perm]
                        return (obj._sqrt_w * fmv(u_orig))[obj._dof_perm]

                    def _apply_sf(x_p: np.ndarray) -> np.ndarray:
                        return obj._apply_leaf_smoother(
                            x_p, direction="sym", omega=1.0
                        )

                    obj._leaf_sym_omega = _estimate_spd_smoother_omega(
                        obj.n_fine_dofs,
                        _apply_af,
                        _apply_sf,
                        float(config.omega),
                        max_steps=12,
                        seed=1728,
                    )

        ortho_err = obj.verify_orthonormality()
        nest_err = obj.verify_galerkin_nesting()
        energy_err = obj.verify_energy_orthonormality()
        obj.stats = OctreeMultigridStats(
            **{
                **dummy_stats.__dict__,
                "orthonormality_max_err": float(ortho_err),
                "galerkin_nesting_err": float(nest_err),
                "energy_orthonormal_max_err": float(energy_err),
            }
        )
        return obj

    # ---- Mesh-Generic Factory Methods ----

    @classmethod
    def from_compressed_bbq(
        cls,
        *,
        alpha: complex | float = -0.5,
        op_dl: CompressedBBQOperator | None = None,
        beta: complex | float = 1.0,
        op_sl: CompressedBBQOperator | None = None,
        gamma: complex | float = 0.0,
        config: OctreeMultigridConfig | None = None,
        fine_matvec: Callable[[np.ndarray], np.ndarray] | None = None,
        surface_component_ids: np.ndarray | None = None,
    ) -> OctreeBIEMultigrid:
        """Build :class:`OctreeBIEMultigrid` from a compressed BBQ operator.

        Requires zero coarse surface remeshing: operates solely on the fine
        quadrature nodes, normals, weights, and local near-field blocks of
        :class:`~volumential.fmm.compressed_bbq.CompressedBBQOperator`.
        """
        ref_op = op_dl if op_dl is not None else op_sl
        if ref_op is None:
            raise ValueError("At least one of op_dl or op_sl must be provided")
        if ref_op.config.windowed_dmk:
            raise ValueError(
                "OctreeBIEMultigrid requires direct-G_full mode (windowed_dmk=False)"
            )
        if ref_op.spec.is_stokeslet:
            raise ValueError(
                "OctreeBIEMultigrid supports scalar kernels (laplace, yukawa, "
                "helmholtz, anisotropic_diffusion) only"
            )

        cfg = OctreeMultigridConfig() if config is None else config
        surf = ref_op.surface
        spec = MultigridKernelSpec(
            family=ref_op.spec.family,  # type: ignore[arg-type]
            dim=3,
            param=float(ref_op.spec.param),
        )
        alpha_c = complex(alpha)
        beta_c = complex(beta) if op_dl is not None else 0.0j
        gamma_c = complex(gamma) if op_sl is not None else 0.0j
        is_cplx = bool(
            spec.is_complex
            or alpha_c.imag != 0.0
            or beta_c.imag != 0.0
            or gamma_c.imag != 0.0
        )

        # Estimate box cap from max_bottom_dofs (+ slender-body guard)
        m_poly = len(_total_degree_multi_indices(3, cfg.poly_degree))
        est_r = (
            8
            if cfg.basis == "trilinear_hat"
            else max(
                3, min(m_poly, (cfg.poly_degree + 1) * (cfg.poly_degree + 2) // 2)
            )
        )
        max_bot_boxes, eff_bot_dofs = _slender_bottom_box_guard(
            surf.nodes, cfg, max(4, cfg.max_bottom_dofs // est_r)
        )

        t_tr0 = time.perf_counter()
        tree = build_occupied_box_tree(
            surf.nodes,
            spec,
            max_leaf_nodes=cfg.max_leaf_nodes,
            max_bottom_boxes=max_bot_boxes,
            max_tree_depth=cfg.max_tree_depth,
            leaf_depth=cfg.leaf_depth,
            min_coarse_levels=cfg.min_coarse_levels,
        )
        t_tree_ms = (time.perf_counter() - t_tr0) * 1e3

        ops_with_coeff: list[tuple[CompressedBBQOperator, complex]] = []
        if op_dl is not None and abs(beta_c) > 0.0:
            ops_with_coeff.append((op_dl, beta_c))
        if op_sl is not None and abs(gamma_c) > 0.0:
            ops_with_coeff.append((op_sl, gamma_c))

        # Group ALL near blocks by (target_patch, source_patch) per operator
        # so multi-strip split pairs (seam_strip_split=True) accumulate cleanly.
        near_maps: list[dict[tuple[int, int], list[CompressedBlock]]] = []
        for op_cur, _ in ops_with_coeff:
            grouped: dict[tuple[int, int], list[CompressedBlock]] = {}
            for blk in op_cur.near_blocks:
                if blk.rank > 0:
                    grouped.setdefault(
                        (int(blk.target_patch), int(blk.source_patch)), []
                    ).append(blk)
            near_maps.append(grouped)

        n_b = surf.n_b
        nodes_all = surf.nodes
        nrms_all = surf.normals
        wts_all = surf.quad_weights

        need_fine_l1 = (cfg.basis != "trilinear_hat") and cfg.smoother in (
            "overlapping_schwarz",
            "list1_strong_coupling",
            "sym_gauss_seidel",
        )

        def _build_leaf_near(
            tr: OccupiedBoxTree,
            q_list: list[np.ndarray],
            sw_p: np.ndarray,
            isw_p: np.ndarray,
            r_pad: int,
            dt_use: np.dtype[Any],
        ) -> tuple[
            np.ndarray,
            list[np.ndarray],
            dict[tuple[int, int], np.ndarray] | None,
            bool,
        ]:
            lev0 = tr.levels[0]
            n_leaves = lev0.n_boxes
            a_val: Any = (
                alpha_c
                if np.issubdtype(dt_use, np.complexfloating)
                else float(alpha_c.real)
            )
            b_val: Any = (
                beta_c
                if np.issubdtype(dt_use, np.complexfloating)
                else float(beta_c.real)
            )
            g_val: Any = (
                gamma_c
                if np.issubdtype(dt_use, np.complexfloating)
                else float(gamma_c.real)
            )

            # Group each leaf box's nodes by fine patch id
            box_patch_groups: list[
                list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]
            ] = []
            for b in range(n_leaves):
                s0, s1 = int(tr.leaf_starts[b]), int(tr.leaf_ends[b])
                orig_idx = tr.perm[s0:s1]
                p_ids = orig_idx // n_b
                loc_ids = orig_idx - p_ids * n_b
                uniq_p = np.unique(p_ids)
                groups: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
                for p in uniq_p:
                    mask = p_ids == p
                    b_pos = np.nonzero(mask)[0]
                    groups.append((int(p), b_pos, loc_ids[mask], orig_idx[mask]))
                box_patch_groups.append(groups)

            # Cache materialized full patch blocks once per (op_idx, pt, ps)
            blk_cache: dict[tuple[int, int, int], np.ndarray] = {}

            def _get_cached_near(
                op_idx: int, blks: Sequence[CompressedBlock], pt: int, ps: int
            ) -> np.ndarray:
                key = (op_idx, pt, ps)
                arr = blk_cache.get(key)
                if arr is None:
                    full = np.zeros((n_b, n_b), dtype=dt_use)
                    for blk in blks:
                        if blk.is_dense_active or blk.v_factor is None:
                            full[np.ix_(blk.row_idx, blk.col_idx)] += (
                                blk.u_factor.astype(dt_use, copy=False)
                            )
                        else:
                            v = blk.v_factor.astype(dt_use, copy=False)
                            if (
                                blk.skel_rows is not None
                                and blk.rest_rows is not None
                            ):
                                full[np.ix_(blk.skel_rows, blk.col_idx)] += v
                                if len(blk.rest_rows) > 0:
                                    full[np.ix_(blk.rest_rows, blk.col_idx)] += (
                                        blk.u_factor.astype(dt_use, copy=False) @ v
                                    )
                            else:
                                full[np.ix_(blk.row_idx, blk.col_idx)] += (
                                    blk.u_factor.astype(dt_use, copy=False) @ v
                                )
                    blk_cache[key] = full
                    arr = full
                return arr

            l1_out = np.zeros((lev0.n_list1_pairs, r_pad, r_pad), dtype=dt_use)
            d0_list: list[np.ndarray] = [
                np.zeros(
                    (
                        int(tr.leaf_ends[b] - tr.leaf_starts[b]),
                        int(tr.leaf_ends[b] - tr.leaf_starts[b]),
                    ),
                    dtype=dt_use,
                )
                for b in range(n_leaves)
            ]
            fine_l1: dict[tuple[int, int], np.ndarray] | None = (
                {} if need_fine_l1 else None
            )

            for k_p in range(lev0.n_list1_pairs):
                bt = int(lev0.list1_tgt[k_p])
                bs = int(lev0.list1_src[k_p])
                s0_t, s1_t = int(tr.leaf_starts[bt]), int(tr.leaf_ends[bt])
                s0_s, s1_s = int(tr.leaf_starts[bs]), int(tr.leaf_ends[bs])
                orig_t = tr.perm[s0_t:s1_t]
                orig_s = tr.perm[s0_s:s1_s]

                # Check if any patch pair inside (bt, bs) needs smooth far-field eval
                grp_t = box_patch_groups[bt]
                grp_s = box_patch_groups[bs]
                has_smooth = False
                for pt, _, _, _ in grp_t:
                    for ps, _, _, _ in grp_s:
                        if pt != ps and all((pt, ps) not in nm for nm in near_maps):
                            has_smooth = True
                            break
                    if has_smooth:
                        break

                if has_smooth:
                    mat = np.zeros((orig_t.size, orig_s.size), dtype=dt_use)
                    if abs(beta_c) > 0.0:
                        mat += b_val * (
                            eval_multigrid_dl_kernel(
                                nodes_all[orig_t],
                                nodes_all[orig_s],
                                nrms_all[orig_s],
                                spec,
                            )
                            * wts_all[orig_s][None, :]
                        )
                    if abs(gamma_c) > 0.0:
                        mat += g_val * (
                            eval_multigrid_sl_kernel(
                                nodes_all[orig_t], nodes_all[orig_s], spec
                            )
                            * wts_all[orig_s][None, :]
                        )
                else:
                    mat = np.zeros((orig_t.size, orig_s.size), dtype=dt_use)

                # Overwrite exact self-patch and compressed near-patch blocks
                for pt, bt_pos, pt_loc, _ in grp_t:
                    for ps, bs_pos, ps_loc, _ in grp_s:
                        if pt == ps:
                            sub = np.zeros((bt_pos.size, bs_pos.size), dtype=dt_use)
                            for op_cur, coeff in ops_with_coeff:
                                c_v: Any = (
                                    coeff
                                    if np.issubdtype(dt_use, np.complexfloating)
                                    else float(coeff.real)
                                )
                                sub += c_v * op_cur.self_blocks[pt][
                                    np.ix_(pt_loc, ps_loc)
                                ].astype(dt_use, copy=False)
                            mat[np.ix_(bt_pos, bs_pos)] = sub
                        else:
                            is_near = False
                            sub = np.zeros((bt_pos.size, bs_pos.size), dtype=dt_use)
                            for op_idx, ((_, coeff), nmap) in enumerate(
                                zip(ops_with_coeff, near_maps, strict=True)
                            ):
                                blks_pair = nmap.get((pt, ps))
                                if blks_pair:
                                    is_near = True
                                    c_v = (
                                        coeff
                                        if np.issubdtype(dt_use, np.complexfloating)
                                        else float(coeff.real)
                                    )
                                    full_b = _get_cached_near(
                                        op_idx, blks_pair, pt, ps
                                    )
                                    sub += c_v * full_b[np.ix_(pt_loc, ps_loc)]
                            if is_near:
                                mat[np.ix_(bt_pos, bs_pos)] = sub

                if bt == bs:
                    np.fill_diagonal(mat, mat.diagonal() + a_val)

                # Similarity scale W_t^{1/2} @ mat @ W_s^{-1/2}
                if cfg.use_weight_scaling:
                    mat_s = (sw_p[s0_t:s1_t, None] * mat) * isw_p[None, s0_s:s1_s]
                else:
                    mat_s = mat
                if bt == bs:
                    d0_list[bt] = mat_s
                if fine_l1 is not None:
                    fine_l1[(bt, bs)] = mat_s
                qt = q_list[bt]
                qs = q_list[bs]
                rt = qt.shape[1]
                rs = qs.shape[1]
                l1_out[k_p, :rt, :rs] = qt.T @ mat_s @ qs

            return l1_out, d0_list, fine_l1, False

        bbq_node_elem = np.arange(nodes_all.shape[0], dtype=np.int64) // n_b
        return cls._assemble_from_leaf_near_blocks(
            nodes=nodes_all,
            normals=nrms_all,
            weights=wts_all,
            spec=spec,
            alpha=alpha_c,
            beta=beta_c,
            gamma=gamma_c,
            config=cfg,
            tree=tree,
            t_tree_ms=t_tree_ms,
            leaf_near_builder=_build_leaf_near,
            is_complex=is_cplx,
            fine_matvec=fine_matvec,
            eff_max_bottom_dofs=eff_bot_dofs,
            node_elem=bbq_node_elem,
            element_neighbors=surf.touching_neighbors,
            surface_component_ids=surface_component_ids,
        )

    @classmethod
    def from_element_operator(
        cls,
        *,
        nodes: np.ndarray,
        normals: np.ndarray,
        weights: np.ndarray,
        spec: MultigridKernelSpec,
        alpha: complex | float,
        beta: complex | float,
        gamma: complex | float,
        element_offsets: np.ndarray,
        self_blocks: Sequence[np.ndarray],
        near_blocks: dict[tuple[int, int], np.ndarray],
        config: OctreeMultigridConfig | None = None,
        fine_matvec: Callable[[np.ndarray], np.ndarray] | None = None,
        delta_near_bsr: sps.bsr_matrix | None = None,
        element_neighbors: Sequence[Sequence[int]] | None = None,
        surface_component_ids: np.ndarray | None = None,
    ) -> OctreeBIEMultigrid:
        """Build :class:`OctreeBIEMultigrid` from any element-based BIE operator.

        Works identically for unstructured triangular meshes, anisotropic
        quad-patch operators, or arbitrary element discretizations without any
        surface remeshing.
        """
        cfg = OctreeMultigridConfig() if config is None else config
        alpha_c = complex(alpha)
        beta_c = complex(beta)
        gamma_c = complex(gamma)
        is_cplx = bool(
            spec.is_complex
            or alpha_c.imag != 0.0
            or beta_c.imag != 0.0
            or gamma_c.imag != 0.0
        )
        pts = np.ascontiguousarray(nodes, dtype=np.float64)
        nrms = np.ascontiguousarray(normals, dtype=np.float64)
        wts = np.ascontiguousarray(weights, dtype=np.float64)
        elem_off = np.asarray(element_offsets, dtype=np.int64)
        n_elems = int(elem_off.size - 1)
        node_elem = np.empty(pts.shape[0], dtype=np.int64)
        node_loc = np.empty(pts.shape[0], dtype=np.int64)
        for e in range(n_elems):
            e0, e1 = int(elem_off[e]), int(elem_off[e + 1])
            node_elem[e0:e1] = e
            node_loc[e0:e1] = np.arange(e1 - e0, dtype=np.int64)

        m_poly = len(_total_degree_multi_indices(spec.dim, cfg.poly_degree))
        est_r = (
            (1 << spec.dim)
            if cfg.basis == "trilinear_hat"
            else max(
                3, min(m_poly, (cfg.poly_degree + 1) * (cfg.poly_degree + 2) // 2)
            )
        )
        max_bot_boxes, eff_bot_dofs = _slender_bottom_box_guard(
            pts, cfg, max(4, cfg.max_bottom_dofs // est_r)
        )

        t_tr0 = time.perf_counter()
        tree = build_occupied_box_tree(
            pts,
            spec,
            max_leaf_nodes=cfg.max_leaf_nodes,
            max_bottom_boxes=max_bot_boxes,
            max_tree_depth=cfg.max_tree_depth,
            leaf_depth=cfg.leaf_depth,
            min_coarse_levels=cfg.min_coarse_levels,
        )
        t_tree_ms = (time.perf_counter() - t_tr0) * 1e3

        need_fine_l1 = (cfg.basis != "trilinear_hat") and cfg.smoother in (
            "overlapping_schwarz",
            "list1_strong_coupling",
            "sym_gauss_seidel",
        )

        def _build_leaf_near(
            tr: OccupiedBoxTree,
            q_list: list[np.ndarray],
            sw_p: np.ndarray,
            isw_p: np.ndarray,
            r_pad: int,
            dt_use: np.dtype[Any],
        ) -> tuple[
            np.ndarray,
            list[np.ndarray],
            dict[tuple[int, int], np.ndarray] | None,
            bool,
        ]:
            lev0 = tr.levels[0]
            n_leaves = lev0.n_boxes
            a_val: Any = (
                alpha_c
                if np.issubdtype(dt_use, np.complexfloating)
                else float(alpha_c.real)
            )
            b_val: Any = (
                beta_c
                if np.issubdtype(dt_use, np.complexfloating)
                else float(beta_c.real)
            )
            g_val: Any = (
                gamma_c
                if np.issubdtype(dt_use, np.complexfloating)
                else float(gamma_c.real)
            )

            delta_perm_csr: sps.csr_matrix | None = None
            if delta_near_bsr is not None:
                d_csr = delta_near_bsr.tocsr()
                d_perm = d_csr[tr.perm][:, tr.perm].tocsr()
                d_perm.sort_indices()
                delta_perm_csr = d_perm

            # Compiled C99+OpenMP fast path for real 3D Laplace/Yukawa/Anisotropic
            c_fam_map = {"laplace": 0, "yukawa": 1, "anisotropic_diffusion": 3}
            lib_c = (
                _get_mg_compiled_lib()
                if (
                    cfg.use_compiled_c
                    and not np.issubdtype(dt_use, np.complexfloating)
                    and spec.dim == 3
                    and spec.family in c_fam_map
                )
                else None
            )
            if lib_c is not None:
                # Build delta_perm_csr on demand from self/near blocks if absent
                if delta_perm_csr is None and n_elems > 0:
                    rows_d: list[np.ndarray] = []
                    cols_d: list[np.ndarray] = []
                    vals_d: list[np.ndarray] = []
                    for et in range(n_elems):
                        e0_t, e1_t = int(elem_off[et]), int(elem_off[et + 1])
                        xt_e = pts[e0_t:e1_t]
                        k_sm = np.zeros((e1_t - e0_t, e1_t - e0_t), dtype=np.float64)
                        if abs(beta_c) > 0.0:
                            k_sm += float(beta_c.real) * eval_multigrid_dl_kernel(
                                xt_e, xt_e, nrms[e0_t:e1_t], spec
                            )
                        if abs(gamma_c) > 0.0:
                            k_sm += float(gamma_c.real) * eval_multigrid_sl_kernel(
                                xt_e, xt_e, spec
                            )
                        diff_e = (
                            np.asarray(self_blocks[et], dtype=np.float64)
                            - k_sm * wts[e0_t:e1_t][None, :]
                        )
                        rr, cc = np.meshgrid(
                            np.arange(e0_t, e1_t, dtype=np.int32),
                            np.arange(e0_t, e1_t, dtype=np.int32),
                            indexing="ij",
                        )
                        rows_d.append(rr.ravel())
                        cols_d.append(cc.ravel())
                        vals_d.append(diff_e.ravel())
                    for (et, es), nb_blk in near_blocks.items():
                        e0_t, e1_t = int(elem_off[et]), int(elem_off[et + 1])
                        e0_s, e1_s = int(elem_off[es]), int(elem_off[es + 1])
                        xt_e = pts[e0_t:e1_t]
                        xs_e = pts[e0_s:e1_s]
                        k_sm = np.zeros((e1_t - e0_t, e1_s - e0_s), dtype=np.float64)
                        if abs(beta_c) > 0.0:
                            k_sm += float(beta_c.real) * eval_multigrid_dl_kernel(
                                xt_e, xs_e, nrms[e0_s:e1_s], spec
                            )
                        if abs(gamma_c) > 0.0:
                            k_sm += float(gamma_c.real) * eval_multigrid_sl_kernel(
                                xt_e, xs_e, spec
                            )
                        diff_e = (
                            np.asarray(nb_blk, dtype=np.float64)
                            - k_sm * wts[e0_s:e1_s][None, :]
                        )
                        rr, cc = np.meshgrid(
                            np.arange(e0_t, e1_t, dtype=np.int32),
                            np.arange(e0_s, e1_s, dtype=np.int32),
                            indexing="ij",
                        )
                        rows_d.append(rr.ravel())
                        cols_d.append(cc.ravel())
                        vals_d.append(diff_e.ravel())
                    if rows_d:
                        d_coo = sps.coo_matrix(
                            (
                                np.concatenate(vals_d),
                                (np.concatenate(rows_d), np.concatenate(cols_d)),
                            ),
                            shape=(pts.shape[0], pts.shape[0]),
                            dtype=np.float64,
                        ).tocsr()
                        d_perm2 = d_coo[tr.perm][:, tr.perm].tocsr()
                        d_perm2.sort_indices()
                        delta_perm_csr = d_perm2

                pts_p_c = pts[tr.perm]
                nrms_p_c = nrms[tr.perm]
                wts_p_c = np.ascontiguousarray(wts[tr.perm], dtype=np.float64)
                xp_c = np.ascontiguousarray(pts_p_c[:, 0], dtype=np.float64)
                yp_c = np.ascontiguousarray(pts_p_c[:, 1], dtype=np.float64)
                zp_c = np.ascontiguousarray(pts_p_c[:, 2], dtype=np.float64)
                nxp_c = np.ascontiguousarray(nrms_p_c[:, 0], dtype=np.float64)
                nyp_c = np.ascontiguousarray(nrms_p_c[:, 1], dtype=np.float64)
                nzp_c = np.ascontiguousarray(nrms_p_c[:, 2], dtype=np.float64)
                sw_c = np.ascontiguousarray(sw_p, dtype=np.float64)
                isw_c = np.ascontiguousarray(isw_p, dtype=np.float64)

                # Pack leaf Q bases flat
                q_offsets = np.zeros(n_leaves, dtype=np.int64)
                l_ranks = np.zeros(n_leaves, dtype=np.int64)
                q_parts: list[np.ndarray] = []
                q_pos = 0
                for b in range(n_leaves):
                    qb = np.ascontiguousarray(q_list[b], dtype=np.float64)
                    q_offsets[b] = q_pos
                    l_ranks[b] = int(qb.shape[1])
                    q_parts.append(qb.ravel())
                    q_pos += int(qb.size)
                q_flat = (
                    np.concatenate(q_parts)
                    if q_parts
                    else np.zeros(1, dtype=np.float64)
                )

                # Pack diagonal leaf output offsets
                leaf_ns = tr.leaf_ends - tr.leaf_starts
                diag_offsets = np.zeros(n_leaves, dtype=np.int64)
                if n_leaves > 1:
                    np.cumsum(leaf_ns[:-1] * leaf_ns[:-1], out=diag_offsets[1:])
                diag_total = int(np.sum(leaf_ns * leaf_ns))
                diag_flat = np.zeros(max(1, diag_total), dtype=np.float64)

                # Optional fine L1 output buffer for Schwarz / SGS
                fine_l1_offsets: np.ndarray | None = None
                fine_l1_flat: np.ndarray | None = None
                if need_fine_l1:
                    pair_sizes = (
                        leaf_ns[lev0.list1_tgt] * leaf_ns[lev0.list1_src]
                    ).astype(np.int64)
                    fine_l1_offsets = np.zeros(lev0.n_list1_pairs, dtype=np.int64)
                    if lev0.n_list1_pairs > 1:
                        np.cumsum(pair_sizes[:-1], out=fine_l1_offsets[1:])
                    fine_l1_flat = np.zeros(
                        max(1, int(np.sum(pair_sizes))), dtype=np.float64
                    )

                a_inv_c: np.ndarray | None = None
                aniso_pref = 0.0
                if spec.family == "anisotropic_diffusion":
                    a_inv_mat, aniso_pref = _aniso_inv_and_pref(spec)
                    a_inv_c = np.ascontiguousarray(
                        a_inv_mat.ravel(), dtype=np.float64
                    )

                has_d = 1 if delta_perm_csr is not None else 0
                d_indptr = (
                    np.ascontiguousarray(delta_perm_csr.indptr, dtype=np.int32)
                    if delta_perm_csr is not None
                    else None
                )
                d_indices = (
                    np.ascontiguousarray(delta_perm_csr.indices, dtype=np.int32)
                    if delta_perm_csr is not None
                    else None
                )
                d_data = (
                    np.ascontiguousarray(delta_perm_csr.data, dtype=np.float64)
                    if delta_perm_csr is not None
                    else None
                )

                l1_out = np.zeros(
                    (lev0.n_list1_pairs, r_pad, r_pad), dtype=np.float64
                )
                l1_t_c = np.ascontiguousarray(lev0.list1_tgt, dtype=np.int64)
                l1_s_c = np.ascontiguousarray(lev0.list1_src, dtype=np.int64)
                rc = lib_c.mg_project_leaf_list1_f64(
                    int(c_fam_map[spec.family]),
                    float(spec.param),
                    float(alpha_c.real),
                    float(beta_c.real),
                    float(gamma_c.real),
                    1 if cfg.use_weight_scaling else 0,
                    _mg_as_f64_ptr(a_inv_c),
                    float(aniso_pref),
                    int(lev0.n_list1_pairs),
                    int(r_pad),
                    _mg_as_i64_ptr(l1_t_c),
                    _mg_as_i64_ptr(l1_s_c),
                    _mg_as_i64_ptr(tr.leaf_starts),
                    _mg_as_i64_ptr(tr.leaf_ends),
                    _mg_as_f64_ptr(xp_c),
                    _mg_as_f64_ptr(yp_c),
                    _mg_as_f64_ptr(zp_c),
                    _mg_as_f64_ptr(nxp_c),
                    _mg_as_f64_ptr(nyp_c),
                    _mg_as_f64_ptr(nzp_c),
                    _mg_as_f64_ptr(wts_p_c),
                    _mg_as_f64_ptr(sw_c),
                    _mg_as_f64_ptr(isw_c),
                    _mg_as_f64_ptr(q_flat),
                    _mg_as_i64_ptr(q_offsets),
                    _mg_as_i64_ptr(l_ranks),
                    has_d,
                    _mg_as_i32_ptr(d_indptr),
                    _mg_as_i32_ptr(d_indices),
                    _mg_as_f64_ptr(d_data),
                    _mg_as_i64_ptr(diag_offsets),
                    _mg_as_f64_ptr(diag_flat),
                    1 if need_fine_l1 else 0,
                    _mg_as_i64_ptr(fine_l1_offsets),
                    _mg_as_f64_ptr(fine_l1_flat),
                    _mg_as_f64_ptr(l1_out),
                    int(cfg.n_threads),
                )
                if rc == 0:
                    d0_list_c: list[np.ndarray] = []
                    for b in range(n_leaves):
                        nb = int(leaf_ns[b])
                        o0 = int(diag_offsets[b])
                        d0_list_c.append(
                            diag_flat[o0 : o0 + nb * nb].reshape(nb, nb).copy()
                        )
                    fine_l1_c: dict[tuple[int, int], np.ndarray] | None = None
                    if (
                        need_fine_l1
                        and fine_l1_offsets is not None
                        and fine_l1_flat is not None
                    ):
                        fine_l1_c = {}
                        for k_p in range(lev0.n_list1_pairs):
                            bt = int(lev0.list1_tgt[k_p])
                            bs = int(lev0.list1_src[k_p])
                            nt_k = int(leaf_ns[bt])
                            ns_k = int(leaf_ns[bs])
                            o0 = int(fine_l1_offsets[k_p])
                            fine_l1_c[(bt, bs)] = fine_l1_flat[
                                o0 : o0 + nt_k * ns_k
                            ].reshape(nt_k, ns_k)
                    return l1_out, d0_list_c, fine_l1_c, True

            # Pure-NumPy fallback path
            box_groups: list[
                list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]
            ] = []
            if delta_perm_csr is None:
                for b in range(n_leaves):
                    s0, s1 = int(tr.leaf_starts[b]), int(tr.leaf_ends[b])
                    orig_idx = tr.perm[s0:s1]
                    e_ids = node_elem[orig_idx]
                    l_ids = node_loc[orig_idx]
                    uniq_e = np.unique(e_ids)
                    grp: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
                    for e in uniq_e:
                        mask = e_ids == e
                        grp.append(
                            (
                                int(e),
                                np.nonzero(mask)[0],
                                l_ids[mask],
                                orig_idx[mask],
                            )
                        )
                    box_groups.append(grp)

            l1_out = np.zeros((lev0.n_list1_pairs, r_pad, r_pad), dtype=dt_use)
            d0_list: list[np.ndarray] = [
                np.zeros((0, 0), dtype=dt_use) for _ in range(n_leaves)
            ]
            fine_l1: dict[tuple[int, int], np.ndarray] | None = (
                {} if need_fine_l1 else None
            )

            for k_p in range(lev0.n_list1_pairs):
                bt = int(lev0.list1_tgt[k_p])
                bs = int(lev0.list1_src[k_p])
                s0_t, s1_t = int(tr.leaf_starts[bt]), int(tr.leaf_ends[bt])
                s0_s, s1_s = int(tr.leaf_starts[bs]), int(tr.leaf_ends[bs])
                orig_t = tr.perm[s0_t:s1_t]
                orig_s = tr.perm[s0_s:s1_s]

                # Vectorized smooth baseline for the entire leaf-box pair
                mat = np.zeros((orig_t.size, orig_s.size), dtype=dt_use)
                if abs(beta_c) > 0.0:
                    mat += b_val * (
                        eval_multigrid_dl_kernel(
                            pts[orig_t], pts[orig_s], nrms[orig_s], spec
                        )
                        * wts[orig_s][None, :]
                    )
                if abs(gamma_c) > 0.0:
                    mat += g_val * (
                        eval_multigrid_sl_kernel(pts[orig_t], pts[orig_s], spec)
                        * wts[orig_s][None, :]
                    )

                if delta_perm_csr is not None:
                    mat += (
                        delta_perm_csr[s0_t:s1_t, s0_s:s1_s]
                        .toarray()
                        .astype(dt_use, copy=False)
                    )
                else:
                    # Overwrite exact self-element & touching-element blocks
                    for et, bt_pos, et_loc, _ in box_groups[bt]:
                        for es, bs_pos, es_loc, _ in box_groups[bs]:
                            if et == es:
                                mat[np.ix_(bt_pos, bs_pos)] = self_blocks[et][
                                    np.ix_(et_loc, es_loc)
                                ].astype(dt_use, copy=False)
                            else:
                                nb = near_blocks.get((et, es))
                                if nb is not None:
                                    mat[np.ix_(bt_pos, bs_pos)] = nb[
                                        np.ix_(et_loc, es_loc)
                                    ].astype(dt_use, copy=False)

                if bt == bs:
                    np.fill_diagonal(mat, mat.diagonal() + a_val)

                if cfg.use_weight_scaling:
                    mat_s = (sw_p[s0_t:s1_t, None] * mat) * isw_p[None, s0_s:s1_s]
                else:
                    mat_s = mat
                if bt == bs:
                    d0_list[bt] = mat_s
                if fine_l1 is not None:
                    fine_l1[(bt, bs)] = mat_s
                qt = q_list[bt]
                qs = q_list[bs]
                l1_out[k_p, : qt.shape[1], : qs.shape[1]] = qt.T @ mat_s @ qs

            return l1_out, d0_list, fine_l1, False

        return cls._assemble_from_leaf_near_blocks(
            nodes=pts,
            normals=nrms,
            weights=wts,
            spec=spec,
            alpha=alpha_c,
            beta=beta_c,
            gamma=gamma_c,
            config=cfg,
            tree=tree,
            t_tree_ms=t_tree_ms,
            leaf_near_builder=_build_leaf_near,
            is_complex=is_cplx,
            fine_matvec=fine_matvec,
            eff_max_bottom_dofs=eff_bot_dofs,
            node_elem=node_elem if element_neighbors is not None else None,
            element_neighbors=element_neighbors,
            surface_component_ids=surface_component_ids,
        )

    @classmethod
    def from_matrix(
        cls,
        matrix: np.ndarray,
        *,
        nodes: np.ndarray,
        normals: np.ndarray | None = None,
        weights: np.ndarray | None = None,
        spec: MultigridKernelSpec | None = None,
        alpha: complex | float = 1.0,
        beta: complex | float = 1.0,
        gamma: complex | float = 0.0,
        config: OctreeMultigridConfig | None = None,
        r_rcip_blocks: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
        element_offsets: np.ndarray | None = None,
        element_neighbors: Sequence[Sequence[int]] | None = None,
        node_neighbors: Sequence[Sequence[int]] | None = None,
        surface_component_ids: np.ndarray | None = None,
    ) -> OctreeBIEMultigrid:
        """Build :class:`OctreeBIEMultigrid` from an explicit BIE matrix.

        Supports both uncompressed graded BIE matrices and RCIP-compressed
        operators :math:`I + K_{\\circ} R_{\\mathrm{RCIP}}` in 2D and 3D.
        """
        mat = np.asarray(matrix)
        pts = np.ascontiguousarray(nodes, dtype=np.float64)
        n = int(pts.shape[0])
        if mat.shape != (n, n):
            raise ValueError(f"matrix shape {mat.shape} != ({n}, {n})")
        dim: Literal[2, 3] = 2 if pts.shape[1] == 2 else 3
        k_spec = (
            MultigridKernelSpec(family="laplace", dim=dim, param=0.0)
            if spec is None
            else spec
        )
        wts = (
            np.ones(n, dtype=np.float64)
            if weights is None
            else np.ascontiguousarray(weights, dtype=np.float64)
        )
        cfg = OctreeMultigridConfig() if config is None else config
        is_cplx = bool(np.iscomplexobj(mat) or k_spec.is_complex)

        m_poly = len(_total_degree_multi_indices(dim, cfg.poly_degree))
        est_r = max(
            2,
            min(
                m_poly,
                cfg.poly_degree + 1
                if dim == 2
                else (cfg.poly_degree + 1) * (cfg.poly_degree + 2) // 2,
            ),
        )
        max_bot_boxes = max(4, cfg.max_bottom_dofs // est_r)

        t_tr0 = time.perf_counter()
        tree = build_occupied_box_tree(
            pts,
            k_spec,
            max_leaf_nodes=cfg.max_leaf_nodes,
            max_bottom_boxes=max_bot_boxes,
            max_tree_depth=cfg.max_tree_depth,
            leaf_depth=cfg.leaf_depth,
            min_coarse_levels=cfg.min_coarse_levels,
        )
        t_tree_ms = (time.perf_counter() - t_tr0) * 1e3

        # Map optional RCIP block-diagonal operator into leaf-box slices if provided.
        # If any RCIP block spans multiple leaf boxes, preserve cross-leaf couplings
        # exactly via exact_galerkin List-2 projection of `mat`.
        r_leaf_blocks: list[np.ndarray] | None = None
        rcip_crosses_leaves = False
        if r_rcip_blocks is not None:
            node_to_leaf = np.empty(n, dtype=np.int64)
            for b in range(tree.levels[0].n_boxes):
                s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
                node_to_leaf[tree.perm[s0:s1]] = b
            for idx_arr, _ in r_rcip_blocks:
                if np.unique(node_to_leaf[idx_arr]).size > 1:
                    rcip_crosses_leaves = True
                    break
            if not rcip_crosses_leaves:
                dt_r = np.complex128 if is_cplx else np.float64
                r_full = np.eye(n, dtype=dt_r)
                for idx_arr, blk_r in r_rcip_blocks:
                    r_full[np.ix_(idx_arr, idx_arr)] = blk_r
                r_leaf_blocks = []
                for b in range(tree.levels[0].n_boxes):
                    s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
                    idx_b = tree.perm[s0:s1]
                    r_leaf_blocks.append(r_full[np.ix_(idx_b, idx_b)])

        use_exact_l2 = cfg.list2_mode == "exact_galerkin" or rcip_crosses_leaves

        need_fine_l1 = (cfg.basis != "trilinear_hat") and cfg.smoother in (
            "overlapping_schwarz",
            "list1_strong_coupling",
            "sym_gauss_seidel",
        )

        def _build_leaf_near(
            tr: OccupiedBoxTree,
            q_list: list[np.ndarray],
            sw_p: np.ndarray,
            isw_p: np.ndarray,
            r_pad: int,
            dt_use: np.dtype[Any],
        ) -> tuple[
            np.ndarray,
            list[np.ndarray],
            dict[tuple[int, int], np.ndarray] | None,
            bool,
        ]:
            lev0 = tr.levels[0]
            n_leaves = lev0.n_boxes
            l1_out = np.zeros((lev0.n_list1_pairs, r_pad, r_pad), dtype=dt_use)
            d0_list: list[np.ndarray] = [
                np.zeros((0, 0), dtype=dt_use) for _ in range(n_leaves)
            ]
            fine_l1: dict[tuple[int, int], np.ndarray] | None = (
                {} if need_fine_l1 else None
            )
            for k_p in range(lev0.n_list1_pairs):
                bt = int(lev0.list1_tgt[k_p])
                bs = int(lev0.list1_src[k_p])
                s0_t, s1_t = int(tr.leaf_starts[bt]), int(tr.leaf_ends[bt])
                s0_s, s1_s = int(tr.leaf_starts[bs]), int(tr.leaf_ends[bs])
                idx_t = tr.perm[s0_t:s1_t]
                idx_s = tr.perm[s0_s:s1_s]
                sub = mat[np.ix_(idx_t, idx_s)].astype(dt_use, copy=False)
                if cfg.use_weight_scaling:
                    sub_s = (sw_p[s0_t:s1_t, None] * sub) * isw_p[None, s0_s:s1_s]
                else:
                    sub_s = sub
                if bt == bs:
                    d0_list[bt] = sub_s
                if fine_l1 is not None:
                    fine_l1[(bt, bs)] = sub_s
                qt = q_list[bt]
                qs = q_list[bs]
                l1_out[k_p, : qt.shape[1], : qs.shape[1]] = qt.T @ sub_s @ qs
            return l1_out, d0_list, fine_l1, False

        mat_node_elem: np.ndarray | None = None
        if element_offsets is not None and element_neighbors is not None:
            e_off_m = np.asarray(element_offsets, dtype=np.int64)
            mat_node_elem = np.empty(n, dtype=np.int64)
            for e_m in range(int(e_off_m.size - 1)):
                mat_node_elem[int(e_off_m[e_m]) : int(e_off_m[e_m + 1])] = e_m

        return cls._assemble_from_leaf_near_blocks(
            nodes=pts,
            normals=normals,
            weights=wts,
            spec=k_spec,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            config=cfg,
            tree=tree,
            t_tree_ms=t_tree_ms,
            leaf_near_builder=_build_leaf_near,
            is_complex=is_cplx,
            r_rcip_leaf_blocks=r_leaf_blocks,
            exact_galerkin_matrix=mat if use_exact_l2 else None,
            fine_matvec=lambda v: mat @ v,
            node_elem=mat_node_elem,
            element_neighbors=element_neighbors,
            node_neighbors=node_neighbors,
            surface_component_ids=surface_component_ids,
        )

    @classmethod
    def from_vector_element_operator(
        cls,
        *,
        nodes: np.ndarray,
        normals: np.ndarray,
        weights: np.ndarray,
        spec: MultigridKernelSpec,
        alpha: float,
        beta: float,
        gamma: float,
        element_offsets: np.ndarray,
        self_blocks: Sequence[np.ndarray],
        near_blocks: dict[tuple[int, int], np.ndarray],
        config: OctreeMultigridConfig | None = None,
        fine_matvec: Callable[[np.ndarray], np.ndarray] | None = None,
        delta_near_bsr: sps.bsr_matrix | None = None,
        element_neighbors: Sequence[Sequence[int]] | None = None,
        surface_component_ids: np.ndarray | None = None,
        rank1_normal_alpha: float = 0.0,
        rank1_normal_vecs: np.ndarray | None = None,
    ) -> OctreeBIEMultigrid:
        """Build :class:`OctreeBIEMultigrid` for a 3D coupled vector PDE system.

        Supports 3D Stokes (Stokeslet SLP and Stresslet DLP with optional
        rank-1 normal stabilization/completion) and 3D Navier linear elasticity
        (Kelvinlet SLP and Traction DLP) using block-``3x3`` coupled DOFs per
        node and component-replicated orthonormal bases :math:`I_3 \\otimes Q_B`
        (or coupled :math:`S_{BB}`-Cholesky energy-orthonormal bases when
        ``energy_orthonormal=True``).
        """
        if not spec.is_vector:
            raise ValueError(
                "from_vector_element_operator requires spec.family in "
                f"{sorted(_VECTOR_MG_FAMILIES)}, got {spec.family!r}"
            )
        cfg = OctreeMultigridConfig() if config is None else config
        pts = np.ascontiguousarray(nodes, dtype=np.float64)
        nrms = np.ascontiguousarray(normals, dtype=np.float64)
        wts = np.ascontiguousarray(weights, dtype=np.float64)
        n_nodes = int(pts.shape[0])
        elem_off = np.asarray(element_offsets, dtype=np.int64)
        n_elems = int(elem_off.size - 1)
        node_elem = np.empty(n_nodes, dtype=np.int64)
        node_loc = np.empty(n_nodes, dtype=np.int64)
        for e in range(n_elems):
            e0, e1 = int(elem_off[e]), int(elem_off[e + 1])
            node_elem[e0:e1] = e
            node_loc[e0:e1] = np.arange(e1 - e0, dtype=np.int64)

        m_poly = len(_total_degree_multi_indices(3, cfg.poly_degree))
        est_r_vec = 3 * max(
            3, min(m_poly, (cfg.poly_degree + 1) * (cfg.poly_degree + 2) // 2)
        )
        max_bot_boxes, eff_bot_dofs = _slender_bottom_box_guard(
            pts, cfg, max(4, (cfg.max_bottom_dofs * 3) // est_r_vec)
        )
        eff_bot_dofs = max(eff_bot_dofs, 3 * cfg.max_bottom_dofs)

        t_tr0 = time.perf_counter()
        tree = build_occupied_box_tree(
            pts,
            spec,
            max_leaf_nodes=cfg.max_leaf_nodes,
            max_bottom_boxes=max_bot_boxes,
            max_tree_depth=cfg.max_tree_depth,
            leaf_depth=cfg.leaf_depth,
            min_coarse_levels=cfg.min_coarse_levels,
        )
        t_tree_ms = (time.perf_counter() - t_tr0) * 1e3

        need_fine_l1 = cfg.smoother in (
            "overlapping_schwarz",
            "list1_strong_coupling",
            "sym_gauss_seidel",
        )
        vec_fam_code = 0 if spec.family == "stokes" else 1
        mu_val = (
            float(spec.viscosity)
            if spec.family == "stokes"
            else float(spec.shear_modulus)
        )
        nu_val = float(spec.poisson_ratio)
        r1_alpha = float(rank1_normal_alpha)
        # Normal rank-1 vector: n_i * w_i in unscaled or n_i * sqrt(w_i) in scaled
        # Pass unscaled n_i * w_i (or per-component normal vectors) so
        # _assemble_from_leaf_near_blocks handles List-2 rank-1 identically.
        if rank1_normal_vecs is not None and abs(r1_alpha) > 0.0:
            r1_vecs_use: np.ndarray | None = np.asarray(
                rank1_normal_vecs, dtype=np.float64
            )
            if r1_vecs_use.ndim == 1:
                r1_vecs_use = r1_vecs_use[None, :]
        elif abs(r1_alpha) > 0.0:
            r1_vecs_use = (nrms * wts[:, None]).reshape(1, 3 * n_nodes)
        else:
            r1_vecs_use = None
        use_c_r1 = (
            r1_vecs_use is not None
            and r1_vecs_use.shape[0] == 1
            and rank1_normal_vecs is None
        )
        r1_unweighted: np.ndarray | None = None
        if r1_vecs_use is not None and abs(r1_alpha) > 0.0:
            w_rep_all = np.repeat(np.maximum(wts, 1e-30), 3)
            r1_unweighted = r1_vecs_use / w_rep_all[None, :]

        def _build_leaf_near(
            tr: OccupiedBoxTree,
            q_list: list[np.ndarray],
            sw_p: np.ndarray,
            isw_p: np.ndarray,
            r_pad: int,
            dt_use: np.dtype[Any],
        ) -> tuple[
            np.ndarray,
            list[np.ndarray],
            dict[tuple[int, int], np.ndarray] | None,
            bool,
        ]:
            lev0 = tr.levels[0]
            n_leaves = lev0.n_boxes
            c_rng = np.arange(3, dtype=np.int64)
            dof_perm = np.ascontiguousarray(
                (3 * tr.perm[:, None] + c_rng[None, :]).ravel(),
                dtype=np.int64,
            )

            delta_perm_csr: sps.csr_matrix | None = None
            if delta_near_bsr is not None:
                d_csr = delta_near_bsr.tocsr()
                d_perm = d_csr[dof_perm][:, dof_perm].tocsr()
                d_perm.sort_indices()
                delta_perm_csr = d_perm

            lib_c = (
                _get_mg_compiled_lib()
                if (cfg.use_compiled_c and delta_perm_csr is not None)
                else None
            )
            if lib_c is not None:
                pts_p_c = np.ascontiguousarray(pts[tr.perm], dtype=np.float64)
                nrms_p_c = np.ascontiguousarray(nrms[tr.perm], dtype=np.float64)
                wts_p_c = np.ascontiguousarray(wts[tr.perm], dtype=np.float64)
                sw_c = np.ascontiguousarray(sw_p, dtype=np.float64)
                isw_c = np.ascontiguousarray(isw_p, dtype=np.float64)

                # Extract scalar Q_sc (n_loc, r_sc) from Q_vec = Q_sc kron I_3
                q_offsets = np.zeros(n_leaves, dtype=np.int64)
                l_ranks = np.zeros(n_leaves, dtype=np.int64)
                q_parts: list[np.ndarray] = []
                q_pos = 0
                for b in range(n_leaves):
                    qb_vec = q_list[b]
                    qb_sc = np.ascontiguousarray(
                        qb_vec[0::3, 0::3], dtype=np.float64
                    )
                    q_offsets[b] = q_pos
                    l_ranks[b] = int(qb_vec.shape[1])
                    q_parts.append(qb_sc.ravel())
                    q_pos += int(qb_sc.size)
                q_flat = (
                    np.concatenate(q_parts)
                    if q_parts
                    else np.zeros(1, dtype=np.float64)
                )

                leaf_ns3 = 3 * (tr.leaf_ends - tr.leaf_starts)
                diag_offsets = np.zeros(n_leaves, dtype=np.int64)
                if n_leaves > 1:
                    np.cumsum(
                        leaf_ns3[:-1] * leaf_ns3[:-1], out=diag_offsets[1:]
                    )
                diag_total = int(np.sum(leaf_ns3 * leaf_ns3))
                diag_flat = np.zeros(max(1, diag_total), dtype=np.float64)

                fine_l1_offsets: np.ndarray | None = None
                fine_l1_flat: np.ndarray | None = None
                if need_fine_l1:
                    pair_sizes = (
                        leaf_ns3[lev0.list1_tgt] * leaf_ns3[lev0.list1_src]
                    ).astype(np.int64)
                    fine_l1_offsets = np.zeros(
                        lev0.n_list1_pairs, dtype=np.int64
                    )
                    if lev0.n_list1_pairs > 1:
                        np.cumsum(pair_sizes[:-1], out=fine_l1_offsets[1:])
                    fine_l1_flat = np.zeros(
                        max(1, int(np.sum(pair_sizes))), dtype=np.float64
                    )

                assert delta_perm_csr is not None
                d_indptr = np.ascontiguousarray(
                    delta_perm_csr.indptr, dtype=np.int32
                )
                d_indices = np.ascontiguousarray(
                    delta_perm_csr.indices, dtype=np.int32
                )
                d_data = np.ascontiguousarray(
                    delta_perm_csr.data, dtype=np.float64
                )

                l1_out = np.zeros(
                    (lev0.n_list1_pairs, r_pad, r_pad), dtype=np.float64
                )
                l1_t_c = np.ascontiguousarray(lev0.list1_tgt, dtype=np.int64)
                l1_s_c = np.ascontiguousarray(lev0.list1_src, dtype=np.int64)
                rc = lib_c.mg_project_vec_leaf_list1_f64(
                    int(vec_fam_code),
                    float(mu_val),
                    float(nu_val),
                    float(alpha),
                    float(beta),
                    float(gamma),
                    float(r1_alpha if use_c_r1 else 0.0),
                    1 if cfg.use_weight_scaling else 0,
                    int(lev0.n_list1_pairs),
                    int(r_pad),
                    _mg_as_i64_ptr(l1_t_c),
                    _mg_as_i64_ptr(l1_s_c),
                    _mg_as_i64_ptr(tr.leaf_starts),
                    _mg_as_i64_ptr(tr.leaf_ends),
                    _mg_as_f64_ptr(pts_p_c),
                    _mg_as_f64_ptr(nrms_p_c),
                    _mg_as_f64_ptr(wts_p_c),
                    _mg_as_f64_ptr(sw_c),
                    _mg_as_f64_ptr(isw_c),
                    _mg_as_f64_ptr(q_flat),
                    _mg_as_i64_ptr(q_offsets),
                    _mg_as_i64_ptr(l_ranks),
                    1,
                    _mg_as_i32_ptr(d_indptr),
                    _mg_as_i32_ptr(d_indices),
                    _mg_as_f64_ptr(d_data),
                    _mg_as_i64_ptr(diag_offsets),
                    _mg_as_f64_ptr(diag_flat),
                    1 if need_fine_l1 else 0,
                    _mg_as_i64_ptr(fine_l1_offsets),
                    _mg_as_f64_ptr(fine_l1_flat),
                    _mg_as_f64_ptr(l1_out),
                    int(cfg.n_threads),
                )
                if rc == 0:
                    d0_list_c: list[np.ndarray] = []
                    for b in range(n_leaves):
                        nb3 = int(leaf_ns3[b])
                        o0 = int(diag_offsets[b])
                        d0_list_c.append(
                            diag_flat[o0 : o0 + nb3 * nb3]
                            .reshape(nb3, nb3)
                            .copy()
                        )
                    fine_l1_c: dict[tuple[int, int], np.ndarray] | None = None
                    if (
                        need_fine_l1
                        and fine_l1_offsets is not None
                        and fine_l1_flat is not None
                    ):
                        fine_l1_c = {}
                        for k_p in range(lev0.n_list1_pairs):
                            bt = int(lev0.list1_tgt[k_p])
                            bs = int(lev0.list1_src[k_p])
                            nt3 = int(leaf_ns3[bt])
                            ns3 = int(leaf_ns3[bs])
                            o0 = int(fine_l1_offsets[k_p])
                            fine_l1_c[(bt, bs)] = fine_l1_flat[
                                o0 : o0 + nt3 * ns3
                            ].reshape(nt3, ns3)
                    # Add multi-component rank-1 normal completion when not inline
                    if (
                        r1_unweighted is not None
                        and not use_c_r1
                        and abs(r1_alpha) > 0.0
                    ):
                        sw_dof_p = np.repeat(sw_p, 3)
                        w_dof_p = np.repeat(wts[tr.perm], 3)
                        r1_u_p = r1_unweighted[:, dof_perm]
                        r1_t_l: list[np.ndarray] = []
                        r1_s_l: list[np.ndarray] = []
                        r1_qt_l: list[np.ndarray] = []
                        r1_qs_l: list[np.ndarray] = []
                        for b in range(n_leaves):
                            ds0 = int(3 * tr.leaf_starts[b])
                            ds1 = int(3 * tr.leaf_ends[b])
                            if cfg.use_weight_scaling:
                                vt_b = r1_u_p[:, ds0:ds1] * sw_dof_p[None, ds0:ds1]
                                vs_b = vt_b
                            else:
                                vt_b = r1_u_p[:, ds0:ds1]
                                vs_b = r1_u_p[:, ds0:ds1] * w_dof_p[None, ds0:ds1]
                            r1_t_l.append(vt_b)
                            r1_s_l.append(vs_b)
                            r1_qt_l.append(vt_b @ q_list[b])
                            r1_qs_l.append(vs_b @ q_list[b])
                            d0_list_c[b] = d0_list_c[b] + r1_alpha * (
                                vt_b.T @ vs_b
                            )
                        for k_p in range(lev0.n_list1_pairs):
                            bt = int(lev0.list1_tgt[k_p])
                            bs = int(lev0.list1_src[k_p])
                            rt_b = int(q_list[bt].shape[1])
                            rs_b = int(q_list[bs].shape[1])
                            l1_out[k_p, :rt_b, :rs_b] += r1_alpha * (
                                r1_qt_l[bt].T @ r1_qs_l[bs]
                            )
                            if fine_l1_c is not None:
                                fine_l1_c[(bt, bs)] = fine_l1_c[
                                    (bt, bs)
                                ] + r1_alpha * (r1_t_l[bt].T @ r1_s_l[bs])
                    return l1_out, d0_list_c, fine_l1_c, True

            # Pure-NumPy fallback path
            l1_out = np.zeros((lev0.n_list1_pairs, r_pad, r_pad), dtype=dt_use)
            d0_list: list[np.ndarray] = [
                np.zeros((0, 0), dtype=dt_use) for _ in range(n_leaves)
            ]
            fine_l1: dict[tuple[int, int], np.ndarray] | None = (
                {} if need_fine_l1 else None
            )
            r1_p = None if r1_vecs_use is None else r1_vecs_use[:, dof_perm]
            for k_p in range(lev0.n_list1_pairs):
                bt = int(lev0.list1_tgt[k_p])
                bs = int(lev0.list1_src[k_p])
                s0_t, s1_t = int(tr.leaf_starts[bt]), int(tr.leaf_ends[bt])
                s0_s, s1_s = int(tr.leaf_starts[bs]), int(tr.leaf_ends[bs])
                orig_t = tr.perm[s0_t:s1_t]
                orig_s = tr.perm[s0_s:s1_s]
                nt_b, ns_b = int(orig_t.size), int(orig_s.size)

                sub_t = np.zeros((nt_b, ns_b, 3, 3), dtype=np.float64)
                if abs(beta) > 0.0:
                    sub_t += float(beta) * (
                        eval_multigrid_vec_dl_kernel(
                            pts[orig_t], pts[orig_s], nrms[orig_s], spec
                        )
                        * wts[None, orig_s, None, None]
                    )
                if abs(gamma) > 0.0:
                    sub_t += float(gamma) * (
                        eval_multigrid_vec_sl_kernel(
                            pts[orig_t], pts[orig_s], spec
                        )
                        * wts[None, orig_s, None, None]
                    )
                mat = sub_t.transpose(0, 2, 1, 3).reshape(3 * nt_b, 3 * ns_b)
                if delta_perm_csr is not None:
                    mat += delta_perm_csr[
                        3 * s0_t : 3 * s1_t, 3 * s0_s : 3 * s1_s
                    ].toarray()
                if r1_p is not None and abs(r1_alpha) > 0.0:
                    # r1_p stores n_i*w_i; divide target by w_t for n_t*(n_s w_s)^T
                    wt_rep = np.repeat(wts[orig_t], 3)
                    vt = r1_p[:, 3 * s0_t : 3 * s1_t] / np.maximum(
                        wt_rep[None, :], 1e-30
                    )
                    vs = r1_p[:, 3 * s0_s : 3 * s1_s]
                    mat += r1_alpha * (vt.T @ vs)
                if bt == bs:
                    np.fill_diagonal(mat, mat.diagonal() + float(alpha))
                if cfg.use_weight_scaling:
                    sw_t_v = np.repeat(sw_p[s0_t:s1_t], 3)
                    isw_s_v = np.repeat(isw_p[s0_s:s1_s], 3)
                    mat_s = sw_t_v[:, None] * mat * isw_s_v[None, :]
                else:
                    mat_s = mat
                if bt == bs:
                    d0_list[bt] = mat_s
                if fine_l1 is not None:
                    fine_l1[(bt, bs)] = mat_s
                qt = q_list[bt]
                qs = q_list[bs]
                l1_out[k_p, : qt.shape[1], : qs.shape[1]] = qt.T @ mat_s @ qs
            return l1_out, d0_list, fine_l1, False

        # r1_unweighted was already computed above
        return cls._assemble_from_leaf_near_blocks(
            nodes=pts,
            normals=nrms,
            weights=wts,
            spec=spec,
            alpha=float(alpha),
            beta=float(beta),
            gamma=float(gamma),
            config=cfg,
            tree=tree,
            t_tree_ms=t_tree_ms,
            leaf_near_builder=_build_leaf_near,
            is_complex=False,
            fine_matvec=fine_matvec,
            rank1_stab_vec=r1_unweighted,
            rank1_stab_alpha=r1_alpha,
            eff_max_bottom_dofs=eff_bot_dofs,
            node_elem=node_elem if element_neighbors is not None else None,
            element_neighbors=element_neighbors,
            surface_component_ids=surface_component_ids,
        )

    @classmethod
    def auto(
        cls,
        op: Any,
        *,
        operator_order: OperatorOrder | None = None,
        n_threads: int = 0,
        use_compiled_c: bool = True,
        poly_degree: int = 2,
        max_leaf_nodes: int = 64,
        max_bottom_dofs: int = 512,
        min_coarse_levels: int = 2,
    ) -> OctreeBIEMultigrid:
        """Build :class:`OctreeBIEMultigrid` using ONE fixed zero-knob rule.

        Automatically detects the pseudodifferential operator order
        :math:`2s \\in \\{-1, 0, +1\\}` from ``op`` (unless explicitly given in
        ``operator_order``), selects the deterministic configuration from
        :func:`auto_multigrid_config`, and constructs the multilevel
        preconditioner without any per-geometry or per-PDE hand tuning.

        Parameters
        ----------
        op:
            Any supported BIE operator (:class:`TriangularSurfaceBIEOperator`,
            :class:`TriangularHypersingularBIEOperator`,
            :class:`TriangularVectorSurfaceBIEOperator`,
            :class:`AnisotropicPatchBIEOperator`, or
            :class:`~volumential.fmm.fast_surface_bie.CompiledSurfaceBIEOperator`).
        operator_order:
            Optional explicit operator order override in ``{-1, 0, +1}``.
        n_threads:
            OpenMP thread count (``0`` uses runtime default).
        use_compiled_c:
            Enable compiled C99+OpenMP leaf setup kernels when available.
        poly_degree:
            Polynomial basis degree for ``box_legendre`` orders (default ``2``).
        max_leaf_nodes:
            Target fine nodes per occupied leaf box (default ``64``).
        max_bottom_dofs:
            Bottom dense LU/pinv DOF cap (default ``512``).
        min_coarse_levels:
            Minimum coarse box levels (default ``2``).
        """
        if operator_order is None:
            if isinstance(op, TriangularHypersingularBIEOperator):
                order: OperatorOrder = 1
            elif (
                hasattr(op, "alpha")
                and hasattr(op, "beta")
                and hasattr(op, "gamma")
                and abs(complex(op.alpha)) == 0.0
                and abs(complex(op.beta)) == 0.0
                and abs(complex(op.gamma)) > 0.0
            ):
                order = -1
            else:
                order = 0
        else:
            order = operator_order

        n_nodes_op = int(
            getattr(op, "n_nodes", getattr(op, "n_dofs", 1024))
        )
        n_comp_op = int(
            getattr(getattr(op, "spec", None), "n_components", 1)
        )
        est_leaf_boxes = max(1, n_nodes_op // max(max_leaf_nodes, 2))
        est_r_box = 6 * n_comp_op
        est_levs = max(
            int(min_coarse_levels),
            1
            + max(
                0,
                math.ceil(
                    math.log(
                        max(
                            1.0,
                            (est_leaf_boxes * est_r_box)
                            / max(float(max_bottom_dofs), 1.0),
                        )
                    )
                    / math.log(4.0)
                ),
            ),
        )
        spec_op = getattr(op, "spec", None)
        fam_op = getattr(spec_op, "family", "")
        is_non_normal = bool(
            getattr(op, "is_complex", False)
            or fam_op in ("helmholtz", "stokes", "navier_elasticity")
        )
        cfg = auto_multigrid_config(
            order,
            n_levels_est=est_levs,
            is_non_normal=is_non_normal,
            poly_degree=poly_degree,
            max_leaf_nodes=max_leaf_nodes,
            max_bottom_dofs=max_bottom_dofs,
            min_coarse_levels=min_coarse_levels,
            use_compiled_c=use_compiled_c,
            n_threads=n_threads,
        )
        if hasattr(op, "build_multigrid"):
            return op.build_multigrid(cfg)
        if hasattr(op, "op_dl") or hasattr(op, "op_sl"):
            return cls.from_compressed_bbq(
                alpha=getattr(op, "alpha", -0.5),
                op_dl=getattr(op, "op_dl", None),
                op_sl=getattr(op, "op_sl", None),
                beta=getattr(op, "beta", 1.0),
                gamma=getattr(op, "gamma", 0.0),
                config=cfg,
                fine_matvec=getattr(op, "matvec", None),
            )
        raise TypeError(
            f"Unsupported operator type for OctreeBIEMultigrid.auto: {type(op)!r}"
        )


# ---------------------------------------------------------------------------
# 5. Unified Right-Preconditioned GMRES Solver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OctreeMGResult:
    """Result and timing breakdown from :func:`solve_bie_gmres_mg`."""

    converged: bool
    n_iterations: int
    final_rel_residual: float
    precond_setup_ms: float
    gmres_solve_ms: float
    total_ms: float
    precond_apply_ms: float
    n_matvecs: int
    residual_history: tuple[float, ...]
    solution: np.ndarray


def solve_bie_gmres_mg(
    matvec: Callable[[np.ndarray], np.ndarray],
    rhs: np.ndarray,
    *,
    preconditioner: Any | None = None,
    tol: float = 1e-10,
    restart: int = 50,
    maxiter: int = 200,
) -> OctreeMGResult:
    """Solve any linear BIE system via right-preconditioned GMRES.

    Monitors the true unpreconditioned relative residual
    :math:`\\|b - A x\\|_2 / \\|b\\|_2` identically for unpreconditioned and
    preconditioned solves.
    """
    b_raw = np.asarray(rhs).ravel()
    n = int(b_raw.size)
    op_owner = getattr(matvec, "__self__", None)
    is_cplx = bool(
        np.iscomplexobj(b_raw)
        or getattr(op_owner, "is_complex", False)
        or (
            preconditioner is not None
            and getattr(preconditioner, "is_complex", False)
        )
    )
    if not is_cplx and op_owner is None and n > 0:
        # Probe operator output dtype on a zero vector when matvec is a raw callable
        probe = np.asarray(matvec(np.zeros(n, dtype=np.float64)))
        is_cplx = bool(np.iscomplexobj(probe))
    dt = np.dtype(np.complex128 if is_cplx else np.float64)
    b = np.ascontiguousarray(b_raw, dtype=dt)
    b_norm = max(float(np.linalg.norm(b)), 1e-30)

    if preconditioner is not None and hasattr(preconditioner, "reset_timers"):
        preconditioner.reset_timers()

    n_mv = [0]

    def _mv(v: np.ndarray) -> np.ndarray:
        n_mv[0] += 1
        if preconditioner is not None:
            res = np.asarray(matvec(preconditioner.apply(v)))
        else:
            res = np.asarray(matvec(v))
        if np.iscomplexobj(res) and not is_cplx:
            raise TypeError(
                "Operator returned complex output during a real-valued GMRES solve"
            )
        return res.astype(dt, copy=False)

    linop_cls: Any = LinearOperator
    linop = linop_cls((n, n), matvec=_mv, dtype=dt)
    history: list[float] = []

    def _cb(pr_norm: float) -> None:
        history.append(float(pr_norm))

    t0 = time.perf_counter()
    y_sol, info = gmres(
        linop,
        b,
        rtol=float(tol),
        atol=0.0,
        restart=min(int(restart), n),
        maxiter=int(maxiter),
        callback=_cb,
        callback_type="pr_norm",
    )
    if preconditioner is not None:
        x_sol = np.asarray(preconditioner.apply(y_sol), dtype=dt)
    else:
        x_sol = np.asarray(y_sol, dtype=dt)
    gmres_ms = (time.perf_counter() - t0) * 1e3

    precond_apply_ms = (
        float(getattr(preconditioner, "total_apply_ms", 0.0))
        if preconditioner is not None
        else 0.0
    )
    precond_setup_ms = (
        float(preconditioner.stats.total_setup_ms)
        if preconditioner is not None and hasattr(preconditioner, "stats")
        else 0.0
    )

    r_true = b - np.asarray(matvec(x_sol))
    final_rel = float(np.linalg.norm(r_true) / b_norm)
    return OctreeMGResult(
        converged=(int(info) == 0 and final_rel <= max(10.0 * tol, 1e-13)),
        n_iterations=len(history),
        final_rel_residual=final_rel,
        precond_setup_ms=precond_setup_ms,
        gmres_solve_ms=float(gmres_ms),
        total_ms=float(precond_setup_ms + gmres_ms),
        precond_apply_ms=precond_apply_ms,
        n_matvecs=int(n_mv[0]),
        residual_history=tuple(history),
        solution=x_sol,
    )


def solve_bie_pcg_mg(
    matvec: Callable[[np.ndarray], np.ndarray],
    rhs: np.ndarray,
    *,
    preconditioner: OctreeBIEMultigrid | Any | None = None,
    weights: np.ndarray | None = None,
    tol: float = 1e-10,
    maxiter: int = 400,
) -> OctreeMGResult:
    """Solve an SPD first-kind BIE system via Preconditioned Conjugate Gradient.

    Supports both Euclidean-SPD systems (``weights=None``, e.g. Galerkin
    hypersingular :math:`N` or pre-scaled :math:`\\tilde{S}`) and
    :math:`W`-self-adjoint Nystr\\\"om operators (pass quadrature ``weights`` to
    solve the algebraically equivalent Euclidean-SPD system
    :math:`\\tilde{A} \\tilde{x} = \\tilde{b}` with
    :math:`\\tilde{A} = W^{1/2} A W^{-1/2}` using
    :meth:`OctreeBIEMultigrid.apply_scaled`).

    Monitors the true unscaled relative residual :math:`\\|b - A x\\|_2 / \\|b\\|_2`.
    """
    b = np.ascontiguousarray(np.asarray(rhs, dtype=np.float64).ravel())
    n = int(b.size)
    b_norm = max(float(np.linalg.norm(b)), 1e-30)

    if preconditioner is not None and hasattr(preconditioner, "reset_timers"):
        preconditioner.reset_timers()

    use_w = weights is not None
    if use_w:
        assert weights is not None
        sw = np.sqrt(
            np.maximum(np.asarray(weights, dtype=np.float64).ravel(), 1e-30)
        )
        isw = 1.0 / sw
        b_tilde = sw * b
    else:
        sw = None
        isw = None
        b_tilde = b

    b_tilde_norm = max(float(np.linalg.norm(b_tilde)), 1e-30)
    n_mv = [0]

    def _apply_a_tilde(v: np.ndarray) -> np.ndarray:
        n_mv[0] += 1
        if use_w:
            assert sw is not None and isw is not None
            return sw * np.asarray(matvec(isw * v), dtype=np.float64)
        return np.asarray(matvec(v), dtype=np.float64)

    def _apply_m_tilde(v: np.ndarray) -> np.ndarray:
        if preconditioner is None:
            return v.copy()
        if use_w and hasattr(preconditioner, "apply_scaled"):
            return np.asarray(preconditioner.apply_scaled(v), dtype=np.float64)
        return np.asarray(preconditioner.apply(v), dtype=np.float64)

    t0 = time.perf_counter()
    x_t = np.zeros(n, dtype=np.float64)
    r_t = b_tilde.copy()
    z_t = _apply_m_tilde(r_t)
    p_t = z_t.copy()
    rz = float(np.dot(r_t, z_t))
    history: list[float] = []
    converged = False

    if float(np.linalg.norm(r_t)) / b_tilde_norm <= tol:
        converged = True
    else:
        for _it in range(int(maxiter)):
            ap_t = _apply_a_tilde(p_t)
            pap = float(np.dot(p_t, ap_t))
            if not math.isfinite(pap) or pap <= 0.0:
                break
            alpha_k = rz / pap
            x_t = x_t + alpha_k * p_t
            r_t = r_t - alpha_k * ap_t
            rel_res = float(np.linalg.norm(r_t)) / b_tilde_norm
            history.append(rel_res)
            if rel_res <= tol:
                converged = True
                break
            z_t = _apply_m_tilde(r_t)
            rz_new = float(np.dot(r_t, z_t))
            if not math.isfinite(rz_new) or abs(rz) <= 1e-300:
                break
            beta_k = rz_new / rz
            p_t = z_t + beta_k * p_t
            rz = rz_new

    x_sol = (isw * x_t) if (use_w and isw is not None) else x_t
    solve_ms = (time.perf_counter() - t0) * 1e3

    precond_apply_ms = (
        float(getattr(preconditioner, "total_apply_ms", 0.0))
        if preconditioner is not None
        else 0.0
    )
    precond_setup_ms = (
        float(preconditioner.stats.total_setup_ms)
        if preconditioner is not None and hasattr(preconditioner, "stats")
        else 0.0
    )
    r_true = b - np.asarray(matvec(x_sol), dtype=np.float64)
    final_rel = float(np.linalg.norm(r_true) / b_norm)
    return OctreeMGResult(
        converged=bool(converged and final_rel <= max(20.0 * tol, 1e-12)),
        n_iterations=len(history),
        final_rel_residual=final_rel,
        precond_setup_ms=precond_setup_ms,
        gmres_solve_ms=float(solve_ms),
        total_ms=float(precond_setup_ms + solve_ms),
        precond_apply_ms=precond_apply_ms,
        n_matvecs=int(n_mv[0]),
        residual_history=tuple(history),
        solution=x_sol,
    )


# ---------------------------------------------------------------------------
# 6. Unstructured Triangular Surface Meshes & High-Order Duffy BIE Operator
# ---------------------------------------------------------------------------


def _triangle_dunavant_rule(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Return symmetric Gauss quadrature ``(uv, weights)`` on reference triangle.

    Reference triangle is ``{(u, v) : u >= 0, v >= 0, u + v <= 1}`` with area
    ``0.5``; returned weights sum to ``0.5``.
    """
    if order == 1:
        return np.array([[1.0 / 3.0, 1.0 / 3.0]], dtype=np.float64), np.array(
            [0.5], dtype=np.float64
        )
    if order == 2:
        a = 1.0 / 6.0
        b = 2.0 / 3.0
        uv = np.array([[a, a], [b, a], [a, b]], dtype=np.float64)
        w = np.full(3, 1.0 / 6.0, dtype=np.float64)
        return uv, w
    if order == 4:
        a1 = 0.44594849091596489
        b1 = 1.0 - 2.0 * a1
        w1 = 0.22338158967801147 * 0.5
        a2 = 0.09157621350977074
        b2 = 1.0 - 2.0 * a2
        w2 = 0.10995174365532187 * 0.5
        uv = np.array(
            [[a1, a1], [b1, a1], [a1, b1], [a2, a2], [b2, a2], [a2, b2]],
            dtype=np.float64,
        )
        w = np.array([w1, w1, w1, w2, w2, w2], dtype=np.float64)
        return uv, w
    raise ValueError(
        f"Unsupported triangle quadrature order: {order!r} (use 1, 2, or 4)"
    )


def _triangle_duffy_self_nodes(
    u0: float, v0: float, n_gl: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build 3-subtriangle Duffy singular quadrature around ``(u0, v0)``.

    Splits the reference triangle ``(0,0)-(1,0)-(0,1)`` into 3 sub-triangles
    meeting at ``(u0, v0)`` and applies Duffy collapse on each sub-triangle so
    ``1/r`` singularities become smooth bounded integrands.
    """
    t, w = leggauss(n_gl)
    s = 0.5 * (t + 1.0)
    ws = 0.5 * w
    ss, tt = np.meshgrid(s, s, indexing="ij")
    ww = (ws[:, None] * ws[None, :]).ravel()
    sf = ss.ravel()
    tf = tt.ravel()

    verts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    p0 = np.array([u0, v0], dtype=np.float64)
    uv_parts: list[np.ndarray] = []
    w_parts: list[np.ndarray] = []
    for k in range(3):
        va = verts[k]
        vb = verts[(k + 1) % 3]
        # Area Jacobian |det([va - p0, vb - p0])|
        da = va - p0
        db = vb - p0
        jac = abs(float(da[0] * db[1] - da[1] * db[0]))
        if jac < 1e-15:
            continue
        # Duffy map: p(s, t) = p0 + s * ((1 - t) * da + t * db), dA = jac * s ds dt
        uv_k = p0[None, :] + sf[:, None] * (
            (1.0 - tf)[:, None] * da[None, :] + tf[:, None] * db[None, :]
        )
        w_k = (jac * sf) * ww
        uv_parts.append(uv_k)
        w_parts.append(w_k)
    return np.vstack(uv_parts), np.concatenate(w_parts)


def _triangle_lagrange_eval(uv_nodes: np.ndarray, uv_eval: np.ndarray) -> np.ndarray:
    """Evaluate 2D Lagrange basis for 1-, 3-, or 6-node reference triangle."""
    n_n = uv_nodes.shape[0]
    u = uv_eval[:, 0]
    v = uv_eval[:, 1]
    if n_n == 1:
        return np.ones((uv_eval.shape[0], 1), dtype=np.float64)
    if n_n == 3:
        v_n = np.column_stack([np.ones(3), uv_nodes[:, 0], uv_nodes[:, 1]])
        v_e = np.column_stack([np.ones_like(u), u, v])
        return np.linalg.solve(v_n.T, v_e.T).T
    if n_n == 6:
        un = uv_nodes[:, 0]
        vn = uv_nodes[:, 1]
        v_n = np.column_stack([np.ones(6), un, vn, un * un, un * vn, vn * vn])
        v_e = np.column_stack([np.ones_like(u), u, v, u * u, u * v, v * v])
        return np.linalg.solve(v_n.T, v_e.T).T
    raise ValueError(f"Unsupported triangle node count: {n_n}")


@dataclass(frozen=True)
class TriangularSurfaceMesh:
    """Unstructured curved/projected triangular 3D surface mesh.

    Stores triangle vertices, connectivity, exact smooth surface projection
    callable, quadrature nodes, outward unit normals, area weights, and
    touching-triangle adjacency lists.
    """

    name: str
    vertices: np.ndarray
    triangles: np.ndarray
    quad_order: int
    ref_uv: np.ndarray
    ref_weights: np.ndarray
    nodes: np.ndarray
    normals: np.ndarray
    quad_weights: np.ndarray
    touching_neighbors: tuple[tuple[int, ...], ...]
    eval_curved_tri: Callable[
        [int, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]
    ]

    @property
    def n_triangles(self) -> int:
        """Number of surface triangles."""
        return int(self.triangles.shape[0])

    @property
    def n_q(self) -> int:
        """Number of quadrature nodes per triangle."""
        return int(self.ref_uv.shape[0])

    @property
    def n_nodes(self) -> int:
        """Total number of surface quadrature nodes."""
        return int(self.nodes.shape[0])

    @property
    def mean_tri_h(self) -> float:
        """Mean characteristic triangle diameter ``sqrt(2 * area_mean)``."""
        area = float(np.sum(self.quad_weights))
        return math.sqrt(2.0 * area / max(self.n_triangles, 1))


def _build_touching_tri_neighbors(
    triangles: np.ndarray,
) -> tuple[tuple[int, ...], ...]:
    """Return touching (vertex- or edge-sharing) neighbors per triangle."""
    n_tri = int(triangles.shape[0])
    v_to_tris: dict[int, list[int]] = {}
    for t_idx in range(n_tri):
        for v in triangles[t_idx]:
            v_to_tris.setdefault(int(v), []).append(t_idx)
    neigh: list[tuple[int, ...]] = []
    for t_idx in range(n_tri):
        s: set[int] = set()
        for v in triangles[t_idx]:
            s.update(v_to_tris[int(v)])
        s.discard(t_idx)
        neigh.append(tuple(sorted(s)))
    return tuple(neigh)


def make_icosphere_tri_mesh(
    subdivisions: int = 2,
    *,
    quad_order: int = 4,
    axes: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> TriangularSurfaceMesh:
    """Build an unstructured subdivided icosphere (or ellipsoid) triangular mesh.

    Projects every quadrature point radially onto the exact ellipsoid surface
    ``(x/a)^2 + (y/b)^2 + (z/c)^2 = 1`` with exact analytic surface Jacobian
    and outward unit normal, giving high-order geometric accuracy.
    """
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    verts = np.array(
        [
            [-1, phi, 0],
            [1, phi, 0],
            [-1, -phi, 0],
            [1, -phi, 0],
            [0, -1, phi],
            [0, 1, phi],
            [0, -1, -phi],
            [0, 1, -phi],
            [phi, 0, -1],
            [phi, 0, 1],
            [-phi, 0, -1],
            [-phi, 0, 1],
        ],
        dtype=np.float64,
    )
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    tris = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=np.int64,
    )

    for _ in range(int(subdivisions)):
        v_list = list(verts)
        mid_cache: dict[tuple[int, int], int] = {}

        def _mid(
            i: int,
            j: int,
            _v_list: list[np.ndarray] = v_list,
            _mid_cache: dict[tuple[int, int], int] = mid_cache,
        ) -> int:
            key = (i, j) if i < j else (j, i)
            if key not in _mid_cache:
                m = 0.5 * (_v_list[i] + _v_list[j])
                m = m / np.linalg.norm(m)
                _mid_cache[key] = len(_v_list)
                _v_list.append(m)
            return _mid_cache[key]

        new_tris: list[list[int]] = []
        for a, b, c in tris:
            ab = _mid(int(a), int(b))
            bc = _mid(int(b), int(c))
            ca = _mid(int(c), int(a))
            new_tris.append([int(a), ab, ca])
            new_tris.append([int(b), bc, ab])
            new_tris.append([int(c), ca, bc])
            new_tris.append([ab, bc, ca])
        verts = np.asarray(v_list, dtype=np.float64)
        tris = np.asarray(new_tris, dtype=np.int64)

    # Ensure every triangle is oriented outward
    for t_idx in range(tris.shape[0]):
        v0, v1, v2 = verts[tris[t_idx]]
        if float(np.dot(np.cross(v1 - v0, v2 - v0), v0 + v1 + v2)) < 0.0:
            tris[t_idx, 1], tris[t_idx, 2] = tris[t_idx, 2], tris[t_idx, 1]

    ax = np.asarray(axes, dtype=np.float64)
    unit_verts = verts.copy()
    phys_verts = verts * ax[None, :]

    def _eval_tri(
        t_idx: int, uv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        v0, v1, v2 = unit_verts[tris[t_idx]]
        e1 = v1 - v0
        e2 = v2 - v0
        u = uv[:, 0:1]
        v = uv[:, 1:2]
        p = v0[None, :] + u * e1[None, :] + v * e2[None, :]
        r = np.linalg.norm(p, axis=1, keepdims=True)
        q = p / r
        # Exact tangent derivatives d(q)/du, d(q)/dv on unit sphere, then scale by ax
        dq_du = (
            e1[None, :] - q * np.sum(q * e1[None, :], axis=1, keepdims=True)
        ) / r
        dq_dv = (
            e2[None, :] - q * np.sum(q * e2[None, :], axis=1, keepdims=True)
        ) / r
        x_phys = q * ax[None, :]
        dx_du = dq_du * ax[None, :]
        dx_dv = dq_dv * ax[None, :]
        cr = np.cross(dx_du, dx_dv)
        jac = np.linalg.norm(cr, axis=1)
        nrm = cr / jac[:, None]
        return x_phys, nrm, jac

    ref_uv, ref_w = _triangle_dunavant_rule(quad_order)
    n_t = tris.shape[0]
    n_q = ref_uv.shape[0]
    nodes = np.empty((n_t * n_q, 3), dtype=np.float64)
    normals = np.empty((n_t * n_q, 3), dtype=np.float64)
    weights = np.empty(n_t * n_q, dtype=np.float64)
    for t_idx in range(n_t):
        x_t, n_t_arr, j_t = _eval_tri(t_idx, ref_uv)
        sl = slice(t_idx * n_q, (t_idx + 1) * n_q)
        nodes[sl] = x_t
        normals[sl] = n_t_arr
        weights[sl] = j_t * ref_w

    return TriangularSurfaceMesh(
        name=f"icosphere_sub{subdivisions}_q{quad_order}_ax{axes[0]:g}_{axes[1]:g}_{axes[2]:g}",
        vertices=phys_verts,
        triangles=tris,
        quad_order=quad_order,
        ref_uv=ref_uv,
        ref_weights=ref_w,
        nodes=nodes,
        normals=normals,
        quad_weights=weights,
        touching_neighbors=_build_touching_tri_neighbors(tris),
        eval_curved_tri=_eval_tri,
    )


def make_triangulated_wavy_torus_mesh(
    n_u: int = 12,
    n_v: int = 8,
    *,
    quad_order: int = 4,
    major_radius: float = 1.0,
    minor_radius: float = 0.45,
    wave_amp: float = 0.06,
    wave_m: int = 3,
    wave_n: int = 2,
    jitter: float = 0.12,
    seed: int = 7,
) -> TriangularSurfaceMesh:
    """Build an unstructured jittered triangulated wavy torus surface mesh.

    Evaluates exact analytic surface coordinates, normals, and Jacobians on
    each parameter-space triangle so the triangulated surface is smooth to
    machine precision while having non-uniform unstructured triangle shapes.
    """
    rng = np.random.default_rng(seed)
    du = 2.0 * math.pi / float(n_u)
    dv = 2.0 * math.pi / float(n_v)
    u_grid = np.arange(n_u, dtype=np.float64)[:, None] * du
    v_grid = np.arange(n_v, dtype=np.float64)[None, :] * dv
    u_pts = np.broadcast_to(u_grid, (n_u, n_v)).copy()
    v_pts = np.broadcast_to(v_grid, (n_u, n_v)).copy()
    if jitter > 0.0:
        u_pts += rng.uniform(-jitter * du, jitter * du, size=(n_u, n_v))
        v_pts += rng.uniform(-jitter * dv, jitter * dv, size=(n_u, n_v))

    def _torus_map(
        theta: np.ndarray, phi: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r_loc = minor_radius + wave_amp * np.cos(wave_m * theta + wave_n * phi)
        dr_dt = -wave_amp * wave_m * np.sin(wave_m * theta + wave_n * phi)
        dr_dp = -wave_amp * wave_n * np.sin(wave_m * theta + wave_n * phi)

        ct, st = np.cos(theta), np.sin(theta)
        cp, sp = np.cos(phi), np.sin(phi)
        rad = major_radius + r_loc * cp
        drad_dt = dr_dt * cp
        drad_dp = dr_dp * cp - r_loc * sp

        x = rad * ct
        y = rad * st
        z = r_loc * sp
        pts_3d = np.column_stack([x, y, z])

        dx_dt = np.column_stack(
            [drad_dt * ct - rad * st, drad_dt * st + rad * ct, dr_dt * sp]
        )
        dx_dp = np.column_stack(
            [drad_dp * ct, drad_dp * st, dr_dp * sp + r_loc * cp]
        )
        return pts_3d, dx_dt, dx_dp

    verts_uv = np.column_stack([u_pts.ravel(), v_pts.ravel()])
    verts_3d, _, _ = _torus_map(verts_uv[:, 0], verts_uv[:, 1])

    # Alternating-diagonal triangles with per-triangle periodic wrap shifts
    tri_list: list[list[int]] = []
    tri_uv_corners: list[np.ndarray] = []
    for i in range(n_u):
        i_next = (i + 1) % n_u
        u_wrap = 2.0 * math.pi if i_next == 0 else 0.0
        for j in range(n_v):
            j_next = (j + 1) % n_v
            v_wrap = 2.0 * math.pi if j_next == 0 else 0.0
            i00 = i * n_v + j
            i10 = i_next * n_v + j
            i11 = i_next * n_v + j_next
            i01 = i * n_v + j_next
            p00 = np.array([u_pts[i, j], v_pts[i, j]])
            p10 = np.array([u_pts[i_next, j] + u_wrap, v_pts[i_next, j]])
            p11 = np.array(
                [u_pts[i_next, j_next] + u_wrap, v_pts[i_next, j_next] + v_wrap]
            )
            p01 = np.array([u_pts[i, j_next], v_pts[i, j_next] + v_wrap])
            if (i + j) % 2 == 0:
                tri_list.append([i00, i10, i11])
                tri_uv_corners.append(np.vstack([p00, p10, p11]))
                tri_list.append([i00, i11, i01])
                tri_uv_corners.append(np.vstack([p00, p11, p01]))
            else:
                tri_list.append([i00, i10, i01])
                tri_uv_corners.append(np.vstack([p00, p10, p01]))
                tri_list.append([i10, i11, i01])
                tri_uv_corners.append(np.vstack([p10, p11, p01]))

    tris = np.asarray(tri_list, dtype=np.int64)
    uv_corners = np.asarray(tri_uv_corners, dtype=np.float64)

    def _eval_tri(
        t_idx: int, uv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c0, c1, c2 = uv_corners[t_idx]
        e1 = c1 - c0
        e2 = c2 - c0
        tp = c0[None, :] + uv[:, 0:1] * e1[None, :] + uv[:, 1:2] * e2[None, :]
        pts_3d, dx_dt, dx_dp = _torus_map(tp[:, 0], tp[:, 1])
        dx_du = e1[0] * dx_dt + e1[1] * dx_dp
        dx_dv = e2[0] * dx_dt + e2[1] * dx_dp
        # Torus (theta, phi): dx_dt x dx_dp points inward; flip to outward
        cr = np.cross(dx_dv, dx_du)
        jac = np.linalg.norm(cr, axis=1)
        nrm = cr / jac[:, None]
        return pts_3d, nrm, jac

    # Ensure normal sign is outward by testing enclosed volume
    ref_uv, ref_w = _triangle_dunavant_rule(quad_order)
    n_t = tris.shape[0]
    n_q = ref_uv.shape[0]
    nodes = np.empty((n_t * n_q, 3), dtype=np.float64)
    normals = np.empty((n_t * n_q, 3), dtype=np.float64)
    weights = np.empty(n_t * n_q, dtype=np.float64)
    for t_idx in range(n_t):
        x_t, n_t_arr, j_t = _eval_tri(t_idx, ref_uv)
        sl = slice(t_idx * n_q, (t_idx + 1) * n_q)
        nodes[sl] = x_t
        normals[sl] = n_t_arr
        weights[sl] = j_t * ref_w

    vol_sign = float(np.sum(np.sum(nodes * normals, axis=1) * weights))
    if vol_sign < 0.0:
        normals = -normals
        orig_eval = _eval_tri

        def _eval_tri_flipped(
            t_idx: int, uv: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            p, n, j = orig_eval(t_idx, uv)
            return p, -n, j

        eval_fn = _eval_tri_flipped
    else:
        eval_fn = _eval_tri

    return TriangularSurfaceMesh(
        name=f"tri_wavy_torus_{n_u}x{n_v}_q{quad_order}",
        vertices=verts_3d,
        triangles=tris,
        quad_order=quad_order,
        ref_uv=ref_uv,
        ref_weights=ref_w,
        nodes=nodes,
        normals=normals,
        quad_weights=weights,
        touching_neighbors=_build_touching_tri_neighbors(tris),
        eval_curved_tri=eval_fn,
    )


def _translate_tri_mesh(
    mesh: TriangularSurfaceMesh,
    shift: np.ndarray,
    *,
    name: str | None = None,
) -> TriangularSurfaceMesh:
    """Return a rigidly translated copy of a :class:`TriangularSurfaceMesh`."""
    sh = np.asarray(shift, dtype=np.float64).reshape(3)
    base_eval = mesh.eval_curved_tri

    def _eval_shifted(
        t_idx: int, uv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p, n, j = base_eval(t_idx, uv)
        return p + sh[None, :], n, j

    return TriangularSurfaceMesh(
        name=mesh.name if name is None else name,
        vertices=mesh.vertices + sh[None, :],
        triangles=mesh.triangles.copy(),
        quad_order=mesh.quad_order,
        ref_uv=mesh.ref_uv,
        ref_weights=mesh.ref_weights,
        nodes=mesh.nodes + sh[None, :],
        normals=mesh.normals.copy(),
        quad_weights=mesh.quad_weights.copy(),
        touching_neighbors=mesh.touching_neighbors,
        eval_curved_tri=_eval_shifted,
    )


def combine_tri_meshes(
    meshes: Sequence[TriangularSurfaceMesh],
    *,
    name: str = "combined_tri_mesh",
) -> TriangularSurfaceMesh:
    """Combine multiple disjoint :class:`TriangularSurfaceMesh` components."""
    if not meshes:
        raise ValueError("meshes must be non-empty")
    q_order = meshes[0].quad_order
    ref_uv = meshes[0].ref_uv
    ref_w = meshes[0].ref_weights
    for m in meshes[1:]:
        if m.quad_order != q_order:
            raise ValueError("All meshes must share the same quad_order")

    verts_list: list[np.ndarray] = []
    tris_list: list[np.ndarray] = []
    nodes_list: list[np.ndarray] = []
    nrms_list: list[np.ndarray] = []
    wts_list: list[np.ndarray] = []
    touch_list: list[tuple[int, ...]] = []
    tri_bounds: list[int] = [0]
    v_off = 0
    t_off = 0
    for m in meshes:
        verts_list.append(m.vertices)
        tris_list.append(m.triangles + v_off)
        nodes_list.append(m.nodes)
        nrms_list.append(m.normals)
        wts_list.append(m.quad_weights)
        for nb in m.touching_neighbors:
            touch_list.append(tuple(int(j + t_off) for j in nb))
        v_off += int(m.vertices.shape[0])
        t_off += m.n_triangles
        tri_bounds.append(t_off)

    bounds_arr = np.asarray(tri_bounds, dtype=np.int64)
    eval_fns = tuple(m.eval_curved_tri for m in meshes)

    def _eval_combined(
        t_idx: int, uv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        comp = int(np.searchsorted(bounds_arr, t_idx, side="right")) - 1
        return eval_fns[comp](t_idx - int(bounds_arr[comp]), uv)

    return TriangularSurfaceMesh(
        name=name,
        vertices=np.vstack(verts_list),
        triangles=np.vstack(tris_list),
        quad_order=q_order,
        ref_uv=ref_uv,
        ref_weights=ref_w,
        nodes=np.vstack(nodes_list),
        normals=np.vstack(nrms_list),
        quad_weights=np.concatenate(wts_list),
        touching_neighbors=tuple(touch_list),
        eval_curved_tri=_eval_combined,
    )


def make_two_spheres_tri_mesh(
    gap: float = 1e-2,
    *,
    subdivisions: int = 2,
    quad_order: int = 4,
    radius: float = 1.0,
) -> TriangularSurfaceMesh:
    """Build two close-to-touching curved spheres with exact surface *gap*."""
    if gap <= 0.0:
        raise ValueError(f"gap must be > 0, got {gap!r}")
    base = make_icosphere_tri_mesh(
        subdivisions=subdivisions,
        quad_order=quad_order,
        axes=(radius, radius, radius),
    )
    dz = radius + 0.5 * float(gap)
    s1 = _translate_tri_mesh(base, np.array([0.0, 0.0, -dz]))
    s2 = _translate_tri_mesh(base, np.array([0.0, 0.0, +dz]))
    return combine_tri_meshes(
        [s1, s2], name=f"two_spheres_gap{gap:g}_sub{subdivisions}_q{quad_order}"
    )


def make_two_wavy_tori_tri_mesh(
    gap: float = 1e-2,
    *,
    n_u: int = 12,
    n_v: int = 8,
    quad_order: int = 4,
    major_radius: float = 1.0,
    minor_radius: float = 0.40,
    wave_amp: float = 0.04,
) -> TriangularSurfaceMesh:
    """Build two close-to-touching stacked curved wavy tori separated by *gap*."""
    if gap <= 0.0:
        raise ValueError(f"gap must be > 0, got {gap!r}")
    base = make_triangulated_wavy_torus_mesh(
        n_u=n_u,
        n_v=n_v,
        quad_order=quad_order,
        major_radius=major_radius,
        minor_radius=minor_radius,
        wave_amp=wave_amp,
        jitter=0.08,
    )
    # Exact analytical max |z| on the wavy torus is minor_radius + wave_amp
    z_max = float(minor_radius + wave_amp)
    dz = z_max + 0.5 * float(gap)
    t1 = _translate_tri_mesh(base, np.array([0.0, 0.0, -dz]))
    t2 = _translate_tri_mesh(base, np.array([0.0, 0.0, +dz]))
    return combine_tri_meshes(
        [t1, t2], name=f"two_wavy_tori_gap{gap:g}_{n_u}x{n_v}_q{quad_order}"
    )


def _build_ring_unit_sphere_triangulation(
    n_z: int, n_theta: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build outward-oriented unit-sphere triangulation with ``n_z`` bands."""
    if n_z < 3 or n_theta < 4:
        raise ValueError("n_z >= 3 and n_theta >= 4 are required")
    # Uniform z-bands with cosine-tapered polar spacing for well-shaped triangles
    s_grid = np.linspace(0.0, 1.0, n_z + 1)
    # Blend linear z and cosine-clustered z so tips stay resolved
    z_vals = 0.65 * np.cos(math.pi * s_grid) + 0.35 * (1.0 - 2.0 * s_grid)
    z_vals = np.clip(z_vals, -1.0, 1.0)
    z_vals[0] = 1.0
    z_vals[-1] = -1.0

    verts_l: list[np.ndarray] = [np.array([0.0, 0.0, 1.0], dtype=np.float64)]
    for k in range(1, n_z):
        zk = float(z_vals[k])
        rk = math.sqrt(max(1.0 - zk * zk, 0.0))
        phi_off = 0.5 * (2.0 * math.pi / n_theta) if (k % 2 == 1) else 0.0
        for j in range(n_theta):
            phi = phi_off + 2.0 * math.pi * j / n_theta
            verts_l.append(
                np.array(
                    [rk * math.cos(phi), rk * math.sin(phi), zk],
                    dtype=np.float64,
                )
            )
    verts_l.append(np.array([0.0, 0.0, -1.0], dtype=np.float64))
    verts = np.asarray(verts_l, dtype=np.float64)
    south_id = len(verts_l) - 1

    def _ring_id(band: int, j: int) -> int:
        return 1 + (band - 1) * n_theta + (j % n_theta)

    tris_l: list[list[int]] = []
    # North pole cap
    for j in range(n_theta):
        tris_l.append([0, _ring_id(1, j), _ring_id(1, j + 1)])
    # Interior bands
    for k in range(1, n_z - 1):
        for j in range(n_theta):
            a0 = _ring_id(k, j)
            a1 = _ring_id(k, j + 1)
            b0 = _ring_id(k + 1, j)
            b1 = _ring_id(k + 1, j + 1)
            if k % 2 == 1:
                tris_l.append([a0, b0, a1])
                tris_l.append([a1, b0, b1])
            else:
                tris_l.append([a0, b0, b1])
                tris_l.append([a0, b1, a1])
    # South pole cap
    for j in range(n_theta):
        tris_l.append([south_id, _ring_id(n_z - 1, j + 1), _ring_id(n_z - 1, j)])

    tris = np.asarray(tris_l, dtype=np.int64)
    # Guarantee outward orientation on unit sphere
    for t_idx in range(tris.shape[0]):
        v0, v1, v2 = verts[tris[t_idx]]
        if float(np.dot(np.cross(v1 - v0, v2 - v0), v0 + v1 + v2)) < 0.0:
            tris[t_idx, 1], tris[t_idx, 2] = tris[t_idx, 2], tris[t_idx, 1]
    return verts, tris


def make_prolate_spheroid_tri_mesh(
    aspect_ratio: float = 30.0,
    *,
    n_z: int | None = None,
    n_theta: int = 12,
    quad_order: int = 4,
    half_length: float = 1.0,
    tilt_deg: float = 0.0,
) -> TriangularSurfaceMesh:
    """Build a well-proportioned curved triangular prolate spheroid mesh.

    Constructs ``(x/a)^2 + (y/a)^2 + (z/c)^2 = 1`` with ``c = half_length``
    and ``a = half_length / aspect_ratio`` using exact radial sphere-to-spheroid
    projection on every triangle (zero polar coordinate singularities), with an
    optional rigid 3D rotation by ``tilt_deg`` degrees so the axis is not
    aligned with Cartesian octree planes.
    """
    if aspect_ratio < 1.0:
        raise ValueError(f"aspect_ratio must be >= 1, got {aspect_ratio!r}")
    c_len = float(half_length)
    a_rad = c_len / float(aspect_ratio)
    nz = (
        max(12, min(64, round(4.0 * math.sqrt(float(aspect_ratio)) + 8.0)))
        if n_z is None
        else int(n_z)
    )
    unit_verts, tris = _build_ring_unit_sphere_triangulation(nz, int(n_theta))
    ax = np.array([a_rad, a_rad, c_len], dtype=np.float64)

    # Optional rigid Rodrigues rotation around normalized (1, 0.7, 0) axis
    if abs(float(tilt_deg)) > 0.0:
        ang = math.radians(float(tilt_deg))
        k_ax = np.array([1.0, 0.7, 0.0], dtype=np.float64)
        k_ax /= float(np.linalg.norm(k_ax))
        kx, ky, kz = float(k_ax[0]), float(k_ax[1]), float(k_ax[2])
        k_mat = np.array(
            [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64
        )
        rot = (
            np.eye(3, dtype=np.float64)
            + math.sin(ang) * k_mat
            + (1.0 - math.cos(ang)) * (k_mat @ k_mat)
        )
    else:
        rot = None

    phys_verts = unit_verts * ax[None, :]
    if rot is not None:
        phys_verts = phys_verts @ rot.T

    def _eval_tri(
        t_idx: int, uv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        v0, v1, v2 = unit_verts[tris[t_idx]]
        e1 = v1 - v0
        e2 = v2 - v0
        p = v0[None, :] + uv[:, 0:1] * e1[None, :] + uv[:, 1:2] * e2[None, :]
        r = np.linalg.norm(p, axis=1, keepdims=True)
        q = p / r
        dq_du = (
            e1[None, :] - q * np.sum(q * e1[None, :], axis=1, keepdims=True)
        ) / r
        dq_dv = (
            e2[None, :] - q * np.sum(q * e2[None, :], axis=1, keepdims=True)
        ) / r
        x_phys = q * ax[None, :]
        dx_du = dq_du * ax[None, :]
        dx_dv = dq_dv * ax[None, :]
        cr = np.cross(dx_du, dx_dv)
        jac = np.linalg.norm(cr, axis=1)
        nrm = cr / jac[:, None]
        if rot is not None:
            x_phys = x_phys @ rot.T
            nrm = nrm @ rot.T
        return x_phys, nrm, jac

    ref_uv, ref_w = _triangle_dunavant_rule(quad_order)
    n_t = tris.shape[0]
    n_q = ref_uv.shape[0]
    nodes = np.empty((n_t * n_q, 3), dtype=np.float64)
    normals = np.empty((n_t * n_q, 3), dtype=np.float64)
    weights = np.empty(n_t * n_q, dtype=np.float64)
    for t_idx in range(n_t):
        x_t, n_t_arr, j_t = _eval_tri(t_idx, ref_uv)
        sl = slice(t_idx * n_q, (t_idx + 1) * n_q)
        nodes[sl] = x_t
        normals[sl] = n_t_arr
        weights[sl] = j_t * ref_w

    return TriangularSurfaceMesh(
        name=f"prolate_spheroid_ar{aspect_ratio:g}_{nz}x{n_theta}_q{quad_order}",
        vertices=phys_verts,
        triangles=tris,
        quad_order=quad_order,
        ref_uv=ref_uv,
        ref_weights=ref_w,
        nodes=nodes,
        normals=normals,
        quad_weights=weights,
        touching_neighbors=_build_touching_tri_neighbors(tris),
        eval_curved_tri=_eval_tri,
    )


def make_twisted_ribbon_tri_mesh(
    *,
    length_to_width: float = 30.0,
    width_to_thickness: float = 10.0,
    bend: float = 0.25,
    twist_rad: float = 0.75 * math.pi,
    n_z: int = 36,
    n_theta: int = 12,
    quad_order: int = 4,
    half_length: float = 1.0,
) -> TriangularSurfaceMesh:
    """Build a smooth closed bent & twisted non-circular flat ribbon surface mesh.

    Maps the unit sphere through an exact :math:`C^\\infty` global diffeomorphism
    with non-circular elliptical cross-section (``width_to_thickness`` aspect),
    axial twist ``twist_rad``, and 3D centerline bend ``bend``.
    """
    c_len = float(half_length)
    a_w = c_len / float(length_to_width)
    b_t = a_w / float(width_to_thickness)
    unit_verts, tris = _build_ring_unit_sphere_triangulation(int(n_z), int(n_theta))

    def _map_and_jacobian(
        q: np.ndarray, dq_du: np.ndarray, dq_dv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        qx, qy, qz = q[:, 0], q[:, 1], q[:, 2]
        x0 = a_w * qx
        y0 = b_t * qy
        z0 = c_len * qz
        psi = twist_rad * qz
        cp = np.cos(psi)
        sp = np.sin(psi)
        x1 = x0 * cp - y0 * sp
        y1 = x0 * sp + y0 * cp
        bx = bend * c_len * np.cos(0.5 * math.pi * qz)
        by = 0.35 * bend * c_len * np.sin(math.pi * qz)
        pts_3d = np.column_stack([x1 + bx, y1 + by, z0])

        # Exact directional derivatives via chain rule
        dbx_dqz = -0.5 * math.pi * bend * c_len * np.sin(0.5 * math.pi * qz)
        dby_dqz = 0.35 * math.pi * bend * c_len * np.cos(math.pi * qz)
        dx1_dqz = twist_rad * (-x0 * sp - y0 * cp)
        dy1_dqz = twist_rad * (x0 * cp - y0 * sp)

        def _dphi(dq: np.ndarray) -> np.ndarray:
            dqx, dqy, dqz = dq[:, 0], dq[:, 1], dq[:, 2]
            dx = a_w * cp * dqx - b_t * sp * dqy + (dx1_dqz + dbx_dqz) * dqz
            dy = a_w * sp * dqx + b_t * cp * dqy + (dy1_dqz + dby_dqz) * dqz
            dz = c_len * dqz
            return np.column_stack([dx, dy, dz])

        return pts_3d, _dphi(dq_du), _dphi(dq_dv)

    def _eval_tri(
        t_idx: int, uv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        v0, v1, v2 = unit_verts[tris[t_idx]]
        e1 = v1 - v0
        e2 = v2 - v0
        p = v0[None, :] + uv[:, 0:1] * e1[None, :] + uv[:, 1:2] * e2[None, :]
        r = np.linalg.norm(p, axis=1, keepdims=True)
        q = p / r
        dq_du = (
            e1[None, :] - q * np.sum(q * e1[None, :], axis=1, keepdims=True)
        ) / r
        dq_dv = (
            e2[None, :] - q * np.sum(q * e2[None, :], axis=1, keepdims=True)
        ) / r
        x_phys, dx_du, dx_dv = _map_and_jacobian(q, dq_du, dq_dv)
        cr = np.cross(dx_du, dx_dv)
        jac = np.linalg.norm(cr, axis=1)
        nrm = cr / jac[:, None]
        return x_phys, nrm, jac

    z_dummy = np.zeros_like(unit_verts)
    phys_verts, _, _ = _map_and_jacobian(unit_verts, z_dummy, z_dummy)
    ref_uv, ref_w = _triangle_dunavant_rule(quad_order)
    n_t = tris.shape[0]
    n_q = ref_uv.shape[0]
    nodes = np.empty((n_t * n_q, 3), dtype=np.float64)
    normals = np.empty((n_t * n_q, 3), dtype=np.float64)
    weights = np.empty(n_t * n_q, dtype=np.float64)
    for t_idx in range(n_t):
        x_t, n_t_arr, j_t = _eval_tri(t_idx, ref_uv)
        sl = slice(t_idx * n_q, (t_idx + 1) * n_q)
        nodes[sl] = x_t
        normals[sl] = n_t_arr
        weights[sl] = j_t * ref_w

    return TriangularSurfaceMesh(
        name=(
            f"twisted_ribbon_{length_to_width:g}x{width_to_thickness:g}"
            f"_{n_z}x{n_theta}_q{quad_order}"
        ),
        vertices=phys_verts,
        triangles=tris,
        quad_order=quad_order,
        ref_uv=ref_uv,
        ref_weights=ref_w,
        nodes=nodes,
        normals=normals,
        quad_weights=weights,
        touching_neighbors=_build_touching_tri_neighbors(tris),
        eval_curved_tri=_eval_tri,
    )


def make_two_fiber_bundle_tri_mesh(
    *,
    aspect_ratio: float = 30.0,
    gap: float = 1e-2,
    n_z: int = 28,
    n_theta: int = 10,
    quad_order: int = 4,
    half_length: float = 1.0,
) -> TriangularSurfaceMesh:
    """Build a 2-fiber close-to-touching slender prolate bundle mesh."""
    if gap <= 0.0:
        raise ValueError(f"gap must be > 0, got {gap!r}")
    a_rad = float(half_length) / float(aspect_ratio)
    fiber = make_prolate_spheroid_tri_mesh(
        aspect_ratio=aspect_ratio,
        n_z=n_z,
        n_theta=n_theta,
        quad_order=quad_order,
        half_length=half_length,
    )
    dx = a_rad + 0.5 * float(gap)
    f1 = _translate_tri_mesh(fiber, np.array([-dx, 0.0, 0.0]))
    f2 = _translate_tri_mesh(fiber, np.array([+dx, 0.0, 0.0]))
    return combine_tri_meshes(
        [f1, f2],
        name=(
            f"two_fiber_bundle_ar{aspect_ratio:g}_gap{gap:g}"
            f"_{n_z}x{n_theta}_q{quad_order}"
        ),
    )


def make_three_spheres_tri_mesh(
    gap: float = 1e-2,
    *,
    subdivisions: int = 2,
    quad_order: int = 4,
    radius: float = 1.0,
    angle_deg: float = 17.0,
) -> TriangularSurfaceMesh:
    """Build three close-to-touching curved spheres in an equilateral triple kiss.

    Places three curved spheres of radius ``radius`` at the vertices of an
    equilateral triangle with exact pairwise surface-to-surface separation
    ``gap``, forming a :math:`120^\\circ` triple junction rotated by
    ``angle_deg`` so octree split planes do not artificially bisect the gap.
    """
    if gap <= 0.0:
        raise ValueError(f"gap must be > 0, got {gap!r}")
    if radius <= 0.0:
        raise ValueError(f"radius must be > 0, got {radius!r}")
    base = make_icosphere_tri_mesh(
        subdivisions=subdivisions,
        quad_order=quad_order,
        axes=(radius, radius, radius),
    )
    circum_r = (2.0 * float(radius) + float(gap)) / math.sqrt(3.0)
    ang0 = math.radians(float(angle_deg))
    spheres = [
        _translate_tri_mesh(
            base,
            np.array(
                [
                    circum_r * math.cos(ang0 + 2.0 * math.pi * k / 3.0),
                    circum_r * math.sin(ang0 + 2.0 * math.pi * k / 3.0),
                    0.0,
                ],
                dtype=np.float64,
            ),
        )
        for k in range(3)
    ]
    return combine_tri_meshes(
        spheres,
        name=f"three_spheres_gap{gap:g}_sub{subdivisions}_q{quad_order}",
    )


def make_concentric_shells_tri_mesh(
    radii: Sequence[float] = (1.0, 1.02, 1.04),
    *,
    subdivisions: int = 2,
    quad_order: int = 4,
    axes_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> TriangularSurfaceMesh:
    """Build concentric nested curved shells sharing identical outward normals.

    Constructs ``len(radii)`` nested spherical or ellipsoidal shells with
    outward unit normals (:math:`\\mathbf{n}_i \\cdot \\mathbf{n}_j = +1` across
    shells), providing a direct stress test where binary normal-hemisphere
    splitting detects zero splits while topology-general local-sheet splitting
    separates every shell cleanly.
    """
    r_vals = [float(r) for r in radii]
    if len(r_vals) < 2:
        raise ValueError(f"radii must contain at least 2 shells, got {radii!r}")
    if any(r <= 0.0 for r in r_vals):
        raise ValueError(f"all shell radii must be > 0, got {radii!r}")
    if len(set(r_vals)) != len(r_vals):
        raise ValueError(f"shell radii must be distinct, got {radii!r}")
    ax0, ax1, ax2 = (float(a) for a in axes_scale)
    if ax0 <= 0.0 or ax1 <= 0.0 or ax2 <= 0.0:
        raise ValueError(f"axes_scale entries must be > 0, got {axes_scale!r}")
    shells = [
        make_icosphere_tri_mesh(
            subdivisions=subdivisions,
            quad_order=quad_order,
            axes=(r * ax0, r * ax1, r * ax2),
        )
        for r in r_vals
    ]
    r_tag = "_".join(f"{r:g}" for r in r_vals)
    return combine_tri_meshes(
        shells,
        name=f"concentric_shells_{r_tag}_sub{subdivisions}_q{quad_order}",
    )


def make_three_fiber_bundle_tri_mesh(
    *,
    aspect_ratio: float = 30.0,
    gap: float = 1e-2,
    n_z: int = 20,
    n_theta: int = 8,
    quad_order: int = 4,
    half_length: float = 1.0,
    angle_deg: float = 17.0,
) -> TriangularSurfaceMesh:
    """Build a 3-fiber close-to-touching slender bundle in an equilateral trio.

    Arranges three curved prolate spheroids of aspect ratio ``aspect_ratio``
    in an equilateral triangle with exact equatorial pairwise separation
    ``gap``, forming a slender :math:`120^\\circ` triple-fiber bundle.
    """
    if gap <= 0.0:
        raise ValueError(f"gap must be > 0, got {gap!r}")
    if aspect_ratio < 1.0:
        raise ValueError(f"aspect_ratio must be >= 1, got {aspect_ratio!r}")
    a_rad = float(half_length) / float(aspect_ratio)
    fiber = make_prolate_spheroid_tri_mesh(
        aspect_ratio=aspect_ratio,
        n_z=n_z,
        n_theta=n_theta,
        quad_order=quad_order,
        half_length=half_length,
    )
    circum_r = (2.0 * a_rad + float(gap)) / math.sqrt(3.0)
    ang0 = math.radians(float(angle_deg))
    fibers = [
        _translate_tri_mesh(
            fiber,
            np.array(
                [
                    circum_r * math.cos(ang0 + 2.0 * math.pi * k / 3.0),
                    circum_r * math.sin(ang0 + 2.0 * math.pi * k / 3.0),
                    0.0,
                ],
                dtype=np.float64,
            ),
        )
        for k in range(3)
    ]
    return combine_tri_meshes(
        fibers,
        name=(
            f"three_fiber_bundle_ar{aspect_ratio:g}_gap{gap:g}"
            f"_{n_z}x{n_theta}_q{quad_order}"
        ),
    )


def make_perforated_plate_tri_mesh(
    *,
    n_holes_x: int = 4,
    n_holes_y: int = 4,
    plate_width: float = 2.0,
    plate_height: float = 2.0,
    thickness: float = 0.06,
    hole_radius_ratio: float = 0.34,
    quad_order: int = 4,
    closed: bool = True,
) -> TriangularSurfaceMesh:
    """Build a triangulated thin perforated plate with ``n_holes_x*n_holes_y`` holes.

    Constructs a clean, watertight closed genus-:math:`g` (:math:`g = n_x n_y`)
    thin plate (or an open flat screen when ``closed=False``) with regular
    octagon-in-square cells, narrow inter-hole ligaments, and outward-pointing
    unit normals. Designed to stress-test sheet-split :math:`C^0` trilinear-hat
    multigrid on high-genus perforated thin structures where coarse octree boxes
    straddle both opposite plate faces and narrow hole ligaments.

    Parameters
    ----------
    n_holes_x:
        Number of through-holes along :math:`x` (default ``4``).
    n_holes_y:
        Number of through-holes along :math:`y` (default ``4``).
    plate_width:
        Total plate extent in :math:`x` (default ``2.0``).
    plate_height:
        Total plate extent in :math:`y` (default ``2.0``).
    thickness:
        Plate thickness :math:`t > 0` along :math:`z` (default ``0.06``).
    hole_radius_ratio:
        Hole radius as a fraction of ``min(dx, dy)`` in ``(0.05, 0.45)``
        (default ``0.34``, giving narrow ligaments of width ``0.32 * dx``).
    quad_order:
        Dunavant quadrature order on each triangle (default ``4``).
    closed:
        When ``True`` (default), build a closed watertight 3D thin plate with
        top/bottom faces, cylindrical-octagonal hole walls, and outer rim walls;
        when ``False``, build a single open flat perforated sheet at :math:`z=0`.
    """
    nx = int(n_holes_x)
    ny = int(n_holes_y)
    if nx < 1 or ny < 1:
        raise ValueError(
            f"n_holes_x and n_holes_y must be >= 1, got ({nx}, {ny})"
        )
    w_p = float(plate_width)
    h_p = float(plate_height)
    t_p = float(thickness)
    r_rat = float(hole_radius_ratio)
    if w_p <= 0.0 or h_p <= 0.0:
        raise ValueError("plate_width and plate_height must be > 0")
    if closed and t_p <= 0.0:
        raise ValueError(f"thickness must be > 0 for closed plate, got {t_p!r}")
    if not (0.05 <= r_rat <= 0.45):
        raise ValueError(
            f"hole_radius_ratio must lie in [0.05, 0.45], got {r_rat!r}"
        )

    dx = w_p / nx
    dy = h_p / ny
    r_hole = r_rat * min(dx, dy)
    z_top = 0.5 * t_p if closed else 0.0
    z_bot = -0.5 * t_p

    verts_l: list[tuple[float, float, float]] = []
    grid_top_id: dict[tuple[int, int], int] = {}
    grid_bot_id: dict[tuple[int, int], int] = {}

    def _get_grid_vert(gx: int, gy: int, top: bool) -> int:
        tbl = grid_top_id if top else grid_bot_id
        key = (gx, gy)
        vid = tbl.get(key)
        if vid is None:
            vx = -0.5 * w_p + 0.5 * gx * dx
            vy = -0.5 * h_p + 0.5 * gy * dy
            vz = z_top if top else z_bot
            vid = len(verts_l)
            verts_l.append((vx, vy, vz))
            tbl[key] = vid
        return vid

    tris_l: list[tuple[int, int, int]] = []
    # 8 CCW outer grid offsets relative to (2*ix, 2*iy) aligned with angles k*pi/4
    outer_ccw = (
        (2, 1),
        (2, 2),
        (1, 2),
        (0, 2),
        (0, 1),
        (0, 0),
        (1, 0),
        (2, 0),
    )
    angles = [k * (0.25 * math.pi) for k in range(8)]

    for ix in range(nx):
        cx = -0.5 * w_p + (ix + 0.5) * dx
        for iy in range(ny):
            cy = -0.5 * h_p + (iy + 0.5) * dy
            o_top = [
                _get_grid_vert(2 * ix + ox, 2 * iy + oy, True)
                for ox, oy in outer_ccw
            ]
            i_top: list[int] = []
            for ang in angles:
                vid = len(verts_l)
                verts_l.append(
                    (cx + r_hole * math.cos(ang), cy + r_hole * math.sin(ang), z_top)
                )
                i_top.append(vid)

            # Top face triangles (outward normal +e_z)
            for k in range(8):
                kn = (k + 1) % 8
                tris_l.append((i_top[k], o_top[k], o_top[kn]))
                tris_l.append((i_top[k], o_top[kn], i_top[kn]))

            if closed:
                o_bot = [
                    _get_grid_vert(2 * ix + ox, 2 * iy + oy, False)
                    for ox, oy in outer_ccw
                ]
                i_bot: list[int] = []
                for ang in angles:
                    vid = len(verts_l)
                    verts_l.append(
                        (
                            cx + r_hole * math.cos(ang),
                            cy + r_hole * math.sin(ang),
                            z_bot,
                        )
                    )
                    i_bot.append(vid)
                # Bottom face triangles (outward normal -e_z)
                for k in range(8):
                    kn = (k + 1) % 8
                    tris_l.append((i_bot[k], o_bot[kn], o_bot[k]))
                    tris_l.append((i_bot[k], i_bot[kn], o_bot[kn]))
                # Inner hole wall triangles (normal points radially into hole)
                for k in range(8):
                    kn = (k + 1) % 8
                    tris_l.append((i_top[k], i_top[kn], i_bot[kn]))
                    tris_l.append((i_top[k], i_bot[kn], i_bot[k]))

    if closed:
        # Outer perimeter boundary loop in CCW order around the plate
        perim: list[tuple[int, int]] = []
        for gx in range(2 * nx):
            perim.append((gx, 0))
        for gy in range(2 * ny):
            perim.append((2 * nx, gy))
        for gx in range(2 * nx, 0, -1):
            perim.append((gx, 2 * ny))
        for gy in range(2 * ny, 0, -1):
            perim.append((0, gy))
        n_per = len(perim)
        for idx_p in range(n_per):
            ga = perim[idx_p]
            gb = perim[(idx_p + 1) % n_per]
            top_a = grid_top_id[ga]
            top_b = grid_top_id[gb]
            bot_a = grid_bot_id[ga]
            bot_b = grid_bot_id[gb]
            tris_l.append((top_a, bot_a, bot_b))
            tris_l.append((top_a, bot_b, top_b))

    verts = np.asarray(verts_l, dtype=np.float64)
    tris = np.asarray(tris_l, dtype=np.int64)
    n_tri = int(tris.shape[0])

    # Precompute flat triangle vertices and exact outward unit normals
    v0_all = verts[tris[:, 0]]
    v1_all = verts[tris[:, 1]]
    v2_all = verts[tris[:, 2]]
    e1_all = v1_all - v0_all
    e2_all = v2_all - v0_all
    cross_all = np.cross(e1_all, e2_all)
    jac_all = np.linalg.norm(cross_all, axis=1)
    nrm_all = cross_all / np.maximum(jac_all[:, None], 1e-30)

    def _eval_tri(
        tri_idx: int, uv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u = uv[:, 0:1]
        v = uv[:, 1:2]
        x = (
            v0_all[tri_idx : tri_idx + 1]
            + u * e1_all[tri_idx : tri_idx + 1]
            + v * e2_all[tri_idx : tri_idx + 1]
        )
        n_pts_loc = int(uv.shape[0])
        nrm = np.repeat(nrm_all[tri_idx : tri_idx + 1], n_pts_loc, axis=0)
        jac = np.full(n_pts_loc, float(jac_all[tri_idx]), dtype=np.float64)
        return x, nrm, jac

    ref_uv, ref_w = _triangle_dunavant_rule(quad_order)
    n_q = int(ref_uv.shape[0])
    nodes_all = np.empty((n_tri * n_q, 3), dtype=np.float64)
    normals_all = np.empty((n_tri * n_q, 3), dtype=np.float64)
    weights_all = np.empty(n_tri * n_q, dtype=np.float64)
    for ti in range(n_tri):
        xt, nt, jt = _eval_tri(ti, ref_uv)
        sl = slice(ti * n_q, (ti + 1) * n_q)
        nodes_all[sl] = xt
        normals_all[sl] = nt
        weights_all[sl] = jt * ref_w

    touching = _build_touching_tri_neighbors(tris)
    tag = "closed" if closed else "open"
    return TriangularSurfaceMesh(
        name=f"perforated_plate_{nx}x{ny}_{tag}_t{t_p:g}_q{quad_order}",
        vertices=verts,
        triangles=tris,
        quad_order=quad_order,
        ref_uv=ref_uv,
        ref_weights=ref_w,
        nodes=nodes_all,
        normals=normals_all,
        quad_weights=weights_all,
        touching_neighbors=touching,
        eval_curved_tri=_eval_tri,
    )


class TriangularSurfaceBIEOperator:
    """High-order BIE operator on an unstructured triangular mesh.

    Assembles exact 3-subtriangle Duffy singular self-triangle blocks and
    upsampled touching-triangle blocks, and evaluates smooth far interactions
    across Laplace, Yukawa, Helmholtz CFIE, and 3D rotated anisotropic
    diffusion using dense, compiled direct, or true :math:`O(N)` adaptive
    native FMM (:class:`~volumential.fmm.adaptive_native_fmm.AdaptiveNativeFMM`)
    matvecs.
    """

    def __init__(
        self,
        mesh: TriangularSurfaceMesh,
        spec: MultigridKernelSpec,
        *,
        alpha: complex | float = -0.5,
        beta: complex | float = 1.0,
        gamma: complex | float = 0.0,
        n_duffy_gl: int = 8,
        near_subdiv_gl: int = 6,
        near_distance_factor: float = 0.0,
        matvec_backend: MatvecBackendMode = "auto",
        fmm_tol: float = 1e-8,
        symmetrize: bool = False,
        use_compiled_c: bool = True,
        n_threads: int = 0,
    ) -> None:
        self.mesh = mesh
        self.spec = spec
        self.alpha = complex(alpha)
        self.beta = complex(beta)
        self.gamma = complex(gamma)
        self.is_complex = bool(
            spec.is_complex
            or self.alpha.imag != 0.0
            or self.beta.imag != 0.0
            or self.gamma.imag != 0.0
        )
        self.dtype = np.dtype(np.complex128 if self.is_complex else np.float64)
        self.n_nodes = mesh.n_nodes
        self.n_triangles = mesh.n_triangles
        self.n_q = mesh.n_q
        self.matvec_backend: MatvecBackendMode = matvec_backend
        self.fmm_tol = float(fmm_tol)
        self.symmetrize = bool(symmetrize and not self.is_complex)
        self.n_threads = int(n_threads)

        b_val: Any = self.beta if self.is_complex else float(self.beta.real)
        g_val: Any = self.gamma if self.is_complex else float(self.gamma.real)

        # Precompute 3-subtriangle Duffy rules and Lagrange eval per local node
        duffy_rules: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for a in range(self.n_q):
            u0, v0 = float(mesh.ref_uv[a, 0]), float(mesh.ref_uv[a, 1])
            uv_d, w_d = _triangle_duffy_self_nodes(u0, v0, n_duffy_gl)
            l_d = _triangle_lagrange_eval(mesh.ref_uv, uv_d)
            duffy_rules.append((uv_d, w_d, l_d))

        # Upsampled Duffy rule on the reference triangle for touching neighbors
        t_gl, w_gl = leggauss(near_subdiv_gl)
        s_gl = 0.5 * (t_gl + 1.0)
        ws_gl = 0.5 * w_gl
        ss, tt = np.meshgrid(s_gl, s_gl, indexing="ij")
        uv_hi = np.column_stack([ss.ravel(), ((1.0 - ss) * tt).ravel()])
        w_hi = ((1.0 - ss) * (ws_gl[:, None] * ws_gl[None, :])).ravel()
        l_hi = np.ascontiguousarray(
            _triangle_lagrange_eval(mesh.ref_uv, uv_hi), dtype=np.float64
        )
        n_hi = int(uv_hi.shape[0])

        # Pre-evaluate upsampled source geometry on each triangle
        hi_xyz = np.empty((self.n_triangles, n_hi, 3), dtype=np.float64)
        hi_nrm = np.empty((self.n_triangles, n_hi, 3), dtype=np.float64)
        hi_wts = np.empty((self.n_triangles, n_hi), dtype=np.float64)
        for t_idx in range(self.n_triangles):
            xh, nh, jh = mesh.eval_curved_tri(t_idx, uv_hi)
            hi_xyz[t_idx] = xh
            hi_nrm[t_idx] = nh
            hi_wts[t_idx] = jh * w_hi

        # Assemble exact self-triangle singular blocks
        self.self_blocks: list[np.ndarray] = []
        for t_idx in range(self.n_triangles):
            sl = slice(t_idx * self.n_q, (t_idx + 1) * self.n_q)
            xt_nodes = mesh.nodes[sl]
            blk = np.zeros((self.n_q, self.n_q), dtype=self.dtype)
            for a in range(self.n_q):
                uv_d, w_d, l_d = duffy_rules[a]
                xs, ns, js = mesh.eval_curved_tri(t_idx, uv_d)
                ws = js * w_d
                xt_a = xt_nodes[a : a + 1]
                row_k = np.zeros(xs.shape[0], dtype=self.dtype)
                if abs(self.beta) > 0.0:
                    row_k += b_val * eval_multigrid_dl_kernel(xt_a, xs, ns, spec)[0]
                if abs(self.gamma) > 0.0:
                    row_k += g_val * eval_multigrid_sl_kernel(xt_a, xs, spec)[0]
                blk[a, :] = (row_k * ws) @ l_d
            self.self_blocks.append(blk)

        # Build near-triangle adjacency: touching neighbors + optional close
        # non-touching opposite-wall triangles within factor * (r_i + r_j)
        near_adj: list[list[int]] = [
            list(mesh.touching_neighbors[ti]) for ti in range(self.n_triangles)
        ]
        if near_distance_factor > 0.0 and self.n_triangles > 1:
            tri_v = mesh.vertices[mesh.triangles]  # (n_tri, 3, 3)
            centroids = np.mean(tri_v, axis=1)
            radii = np.max(
                np.linalg.norm(tri_v - centroids[:, None, :], axis=2), axis=1
            )
            max_r = float(np.max(radii))
            kd = KDTree(centroids)
            search_rad = float(near_distance_factor) * 2.0 * max_r
            cand_pairs = kd.query_pairs(r=search_rad, output_type="ndarray")
            if cand_pairs.size > 0:
                ci = cand_pairs[:, 0]
                cj = cand_pairs[:, 1]
                dists = np.linalg.norm(centroids[ci] - centroids[cj], axis=1)
                thresh = float(near_distance_factor) * (radii[ci] + radii[cj])
                keep = dists < thresh
                adj_sets = [set(nb) for nb in near_adj]
                for ti_k, tj_k in zip(ci[keep], cj[keep], strict=True):
                    ti_i, tj_i = int(ti_k), int(tj_k)
                    if tj_i not in adj_sets[ti_i]:
                        adj_sets[ti_i].add(tj_i)
                        adj_sets[tj_i].add(ti_i)
                near_adj = [sorted(s) for s in adj_sets]
        self._near_adj: tuple[tuple[int, ...], ...] = tuple(
            tuple(nb) for nb in near_adj
        )

        # Assemble upsampled near-triangle blocks (C99+OpenMP fast path)
        self.near_blocks: dict[tuple[int, int], np.ndarray] = {}
        c_fam_tri = {"laplace": 0, "yukawa": 1}
        lib_c = (
            _get_mg_compiled_lib()
            if (
                use_compiled_c
                and not self.is_complex
                and spec.family in c_fam_tri
                and self.n_triangles > 0
            )
            else None
        )
        if lib_c is not None:
            pt_list: list[int] = []
            ps_list: list[int] = []
            for ti in range(self.n_triangles):
                for tj in self._near_adj[ti]:
                    pt_list.append(ti)
                    ps_list.append(tj)
            n_np = len(pt_list)
            if n_np > 0:
                pt_arr = np.asarray(pt_list, dtype=np.int64)
                ps_arr = np.asarray(ps_list, dtype=np.int64)
                tgt_xyz = np.ascontiguousarray(mesh.nodes, dtype=np.float64)
                out_near = np.empty((n_np, self.n_q, self.n_q), dtype=np.float64)
                lib_c.mg_eval_tri_near_pairs_f64(
                    int(c_fam_tri[spec.family]),
                    float(spec.param),
                    float(self.beta.real),
                    float(self.gamma.real),
                    int(n_np),
                    int(self.n_q),
                    int(n_hi),
                    _mg_as_i64_ptr(pt_arr),
                    _mg_as_i64_ptr(ps_arr),
                    _mg_as_f64_ptr(tgt_xyz),
                    _mg_as_f64_ptr(hi_xyz),
                    _mg_as_f64_ptr(hi_nrm),
                    _mg_as_f64_ptr(hi_wts),
                    _mg_as_f64_ptr(l_hi),
                    _mg_as_f64_ptr(out_near),
                    int(self.n_threads),
                )
                for p_i in range(n_np):
                    self.near_blocks[(pt_list[p_i], ps_list[p_i])] = out_near[p_i]
        else:
            for ti in range(self.n_triangles):
                sl_t = slice(ti * self.n_q, (ti + 1) * self.n_q)
                xt = mesh.nodes[sl_t]
                for tj in self._near_adj[ti]:
                    xh, nh, wh = hi_xyz[tj], hi_nrm[tj], hi_wts[tj]
                    k_tot = np.zeros((self.n_q, xh.shape[0]), dtype=self.dtype)
                    if abs(self.beta) > 0.0:
                        k_tot += b_val * eval_multigrid_dl_kernel(xt, xh, nh, spec)
                    if abs(self.gamma) > 0.0:
                        k_tot += g_val * eval_multigrid_sl_kernel(xt, xh, spec)
                    self.near_blocks[(ti, tj)] = (k_tot * wh[None, :]) @ l_hi

        # Optional W^{1/2}-similarity symmetrization of self and touching blocks
        if self.symmetrize:
            sw = np.sqrt(np.maximum(mesh.quad_weights, 1e-30))
            isw = 1.0 / sw
            for ti in range(self.n_triangles):
                sl_i = slice(ti * self.n_q, (ti + 1) * self.n_q)
                b_s = (sw[sl_i, None] * self.self_blocks[ti]) * isw[None, sl_i]
                b_s = 0.5 * (b_s + b_s.T)
                self.self_blocks[ti] = (isw[sl_i, None] * b_s) * sw[None, sl_i]
            visited_p: set[tuple[int, int]] = set()
            for (ti, tj), blk_ij in list(self.near_blocks.items()):
                if (ti, tj) in visited_p or (tj, ti) not in self.near_blocks:
                    continue
                sl_i = slice(ti * self.n_q, (ti + 1) * self.n_q)
                sl_j = slice(tj * self.n_q, (tj + 1) * self.n_q)
                bij_s = (sw[sl_i, None] * blk_ij) * isw[None, sl_j]
                bji_s = (
                    sw[sl_j, None] * self.near_blocks[(tj, ti)]
                ) * isw[None, sl_i]
                avg_s = 0.5 * (bij_s + bji_s.T)
                self.near_blocks[(ti, tj)] = (
                    isw[sl_i, None] * avg_s
                ) * sw[None, sl_j]
                self.near_blocks[(tj, ti)] = (
                    isw[sl_j, None] * avg_s.T
                ) * sw[None, sl_i]
                visited_p.add((ti, tj))
                visited_p.add((tj, ti))

        self.element_offsets = (
            np.arange(self.n_triangles + 1, dtype=np.int64) * self.n_q
        )
        self._dense_mat: np.ndarray | None = None
        self._delta_near_bsr: sps.bsr_matrix | None = None
        self._fmm: AdaptiveNativeFMM | None = None
        self._x_c = np.ascontiguousarray(mesh.nodes[:, 0], dtype=np.float64)
        self._y_c = np.ascontiguousarray(mesh.nodes[:, 1], dtype=np.float64)
        self._z_c = np.ascontiguousarray(mesh.nodes[:, 2], dtype=np.float64)
        self._nx_c = np.ascontiguousarray(mesh.normals[:, 0], dtype=np.float64)
        self._ny_c = np.ascontiguousarray(mesh.normals[:, 1], dtype=np.float64)
        self._nz_c = np.ascontiguousarray(mesh.normals[:, 2], dtype=np.float64)
        self._all_row_ptr = np.array([0, 1], dtype=np.int32)
        self._all_src = np.array([0], dtype=np.int32)

        use_fmm = (
            matvec_backend == "fmm"
            and not self.is_complex
            and spec.family in ("laplace", "yukawa")
        )
        if use_fmm:
            self._delta_near_bsr = self._build_delta_near_bsr()
            fmm_kern: Literal["laplace", "yukawa"] = (
                "laplace" if spec.family == "laplace" else "yukawa"
            )
            self._fmm = AdaptiveNativeFMM(
                mesh.nodes,
                kernel=fmm_kern,
                tol=self.fmm_tol,
                kappa=float(spec.param),
                normalization="green",
                layout="Nxd",
            )
        elif matvec_backend == "dense" or (
            matvec_backend == "auto" and self.n_nodes <= 4096
        ):
            self._dense_mat = self._assemble_dense_matrix()
        else:
            self._delta_near_bsr = self._build_delta_near_bsr()

    def _build_delta_near_bsr(self) -> sps.bsr_matrix:
        """Pack exact ``(singular_near - smooth_near)`` blocks into BSR."""
        b_val: Any = self.beta if self.is_complex else float(self.beta.real)
        g_val: Any = self.gamma if self.is_complex else float(self.gamma.real)
        nq = self.n_q
        tgts: list[int] = []
        srcs: list[int] = []
        blks: list[np.ndarray] = []
        for ti in range(self.n_triangles):
            sl_i = slice(ti * nq, (ti + 1) * nq)
            xt = self.mesh.nodes[sl_i]
            # Self correction
            k_sm = np.zeros((nq, nq), dtype=self.dtype)
            if abs(self.beta) > 0.0:
                k_sm += b_val * eval_multigrid_dl_kernel(
                    xt, xt, self.mesh.normals[sl_i], self.spec
                )
            if abs(self.gamma) > 0.0:
                k_sm += g_val * eval_multigrid_sl_kernel(xt, xt, self.spec)
            tgts.append(ti)
            srcs.append(ti)
            blks.append(
                self.self_blocks[ti] - k_sm * self.mesh.quad_weights[sl_i][None, :]
            )
            for tj in self._near_adj[ti]:
                sl_j = slice(tj * nq, (tj + 1) * nq)
                xs = self.mesh.nodes[sl_j]
                ns = self.mesh.normals[sl_j]
                k_sm = np.zeros((nq, nq), dtype=self.dtype)
                if abs(self.beta) > 0.0:
                    k_sm += b_val * eval_multigrid_dl_kernel(xt, xs, ns, self.spec)
                if abs(self.gamma) > 0.0:
                    k_sm += g_val * eval_multigrid_sl_kernel(xt, xs, self.spec)
                tgts.append(ti)
                srcs.append(tj)
                blks.append(
                    self.near_blocks[(ti, tj)]
                    - k_sm * self.mesh.quad_weights[sl_j][None, :]
                )
        return _build_bsr_from_box_pairs(
            np.asarray(blks, dtype=self.dtype),
            np.asarray(tgts, dtype=np.int64),
            np.asarray(srcs, dtype=np.int64),
            self.n_triangles,
            self.n_triangles,
            nq,
            nq,
        )

    def _assemble_dense_matrix(self) -> np.ndarray:
        """Assemble exact dense operator matrix for fast matvecs at moderate N."""
        b_val: Any = self.beta if self.is_complex else float(self.beta.real)
        g_val: Any = self.gamma if self.is_complex else float(self.gamma.real)
        a_val: Any = self.alpha if self.is_complex else float(self.alpha.real)
        mat = np.zeros((self.n_nodes, self.n_nodes), dtype=self.dtype)
        if abs(self.beta) > 0.0:
            mat += b_val * (
                eval_multigrid_dl_kernel(
                    self.mesh.nodes, self.mesh.nodes, self.mesh.normals, self.spec
                )
                * self.mesh.quad_weights[None, :]
            )
        if abs(self.gamma) > 0.0:
            mat += g_val * (
                eval_multigrid_sl_kernel(self.mesh.nodes, self.mesh.nodes, self.spec)
                * self.mesh.quad_weights[None, :]
            )
        nq = self.n_q
        for ti in range(self.n_triangles):
            sl_i = slice(ti * nq, (ti + 1) * nq)
            mat[sl_i, sl_i] = self.self_blocks[ti]
            for tj in self._near_adj[ti]:
                sl_j = slice(tj * nq, (tj + 1) * nq)
                mat[sl_i, sl_j] = self.near_blocks[(ti, tj)]
        idx = np.arange(self.n_nodes)
        mat[idx, idx] += a_val
        return mat

    def matvec(self, x: np.ndarray, *, n_threads: int = 0) -> np.ndarray:
        """Apply ``(alpha I + beta D + gamma S) x`` on the triangular mesh."""
        arr = np.asarray(x).reshape(self.n_nodes)
        if np.iscomplexobj(arr) and not self.is_complex:
            return self.matvec(np.real(arr), n_threads=n_threads) + 1j * self.matvec(
                np.imag(arr), n_threads=n_threads
            )
        vec = arr.astype(self.dtype, copy=False)
        if self._dense_mat is not None:
            return self._dense_mat @ vec

        a_val: Any = self.alpha if self.is_complex else float(self.alpha.real)
        b_val: Any = self.beta if self.is_complex else float(self.beta.real)
        g_val: Any = self.gamma if self.is_complex else float(self.gamma.real)
        sw = vec * self.mesh.quad_weights

        if self._fmm is not None:
            sw_f64 = np.ascontiguousarray(sw, dtype=np.float64)
            chg = (
                np.ascontiguousarray(
                    float(self.gamma.real) * sw_f64, dtype=np.float64
                )
                if abs(self.gamma) > 0.0
                else None
            )
            dip = (
                np.ascontiguousarray(
                    (float(self.beta.real) * sw_f64[:, None] * self.mesh.normals).T,
                    dtype=np.float64,
                )
                if abs(self.beta) > 0.0
                else None
            )
            out_far = self._fmm.evaluate(charges=chg, dipoles=dip, pg=1).pot
            assert self._delta_near_bsr is not None
            return a_val * vec + out_far + (self._delta_near_bsr @ vec)

        lib = (
            _fast_compiled_lib()
            if self.spec.family in _FAST_FAMILY_TO_CODE
            else None
        )
        if lib is not None and not self.is_complex:
            sw_f64 = np.ascontiguousarray(sw, dtype=np.float64)
            out_far = np.empty(self.n_nodes, dtype=np.float64)
            lib.apply_far_direct_f64(
                1,
                int(self.n_nodes),
                int(_FAST_FAMILY_TO_CODE[self.spec.family]),
                float(self.spec.param),
                float(self.beta.real),
                float(self.gamma.real),
                _fast_i32_ptr(self._all_row_ptr),
                _fast_i32_ptr(self._all_src),
                _fast_f64_ptr(self._x_c),
                _fast_f64_ptr(self._y_c),
                _fast_f64_ptr(self._z_c),
                _fast_f64_ptr(self._nx_c),
                _fast_f64_ptr(self._ny_c),
                _fast_f64_ptr(self._nz_c),
                _fast_f64_ptr(sw_f64),
                _fast_f64_ptr(out_far),
                int(n_threads),
            )
            out = a_val * vec + out_far
        elif lib is not None and self.spec.family == "helmholtz":
            sw_re = np.ascontiguousarray(sw.real, dtype=np.float64)
            sw_im = np.ascontiguousarray(sw.imag, dtype=np.float64)
            out_re = np.empty(self.n_nodes, dtype=np.float64)
            out_im = np.empty(self.n_nodes, dtype=np.float64)
            lib.apply_far_direct_c128_split(
                1,
                int(self.n_nodes),
                float(self.spec.param),
                float(self.beta.real),
                float(self.beta.imag),
                float(self.gamma.real),
                float(self.gamma.imag),
                _fast_i32_ptr(self._all_row_ptr),
                _fast_i32_ptr(self._all_src),
                _fast_f64_ptr(self._x_c),
                _fast_f64_ptr(self._y_c),
                _fast_f64_ptr(self._z_c),
                _fast_f64_ptr(self._nx_c),
                _fast_f64_ptr(self._ny_c),
                _fast_f64_ptr(self._nz_c),
                _fast_f64_ptr(sw_re),
                _fast_f64_ptr(sw_im),
                _fast_f64_ptr(out_re),
                _fast_f64_ptr(out_im),
                int(n_threads),
            )
            out = a_val * vec + (out_re + 1j * out_im)
        else:
            out = a_val * vec
            chunk = 512
            for i0 in range(0, self.n_nodes, chunk):
                i1 = min(self.n_nodes, i0 + chunk)
                xt = self.mesh.nodes[i0:i1]
                if abs(self.beta) > 0.0:
                    out[i0:i1] += b_val * (
                        eval_multigrid_dl_kernel(
                            xt, self.mesh.nodes, self.mesh.normals, self.spec
                        )
                        @ sw
                    )
                if abs(self.gamma) > 0.0:
                    out[i0:i1] += g_val * (
                        eval_multigrid_sl_kernel(xt, self.mesh.nodes, self.spec) @ sw
                    )
        # Add exact (Duffy/upsampled - smooth) near correction via compiled BSR
        assert self._delta_near_bsr is not None
        out = out + self._delta_near_bsr @ vec
        return out

    def build_multigrid(
        self,
        config: OctreeMultigridConfig | None = None,
        *,
        use_mesh_connectivity: bool = True,
        surface_component_ids: np.ndarray | None = None,
    ) -> OctreeBIEMultigrid:
        """Build the mesh-generic :class:`OctreeBIEMultigrid` preconditioner."""
        return OctreeBIEMultigrid.from_element_operator(
            nodes=self.mesh.nodes,
            normals=self.mesh.normals,
            weights=self.mesh.quad_weights,
            spec=self.spec,
            alpha=self.alpha,
            beta=self.beta,
            gamma=self.gamma,
            element_offsets=self.element_offsets,
            self_blocks=self.self_blocks,
            near_blocks=self.near_blocks,
            config=config,
            fine_matvec=self.matvec,
            delta_near_bsr=self._delta_near_bsr,
            element_neighbors=(
                self.mesh.touching_neighbors if use_mesh_connectivity else None
            ),
            surface_component_ids=surface_component_ids,
        )


def _fe_triangle_basis_and_grad(
    uv: np.ndarray, fe_order: Literal[1, 2]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate conforming :math:`P_1`/:math:`P_2` basis and ``(du, dv)`` grads."""
    u = uv[:, 0]
    v = uv[:, 1]
    l0 = 1.0 - u - v
    if fe_order == 1:
        val = np.column_stack([l0, u, v])
        du = np.broadcast_to(np.array([-1.0, 1.0, 0.0]), (uv.shape[0], 3)).copy()
        dv = np.broadcast_to(np.array([-1.0, 0.0, 1.0]), (uv.shape[0], 3)).copy()
        return val, du, dv
    val = np.column_stack(
        [
            l0 * (2.0 * l0 - 1.0),
            u * (2.0 * u - 1.0),
            v * (2.0 * v - 1.0),
            4.0 * l0 * u,
            4.0 * u * v,
            4.0 * v * l0,
        ]
    )
    du = np.column_stack(
        [
            1.0 - 4.0 * l0,
            4.0 * u - 1.0,
            np.zeros_like(u),
            4.0 * (l0 - u),
            4.0 * v,
            -4.0 * v,
        ]
    )
    dv = np.column_stack(
        [
            1.0 - 4.0 * l0,
            np.zeros_like(u),
            4.0 * v - 1.0,
            -4.0 * u,
            4.0 * u,
            4.0 * (l0 - v),
        ]
    )
    return val, du, dv


def _eval_curved_tri_with_tangents(
    mesh: TriangularSurfaceMesh,
    t_idx: int,
    uv: np.ndarray,
    *,
    eps: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(x, n, jac, dx_du, dx_dv)`` on curved triangle ``t_idx``."""
    x0, n0, j0 = mesh.eval_curved_tri(t_idx, uv)
    uv_up = uv.copy()
    uv_um = uv.copy()
    uv_vp = uv.copy()
    uv_vm = uv.copy()
    uv_up[:, 0] += eps
    uv_um[:, 0] -= eps
    uv_vp[:, 1] += eps
    uv_vm[:, 1] -= eps
    xp_u, _, _ = mesh.eval_curved_tri(t_idx, uv_up)
    xm_u, _, _ = mesh.eval_curved_tri(t_idx, uv_um)
    xp_v, _, _ = mesh.eval_curved_tri(t_idx, uv_vp)
    xm_v, _, _ = mesh.eval_curved_tri(t_idx, uv_vm)
    dx_du = (xp_u - xm_u) / (2.0 * eps)
    dx_dv = (xp_v - xm_v) / (2.0 * eps)
    return x0, n0, j0, dx_du, dx_dv


class TriangularHypersingularBIEOperator:
    """Strictly SPD Maue--Galerkin 3D Laplace hypersingular operator :math:`N`.

    Discretizes the first-kind hypersingular boundary integral operator

    .. math::

        \\langle N u, v \\rangle = \\int_\\Gamma \\int_\\Gamma
        G(\\mathbf{x}-\\mathbf{y})
        \\,(\\operatorname{curl}_\\Gamma u(\\mathbf{x}) \\cdot
        \\operatorname{curl}_\\Gamma v(\\mathbf{y}))\\,dS_y\\,dS_x
        + \\alpha_{\\mathrm{stab}}
        \\Big(\\int_\\Gamma u\\,dS\\Big)\\Big(\\int_\\Gamma v\\,dS\\Big)

    using conforming curved :math:`P_1` or :math:`P_2` nodal finite elements on
    any :class:`TriangularSurfaceMesh`, exact 3-subtriangle Duffy singular
    self-triangle quadrature, upsampled touching-triangle quadrature, and a
    true :math:`O(N)` 3-density
    :class:`~volumential.fmm.adaptive_native_fmm.AdaptiveNativeFMM`
    far-field matvec.
    """

    def __init__(
        self,
        mesh: TriangularSurfaceMesh,
        *,
        fe_order: Literal[1, 2] = 2,
        stab_alpha: float = 1.0,
        n_duffy_gl: int = 5,
        near_subdiv_gl: int = 4,
        near_distance_factor: float = 0.0,
        matvec_backend: MatvecBackendMode = "auto",
        fmm_tol: float = 1e-8,
        use_compiled_c: bool = True,
        n_threads: int = 0,
    ) -> None:
        if fe_order not in (1, 2):
            raise ValueError(f"fe_order must be 1 or 2, got {fe_order!r}")
        self.mesh = mesh
        self.fe_order: Literal[1, 2] = fe_order
        self.stab_alpha = float(stab_alpha)
        self.is_complex = False
        self.dtype = np.dtype(np.float64)
        self.spec = MultigridKernelSpec(family="laplace", dim=3, param=0.0)
        self.n_triangles = mesh.n_triangles
        self.n_loc = 3 if fe_order == 1 else 6
        self.n_threads = int(n_threads)

        # Build conforming P1/P2 global DOF table, physical DOF coords, and normals
        n_verts = int(mesh.vertices.shape[0])
        dof_coords_l: list[np.ndarray] = [
            mesh.vertices[i].copy() for i in range(n_verts)
        ]
        dof_nrm_acc = np.zeros((n_verts, 3), dtype=np.float64)
        elem_dofs = np.empty((self.n_triangles, self.n_loc), dtype=np.int64)
        edge_mid_map: dict[tuple[int, int], int] = {}

        ref_corner_uv = np.array(
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64
        )
        ref_edge_uv = np.array(
            [[0.5, 0.0], [0.5, 0.5], [0.0, 0.5]], dtype=np.float64
        )
        for ti in range(self.n_triangles):
            v0, v1, v2 = (int(v) for v in mesh.triangles[ti])
            elem_dofs[ti, 0] = v0
            elem_dofs[ti, 1] = v1
            elem_dofs[ti, 2] = v2
            _, nc, _ = mesh.eval_curved_tri(ti, ref_corner_uv)
            dof_nrm_acc[v0] += nc[0]
            dof_nrm_acc[v1] += nc[1]
            dof_nrm_acc[v2] += nc[2]
            if fe_order == 2:
                xe, ne, _ = mesh.eval_curved_tri(ti, ref_edge_uv)
                edges = ((v0, v1), (v1, v2), (v2, v0))
                for e_k, (va, vb) in enumerate(edges):
                    key = (va, vb) if va < vb else (vb, va)
                    mid_id = edge_mid_map.get(key)
                    if mid_id is None:
                        mid_id = len(dof_coords_l)
                        edge_mid_map[key] = mid_id
                        dof_coords_l.append(xe[e_k].copy())
                    elem_dofs[ti, 3 + e_k] = mid_id

        self.elem_dofs = elem_dofs
        self.n_dofs = len(dof_coords_l)
        self.dof_nodes = np.asarray(dof_coords_l, dtype=np.float64)

        # Accumulate smooth unit normals for all DOFs (vertices + edge midpoints)
        nrm_all = np.zeros((self.n_dofs, 3), dtype=np.float64)
        nrm_all[:n_verts] = dof_nrm_acc
        if fe_order == 2:
            for ti in range(self.n_triangles):
                _, ne, _ = mesh.eval_curved_tri(ti, ref_edge_uv)
                for e_k in range(3):
                    nrm_all[int(elem_dofs[ti, 3 + e_k])] += ne[e_k]
        nrm_len = np.maximum(np.linalg.norm(nrm_all, axis=1, keepdims=True), 1e-30)
        self.dof_normals = nrm_all / nrm_len

        # Quadrature rule for far-field curl evaluation (Dunavant order 4: 6 pts/tri)
        q_uv, q_w = _triangle_dunavant_rule(4)
        self.n_qt = int(q_uv.shape[0])
        self.n_quad = self.n_triangles * self.n_qt
        phi_q, dphi_u_q, dphi_v_q = _fe_triangle_basis_and_grad(q_uv, fe_order)

        # Build sparse curl matrices C_0, C_1, C_2 (N_quad x N_dofs), mass vec m,
        # and consistent mass matrix M_gal (for evaluating L2 projections / RHS)
        quad_xyz = np.empty((self.n_triangles, self.n_qt, 3), dtype=np.float64)
        quad_curl = np.empty(
            (self.n_triangles, self.n_qt, self.n_loc, 3), dtype=np.float64
        )
        m_vec = np.zeros(self.n_dofs, dtype=np.float64)
        m_rows: list[np.ndarray] = []
        m_cols: list[np.ndarray] = []
        m_vals: list[np.ndarray] = []

        c_rows: list[np.ndarray] = []
        c_cols: list[np.ndarray] = []
        c_vals_0: list[np.ndarray] = []
        c_vals_1: list[np.ndarray] = []
        c_vals_2: list[np.ndarray] = []

        for ti in range(self.n_triangles):
            xq, _, jq, dx_du, dx_dv = _eval_curved_tri_with_tangents(mesh, ti, q_uv)
            quad_xyz[ti] = xq
            dofs_t = elem_dofs[ti]
            # curl_Gamma phi_a * dS = (phi_u * x_v - phi_v * x_u) * q_w
            cw = (
                dphi_u_q[:, :, None] * dx_dv[:, None, :]
                - dphi_v_q[:, :, None] * dx_du[:, None, :]
            ) * q_w[:, None, None]
            quad_curl[ti] = cw

            wq_area = jq * q_w
            m_loc = phi_q.T @ (wq_area[:, None] * phi_q)
            m_vec[dofs_t] += phi_q.T @ wq_area
            rr, cc = np.meshgrid(dofs_t, dofs_t, indexing="ij")
            m_rows.append(rr.ravel())
            m_cols.append(cc.ravel())
            m_vals.append(m_loc.ravel())

            q_ids = np.arange(
                ti * self.n_qt, (ti + 1) * self.n_qt, dtype=np.int64
            )
            rq, cq = np.meshgrid(q_ids, dofs_t, indexing="ij")
            c_rows.append(rq.ravel())
            c_cols.append(cq.ravel())
            c_vals_0.append(cw[:, :, 0].ravel())
            c_vals_1.append(cw[:, :, 1].ravel())
            c_vals_2.append(cw[:, :, 2].ravel())

        self.quad_nodes = quad_xyz.reshape(self.n_quad, 3)
        self.mass_vec = m_vec
        self.mass_matrix = sps.coo_matrix(
            (
                np.concatenate(m_vals),
                (np.concatenate(m_rows), np.concatenate(m_cols)),
            ),
            shape=(self.n_dofs, self.n_dofs),
            dtype=np.float64,
        ).tocsr()
        n_comp, comp_labels = sps.csgraph.connected_components(
            self.mass_matrix, directed=False
        )
        self.n_components: int = int(n_comp)
        self.component_labels: np.ndarray = np.asarray(
            comp_labels, dtype=np.int64
        )
        self.stab_vecs: np.ndarray = np.zeros(
            (self.n_components, self.n_dofs), dtype=np.float64
        )
        for c_id in range(self.n_components):
            mask_c = self.component_labels == c_id
            self.stab_vecs[c_id, mask_c] = self.mass_vec[mask_c]

        cr_all = np.concatenate(c_rows)
        cc_all = np.concatenate(c_cols)
        self.curl_mats: tuple[Any, Any, Any] = (
            sps.coo_matrix(
                (np.concatenate(c_vals_0), (cr_all, cc_all)),
                shape=(self.n_quad, self.n_dofs),
                dtype=np.float64,
            ).tocsr(),
            sps.coo_matrix(
                (np.concatenate(c_vals_1), (cr_all, cc_all)),
                shape=(self.n_quad, self.n_dofs),
                dtype=np.float64,
            ).tocsr(),
            sps.coo_matrix(
                (np.concatenate(c_vals_2), (cr_all, cc_all)),
                shape=(self.n_quad, self.n_dofs),
                dtype=np.float64,
            ).tocsr(),
        )
        self._curl_csc = tuple(m.tocsc() for m in self.curl_mats)

        # Exact Duffy singular self-triangle + upsampled touching blocks
        duffy_self: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for a in range(self.n_qt):
            u0, v0 = float(q_uv[a, 0]), float(q_uv[a, 1])
            uv_d, w_d = _triangle_duffy_self_nodes(u0, v0, n_duffy_gl)
            _, dpu_d, dpv_d = _fe_triangle_basis_and_grad(uv_d, fe_order)
            duffy_self.append((uv_d, w_d, dpu_d, dpv_d))

        self_maue = np.zeros(
            (self.n_triangles, self.n_loc, self.n_loc), dtype=np.float64
        )
        for ti in range(self.n_triangles):
            blk = np.zeros((self.n_loc, self.n_loc), dtype=np.float64)
            for a in range(self.n_qt):
                uv_d, w_d, dpu_d, dpv_d = duffy_self[a]
                xs, _, _, dxs_u, dxs_v = _eval_curved_tri_with_tangents(
                    mesh, ti, uv_d
                )
                cs_d = (
                    dpu_d[:, :, None] * dxs_v[:, None, :]
                    - dpv_d[:, :, None] * dxs_u[:, None, :]
                ) * w_d[:, None, None]  # (n_d, n_loc, 3)
                g_row = eval_multigrid_sl_kernel(
                    quad_xyz[ti, a : a + 1], xs, self.spec
                )[0]  # (n_d,)
                ct_a = quad_curl[ti, a]  # (n_loc, 3)
                weighted_cs = np.tensordot(g_row, cs_d, axes=([0], [0]))
                blk += ct_a @ weighted_cs.T
            self_maue[ti] = 0.5 * (blk + blk.T)

        # Upsampled touching-triangle blocks
        t_gl, w_gl = leggauss(near_subdiv_gl)
        s_gl = 0.5 * (t_gl + 1.0)
        ws_gl = 0.5 * w_gl
        ss, tt = np.meshgrid(s_gl, s_gl, indexing="ij")
        uv_hi = np.column_stack([ss.ravel(), ((1.0 - ss) * tt).ravel()])
        w_hi = ((1.0 - ss) * (ws_gl[:, None] * ws_gl[None, :])).ravel()
        n_hi = int(uv_hi.shape[0])
        _, dpu_hi, dpv_hi = _fe_triangle_basis_and_grad(uv_hi, fe_order)

        hi_xyz = np.empty((self.n_triangles, n_hi, 3), dtype=np.float64)
        hi_curl = np.empty((self.n_triangles, n_hi, self.n_loc, 3), dtype=np.float64)
        for ti in range(self.n_triangles):
            xh, _, _, dxh_u, dxh_v = _eval_curved_tri_with_tangents(mesh, ti, uv_hi)
            hi_xyz[ti] = xh
            hi_curl[ti] = (
                dpu_hi[:, :, None] * dxh_v[:, None, :]
                - dpv_hi[:, :, None] * dxh_u[:, None, :]
            ) * w_hi[:, None, None]

        near_adj_h: list[list[int]] = [
            list(mesh.touching_neighbors[ti]) for ti in range(self.n_triangles)
        ]
        if near_distance_factor > 0.0 and self.n_triangles > 1:
            tri_v = mesh.vertices[mesh.triangles]
            centroids = np.mean(tri_v, axis=1)
            radii = np.max(
                np.linalg.norm(tri_v - centroids[:, None, :], axis=2), axis=1
            )
            max_r = float(np.max(radii))
            kd = KDTree(centroids)
            cand_pairs = kd.query_pairs(
                r=float(near_distance_factor) * 2.0 * max_r,
                output_type="ndarray",
            )
            if cand_pairs.size > 0:
                ci = cand_pairs[:, 0]
                cj = cand_pairs[:, 1]
                dists = np.linalg.norm(centroids[ci] - centroids[cj], axis=1)
                keep = dists < float(near_distance_factor) * (
                    radii[ci] + radii[cj]
                )
                adj_sets = [set(nb) for nb in near_adj_h]
                for ti_k, tj_k in zip(ci[keep], cj[keep], strict=True):
                    ti_i, tj_i = int(ti_k), int(tj_k)
                    if tj_i not in adj_sets[ti_i]:
                        adj_sets[ti_i].add(tj_i)
                        adj_sets[tj_i].add(ti_i)
                near_adj_h = [sorted(s) for s in adj_sets]

        pt_l: list[int] = []
        ps_l: list[int] = []
        close_pt_l: list[int] = []
        close_ps_l: list[int] = []
        touch_sets = [
            set(mesh.touching_neighbors[ti]) for ti in range(self.n_triangles)
        ]
        for ti in range(self.n_triangles):
            for tj in near_adj_h[ti]:
                if tj in touch_sets[ti]:
                    pt_l.append(ti)
                    ps_l.append(tj)
                else:
                    close_pt_l.append(ti)
                    close_ps_l.append(tj)

        # Higher-order quadrature for close non-touching opposite-wall pairs
        # (e.g. close 2-sphere gaps or thin plates) to preserve strict SPD!
        close_n_gl = max(int(near_subdiv_gl), 12)
        if close_pt_l and close_n_gl > near_subdiv_gl:
            tc_gl, wc_gl = leggauss(close_n_gl)
            sc_gl = 0.5 * (tc_gl + 1.0)
            wsc_gl = 0.5 * wc_gl
            ssc, ttc = np.meshgrid(sc_gl, sc_gl, indexing="ij")
            uv_cl = np.column_stack([ssc.ravel(), ((1.0 - ssc) * ttc).ravel()])
            w_cl = ((1.0 - ssc) * (wsc_gl[:, None] * wsc_gl[None, :])).ravel()
            n_cl = int(uv_cl.shape[0])
            _, dpu_cl, dpv_cl = _fe_triangle_basis_and_grad(uv_cl, fe_order)
            cl_tris = sorted(set(close_pt_l) | set(close_ps_l))
            cl_map = {t_i: idx for idx, t_i in enumerate(cl_tris)}
            cl_xyz = np.empty((len(cl_tris), n_cl, 3), dtype=np.float64)
            cl_curl = np.empty(
                (len(cl_tris), n_cl, self.n_loc, 3), dtype=np.float64
            )
            for idx_c, t_i in enumerate(cl_tris):
                xc, _, _, dxc_u, dxc_v = _eval_curved_tri_with_tangents(
                    mesh, t_i, uv_cl
                )
                cl_xyz[idx_c] = xc
                cl_curl[idx_c] = (
                    dpu_cl[:, :, None] * dxc_v[:, None, :]
                    - dpv_cl[:, :, None] * dxc_u[:, None, :]
                ) * w_cl[:, None, None]
            cl_pt_loc = np.asarray(
                [cl_map[t_i] for t_i in close_pt_l], dtype=np.int64
            )
            cl_ps_loc = np.asarray(
                [cl_map[t_j] for t_j in close_ps_l], dtype=np.int64
            )
            n_cl_pairs = len(close_pt_l)
            cl_exact = np.empty(
                (n_cl_pairs, self.n_loc, self.n_loc), dtype=np.float64
            )
            cl_smooth = np.empty(
                (n_cl_pairs, self.n_loc, self.n_loc), dtype=np.float64
            )
            cl_pt_glob = np.asarray(close_pt_l, dtype=np.int64)
            cl_ps_glob = np.asarray(close_ps_l, dtype=np.int64)
            lib_c_cl = _get_mg_compiled_lib() if use_compiled_c else None
            if lib_c_cl is not None:
                lib_c_cl.mg_eval_maue_pairs_f64(
                    int(n_cl_pairs),
                    int(self.n_loc),
                    int(n_cl),
                    int(n_cl),
                    _mg_as_i64_ptr(cl_pt_loc),
                    _mg_as_i64_ptr(cl_ps_loc),
                    _mg_as_f64_ptr(cl_xyz),
                    _mg_as_f64_ptr(cl_curl),
                    _mg_as_f64_ptr(cl_xyz),
                    _mg_as_f64_ptr(cl_curl),
                    _mg_as_f64_ptr(cl_exact),
                    int(self.n_threads),
                )
                lib_c_cl.mg_eval_maue_pairs_f64(
                    int(n_cl_pairs),
                    int(self.n_loc),
                    int(self.n_qt),
                    int(self.n_qt),
                    _mg_as_i64_ptr(cl_pt_glob),
                    _mg_as_i64_ptr(cl_ps_glob),
                    _mg_as_f64_ptr(quad_xyz),
                    _mg_as_f64_ptr(quad_curl),
                    _mg_as_f64_ptr(quad_xyz),
                    _mg_as_f64_ptr(quad_curl),
                    _mg_as_f64_ptr(cl_smooth),
                    int(self.n_threads),
                )
            else:
                for p_i in range(n_cl_pairs):
                    li, lj = int(cl_pt_loc[p_i]), int(cl_ps_loc[p_i])
                    gi, gj = close_pt_l[p_i], close_ps_l[p_i]
                    g_cl = eval_multigrid_sl_kernel(
                        cl_xyz[li], cl_xyz[lj], self.spec
                    )
                    cl_exact[p_i] = np.einsum(
                        "iad,ij,jbd->ab",
                        cl_curl[li],
                        g_cl,
                        cl_curl[lj],
                        optimize=True,
                    )
                    g_sm = eval_multigrid_sl_kernel(
                        quad_xyz[gi], quad_xyz[gj], self.spec
                    )
                    cl_smooth[p_i] = np.einsum(
                        "iad,ij,jbd->ab",
                        quad_curl[gi],
                        g_sm,
                        quad_curl[gj],
                        optimize=True,
                    )
        else:
            pt_l.extend(close_pt_l)
            ps_l.extend(close_ps_l)
            close_pt_l = []
            close_ps_l = []
            cl_exact = np.zeros((0, self.n_loc, self.n_loc), dtype=np.float64)
            cl_smooth = np.zeros((0, self.n_loc, self.n_loc), dtype=np.float64)

        n_np = len(pt_l)
        pt_arr = np.asarray(pt_l, dtype=np.int64)
        ps_arr = np.asarray(ps_l, dtype=np.int64)

        lib_c = _get_mg_compiled_lib() if use_compiled_c else None
        if n_np > 0 and lib_c is not None:
            near_exact = np.empty((n_np, self.n_loc, self.n_loc), dtype=np.float64)
            near_smooth = np.empty((n_np, self.n_loc, self.n_loc), dtype=np.float64)
            self_smooth = np.empty(
                (self.n_triangles, self.n_loc, self.n_loc), dtype=np.float64
            )
            self_ids = np.arange(self.n_triangles, dtype=np.int64)
            lib_c.mg_eval_maue_pairs_f64(
                int(n_np),
                int(self.n_loc),
                int(n_hi),
                int(n_hi),
                _mg_as_i64_ptr(pt_arr),
                _mg_as_i64_ptr(ps_arr),
                _mg_as_f64_ptr(hi_xyz),
                _mg_as_f64_ptr(hi_curl),
                _mg_as_f64_ptr(hi_xyz),
                _mg_as_f64_ptr(hi_curl),
                _mg_as_f64_ptr(near_exact),
                int(self.n_threads),
            )
            lib_c.mg_eval_maue_pairs_f64(
                int(n_np),
                int(self.n_loc),
                int(self.n_qt),
                int(self.n_qt),
                _mg_as_i64_ptr(pt_arr),
                _mg_as_i64_ptr(ps_arr),
                _mg_as_f64_ptr(quad_xyz),
                _mg_as_f64_ptr(quad_curl),
                _mg_as_f64_ptr(quad_xyz),
                _mg_as_f64_ptr(quad_curl),
                _mg_as_f64_ptr(near_smooth),
                int(self.n_threads),
            )
            lib_c.mg_eval_maue_pairs_f64(
                int(self.n_triangles),
                int(self.n_loc),
                int(self.n_qt),
                int(self.n_qt),
                _mg_as_i64_ptr(self_ids),
                _mg_as_i64_ptr(self_ids),
                _mg_as_f64_ptr(quad_xyz),
                _mg_as_f64_ptr(quad_curl),
                _mg_as_f64_ptr(quad_xyz),
                _mg_as_f64_ptr(quad_curl),
                _mg_as_f64_ptr(self_smooth),
                int(self.n_threads),
            )
        else:
            near_exact = np.zeros((n_np, self.n_loc, self.n_loc), dtype=np.float64)
            near_smooth = np.zeros((n_np, self.n_loc, self.n_loc), dtype=np.float64)
            self_smooth = np.zeros(
                (self.n_triangles, self.n_loc, self.n_loc), dtype=np.float64
            )
            for ti in range(self.n_triangles):
                g_ii = eval_multigrid_sl_kernel(
                    quad_xyz[ti], quad_xyz[ti], self.spec
                )
                for a in range(3):
                    ca = quad_curl[ti, :, :, a]
                    self_smooth[ti] += ca.T @ g_ii @ ca
            for p_i in range(n_np):
                ti, tj = pt_l[p_i], ps_l[p_i]
                g_hi = eval_multigrid_sl_kernel(hi_xyz[ti], hi_xyz[tj], self.spec)
                g_sm = eval_multigrid_sl_kernel(
                    quad_xyz[ti], quad_xyz[tj], self.spec
                )
                for a in range(3):
                    near_exact[p_i] += (
                        hi_curl[ti, :, :, a].T @ g_hi @ hi_curl[tj, :, :, a]
                    )
                    near_smooth[p_i] += (
                        quad_curl[ti, :, :, a].T @ g_sm @ quad_curl[tj, :, :, a]
                    )

        # Assemble global sparse symmetric delta_near_csr = exact_near - smooth_near
        # AND sparse touching-element stiffness near_exact_csr for zero-Schwarz SymGS
        d_rows: list[np.ndarray] = []
        d_cols: list[np.ndarray] = []
        d_vals: list[np.ndarray] = []
        e_vals: list[np.ndarray] = []
        for ti in range(self.n_triangles):
            d_blk = self_maue[ti] - self_smooth[ti]
            dt_ids = elem_dofs[ti]
            rr, cc = np.meshgrid(dt_ids, dt_ids, indexing="ij")
            d_rows.append(rr.ravel())
            d_cols.append(cc.ravel())
            d_vals.append(d_blk.ravel())
            e_vals.append(self_maue[ti].ravel())
        for p_i in range(n_np):
            ti, tj = pt_l[p_i], ps_l[p_i]
            d_blk = near_exact[p_i] - near_smooth[p_i]
            rr, cc = np.meshgrid(elem_dofs[ti], elem_dofs[tj], indexing="ij")
            d_rows.append(rr.ravel())
            d_cols.append(cc.ravel())
            d_vals.append(d_blk.ravel())
            e_vals.append(near_exact[p_i].ravel())
        for p_i in range(len(close_pt_l)):
            ti, tj = close_pt_l[p_i], close_ps_l[p_i]
            d_blk = cl_exact[p_i] - cl_smooth[p_i]
            rr, cc = np.meshgrid(elem_dofs[ti], elem_dofs[tj], indexing="ij")
            d_rows.append(rr.ravel())
            d_cols.append(cc.ravel())
            d_vals.append(d_blk.ravel())
            e_vals.append(cl_exact[p_i].ravel())

        rows_cat = np.concatenate(d_rows)
        cols_cat = np.concatenate(d_cols)
        delta_csr = sps.coo_matrix(
            (np.concatenate(d_vals), (rows_cat, cols_cat)),
            shape=(self.n_dofs, self.n_dofs),
            dtype=np.float64,
        ).tocsr()
        self.delta_near_csr: sps.csr_matrix = (
            0.5 * (delta_csr + delta_csr.T)
        ).tocsr()
        near_ex_csr = sps.coo_matrix(
            (np.concatenate(e_vals), (rows_cat, cols_cat)),
            shape=(self.n_dofs, self.n_dofs),
            dtype=np.float64,
        ).tocsr()
        if self.stab_alpha != 0.0:
            stab_diag = self.stab_alpha * np.sum(
                self.stab_vecs * self.stab_vecs, axis=0
            )
            near_ex_csr = (near_ex_csr + sps.diags(stab_diag, format="csr")).tocsr()
        self.near_exact_csr: sps.csr_matrix = (
            0.5 * (near_ex_csr + near_ex_csr.T)
        ).tocsr()

        self._fmm: AdaptiveNativeFMM | None = None
        self._dense_mat: np.ndarray | None = None
        if matvec_backend == "fmm" or (
            matvec_backend == "auto" and self.n_dofs > 1024
        ):
            self._fmm = AdaptiveNativeFMM(
                self.quad_nodes,
                kernel="laplace",
                tol=float(fmm_tol),
                normalization="green",
                layout="Nxd",
            )
        else:
            # Explicit dense Galerkin matrix for small tests
            g_all = eval_multigrid_sl_kernel(
                self.quad_nodes, self.quad_nodes, self.spec
            )
            mat = self.delta_near_csr.toarray()
            for a in range(3):
                ca_d = self.curl_mats[a].toarray()
                mat += ca_d.T @ g_all @ ca_d
            if self.stab_alpha != 0.0:
                mat += self.stab_alpha * (self.stab_vecs.T @ self.stab_vecs)
            self._dense_mat = 0.5 * (mat + mat.T)

    def matvec(self, u: np.ndarray) -> np.ndarray:
        """Apply the strictly SPD stabilized hypersingular operator :math:`N u`."""
        vec = np.ascontiguousarray(
            np.asarray(u, dtype=np.float64).reshape(self.n_dofs)
        )
        if self._dense_mat is not None:
            return self._dense_mat @ vec
        assert self._fmm is not None
        q3 = np.vstack(
            [
                self.curl_mats[0] @ vec,
                self.curl_mats[1] @ vec,
                self.curl_mats[2] @ vec,
            ]
        )
        pot3 = self._fmm.evaluate(charges=q3, pg=1).pot
        out = (
            self.curl_mats[0].T @ pot3[0]
            + self.curl_mats[1].T @ pot3[1]
            + self.curl_mats[2].T @ pot3[2]
            + self.delta_near_csr @ vec
        )
        if self.stab_alpha != 0.0:
            s_vals = self.stab_alpha * (self.stab_vecs @ vec)
            out = out + (self.stab_vecs.T @ s_vals)
        return out

    def rhs_from_nodal_function(self, f_nodal: np.ndarray) -> np.ndarray:
        """Return Galerkin load vector ``M_gal @ f_nodal`` for nodal data."""
        f_arr = np.asarray(f_nodal, dtype=np.float64).reshape(self.n_dofs)
        return np.asarray(self.mass_matrix @ f_arr, dtype=np.float64)

    def build_multigrid(
        self, config: OctreeMultigridConfig | None = None
    ) -> OctreeBIEMultigrid:
        """Build an :class:`OctreeBIEMultigrid` preconditioner for :math:`N`."""
        base_cfg = OctreeMultigridConfig() if config is None else config
        # Galerkin N is Euclidean SPD in nodal basis (use_weight_scaling=False)
        cfg = OctreeMultigridConfig(
            **{
                **base_cfg.__dict__,
                "use_weight_scaling": False,
                "symmetrize_operator": True,
            }
        )
        m_poly = len(_total_degree_multi_indices(3, cfg.poly_degree))
        est_r = (
            8
            if cfg.basis == "trilinear_hat"
            else max(
                3, min(m_poly, (cfg.poly_degree + 1) * (cfg.poly_degree + 2) // 2)
            )
        )
        max_bot_boxes = max(4, cfg.max_bottom_dofs // est_r)
        t_tr0 = time.perf_counter()
        tree = build_occupied_box_tree(
            self.dof_nodes,
            self.spec,
            max_leaf_nodes=cfg.max_leaf_nodes,
            max_bottom_boxes=max_bot_boxes,
            max_tree_depth=cfg.max_tree_depth,
            leaf_depth=cfg.leaf_depth,
            min_coarse_levels=cfg.min_coarse_levels,
        )
        t_tree_ms = (time.perf_counter() - t_tr0) * 1e3

        c_csc = self._curl_csc
        q_nodes = self.quad_nodes
        delta_csr = self.delta_near_csr
        s_vecs = self.stab_vecs
        stab_a = self.stab_alpha
        need_fine_l1 = (cfg.basis != "trilinear_hat") and cfg.smoother in (
            "overlapping_schwarz",
            "list1_strong_coupling",
            "sym_gauss_seidel",
        )

        # Cache per-leaf incident quadrature indices & curl submatrices.
        # Fast path: C99+OpenMP compact CSR extraction (zero dense n_aq x nb!)
        lev0_t = tree.levels[0]
        n_lf_t = int(lev0_t.n_boxes)
        c0_ip = np.ascontiguousarray(c_csc[0].indptr, dtype=np.int32)
        c0_ix = np.ascontiguousarray(c_csc[0].indices, dtype=np.int32)
        c0_dt = np.ascontiguousarray(c_csc[0].data, dtype=np.float64)
        c1_ip = np.ascontiguousarray(c_csc[1].indptr, dtype=np.int32)
        c1_ix = np.ascontiguousarray(c_csc[1].indices, dtype=np.int32)
        c1_dt = np.ascontiguousarray(c_csc[1].data, dtype=np.float64)
        c2_ip = np.ascontiguousarray(c_csc[2].indptr, dtype=np.int32)
        c2_ix = np.ascontiguousarray(c_csc[2].indices, dtype=np.int32)
        c2_dt = np.ascontiguousarray(c_csc[2].data, dtype=np.float64)
        lib_c_hyp = (
            _get_mg_compiled_lib()
            if (cfg.use_compiled_c and not need_fine_l1 and n_lf_t > 0)
            else None
        )
        leaf_q_idx: list[np.ndarray] = []
        leaf_c_sub: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        c_csr_pack: (
            tuple[
                np.ndarray,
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
        if lib_c_hyp is not None:
            same_pat = int(
                np.array_equal(c0_ip, c1_ip)
                and np.array_equal(c0_ip, c2_ip)
                and np.array_equal(c0_ix, c1_ix)
                and np.array_equal(c0_ix, c2_ix)
            )
            aq_counts = np.zeros(n_lf_t, dtype=np.int64)
            nnz_counts = np.zeros(n_lf_t, dtype=np.int64)
            dummy_i64 = np.zeros(1, dtype=np.int64)
            dummy_i32 = np.zeros(1, dtype=np.int32)
            dummy_f64 = np.zeros(1, dtype=np.float64)
            lib_c_hyp.mg_extract_leaf_curl_csr_f64(
                0,
                same_pat,
                n_lf_t,
                _mg_as_i64_ptr(tree.leaf_starts),
                _mg_as_i64_ptr(tree.leaf_ends),
                _mg_as_i64_ptr(tree.perm),
                _mg_as_i32_ptr(c0_ip),
                _mg_as_i32_ptr(c0_ix),
                _mg_as_f64_ptr(c0_dt),
                _mg_as_i32_ptr(c1_ip),
                _mg_as_i32_ptr(c1_ix),
                _mg_as_f64_ptr(c1_dt),
                _mg_as_i32_ptr(c2_ip),
                _mg_as_i32_ptr(c2_ix),
                _mg_as_f64_ptr(c2_dt),
                _mg_as_i64_ptr(aq_counts),
                _mg_as_i64_ptr(dummy_i64),
                _mg_as_i64_ptr(nnz_counts),
                _mg_as_i64_ptr(dummy_i64),
                _mg_as_i64_ptr(dummy_i64),
                _mg_as_i64_ptr(dummy_i64),
                _mg_as_i32_ptr(dummy_i32),
                _mg_as_f64_ptr(dummy_f64),
                _mg_as_f64_ptr(dummy_f64),
                _mg_as_f64_ptr(dummy_f64),
                int(cfg.n_threads),
            )
            aq_ends_c = np.cumsum(aq_counts, dtype=np.int64)
            aq_starts_c = aq_ends_c - aq_counts
            nnz_ends_c = np.cumsum(nnz_counts, dtype=np.int64)
            nnz_starts_c = nnz_ends_c - nnz_counts
            tot_aq_c = int(aq_ends_c[-1])
            tot_nnz_c = int(nnz_ends_c[-1])
            aq_gidx_c = np.empty(max(1, tot_aq_c), dtype=np.int64)
            c_rcnt_c = np.zeros(max(1, tot_aq_c), dtype=np.int64)
            c_cidx_c = np.empty(max(1, tot_nnz_c), dtype=np.int32)
            c_v0_c = np.empty(max(1, tot_nnz_c), dtype=np.float64)
            c_v1_c = np.empty(max(1, tot_nnz_c), dtype=np.float64)
            c_v2_c = np.empty(max(1, tot_nnz_c), dtype=np.float64)
            if tot_nnz_c > 0:
                lib_c_hyp.mg_extract_leaf_curl_csr_f64(
                    1,
                    same_pat,
                    n_lf_t,
                    _mg_as_i64_ptr(tree.leaf_starts),
                    _mg_as_i64_ptr(tree.leaf_ends),
                    _mg_as_i64_ptr(tree.perm),
                    _mg_as_i32_ptr(c0_ip),
                    _mg_as_i32_ptr(c0_ix),
                    _mg_as_f64_ptr(c0_dt),
                    _mg_as_i32_ptr(c1_ip),
                    _mg_as_i32_ptr(c1_ix),
                    _mg_as_f64_ptr(c1_dt),
                    _mg_as_i32_ptr(c2_ip),
                    _mg_as_i32_ptr(c2_ix),
                    _mg_as_f64_ptr(c2_dt),
                    _mg_as_i64_ptr(aq_starts_c),
                    _mg_as_i64_ptr(aq_ends_c),
                    _mg_as_i64_ptr(nnz_starts_c),
                    _mg_as_i64_ptr(nnz_ends_c),
                    _mg_as_i64_ptr(aq_gidx_c),
                    _mg_as_i64_ptr(c_rcnt_c),
                    _mg_as_i32_ptr(c_cidx_c),
                    _mg_as_f64_ptr(c_v0_c),
                    _mg_as_f64_ptr(c_v1_c),
                    _mg_as_f64_ptr(c_v2_c),
                    int(cfg.n_threads),
                )
            c_rptr_c = np.zeros(tot_aq_c + 1, dtype=np.int64)
            if tot_aq_c > 0:
                np.cumsum(c_rcnt_c[:tot_aq_c], out=c_rptr_c[1:])
                aq_xyz_c = np.ascontiguousarray(
                    q_nodes[aq_gidx_c[:tot_aq_c]], dtype=np.float64
                )
            else:
                aq_xyz_c = np.zeros((1, 3), dtype=np.float64)
            c_csr_pack = (
                aq_starts_c,
                aq_ends_c,
                aq_xyz_c,
                c_rptr_c,
                c_cidx_c,
                c_v0_c,
                c_v1_c,
                c_v2_c,
            )
            leaf_q_idx = [
                aq_gidx_c[int(aq_starts_c[b]) : int(aq_ends_c[b])]
                for b in range(n_lf_t)
            ]
        else:
            for b in range(n_lf_t):
                s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
                nb = s1 - s0
                orig_b = tree.perm[s0:s1]
                rows0_l: list[np.ndarray] = []
                vals0_l: list[np.ndarray] = []
                cnt0 = np.empty(nb, dtype=np.int64)
                rows1_l: list[np.ndarray] = []
                vals1_l: list[np.ndarray] = []
                cnt1 = np.empty(nb, dtype=np.int64)
                rows2_l: list[np.ndarray] = []
                vals2_l: list[np.ndarray] = []
                cnt2 = np.empty(nb, dtype=np.int64)
                for loc_j, g_col in enumerate(orig_b.tolist()):
                    p0_0, p1_0 = int(c0_ip[g_col]), int(c0_ip[g_col + 1])
                    cnt0[loc_j] = p1_0 - p0_0
                    if p1_0 > p0_0:
                        rows0_l.append(c0_ix[p0_0:p1_0])
                        vals0_l.append(c0_dt[p0_0:p1_0])
                    p0_1, p1_1 = int(c1_ip[g_col]), int(c1_ip[g_col + 1])
                    cnt1[loc_j] = p1_1 - p0_1
                    if p1_1 > p0_1:
                        rows1_l.append(c1_ix[p0_1:p1_1])
                        vals1_l.append(c1_dt[p0_1:p1_1])
                    p0_2, p1_2 = int(c2_ip[g_col]), int(c2_ip[g_col + 1])
                    cnt2[loc_j] = p1_2 - p0_2
                    if p1_2 > p0_2:
                        rows2_l.append(c2_ix[p0_2:p1_2])
                        vals2_l.append(c2_dt[p0_2:p1_2])
                r0_cat = (
                    np.concatenate(rows0_l)
                    if rows0_l
                    else np.zeros(0, dtype=np.int64)
                )
                r1_cat = (
                    np.concatenate(rows1_l)
                    if rows1_l
                    else np.zeros(0, dtype=np.int64)
                )
                r2_cat = (
                    np.concatenate(rows2_l)
                    if rows2_l
                    else np.zeros(0, dtype=np.int64)
                )
                active_q = np.unique(np.concatenate([r0_cat, r1_cat, r2_cat]))
                n_aq = int(active_q.size)
                leaf_q_idx.append(active_q)
                m0 = np.zeros((n_aq, nb), dtype=np.float64)
                m1 = np.zeros((n_aq, nb), dtype=np.float64)
                m2 = np.zeros((n_aq, nb), dtype=np.float64)
                loc_rng = np.arange(nb, dtype=np.int64)
                if r0_cat.size > 0:
                    m0[
                        np.searchsorted(active_q, r0_cat),
                        np.repeat(loc_rng, cnt0),
                    ] = np.concatenate(vals0_l)
                if r1_cat.size > 0:
                    m1[
                        np.searchsorted(active_q, r1_cat),
                        np.repeat(loc_rng, cnt1),
                    ] = np.concatenate(vals1_l)
                if r2_cat.size > 0:
                    m2[
                        np.searchsorted(active_q, r2_cat),
                        np.repeat(loc_rng, cnt2),
                    ] = np.concatenate(vals2_l)
                leaf_c_sub.append((m0, m1, m2))

        cproj_cache: dict[
            str,
            tuple[
                tuple[int, ...],
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
            ],
        ] = {}

        def _compute_leaf_cproj_c(
            q_list: list[np.ndarray],
        ) -> tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ]:
            assert lib_c_hyp is not None and c_csr_pack is not None
            q_ids = tuple(id(q) for q in q_list)
            cached = cproj_cache.get("cur")
            if cached is not None and cached[0] == q_ids:
                return (
                    cached[1],
                    cached[2],
                    cached[3],
                    cached[4],
                    cached[5],
                    cached[6],
                    cached[7],
                )
            (
                aq_st,
                aq_en,
                _aq_xyz,
                c_rp,
                c_ci,
                c_v0,
                c_v1,
                c_v2,
            ) = c_csr_pack
            n_b = len(q_list)
            l_ranks = np.array(
                [int(q.shape[1]) for q in q_list], dtype=np.int64
            )
            q_sizes = np.array([int(q.size) for q in q_list], dtype=np.int64)
            q_offs = np.zeros(n_b, dtype=np.int64)
            if n_b > 1:
                np.cumsum(q_sizes[:-1], out=q_offs[1:])
            q_flat = (
                np.concatenate(
                    [
                        np.ascontiguousarray(q, dtype=np.float64).ravel()
                        for q in q_list
                    ]
                )
                if n_b > 0
                else np.zeros(1, dtype=np.float64)
            )
            aq_lens = aq_en - aq_st
            cp_sizes = aq_lens * l_ranks
            cp_offs = np.zeros(n_b, dtype=np.int64)
            if n_b > 1:
                np.cumsum(cp_sizes[:-1], out=cp_offs[1:])
            tot_cp = max(1, int(np.sum(cp_sizes)))
            cp0_flat = np.empty(tot_cp, dtype=np.float64)
            cp1_flat = np.empty(tot_cp, dtype=np.float64)
            cp2_flat = np.empty(tot_cp, dtype=np.float64)
            lib_c_hyp.mg_leaf_curl_spmm_f64(
                n_b,
                _mg_as_i64_ptr(aq_st),
                _mg_as_i64_ptr(aq_en),
                _mg_as_i64_ptr(c_rp),
                _mg_as_i32_ptr(c_ci),
                _mg_as_f64_ptr(c_v0),
                _mg_as_f64_ptr(c_v1),
                _mg_as_f64_ptr(c_v2),
                _mg_as_i64_ptr(l_ranks),
                _mg_as_i64_ptr(q_offs),
                _mg_as_f64_ptr(q_flat),
                _mg_as_i64_ptr(cp_offs),
                _mg_as_f64_ptr(cp0_flat),
                _mg_as_f64_ptr(cp1_flat),
                _mg_as_f64_ptr(cp2_flat),
                int(cfg.n_threads),
            )
            cproj_cache["cur"] = (
                q_ids,
                l_ranks,
                q_offs,
                q_flat,
                cp_offs,
                cp0_flat,
                cp1_flat,
                cp2_flat,
            )
            return (
                l_ranks,
                q_offs,
                q_flat,
                cp_offs,
                cp0_flat,
                cp1_flat,
                cp2_flat,
            )

        def _build_leaf_curl_moments(
            tr: OccupiedBoxTree,
            q_list: list[np.ndarray],
            s_idx_in: tuple[tuple[int, ...], ...],
            s_deg_in: int,
            skel_tol_in: float,
        ) -> tuple[np.ndarray, list[np.ndarray], float]:
            lv0 = tr.levels[0]
            n_b = lv0.n_boxes
            r_pad = max(1, max((int(q.shape[1]) for q in q_list), default=1))
            n_skel_max = len(s_idx_in)
            if c_csr_pack is not None:
                aq_st, aq_en, aq_xyz_all = (
                    c_csr_pack[0],
                    c_csr_pack[1],
                    c_csr_pack[2],
                )
                xq_batch = [
                    aq_xyz_all[int(aq_st[b]) : int(aq_en[b])]
                    if int(aq_en[b]) > int(aq_st[b])
                    else np.zeros((0, 3), dtype=np.float64)
                    for b in range(n_b)
                ]
            else:
                xq_batch = [
                    q_nodes[leaf_q_idx[b]]
                    if leaf_q_idx[b].size > 0
                    else np.zeros((0, 3), dtype=np.float64)
                    for b in range(n_b)
                ]
            sk_q_list, curl_j_l, max_j_entry = _batched_bounded_skeleton_id(
                xq_batch,
                s_idx_in,
                s_deg_in,
                tol=skel_tol_in,
                max_entry=2.0,
                max_rank=n_skel_max,
                use_compiled_c=cfg.use_compiled_c,
                n_threads=cfg.n_threads,
            )
            curl_skel_coords_l = [
                np.ascontiguousarray(xq_batch[b][sk_q_list[b]])
                if sk_q_list[b].size > 0
                else np.zeros((0, 3), dtype=np.float64)
                for b in range(n_b)
            ]
            s_pad = max(
                1,
                max((int(sc.shape[0]) for sc in curl_skel_coords_l), default=1),
            )
            curl_0 = np.zeros((n_b, 3, r_pad, s_pad), dtype=np.float64)
            if c_csr_pack is not None and lib_c_hyp is not None:
                (
                    l_ranks,
                    _q_offs,
                    _q_flat,
                    cp_offs,
                    cp0_f,
                    cp1_f,
                    cp2_f,
                ) = _compute_leaf_cproj_c(q_list)
                aq_st, aq_en = c_csr_pack[0], c_csr_pack[1]
                for b in range(n_b):
                    j_q = curl_j_l[b]
                    sb = int(j_q.shape[1])
                    rb = int(l_ranks[b])
                    n_aq_b = int(aq_en[b] - aq_st[b])
                    if sb == 0 or rb == 0 or n_aq_b == 0:
                        continue
                    o0 = int(cp_offs[b])
                    o1 = o0 + n_aq_b * rb
                    curl_0[b, 0, :rb, :sb] = (
                        cp0_f[o0:o1].reshape(n_aq_b, rb).T @ j_q
                    )
                    curl_0[b, 1, :rb, :sb] = (
                        cp1_f[o0:o1].reshape(n_aq_b, rb).T @ j_q
                    )
                    curl_0[b, 2, :rb, :sb] = (
                        cp2_f[o0:o1].reshape(n_aq_b, rb).T @ j_q
                    )
            else:
                for b in range(n_b):
                    j_q = curl_j_l[b]
                    sb = int(j_q.shape[1])
                    if sb == 0:
                        continue
                    qb = q_list[b]
                    rb = int(qb.shape[1])
                    c0_s, c1_s, c2_s = leaf_c_sub[b]
                    for a, ca_s in enumerate((c0_s, c1_s, c2_s)):
                        curl_0[b, a, :rb, :sb] = (ca_s @ qb).T @ j_q
            return curl_0, curl_skel_coords_l, max_j_entry

        def _build_leaf_near(
            tr: OccupiedBoxTree,
            q_list: list[np.ndarray],
            _sw_p: np.ndarray,
            _isw_p: np.ndarray,
            r_pad: int,
            dt_use: np.dtype[Any],
        ) -> tuple[
            np.ndarray,
            list[np.ndarray],
            dict[tuple[int, int], np.ndarray] | None,
            bool,
        ]:
            lv0 = tr.levels[0]
            n_leaves = lv0.n_boxes
            delta_perm = delta_csr[tr.perm][:, tr.perm].tocsr()
            delta_perm.sort_indices()
            if lib_c_hyp is not None and c_csr_pack is not None and n_leaves > 0:
                # Compiled C99+OpenMP fast path: zero dense leaf_c_sub,
                # cached C_a @ Q_b, 2x pair symmetry, sparse CSR diag
                (
                    aq_starts,
                    aq_ends,
                    aq_xyz,
                    c_row_ptr,
                    c_col_idx,
                    c_v0_f,
                    c_v1_f,
                    c_v2_f,
                ) = c_csr_pack
                (
                    l_ranks,
                    q_offs,
                    q_flat,
                    cp_offs,
                    cp0_flat,
                    cp1_flat,
                    cp2_flat,
                ) = _compute_leaf_cproj_c(q_list)
                r1_nc = int(s_vecs.shape[0]) if stab_a != 0.0 else 0
                sv_proj_offs = np.zeros(n_leaves, dtype=np.int64)
                sv_proj_parts: list[np.ndarray] = []
                svp_pos = 0
                if r1_nc > 0:
                    for b in range(n_leaves):
                        sv_proj_offs[b] = svp_pos
                        s0_b, s1_b = (
                            int(tr.leaf_starts[b]),
                            int(tr.leaf_ends[b]),
                        )
                        svp = np.ascontiguousarray(
                            s_vecs[:, tr.perm[s0_b:s1_b]] @ q_list[b],
                            dtype=np.float64,
                        )
                        sv_proj_parts.append(svp.ravel())
                        svp_pos += int(svp.size)
                sv_proj_flat = (
                    np.concatenate(sv_proj_parts) if sv_proj_parts else None
                )
                d_indptr = np.ascontiguousarray(delta_perm.indptr, dtype=np.int32)
                d_indices = np.ascontiguousarray(
                    delta_perm.indices, dtype=np.int32
                )
                d_data = np.ascontiguousarray(delta_perm.data, dtype=np.float64)
                l1_out = np.zeros(
                    (lv0.n_list1_pairs, r_pad, r_pad), dtype=np.float64
                )
                l1_t_c = np.ascontiguousarray(lv0.list1_tgt, dtype=np.int64)
                l1_s_c = np.ascontiguousarray(lv0.list1_src, dtype=np.int64)
                rev_l1 = _build_reverse_pair_map(l1_t_c, l1_s_c)
                lib_c_hyp.mg_project_maue_leaf_list1_f64(
                    int(lv0.n_list1_pairs),
                    int(r_pad),
                    _mg_as_i64_ptr(l1_t_c),
                    _mg_as_i64_ptr(l1_s_c),
                    _mg_as_i64_ptr(rev_l1),
                    _mg_as_i64_ptr(l_ranks),
                    _mg_as_i64_ptr(tr.leaf_starts),
                    _mg_as_i64_ptr(tr.leaf_ends),
                    _mg_as_i64_ptr(aq_starts),
                    _mg_as_i64_ptr(aq_ends),
                    _mg_as_f64_ptr(aq_xyz),
                    _mg_as_i64_ptr(cp_offs),
                    _mg_as_f64_ptr(cp0_flat),
                    _mg_as_f64_ptr(cp1_flat),
                    _mg_as_f64_ptr(cp2_flat),
                    1 if delta_perm.nnz > 0 else 0,
                    _mg_as_i32_ptr(d_indptr),
                    _mg_as_i32_ptr(d_indices),
                    _mg_as_f64_ptr(d_data),
                    _mg_as_f64_ptr(q_flat),
                    _mg_as_i64_ptr(q_offs),
                    int(r1_nc),
                    float(stab_a),
                    _mg_as_f64_ptr(sv_proj_flat),
                    _mg_as_i64_ptr(sv_proj_offs),
                    _mg_as_f64_ptr(l1_out),
                    int(cfg.n_threads),
                )

                # Build diagonal leaf blocks via 2-step sparse+symmetric C99
                # (skip dense when hat + Jacobi/SGS)
                d0_list_c: list[np.ndarray] = []
                if cfg.basis == "trilinear_hat" and cfg.smoother in (
                    "damped_jacobi",
                    "sym_gauss_seidel",
                ):
                    d0_list_c = [
                        np.zeros((0, 0), dtype=np.float64)
                        for _ in range(n_leaves)
                    ]
                else:
                    leaf_ns = tr.leaf_ends - tr.leaf_starts
                    diag_offs = np.zeros(n_leaves, dtype=np.int64)
                    if n_leaves > 1:
                        np.cumsum(leaf_ns[:-1] * leaf_ns[:-1], out=diag_offs[1:])
                    diag_flat = np.zeros(
                        max(1, int(np.sum(leaf_ns * leaf_ns))), dtype=np.float64
                    )
                    sv_lf_offs = np.zeros(n_leaves, dtype=np.int64)
                    sv_lf_parts: list[np.ndarray] = []
                    svl_pos = 0
                    if r1_nc > 0:
                        for b in range(n_leaves):
                            sv_lf_offs[b] = svl_pos
                            s0_b, s1_b = (
                                int(tr.leaf_starts[b]),
                                int(tr.leaf_ends[b]),
                            )
                            svb = np.ascontiguousarray(
                                s_vecs[:, tr.perm[s0_b:s1_b]], dtype=np.float64
                            )
                            sv_lf_parts.append(svb.ravel())
                            svl_pos += int(svb.size)
                    sv_lf_flat = (
                        np.concatenate(sv_lf_parts) if sv_lf_parts else None
                    )
                    lib_c_hyp.mg_project_maue_leaf_diag_sparse_f64(
                        int(n_leaves),
                        _mg_as_i64_ptr(tr.leaf_starts),
                        _mg_as_i64_ptr(tr.leaf_ends),
                        _mg_as_i64_ptr(aq_starts),
                        _mg_as_i64_ptr(aq_ends),
                        _mg_as_f64_ptr(aq_xyz),
                        _mg_as_i64_ptr(c_row_ptr),
                        _mg_as_i32_ptr(c_col_idx),
                        _mg_as_f64_ptr(c_v0_f),
                        _mg_as_f64_ptr(c_v1_f),
                        _mg_as_f64_ptr(c_v2_f),
                        _mg_as_i32_ptr(d_indptr) if delta_perm.nnz > 0 else None,
                        _mg_as_i32_ptr(d_indices) if delta_perm.nnz > 0 else None,
                        _mg_as_f64_ptr(d_data) if delta_perm.nnz > 0 else None,
                        int(r1_nc),
                        float(stab_a),
                        _mg_as_f64_ptr(sv_lf_flat),
                        _mg_as_i64_ptr(sv_lf_offs),
                        _mg_as_i64_ptr(diag_offs),
                        _mg_as_f64_ptr(diag_flat),
                        int(cfg.n_threads),
                    )
                    for b in range(n_leaves):
                        nb = int(leaf_ns[b])
                        o0 = int(diag_offs[b])
                        d0_list_c.append(
                            diag_flat[o0 : o0 + nb * nb].reshape(nb, nb).copy()
                        )
                return l1_out, d0_list_c, None, True

            l1_out = np.zeros((lv0.n_list1_pairs, r_pad, r_pad), dtype=dt_use)
            d0_list: list[np.ndarray] = [
                np.zeros((0, 0), dtype=dt_use) for _ in range(n_leaves)
            ]
            fine_l1: dict[tuple[int, int], np.ndarray] | None = (
                {} if need_fine_l1 else None
            )
            for k_p in range(lv0.n_list1_pairs):
                bt = int(lv0.list1_tgt[k_p])
                bs = int(lv0.list1_src[k_p])
                s0_t, s1_t = int(tr.leaf_starts[bt]), int(tr.leaf_ends[bt])
                s0_s, s1_s = int(tr.leaf_starts[bs]), int(tr.leaf_ends[bs])
                orig_t = tr.perm[s0_t:s1_t]
                orig_s = tr.perm[s0_s:s1_s]
                aq_t = leaf_q_idx[bt]
                aq_s = leaf_q_idx[bs]
                mat = delta_perm[s0_t:s1_t, s0_s:s1_s].toarray()
                if aq_t.size > 0 and aq_s.size > 0:
                    g_ts = eval_multigrid_sl_kernel(
                        q_nodes[aq_t], q_nodes[aq_s], self.spec
                    )
                    ct0, ct1, ct2 = leaf_c_sub[bt]
                    cs0, cs1, cs2 = leaf_c_sub[bs]
                    mat += ct0.T @ g_ts @ cs0
                    mat += ct1.T @ g_ts @ cs1
                    mat += ct2.T @ g_ts @ cs2
                if stab_a != 0.0:
                    mat += stab_a * (s_vecs[:, orig_t].T @ s_vecs[:, orig_s])
                if bt == bs:
                    mat = 0.5 * (mat + mat.T)
                    d0_list[bt] = mat
                if fine_l1 is not None:
                    fine_l1[(bt, bs)] = mat
                qt = q_list[bt]
                qs = q_list[bs]
                l1_out[k_p, : qt.shape[1], : qs.shape[1]] = qt.T @ mat @ qs
            return l1_out, d0_list, fine_l1, False

        def _get_leaf_c_csr_pair(
            b: int,
        ) -> tuple[sps.csr_matrix, sps.csr_matrix, sps.csr_matrix]:
            assert c_csr_pack is not None
            aq_st, aq_en, _xyz, c_rp, c_ci, c_v0, c_v1, c_v2 = c_csr_pack
            q0, q1 = int(aq_st[b]), int(aq_en[b])
            nb = int(tree.leaf_ends[b] - tree.leaf_starts[b])
            p0, p1 = int(c_rp[q0]), int(c_rp[q1])
            ip_loc = (c_rp[q0 : q1 + 1] - p0).astype(np.int32)
            ix_loc = c_ci[p0:p1]
            sh = (q1 - q0, nb)
            return (
                sps.csr_matrix((c_v0[p0:p1], ix_loc, ip_loc), shape=sh),
                sps.csr_matrix((c_v1[p0:p1], ix_loc, ip_loc), shape=sh),
                sps.csr_matrix((c_v2[p0:p1], ix_loc, ip_loc), shape=sh),
            )

        def _eval_leaf_far_pair(bt: int, bs: int) -> np.ndarray:
            s0_t, s1_t = int(tree.leaf_starts[bt]), int(tree.leaf_ends[bt])
            s0_s, s1_s = int(tree.leaf_starts[bs]), int(tree.leaf_ends[bs])
            orig_t = tree.perm[s0_t:s1_t]
            orig_s = tree.perm[s0_s:s1_s]
            mat = np.zeros((s1_t - s0_t, s1_s - s0_s), dtype=np.float64)
            aq_t = leaf_q_idx[bt]
            aq_s = leaf_q_idx[bs]
            if aq_t.size > 0 and aq_s.size > 0:
                g_ts = eval_multigrid_sl_kernel(
                    q_nodes[aq_t], q_nodes[aq_s], self.spec
                )
                if leaf_c_sub:
                    ct0, ct1, ct2 = leaf_c_sub[bt]
                    cs0, cs1, cs2 = leaf_c_sub[bs]
                    mat += ct0.T @ g_ts @ cs0
                    mat += ct1.T @ g_ts @ cs1
                    mat += ct2.T @ g_ts @ cs2
                else:
                    ct0_s, ct1_s, ct2_s = _get_leaf_c_csr_pair(bt)
                    cs0_s, cs1_s, cs2_s = _get_leaf_c_csr_pair(bs)
                    mat += ct0_s.T @ (g_ts @ cs0_s.toarray())
                    mat += ct1_s.T @ (g_ts @ cs1_s.toarray())
                    mat += ct2_s.T @ (g_ts @ cs2_s.toarray())
            if stab_a != 0.0:
                mat += stab_a * (s_vecs[:, orig_t].T @ s_vecs[:, orig_s])
            return mat

        near_perm_csr = (
            self.near_exact_csr[tree.perm][:, tree.perm].tocsr()
            if (
                cfg.basis == "trilinear_hat"
                and cfg.smoother in ("sym_gauss_seidel", "damped_jacobi")
            )
            else None
        )
        # Vectorized DOF adjacency graph from elem_dofs (zero Python double loop)
        rr_adj = np.repeat(self.elem_dofs, self.n_loc, axis=1).ravel()
        cc_adj = np.tile(self.elem_dofs, (1, self.n_loc)).ravel()
        off_d = rr_adj != cc_adj
        adj_csr = sps.csr_matrix(
            (
                np.ones(int(np.count_nonzero(off_d)), dtype=np.int8),
                (rr_adj[off_d], cc_adj[off_d]),
            ),
            shape=(self.n_dofs, self.n_dofs),
        )
        adj_csr.sum_duplicates()
        adj_csr.sort_indices()
        adj_ip = adj_csr.indptr
        adj_ix = adj_csr.indices
        dof_neighbors = tuple(
            tuple(adj_ix[int(adj_ip[i]) : int(adj_ip[i + 1])].tolist())
            for i in range(self.n_dofs)
        )
        return OctreeBIEMultigrid._assemble_from_leaf_near_blocks(
            nodes=self.dof_nodes,
            normals=self.dof_normals,
            weights=np.maximum(self.mass_vec, 1e-30),
            spec=self.spec,
            alpha=0.0,
            beta=0.0,
            gamma=0.0,
            config=cfg,
            tree=tree,
            t_tree_ms=t_tree_ms,
            leaf_near_builder=_build_leaf_near,
            is_complex=False,
            fine_matvec=self.matvec,
            leaf_hypersingular_curl_builder=_build_leaf_curl_moments,
            rank1_stab_vec=self.stab_vecs,
            rank1_stab_alpha=self.stab_alpha,
            leaf_far_pair_eval=_eval_leaf_far_pair,
            fine_near_csr=near_perm_csr,
            node_neighbors=dof_neighbors,
            surface_component_ids=self.component_labels,
        )


class TriangularVectorSurfaceBIEOperator:
    """High-order 3D vector BIE operator on an unstructured triangular mesh.

    Discretizes coupled 3-component boundary integral equations
    :math:`(\\alpha I + \\beta D + \\gamma S + \\alpha_n N_1)\\boldsymbol{\\sigma} =
    \\mathbf{b}` for 3D Stokes (Stokeslet SLP and Stresslet DLP with optional
    rank-1 normal stabilization/completion :math:`N_1`) and 3D Navier linear
    elasticity (Kelvinlet SLP and Traction DLP), using exact 3-subtriangle
    Duffy singular self-triangle blocks, compiled C99+OpenMP upsampled
    near-triangle blocks, and dense, compiled C99+OpenMP direct, or
    :class:`~volumential.fmm.classical_kernels_native.AdaptiveStokes3DFMM`
    matvecs.
    """

    def __init__(
        self,
        mesh: TriangularSurfaceMesh,
        spec: MultigridKernelSpec,
        *,
        alpha: float = -0.5,
        beta: float = 1.0,
        gamma: float = 0.0,
        rank1_normal_alpha: float = 0.0,
        n_duffy_gl: int = 6,
        near_subdiv_gl: int = 5,
        near_distance_factor: float = 0.0,
        matvec_backend: MatvecBackendMode = "auto",
        fmm_tol: float = 1e-8,
        symmetrize: bool = False,
        use_compiled_c: bool = True,
        n_threads: int = 0,
    ) -> None:
        if not spec.is_vector:
            raise ValueError(
                "TriangularVectorSurfaceBIEOperator requires spec.family in "
                f"{sorted(_VECTOR_MG_FAMILIES)}, got {spec.family!r}"
            )
        self.mesh = mesh
        self.spec = spec
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.rank1_normal_alpha = float(rank1_normal_alpha)
        self.is_complex = False
        self.dtype = np.dtype(np.float64)
        self.n_components = 3
        self.n_nodes = mesh.n_nodes
        self.n_dofs = 3 * mesh.n_nodes
        self.n_triangles = mesh.n_triangles
        self.n_q = mesh.n_q
        self.matvec_backend: MatvecBackendMode = matvec_backend
        self.fmm_tol = float(fmm_tol)
        self.symmetrize = bool(symmetrize)
        self.use_compiled_c = bool(use_compiled_c)
        self.n_threads = int(n_threads)
        self.dof_weights = np.repeat(mesh.quad_weights, 3)

        # Precompute 3-subtriangle Duffy rules and Lagrange eval per local node
        duffy_rules: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for a in range(self.n_q):
            u0, v0 = float(mesh.ref_uv[a, 0]), float(mesh.ref_uv[a, 1])
            uv_d, w_d = _triangle_duffy_self_nodes(u0, v0, n_duffy_gl)
            l_d = _triangle_lagrange_eval(mesh.ref_uv, uv_d)
            duffy_rules.append((uv_d, w_d, l_d))

        # Upsampled rule on reference triangle for touching/close neighbors
        t_gl, w_gl = leggauss(near_subdiv_gl)
        s_gl = 0.5 * (t_gl + 1.0)
        ws_gl = 0.5 * w_gl
        ss, tt = np.meshgrid(s_gl, s_gl, indexing="ij")
        uv_hi = np.column_stack([ss.ravel(), ((1.0 - ss) * tt).ravel()])
        w_hi = ((1.0 - ss) * (ws_gl[:, None] * ws_gl[None, :])).ravel()
        l_hi = np.ascontiguousarray(
            _triangle_lagrange_eval(mesh.ref_uv, uv_hi), dtype=np.float64
        )
        n_hi = int(uv_hi.shape[0])

        hi_xyz = np.empty((self.n_triangles, n_hi, 3), dtype=np.float64)
        hi_nrm = np.empty((self.n_triangles, n_hi, 3), dtype=np.float64)
        hi_wts = np.empty((self.n_triangles, n_hi), dtype=np.float64)
        for t_idx in range(self.n_triangles):
            xh, nh, jh = mesh.eval_curved_tri(t_idx, uv_hi)
            hi_xyz[t_idx] = xh
            hi_nrm[t_idx] = nh
            hi_wts[t_idx] = jh * w_hi

        # Assemble exact Duffy singular self-triangle blocks: (3*n_q, 3*n_q)
        n3 = 3 * self.n_q
        self.self_blocks: list[np.ndarray] = []
        for t_idx in range(self.n_triangles):
            sl = slice(t_idx * self.n_q, (t_idx + 1) * self.n_q)
            xt_nodes = mesh.nodes[sl]
            blk = np.zeros((n3, n3), dtype=np.float64)
            for a in range(self.n_q):
                uv_d, w_d, l_d = duffy_rules[a]
                xs, ns, js = mesh.eval_curved_tri(t_idx, uv_d)
                ws = js * w_d
                xt_a = xt_nodes[a : a + 1]
                k_a = np.zeros((xs.shape[0], 3, 3), dtype=np.float64)
                if abs(self.beta) > 0.0:
                    k_a += self.beta * eval_multigrid_vec_dl_kernel(
                        xt_a, xs, ns, spec
                    )[0]
                if abs(self.gamma) > 0.0:
                    k_a += self.gamma * eval_multigrid_vec_sl_kernel(
                        xt_a, xs, spec
                    )[0]
                # Contract quadrature weights and Lagrange basis l_d (n_d, n_q)
                kw = k_a * ws[:, None, None]
                # (3, n_q, 3) -> reshape to (3, 3*n_q)
                row_3 = np.einsum("hij,hb->ibj", kw, l_d).reshape(3, n3)
                blk[3 * a : 3 * a + 3, :] = row_3
            self.self_blocks.append(blk)

        # Build near-triangle adjacency (touching + optional close-gap pairs)
        near_adj: list[list[int]] = [
            list(mesh.touching_neighbors[ti]) for ti in range(self.n_triangles)
        ]
        if near_distance_factor > 0.0 and self.n_triangles > 1:
            tri_v = mesh.vertices[mesh.triangles]
            centroids = np.mean(tri_v, axis=1)
            radii = np.max(
                np.linalg.norm(tri_v - centroids[:, None, :], axis=2), axis=1
            )
            max_r = float(np.max(radii))
            kd = KDTree(centroids)
            cand_pairs = kd.query_pairs(
                r=float(near_distance_factor) * 2.0 * max_r,
                output_type="ndarray",
            )
            if cand_pairs.size > 0:
                ci = cand_pairs[:, 0]
                cj = cand_pairs[:, 1]
                dists = np.linalg.norm(centroids[ci] - centroids[cj], axis=1)
                keep = dists < float(near_distance_factor) * (
                    radii[ci] + radii[cj]
                )
                adj_sets = [set(nb) for nb in near_adj]
                for ti_k, tj_k in zip(ci[keep], cj[keep], strict=True):
                    ti_i, tj_i = int(ti_k), int(tj_k)
                    if tj_i not in adj_sets[ti_i]:
                        adj_sets[ti_i].add(tj_i)
                        adj_sets[tj_i].add(ti_i)
                near_adj = [sorted(s) for s in adj_sets]
        self._near_adj: tuple[tuple[int, ...], ...] = tuple(
            tuple(nb) for nb in near_adj
        )

        # Assemble upsampled near-triangle blocks (compiled C99+OpenMP fast path)
        self.near_blocks: dict[tuple[int, int], np.ndarray] = {}
        vec_fam_code = 0 if spec.family == "stokes" else 1
        mu_val = (
            float(spec.viscosity)
            if spec.family == "stokes"
            else float(spec.shear_modulus)
        )
        nu_val = float(spec.poisson_ratio)
        lib_c = (
            _get_mg_compiled_lib()
            if (use_compiled_c and self.n_triangles > 0)
            else None
        )
        if lib_c is not None:
            pt_list: list[int] = []
            ps_list: list[int] = []
            for ti in range(self.n_triangles):
                for tj in self._near_adj[ti]:
                    pt_list.append(ti)
                    ps_list.append(tj)
            n_np = len(pt_list)
            if n_np > 0:
                pt_arr = np.asarray(pt_list, dtype=np.int64)
                ps_arr = np.asarray(ps_list, dtype=np.int64)
                tgt_xyz = np.ascontiguousarray(mesh.nodes, dtype=np.float64)
                out_near = np.empty((n_np, n3, n3), dtype=np.float64)
                lib_c.mg_eval_vec_tri_near_pairs_f64(
                    int(vec_fam_code),
                    float(mu_val),
                    float(nu_val),
                    float(self.beta),
                    float(self.gamma),
                    int(n_np),
                    int(self.n_q),
                    int(n_hi),
                    _mg_as_i64_ptr(pt_arr),
                    _mg_as_i64_ptr(ps_arr),
                    _mg_as_f64_ptr(tgt_xyz),
                    _mg_as_f64_ptr(hi_xyz),
                    _mg_as_f64_ptr(hi_nrm),
                    _mg_as_f64_ptr(hi_wts),
                    _mg_as_f64_ptr(l_hi),
                    _mg_as_f64_ptr(out_near),
                    int(self.n_threads),
                )
                for p_i in range(n_np):
                    self.near_blocks[(pt_list[p_i], ps_list[p_i])] = out_near[
                        p_i
                    ]
        else:
            for ti in range(self.n_triangles):
                sl_t = slice(ti * self.n_q, (ti + 1) * self.n_q)
                xt = mesh.nodes[sl_t]
                for tj in self._near_adj[ti]:
                    xh, nh, wh = hi_xyz[tj], hi_nrm[tj], hi_wts[tj]
                    k_tot = np.zeros(
                        (self.n_q, n_hi, 3, 3), dtype=np.float64
                    )
                    if abs(self.beta) > 0.0:
                        k_tot += self.beta * eval_multigrid_vec_dl_kernel(
                            xt, xh, nh, spec
                        )
                    if abs(self.gamma) > 0.0:
                        k_tot += self.gamma * eval_multigrid_vec_sl_kernel(
                            xt, xh, spec
                        )
                    kw = k_tot * wh[None, :, None, None]
                    self.near_blocks[(ti, tj)] = np.einsum(
                        "ahij,hb->aibj", kw, l_hi
                    ).reshape(n3, n3)

        # Optional W^{1/2}-similarity symmetrization of self and near blocks
        if self.symmetrize:
            sw = np.sqrt(np.maximum(self.dof_weights, 1e-30))
            isw = 1.0 / sw
            for ti in range(self.n_triangles):
                sl_i = slice(ti * n3, (ti + 1) * n3)
                b_s = (sw[sl_i, None] * self.self_blocks[ti]) * isw[None, sl_i]
                b_s = 0.5 * (b_s + b_s.T)
                self.self_blocks[ti] = (isw[sl_i, None] * b_s) * sw[None, sl_i]
            visited_p: set[tuple[int, int]] = set()
            for (ti, tj), blk_ij in list(self.near_blocks.items()):
                if (ti, tj) in visited_p or (tj, ti) not in self.near_blocks:
                    continue
                sl_i = slice(ti * n3, (ti + 1) * n3)
                sl_j = slice(tj * n3, (tj + 1) * n3)
                bij_s = (sw[sl_i, None] * blk_ij) * isw[None, sl_j]
                bji_s = (
                    sw[sl_j, None] * self.near_blocks[(tj, ti)]
                ) * isw[None, sl_i]
                avg_s = 0.5 * (bij_s + bji_s.T)
                self.near_blocks[(ti, tj)] = (
                    isw[sl_i, None] * avg_s
                ) * sw[None, sl_j]
                self.near_blocks[(tj, ti)] = (
                    isw[sl_j, None] * avg_s.T
                ) * sw[None, sl_i]
                visited_p.add((ti, tj))
                visited_p.add((tj, ti))

        self.element_offsets = (
            np.arange(self.n_triangles + 1, dtype=np.int64) * self.n_q
        )
        # Connected surface components for per-component Stokes normal completion
        tri_comp = np.full(self.n_triangles, -1, dtype=np.int64)
        n_mcomp = 0
        for t0 in range(self.n_triangles):
            if tri_comp[t0] != -1:
                continue
            tri_comp[t0] = n_mcomp
            q_c = [t0]
            while q_c:
                tc = q_c.pop()
                for tn in mesh.touching_neighbors[tc]:
                    tni = int(tn)
                    if tri_comp[tni] == -1:
                        tri_comp[tni] = n_mcomp
                        q_c.append(tni)
            n_mcomp += 1
        self.n_surface_components = int(n_mcomp)
        self.node_component_ids = np.repeat(tri_comp, self.n_q)
        self._comp_normal_t = np.zeros(
            (n_mcomp, self.n_dofs), dtype=np.float64
        )
        self._comp_normal_sw = np.zeros(
            (n_mcomp, self.n_dofs), dtype=np.float64
        )
        for cid in range(n_mcomp):
            mask_n = self.node_component_ids == cid
            n_c = np.zeros((self.n_nodes, 3), dtype=np.float64)
            n_c[mask_n] = mesh.normals[mask_n]
            self._comp_normal_t[cid] = n_c.reshape(self.n_dofs)
            self._comp_normal_sw[cid] = (
                n_c * mesh.quad_weights[:, None]
            ).reshape(self.n_dofs)

        self._xyz_c = np.ascontiguousarray(mesh.nodes, dtype=np.float64)
        self._nrm_c = np.ascontiguousarray(mesh.normals, dtype=np.float64)
        self._delta_near_bsr: sps.bsr_matrix = self._build_delta_near_bsr()
        self._dense_mat: np.ndarray | None = None
        self._stokes_fmm: AdaptiveStokes3DFMM | None = None

        # Exact Cauchy principal-value self-diagonal correction for 3D Navier
        # linear elasticity double-layer traction via the Somigliana constant-
        # translation identity: PV int_{Gamma_c} T(x, y) dS_y = -0.5 * I_3
        if (
            spec.family == "navier_elasticity"
            and abs(self.beta) > 0.0
            and abs(self.gamma) == 0.0
        ):
            self._apply_navier_dl_cauchy_pv_correction()

        use_fmm = matvec_backend == "fmm" and spec.family == "stokes"
        if use_fmm:
            self._stokes_fmm = AdaptiveStokes3DFMM(
                mesh.nodes,
                tol=self.fmm_tol,
                viscosity=float(spec.viscosity),
                layout="Nxd",
            )
        elif matvec_backend == "dense" or (
            matvec_backend == "auto" and self.n_dofs <= 2400
        ):
            self._dense_mat = self._assemble_dense_matrix()

    def _apply_navier_dl_cauchy_pv_correction(self) -> None:
        """Apply exact Cauchy PV self-node diagonal correction for Navier DLP.

        Uses the exact Somigliana rigid-translation identity
        :math:`\\operatorname{PV}\\int_{\\Gamma_c} T(\\mathbf{x}, \\mathbf{y})
        \\,dS(\\mathbf{y}) = -\\frac{1}{2} I_3` on each closed surface
        component :math:`\\Gamma_c` to determine the exact :math:`3 \\times 3`
        self-node diagonal block of :math:`D_{\\mathrm{Navier}}` in :math:`O(N)`
        (3 constant-vector matvecs per component) and updates ``self_blocks``
        and ``_delta_near_bsr`` consistently.
        """
        lib_c = _get_mg_compiled_lib() if self.use_compiled_c else None
        nq = self.n_q
        diag_corr = np.zeros((self.n_nodes, 3, 3), dtype=np.float64)
        for cid in range(self.n_surface_components):
            mask_n = self.node_component_ids == cid
            w_c = np.where(mask_n, self.mesh.quad_weights, 0.0)
            for k in range(3):
                e_k = np.zeros((self.n_nodes, 3), dtype=np.float64)
                e_k[mask_n, k] = 1.0
                e_flat = e_k.ravel()
                sw_flat = (e_k * w_c[:, None]).ravel()
                if lib_c is not None:
                    out_far = np.empty(self.n_dofs, dtype=np.float64)
                    lib_c.mg_apply_vec_far_direct_f64(
                        1,
                        float(self.spec.shear_modulus),
                        float(self.spec.poisson_ratio),
                        float(self.beta),
                        0.0,
                        int(self.n_nodes),
                        _mg_as_f64_ptr(self._xyz_c),
                        _mg_as_f64_ptr(self._nrm_c),
                        _mg_as_f64_ptr(sw_flat),
                        _mg_as_f64_ptr(out_far),
                        int(self.n_threads),
                    )
                else:
                    out_far = np.zeros(self.n_dofs, dtype=np.float64)
                    sw_3 = sw_flat.reshape(self.n_nodes, 3)
                    chunk = 256
                    for i0 in range(0, self.n_nodes, chunk):
                        i1 = min(self.n_nodes, i0 + chunk)
                        kd = eval_multigrid_vec_dl_kernel(
                            self.mesh.nodes[i0:i1],
                            self.mesh.nodes,
                            self.mesh.normals,
                            self.spec,
                        )
                        out_far[3 * i0 : 3 * i1] = (
                            self.beta * np.einsum("tsij,sj->ti", kd, sw_3)
                        ).ravel()
                row_sum = (out_far + (self._delta_near_bsr @ e_flat)).reshape(
                    self.n_nodes, 3
                )
                target_k = np.zeros(3, dtype=np.float64)
                target_k[k] = -0.5 * self.beta
                diag_corr[mask_n, :, k] = target_k[None, :] - row_sum[mask_n]

        for ti in range(self.n_triangles):
            blk = self.self_blocks[ti]
            for a in range(nq):
                gn = ti * nq + a
                blk[3 * a : 3 * a + 3, 3 * a : 3 * a + 3] += diag_corr[gn]
        self._delta_near_bsr = self._build_delta_near_bsr()

    def _build_delta_near_bsr(self) -> sps.bsr_matrix:
        """Pack exact ``(singular_near - smooth_near)`` 3n_q x 3n_q blocks."""
        nq = self.n_q
        n3 = 3 * nq
        tgts: list[int] = []
        srcs: list[int] = []
        blks: list[np.ndarray] = []
        for ti in range(self.n_triangles):
            sl_i = slice(ti * nq, (ti + 1) * nq)
            xt = self.mesh.nodes[sl_i]
            k_sm = np.zeros((nq, nq, 3, 3), dtype=np.float64)
            if abs(self.beta) > 0.0:
                k_sm += self.beta * eval_multigrid_vec_dl_kernel(
                    xt, xt, self.mesh.normals[sl_i], self.spec
                )
            if abs(self.gamma) > 0.0:
                k_sm += self.gamma * eval_multigrid_vec_sl_kernel(
                    xt, xt, self.spec
                )
            k_sm_m = (
                (k_sm * self.mesh.quad_weights[None, sl_i, None, None])
                .transpose(0, 2, 1, 3)
                .reshape(n3, n3)
            )
            tgts.append(ti)
            srcs.append(ti)
            blks.append(self.self_blocks[ti] - k_sm_m)
            for tj in self._near_adj[ti]:
                sl_j = slice(tj * nq, (tj + 1) * nq)
                xs = self.mesh.nodes[sl_j]
                ns = self.mesh.normals[sl_j]
                k_sm = np.zeros((nq, nq, 3, 3), dtype=np.float64)
                if abs(self.beta) > 0.0:
                    k_sm += self.beta * eval_multigrid_vec_dl_kernel(
                        xt, xs, ns, self.spec
                    )
                if abs(self.gamma) > 0.0:
                    k_sm += self.gamma * eval_multigrid_vec_sl_kernel(
                        xt, xs, self.spec
                    )
                k_sm_m = (
                    (k_sm * self.mesh.quad_weights[None, sl_j, None, None])
                    .transpose(0, 2, 1, 3)
                    .reshape(n3, n3)
                )
                tgts.append(ti)
                srcs.append(tj)
                blks.append(self.near_blocks[(ti, tj)] - k_sm_m)
        return _build_bsr_from_box_pairs(
            np.asarray(blks, dtype=np.float64),
            np.asarray(tgts, dtype=np.int64),
            np.asarray(srcs, dtype=np.int64),
            self.n_triangles,
            self.n_triangles,
            n3,
            n3,
        )

    def _assemble_dense_matrix(self) -> np.ndarray:
        """Assemble exact dense ``(3N, 3N)`` matrix for fast moderate-N matvecs."""
        n3 = 3 * self.n_q
        k_all = np.zeros(
            (self.n_nodes, self.n_nodes, 3, 3), dtype=np.float64
        )
        if abs(self.beta) > 0.0:
            k_all += self.beta * eval_multigrid_vec_dl_kernel(
                self.mesh.nodes,
                self.mesh.nodes,
                self.mesh.normals,
                self.spec,
            )
        if abs(self.gamma) > 0.0:
            k_all += self.gamma * eval_multigrid_vec_sl_kernel(
                self.mesh.nodes, self.mesh.nodes, self.spec
            )
        mat = (
            (k_all * self.mesh.quad_weights[None, :, None, None])
            .transpose(0, 2, 1, 3)
            .reshape(self.n_dofs, self.n_dofs)
        )
        for ti in range(self.n_triangles):
            sl_i = slice(ti * n3, (ti + 1) * n3)
            mat[sl_i, sl_i] = self.self_blocks[ti]
            for tj in self._near_adj[ti]:
                sl_j = slice(tj * n3, (tj + 1) * n3)
                mat[sl_i, sl_j] = self.near_blocks[(ti, tj)]
        if abs(self.rank1_normal_alpha) > 0.0:
            mat += self.rank1_normal_alpha * (
                self._comp_normal_t.T @ self._comp_normal_sw
            )
        idx = np.arange(self.n_dofs)
        mat[idx, idx] += self.alpha
        return mat

    def matvec(self, x: np.ndarray, *, n_threads: int = 0) -> np.ndarray:
        """Apply ``(alpha I + beta D + gamma S + alpha_n N_1) x``."""
        vec = np.asarray(x, dtype=np.float64).reshape(self.n_dofs)
        if self._dense_mat is not None:
            return self._dense_mat @ vec

        sw_3 = (
            vec.reshape(self.n_nodes, 3) * self.mesh.quad_weights[:, None]
        )
        if self._stokes_fmm is not None:
            forces = (
                np.ascontiguousarray((self.gamma * sw_3).T, dtype=np.float64)
                if abs(self.gamma) > 0.0
                else None
            )
            doublets = (
                np.ascontiguousarray((self.beta * sw_3).T, dtype=np.float64)
                if abs(self.beta) > 0.0
                else None
            )
            nrms_t = (
                np.ascontiguousarray(self.mesh.normals.T, dtype=np.float64)
                if abs(self.beta) > 0.0
                else None
            )
            vel_t = self._stokes_fmm.evaluate(
                forces=forces,
                doublets=doublets,
                normals=nrms_t,
                pg=1,
                include_pressure=False,
            ).vel
            assert vel_t is not None
            out_far = np.ascontiguousarray(vel_t.T, dtype=np.float64).reshape(
                self.n_dofs
            )
        else:
            lib_c = _get_mg_compiled_lib() if self.use_compiled_c else None
            if lib_c is not None:
                vec_fam_code = 0 if self.spec.family == "stokes" else 1
                mu_val = (
                    float(self.spec.viscosity)
                    if self.spec.family == "stokes"
                    else float(self.spec.shear_modulus)
                )
                sw_flat = np.ascontiguousarray(
                    sw_3.reshape(self.n_dofs), dtype=np.float64
                )
                out_far = np.empty(self.n_dofs, dtype=np.float64)
                nt_use = int(n_threads) if n_threads > 0 else self.n_threads
                lib_c.mg_apply_vec_far_direct_f64(
                    int(vec_fam_code),
                    float(mu_val),
                    float(self.spec.poisson_ratio),
                    float(self.beta),
                    float(self.gamma),
                    int(self.n_nodes),
                    _mg_as_f64_ptr(self._xyz_c),
                    _mg_as_f64_ptr(self._nrm_c),
                    _mg_as_f64_ptr(sw_flat),
                    _mg_as_f64_ptr(out_far),
                    int(nt_use),
                )
            else:
                out_far = np.zeros(self.n_dofs, dtype=np.float64)
                chunk = 256
                for i0 in range(0, self.n_nodes, chunk):
                    i1 = min(self.n_nodes, i0 + chunk)
                    xt = self.mesh.nodes[i0:i1]
                    acc = np.zeros((i1 - i0, 3), dtype=np.float64)
                    if abs(self.beta) > 0.0:
                        kd = eval_multigrid_vec_dl_kernel(
                            xt, self.mesh.nodes, self.mesh.normals, self.spec
                        )
                        acc += self.beta * np.einsum("tsij,sj->ti", kd, sw_3)
                    if abs(self.gamma) > 0.0:
                        ks = eval_multigrid_vec_sl_kernel(
                            xt, self.mesh.nodes, self.spec
                        )
                        acc += self.gamma * np.einsum("tsij,sj->ti", ks, sw_3)
                    out_far[3 * i0 : 3 * i1] = acc.ravel()

        out = self.alpha * vec + out_far + (self._delta_near_bsr @ vec)
        if abs(self.rank1_normal_alpha) > 0.0:
            coeffs = self._comp_normal_sw @ vec
            out = out + self.rank1_normal_alpha * (
                self._comp_normal_t.T @ coeffs
            )
        return out

    def build_multigrid(
        self,
        config: OctreeMultigridConfig | None = None,
        *,
        use_mesh_connectivity: bool = True,
        surface_component_ids: np.ndarray | None = None,
    ) -> OctreeBIEMultigrid:
        """Build the 3D vector :class:`OctreeBIEMultigrid` preconditioner."""
        return OctreeBIEMultigrid.from_vector_element_operator(
            nodes=self.mesh.nodes,
            normals=self.mesh.normals,
            weights=self.mesh.quad_weights,
            spec=self.spec,
            alpha=self.alpha,
            beta=self.beta,
            gamma=self.gamma,
            element_offsets=self.element_offsets,
            self_blocks=self.self_blocks,
            near_blocks=self.near_blocks,
            config=config,
            fine_matvec=self.matvec,
            delta_near_bsr=self._delta_near_bsr,
            element_neighbors=(
                self.mesh.touching_neighbors if use_mesh_connectivity else None
            ),
            surface_component_ids=(
                self.node_component_ids
                if surface_component_ids is None and self.n_surface_components > 1
                else surface_component_ids
            ),
            rank1_normal_alpha=self.rank1_normal_alpha,
            rank1_normal_vecs=(
                self._comp_normal_sw
                if abs(self.rank1_normal_alpha) > 0.0
                else None
            ),
        )


# ---------------------------------------------------------------------------
# 7. Non-Classical 3D Rotated Anisotropic Diffusion Quad-Patch BIE Operator
# ---------------------------------------------------------------------------


class AnisotropicPatchBIEOperator:
    """High-order 2nd-kind conormal DLP BIE operator for 3D anisotropic diffusion.

    Solves :math:`-\\nabla \\cdot (A \\nabla u) = 0` inside any smooth
    :class:`~volumential.fmm.compressed_bbq.IntrinsicPatchSurface` using exact
    polar-sinh Duffy self-patch integration, upsampled touching-patch
    quadrature, and rotated metric admissibility from
    :func:`~volumential.fmm.nonclassical_pde_fmm.make_anisotropic_diffusion_pde`.
    """

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        *,
        aniso_pde: NonClassicalPDESpec | None = None,
        alpha: float = -0.5,
        beta: float = 1.0,
        n_polar_r: int = 12,
        n_polar_theta: int = 12,
        q_near_upsample: int | None = None,
    ) -> None:
        self.surface = surface
        self.aniso_pde = (
            make_anisotropic_diffusion_pde() if aniso_pde is None else aniso_pde
        )
        self.spec = MultigridKernelSpec(
            family="anisotropic_diffusion",
            dim=3,
            param=0.0,
            aniso_pde=self.aniso_pde,
        )
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.is_complex = False
        self.n_nodes = surface.n_nodes
        self.n_panels = surface.n_panels
        self.n_b = surface.n_b
        q = surface.quad_order
        q_up = max(q + 4, 10) if q_near_upsample is None else int(q_near_upsample)

        p_grid = surface.panel_nodes.reshape(self.n_panels, q, q, 3)

        # Precompute polar-sinh Duffy self-quadrature on each reference node
        gu, gv = np.meshgrid(surface.gl_x, surface.gl_x, indexing="ij")
        u_nodes = gu.ravel()
        v_nodes = gv.ravel()

        self.self_blocks: list[np.ndarray] = [
            np.zeros((self.n_b, self.n_b), dtype=np.float64)
            for _ in range(self.n_panels)
        ]
        for a in range(self.n_b):
            u_q, v_q, w_q = build_polar_sinh_rule(
                float(u_nodes[a]),
                float(v_nodes[a]),
                0.0,
                n_rad=n_polar_r,
                n_ang=n_polar_theta,
            )
            lu, du = lagrange_1d_val_deriv(surface.gl_x, u_q)
            lv, dv = lagrange_1d_val_deriv(surface.gl_x, v_q)
            coords_q, nrms_q, jac_q = eval_intrinsic_patch_chart_batched(
                p_grid, lu, du, lv, dv
            )
            # Basis evaluation at (u_q, v_q): shape (n_q_pts, n_b)
            l_2d = (lu[:, :, None] * lv[:, None, :]).reshape(u_q.size, self.n_b)
            for p_idx in range(self.n_panels):
                xt = surface.panel_nodes[p_idx, a : a + 1, :]
                xs = coords_q[p_idx]
                ns = nrms_q[p_idx]
                ws = jac_q[p_idx] * w_q
                k_row = eval_multigrid_dl_kernel(xt, xs, ns, self.spec)[0]
                self.self_blocks[p_idx][a, :] = self.beta * ((k_row * ws) @ l_2d)

        # Upsampled touching-patch quadrature
        xu, wu = leggauss(q_up)
        gu_u, gv_u = np.meshgrid(xu, xu, indexing="ij")
        u_hi = gu_u.ravel()
        v_hi = gv_u.ravel()
        w2_hi = (wu[:, None] * wu[None, :]).ravel()
        lu_h, du_h = lagrange_1d_val_deriv(surface.gl_x, u_hi)
        lv_h, dv_h = lagrange_1d_val_deriv(surface.gl_x, v_hi)
        coords_h, nrms_h, jac_h = eval_intrinsic_patch_chart_batched(
            p_grid, lu_h, du_h, lv_h, dv_h
        )
        l2_hi = (lu_h[:, :, None] * lv_h[:, None, :]).reshape(u_hi.size, self.n_b)
        wts_h = jac_h * w2_hi[None, :]

        self.near_blocks: dict[tuple[int, int], np.ndarray] = {}
        for pi in range(self.n_panels):
            xt = surface.panel_nodes[pi]
            for pj in surface.touching_neighbors[pi]:
                k_ij = eval_multigrid_dl_kernel(
                    xt, coords_h[pj], nrms_h[pj], self.spec
                )
                self.near_blocks[(pi, pj)] = self.beta * (
                    (k_ij * wts_h[pj][None, :]) @ l2_hi
                )

        self.element_offsets = (
            np.arange(self.n_panels + 1, dtype=np.int64) * self.n_b
        )
        self._dense_mat: np.ndarray | None = None
        if self.n_nodes <= 4096:
            mat = self.beta * (
                eval_multigrid_dl_kernel(
                    surface.nodes, surface.nodes, surface.normals, self.spec
                )
                * surface.quad_weights[None, :]
            )
            for pi in range(self.n_panels):
                sl_i = slice(pi * self.n_b, (pi + 1) * self.n_b)
                mat[sl_i, sl_i] = self.self_blocks[pi]
                for pj in surface.touching_neighbors[pi]:
                    sl_j = slice(pj * self.n_b, (pj + 1) * self.n_b)
                    mat[sl_i, sl_j] = self.near_blocks[(pi, pj)]
            idx = np.arange(self.n_nodes)
            mat[idx, idx] += self.alpha
            self._dense_mat = mat

    def matvec(self, x: np.ndarray) -> np.ndarray:
        """Apply ``(alpha I + beta K_A^DL) x``."""
        arr = np.asarray(x).reshape(self.n_nodes)
        if np.iscomplexobj(arr):
            return self.matvec(np.real(arr)) + 1j * self.matvec(np.imag(arr))
        vec = arr.astype(np.float64, copy=False)
        if self._dense_mat is not None:
            return self._dense_mat @ vec
        out = self.alpha * vec
        sw = vec * self.surface.quad_weights
        chunk = 512
        for i0 in range(0, self.n_nodes, chunk):
            i1 = min(self.n_nodes, i0 + chunk)
            out[i0:i1] += self.beta * (
                eval_multigrid_dl_kernel(
                    self.surface.nodes[i0:i1],
                    self.surface.nodes,
                    self.surface.normals,
                    self.spec,
                )
                @ sw
            )
        nb = self.n_b
        for pi in range(self.n_panels):
            sl_i = slice(pi * nb, (pi + 1) * nb)
            xt = self.surface.nodes[sl_i]
            k_sm = self.beta * eval_multigrid_dl_kernel(
                xt, xt, self.surface.normals[sl_i], self.spec
            )
            out[sl_i] += self.self_blocks[pi] @ vec[sl_i] - k_sm @ sw[sl_i]
            for pj in self.surface.touching_neighbors[pi]:
                sl_j = slice(pj * nb, (pj + 1) * nb)
                k_sm = self.beta * eval_multigrid_dl_kernel(
                    xt,
                    self.surface.nodes[sl_j],
                    self.surface.normals[sl_j],
                    self.spec,
                )
                out[sl_i] += self.near_blocks[(pi, pj)] @ vec[sl_j] - k_sm @ sw[sl_j]
        return out

    def build_multigrid(
        self, config: OctreeMultigridConfig | None = None
    ) -> OctreeBIEMultigrid:
        """Build the mesh-generic :class:`OctreeBIEMultigrid` preconditioner."""
        return OctreeBIEMultigrid.from_element_operator(
            nodes=self.surface.nodes,
            normals=self.surface.normals,
            weights=self.surface.quad_weights,
            spec=self.spec,
            alpha=self.alpha,
            beta=self.beta,
            gamma=0.0,
            element_offsets=self.element_offsets,
            self_blocks=self.self_blocks,
            near_blocks=self.near_blocks,
            config=config,
            fine_matvec=self.matvec,
            element_neighbors=self.surface.touching_neighbors,
        )


# ---------------------------------------------------------------------------
# 8. RCIP-Coupled Corner, Curved-Edge & Vertex Multigrid Adapters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CornerVCycleComparisonResult:
    """Head-to-head comparison of naive vs. RCIP-coupled octree V-cycle."""

    geometry: str
    pde: str
    param: float
    n_sub: int
    n_fine_dofs: int
    n_rcip_dofs: int
    naive_unprecond_iters: int
    naive_vcycle_iters: int
    naive_vcycle_converged: bool
    rcip_unprecond_iters: int
    rcip_vcycle_iters: int
    rcip_vcycle_converged: bool
    rcip_vcycle_levels: int
    rcip_err_interior: float
    naive_vcycle_setup_ms: float
    rcip_vcycle_setup_ms: float


def build_2d_graded_corner_bie(
    curve: PolygonCurve2D,
    *,
    pde: str = "laplace",
    param: float = 0.0,
    order: int = 8,
    n_sub: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble the uncompressed fine graded-mesh 2D corner DLP system.

    Returns ``(A_fine, rhs, nodes, normals, weights)`` where ``A_fine = I - 2 K``
    on all ``n_sub + 1`` dyadic shells around every corner of *curve*.
    """
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    pts_list: list[np.ndarray] = []
    nrm_list: list[np.ndarray] = []
    wt_list: list[np.ndarray] = []
    curv_list: list[np.ndarray] = []

    edges = [0.0] + [2.0 ** (-k) for k in range(n_sub, -1, -1)]
    for corner in curve.corners:
        for sa, sb in pairwise(edges):
            p_sh, n_sh, w_sh, c_sh = _eval_corner_shell_2d(corner, sa, sb, order)
            pts_list.append(p_sh)
            nrm_list.append(n_sh)
            wt_list.append(w_sh)
            curv_list.append(c_sh)

    nodes = np.vstack(pts_list)
    normals = np.vstack(nrm_list)
    weights = np.concatenate(wt_list)
    curv = np.concatenate(curv_list)
    n_tot = int(nodes.shape[0])

    k_mat = dlp_kernel_2d(
        nodes, nodes, normals, pde=pde, param=param, curvature_diag=curv
    )
    a_fine = np.eye(n_tot, dtype=dtype) - 2.0 * (k_mat * weights[None, :])
    rhs = -2.0 * free_space_green_2d(
        nodes, curve.exterior_source, pde=pde, param=param
    )
    return a_fine, rhs, nodes, normals, weights


def build_2d_rcip_compressed_bie(
    curve: PolygonCurve2D,
    *,
    pde: str = "laplace",
    param: float = 0.0,
    order: int = 12,
    n_sub: int = 16,
    use_doubling: bool = True,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[tuple[np.ndarray, np.ndarray]],
]:
    """Assemble the 2D RCIP-compressed system ``I + K_circ R_RCIP``.

    Returns ``(A_comp, rhs, nodes, normals, weights, r_rcip_blocks)``.
    """
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    n_corners = len(curve.corners)
    n_sh = 2 * order
    n_c_per = 2 * n_sh
    n_coarse = n_corners * n_c_per

    comp_list = []
    coarse_pos: list[np.ndarray] = []
    coarse_nrm: list[np.ndarray] = []
    coarse_wts: list[np.ndarray] = []
    r_blocks: list[tuple[np.ndarray, np.ndarray]] = []

    for cid, corner in enumerate(curve.corners):
        comp = _compress_single_corner_2d_fast(
            corner, order, n_sub, pde, param, use_doubling=use_doubling
        )
        comp_list.append(comp)
        pc, nc, wc, _ = _eval_corner_shell_2d(corner, 0.0, 0.5, order)
        pb, nb, wb, _ = _eval_corner_shell_2d(corner, 0.5, 1.0, order)
        coarse_pos.append(np.vstack([pc, pb]))
        coarse_nrm.append(np.vstack([nc, nb]))
        coarse_wts.append(np.concatenate([wc, wb]))
        sl_idx = np.arange(cid * n_c_per, (cid + 1) * n_c_per, dtype=np.int64)
        r_blocks.append((sl_idx, comp.r_cb))

    k_circ = np.zeros((n_coarse, n_coarse), dtype=dtype)
    for i in range(n_corners):
        sl_i = slice(i * n_c_per, (i + 1) * n_c_per)
        for j in range(n_corners):
            if i == j:
                continue
            sl_j = slice(j * n_c_per, (j + 1) * n_c_per)
            k_circ[sl_i, sl_j] = -2.0 * (
                dlp_kernel_2d(
                    coarse_pos[i], coarse_pos[j], coarse_nrm[j], pde, param
                )
                * coarse_wts[j][None, :]
            )

    a_comp = np.eye(n_coarse, dtype=dtype)
    for j in range(n_corners):
        sl_j = slice(j * n_c_per, (j + 1) * n_c_per)
        a_comp[:, sl_j] += k_circ[:, sl_j] @ comp_list[j].r_cb

    nodes = np.vstack(coarse_pos)
    normals = np.vstack(coarse_nrm)
    weights = np.concatenate(coarse_wts)
    rhs = -2.0 * free_space_green_2d(
        nodes, curve.exterior_source, pde=pde, param=param
    )
    return a_comp, rhs, nodes, normals, weights, r_blocks


def run_2d_corner_vcycle_comparison(
    geometry: Literal["lshape", "wedge20"] = "lshape",
    *,
    pde: str = "laplace",
    param: float = 0.0,
    order: int = 8,
    n_sub: int = 8,
    tol: float = 1e-10,
    maxiter: int = 200,
) -> CornerVCycleComparisonResult:
    """Compare naive uncompressed vs. RCIP-coupled 2D quadtree V-cycle.

    On graded corner meshes, the naive uncompressed V-cycle operates on
    fixed-capacity quadtree leaf boxes (without inverting the entire corner in
    a single smoother block), exposing how non-compact corner spectra cause
    iteration growth with ``n_sub``, whereas RCIP-coupled octree V-cycle
    achieves mesh-independent :math:`O(1)` GMRES iterations.
    """
    curve = make_2d_lshape() if geometry == "lshape" else make_2d_sharp_wedge(20.0)
    spec = MultigridKernelSpec(
        family=pde,  # type: ignore[arg-type]
        dim=2,
        param=float(param),
    )

    # 1. Naive uncompressed graded fine system
    a_fine, rhs_fine, pts_f, nrm_f, wts_f = build_2d_graded_corner_bie(
        curve, pde=pde, param=param, order=order, n_sub=n_sub
    )
    res_naive_unp = solve_bie_gmres_mg(
        lambda v: a_fine @ v, rhs_fine, tol=tol, maxiter=maxiter
    )

    # Naive V-cycle uses bounded leaf boxes (fixed depth cap <= 4 so we do not
    # put a single-box direct solver around all n_sub graded shells, and fixed
    # poly degree p=2)
    cfg_naive = OctreeMultigridConfig(
        poly_degree=2,
        max_leaf_nodes=2 * order,
        max_bottom_dofs=64,
        max_tree_depth=5,
        min_coarse_levels=2,
        list2_mode="exact_galerkin",
    )
    mg_naive = OctreeBIEMultigrid.from_matrix(
        a_fine,
        nodes=pts_f,
        normals=nrm_f,
        weights=wts_f,
        spec=spec,
        alpha=1.0,
        beta=-2.0,
        config=cfg_naive,
    )
    res_naive_mg = solve_bie_gmres_mg(
        lambda v: a_fine @ v,
        rhs_fine,
        preconditioner=mg_naive,
        tol=tol,
        maxiter=maxiter,
    )

    # 2. RCIP-compressed system + Octree V-cycle
    a_comp, rhs_comp, pts_c, nrm_c, wts_c, r_blocks = build_2d_rcip_compressed_bie(
        curve, pde=pde, param=param, order=order, n_sub=n_sub
    )
    res_rcip_unp = solve_bie_gmres_mg(
        lambda v: a_comp @ v, rhs_comp, tol=tol, maxiter=maxiter
    )
    cfg_rcip = OctreeMultigridConfig(
        poly_degree=2,
        max_leaf_nodes=2 * order,
        max_bottom_dofs=64,
        max_tree_depth=5,
        min_coarse_levels=2,
        list2_mode="skeleton",
    )
    mg_rcip = OctreeBIEMultigrid.from_matrix(
        a_comp,
        nodes=pts_c,
        normals=nrm_c,
        weights=wts_c,
        spec=spec,
        alpha=1.0,
        beta=-2.0,
        config=cfg_rcip,
        r_rcip_blocks=r_blocks,
    )
    res_rcip_mg = solve_bie_gmres_mg(
        lambda v: a_comp @ v,
        rhs_comp,
        preconditioner=mg_rcip,
        tol=tol,
        maxiter=maxiter,
    )

    # Evaluate interior potential from RCIP solution to confirm PDE accuracy
    sig_eff = np.empty_like(res_rcip_mg.solution)
    for idx_arr, blk_r in r_blocks:
        sig_eff[idx_arr] = blk_r @ res_rcip_mg.solution[idx_arr]
    x_int = curve.interior_target[None, :]
    u_num = float(
        np.real(
            (
                dlp_kernel_2d(x_int, pts_c, nrm_c, pde=pde, param=param)
                * wts_c[None, :]
            )
            @ sig_eff
        )[0]
    )
    u_ex = float(
        np.real(
            free_space_green_2d(x_int, curve.exterior_source, pde=pde, param=param)
        )[0]
    )
    err_int = abs(u_num - u_ex) / max(abs(u_ex), 1e-30)

    return CornerVCycleComparisonResult(
        geometry=curve.name,
        pde=pde,
        param=float(param),
        n_sub=int(n_sub),
        n_fine_dofs=int(a_fine.shape[0]),
        n_rcip_dofs=int(a_comp.shape[0]),
        naive_unprecond_iters=int(res_naive_unp.n_iterations),
        naive_vcycle_iters=int(res_naive_mg.n_iterations),
        naive_vcycle_converged=bool(res_naive_mg.converged),
        rcip_unprecond_iters=int(res_rcip_unp.n_iterations),
        rcip_vcycle_iters=int(res_rcip_mg.n_iterations),
        rcip_vcycle_converged=bool(res_rcip_mg.converged),
        rcip_vcycle_levels=int(mg_rcip.stats.n_coarse_levels),
        rcip_err_interior=float(err_int),
        naive_vcycle_setup_ms=float(mg_naive.stats.total_setup_ms),
        rcip_vcycle_setup_ms=float(mg_rcip.stats.total_setup_ms),
    )


def run_3d_lens_rcip_vcycle(
    *,
    dihedral_deg: float = 60.0,
    pde: str = "laplace",
    param: float = 0.0,
    n_phi: int = 16,
    p_u: int = 6,
    n_sub: int = 8,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Run 3D Octree V-cycle on the physical-space RCIP 3D curved lens system.

    Builds the physical 3D coupled RCIP-compressed system on a ``dihedral_deg``
    :class:`~volumential.fmm.recursive_3d_rcip.SphericalLens3D` and solves it
    with our mesh-generic 3D octree V-cycle (zero awareness of axisymmetry!),
    comparing against unpreconditioned GMRES and verifying interior potential
    accuracy.
    """
    lens = SphericalLens3D(half_angle_deg=0.5 * float(dihedral_deg))
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    u_edge = 0.5
    caps_u = ((0.5, 0.75), (0.75, 1.0))
    x_src = np.array([1.25, -0.75, 0.95], dtype=np.float64)

    n_sh = 2 * p_u
    n_modes = n_phi // 2 + 1
    p2, pw2 = _build_2side_step_ops(p_u)

    def _axi_modal_block(
        t_iv: tuple[float, float], s_iv: tuple[float, float]
    ) -> np.ndarray:
        """Assemble modal blocks ``(n_modes, n_sh, n_sh)`` via azimuthal FFT."""
        ut, _ = gl_panel(p_u, t_iv[0], t_iv[1])
        us, ws = gl_panel(p_u, s_iv[0], s_iv[1])
        n_q_phi = max(2 * n_phi, 48)
        dphi = 2.0 * math.pi * np.arange(n_q_phi) / n_q_phi
        wphi = 2.0 * math.pi / n_q_phi
        # Shift by half-step for self-interval smoothness when t_iv == s_iv
        if abs(t_iv[0] - s_iv[0]) < 1e-14 and abs(t_iv[1] - s_iv[1]) < 1e-14:
            dphi = dphi + 0.5 * wphi
        block_phi = np.zeros((n_q_phi, n_sh, n_sh), dtype=dtype)
        for it_c, c_t in enumerate((+1, -1)):
            rt, zt, _, _, _ = lens.eval_meridian(c_t, ut)
            for is_c, c_s in enumerate((+1, -1)):
                rs, zs, nrs, nzs, js = lens.eval_meridian(c_s, us)
                # (n_q_phi, p_u, p_u)
                kv = _dlp_axi_3d(
                    rt[None, :, None],
                    zt[None, :, None],
                    rs[None, None, :],
                    zs[None, None, :],
                    nrs[None, None, :],
                    nzs[None, None, :],
                    dphi[:, None, None],
                    pde,
                    param,
                )
                sl_t = slice(it_c * p_u, (it_c + 1) * p_u)
                sl_s = slice(is_c * p_u, (is_c + 1) * p_u)
                block_phi[:, sl_t, sl_s] = kv * (js * ws)[None, None, :] * wphi
        # Fourier coefficients for m = 0 .. n_modes - 1
        phase = np.exp(
            -1j * np.arange(n_modes)[:, None] * dphi[None, :]
        )  # (n_modes, n_q_phi)
        modes = np.tensordot(phase, block_phi, axes=([1], [0]))
        if dtype is np.float64:
            return np.real(modes)
        return modes

    # Recursive RCIP per azimuthal mode m = 0 .. n_modes - 1
    h0 = u_edge * (2.0 ** (-n_sub))
    r_cb = np.zeros((n_modes, 2 * n_sh, 2 * n_sh), dtype=dtype)
    eye_2s = np.eye(2 * n_sh, dtype=dtype)
    eye_1s = np.eye(n_sh, dtype=dtype)

    k_base = np.zeros((n_modes, 2 * n_sh, 2 * n_sh), dtype=dtype)
    k_base[:, :n_sh, :n_sh] = _axi_modal_block((0.0, h0), (0.0, h0))
    k_base[:, :n_sh, n_sh:] = _axi_modal_block((0.0, h0), (h0, 2.0 * h0))
    k_base[:, n_sh:, :n_sh] = _axi_modal_block((h0, 2.0 * h0), (0.0, h0))
    k_base[:, n_sh:, n_sh:] = _axi_modal_block((h0, 2.0 * h0), (h0, 2.0 * h0))
    for m in range(n_modes):
        r_cb[m] = sla.inv(eye_2s - 2.0 * k_base[m], check_finite=False)

    rad = h0
    for _ in range(n_sub - 1):
        # 3-shell block: [0, rad], [rad, 2*rad], [2*rad, 4*rad]
        iv0 = (0.0, rad)
        iv1 = (rad, 2.0 * rad)
        iv2 = (2.0 * rad, 4.0 * rad)
        k_cb_o = np.zeros((n_modes, 2 * n_sh, n_sh), dtype=dtype)
        k_o_cb = np.zeros((n_modes, n_sh, 2 * n_sh), dtype=dtype)
        k_cb_o[:, :n_sh, :] = -2.0 * _axi_modal_block(iv0, iv2)
        k_cb_o[:, n_sh:, :] = -2.0 * _axi_modal_block(iv1, iv2)
        k_o_cb[:, :, :n_sh] = -2.0 * _axi_modal_block(iv2, iv0)
        k_o_cb[:, :, n_sh:] = -2.0 * _axi_modal_block(iv2, iv1)
        m_oo = eye_1s[None, :, :] - 2.0 * _axi_modal_block(iv2, iv2)
        for m in range(n_modes):
            r_cb[m] = schur_rcip_step(
                r_cb[m], k_cb_o[m], k_o_cb[m], m_oo[m], p2, pw2
            )[0]
        rad *= 2.0

    # Assemble coupled modal system (edge + caps) and map to 3D physical space
    n_cap = len(caps_u)
    n_c_mode = (2 + n_cap) * n_sh
    a_modes = np.zeros((n_modes, n_c_mode, n_c_mode), dtype=dtype)
    eye_cap = np.eye(n_cap * n_sh, dtype=dtype)
    edge_ivs = [(0.0, 0.5 * u_edge), (0.5 * u_edge, u_edge)]

    d_ec = np.zeros((n_modes, 2 * n_sh, n_cap * n_sh), dtype=dtype)
    d_ce = np.zeros((n_modes, n_cap * n_sh, 2 * n_sh), dtype=dtype)
    d_cap = np.zeros((n_modes, n_cap * n_sh, n_cap * n_sh), dtype=dtype)
    for ie, eiv in enumerate(edge_ivs):
        for ic, civ in enumerate(caps_u):
            d_ec[:, ie * n_sh : (ie + 1) * n_sh, ic * n_sh : (ic + 1) * n_sh] = (
                _axi_modal_block(eiv, civ)
            )
            d_ce[:, ic * n_sh : (ic + 1) * n_sh, ie * n_sh : (ie + 1) * n_sh] = (
                _axi_modal_block(civ, eiv)
            )
    for ia, civ_a in enumerate(caps_u):
        for ib, civ_b in enumerate(caps_u):
            d_cap[:, ia * n_sh : (ia + 1) * n_sh, ib * n_sh : (ib + 1) * n_sh] = (
                _axi_modal_block(civ_a, civ_b)
            )
    for m in range(n_modes):
        a_modes[m] = np.block(
            [
                [eye_2s, -2.0 * d_ec[m]],
                [-2.0 * (d_ce[m] @ r_cb[m]), eye_cap - 2.0 * d_cap[m]],
            ]
        )

    # Map block-circulant modal operator to 3D physical space (N = n_phi * n_c_mode)
    phi_nodes = 2.0 * math.pi * np.arange(n_phi) / n_phi
    coarse_ivs = [*edge_ivs, *caps_u]
    n_phys = n_phi * n_c_mode
    pts_phys = np.zeros((n_phi, n_c_mode, 3), dtype=np.float64)
    nrm_phys = np.zeros((n_phi, n_c_mode, 3), dtype=np.float64)
    wts_phys = np.zeros((n_phi, n_c_mode), dtype=np.float64)
    rhs_phys = np.zeros((n_phi, n_c_mode), dtype=dtype)
    dphi_w = 2.0 * math.pi / n_phi

    for idx_iv, (ua, ub) in enumerate(coarse_ivs):
        un, wn = gl_panel(p_u, ua, ub)
        pp, uu = np.meshgrid(phi_nodes, un, indexing="ij")
        p_pos, n_pos, j_pos = lens.eval_surface(+1, pp, uu)
        p_neg, n_neg, j_neg = lens.eval_surface(-1, pp, uu)
        sl = slice(idx_iv * n_sh, (idx_iv + 1) * n_sh)
        pts_phys[:, sl, :] = np.concatenate([p_pos, p_neg], axis=1)
        nrm_phys[:, sl, :] = np.concatenate([n_pos, n_neg], axis=1)
        wts_phys[:, sl] = (
            np.hstack([j_pos * wn[None, :], j_neg * wn[None, :]]) * dphi_w
        )
        rhs_phys[:, sl] = -2.0 * np.hstack(
            [
                free_space_green_3d(p_pos, x_src, pde, param),
                free_space_green_3d(p_neg, x_src, pde, param),
            ]
        )

    # Physical matrix A_phys via unitary DFT F^* diag(a_modes) F
    f_dft = np.fft.fft(np.eye(n_phi), axis=0) / math.sqrt(n_phi)
    a_full_modes = np.array(
        [a_modes[min(k, n_phi - k)] for k in range(n_phi)], dtype=np.complex128
    )
    a_phys_c = np.einsum(
        "ik,kab,kj->iajb", f_dft.conj().T, a_full_modes, f_dft, optimize=True
    ).reshape(n_phys, n_phys)
    a_phys = a_phys_c.real if dtype is np.float64 else a_phys_c

    pts_flat = pts_phys.reshape(n_phys, 3)
    nrm_flat = nrm_phys.reshape(n_phys, 3)
    wts_flat = wts_phys.reshape(n_phys)
    rhs_flat = rhs_phys.reshape(n_phys)

    res_unp = solve_bie_gmres_mg(
        lambda v: a_phys @ v, rhs_flat, tol=tol, maxiter=150
    )

    cfg = OctreeMultigridConfig(
        poly_degree=2,
        max_leaf_nodes=48,
        max_bottom_dofs=192,
        max_tree_depth=5,
        min_coarse_levels=2,
        list2_mode="exact_galerkin",
    )
    mg = OctreeBIEMultigrid.from_matrix(
        a_phys,
        nodes=pts_flat,
        normals=nrm_flat,
        weights=wts_flat,
        spec=MultigridKernelSpec(family=pde, dim=3, param=float(param)),  # type: ignore[arg-type]
        alpha=1.0,
        beta=-2.0,
        config=cfg,
    )
    res_mg = solve_bie_gmres_mg(
        lambda v: a_phys @ v, rhs_flat, preconditioner=mg, tol=tol, maxiter=150
    )

    # Evaluate interior potential directly from the V-cycle solution res_mg.solution
    # using exact Fourier/trigonometric azimuthal upsampling so close-to-cap targets
    # reflect the true solution accuracy of res_mg.solution rather than coarse n_phi.
    sol_mg_2d = res_mg.solution.reshape(n_phi, n_c_mode)
    sol_hat = np.fft.fft(sol_mg_2d, axis=0)
    sig_hat = sol_hat.copy()
    for k_freq in range(n_phi):
        m_idx = min(k_freq, n_phi - k_freq)
        sig_hat[k_freq, : 2 * n_sh] = r_cb[m_idx] @ sol_hat[k_freq, : 2 * n_sh]
    n_phi_eval = max(4 * n_phi, 48)
    sig_hat_pad = np.zeros((n_phi_eval, n_c_mode), dtype=np.complex128)
    half_pos = (n_phi + 1) // 2
    half_neg = n_phi // 2
    sig_hat_pad[:half_pos] = sig_hat[:half_pos]
    if half_neg > 0:
        sig_hat_pad[-half_neg:] = sig_hat[-half_neg:]
    if n_phi % 2 == 0:
        # Split Nyquist mode symmetrically
        sig_hat_pad[half_pos] = 0.5 * sig_hat[half_pos]
        sig_hat_pad[-half_neg] = 0.5 * sig_hat[half_pos]
    sig_eval_2d = np.fft.ifft(sig_hat_pad, axis=0) * (
        float(n_phi_eval) / float(n_phi)
    )
    if dtype is np.float64:
        sig_eval_2d = np.real(sig_eval_2d)

    phi_eval = 2.0 * math.pi * np.arange(n_phi_eval) / n_phi_eval
    dphi_ev = 2.0 * math.pi / n_phi_eval
    pts_ev = np.zeros((n_phi_eval, n_c_mode, 3), dtype=np.float64)
    nrm_ev = np.zeros((n_phi_eval, n_c_mode, 3), dtype=np.float64)
    wts_ev = np.zeros((n_phi_eval, n_c_mode), dtype=np.float64)
    for idx_iv, (ua, ub) in enumerate(coarse_ivs):
        un, wn = gl_panel(p_u, ua, ub)
        pp, uu = np.meshgrid(phi_eval, un, indexing="ij")
        p_pos, n_pos, j_pos = lens.eval_surface(+1, pp, uu)
        p_neg, n_neg, j_neg = lens.eval_surface(-1, pp, uu)
        sl = slice(idx_iv * n_sh, (idx_iv + 1) * n_sh)
        pts_ev[:, sl, :] = np.concatenate([p_pos, p_neg], axis=1)
        nrm_ev[:, sl, :] = np.concatenate([n_pos, n_neg], axis=1)
        wts_ev[:, sl] = (
            np.hstack([j_pos * wn[None, :], j_neg * wn[None, :]]) * dphi_ev
        )

    x_int = np.array([[0.12, -0.08, 0.03]], dtype=np.float64)
    ks_lens = MultigridKernelSpec(family=pde, dim=3, param=float(param))  # type: ignore[arg-type]
    u_int_mg = (
        eval_multigrid_dl_kernel(
            x_int,
            pts_ev.reshape(-1, 3),
            nrm_ev.reshape(-1, 3),
            ks_lens,
        )
        @ (sig_eval_2d.reshape(-1) * wts_ev.reshape(-1))
    )[0]
    u_int_ex = free_space_green_3d(x_int, x_src, pde=pde, param=param)[0]
    err_int_mg = float(abs(u_int_mg - u_int_ex) / max(abs(u_int_ex), 1e-30))

    # Verify accuracy against reference recursive_3d_rcip solve
    ref_res = _solve_3d_lens_recursive_rcip(
        lens,
        pde=pde,
        param=param,
        n_phi=n_phi,
        p_u=p_u,
        n_sub=n_sub,
        u_edge=u_edge,
        caps_u=caps_u,
        near_edge_distance=1e-4,
        x_src=x_src,
        rtol=tol,
    )

    return {
        "geometry": f"spherical_lens_{dihedral_deg:g}deg",
        "pde": pde,
        "param": float(param),
        "n_sub": int(n_sub),
        "n_phys_dofs": int(n_phys),
        "n_fine_equiv_dofs": int(ref_res.n_fine),
        "unprecond_iters": int(res_unp.n_iterations),
        "rcip_vcycle_iters": int(res_mg.n_iterations),
        "rcip_vcycle_converged": bool(res_mg.converged),
        "rcip_vcycle_levels": int(mg.stats.n_coarse_levels),
        "rcip_vcycle_setup_ms": float(mg.stats.total_setup_ms),
        "rcip_vcycle_rel_res": float(res_mg.final_rel_residual),
        "err_interior": err_int_mg,
        "reference_err_interior": float(ref_res.err_interior),
    }


def run_3d_cube_vertex_rcip_vcycle(
    *,
    domain: RecursiveVertexDomain3D | None = None,
    pde: str = "laplace",
    param: float = 0.0,
    p_shell: int = 4,
    n_sub: int = 8,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Run 3D Octree V-cycle on the RCIP-compressed 3D cube vertex system.

    Reuses ``_compress_cluster_3d`` from :mod:`volumential.fmm.recursive_3d_rcip`
    to construct the compressed 3D vertex/edge/smooth-face operator
    :math:`I + K_{\\circ} R_{\\mathrm{RCIP}}` and solves it with our
    mesh-generic 3D octree V-cycle.
    """
    dom = make_recursive_cube_domain() if domain is None else domain
    dtype = np.complex128 if pde == "helmholtz" else np.float64

    cache: dict[str, Any] = {}
    comps = []
    for cl in dom.clusters:
        cl_pc = max(p_shell + 2, 6) if cl.kind == "smooth" else p_shell
        if cl.congruence_key in cache:
            comps.append(cache[cl.congruence_key])
        else:
            comp = _compress_cluster_3d(
                cl,
                p_shell=p_shell,
                n_sub=n_sub,
                edge_cuts=dom.edge_cuts,
                pde=pde,
                param=param,
                use_doubling=True,
                p_core=cl_pc,
            )
            comps.append(comp)
            cache[cl.congruence_key] = comp

    offsets: list[int] = []
    pts_list: list[np.ndarray] = []
    nrm_list: list[np.ndarray] = []
    wts_list: list[np.ndarray] = []
    quad_offsets: list[int] = []
    quad_sizes: list[int] = []
    quad_planes: list[int] = []
    quad_cluster_id: list[int] = []
    cur_off = 0

    for cid, (cl, comp) in enumerate(zip(dom.clusters, comps, strict=True)):
        offsets.append(cur_off)
        for fi, ua, ub, va, vb, qo in comp.outer_quads:
            p_q, n_q, w_q = _eval_face_quad_nodes(cl.faces[fi], ua, ub, va, vb, qo)
            pts_list.append(p_q)
            nrm_list.append(n_q)
            wts_list.append(w_q)
            quad_offsets.append(cur_off)
            quad_sizes.append(qo * qo)
            quad_planes.append(cl.faces[fi].plane_id)
            quad_cluster_id.append(cid)
            cur_off += qo * qo

    n_outer = cur_off
    n_fine = int(sum(c.n_fine_cluster for c in comps))
    all_pts = np.vstack(pts_list)
    all_nrm = np.vstack(nrm_list)
    all_wts = np.concatenate(wts_list)

    k_circ = np.zeros((n_outer, n_outer), dtype=dtype)
    n_quads_tot = len(quad_planes)
    for cj, (cl_s, comp_s) in enumerate(zip(dom.clusters, comps, strict=True)):
        col_cur = offsets[cj]
        for fs, ua, ub, va, vb, qo_s in comp_s.outer_quads:
            face_s = cl_s.faces[fs]
            n_col = qo_s * qo_s
            col_sl = slice(col_cur, col_cur + n_col)
            col_cur += n_col
            active_q = [
                qi
                for qi in range(n_quads_tot)
                if quad_cluster_id[qi] != cj
                and not (face_s.plane_id >= 0 and quad_planes[qi] == face_s.plane_id)
            ]
            if not active_q:
                continue
            idx_rows = np.concatenate(
                [
                    np.arange(quad_offsets[qi], quad_offsets[qi] + quad_sizes[qi])
                    for qi in active_q
                ]
            )
            blk = _eval_face_quad_block(
                all_pts[idx_rows],
                face_s,
                ua,
                ub,
                va,
                vb,
                qo_s,
                pde,
                param,
                same_quad=False,
            )
            k_circ[idx_rows, col_sl] = -2.0 * blk

    a_comp = np.eye(n_outer, dtype=dtype)
    for cid, comp in enumerate(comps):
        sl = slice(offsets[cid], offsets[cid] + comp.n_per)
        a_comp[:, sl] += k_circ[:, sl] @ comp.r_loc

    rhs = -2.0 * free_space_green_3d(
        all_pts, dom.exterior_source, pde=pde, param=param
    )

    res_unp = solve_bie_gmres_mg(lambda v: a_comp @ v, rhs, tol=tol, maxiter=150)

    cfg = OctreeMultigridConfig(
        poly_degree=2,
        max_leaf_nodes=64,
        max_bottom_dofs=256,
        max_tree_depth=5,
        min_coarse_levels=2,
        list2_mode="exact_galerkin",
    )
    mg = OctreeBIEMultigrid.from_matrix(
        a_comp,
        nodes=all_pts,
        normals=all_nrm,
        weights=all_wts,
        spec=MultigridKernelSpec(family=pde, dim=3, param=float(param)),  # type: ignore[arg-type]
        alpha=1.0,
        beta=-2.0,
        config=cfg,
    )
    res_mg = solve_bie_gmres_mg(
        lambda v: a_comp @ v, rhs, preconditioner=mg, tol=tol, maxiter=150
    )

    # Verify interior potential accuracy
    u_num = dtype(0.0)
    tgt = dom.interior_target[None, :]
    for cid, (cl, comp) in enumerate(zip(dom.clusters, comps, strict=True)):
        sl = slice(offsets[cid], offsets[cid] + comp.n_per)
        sig_c = comp.r_loc @ res_mg.solution[sl]
        off_s = 0
        for fs, ua, ub, va, vb, qo in comp.outer_quads:
            n_q = qo * qo
            blk = _eval_face_quad_block(
                tgt, cl.faces[fs], ua, ub, va, vb, qo, pde, param, nq_hi=16
            )
            u_num += (blk @ sig_c[off_s : off_s + n_q])[0]
            off_s += n_q
    u_ex = free_space_green_3d(tgt, dom.exterior_source, pde=pde, param=param)[0]
    err_int = float(abs(u_num - u_ex) / max(abs(u_ex), 1e-30))

    return {
        "geometry": dom.name,
        "pde": pde,
        "param": float(param),
        "n_sub": int(n_sub),
        "n_rcip_dofs": int(n_outer),
        "n_fine_equiv_dofs": int(n_fine),
        "unprecond_iters": int(res_unp.n_iterations),
        "rcip_vcycle_iters": int(res_mg.n_iterations),
        "rcip_vcycle_converged": bool(res_mg.converged),
        "rcip_vcycle_levels": int(mg.stats.n_coarse_levels),
        "rcip_vcycle_setup_ms": float(mg.stats.total_setup_ms),
        "rcip_vcycle_rel_res": float(res_mg.final_rel_residual),
        "err_interior": err_int,
    }
