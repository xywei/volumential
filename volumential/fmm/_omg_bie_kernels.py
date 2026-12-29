# SPDX-License-Identifier: MIT
"""Idiomatic Loopty kernels and verified AOT helpers for octree BIE multigrid.

Replaces the inline raw C99 + ``ctypes.CDLL`` loops formerly embedded in
:mod:`volumential.fmm.octree_bie_multigrid` with symbolic, precision-generic
(``float32``/``float64``), multi-target (``c``/``opencl``/``wasm``) Loopty
``@kernel`` definitions and checked :class:`~loopty.Schedule` builders:

1. Skeleton modal projections (:func:`mg_modal_to_skel_kernel`,
   :func:`mg_skel_to_modal_add_kernel`).
2. :math:`H^{+1/2}` trilinear-hat gather, lock-free parallel CSR scatter-add,
   and unsplit vertex-sheet diagonal smoothing (:func:`mg_hat_gather_kernel`,
   :func:`mg_hat_scatter_add_csr_kernel`,
   :func:`mg_apply_vertex_sheet_unsplit_kernel`).
3. Sparse block-matrix operators and multi-channel curl-skeleton BSR matvecs
   (:func:`mg_apply_box_l1_kernel`, :func:`mg_apply_box_l12_kernel`,
   :func:`mg_apply_bsr_matvec_k_kernel`).
4. Two-stage :math:`O(r_p r_c^2 + r_p^2 r_c)` upward Galerkin projection,
   pairwise block symmetrization, and 3-component sparse leaf curl SpMM
   (:func:`mg_galerkin_upward_stage1_kernel`,
   :func:`mg_galerkin_upward_stage2_kernel`,
   :func:`mg_symmetrize_box_pairs_kernel`, :func:`mg_leaf_curl_spmm_kernel`).
5. Matrix-free 3D vector skeleton List-2 far-field apply and direct 3D vector
   far-field matvec for Stokes and Navier linear elasticity
   (:func:`mg_apply_vec_list2_sl_kernel`, :func:`mg_apply_vec_list2_dl_kernel`,
   :func:`mg_apply_vec_far_direct_kernel`).

Irreducible non-polyhedral algorithmic helpers (partial-pivoting Gauss--Jordan
LU/RAS inversion, Householder Strong-RRQR skeleton ID, binary-search CSR leaf
projection, heapsort-merge curl CSR extraction, graph BFS sheet partitioning,
sequential CSR Gauss--Seidel, and variable-size leaf smoothers) are bundled
strictly through :func:`volumential._native.builder.build_external_c_aot_library`
(:class:`~loopty.backends.aot.AOTExternalCModule`) with SHA-256
``manifest.json`` verification and explicit ``"external-c-unverified"``
provenance.
"""

from __future__ import annotations

import hashlib
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Ragged,
    Rows,
    Schedule,
    dims,
    kernel,
    let,
    reduce_sum,
)
from loopty.math import sqrt

from volumential._native.builder import (
    build_external_c_aot_library,
    default_aot_output_dir,
)
from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)
from volumential._runtime.native_compile import load_verified_aot_library


_SHARED_LIB_SUFFIX: str = (
    ".dylib"
    if sys.platform == "darwin"
    else (".dll" if sys.platform == "win32" else ".so")
)

(
    _n_box,
    _n_cbox,
    _n_verts,
    _n_unsplit,
    _n_bm,
    _n_pairs,
    _n_blk,
    _n_blk2,
    _n_p,
    _n_c,
    _n_g,
    _n_q,
    _n_nodes,
    _k_ch,
    _r_pad,
    _r_row,
    _r_col,
    _r_p,
    _r_c,
    _s_pad,
) = dims(
    "n_box n_cbox n_verts n_unsplit n_bm n_pairs n_blk n_blk2 "
    "n_p n_c n_g n_q n_nodes k_ch r_pad r_row r_col r_p r_c s_pad"
)

_rag_l1 = Ragged("omg_l1")
_rag_l2 = Ragged("omg_l2")
_rag_bsr = Ragged("omg_bsr")
_rag_v2b = Ragged("omg_v2b")
_rag_grp = Ragged("omg_grp")
_rag_curl = Ragged("omg_curl")
_rag_vl2 = Ragged("omg_vl2")

_T_omg = DType("T_omg")

_DUMMY_F64: np.ndarray = np.zeros(1, dtype=np.float64)
_DUMMY_I64: np.ndarray = np.zeros(1, dtype=np.int64)
_DUMMY_I32: np.ndarray = np.zeros(1, dtype=np.int32)
_DUMMY_I8: np.ndarray = np.zeros(1, dtype=np.int8)


# ---------------------------------------------------------------------------
# 1. Idiomatic Multi-Target Loopty @kernels for OMG-BIE Apply & Setup
# ---------------------------------------------------------------------------


@kernel
def mg_modal_to_skel_kernel(
    m_arr: Arr[Fin[_n_box], Fin[_r_pad], Fin[_s_pad], _T_omg],  # pyright: ignore
    u_box: Arr[Fin[_n_box], Fin[_r_pad], _T_omg],  # pyright: ignore
    q_skel: Arr[Fin[_n_box], Fin[_s_pad], _T_omg],  # pyright: ignore
):
    """Map box modal coefficients ``u_box`` to skeleton charges ``q_skel``."""
    for b in q_skel.dom:
        for s in q_skel.dom[0]:
            q_skel[b, s] = reduce_sum(
                m_arr[b, r, s] * u_box[b, r] for r in u_box.dom[0]
            )


@kernel
def mg_skel_to_modal_add_kernel(
    m_arr: Arr[Fin[_n_box], Fin[_r_pad], Fin[_s_pad], _T_omg],  # pyright: ignore
    loc_skel: Arr[Fin[_n_box], Fin[_s_pad], _T_omg],  # pyright: ignore
    scale: _T_omg,  # pyright: ignore
    y_box: Arr[Fin[_n_box], Fin[_r_pad], _T_omg],  # pyright: ignore
):
    """Accumulate scaled skeleton locals ``loc_skel`` into box modes ``y_box``."""
    for b in y_box.dom:
        for r in y_box.dom[0]:
            y_box[b, r] += scale * reduce_sum(
                m_arr[b, r, s] * loc_skel[b, s] for s in loc_skel.dom[0]
            )


@kernel
def mg_hat_gather_kernel(
    safe_vid: Arr[Fin[_n_box], Fin[_r_pad], Fin[_n_verts]],  # pyright: ignore
    valid_mask: Arr[Fin[_n_box], Fin[_r_pad], _T_omg],  # pyright: ignore
    u_vert: Arr[Fin[_n_verts], _T_omg],  # pyright: ignore
    u_box: Arr[Fin[_n_box], Fin[_r_pad], _T_omg],  # pyright: ignore
):
    """Gather vertex-space trilinear-hat values into padded box slots."""
    for b in u_box.dom:
        for m in u_box.dom[0]:
            v = let(safe_vid[b, m])
            u_box[b, m] = valid_mask[b, m] * u_vert[v]


@kernel
def mg_hat_scatter_add_csr_kernel(
    v2b_idx: Arr[Fin[_n_verts], _rag_v2b, Fin[_n_bm]],  # pyright: ignore
    y_box_flat: Arr[Fin[_n_bm], _T_omg],  # pyright: ignore
    y_vert: Arr[Fin[_n_verts], _T_omg],  # pyright: ignore
):
    """Lock-free parallel vertex gather-sum replacing box-to-vertex scatter-add."""
    for v in y_vert.dom:
        y_vert[v] = reduce_sum(y_box_flat[v2b_idx[v, e]] for e in v2b_idx.dom[v])


@kernel
def mg_apply_vertex_sheet_unsplit_kernel(
    unsplit_idx: Arr[Fin[_n_unsplit], Distinct[Fin[_n_verts]]],  # pyright: ignore
    unsplit_diag_inv: Arr[Fin[_n_unsplit], _T_omg],  # pyright: ignore
    omega: _T_omg,  # pyright: ignore
    rhs: Arr[Fin[_n_verts], _T_omg],  # pyright: ignore
    out: Arr[Fin[_n_verts], _T_omg],  # pyright: ignore
):
    """Apply damped diagonal Jacobi smoothing on all unsplit hat vertices."""
    for i in unsplit_idx.dom:
        v = let(unsplit_idx[i])
        out[v] = omega * unsplit_diag_inv[i] * rhs[v]


@kernel
def mg_symmetrize_box_pairs_kernel(
    rev_idx: Arr[Fin[_n_pairs], Fin[_n_pairs]],  # pyright: ignore
    blocks_in: Arr[Fin[_n_pairs], Fin[_r_pad], Fin[_r_pad], _T_omg],  # pyright: ignore
    blocks_out: Arr[Fin[_n_pairs], Fin[_r_pad], Fin[_r_pad], _T_omg],  # pyright: ignore
):
    """Enforce exact pairwise symmetry ``0.5 * (B_{ts} + B_{st}^T)``."""
    for kp in blocks_out.dom:
        rk = let(rev_idx[kp])
        for r in blocks_out.dom[0]:
            for c in blocks_out.dom[0, 0]:
                blocks_out[kp, r, c] = 0.5 * (
                    blocks_in[kp, r, c] + blocks_in[rk, c, r]
                )


@kernel
def mg_apply_box_l1_kernel(
    l1_col: Arr[Fin[_n_box], _rag_l1, Fin[_n_box]],  # pyright: ignore
    l1_blk: Arr[Fin[_n_box], _rag_l1, Fin[_n_blk]],  # pyright: ignore
    l1_data: Arr[Fin[_n_blk], Fin[_r_pad], Fin[_r_pad], _T_omg],  # pyright: ignore
    u_box: Arr[Fin[_n_box], Fin[_r_pad], _T_omg],  # pyright: ignore
    y_box: Arr[Fin[_n_box], Fin[_r_pad], _T_omg],  # pyright: ignore
):
    """Apply coarse-level List-1 BSR operator ``y_box = L1 @ u_box``."""
    for b in y_box.dom:
        for r in y_box.dom[0]:
            y_box[b, r] = 0.0
        for p in l1_col.dom[b]:
            bs = let(l1_col[b, p])
            bi = let(l1_blk[b, p])
            for r in y_box.dom[0]:
                y_box[b, r] += reduce_sum(
                    l1_data[bi, r, c] * u_box[bs, c] for c in u_box.dom[0]
                )


@kernel
def mg_apply_box_l12_kernel(
    l1_col: Arr[Fin[_n_box], _rag_l1, Fin[_n_box]],  # pyright: ignore
    l1_blk: Arr[Fin[_n_box], _rag_l1, Fin[_n_blk]],  # pyright: ignore
    l1_data: Arr[Fin[_n_blk], Fin[_r_pad], Fin[_r_pad], _T_omg],  # pyright: ignore
    l2_col: Arr[Fin[_n_box], _rag_l2, Fin[_n_box]],  # pyright: ignore
    l2_blk: Arr[Fin[_n_box], _rag_l2, Fin[_n_blk2]],  # pyright: ignore
    l2_data: Arr[Fin[_n_blk2], Fin[_r_pad], Fin[_r_pad], _T_omg],  # pyright: ignore
    u_box: Arr[Fin[_n_box], Fin[_r_pad], _T_omg],  # pyright: ignore
    y_box: Arr[Fin[_n_box], Fin[_r_pad], _T_omg],  # pyright: ignore
):
    """Apply fused coarse-level List-1 + List-2 BSR operator ``(L1 + L2) u``."""
    for b in y_box.dom:
        for r in y_box.dom[0]:
            y_box[b, r] = 0.0
        for p in l1_col.dom[b]:
            bs = let(l1_col[b, p])
            bi = let(l1_blk[b, p])
            for r in y_box.dom[0]:
                y_box[b, r] += reduce_sum(
                    l1_data[bi, r, c] * u_box[bs, c] for c in u_box.dom[0]
                )
        for q in l2_col.dom[b]:
            bs2 = let(l2_col[b, q])
            bi2 = let(l2_blk[b, q])
            for r in y_box.dom[0]:
                y_box[b, r] += reduce_sum(
                    l2_data[bi2, r, c] * u_box[bs2, c] for c in u_box.dom[0]
                )


@kernel
def mg_apply_bsr_matvec_k_kernel(
    bsr_col: Arr[Fin[_n_box], _rag_bsr, Fin[_n_cbox]],  # pyright: ignore
    bsr_blk: Arr[Fin[_n_box], _rag_bsr, Fin[_n_blk]],  # pyright: ignore
    bsr_data: Arr[Fin[_n_blk], Fin[_r_row], Fin[_r_col], _T_omg],  # pyright: ignore
    x_ch: Arr[Fin[_k_ch], Fin[_n_cbox], Fin[_r_col], _T_omg],  # pyright: ignore
    y_ch: Arr[Fin[_k_ch], Fin[_n_box], Fin[_r_row], _T_omg],  # pyright: ignore
    add_to_y: Const[bool],  # pyright: ignore
):
    """Apply multi-channel BSR matvec across ``k_ch`` skeleton channels."""
    for b in bsr_col.dom:
        for ch in x_ch.dom:
            for r in y_ch.dom[0, 0]:
                if not add_to_y:
                    y_ch[ch, b, r] = 0.0
                for p in bsr_col.dom[b]:
                    bs = let(bsr_col[b, p])
                    bi = let(bsr_blk[b, p])
                    y_ch[ch, b, r] += reduce_sum(
                        bsr_data[bi, r, c] * x_ch[ch, bs, c] for c in x_ch.dom[0, 0]
                    )


@kernel
def mg_galerkin_upward_stage1_kernel(
    ct_idx: Arr[Fin[_n_g], Fin[_n_c]],  # pyright: ignore
    bk_idx: Arr[Fin[_n_g], Fin[_n_blk]],  # pyright: ignore
    t_mat: Arr[Fin[_n_c], Fin[_r_p], Fin[_r_c], _T_omg],  # pyright: ignore
    c_blks: Arr[Fin[_n_blk], Fin[_r_c], Fin[_r_c], _T_omg],  # pyright: ignore
    tmp_out: Arr[Fin[_n_g], Fin[_r_p], Fin[_r_c], _T_omg],  # pyright: ignore
):
    """Stage 1 of upward Galerkin projection: ``tmp[g] = T[ct[g]] @ C[bk[g]]``."""
    for g in tmp_out.dom:
        ct = let(ct_idx[g])
        bk = let(bk_idx[g])
        for r in tmp_out.dom[0]:
            for j in tmp_out.dom[0, 0]:
                tmp_out[g, r, j] = reduce_sum(
                    t_mat[ct, r, k] * c_blks[bk, k, j] for k in c_blks.dom[0]
                )


@kernel
def mg_galerkin_upward_stage2_kernel(
    cs_idx: Arr[Fin[_n_p], _rag_grp, Fin[_n_c]],  # pyright: ignore
    g_idx: Arr[Fin[_n_p], _rag_grp, Fin[_n_g]],  # pyright: ignore
    tmp_in: Arr[Fin[_n_g], Fin[_r_p], Fin[_r_c], _T_omg],  # pyright: ignore
    t_mat: Arr[Fin[_n_c], Fin[_r_p], Fin[_r_c], _T_omg],  # pyright: ignore
    p_l1: Arr[Fin[_n_p], Fin[_r_p], Fin[_r_p], _T_omg],  # pyright: ignore
):
    """Stage 2 of upward Galerkin projection: ``p_l1[p] += tmp[g] @ T[cs[g]]^T``."""
    for pidx in cs_idx.dom:
        for e in cs_idx.dom[pidx]:
            cs = let(cs_idx[pidx, e])
            gi = let(g_idx[pidx, e])
            for r in p_l1.dom[0]:
                for c in p_l1.dom[0, 0]:
                    p_l1[pidx, r, c] += reduce_sum(
                        tmp_in[gi, r, j] * t_mat[cs, c, j] for j in tmp_in.dom[0, 0]
                    )


@kernel
def mg_leaf_curl_spmm_kernel(
    c_col: Arr[Fin[_n_q], _rag_curl, Fin[_n_nodes]],  # pyright: ignore
    c_v0: Arr[Fin[_n_q], _rag_curl, _T_omg],  # pyright: ignore
    c_v1: Arr[Fin[_n_q], _rag_curl, _T_omg],  # pyright: ignore
    c_v2: Arr[Fin[_n_q], _rag_curl, _T_omg],  # pyright: ignore
    q_rows: Arr[Fin[_n_nodes], Fin[_r_pad], _T_omg],  # pyright: ignore
    cp0: Arr[Fin[_n_q], Fin[_r_pad], _T_omg],  # pyright: ignore
    cp1: Arr[Fin[_n_q], Fin[_r_pad], _T_omg],  # pyright: ignore
    cp2: Arr[Fin[_n_q], Fin[_r_pad], _T_omg],  # pyright: ignore
):
    """Fused 3-component sparse surface-curl SpMM over active quadrature rows."""
    for iq in cp0.dom:
        for c in cp0.dom[0]:
            cp0[iq, c] = 0.0
            cp1[iq, c] = 0.0
            cp2[iq, c] = 0.0
        for p in c_col.dom[iq]:
            col = let(c_col[iq, p])
            v0 = let(c_v0[iq, p])
            v1 = let(c_v1[iq, p])
            v2 = let(c_v2[iq, p])
            for c in cp0.dom[0]:
                qv = let(q_rows[col, c])
                cp0[iq, c] += v0 * qv
                cp1[iq, c] += v1 * qv
                cp2[iq, c] += v2 * qv


@kernel
def mg_apply_vec_list2_sl_kernel(
    l2_src: Arr[Fin[_n_box], _rag_vl2, Fin[_n_box]],  # pyright: ignore
    skel_coords: Arr[Fin[_n_box], Fin[_s_pad], Fin[3], _T_omg],  # pyright: ignore
    q_sl: Arr[Fin[_n_box], Fin[3], Fin[_s_pad], _T_omg],  # pyright: ignore
    c_sl: _T_omg,  # pyright: ignore
    kap: _T_omg,  # pyright: ignore
    loc_skel: Arr[Fin[_n_box], Fin[3], Fin[_s_pad], _T_omg],  # pyright: ignore
):
    """Matrix-free 3D Stokeslet/Kelvinlet List-2 skeleton M2L contraction."""
    for bt in l2_src.dom:
        for st in skel_coords.dom[0]:
            xt0 = let(skel_coords[bt, st, 0])
            xt1 = let(skel_coords[bt, st, 1])
            xt2 = let(skel_coords[bt, st, 2])
            for p in l2_src.dom[bt]:
                bs = let(l2_src[bt, p])
                for ss in skel_coords.dom[0]:
                    dx = let(xt0 - skel_coords[bs, ss, 0])
                    dy = let(xt1 - skel_coords[bs, ss, 1])
                    dz = let(xt2 - skel_coords[bs, ss, 2])
                    r2 = let(dx * dx + dy * dy + dz * dz)
                    if r2 > 1e-28:
                        inv_r = let(1.0 / sqrt(r2))
                        inv_r2 = let(inv_r * inv_r)
                        f0 = let(q_sl[bs, 0, ss])
                        f1 = let(q_sl[bs, 1, ss])
                        f2 = let(q_sl[bs, 2, ss])
                        rdotf = let((dx * f0 + dy * f1 + dz * f2) * inv_r2)
                        fac = let(c_sl * inv_r)
                        loc_skel[bt, 0, st] += fac * (kap * f0 + dx * rdotf)
                        loc_skel[bt, 1, st] += fac * (kap * f1 + dy * rdotf)
                        loc_skel[bt, 2, st] += fac * (kap * f2 + dz * rdotf)


@kernel
def mg_apply_vec_list2_dl_kernel(
    l2_src: Arr[Fin[_n_box], _rag_vl2, Fin[_n_box]],  # pyright: ignore
    skel_coords: Arr[Fin[_n_box], Fin[_s_pad], Fin[3], _T_omg],  # pyright: ignore
    q_dl: Arr[Fin[_n_box], Fin[3], Fin[3], Fin[_s_pad], _T_omg],  # pyright: ignore
    c_d3: _T_omg,  # pyright: ignore
    c_om2: _T_omg,  # pyright: ignore
    loc_skel: Arr[Fin[_n_box], Fin[3], Fin[_s_pad], _T_omg],  # pyright: ignore
):
    """Matrix-free 3D Stresslet/Navier-Traction List-2 skeleton M2L contraction."""
    for bt in l2_src.dom:
        for st in skel_coords.dom[0]:
            xt0 = let(skel_coords[bt, st, 0])
            xt1 = let(skel_coords[bt, st, 1])
            xt2 = let(skel_coords[bt, st, 2])
            for p in l2_src.dom[bt]:
                bs = let(l2_src[bt, p])
                for ss in skel_coords.dom[0]:
                    dx = let(xt0 - skel_coords[bs, ss, 0])
                    dy = let(xt1 - skel_coords[bs, ss, 1])
                    dz = let(xt2 - skel_coords[bs, ss, 2])
                    r2 = let(dx * dx + dy * dy + dz * dz)
                    if r2 > 1e-28:
                        inv_r = let(1.0 / sqrt(r2))
                        inv_r2 = let(inv_r * inv_r)
                        inv_r3 = let(inv_r * inv_r2)
                        inv_r5 = let(inv_r3 * inv_r2)
                        q00 = let(q_dl[bs, 0, 0, ss])
                        q01 = let(q_dl[bs, 0, 1, ss])
                        q02 = let(q_dl[bs, 0, 2, ss])
                        q10 = let(q_dl[bs, 1, 0, ss])
                        q11 = let(q_dl[bs, 1, 1, ss])
                        q12 = let(q_dl[bs, 1, 2, ss])
                        q20 = let(q_dl[bs, 2, 0, ss])
                        q21 = let(q_dl[bs, 2, 1, ss])
                        q22 = let(q_dl[bs, 2, 2, ss])
                        r0 = let(dx * q00 + dy * q01 + dz * q02)
                        r1 = let(dx * q10 + dy * q11 + dz * q12)
                        r2v = let(dx * q20 + dy * q21 + dz * q22)
                        dot_ja = let(dx * r0 + dy * r1 + dz * r2v)
                        fac3 = let(c_d3 * inv_r5 * dot_ja)
                        tr_q = let(q00 + q11 + q22)
                        s0 = let(dx * q00 + dy * q10 + dz * q20)
                        s1 = let(dx * q01 + dy * q11 + dz * q21)
                        s2 = let(dx * q02 + dy * q12 + dz * q22)
                        f_om = let(c_om2 * inv_r3)
                        loc_skel[bt, 0, st] += fac3 * dx + f_om * (
                            r0 + s0 - dx * tr_q
                        )
                        loc_skel[bt, 1, st] += fac3 * dy + f_om * (
                            r1 + s1 - dy * tr_q
                        )
                        loc_skel[bt, 2, st] += fac3 * dz + f_om * (
                            r2v + s2 - dz * tr_q
                        )


@kernel
def mg_apply_vec_far_direct_kernel(
    xyz: Arr[Fin[_n_nodes], Fin[3], _T_omg],  # pyright: ignore
    nrm: Arr[Fin[_n_nodes], Fin[3], _T_omg],  # pyright: ignore
    sw_vec: Arr[Fin[_n_nodes], Fin[3], _T_omg],  # pyright: ignore
    c_sl: _T_omg,  # pyright: ignore
    kap: _T_omg,  # pyright: ignore
    c_d3: _T_omg,  # pyright: ignore
    c_om2: _T_omg,  # pyright: ignore
    out_vec: Arr[Fin[_n_nodes], Fin[3], _T_omg],  # pyright: ignore
):
    """Direct O(N^2) 3D Stokes / Navier elasticity boundary matvec."""
    for i in out_vec.dom:
        xi0 = let(xyz[i, 0])
        xi1 = let(xyz[i, 1])
        xi2 = let(xyz[i, 2])
        out_vec[i, 0] = 0.0
        out_vec[i, 1] = 0.0
        out_vec[i, 2] = 0.0
        for j in xyz.dom:
            dx = let(xi0 - xyz[j, 0])
            dy = let(xi1 - xyz[j, 1])
            dz = let(xi2 - xyz[j, 2])
            r2 = let(dx * dx + dy * dy + dz * dz)
            if r2 > 1e-28:
                inv_r = let(1.0 / sqrt(r2))
                inv_r2 = let(inv_r * inv_r)
                inv_r3 = let(inv_r * inv_r2)
                inv_r5 = let(inv_r3 * inv_r2)
                s0 = let(sw_vec[j, 0])
                s1 = let(sw_vec[j, 1])
                s2 = let(sw_vec[j, 2])
                rdots = let(dx * s0 + dy * s1 + dz * s2)
                nx = let(nrm[j, 0])
                ny = let(nrm[j, 1])
                nz = let(nrm[j, 2])
                rdotn = let(dx * nx + dy * ny + dz * nz)
                ndots = let(nx * s0 + ny * s1 + nz * s2)
                f_sl = let(c_sl * inv_r)
                f_d3 = let(c_d3 * rdotn * inv_r5 * rdots)
                f_om = let(c_om2 * inv_r3)
                out_vec[i, 0] += (
                    f_sl * (kap * s0 + dx * rdots * inv_r2)
                    + f_d3 * dx
                    + f_om * (rdotn * s0 + nx * rdots - dx * ndots)
                )
                out_vec[i, 1] += (
                    f_sl * (kap * s1 + dy * rdots * inv_r2)
                    + f_d3 * dy
                    + f_om * (rdotn * s1 + ny * rdots - dy * ndots)
                )
                out_vec[i, 2] += (
                    f_sl * (kap * s2 + dz * rdots * inv_r2)
                    + f_d3 * dz
                    + f_om * (rdotn * s2 + nz * rdots - dz * ndots)
                )


_OMG_BIE_KERNELS: dict[str, Any] = {
    "modal_to_skel": mg_modal_to_skel_kernel,
    "skel_to_modal_add": mg_skel_to_modal_add_kernel,
    "hat_gather": mg_hat_gather_kernel,
    "hat_scatter_add_csr": mg_hat_scatter_add_csr_kernel,
    "vertex_sheet_unsplit": mg_apply_vertex_sheet_unsplit_kernel,
    "symmetrize_box_pairs": mg_symmetrize_box_pairs_kernel,
    "box_l1": mg_apply_box_l1_kernel,
    "box_l12": mg_apply_box_l12_kernel,
    "bsr_matvec_k": mg_apply_bsr_matvec_k_kernel,
    "galerkin_upward_stage1": mg_galerkin_upward_stage1_kernel,
    "galerkin_upward_stage2": mg_galerkin_upward_stage2_kernel,
    "leaf_curl_spmm": mg_leaf_curl_spmm_kernel,
    "vec_list2_sl": mg_apply_vec_list2_sl_kernel,
    "vec_list2_dl": mg_apply_vec_list2_dl_kernel,
    "vec_far_direct": mg_apply_vec_far_direct_kernel,
}

_OUTER_LOOP_NAME: dict[str, str] = {
    "modal_to_skel": "b",
    "skel_to_modal_add": "b",
    "hat_gather": "b",
    "hat_scatter_add_csr": "v",
    "vertex_sheet_unsplit": "i",
    "symmetrize_box_pairs": "kp",
    "box_l1": "b",
    "box_l12": "b",
    "bsr_matvec_k": "b",
    "galerkin_upward_stage1": "g",
    "galerkin_upward_stage2": "pidx",
    "leaf_curl_spmm": "iq",
    "vec_list2_sl": "bt",
    "vec_list2_dl": "bt",
    "vec_far_direct": "i",
}


def _specialize_omg_bie_kernel(
    kind: str,
    dtype_str: str = "<f8",
    *,
    add_to_y: bool = False,
) -> Any:
    """Specialize one symbolic OMG-BIE ``@kernel`` for dtype and flags."""
    if kind not in _OMG_BIE_KERNELS:
        raise ValueError(f"Unknown OMG-BIE kernel kind: {kind!r}")
    kern = _OMG_BIE_KERNELS[kind]
    if kind == "bsr_matvec_k":
        return kern.specialize(T_omg=np.dtype(dtype_str), add_to_y=bool(add_to_y))
    return kern.specialize(T_omg=np.dtype(dtype_str))


def _apply_omg_bie_c_schedule(
    sched: Schedule,
    kind: str,
    *,
    parallel: bool,
) -> Schedule:
    """Apply checked CPU schedule (outer parallelism + host SIMD ISA)."""
    if parallel:
        sched = sched.parallel(sched.loop(_OUTER_LOOP_NAME[kind]))
    return sched.with_host_isa()


@lru_cache(maxsize=128)
def omg_bie_schedule(
    kind: str,
    dtype_str: str = "<f8",
    *,
    target: str = "c",
    parallel: bool = True,
    add_to_y: bool = False,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule` for OMG-BIE.

    Supports ``target="c"``, ``"opencl"``, and ``"wasm"`` across real floating
    dtypes (``float32`` / ``float64``).
    """
    kern = _specialize_omg_bie_kernel(kind, dtype_str, add_to_y=add_to_y)
    sched = Schedule(kern, target=target)
    if target == "c":
        return _apply_omg_bie_c_schedule(sched, kind, parallel=parallel)
    if target == "opencl":
        return sched.on_groups(sched.loop(_OUTER_LOOP_NAME[kind]), axis=0)
    return sched


@lru_cache(maxsize=128)
def native_c_omg_bie_kernel(
    kind: str,
    dtype_str: str = "<f8",
    *,
    parallel: bool = True,
    add_to_y: bool = False,
) -> NativeCKernel:
    """Compile and cache one Native-C OMG-BIE Loopty kernel."""
    kern = _specialize_omg_bie_kernel(kind, dtype_str, add_to_y=add_to_y)
    return compile_native_c_kernel(
        kern,
        lambda s: _apply_omg_bie_c_schedule(s, kind, parallel=parallel),
    ).auto_checking_once()


def rows_view(values: np.ndarray, *, offsets: np.ndarray) -> Any:
    """Construct a :class:`loopty.Rows` ragged wrapper for CSR/BSR kernels."""
    return Rows(values, offsets=offsets)


def set_omg_omp_threads(n_threads: int) -> None:
    """Configure OpenMP thread count when ``n_threads > 0``."""
    if n_threads > 0:
        lib = load_omg_bie_aot_helpers()
        if lib is not None:
            lib.mg_set_omp_threads(int(n_threads))


# ---------------------------------------------------------------------------
# 2. Irreducible Algorithmic Helpers via SHA-256 Verified AOTExternalCModule
# ---------------------------------------------------------------------------

_OMG_EXT_C_SOURCE = r"""
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

void mg_set_omp_threads(
    int32_t n_threads
) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
}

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

int32_t mg_project_leaf_list1_f64(
    int32_t family_code,
    double param,
    double alpha,
    double beta,
    double gamma,
    int32_t use_weight_scaling,
    const double *a_inv,
    double aniso_pref,
    int32_t n_pairs,
    int32_t r_pad,
    const int64_t *list1_tgt,
    const int64_t *list1_src,
    const int64_t *leaf_starts,
    const int64_t *leaf_ends,
    const double *x_p,
    const double *y_p,
    const double *z_p,
    int32_t has_nrm,
    const double *nx_p,
    const double *ny_p,
    const double *nz_p,
    const double *w_p,
    const double *sw_p,
    const double *isw_p,
    const double *q_flat,
    const int64_t *q_offsets,
    const int64_t *leaf_ranks,
    int32_t has_delta_csr,
    const int32_t *d_indptr,
    const int32_t *d_indices,
    const double *d_data,
    int32_t has_diag_out,
    const int64_t *diag_offsets,
    double *diag_out,
    int32_t store_fine_l1,
    const int64_t *fine_l1_offsets,
    double *fine_l1_out,
    double *list1_out,
    int32_t n_threads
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
            if (bt == bs && has_diag_out) {
                memcpy(
                    diag_out + (size_t)diag_offsets[bt],
                    mat,
                    need_m * sizeof(double)
                );
            }
            if (store_fine_l1) {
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
    int32_t family_code,
    double param,
    double beta,
    double gamma,
    int32_t n_pairs,
    int32_t n_q,
    int32_t n_hi,
    const int64_t *pair_t,
    const int64_t *pair_s,
    const double *tgt_xyz,
    const double *hi_xyz,
    const double *hi_nrm,
    const double *hi_wts,
    const double *l_hi,
    double *out_blocks,
    int32_t n_threads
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
    int32_t n_pairs,
    int32_t n_loc,
    int32_t n_qt,
    int32_t n_qs,
    const int64_t *pair_t,
    const int64_t *pair_s,
    const double *t_xyz,
    const double *t_curl,
    const double *s_xyz,
    const double *s_curl,
    double *out_blocks,
    int32_t n_threads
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
    int32_t n_blocks,
    const int64_t *nrows,
    const int64_t *ncols,
    const int64_t *offsets,
    const double *data,
    int32_t norm_mode,
    double *out_norms,
    int32_t n_threads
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
    int32_t n_blocks,
    const int64_t *sizes,
    const int64_t *offsets,
    const double *in_blocks,
    double *out_inv,
    int32_t *status_flags,
    int32_t symmetrize,
    int32_t n_threads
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
    int32_t n_patches,
    const int64_t *sizes,
    const int64_t *own_starts,
    const int64_t *own_ends,
    const int64_t *in_offsets,
    const int64_t *out_offsets,
    const double *in_mats,
    double *out_rows,
    int32_t *status_flags,
    int32_t n_threads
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
    int32_t n,
    const int32_t *indptr,
    const int32_t *indices,
    const double *data,
    const double *diag_inv,
    double omega,
    int32_t direction,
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
    int32_t n_pairs,
    int32_t r_pad,
    const int64_t *list1_tgt,
    const int64_t *list1_src,
    int32_t has_rev_pair,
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
    int32_t has_delta_csr,
    const int32_t *d_indptr,
    const int32_t *d_indices,
    const double *d_data,
    const double *q_flat,
    const int64_t *q_offsets,
    int32_t r1_n_comp,
    double stab_alpha,
    const double *sv_proj_flat,
    const int64_t *sv_proj_offsets,
    double *list1_out,
    int32_t n_threads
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
            int64_t rev_kp = has_rev_pair ? rev_pair_idx[kp] : -1;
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
    int32_t n_leaves,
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
    int32_t has_delta_csr,
    const int32_t *d_indptr,
    const int32_t *d_indices,
    const double *d_data,
    int32_t r1_n_comp,
    double stab_alpha,
    const double *sv_leaf_flat,
    const int64_t *sv_leaf_offsets,
    const int64_t *diag_offsets,
    double *diag_out,
    int32_t n_threads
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
            if (has_delta_csr) {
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
    int32_t vec_family,
    double mu,
    double nu,
    double beta,
    double gamma,
    int32_t n_pairs,
    int32_t n_q,
    int32_t n_hi,
    const int64_t *pair_t,
    const int64_t *pair_s,
    const double *tgt_xyz,
    const double *hi_xyz,
    const double *hi_nrm,
    const double *hi_wts,
    const double *l_hi,
    double *out_blocks,
    int32_t n_threads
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

int32_t mg_project_vec_leaf_list1_f64(
    int32_t vec_family,
    double mu,
    double nu,
    double alpha,
    double beta,
    double gamma,
    double rank1_alpha,
    int32_t use_weight_scaling,
    int32_t n_pairs,
    int32_t r_pad,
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
    int32_t has_delta_csr,
    const int32_t *d_indptr,
    const int32_t *d_indices,
    const double *d_data,
    int32_t has_diag_out,
    const int64_t *diag_offsets,
    double *diag_out,
    int32_t store_fine_l1,
    const int64_t *fine_l1_offsets,
    double *fine_l1_out,
    double *list1_out,
    int32_t n_threads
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
            if (bt == bs && has_diag_out) {
                memcpy(
                    diag_out + (size_t)diag_offsets[bt],
                    mat,
                    need_m * sizeof(double)
                );
            }
            if (store_fine_l1) {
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
    int32_t n_boxes,
    int32_t dim,
    int32_t s_deg,
    int32_t n_poly,
    const int32_t *multi_idx,
    const int64_t *pts_starts,
    const int64_t *pts_ends,
    const double *pts_xyz,
    double tol,
    double max_entry,
    int32_t max_rank,
    int32_t s_pad_cap,
    int64_t *out_ranks,
    int64_t *out_skel_idx,
    const int64_t *interp_offsets,
    double *out_interp,
    double *out_max_entry,
    int32_t n_threads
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
    int32_t dim,
    int32_t family_code,
    double param,
    const double *a_inv,
    double aniso_pref,
    double beta,
    double gamma,
    int32_t use_hyper,
    int32_t r1_n_comp,
    double r1_alpha,
    int32_t n_pairs,
    int32_t r_pad,
    int32_t s_pad,
    const int64_t *tgt_idx,
    const int64_t *src_idx,
    int32_t has_rev_pair,
    const int64_t *rev_pair_idx,
    const double *skel_coords,
    const double *mono_tgt,
    const double *mono_src,
    const double *dip_src,
    const double *curl_m,
    const double *r1_vecs,
    double *out_blocks,
    int32_t n_threads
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
            int64_t rev_kp = has_rev_pair ? rev_pair_idx[kp] : -1;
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
    int32_t vec_family,
    double mu,
    double nu,
    double beta,
    double gamma,
    int32_t use_vec_m,
    int32_t r1_n_comp,
    double r1_alpha,
    int32_t n_pairs,
    int32_t r_vec,
    int32_t r_sc,
    int32_t s_pad,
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
    int32_t n_threads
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
    int32_t vec_family,
    double mu,
    double nu,
    double beta,
    double gamma,
    int32_t use_weight_scaling,
    int32_t r1_n_comp,
    double r1_alpha,
    int32_t n_pairs,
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
    int32_t n_threads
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

void mg_apply_vertex_sheet_block_f64(
    int32_t n_verts,
    int32_t n_unsplit,
    const int32_t *unsplit_idx,
    const double *unsplit_diag_inv,
    int32_t n_split,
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
    int32_t n_leaves,
    const int64_t *starts,
    const int64_t *ends,
    const int64_t *inv_offsets,
    const double *inv_data,
    double omega,
    const double *rhs,
    double *out,
    int32_t n_threads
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
    int32_t n_leaves,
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
    int32_t n_threads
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
    int32_t phase,
    int32_t same_pattern,
    int32_t n_leaves,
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
    int32_t n_threads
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
    int32_t n_leaves,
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
    int32_t n_threads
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
    int32_t n_leaves,
    int32_t n_entities,
    int32_t has_node_elem,
    int32_t has_comp_ids,
    int32_t has_straddling,
    const int64_t *leaf_starts,
    const int64_t *leaf_ends,
    const int64_t *perm,
    const int32_t *nbr_indptr,
    const int32_t *nbr_indices,
    const int64_t *node_elem,
    const int64_t *comp_ids,
    const int32_t *straddling_flags,
    int32_t *out_sheet_id,
    int32_t *out_leaf_n_sheets,
    int32_t *out_is_boundary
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
            int32_t ent = (has_node_elem != 0)
                ? (int32_t)node_elem[gi]
                : (int32_t)gi;
            if (stamp[ent] != st) {
                stamp[ent] = st;
                ent_label[ent] = -1;
                ent_comp[ent] = (has_comp_ids != 0) ? (int32_t)comp_ids[gi] : -1;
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
                    if (has_comp_ids != 0 && ent_comp[en] != c0) continue;
                    ent_label[en] = cur_sh;
                    queue[qt++] = en;
                }
            }
            ++cur_sh;
        }
        out_leaf_n_sheets[b] = cur_sh;
        for (int64_t p = 0; p < m; ++p) {
            int64_t gi = perm[s0 + p];
            int32_t ent = (has_node_elem != 0)
                ? (int32_t)node_elem[gi]
                : (int32_t)gi;
            int32_t lbl = ent_label[ent];
            out_sheet_id[s0 + p] = lbl;
            int32_t is_b = (has_straddling != 0 && straddling_flags[ent])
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
"""


def _omg_ext_func_specs() -> tuple[dict[str, Any], ...]:
    """Return ``AOTExternalCFunc`` descriptors for OMG algorithmic helpers."""
    return (
        {
            "name": "mg_set_omp_threads",
            "arg_names": ("n_threads",),
            "arg_dtypes": ("int32",),
        },
        {
            "name": "mg_project_leaf_list1_f64",
            "arg_names": (
                "family_code",
                "param",
                "alpha",
                "beta",
                "gamma",
                "use_weight_scaling",
                "a_inv",
                "aniso_pref",
                "n_pairs",
                "r_pad",
                "list1_tgt",
                "list1_src",
                "leaf_starts",
                "leaf_ends",
                "x_p",
                "y_p",
                "z_p",
                "has_nrm",
                "nx_p",
                "ny_p",
                "nz_p",
                "w_p",
                "sw_p",
                "isw_p",
                "q_flat",
                "q_offsets",
                "leaf_ranks",
                "has_delta_csr",
                "d_indptr",
                "d_indices",
                "d_data",
                "has_diag_out",
                "diag_offsets",
                "diag_out",
                "store_fine_l1",
                "fine_l1_offsets",
                "fine_l1_out",
                "list1_out",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "double",
                "double",
                "double",
                "double",
                "int32",
                "const double *",
                "double",
                "int32",
                "int32",
                "const int64 *",
                "const int64 *",
                "const int64 *",
                "const int64 *",
                "const double *",
                "const double *",
                "const double *",
                "int32",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const int64 *",
                "const int64 *",
                "int32",
                "const int32 *",
                "const int32 *",
                "const double *",
                "int32",
                "const int64 *",
                "double *",
                "int32",
                "const int64 *",
                "double *",
                "double *",
                "int32",
            ),
            "restype": "int32",
        },
        {
            "name": "mg_eval_tri_near_pairs_f64",
            "arg_names": (
                "family_code",
                "param",
                "beta",
                "gamma",
                "n_pairs",
                "n_q",
                "n_hi",
                "pair_t",
                "pair_s",
                "tgt_xyz",
                "hi_xyz",
                "hi_nrm",
                "hi_wts",
                "l_hi",
                "out_blocks",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "double",
                "double",
                "double",
                "int32",
                "int32",
                "int32",
                "const int64 *",
                "const int64 *",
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
            "name": "mg_eval_maue_pairs_f64",
            "arg_names": (
                "n_pairs",
                "n_loc",
                "n_qt",
                "n_qs",
                "pair_t",
                "pair_s",
                "t_xyz",
                "t_curl",
                "s_xyz",
                "s_curl",
                "out_blocks",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "int32",
                "const int64 *",
                "const int64 *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "mg_compute_block_norms_f64",
            "arg_names": (
                "n_blocks",
                "nrows",
                "ncols",
                "offsets",
                "data",
                "norm_mode",
                "out_norms",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "const int64 *",
                "const int64 *",
                "const int64 *",
                "const double *",
                "int32",
                "double *",
                "int32",
            ),
        },
        {
            "name": "mg_batch_invert_blocks_f64",
            "arg_names": (
                "n_blocks",
                "sizes",
                "offsets",
                "in_blocks",
                "out_inv",
                "status_flags",
                "symmetrize",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "const int64 *",
                "const int64 *",
                "const double *",
                "double *",
                "int32 *",
                "int32",
                "int32",
            ),
        },
        {
            "name": "mg_batch_ras_own_rows_f64",
            "arg_names": (
                "n_patches",
                "sizes",
                "own_starts",
                "own_ends",
                "in_offsets",
                "out_offsets",
                "in_mats",
                "out_rows",
                "status_flags",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "const int64 *",
                "const int64 *",
                "const int64 *",
                "const int64 *",
                "const int64 *",
                "const double *",
                "double *",
                "int32 *",
                "int32",
            ),
        },
        {
            "name": "mg_csr_gs_sweep_f64",
            "arg_names": (
                "n",
                "indptr",
                "indices",
                "data",
                "diag_inv",
                "omega",
                "direction",
                "rhs",
                "u",
            ),
            "arg_dtypes": (
                "int32",
                "const int32 *",
                "const int32 *",
                "const double *",
                "const double *",
                "double",
                "int32",
                "const double *",
                "double *",
            ),
        },
        {
            "name": "mg_project_maue_leaf_list1_f64",
            "arg_names": (
                "n_pairs",
                "r_pad",
                "list1_tgt",
                "list1_src",
                "has_rev_pair",
                "rev_pair_idx",
                "leaf_ranks",
                "leaf_starts",
                "leaf_ends",
                "aq_starts",
                "aq_ends",
                "aq_xyz",
                "cproj_offsets",
                "cproj0",
                "cproj1",
                "cproj2",
                "has_delta_csr",
                "d_indptr",
                "d_indices",
                "d_data",
                "q_flat",
                "q_offsets",
                "r1_n_comp",
                "stab_alpha",
                "sv_proj_flat",
                "sv_proj_offsets",
                "list1_out",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "const int64 *",
                "const int64 *",
                "int32",
                "const int64 *",
                "const int64 *",
                "const int64 *",
                "const int64 *",
                "const int64 *",
                "const int64 *",
                "const double *",
                "const int64 *",
                "const double *",
                "const double *",
                "const double *",
                "int32",
                "const int32 *",
                "const int32 *",
                "const double *",
                "const double *",
                "const int64 *",
                "int32",
                "double",
                "const double *",
                "const int64 *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "mg_project_maue_leaf_diag_sparse_f64",
            "arg_names": (
                "n_leaves",
                "leaf_starts",
                "leaf_ends",
                "aq_starts",
                "aq_ends",
                "aq_xyz",
                "c_row_ptr",
                "c_col_idx",
                "c_v0",
                "c_v1",
                "c_v2",
                "has_delta_csr",
                "d_indptr",
                "d_indices",
                "d_data",
                "r1_n_comp",
                "stab_alpha",
                "sv_leaf_flat",
                "sv_leaf_offsets",
                "diag_offsets",
                "diag_out",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "const int64 *",
                "const int64 *",
                "const int64 *",
                "const int64 *",
                "const double *",
                "const int64 *",
                "const int32 *",
                "const double *",
                "const double *",
                "const double *",
                "int32",
                "const int32 *",
                "const int32 *",
                "const double *",
                "int32",
                "double",
                "const double *",
                "const int64 *",
                "const int64 *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "mg_eval_vec_tri_near_pairs_f64",
            "arg_names": (
                "vec_family",
                "mu",
                "nu",
                "beta",
                "gamma",
                "n_pairs",
                "n_q",
                "n_hi",
                "pair_t",
                "pair_s",
                "tgt_xyz",
                "hi_xyz",
                "hi_nrm",
                "hi_wts",
                "l_hi",
                "out_blocks",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "double",
                "double",
                "double",
                "double",
                "int32",
                "int32",
                "int32",
                "const int64 *",
                "const int64 *",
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
            "name": "mg_project_vec_leaf_list1_f64",
            "arg_names": (
                "vec_family",
                "mu",
                "nu",
                "alpha",
                "beta",
                "gamma",
                "rank1_alpha",
                "use_weight_scaling",
                "n_pairs",
                "r_pad",
                "list1_tgt",
                "list1_src",
                "leaf_starts",
                "leaf_ends",
                "xyz_p",
                "nrm_p",
                "w_p",
                "sw_p",
                "isw_p",
                "q_flat",
                "q_offsets",
                "leaf_ranks",
                "has_delta_csr",
                "d_indptr",
                "d_indices",
                "d_data",
                "has_diag_out",
                "diag_offsets",
                "diag_out",
                "store_fine_l1",
                "fine_l1_offsets",
                "fine_l1_out",
                "list1_out",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "double",
                "double",
                "double",
                "double",
                "double",
                "double",
                "int32",
                "int32",
                "int32",
                "const int64 *",
                "const int64 *",
                "const int64 *",
                "const int64 *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const int64 *",
                "const int64 *",
                "int32",
                "const int32 *",
                "const int32 *",
                "const double *",
                "int32",
                "const int64 *",
                "double *",
                "int32",
                "const int64 *",
                "double *",
                "double *",
                "int32",
            ),
            "restype": "int32",
        },
        {
            "name": "mg_batched_bounded_skel_id_f64",
            "arg_names": (
                "n_boxes",
                "dim",
                "s_deg",
                "n_poly",
                "multi_idx",
                "pts_starts",
                "pts_ends",
                "pts_xyz",
                "tol",
                "max_entry",
                "max_rank",
                "s_pad_cap",
                "out_ranks",
                "out_skel_idx",
                "interp_offsets",
                "out_interp",
                "out_max_entry",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "int32",
                "const int32 *",
                "const int64 *",
                "const int64 *",
                "const double *",
                "double",
                "double",
                "int32",
                "int32",
                "int64 *",
                "int64 *",
                "const int64 *",
                "double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "mg_eval_list2_scalar_f64",
            "arg_names": (
                "dim",
                "family_code",
                "param",
                "a_inv",
                "aniso_pref",
                "beta",
                "gamma",
                "use_hyper",
                "r1_n_comp",
                "r1_alpha",
                "n_pairs",
                "r_pad",
                "s_pad",
                "tgt_idx",
                "src_idx",
                "has_rev_pair",
                "rev_pair_idx",
                "skel_coords",
                "mono_tgt",
                "mono_src",
                "dip_src",
                "curl_m",
                "r1_vecs",
                "out_blocks",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "double",
                "const double *",
                "double",
                "double",
                "double",
                "int32",
                "int32",
                "double",
                "int32",
                "int32",
                "int32",
                "const int64 *",
                "const int64 *",
                "int32",
                "const int64 *",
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
            "name": "mg_eval_list2_vec_f64",
            "arg_names": (
                "vec_family",
                "mu",
                "nu",
                "beta",
                "gamma",
                "use_vec_m",
                "r1_n_comp",
                "r1_alpha",
                "n_pairs",
                "r_vec",
                "r_sc",
                "s_pad",
                "tgt_idx",
                "src_idx",
                "skel_coords",
                "mono_sc_tgt",
                "mono_sc_src",
                "dip_sc_src",
                "vec_mono_tgt",
                "vec_mono_src",
                "r1_vecs",
                "out_blocks",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "double",
                "double",
                "double",
                "double",
                "int32",
                "int32",
                "double",
                "int32",
                "int32",
                "int32",
                "int32",
                "const int64 *",
                "const int64 *",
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
            "name": "mg_eval_vec_leaf_pairs_f64",
            "arg_names": (
                "vec_family",
                "mu",
                "nu",
                "beta",
                "gamma",
                "use_weight_scaling",
                "r1_n_comp",
                "r1_alpha",
                "n_pairs",
                "pair_tgt",
                "pair_src",
                "leaf_starts",
                "leaf_ends",
                "xyz_p",
                "nrm_p",
                "w_p",
                "sw_p",
                "isw_p",
                "r1_vecs_p",
                "n_fine_dofs",
                "out_offsets",
                "out_flat",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "double",
                "double",
                "double",
                "double",
                "int32",
                "int32",
                "double",
                "int32",
                "const int64 *",
                "const int64 *",
                "const int64 *",
                "const int64 *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "int64",
                "const int64 *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "mg_apply_vertex_sheet_block_f64",
            "arg_names": (
                "n_verts",
                "n_unsplit",
                "unsplit_idx",
                "unsplit_diag_inv",
                "n_split",
                "split_grp_offsets",
                "split_grp_vids",
                "split_inv_offsets",
                "split_inv_data",
                "omega",
                "rhs",
                "out",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "const int32 *",
                "const double *",
                "int32",
                "const int32 *",
                "const int32 *",
                "const int64 *",
                "const double *",
                "double",
                "const double *",
                "double *",
            ),
        },
        {
            "name": "mg_apply_leaf_block_jacobi_f64",
            "arg_names": (
                "n_leaves",
                "starts",
                "ends",
                "inv_offsets",
                "inv_data",
                "omega",
                "rhs",
                "out",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "const int64 *",
                "const int64 *",
                "const int64 *",
                "const double *",
                "double",
                "const double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "mg_apply_leaf_ras_f64",
            "arg_names": (
                "n_leaves",
                "starts",
                "ends",
                "is_coupled",
                "d0_inv_offsets",
                "d0_inv_data",
                "patch_idx_offsets",
                "patch_idx_data",
                "patch_inv_offsets",
                "patch_inv_data",
                "omega",
                "rhs",
                "out",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "const int64 *",
                "const int64 *",
                "const int32 *",
                "const int64 *",
                "const double *",
                "const int64 *",
                "const int64 *",
                "const int64 *",
                "const double *",
                "double",
                "const double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "mg_extract_leaf_curl_csr_f64",
            "arg_names": (
                "phase",
                "same_pattern",
                "n_leaves",
                "leaf_starts",
                "leaf_ends",
                "perm",
                "c0_ip",
                "c0_ix",
                "c0_dt",
                "c1_ip",
                "c1_ix",
                "c1_dt",
                "c2_ip",
                "c2_ix",
                "c2_dt",
                "aq_starts",
                "aq_ends",
                "nnz_starts",
                "nnz_ends",
                "out_aq_idx",
                "out_row_counts",
                "out_col_idx",
                "out_v0",
                "out_v1",
                "out_v2",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "const int64 *",
                "const int64 *",
                "const int64 *",
                "const int32 *",
                "const int32 *",
                "const double *",
                "const int32 *",
                "const int32 *",
                "const double *",
                "const int32 *",
                "const int32 *",
                "const double *",
                "int64 *",
                "int64 *",
                "int64 *",
                "int64 *",
                "int64 *",
                "int64 *",
                "int32 *",
                "double *",
                "double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "mg_leaf_curl_spmm_f64",
            "arg_names": (
                "n_leaves",
                "aq_starts",
                "aq_ends",
                "c_row_ptr",
                "c_col_idx",
                "c_v0",
                "c_v1",
                "c_v2",
                "leaf_ranks",
                "q_offsets",
                "q_flat",
                "cproj_offsets",
                "cp0_out",
                "cp1_out",
                "cp2_out",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "const int64 *",
                "const int64 *",
                "const int64 *",
                "const int32 *",
                "const double *",
                "const double *",
                "const double *",
                "const int64 *",
                "const int64 *",
                "const double *",
                "const int64 *",
                "double *",
                "double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "mg_batched_leaf_topo_bfs_i32",
            "arg_names": (
                "n_leaves",
                "n_entities",
                "has_node_elem",
                "has_comp_ids",
                "has_straddling",
                "leaf_starts",
                "leaf_ends",
                "perm",
                "nbr_indptr",
                "nbr_indices",
                "node_elem",
                "comp_ids",
                "straddling_flags",
                "out_sheet_id",
                "out_leaf_n_sheets",
                "out_is_boundary",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "int32",
                "int32",
                "const int64 *",
                "const int64 *",
                "const int64 *",
                "const int32 *",
                "const int32 *",
                "const int64 *",
                "const int64 *",
                "const int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
            ),
        },
    )


_EXT_LIB_LOCK = threading.Lock()
_EXT_LIB_STATE: dict[str, Any] = {"initialized": False, "handle": None}
_EXT_EXTRA_CFLAGS_OMG: tuple[str, ...] = (
    "-funroll-loops",
    "-fno-math-errno",
    "-fno-trapping-math",
)


def load_omg_bie_aot_helpers() -> Any | None:
    """Compile (once, with SHA-256 disk cache) and load OMG AOT helpers."""
    if _EXT_LIB_STATE["initialized"]:
        return _EXT_LIB_STATE["handle"]
    with _EXT_LIB_LOCK:
        if _EXT_LIB_STATE["initialized"]:
            return _EXT_LIB_STATE["handle"]
        key_bytes = (
            _OMG_EXT_C_SOURCE + "|" + " ".join(_EXT_EXTRA_CFLAGS_OMG)
        ).encode("utf-8")
        digest = hashlib.sha256(key_bytes).hexdigest()[:16]
        lib_name = f"volumential_omg_ext_{digest}"
        out_dir = default_aot_output_dir(f"omg_ext_{digest}", target="native")
        so_path = out_dir / f"lib{lib_name}{_SHARED_LIB_SUFFIX}"
        manifest_path = out_dir / "manifest.json"
        handle: Any | None = None
        if so_path.is_file() and manifest_path.is_file():
            try:
                handle = load_verified_aot_library(
                    so_path, manifest_path=manifest_path, verify_sha256=True
                )
            except Exception:
                handle = None
        if handle is None:
            for omp, march in ((True, True), (False, True), (False, False)):
                try:
                    art = build_external_c_aot_library(
                        lib_name,
                        _OMG_EXT_C_SOURCE,
                        _omg_ext_func_specs(),
                        output_dir=out_dir,
                        target="native",
                        extra_cflags=_EXT_EXTRA_CFLAGS_OMG,
                        link_libs=("m",),
                        openmp=omp,
                        opt_level=3,
                        march_native=march,
                        description=(
                            "Octree BIE multigrid algorithmic helpers "
                            "(pivoted LU/RAS, Householder Strong-RRQR, CSR "
                            "binary-search leaf projection, BFS, heapsort)"
                        ),
                    )
                    handle = load_verified_aot_library(
                        Path(art.shared_lib_path),
                        manifest_path=Path(art.manifest_path),
                        verify_sha256=True,
                    )
                    break
                except Exception:
                    continue
        _EXT_LIB_STATE["handle"] = handle
        _EXT_LIB_STATE["initialized"] = True
        return _EXT_LIB_STATE["handle"]


def omg_bie_aot_helpers_available() -> bool:
    """Return ``True`` when the SHA-256 verified OMG AOT helper library loads."""
    return load_omg_bie_aot_helpers() is not None


__all__ = [
    "_DUMMY_F64",
    "_DUMMY_I8",
    "_DUMMY_I32",
    "_DUMMY_I64",
    "_OMG_BIE_KERNELS",
    "load_omg_bie_aot_helpers",
    "mg_apply_box_l1_kernel",
    "mg_apply_box_l12_kernel",
    "mg_apply_bsr_matvec_k_kernel",
    "mg_apply_vec_far_direct_kernel",
    "mg_apply_vec_list2_dl_kernel",
    "mg_apply_vec_list2_sl_kernel",
    "mg_apply_vertex_sheet_unsplit_kernel",
    "mg_galerkin_upward_stage1_kernel",
    "mg_galerkin_upward_stage2_kernel",
    "mg_hat_gather_kernel",
    "mg_hat_scatter_add_csr_kernel",
    "mg_leaf_curl_spmm_kernel",
    "mg_modal_to_skel_kernel",
    "mg_skel_to_modal_add_kernel",
    "mg_symmetrize_box_pairs_kernel",
    "native_c_omg_bie_kernel",
    "omg_bie_aot_helpers_available",
    "omg_bie_schedule",
    "rows_view",
    "set_omg_omp_threads",
]
