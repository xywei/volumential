# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportUndefinedVariable=false
"""Batched Multi-RHS (``K = 1..32+``) Loopty Native-C AVX-512 backend for
:mod:`volumential.fmm.taylor_m2l`.

Reuses M2L shift factors, azimuthal/radial tables, CSR interaction offsets,
and PDE-conforming List-1 orbit/case tables simultaneously across ``K``
right-hand-side densities laid out with trailing unit-stride batch axis
``(..., K)``.  Compile-time register-tiled ``tile_k`` (``4``, ``8``, ``16``)
AVX-512 micro-kernels plus L3-resident box-chunked T2E/E2T deliver multi-fold
speedups over ``K`` sequential single-RHS solves with zero OpenCL launches.
"""

from __future__ import annotations

import contextlib
import time
from functools import lru_cache
from typing import Any

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Nat,
    Ragged,
    Real,
    Rows,
    Schedule,
    dims,
    kernel,
    let,
    scratch,
)
from loopty.math import where

from volumential._runtime.device import to_host
from volumential._runtime.native_c_backend import (
    HostScratchPool,
    NativeCKernel,
    compile_native_c_schedule,
    keep_pool,
    packed,
    per_box_rescale_native_c,
    temporary_for,
    tensor_contract_nd_native_c,
    zero_array_native_c,
)
from volumential.fmm._base import warn_missing_near_field
from volumential.fmm.taylor_m2l._native_c import (
    _mirror_hierarchy_plan,
    _mirror_level_m2l_plan,
    _mirror_list4_plan,
    _mirror_list34_level_plan,
)
from volumential.fmm.taylor_m2l.kernels import _unpack_fp16_expr


# ---------------------------------------------------------------------------
# 1. Symbolic Dimensions & Polymorphic DTypes
# ---------------------------------------------------------------------------

(
    _nb_pts,
    _nb_boxes,
    _nb_g,
    _nb_src,
    _nb_tgt,
    _nb_out,
    _nb_parents,
    _nb_children,
    _nb_orth,
    _nb_slabs,
    _nb_merge_k,
    _nb_q,
    _nb_modes,
    _nb_k_sp,
    _nb_k_l2l,
    _nb_lam,
    _nb_m,
    _nb_m_ev,
    _nb_m_od,
    _nb_ch_p,
    _nb_ch_ev,
    _nb_ch_od,
    _nb_rad,
    _nb_exp,
    _nb_cids,
    _nb_quad,
    _nb_rank,
    _nb_cases,
    _nb_in,
    _nb_out_d,
    _nb_par,
    _nb_oct,
    _nb_pairs,
    _nb_rhs,
) = dims(
    "nb_pts nb_boxes nb_g nb_src nb_tgt nb_out nb_parents nb_children nb_orth "
    "nb_slabs nb_merge_k nb_q nb_modes nb_k_sp nb_k_l2l nb_lam nb_m nb_m_ev "
    "nb_m_od nb_ch_p nb_ch_ev nb_ch_od nb_rad nb_exp nb_cids nb_quad nb_rank "
    "nb_cases nb_in nb_out_d nb_par nb_oct nb_pairs nb_rhs"
)

_bpairs = Ragged("bpairs")
_bring_modes = Ragged("bring_modes")
_bprow = Ragged("bprow")

_T_val_b = DType("T_val_b", default=Real, kind="floating")
_T_mat_b = DType("T_mat_b", default=Real, kind="floating")
_T_out_b = DType("T_out_b", default=Real, kind="floating")

# L3-resident box chunk size for box-independent T2E / E2T stages
_M2L_BOX_CHUNK = 256


# ---------------------------------------------------------------------------
# 2. Pure-Loopty OpenMP Encode / Gather / Scatter / Reorder Kernels
# ---------------------------------------------------------------------------


@kernel
def taylor_batch_pack_leading_perm_cpu_kernel(
    src_k_n: Arr[Fin[_nb_rhs], Fin[_nb_pts], _T_val_b],
    perm: Arr[Fin[_nb_pts], Fin[_nb_pts]],
    dst_n_k: Arr[Fin[_nb_pts], Fin[_nb_rhs], _T_out_b],
):
    """Fused OpenMP transpose + reorder ``(K, n_pts) -> (n_pts, K)``."""
    for i in dst_n_k.dom:
        pi = perm[i]
        for k in dst_n_k.dom[i]:
            dst_n_k[i, k] = src_k_n[k, pi]


@kernel
def taylor_batch_pack_leading_cpu_kernel(
    src_k_n: Arr[Fin[_nb_rhs], Fin[_nb_pts], _T_val_b],
    dst_n_k: Arr[Fin[_nb_pts], Fin[_nb_rhs], _T_out_b],
):
    """Parallel OpenMP transpose ``(K, n_pts) -> (n_pts, K)``."""
    for i in dst_n_k.dom:
        for k in dst_n_k.dom[i]:
            dst_n_k[i, k] = src_k_n[k, i]


@kernel
def taylor_batch_pack_trailing_perm_cpu_kernel(
    src_n_k: Arr[Fin[_nb_pts], Fin[_nb_rhs], _T_val_b],
    perm: Arr[Fin[_nb_pts], Fin[_nb_pts]],
    dst_n_k: Arr[Fin[_nb_pts], Fin[_nb_rhs], _T_out_b],
):
    """Parallel OpenMP reorder ``src[perm[i], k] -> dst[i, k]``."""
    for i in dst_n_k.dom:
        pi = perm[i]
        for k in dst_n_k.dom[i]:
            dst_n_k[i, k] = src_n_k[pi, k]


@kernel
def taylor_batch_unpack_leading_perm_cpu_kernel(
    src_n_k: Arr[Fin[_nb_pts], Fin[_nb_rhs], _T_val_b],
    perm: Arr[Fin[_nb_pts], Fin[_nb_pts]],
    dst_k_n: Arr[Fin[_nb_rhs], Fin[_nb_pts], _T_out_b],
):
    """Fused OpenMP reorder + transpose ``(n_pts, K) -> (K, n_pts)``."""
    for i in perm.dom:
        pi = perm[i]
        for k in dst_k_n.dom:
            dst_k_n[k, i] = src_n_k[pi, k]


@kernel
def taylor_batch_unpack_leading_cpu_kernel(
    src_n_k: Arr[Fin[_nb_pts], Fin[_nb_rhs], _T_val_b],
    dst_k_n: Arr[Fin[_nb_rhs], Fin[_nb_pts], _T_out_b],
):
    """Parallel OpenMP transpose ``(n_pts, K) -> (K, n_pts)``."""
    for i in src_n_k.dom:
        for k in dst_k_n.dom:
            dst_k_n[k, i] = src_n_k[i, k]


@kernel
def taylor_batch_gather_to_k_major_cpu_kernel(
    src_weights: Arr[Fin[_nb_pts], Fin[_nb_rhs], _T_val_b],
    box_gidx: Arr[Fin[_nb_boxes], Fin[_nb_q], Fin[_nb_pts]],
    f_k_act: Arr[Fin[_nb_rhs], Fin[_nb_boxes], Fin[_nb_q], _T_out_b],
):
    """Gather ``(n_pts, K)`` directly into ``(K, n_boxes, n_q)`` in parallel."""
    for b in box_gidx.dom:
        for k in f_k_act.dom:
            for q in box_gidx.dom[b]:
                gi = box_gidx[b, q]
                f_k_act[k, b, q] = src_weights[gi, k]


@kernel
def taylor_batch_extract_modes_to_k_minor_cpu_kernel(
    cheb_k: Arr[Fin[_nb_rhs], Fin[_nb_boxes], Fin[_nb_q], _T_val_b],
    mode_flat_idx: Arr[Fin[_nb_modes], Fin[_nb_q]],
    src_raw: Arr[Fin[_nb_boxes], Fin[_nb_modes], Fin[_nb_rhs], _T_out_b],
):
    """Extract Chebyshev modes from ``(K, n_b, n_q)`` to ``(n_b, n_m, K)``."""
    for b in src_raw.dom:
        for m in mode_flat_idx.dom:
            mi = mode_flat_idx[m]
            for k in src_raw.dom[b, m]:
                src_raw[b, m, k] = cheb_k[k, b, mi]


@kernel
def taylor_batch_extract_modes_scaled_to_k_minor_cpu_kernel(
    cheb_k: Arr[Fin[_nb_rhs], Fin[_nb_boxes], Fin[_nb_q], _T_val_b],
    mode_flat_idx: Arr[Fin[_nb_modes], Fin[_nb_q]],
    box_scale: Arr[Fin[_nb_boxes], _T_mat_b],
    src_raw: Arr[Fin[_nb_boxes], Fin[_nb_modes], Fin[_nb_rhs], _T_out_b],
):
    """Extract and box-scale modes from ``(K, n_b, n_q)`` to ``(n_b, n_m, K)``."""
    for b in src_raw.dom:
        sc = let(box_scale[b])
        for m in mode_flat_idx.dom:
            mi = mode_flat_idx[m]
            for k in src_raw.dom[b, m]:
                src_raw[b, m, k] = sc * cheb_k[k, b, mi]


@kernel
def taylor_batch_gather_box_weights_cpu_kernel(
    src_weights: Arr[Fin[_nb_pts], Fin[_nb_rhs], _T_val_b],
    box_gidx: Arr[Fin[_nb_boxes], Fin[_nb_q], Fin[_nb_pts]],
    x_src: Arr[Fin[_nb_boxes], Fin[_nb_q], Fin[_nb_rhs], _T_out_b],
):
    """Batched AVX-512 gather of leaf weights into ``(n_boxes, n_q, K)``."""
    for b in x_src.dom:
        for q in x_src.dom[b]:
            gi = box_gidx[b, q]
            for k in x_src.dom[b, q]:
                x_src[b, q, k] = src_weights[gi, k]


@kernel
def taylor_batch_scatter_pot_cpu_kernel(
    y_box: Arr[Fin[_nb_boxes], Fin[_nb_q], Fin[_nb_rhs], _T_val_b],
    box_gidx: Arr[Fin[_nb_boxes], Fin[_nb_q], Distinct[Fin[_nb_pts]]],
    pot: Arr[Fin[_nb_pts], Fin[_nb_rhs], _T_out_b],
):
    """Batched AVX-512 scatter-add of per-box potentials into ``(n_pts, K)``."""
    for b in y_box.dom:
        for q in y_box.dom[b]:
            gi = box_gidx[b, q]
            for k in y_box.dom[b, q]:
                pot[gi, k] += y_box[b, q, k]


# ---------------------------------------------------------------------------
# 3. Compile-Time Register-Tiled AVX-512 Batched Far-Field Kernels
# ---------------------------------------------------------------------------


@kernel
def taylor_batch_p2m_tiled_cpu_kernel(
    src_weights: Arr[Fin[_nb_pts], Fin[tile_k], _T_val_b],  # noqa: F821
    box_gidx: Arr[Fin[_nb_boxes], Fin[_nb_q], Fin[_nb_pts]],
    p2m_mat_t: Arr[Fin[_nb_modes], Fin[_nb_q], _T_mat_b],
    dst_idx: Arr[Fin[_nb_boxes], Distinct[Fin[_nb_out]]],
    mpole: Arr[Fin[_nb_out], Fin[_nb_modes], Fin[tile_k], _T_out_b],  # noqa: F821
    *,
    tile_k: Const[int] = 8,
):
    """Register-accumulated batched AVX-512 P2M across ``tile_k`` RHSs."""
    for b in box_gidx.dom:
        db = dst_idx[b]
        for m in p2m_mat_t.dom:
            acc = scratch(Fin[tile_k], dtype=_T_out_b)
            for ki0 in acc.dom:
                acc[ki0] = 0.0
            for q in p2m_mat_t.dom[m]:
                pm = let(p2m_mat_t[m, q])
                gi = box_gidx[b, q]
                for ki in acc.dom:
                    acc[ki] += pm * src_weights[gi, ki]
            for ki_o in acc.dom:
                mpole[db, m, ki_o] = acc[ki_o]


@kernel
def taylor_batch_m2m_apply_wh_tiled_cpu_kernel(
    wh_buf: Arr[
        Fin[_nb_parents], Fin[_nb_orth], Fin[_nb_modes], Fin[tile_k], _T_val_b  # noqa: F821
    ],
    t_m2m_t: Arr[Fin[_nb_modes], Fin[_nb_modes], _T_mat_b],
    par_xor_t: Arr[Fin[_nb_modes], Fin[_nb_modes], Fin[_nb_orth]],
    dst_parent: Arr[Fin[_nb_parents], Distinct[Fin[_nb_out]]],
    mpole_parent: Arr[Fin[_nb_out], Fin[_nb_modes], Fin[tile_k], _T_out_b],  # noqa: F821
    *,
    tile_k: Const[int] = 8,
    accumulate: Const[bool] = True,
):
    """Register-accumulated batched AVX-512 Taylor M2M apply."""
    for p in wh_buf.dom:
        dp = dst_parent[p]
        for nu in t_m2m_t.dom:
            acc = scratch(Fin[tile_k], dtype=_T_out_b)
            for ki0 in acc.dom:
                acc[ki0] = 0.0
            for mu in t_m2m_t.dom[nu]:
                tv = let(t_m2m_t[nu, mu])
                px = par_xor_t[nu, mu]
                for ki in acc.dom:
                    acc[ki] += tv * wh_buf[p, px, mu, ki]
            for ki_o in acc.dom:
                if accumulate:
                    mpole_parent[dp, nu, ki_o] += acc[ki_o]
                else:
                    mpole_parent[dp, nu, ki_o] = acc[ki_o]


@kernel
def taylor_batch_l2p_tiled_cpu_kernel(
    loc: Arr[Fin[_nb_src], Fin[_nb_modes], Fin[tile_k], _T_val_b],  # noqa: F821
    src_idx: Arr[Fin[_nb_boxes], Fin[_nb_src]],
    l2p_mat_t: Arr[Fin[_nb_q], Fin[_nb_modes], _T_mat_b],
    box_gidx: Arr[Fin[_nb_boxes], Fin[_nb_q], Distinct[Fin[_nb_pts]]],
    pot: Arr[Fin[_nb_pts], Fin[tile_k], _T_out_b],  # noqa: F821
    *,
    tile_k: Const[int] = 8,
    accumulate: Const[bool] = False,
):
    """Register-accumulated batched AVX-512 L2P across ``tile_k`` RHSs."""
    for b in src_idx.dom:
        sb = src_idx[b]
        for q in l2p_mat_t.dom:
            gi = box_gidx[b, q]
            acc = scratch(Fin[tile_k], dtype=_T_out_b)
            for ki0 in acc.dom:
                acc[ki0] = 0.0
            for m in l2p_mat_t.dom[q]:
                lm = let(l2p_mat_t[q, m])
                for ki in acc.dom:
                    acc[ki] += lm * loc[sb, m, ki]
            for ki_o in acc.dom:
                if accumulate:
                    pot[gi, ki_o] += acc[ki_o]
                else:
                    pot[gi, ki_o] = acc[ki_o]


@kernel
def taylor_batch_sparse_apply_tiled_cpu_kernel(
    inp: Arr[Fin[_nb_boxes], Fin[_nb_in], Fin[tile_k], _T_val_b],  # noqa: F821
    w_val_t: Arr[Fin[_nb_out_d], Fin[_nb_k_sp], _T_mat_b],
    w_col_t: Arr[Fin[_nb_out_d], Fin[_nb_k_sp], Fin[_nb_in]],
    scale: _T_mat_b,
    out: Arr[Fin[_nb_boxes], Fin[_nb_out_d], Fin[tile_k], _T_out_b],  # noqa: F821
    *,
    tile_k: Const[int] = 8,
    accumulate: Const[bool] = False,
):
    """Register-accumulated batched AVX-512 sparse block apply."""
    for b in out.dom:
        for r in out.dom[b]:
            acc = scratch(Fin[tile_k], dtype=_T_out_b)
            for ki0 in acc.dom:
                acc[ki0] = 0.0
            for s in w_val_t.dom[r]:
                wv = let(scale * w_val_t[r, s])
                wc = w_col_t[r, s]
                for ki in acc.dom:
                    acc[ki] += wv * inp[b, wc, ki]
            for ki_o in acc.dom:
                if accumulate:
                    out[b, r, ki_o] += acc[ki_o]
                else:
                    out[b, r, ki_o] = acc[ki_o]


@kernel
def taylor_batch_t2e_radial_cone_tiled_cpu_kernel(
    f_buf: Arr[
        Fin[_nb_boxes], Fin[2], Fin[_nb_rad], Fin[_nb_ch_p], Fin[tile_k], _T_val_b  # noqa: F821
    ],
    lam2: Arr[Fin[_nb_lam], _T_mat_b],
    t2e_lm: Arr[Fin[_nb_lam], Fin[_nb_ch_p], _T_mat_b],
    t2e_lm_srho: Arr[Fin[_nb_lam], Fin[_nb_ch_p], _T_mat_b],
    odd_sgn: _T_mat_b,
    c_out: Arr[Fin[_nb_boxes], Fin[_nb_lam], Fin[_nb_ch_p], Fin[tile_k], _T_out_b],  # noqa: F821
    *,
    tile_k: Const[int] = 8,
):
    """Register-accumulated single-cone Horner radial T2E across ``tile_k`` RHSs."""
    for b in c_out.dom:
        for j in c_out.dom[b]:
            l2 = let(lam2[j])
            for c in c_out.dom[b, j]:
                lm_v = let(t2e_lm[j, c])
                lms_v = let(odd_sgn * t2e_lm_srho[j, c])
                acc = scratch(Fin[tile_k], dtype=_T_out_b)
                for ki0 in acc.dom:
                    acc[ki0] = 0.0
                for r in f_buf.dom[b, 0]:
                    for ki in acc.dom:
                        acc[ki] = acc[ki] * l2 + (
                            lm_v * f_buf[b, 0, r, c, ki]
                            + lms_v * f_buf[b, 1, r, c, ki]
                        )
                for ki_o in acc.dom:
                    c_out[b, j, c, ki_o] = acc[ki_o]


@kernel
def taylor_batch_t2e_azimuthal_tiled_cpu_kernel(
    c_flat: Arr[
        Fin[_nb_g], Fin[tile_b], Fin[_nb_lam], Fin[_nb_ch_p], Fin[tile_k], _T_val_b  # noqa: F821
    ],
    ring_mode_idx: Arr[Fin[_nb_lam], _bring_modes, Distinct[Fin[_nb_exp]]],
    even_ch_idx: Arr[Fin[_nb_ch_ev], Fin[_nb_ch_p]],
    odd_ch_idx: Arr[Fin[_nb_ch_od], Fin[_nb_ch_p]],
    az_ev_t: Arr[Fin[_nb_exp], Fin[_nb_ch_ev], _T_mat_b],
    az_od_t: Arr[Fin[_nb_exp], Fin[_nb_ch_od], _T_mat_b],
    w_re: Arr[Fin[_nb_g], Fin[tile_b], Fin[_nb_exp], Fin[tile_k], _T_out_b],  # noqa: F821
    w_im: Arr[Fin[_nb_g], Fin[tile_b], Fin[_nb_exp], Fin[tile_k], _T_out_b],  # noqa: F821
    *,
    tile_b: Const[int] = 4,
    tile_k: Const[int] = 8,
):
    """Box-and-RHS register-tiled parity-packed azimuthal T2E."""
    for g in w_re.dom:
        for j in ring_mode_idx.dom:
            for r in ring_mode_idx.dom[j]:
                mu = ring_mode_idx[j, r]
                acc_re = scratch((tile_b, tile_k), dtype=_T_out_b)
                acc_im = scratch((tile_b, tile_k), dtype=_T_out_b)
                for bi0 in acc_re.dom:
                    for ki0 in acc_re.dom[bi0]:
                        acc_re[bi0, ki0] = 0.0
                        acc_im[bi0, ki0] = 0.0
                for ce in even_ch_idx.dom:
                    ae = let(az_ev_t[mu, ce])
                    ec = even_ch_idx[ce]
                    for bi in acc_re.dom:
                        for ki in acc_re.dom[bi]:
                            acc_re[bi, ki] += ae * c_flat[g, bi, j, ec, ki]
                for co in odd_ch_idx.dom:
                    ao = let(az_od_t[mu, co])
                    oc = odd_ch_idx[co]
                    for bi2 in acc_im.dom:
                        for ki2 in acc_im.dom[bi2]:
                            acc_im[bi2, ki2] += ao * c_flat[g, bi2, j, oc, ki2]
                for bi_o in acc_re.dom:
                    for ki_o in acc_re.dom[bi_o]:
                        w_re[g, bi_o, mu, ki_o] = acc_re[bi_o, ki_o]
                        w_im[g, bi_o, mu, ki_o] = acc_im[bi_o, ki_o]


@kernel
def taylor_batch_t2e_azimuthal_k_tiled_cpu_kernel(
    c_flat: Arr[Fin[_nb_boxes], Fin[_nb_lam], Fin[_nb_ch_p], Fin[tile_k], _T_val_b],  # noqa: F821
    ring_mode_idx: Arr[Fin[_nb_lam], _bring_modes, Distinct[Fin[_nb_exp]]],
    even_ch_idx: Arr[Fin[_nb_ch_ev], Fin[_nb_ch_p]],
    odd_ch_idx: Arr[Fin[_nb_ch_od], Fin[_nb_ch_p]],
    az_ev_t: Arr[Fin[_nb_exp], Fin[_nb_ch_ev], _T_mat_b],
    az_od_t: Arr[Fin[_nb_exp], Fin[_nb_ch_od], _T_mat_b],
    w_re: Arr[Fin[_nb_boxes], Fin[_nb_exp], Fin[tile_k], _T_out_b],  # noqa: F821
    w_im: Arr[Fin[_nb_boxes], Fin[_nb_exp], Fin[tile_k], _T_out_b],  # noqa: F821
    *,
    tile_k: Const[int] = 8,
):
    """Remainder-box RHS-tiled parity-packed azimuthal T2E."""
    for b in w_re.dom:
        for j in ring_mode_idx.dom:
            for r in ring_mode_idx.dom[j]:
                mu = ring_mode_idx[j, r]
                acc_re = scratch(Fin[tile_k], dtype=_T_out_b)
                acc_im = scratch(Fin[tile_k], dtype=_T_out_b)
                for ki0 in acc_re.dom:
                    acc_re[ki0] = 0.0
                    acc_im[ki0] = 0.0
                for ce in even_ch_idx.dom:
                    ae = let(az_ev_t[mu, ce])
                    ec = even_ch_idx[ce]
                    for ki in acc_re.dom:
                        acc_re[ki] += ae * c_flat[b, j, ec, ki]
                for co in odd_ch_idx.dom:
                    ao = let(az_od_t[mu, co])
                    oc = odd_ch_idx[co]
                    for ki2 in acc_im.dom:
                        acc_im[ki2] += ao * c_flat[b, j, oc, ki2]
                for ki_o in acc_re.dom:
                    w_re[b, mu, ki_o] = acc_re[ki_o]
                    w_im[b, mu, ki_o] = acc_im[ki_o]


@kernel
def taylor_batch_e2e_precomp_csr_tiled_cpu_kernel(
    n_gmu: Nat,
    w_re: Arr[Fin[_nb_src], Fin[_nb_exp], Fin[tile_k], _T_val_b],  # noqa: F821
    w_im: Arr[Fin[_nb_src], Fin[_nb_exp], Fin[tile_k], _T_val_b],  # noqa: F821
    phi_re: Arr[Fin[_nb_cids], Fin[_nb_exp], _T_mat_b],
    phi_im: Arr[Fin[_nb_cids], Fin[_nb_exp], _T_mat_b],
    pair_sbox: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_src]],
    pair_cid: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_cids]],
    v_re: Arr[Fin[_nb_tgt], Fin[_nb_exp], Fin[tile_k], _T_out_b],  # noqa: F821
    v_im: Arr[Fin[_nb_tgt], Fin[_nb_exp], Fin[tile_k], _T_out_b],  # noqa: F821
    *,
    tile_mu: Const[int] = 8,
    tile_k: Const[int] = 8,
):
    """Mode-and-RHS register-tiled E2E reusing shifts & CSR across ``tile_k``."""
    for t in v_re.dom:
        for gmu in Fin[n_gmu]:
            if gmu * tile_mu + tile_mu <= _nb_exp:
                ar = scratch((tile_mu, tile_k), dtype=_T_out_b)
                ai = scratch((tile_mu, tile_k), dtype=_T_out_b)
                for lm0 in ar.dom:
                    for ki0 in ar.dom[lm0]:
                        ar[lm0, ki0] = 0.0
                        ai[lm0, ki0] = 0.0
                for j in pair_sbox.dom[t]:
                    s = pair_sbox[t, j]
                    c = pair_cid[t, j]
                    for lm in ar.dom:
                        pr = let(phi_re[c, gmu * tile_mu + lm])
                        pi = let(phi_im[c, gmu * tile_mu + lm])
                        for ki in ar.dom[lm]:
                            wr = w_re[s, gmu * tile_mu + lm, ki]
                            wi = w_im[s, gmu * tile_mu + lm, ki]
                            ar[lm, ki] += pr * wr - pi * wi
                            ai[lm, ki] += pr * wi + pi * wr
                for lm_o in ar.dom:
                    for ki_o in ar.dom[lm_o]:
                        v_re[t, gmu * tile_mu + lm_o, ki_o] = ar[lm_o, ki_o]
                        v_im[t, gmu * tile_mu + lm_o, ki_o] = ai[lm_o, ki_o]


@kernel
def taylor_batch_e2e_precomp_csr_tail_tiled_cpu_kernel(
    n_rem: Nat,
    mu_offset: Nat,
    w_re: Arr[Fin[_nb_src], Fin[_nb_exp], Fin[tile_k], _T_val_b],  # noqa: F821
    w_im: Arr[Fin[_nb_src], Fin[_nb_exp], Fin[tile_k], _T_val_b],  # noqa: F821
    phi_re: Arr[Fin[_nb_cids], Fin[_nb_exp], _T_mat_b],
    phi_im: Arr[Fin[_nb_cids], Fin[_nb_exp], _T_mat_b],
    pair_sbox: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_src]],
    pair_cid: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_cids]],
    v_re: Arr[Fin[_nb_tgt], Fin[_nb_exp], Fin[tile_k], _T_out_b],  # noqa: F821
    v_im: Arr[Fin[_nb_tgt], Fin[_nb_exp], Fin[tile_k], _T_out_b],  # noqa: F821
    *,
    tile_k: Const[int] = 8,
):
    """Remainder-mode RHS-tiled E2E across ``tile_k`` RHSs."""
    for t in v_re.dom:
        for rm in Fin[n_rem]:
            if mu_offset >= 0 and mu_offset + rm < _nb_exp:
                ar = scratch(Fin[tile_k], dtype=_T_out_b)
                ai = scratch(Fin[tile_k], dtype=_T_out_b)
                for ki0 in ar.dom:
                    ar[ki0] = 0.0
                    ai[ki0] = 0.0
                for j in pair_sbox.dom[t]:
                    s = pair_sbox[t, j]
                    c = pair_cid[t, j]
                    pr = let(phi_re[c, mu_offset + rm])
                    pi = let(phi_im[c, mu_offset + rm])
                    for ki in ar.dom:
                        wr = w_re[s, mu_offset + rm, ki]
                        wi = w_im[s, mu_offset + rm, ki]
                        ar[ki] += pr * wr - pi * wi
                        ai[ki] += pr * wi + pi * wr
                for ki_o in ar.dom:
                    v_re[t, mu_offset + rm, ki_o] = ar[ki_o]
                    v_im[t, mu_offset + rm, ki_o] = ai[ki_o]


@kernel
def taylor_batch_e2e_precomp_fp16_csr_tiled_cpu_kernel(
    n_gmu: Nat,
    w_re_bits: Arr[Fin[_nb_src], Fin[_nb_exp], Fin[tile_k], np.uint16],  # noqa: F821
    w_im_bits: Arr[Fin[_nb_src], Fin[_nb_exp], Fin[tile_k], np.uint16],  # noqa: F821
    w_re_scales: Arr[Fin[_nb_src], Fin[tile_k], np.float32],  # noqa: F821
    w_im_scales: Arr[Fin[_nb_src], Fin[tile_k], np.float32],  # noqa: F821
    phi_re: Arr[Fin[_nb_cids], Fin[_nb_exp], np.float32],
    phi_im: Arr[Fin[_nb_cids], Fin[_nb_exp], np.float32],
    pair_sbox: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_src]],
    pair_cid: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_cids]],
    v_re: Arr[Fin[_nb_tgt], Fin[_nb_exp], Fin[tile_k], np.float32],  # noqa: F821
    v_im: Arr[Fin[_nb_tgt], Fin[_nb_exp], Fin[tile_k], np.float32],  # noqa: F821
    *,
    tile_mu: Const[int] = 8,
    tile_k: Const[int] = 16,
):
    """Mode-and-RHS register-tiled FP16-storage E2E."""
    for t in v_re.dom:
        for gmu in Fin[n_gmu]:
            if gmu * tile_mu + tile_mu <= _nb_exp:
                ar = scratch((tile_mu, tile_k), dtype=np.float32)
                ai = scratch((tile_mu, tile_k), dtype=np.float32)
                for lm0 in ar.dom:
                    for ki0 in ar.dom[lm0]:
                        ar[lm0, ki0] = np.float32(0.0)
                        ai[lm0, ki0] = np.float32(0.0)
                for j in pair_sbox.dom[t]:
                    s = pair_sbox[t, j]
                    c = pair_cid[t, j]
                    for lm in ar.dom:
                        pr = let(phi_re[c, gmu * tile_mu + lm])
                        pi = let(phi_im[c, gmu * tile_mu + lm])
                        for ki in ar.dom[lm]:
                            wr = _unpack_fp16_expr(
                                w_re_bits[s, gmu * tile_mu + lm, ki],
                                w_re_scales[s, ki],
                            )
                            wi = _unpack_fp16_expr(
                                w_im_bits[s, gmu * tile_mu + lm, ki],
                                w_im_scales[s, ki],
                            )
                            ar[lm, ki] += pr * wr - pi * wi
                            ai[lm, ki] += pr * wi + pi * wr
                for lm_o in ar.dom:
                    for ki_o in ar.dom[lm_o]:
                        v_re[t, gmu * tile_mu + lm_o, ki_o] = ar[lm_o, ki_o]
                        v_im[t, gmu * tile_mu + lm_o, ki_o] = ai[lm_o, ki_o]


@kernel
def taylor_batch_e2e_precomp_fp16_csr_tail_tiled_cpu_kernel(
    n_rem: Nat,
    mu_offset: Nat,
    w_re_bits: Arr[Fin[_nb_src], Fin[_nb_exp], Fin[tile_k], np.uint16],  # noqa: F821
    w_im_bits: Arr[Fin[_nb_src], Fin[_nb_exp], Fin[tile_k], np.uint16],  # noqa: F821
    w_re_scales: Arr[Fin[_nb_src], Fin[tile_k], np.float32],  # noqa: F821
    w_im_scales: Arr[Fin[_nb_src], Fin[tile_k], np.float32],  # noqa: F821
    phi_re: Arr[Fin[_nb_cids], Fin[_nb_exp], np.float32],
    phi_im: Arr[Fin[_nb_cids], Fin[_nb_exp], np.float32],
    pair_sbox: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_src]],
    pair_cid: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_cids]],
    v_re: Arr[Fin[_nb_tgt], Fin[_nb_exp], Fin[tile_k], np.float32],  # noqa: F821
    v_im: Arr[Fin[_nb_tgt], Fin[_nb_exp], Fin[tile_k], np.float32],  # noqa: F821
    *,
    tile_k: Const[int] = 16,
):
    """Remainder-mode RHS-tiled FP16-storage E2E."""
    for t in v_re.dom:
        for rm in Fin[n_rem]:
            if mu_offset >= 0 and mu_offset + rm < _nb_exp:
                ar = scratch(Fin[tile_k], dtype=np.float32)
                ai = scratch(Fin[tile_k], dtype=np.float32)
                for ki0 in ar.dom:
                    ar[ki0] = np.float32(0.0)
                    ai[ki0] = np.float32(0.0)
                for j in pair_sbox.dom[t]:
                    s = pair_sbox[t, j]
                    c = pair_cid[t, j]
                    pr = let(phi_re[c, mu_offset + rm])
                    pi = let(phi_im[c, mu_offset + rm])
                    for ki in ar.dom:
                        wr = _unpack_fp16_expr(
                            w_re_bits[s, mu_offset + rm, ki],
                            w_re_scales[s, ki],
                        )
                        wi = _unpack_fp16_expr(
                            w_im_bits[s, mu_offset + rm, ki],
                            w_im_scales[s, ki],
                        )
                        ar[ki] += pr * wr - pi * wi
                        ai[ki] += pr * wi + pi * wr
                for ki_o in ar.dom:
                    v_re[t, mu_offset + rm, ki_o] = ar[ki_o]
                    v_im[t, mu_offset + rm, ki_o] = ai[ki_o]


@kernel
def taylor_batch_e2e_merge_tiled_cpu_kernel(
    w_re: Arr[Fin[_nb_src], Fin[_nb_exp], Fin[tile_k], _T_val_b],  # noqa: F821
    w_im: Arr[Fin[_nb_src], Fin[_nb_exp], Fin[tile_k], _T_val_b],  # noqa: F821
    slab_children: Arr[Fin[_nb_slabs], Fin[_nb_merge_k], Fin[_nb_src]],
    slab_valid: Arr[Fin[_nb_slabs], Fin[_nb_merge_k], _T_mat_b],
    sh_re: Arr[Fin[_nb_merge_k], Fin[_nb_exp], _T_mat_b],
    sh_im: Arr[Fin[_nb_merge_k], Fin[_nb_exp], _T_mat_b],
    u_re: Arr[Fin[_nb_slabs], Fin[_nb_exp], Fin[tile_k], _T_out_b],  # noqa: F821
    u_im: Arr[Fin[_nb_slabs], Fin[_nb_exp], Fin[tile_k], _T_out_b],  # noqa: F821
    *,
    tile_k: Const[int] = 8,
):
    """Register-accumulated CGR99 parent-slab merge across ``tile_k`` RHSs."""
    for sl in u_re.dom:
        for mu in u_re.dom[sl]:
            ar = scratch(Fin[tile_k], dtype=_T_out_b)
            ai = scratch(Fin[tile_k], dtype=_T_out_b)
            for ki0 in ar.dom:
                ar[ki0] = 0.0
                ai[ki0] = 0.0
            for c in slab_children.dom[sl]:
                sc = slab_children[sl, c]
                val = let(slab_valid[sl, c])
                pr = let(val * sh_re[c, mu])
                pi = let(val * sh_im[c, mu])
                for ki in ar.dom:
                    wr = w_re[sc, mu, ki]
                    wi = w_im[sc, mu, ki]
                    ar[ki] += pr * wr - pi * wi
                    ai[ki] += pr * wi + pi * wr
            for ki_o in ar.dom:
                u_re[sl, mu, ki_o] = ar[ki_o]
                u_im[sl, mu, ki_o] = ai[ki_o]


@kernel
def taylor_batch_e2e_split_z_tiled_cpu_kernel(
    q_re: Arr[Fin[_nb_slabs], Fin[_nb_exp], Fin[tile_k], _T_val_b],  # noqa: F821
    q_im: Arr[Fin[_nb_slabs], Fin[_nb_exp], Fin[tile_k], _T_val_b],  # noqa: F821
    tgt_slab0: Arr[Fin[_nb_tgt], Fin[_nb_slabs]],
    tgt_slab1: Arr[Fin[_nb_tgt], Fin[_nb_slabs]],
    tgt_has1: Arr[Fin[_nb_tgt], _T_mat_b],
    tgt_use_decay0: Arr[Fin[_nb_tgt], np.int32],
    tgt_xy_id: Arr[Fin[_nb_tgt], Fin[4]],
    decay_one: Arr[Fin[_nb_exp], _T_mat_b],
    xy_re: Arr[Fin[4], Fin[_nb_exp], _T_mat_b],
    xy_im: Arr[Fin[4], Fin[_nb_exp], _T_mat_b],
    v_re: Arr[Fin[_nb_tgt], Fin[_nb_exp], Fin[tile_k], _T_out_b],  # noqa: F821
    v_im: Arr[Fin[_nb_tgt], Fin[_nb_exp], Fin[tile_k], _T_out_b],  # noqa: F821
    *,
    tile_k: Const[int] = 8,
):
    """Compile-time SIMD-width CGR99 ``±z`` slab split."""
    for t in v_re.dom:
        s0 = tgt_slab0[t]
        s1 = tgt_slab1[t]
        h1 = let(tgt_has1[t])
        use_d0 = tgt_use_decay0[t] != 0
        xy = tgt_xy_id[t]
        for mu in v_re.dom[t]:
            d0 = let(where(use_d0, decay_one[mu], 1.0))
            pr = let(xy_re[xy, mu])
            pi = let(xy_im[xy, mu])
            for ki in v_re.dom[t, mu]:
                ar = d0 * q_re[s0, mu, ki] + h1 * q_re[s1, mu, ki]
                ai = d0 * q_im[s0, mu, ki] + h1 * q_im[s1, mu, ki]
                v_re[t, mu, ki] = pr * ar - pi * ai
                v_im[t, mu, ki] = pr * ai + pi * ar


@kernel
def taylor_batch_e2e_split_y_tiled_cpu_kernel(
    q_re: Arr[Fin[_nb_slabs], Fin[_nb_exp], Fin[tile_k], _T_val_b],  # noqa: F821
    q_im: Arr[Fin[_nb_slabs], Fin[_nb_exp], Fin[tile_k], _T_val_b],  # noqa: F821
    tgt_slab: Arr[Fin[_nb_tgt], Fin[_nb_slabs]],
    tgt_x_id: Arr[Fin[_nb_tgt], Fin[2]],
    x_re: Arr[Fin[2], Fin[_nb_exp], _T_mat_b],
    x_im: Arr[Fin[2], Fin[_nb_exp], _T_mat_b],
    v_re: Arr[Fin[_nb_tgt], Fin[_nb_exp], Fin[tile_k], _T_out_b],  # noqa: F821
    v_im: Arr[Fin[_nb_tgt], Fin[_nb_exp], Fin[tile_k], _T_out_b],  # noqa: F821
    *,
    tile_k: Const[int] = 8,
):
    """Compile-time SIMD-width CGR99 ``±y`` slab split."""
    for t in v_re.dom:
        sl = tgt_slab[t]
        xi = tgt_x_id[t]
        for mu in v_re.dom[t]:
            pr = let(x_re[xi, mu])
            pi = let(x_im[xi, mu])
            for ki in v_re.dom[t, mu]:
                ar = q_re[sl, mu, ki]
                ai = q_im[sl, mu, ki]
                v_re[t, mu, ki] = pr * ar - pi * ai
                v_im[t, mu, ki] = pr * ai + pi * ar


@kernel
def taylor_batch_e2t_azimuthal_tiled_cpu_kernel(
    v_re: Arr[Fin[_nb_boxes], Fin[_nb_exp], Fin[tile_k], _T_val_b],  # noqa: F821
    v_im: Arr[Fin[_nb_boxes], Fin[_nb_exp], Fin[tile_k], _T_val_b],  # noqa: F821
    ring_mode_idx: Arr[Fin[_nb_lam], _bring_modes, Fin[_nb_exp]],
    even_m_idx: Arr[Fin[_nb_m_ev], Fin[_nb_m]],
    odd_m_idx: Arr[Fin[_nb_m_od], Fin[_nb_m]],
    az_c_ev_t: Arr[Fin[_nb_exp], Fin[_nb_m_ev], _T_mat_b],
    az_s_ev_t: Arr[Fin[_nb_exp], Fin[_nb_m_ev], _T_mat_b],
    az_c_od_t: Arr[Fin[_nb_exp], Fin[_nb_m_od], _T_mat_b],
    az_s_od_t: Arr[Fin[_nb_exp], Fin[_nb_m_od], _T_mat_b],
    d_out: Arr[
        Fin[_nb_boxes], Fin[2], Fin[_nb_lam], Fin[_nb_m], Fin[tile_k], _T_out_b  # noqa: F821
    ],
    *,
    tile_k: Const[int] = 8,
    max_m: Const[int] = 32,
):
    """L1-accumulated parity-packed adjoint azimuthal E2T across ``tile_k`` RHSs."""
    for b in d_out.dom:
        for j in ring_mode_idx.dom:
            if _nb_m_ev <= max_m and _nb_m_od <= max_m:
                dc_ev = scratch((max_m, tile_k), dtype=_T_out_b)
                ds_ev = scratch((max_m, tile_k), dtype=_T_out_b)
                dc_od = scratch((max_m, tile_k), dtype=_T_out_b)
                ds_od = scratch((max_m, tile_k), dtype=_T_out_b)
                for me0 in even_m_idx.dom:
                    for ki0 in dc_ev.dom[me0]:
                        dc_ev[me0, ki0] = 0.0
                        ds_ev[me0, ki0] = 0.0
                for mo0 in odd_m_idx.dom:
                    for ki1 in dc_od.dom[mo0]:
                        dc_od[mo0, ki1] = 0.0
                        ds_od[mo0, ki1] = 0.0
                for r in ring_mode_idx.dom[j]:
                    mu = ring_mode_idx[j, r]
                    for me in even_m_idx.dom:
                        ac = let(az_c_ev_t[mu, me])
                        as_ = let(az_s_ev_t[mu, me])
                        for ki in dc_ev.dom[me]:
                            vr = v_re[b, mu, ki]
                            dc_ev[me, ki] += ac * vr
                            ds_ev[me, ki] += as_ * vr
                    for mo in odd_m_idx.dom:
                        aco = let(az_c_od_t[mu, mo])
                        aso = let(az_s_od_t[mu, mo])
                        for ki2 in dc_od.dom[mo]:
                            vi = v_im[b, mu, ki2]
                            dc_od[mo, ki2] += aco * vi
                            ds_od[mo, ki2] += aso * vi
                for me_o in even_m_idx.dom:
                    m_e = even_m_idx[me_o]
                    for ki_e in dc_ev.dom[me_o]:
                        d_out[b, 0, j, m_e, ki_e] = dc_ev[me_o, ki_e]
                        d_out[b, 1, j, m_e, ki_e] = ds_ev[me_o, ki_e]
                for mo_o in odd_m_idx.dom:
                    m_o = odd_m_idx[mo_o]
                    for ki_o in dc_od.dom[mo_o]:
                        d_out[b, 0, j, m_o, ki_o] = dc_od[mo_o, ki_o]
                        d_out[b, 1, j, m_o, ki_o] = ds_od[mo_o, ki_o]


@kernel
def taylor_batch_e2t_radial_cone_tiled_cpu_kernel(
    d_cone: Arr[
        Fin[_nb_boxes], Fin[2], Fin[_nb_lam], Fin[_nb_m], Fin[tile_k], _T_val_b  # noqa: F821
    ],
    e2t_w0: Arr[Fin[_nb_rad], Fin[_nb_lam], Fin[_nb_m], _T_mat_b],
    e2t_w1: Arr[Fin[_nb_rad], Fin[_nb_lam], Fin[_nb_m], _T_mat_b],
    w1_sgn: _T_mat_b,
    f_loc: Arr[
        Fin[_nb_boxes],
        Fin[2],
        Fin[_nb_rad],
        Fin[2],
        Fin[_nb_m],
        Fin[tile_k],  # noqa: F821
        _T_out_b,
    ],
    *,
    tile_k: Const[int] = 8,
):
    """Register-accumulated single-cone radial E2T across ``tile_k`` RHSs."""
    for b in f_loc.dom:
        for r in e2t_w0.dom:
            for mi in f_loc.dom[b, 0, r, 0]:
                a00 = scratch(Fin[tile_k], dtype=_T_out_b)
                a10 = scratch(Fin[tile_k], dtype=_T_out_b)
                a01 = scratch(Fin[tile_k], dtype=_T_out_b)
                a11 = scratch(Fin[tile_k], dtype=_T_out_b)
                for ki0 in a00.dom:
                    a00[ki0] = 0.0
                    a10[ki0] = 0.0
                    a01[ki0] = 0.0
                    a11[ki0] = 0.0
                for j in e2t_w0.dom[r]:
                    w0 = let(e2t_w0[r, j, mi])
                    w1 = let(w1_sgn * e2t_w1[r, j, mi])
                    for ki in a00.dom:
                        dc = d_cone[b, 0, j, mi, ki]
                        ds = d_cone[b, 1, j, mi, ki]
                        a00[ki] += w0 * dc
                        a10[ki] += w1 * dc
                        a01[ki] += w0 * ds
                        a11[ki] += w1 * ds
                for ki_o in a00.dom:
                    f_loc[b, 0, r, 0, mi, ki_o] = a00[ki_o]
                    f_loc[b, 1, r, 0, mi, ki_o] = a10[ki_o]
                    f_loc[b, 0, r, 1, mi, ki_o] = a01[ki_o]
                    f_loc[b, 1, r, 1, mi, ki_o] = a11[ki_o]


@kernel
def taylor_batch_dense_matvec_tiled_cpu_kernel(
    inp: Arr[Fin[_nb_boxes], Fin[_nb_in], Fin[tile_k], _T_val_b],  # noqa: F821
    mat: Arr[Fin[_nb_out_d], Fin[_nb_in], _T_mat_b],
    scale: _T_mat_b,
    out: Arr[Fin[_nb_boxes], Fin[_nb_out_d], Fin[tile_k], _T_out_b],  # noqa: F821
    *,
    tile_k: Const[int] = 8,
    accumulate: Const[bool] = False,
):
    """Register-accumulated batched dense projection / lift matmul."""
    for b in out.dom:
        for r in out.dom[b]:
            acc = scratch(Fin[tile_k], dtype=_T_out_b)
            for ki0 in acc.dom:
                acc[ki0] = 0.0
            for c in mat.dom[r]:
                mv = let(scale * mat[r, c])
                for ki in acc.dom:
                    acc[ki] += mv * inp[b, c, ki]
            for ki_o in acc.dom:
                if accumulate:
                    out[b, r, ki_o] += acc[ki_o]
                else:
                    out[b, r, ki_o] = acc[ki_o]


@kernel
def taylor_batch_svd_m2l_csr_tiled_cpu_kernel(
    w_src: Arr[Fin[_nb_src], Fin[_nb_rank], Fin[tile_k], _T_val_b],  # noqa: F821
    c_quad: Arr[Fin[_nb_quad], Fin[_nb_rank], Fin[_nb_rank], _T_mat_b],
    u_sgn_lut: Arr[Fin[4], Fin[_nb_rank], _T_mat_b],
    v_sgn_lut: Arr[Fin[4], Fin[_nb_rank], _T_mat_b],
    cid_qid: Arr[Fin[_nb_cids], Fin[_nb_quad]],
    cid_fxy: Arr[Fin[_nb_cids], Fin[4]],
    pair_sbox: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_src]],
    pair_cid: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_cids]],
    v_out: Arr[Fin[_nb_tgt], Fin[_nb_rank], Fin[tile_k], _T_out_b],  # noqa: F821
    *,
    tile_k: Const[int] = 8,
):
    """Register-accumulated batched 32-quadrant real SVD M2L."""
    for t in v_out.dom:
        for ro in v_out.dom[t]:
            acc = scratch(Fin[tile_k], dtype=_T_out_b)
            for ki0 in acc.dom:
                acc[ki0] = 0.0
            for j in pair_sbox.dom[t]:
                s = pair_sbox[t, j]
                c = pair_cid[t, j]
                q = cid_qid[c]
                fxy = cid_fxy[c]
                us = let(u_sgn_lut[fxy, ro])
                for ri in c_quad.dom[q, ro]:
                    coeff = let((us * v_sgn_lut[fxy, ri]) * c_quad[q, ro, ri])
                    for ki in acc.dom:
                        acc[ki] += coeff * w_src[s, ri, ki]
            for ki_o in acc.dom:
                v_out[t, ro, ki_o] = acc[ki_o]


# ---------------------------------------------------------------------------
# 4. Compile-Time Register-Tiled AVX-512 Batched PDE-Conforming List-1 Kernels
# ---------------------------------------------------------------------------


@kernel
def taylor_batch_parity_matvec_tiled_cpu_kernel(
    x: Arr[Fin[_nb_src], Fin[_nb_in], Fin[tile_k], _T_val_b],  # noqa: F821
    mat_vals: Arr[Fin[_nb_out_d], _bprow, _T_mat_b],
    col_idx: Arr[Fin[_nb_out_d], _bprow, Fin[_nb_in]],
    src_idx: Arr[Fin[_nb_boxes], Fin[_nb_src]],
    dst_idx: Arr[Fin[_nb_boxes], Distinct[Fin[_nb_out]]],
    out: Arr[Fin[_nb_out], Fin[_nb_out_d], Fin[tile_k], _T_out_b],  # noqa: F821
    *,
    tile_k: Const[int] = 8,
    accumulate: Const[bool] = False,
):
    """Register-accumulated batched parity-sparse matvec across ``tile_k`` RHSs."""
    for b in src_idx.dom:
        sb = src_idx[b]
        db = dst_idx[b]
        for r in mat_vals.dom:
            acc = scratch(Fin[tile_k], dtype=_T_out_b)
            for ki0 in acc.dom:
                acc[ki0] = 0.0
            for p in mat_vals.dom[r]:
                mv = let(mat_vals[r, p])
                col = col_idx[r, p]
                for ki in acc.dom:
                    acc[ki] += mv * x[sb, col, ki]
            for ki_o in acc.dom:
                if accumulate:
                    out[db, r, ki_o] += acc[ki_o]
                else:
                    out[db, r, ki_o] = acc[ki_o]


@kernel
def taylor_batch_parity_matvec_bscale_tiled_cpu_kernel(
    x: Arr[Fin[_nb_src], Fin[_nb_in], Fin[tile_k], _T_val_b],  # noqa: F821
    mat_vals: Arr[Fin[_nb_out_d], _bprow, _T_mat_b],
    col_idx: Arr[Fin[_nb_out_d], _bprow, Fin[_nb_in]],
    src_idx: Arr[Fin[_nb_boxes], Fin[_nb_src]],
    dst_idx: Arr[Fin[_nb_boxes], Distinct[Fin[_nb_out]]],
    box_scale: Arr[Fin[_nb_boxes], _T_mat_b],
    out: Arr[Fin[_nb_out], Fin[_nb_out_d], Fin[tile_k], _T_out_b],  # noqa: F821
    *,
    tile_k: Const[int] = 8,
):
    """Register-accumulated box-scaled batched parity-sparse matvec."""
    for b in src_idx.dom:
        sb = src_idx[b]
        db = dst_idx[b]
        sc = let(box_scale[b])
        for r in mat_vals.dom:
            acc = scratch(Fin[tile_k], dtype=_T_out_b)
            for ki0 in acc.dom:
                acc[ki0] = 0.0
            for p in mat_vals.dom[r]:
                mv = let(sc * mat_vals[r, p])
                col = col_idx[r, p]
                for ki in acc.dom:
                    acc[ki] += mv * x[sb, col, ki]
            for ki_o in acc.dom:
                out[db, r, ki_o] = acc[ki_o]


@kernel
def taylor_batch_octant_butterfly_tiled_cpu_kernel(
    y_oct: Arr[Fin[_nb_boxes], Fin[_nb_par], Fin[_nb_oct], Fin[tile_k], _T_val_b],  # noqa: F821
    node_oct_idx: Arr[Fin[_nb_q], Fin[_nb_oct]],
    node_par_signs: Arr[Fin[_nb_q], Fin[_nb_par], _T_mat_b],
    tgt_gidx: Arr[Fin[_nb_boxes], Fin[_nb_q], Distinct[Fin[_nb_pts]]],
    pot: Arr[Fin[_nb_pts], Fin[tile_k], _T_out_b],  # noqa: F821
    *,
    tile_k: Const[int] = 8,
    accumulate: Const[bool] = False,
):
    """Register-accumulated batched octant butterfly decode & scatter."""
    for b in y_oct.dom:
        for q in node_oct_idx.dom:
            gi = tgt_gidx[b, q]
            oi = node_oct_idx[q]
            acc = scratch(Fin[tile_k], dtype=_T_out_b)
            for ki0 in acc.dom:
                acc[ki0] = 0.0
            for p in node_par_signs.dom[q]:
                sg = let(node_par_signs[q, p])
                for ki in acc.dom:
                    acc[ki] += sg * y_oct[b, p, oi, ki]
            for ki_o in acc.dom:
                if accumulate:
                    pot[gi, ki_o] += acc[ki_o]
                else:
                    pot[gi, ki_o] = acc[ki_o]


@kernel
def taylor_batch_orbit_pack_tiled_cpu_kernel(
    src_l2: Arr[Fin[_nb_src], Fin[_nb_in], Fin[tile_k], _T_val_b],  # noqa: F821
    src_perm: Arr[Fin[_nb_in], Fin[_nb_in]],
    src_sgn: Arr[Fin[_nb_in], _T_mat_b],
    sbox_idx: Arr[Fin[_nb_pairs], Fin[_nb_src]],
    scale: Arr[Fin[_nb_pairs], _T_mat_b],
    x_packed: Arr[Fin[_nb_pairs], Fin[_nb_in], Fin[tile_k], _T_out_b],  # noqa: F821
    *,
    tile_k: Const[int] = 8,
):
    """Compile-time SIMD-width orbit source pack."""
    for p in x_packed.dom:
        sc = let(scale[p])
        sb = sbox_idx[p]
        for m in x_packed.dom[p]:
            sg = let(sc * src_sgn[m])
            pm = src_perm[m]
            for ki in x_packed.dom[p, m]:
                x_packed[p, m, ki] = sg * src_l2[sb, pm, ki]


@kernel
def taylor_batch_orbit_apply_tiled_cpu_kernel(
    n_gh: Nat,
    x_packed: Arr[Fin[_nb_g], Fin[tile_p], Fin[_nb_in], Fin[tile_k], _T_val_b],  # noqa: F821
    t_orb: Arr[Fin[_nb_in], Fin[_nb_out_d], _T_mat_b],
    tgt_sgn: Arr[Fin[_nb_out_d], _T_mat_b],
    tbox_idx: Arr[Fin[_nb_g], Fin[tile_p], Distinct[Fin[_nb_tgt]]],  # noqa: F821
    u_h: Arr[Fin[_nb_tgt], Fin[_nb_out_d], Fin[tile_k], _T_out_b],  # noqa: F821
    *,
    tile_p: Const[int] = 3,
    tile_h: Const[int] = 6,
    tile_k: Const[int] = 8,
):
    """Register-tiled AVX-512 orbit/SVD GEMM + sign-scaled target scatter."""
    for g in tbox_idx.dom:
        for gh in Fin[n_gh]:
            if gh * tile_h + tile_h <= _nb_out_d:
                acc = scratch((tile_p, tile_h, tile_k), dtype=_T_out_b)
                for pi0 in acc.dom:
                    for lh0 in acc.dom[pi0]:
                        for ki0 in acc.dom[pi0, lh0]:
                            acc[pi0, lh0, ki0] = 0.0
                for m in t_orb.dom:
                    for pi in acc.dom:
                        for lh in acc.dom[pi]:
                            tv = let(t_orb[m, gh * tile_h + lh])
                            for ki in acc.dom[pi, lh]:
                                acc[pi, lh, ki] += tv * x_packed[g, pi, m, ki]
                for pi_o in acc.dom:
                    tb = tbox_idx[g, pi_o]
                    for lh_o in acc.dom[pi_o]:
                        ts = let(tgt_sgn[gh * tile_h + lh_o])
                        for ki_o in acc.dom[pi_o, lh_o]:
                            u_h[tb, gh * tile_h + lh_o, ki_o] += (
                                ts * acc[pi_o, lh_o, ki_o]
                            )


@kernel
def taylor_batch_orbit_apply_tail_tiled_cpu_kernel(
    n_h: Nat,
    h_offset: Nat,
    x_packed: Arr[Fin[_nb_pairs], Fin[_nb_in], Fin[tile_k], _T_val_b],  # noqa: F821
    t_orb: Arr[Fin[_nb_in], Fin[_nb_out_d], _T_mat_b],
    tgt_sgn: Arr[Fin[_nb_out_d], _T_mat_b],
    tbox_idx: Arr[Fin[_nb_pairs], Distinct[Fin[_nb_tgt]]],
    u_h: Arr[Fin[_nb_tgt], Fin[_nb_out_d], Fin[tile_k], _T_out_b],  # noqa: F821
    *,
    tile_k: Const[int] = 8,
):
    """Remainder-row/column register-accumulated orbit/SVD GEMM + scatter."""
    for p in tbox_idx.dom:
        tb = tbox_idx[p]
        for h in Fin[n_h]:
            if h_offset >= 0 and h_offset + h < _nb_out_d:
                ts = let(tgt_sgn[h_offset + h])
                acc = scratch(Fin[tile_k], dtype=_T_out_b)
                for ki0 in acc.dom:
                    acc[ki0] = 0.0
                for m in t_orb.dom:
                    tv = let(t_orb[m, h_offset + h])
                    for ki in acc.dom:
                        acc[ki] += tv * x_packed[p, m, ki]
                for ki_o in acc.dom:
                    u_h[tb, h_offset + h, ki_o] += ts * acc[ki_o]


@kernel
def taylor_batch_svd_proj_tiled_cpu_kernel(
    n_gr: Nat,
    x_packed: Arr[Fin[_nb_g], Fin[tile_p], Fin[_nb_in], Fin[tile_k], _T_val_b],  # noqa: F821
    u_mat: Arr[Fin[_nb_in], Fin[_nb_rank], _T_mat_b],
    tmp: Arr[Fin[_nb_g], Fin[tile_p], Fin[_nb_rank], Fin[tile_k], _T_out_b],  # noqa: F821
    *,
    tile_p: Const[int] = 3,
    tile_r: Const[int] = 6,
    tile_k: Const[int] = 8,
):
    """Register-tiled AVX-512 SVD List-1 projection across ``tile_k`` RHSs."""
    for g in tmp.dom:
        for gr in Fin[n_gr]:
            if gr * tile_r + tile_r <= _nb_rank:
                acc = scratch((tile_p, tile_r, tile_k), dtype=_T_out_b)
                for pi0 in acc.dom:
                    for lr0 in acc.dom[pi0]:
                        for ki0 in acc.dom[pi0, lr0]:
                            acc[pi0, lr0, ki0] = 0.0
                for m in u_mat.dom:
                    for pi in acc.dom:
                        for lr in acc.dom[pi]:
                            uv = let(u_mat[m, gr * tile_r + lr])
                            for ki in acc.dom[pi, lr]:
                                acc[pi, lr, ki] += uv * x_packed[g, pi, m, ki]
                for pi_o in acc.dom:
                    for lr_o in acc.dom[pi_o]:
                        for ki_o in acc.dom[pi_o, lr_o]:
                            tmp[g, pi_o, gr * tile_r + lr_o, ki_o] = acc[
                                pi_o, lr_o, ki_o
                            ]


@kernel
def taylor_batch_svd_proj_tail_tiled_cpu_kernel(
    n_r: Nat,
    r_offset: Nat,
    x_packed: Arr[Fin[_nb_pairs], Fin[_nb_in], Fin[tile_k], _T_val_b],  # noqa: F821
    u_mat: Arr[Fin[_nb_in], Fin[_nb_rank], _T_mat_b],
    tmp: Arr[Fin[_nb_pairs], Fin[_nb_rank], Fin[tile_k], _T_out_b],  # noqa: F821
    *,
    tile_k: Const[int] = 8,
):
    """Remainder-row/column SVD List-1 projection across ``tile_k`` RHSs."""
    for p in tmp.dom:
        for r in Fin[n_r]:
            if r_offset >= 0 and r_offset + r < _nb_rank:
                acc = scratch(Fin[tile_k], dtype=_T_out_b)
                for ki0 in acc.dom:
                    acc[ki0] = 0.0
                for m in u_mat.dom:
                    uv = let(u_mat[m, r_offset + r])
                    for ki in acc.dom:
                        acc[ki] += uv * x_packed[p, m, ki]
                for ki_o in acc.dom:
                    tmp[p, r_offset + r, ki_o] = acc[ki_o]


@kernel
def taylor_batch_stream_step_tiled_cpu_kernel(
    n_gh: Nat,
    src_l2: Arr[Fin[_nb_src], Fin[_nb_in], Fin[tile_k], _T_val_b],  # noqa: F821
    t_case: Arr[Fin[_nb_in], Fin[_nb_out_d], _T_mat_b],
    sbox_idx: Arr[Fin[_nb_g], Fin[tile_p], Fin[_nb_src]],  # noqa: F821
    tbox_idx: Arr[Fin[_nb_g], Fin[tile_p], Distinct[Fin[_nb_tgt]]],  # noqa: F821
    scale: Arr[Fin[_nb_g], Fin[tile_p], _T_mat_b],  # noqa: F821
    u_h: Arr[Fin[_nb_tgt], Fin[_nb_out_d], Fin[tile_k], _T_out_b],  # noqa: F821
    *,
    tile_p: Const[int] = 3,
    tile_h: Const[int] = 6,
    tile_k: Const[int] = 8,
    accumulate: Const[bool] = True,
):
    """Register-tiled AVX-512 streamed List-1 case GEMM across ``tile_k`` RHSs."""
    for g in tbox_idx.dom:
        for gh in Fin[n_gh]:
            if gh * tile_h + tile_h <= _nb_out_d:
                acc = scratch((tile_p, tile_h, tile_k), dtype=_T_out_b)
                for pi0 in acc.dom:
                    for lh0 in acc.dom[pi0]:
                        for ki0 in acc.dom[pi0, lh0]:
                            acc[pi0, lh0, ki0] = 0.0
                for m in t_case.dom:
                    for pi in acc.dom:
                        sb = sbox_idx[g, pi]
                        for lh in acc.dom[pi]:
                            tv = let(t_case[m, gh * tile_h + lh])
                            for ki in acc.dom[pi, lh]:
                                acc[pi, lh, ki] += tv * src_l2[sb, m, ki]
                for pi_o in acc.dom:
                    tb = tbox_idx[g, pi_o]
                    sc = let(scale[g, pi_o])
                    for lh_o in acc.dom[pi_o]:
                        for ki_o in acc.dom[pi_o, lh_o]:
                            if accumulate:
                                u_h[tb, gh * tile_h + lh_o, ki_o] += (
                                    sc * acc[pi_o, lh_o, ki_o]
                                )
                            else:
                                u_h[tb, gh * tile_h + lh_o, ki_o] = (
                                    sc * acc[pi_o, lh_o, ki_o]
                                )


@kernel
def taylor_batch_stream_step_tail_tiled_cpu_kernel(
    n_h: Nat,
    h_offset: Nat,
    src_l2: Arr[Fin[_nb_src], Fin[_nb_in], Fin[tile_k], _T_val_b],  # noqa: F821
    t_case: Arr[Fin[_nb_in], Fin[_nb_out_d], _T_mat_b],
    sbox_idx: Arr[Fin[_nb_pairs], Fin[_nb_src]],
    tbox_idx: Arr[Fin[_nb_pairs], Distinct[Fin[_nb_tgt]]],
    scale: Arr[Fin[_nb_pairs], _T_mat_b],
    u_h: Arr[Fin[_nb_tgt], Fin[_nb_out_d], Fin[tile_k], _T_out_b],  # noqa: F821
    *,
    tile_k: Const[int] = 8,
    accumulate: Const[bool] = True,
):
    """Remainder-row/column streamed List-1 case GEMM across ``tile_k`` RHSs."""
    for p in tbox_idx.dom:
        sb = sbox_idx[p]
        tb = tbox_idx[p]
        sc = let(scale[p])
        for h in Fin[n_h]:
            if h_offset >= 0 and h_offset + h < _nb_out_d:
                acc = scratch(Fin[tile_k], dtype=_T_out_b)
                for ki0 in acc.dom:
                    acc[ki0] = 0.0
                for m in t_case.dom:
                    tv = let(t_case[m, h_offset + h])
                    for ki in acc.dom:
                        acc[ki] += tv * src_l2[sb, m, ki]
                for ki_o in acc.dom:
                    if accumulate:
                        u_h[tb, h_offset + h, ki_o] += sc * acc[ki_o]
                    else:
                        u_h[tb, h_offset + h, ki_o] = sc * acc[ki_o]


@kernel
def taylor_batch_compressed_list1_csr_tiled_cpu_kernel(
    n_gh: Nat,
    src_l2: Arr[Fin[_nb_src], Fin[_nb_in], Fin[tile_k], _T_val_b],  # noqa: F821
    t_cases: Arr[Fin[_nb_cases], Fin[_nb_in], Fin[_nb_out_d], _T_mat_b],
    pair_sbox: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_src]],
    pair_cid: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_cases]],
    pair_scale: Arr[Fin[_nb_tgt], _bpairs, _T_mat_b],
    u_h: Arr[Fin[_nb_tgt], Fin[_nb_out_d], Fin[tile_k], _T_out_b],  # noqa: F821
    *,
    tile_h: Const[int] = 8,
    tile_k: Const[int] = 8,
):
    """Register-tiled compressed List-1 CSR accumulating neighbors in registers."""
    for ti in u_h.dom:
        for gh in Fin[n_gh]:
            if gh * tile_h + tile_h <= _nb_out_d:
                acc = scratch((tile_h, tile_k), dtype=_T_out_b)
                for lh0 in acc.dom:
                    for ki0 in acc.dom[lh0]:
                        acc[lh0, ki0] = 0.0
                for p in pair_sbox.dom[ti]:
                    sb = pair_sbox[ti, p]
                    cid = pair_cid[ti, p]
                    sc = let(pair_scale[ti, p])
                    for m in src_l2.dom[sb]:
                        for lh in acc.dom:
                            tv = let(sc * t_cases[cid, m, gh * tile_h + lh])
                            for ki in acc.dom[lh]:
                                acc[lh, ki] += tv * src_l2[sb, m, ki]
                for lh_o in acc.dom:
                    for ki_o in acc.dom[lh_o]:
                        u_h[ti, gh * tile_h + lh_o, ki_o] = acc[lh_o, ki_o]


@kernel
def taylor_batch_compressed_list1_csr_tail_tiled_cpu_kernel(
    n_h: Nat,
    h_offset: Nat,
    src_l2: Arr[Fin[_nb_src], Fin[_nb_in], Fin[tile_k], _T_val_b],  # noqa: F821
    t_cases: Arr[Fin[_nb_cases], Fin[_nb_in], Fin[_nb_out_d], _T_mat_b],
    pair_sbox: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_src]],
    pair_cid: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_cases]],
    pair_scale: Arr[Fin[_nb_tgt], _bpairs, _T_mat_b],
    u_h: Arr[Fin[_nb_tgt], Fin[_nb_out_d], Fin[tile_k], _T_out_b],  # noqa: F821
    *,
    tile_k: Const[int] = 8,
):
    """Remainder-column register-accumulated compressed List-1 CSR."""
    for ti in u_h.dom:
        for h in Fin[n_h]:
            if h_offset >= 0 and h_offset + h < _nb_out_d:
                acc = scratch(Fin[tile_k], dtype=_T_out_b)
                for ki0 in acc.dom:
                    acc[ki0] = 0.0
                for p in pair_sbox.dom[ti]:
                    sb = pair_sbox[ti, p]
                    cid = pair_cid[ti, p]
                    sc = let(pair_scale[ti, p])
                    for m in src_l2.dom[sb]:
                        tv = let(sc * t_cases[cid, m, h_offset + h])
                        for ki in acc.dom:
                            acc[ki] += tv * src_l2[sb, m, ki]
                for ki_o in acc.dom:
                    u_h[ti, h_offset + h, ki_o] = acc[ki_o]


# ---------------------------------------------------------------------------
# 5. Generic Runtime-K Fallback Kernels (Exact for Arbitrary Remainder K < 4)
# ---------------------------------------------------------------------------


@kernel
def taylor_batch_p2m_cpu_kernel(
    src_weights: Arr[Fin[_nb_pts], Fin[_nb_rhs], _T_val_b],
    box_gidx: Arr[Fin[_nb_boxes], Fin[_nb_q], Fin[_nb_pts]],
    p2m_mat_t: Arr[Fin[_nb_modes], Fin[_nb_q], _T_mat_b],
    dst_idx: Arr[Fin[_nb_boxes], Distinct[Fin[_nb_out]]],
    mpole: Arr[Fin[_nb_out], Fin[_nb_modes], Fin[_nb_rhs], _T_out_b],
):
    """Batched AVX-512 P2M reusing ``p2m_mat`` and ``box_gidx`` across ``K`` RHSs."""
    for b in box_gidx.dom:
        db = dst_idx[b]
        for m in p2m_mat_t.dom:
            for k0 in mpole.dom[db, m]:
                mpole[db, m, k0] = 0.0
            for q in p2m_mat_t.dom[m]:
                pm = let(p2m_mat_t[m, q])
                gi = box_gidx[b, q]
                for k in mpole.dom[db, m]:
                    mpole[db, m, k] += pm * src_weights[gi, k]


@kernel
def taylor_batch_octant_wh_fwd_cpu_kernel(
    mpole_child: Arr[Fin[_nb_src], Fin[_nb_modes], Fin[_nb_rhs], _T_val_b],
    child_ids: Arr[Fin[_nb_parents], Fin[_nb_orth], Fin[_nb_src]],
    child_valid: Arr[Fin[_nb_parents], Fin[_nb_orth], _T_mat_b],
    wh_signs: Arr[Fin[_nb_orth], Fin[_nb_orth], _T_mat_b],
    wh_buf: Arr[
        Fin[_nb_parents], Fin[_nb_orth], Fin[_nb_modes], Fin[_nb_rhs], _T_out_b
    ],
):
    """Batched AVX-512 forward Walsh--Hadamard octant butterfly."""
    for p in wh_buf.dom:
        for ko in wh_buf.dom[p]:
            for mu in wh_buf.dom[p, ko]:
                for r0 in wh_buf.dom[p, ko, mu]:
                    wh_buf[p, ko, mu, r0] = 0.0
            for c in child_ids.dom[p]:
                sc = let(wh_signs[ko, c] * child_valid[p, c])
                cid = child_ids[p, c]
                for mu2 in wh_buf.dom[p, ko]:
                    for r in wh_buf.dom[p, ko, mu2]:
                        wh_buf[p, ko, mu2, r] += sc * mpole_child[cid, mu2, r]


@kernel
def taylor_batch_m2m_apply_wh_cpu_kernel(
    wh_buf: Arr[
        Fin[_nb_parents], Fin[_nb_orth], Fin[_nb_modes], Fin[_nb_rhs], _T_val_b
    ],
    t_m2m_t: Arr[Fin[_nb_modes], Fin[_nb_modes], _T_mat_b],
    par_xor_t: Arr[Fin[_nb_modes], Fin[_nb_modes], Fin[_nb_orth]],
    dst_parent: Arr[Fin[_nb_parents], Distinct[Fin[_nb_out]]],
    mpole_parent: Arr[Fin[_nb_out], Fin[_nb_modes], Fin[_nb_rhs], _T_out_b],
    *,
    accumulate: Const[bool] = True,
):
    """Batched AVX-512 canonical orthant Taylor M2M apply across ``K`` RHSs."""
    for p in wh_buf.dom:
        dp = dst_parent[p]
        for nu in t_m2m_t.dom:
            if not accumulate:
                for r0 in mpole_parent.dom[dp, nu]:
                    mpole_parent[dp, nu, r0] = 0.0
            for mu in t_m2m_t.dom[nu]:
                tv = let(t_m2m_t[nu, mu])
                px = par_xor_t[nu, mu]
                for r in mpole_parent.dom[dp, nu]:
                    mpole_parent[dp, nu, r] += tv * wh_buf[p, px, mu, r]


@kernel
def taylor_batch_l2l_apply_wh_cpu_kernel(
    loc_parent: Arr[Fin[_nb_src], Fin[_nb_modes], Fin[_nb_rhs], _T_val_b],
    src_parent: Arr[Fin[_nb_parents], Fin[_nb_src]],
    t_l2l_val: Arr[Fin[_nb_orth], Fin[_nb_k_l2l], Fin[_nb_modes], _T_mat_b],
    t_l2l_row: Arr[Fin[_nb_orth], Fin[_nb_k_l2l], Fin[_nb_modes], Fin[_nb_modes]],
    wh_loc: Arr[
        Fin[_nb_parents], Fin[_nb_orth], Fin[_nb_modes], Fin[_nb_rhs], _T_out_b
    ],
):
    """Batched AVX-512 L2L projection into packed Walsh--Hadamard sectors."""
    for p in wh_loc.dom:
        sp = src_parent[p]
        for ko in wh_loc.dom[p]:
            for mu0 in wh_loc.dom[p, ko]:
                for r0 in wh_loc.dom[p, ko, mu0]:
                    wh_loc[p, ko, mu0, r0] = 0.0
            for s in t_l2l_val.dom[ko]:
                for mu in wh_loc.dom[p, ko]:
                    tv = let(t_l2l_val[ko, s, mu])
                    rw = t_l2l_row[ko, s, mu]
                    for r in wh_loc.dom[p, ko, mu]:
                        wh_loc[p, ko, mu, r] += tv * loc_parent[sp, rw, r]


@kernel
def taylor_batch_octant_wh_bwd_cpu_kernel(
    wh_loc: Arr[
        Fin[_nb_parents], Fin[_nb_orth], Fin[_nb_modes], Fin[_nb_rhs], _T_val_b
    ],
    wh_signs: Arr[Fin[_nb_orth], Fin[_nb_orth], _T_mat_b],
    child_parent_idx: Arr[Fin[_nb_children], Fin[_nb_parents]],
    child_oct: Arr[Fin[_nb_children], Fin[_nb_orth]],
    child_dst: Arr[Fin[_nb_children], Distinct[Fin[_nb_out]]],
    loc_child: Arr[Fin[_nb_out], Fin[_nb_modes], Fin[_nb_rhs], _T_out_b],
):
    """Batched AVX-512 inverse Walsh--Hadamard butterfly for child locals."""
    for i in child_dst.dom:
        p = child_parent_idx[i]
        c = child_oct[i]
        cd = child_dst[i]
        for ko in wh_signs.dom:
            sg = let(wh_signs[ko, c])
            for mu in loc_child.dom[cd]:
                for r in loc_child.dom[cd, mu]:
                    loc_child[cd, mu, r] += sg * wh_loc[p, ko, mu, r]


@kernel
def taylor_batch_l2p_cpu_kernel(
    loc: Arr[Fin[_nb_src], Fin[_nb_modes], Fin[_nb_rhs], _T_val_b],
    src_idx: Arr[Fin[_nb_boxes], Fin[_nb_src]],
    l2p_mat_t: Arr[Fin[_nb_q], Fin[_nb_modes], _T_mat_b],
    box_gidx: Arr[Fin[_nb_boxes], Fin[_nb_q], Distinct[Fin[_nb_pts]]],
    pot: Arr[Fin[_nb_pts], Fin[_nb_rhs], _T_out_b],
    *,
    accumulate: Const[bool] = False,
):
    """Batched AVX-512 L2P reusing ``l2p_mat`` across ``K`` simultaneous RHSs."""
    for b in src_idx.dom:
        sb = src_idx[b]
        for q in l2p_mat_t.dom:
            gi = box_gidx[b, q]
            if not accumulate:
                for k0 in pot.dom[gi]:
                    pot[gi, k0] = 0.0
            for m in l2p_mat_t.dom[q]:
                lm = let(l2p_mat_t[q, m])
                for k in pot.dom[gi]:
                    pot[gi, k] += lm * loc[sb, m, k]


@kernel
def taylor_batch_sparse_apply_cpu_kernel(
    inp: Arr[Fin[_nb_boxes], Fin[_nb_in], Fin[_nb_rhs], _T_val_b],
    w_val_t: Arr[Fin[_nb_out_d], Fin[_nb_k_sp], _T_mat_b],
    w_col_t: Arr[Fin[_nb_out_d], Fin[_nb_k_sp], Fin[_nb_in]],
    scale: _T_mat_b,
    out: Arr[Fin[_nb_boxes], Fin[_nb_out_d], Fin[_nb_rhs], _T_out_b],
    *,
    accumulate: Const[bool] = False,
):
    """Batched AVX-512 sparse block apply (axis swaps, C2F, F2C)."""
    for b in out.dom:
        for r in out.dom[b]:
            if not accumulate:
                for k0 in out.dom[b, r]:
                    out[b, r, k0] = 0.0
            for s in w_val_t.dom[r]:
                wv = let(scale * w_val_t[r, s])
                wc = w_col_t[r, s]
                for k in out.dom[b, r]:
                    out[b, r, k] += wv * inp[b, wc, k]


@kernel
def taylor_batch_t2e_radial_cone_cpu_kernel(
    f_buf: Arr[
        Fin[_nb_boxes], Fin[2], Fin[_nb_rad], Fin[_nb_ch_p], Fin[_nb_rhs], _T_val_b
    ],
    lam2: Arr[Fin[_nb_lam], _T_mat_b],
    t2e_lm: Arr[Fin[_nb_lam], Fin[_nb_ch_p], _T_mat_b],
    t2e_lm_srho: Arr[Fin[_nb_lam], Fin[_nb_ch_p], _T_mat_b],
    odd_sgn: _T_mat_b,
    c_out: Arr[Fin[_nb_boxes], Fin[_nb_lam], Fin[_nb_ch_p], Fin[_nb_rhs], _T_out_b],
):
    """Generic-K single-cone branch-free Horner radial T2E."""
    for b in c_out.dom:
        for j in c_out.dom[b]:
            l2 = let(lam2[j])
            for c in c_out.dom[b, j]:
                lm_v = let(t2e_lm[j, c])
                lms_v = let(odd_sgn * t2e_lm_srho[j, c])
                for k0 in c_out.dom[b, j, c]:
                    c_out[b, j, c, k0] = 0.0
                for r in f_buf.dom[b, 0]:
                    for k in c_out.dom[b, j, c]:
                        c_out[b, j, c, k] = c_out[b, j, c, k] * l2 + (
                            lm_v * f_buf[b, 0, r, c, k]
                            + lms_v * f_buf[b, 1, r, c, k]
                        )


@kernel
def taylor_batch_t2e_azimuthal_cpu_kernel(
    c_flat: Arr[Fin[_nb_boxes], Fin[_nb_lam], Fin[_nb_ch_p], Fin[_nb_rhs], _T_val_b],
    ring_mode_idx: Arr[Fin[_nb_lam], _bring_modes, Distinct[Fin[_nb_exp]]],
    even_ch_idx: Arr[Fin[_nb_ch_ev], Fin[_nb_ch_p]],
    odd_ch_idx: Arr[Fin[_nb_ch_od], Fin[_nb_ch_p]],
    az_ev_t: Arr[Fin[_nb_exp], Fin[_nb_ch_ev], _T_mat_b],
    az_od_t: Arr[Fin[_nb_exp], Fin[_nb_ch_od], _T_mat_b],
    w_re: Arr[Fin[_nb_boxes], Fin[_nb_exp], Fin[_nb_rhs], _T_out_b],
    w_im: Arr[Fin[_nb_boxes], Fin[_nb_exp], Fin[_nb_rhs], _T_out_b],
):
    """Generic-K parity-packed azimuthal T2E."""
    for b in w_re.dom:
        for j in ring_mode_idx.dom:
            for r in ring_mode_idx.dom[j]:
                mu = ring_mode_idx[j, r]
                for k0 in w_re.dom[b, mu]:
                    w_re[b, mu, k0] = 0.0
                    w_im[b, mu, k0] = 0.0
                for ce in even_ch_idx.dom:
                    ae = let(az_ev_t[mu, ce])
                    ec = even_ch_idx[ce]
                    for k in w_re.dom[b, mu]:
                        w_re[b, mu, k] += ae * c_flat[b, j, ec, k]
                for co in odd_ch_idx.dom:
                    ao = let(az_od_t[mu, co])
                    oc = odd_ch_idx[co]
                    for k2 in w_im.dom[b, mu]:
                        w_im[b, mu, k2] += ao * c_flat[b, j, oc, k2]


@kernel
def taylor_batch_e2e_precomp_csr_cpu_kernel(
    w_re: Arr[Fin[_nb_src], Fin[_nb_exp], Fin[_nb_rhs], _T_val_b],
    w_im: Arr[Fin[_nb_src], Fin[_nb_exp], Fin[_nb_rhs], _T_val_b],
    phi_re: Arr[Fin[_nb_cids], Fin[_nb_exp], _T_mat_b],
    phi_im: Arr[Fin[_nb_cids], Fin[_nb_exp], _T_mat_b],
    pair_sbox: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_src]],
    pair_cid: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_cids]],
    v_re: Arr[Fin[_nb_tgt], Fin[_nb_exp], Fin[_nb_rhs], _T_out_b],
    v_im: Arr[Fin[_nb_tgt], Fin[_nb_exp], Fin[_nb_rhs], _T_out_b],
):
    """Generic-K E2E reusing shift factors & CSR offsets."""
    for t in v_re.dom:
        for mu0 in v_re.dom[t]:
            for k0 in v_re.dom[t, mu0]:
                v_re[t, mu0, k0] = 0.0
                v_im[t, mu0, k0] = 0.0
        for j in pair_sbox.dom[t]:
            s = pair_sbox[t, j]
            c = pair_cid[t, j]
            for mu in v_re.dom[t]:
                pr = let(phi_re[c, mu])
                pi = let(phi_im[c, mu])
                for k in v_re.dom[t, mu]:
                    wr = w_re[s, mu, k]
                    wi = w_im[s, mu, k]
                    v_re[t, mu, k] += pr * wr - pi * wi
                    v_im[t, mu, k] += pr * wi + pi * wr


@kernel
def taylor_batch_e2e_precomp_fp16_csr_cpu_kernel(
    w_re_bits: Arr[Fin[_nb_src], Fin[_nb_exp], Fin[_nb_rhs], np.uint16],
    w_im_bits: Arr[Fin[_nb_src], Fin[_nb_exp], Fin[_nb_rhs], np.uint16],
    w_re_scales: Arr[Fin[_nb_src], Fin[_nb_rhs], np.float32],
    w_im_scales: Arr[Fin[_nb_src], Fin[_nb_rhs], np.float32],
    phi_re: Arr[Fin[_nb_cids], Fin[_nb_exp], np.float32],
    phi_im: Arr[Fin[_nb_cids], Fin[_nb_exp], np.float32],
    pair_sbox: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_src]],
    pair_cid: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_cids]],
    v_re: Arr[Fin[_nb_tgt], Fin[_nb_exp], Fin[_nb_rhs], np.float32],
    v_im: Arr[Fin[_nb_tgt], Fin[_nb_exp], Fin[_nb_rhs], np.float32],
):
    """Generic-K FP16-storage E2E."""
    for t in v_re.dom:
        for mu0 in v_re.dom[t]:
            for k0 in v_re.dom[t, mu0]:
                v_re[t, mu0, k0] = np.float32(0.0)
                v_im[t, mu0, k0] = np.float32(0.0)
        for j in pair_sbox.dom[t]:
            s = pair_sbox[t, j]
            c = pair_cid[t, j]
            for mu in v_re.dom[t]:
                pr = let(phi_re[c, mu])
                pi = let(phi_im[c, mu])
                for k in v_re.dom[t, mu]:
                    wr = _unpack_fp16_expr(w_re_bits[s, mu, k], w_re_scales[s, k])
                    wi = _unpack_fp16_expr(w_im_bits[s, mu, k], w_im_scales[s, k])
                    v_re[t, mu, k] += pr * wr - pi * wi
                    v_im[t, mu, k] += pr * wi + pi * wr


@kernel
def taylor_batch_monopole_csr_cpu_kernel(
    mpole: Arr[Fin[_nb_src], Fin[_nb_modes], Fin[_nb_rhs], _T_val_b],
    pair_sbox: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_src]],
    zero_mode: Arr[Fin[1], Fin[_nb_modes]],
    const_scale: _T_mat_b,
    loc: Arr[Fin[_nb_tgt], Fin[_nb_modes], Fin[_nb_rhs], _T_out_b],
):
    """Batched AVX-512 accumulation of the analytic monopole constant term."""
    for t in pair_sbox.dom:
        m0 = zero_mode[0]
        for j in pair_sbox.dom[t]:
            s = pair_sbox[t, j]
            for k in loc.dom[t, m0]:
                loc[t, m0, k] += const_scale * mpole[s, m0, k]


@kernel
def taylor_batch_e2e_merge_cpu_kernel(
    w_re: Arr[Fin[_nb_src], Fin[_nb_exp], Fin[_nb_rhs], _T_val_b],
    w_im: Arr[Fin[_nb_src], Fin[_nb_exp], Fin[_nb_rhs], _T_val_b],
    slab_children: Arr[Fin[_nb_slabs], Fin[_nb_merge_k], Fin[_nb_src]],
    slab_valid: Arr[Fin[_nb_slabs], Fin[_nb_merge_k], _T_mat_b],
    sh_re: Arr[Fin[_nb_merge_k], Fin[_nb_exp], _T_mat_b],
    sh_im: Arr[Fin[_nb_merge_k], Fin[_nb_exp], _T_mat_b],
    u_re: Arr[Fin[_nb_slabs], Fin[_nb_exp], Fin[_nb_rhs], _T_out_b],
    u_im: Arr[Fin[_nb_slabs], Fin[_nb_exp], Fin[_nb_rhs], _T_out_b],
):
    """Generic-K CGR99 parent-slab merge."""
    for sl in u_re.dom:
        for mu0 in u_re.dom[sl]:
            for k0 in u_re.dom[sl, mu0]:
                u_re[sl, mu0, k0] = 0.0
                u_im[sl, mu0, k0] = 0.0
        for c in slab_children.dom[sl]:
            sc = slab_children[sl, c]
            val = let(slab_valid[sl, c])
            for mu in u_re.dom[sl]:
                pr = let(val * sh_re[c, mu])
                pi = let(val * sh_im[c, mu])
                for k in u_re.dom[sl, mu]:
                    wr = w_re[sc, mu, k]
                    wi = w_im[sc, mu, k]
                    u_re[sl, mu, k] += pr * wr - pi * wi
                    u_im[sl, mu, k] += pr * wi + pi * wr


@kernel
def taylor_batch_e2e_split_z_cpu_kernel(
    q_re: Arr[Fin[_nb_slabs], Fin[_nb_exp], Fin[_nb_rhs], _T_val_b],
    q_im: Arr[Fin[_nb_slabs], Fin[_nb_exp], Fin[_nb_rhs], _T_val_b],
    tgt_slab0: Arr[Fin[_nb_tgt], Fin[_nb_slabs]],
    tgt_slab1: Arr[Fin[_nb_tgt], Fin[_nb_slabs]],
    tgt_has1: Arr[Fin[_nb_tgt], _T_mat_b],
    tgt_use_decay0: Arr[Fin[_nb_tgt], np.int32],
    tgt_xy_id: Arr[Fin[_nb_tgt], Fin[4]],
    decay_one: Arr[Fin[_nb_exp], _T_mat_b],
    xy_re: Arr[Fin[4], Fin[_nb_exp], _T_mat_b],
    xy_im: Arr[Fin[4], Fin[_nb_exp], _T_mat_b],
    v_re: Arr[Fin[_nb_tgt], Fin[_nb_exp], Fin[_nb_rhs], _T_out_b],
    v_im: Arr[Fin[_nb_tgt], Fin[_nb_exp], Fin[_nb_rhs], _T_out_b],
):
    """Generic-K CGR99 ``±z`` slab split."""
    for t in v_re.dom:
        s0 = tgt_slab0[t]
        s1 = tgt_slab1[t]
        h1 = let(tgt_has1[t])
        use_d0 = tgt_use_decay0[t] != 0
        xy = tgt_xy_id[t]
        for mu in v_re.dom[t]:
            d0 = let(where(use_d0, decay_one[mu], 1.0))
            pr = let(xy_re[xy, mu])
            pi = let(xy_im[xy, mu])
            for k in v_re.dom[t, mu]:
                ar = d0 * q_re[s0, mu, k] + h1 * q_re[s1, mu, k]
                ai = d0 * q_im[s0, mu, k] + h1 * q_im[s1, mu, k]
                v_re[t, mu, k] = pr * ar - pi * ai
                v_im[t, mu, k] = pr * ai + pi * ar


@kernel
def taylor_batch_e2e_split_y_cpu_kernel(
    q_re: Arr[Fin[_nb_slabs], Fin[_nb_exp], Fin[_nb_rhs], _T_val_b],
    q_im: Arr[Fin[_nb_slabs], Fin[_nb_exp], Fin[_nb_rhs], _T_val_b],
    tgt_slab: Arr[Fin[_nb_tgt], Fin[_nb_slabs]],
    tgt_x_id: Arr[Fin[_nb_tgt], Fin[2]],
    x_re: Arr[Fin[2], Fin[_nb_exp], _T_mat_b],
    x_im: Arr[Fin[2], Fin[_nb_exp], _T_mat_b],
    v_re: Arr[Fin[_nb_tgt], Fin[_nb_exp], Fin[_nb_rhs], _T_out_b],
    v_im: Arr[Fin[_nb_tgt], Fin[_nb_exp], Fin[_nb_rhs], _T_out_b],
):
    """Generic-K CGR99 ``±y`` slab split."""
    for t in v_re.dom:
        sl = tgt_slab[t]
        xi = tgt_x_id[t]
        for mu in v_re.dom[t]:
            pr = let(x_re[xi, mu])
            pi = let(x_im[xi, mu])
            for k in v_re.dom[t, mu]:
                ar = q_re[sl, mu, k]
                ai = q_im[sl, mu, k]
                v_re[t, mu, k] = pr * ar - pi * ai
                v_im[t, mu, k] = pr * ai + pi * ar


@kernel
def taylor_batch_e2t_azimuthal_cpu_kernel(
    v_re: Arr[Fin[_nb_boxes], Fin[_nb_exp], Fin[_nb_rhs], _T_val_b],
    v_im: Arr[Fin[_nb_boxes], Fin[_nb_exp], Fin[_nb_rhs], _T_val_b],
    ring_mode_idx: Arr[Fin[_nb_lam], _bring_modes, Fin[_nb_exp]],
    even_m_idx: Arr[Fin[_nb_m_ev], Fin[_nb_m]],
    odd_m_idx: Arr[Fin[_nb_m_od], Fin[_nb_m]],
    az_c_ev_t: Arr[Fin[_nb_exp], Fin[_nb_m_ev], _T_mat_b],
    az_s_ev_t: Arr[Fin[_nb_exp], Fin[_nb_m_ev], _T_mat_b],
    az_c_od_t: Arr[Fin[_nb_exp], Fin[_nb_m_od], _T_mat_b],
    az_s_od_t: Arr[Fin[_nb_exp], Fin[_nb_m_od], _T_mat_b],
    d_out: Arr[
        Fin[_nb_boxes], Fin[2], Fin[_nb_lam], Fin[_nb_m], Fin[_nb_rhs], _T_out_b
    ],
):
    """Generic-K parity-packed adjoint azimuthal E2T."""
    for b in d_out.dom:
        for j in ring_mode_idx.dom:
            for m0 in d_out.dom[b, 0, j]:
                for k0 in d_out.dom[b, 0, j, m0]:
                    d_out[b, 0, j, m0, k0] = 0.0
                    d_out[b, 1, j, m0, k0] = 0.0
            for r in ring_mode_idx.dom[j]:
                mu = ring_mode_idx[j, r]
                for me in even_m_idx.dom:
                    m_e = even_m_idx[me]
                    ac = let(az_c_ev_t[mu, me])
                    as_ = let(az_s_ev_t[mu, me])
                    for k in d_out.dom[b, 0, j, m_e]:
                        vr = v_re[b, mu, k]
                        d_out[b, 0, j, m_e, k] += ac * vr
                        d_out[b, 1, j, m_e, k] += as_ * vr
                for mo in odd_m_idx.dom:
                    m_o = odd_m_idx[mo]
                    aco = let(az_c_od_t[mu, mo])
                    aso = let(az_s_od_t[mu, mo])
                    for k2 in d_out.dom[b, 0, j, m_o]:
                        vi = v_im[b, mu, k2]
                        d_out[b, 0, j, m_o, k2] += aco * vi
                        d_out[b, 1, j, m_o, k2] += aso * vi


@kernel
def taylor_batch_e2t_radial_cone_cpu_kernel(
    d_cone: Arr[
        Fin[_nb_boxes], Fin[2], Fin[_nb_lam], Fin[_nb_m], Fin[_nb_rhs], _T_val_b
    ],
    e2t_w0: Arr[Fin[_nb_rad], Fin[_nb_lam], Fin[_nb_m], _T_mat_b],
    e2t_w1: Arr[Fin[_nb_rad], Fin[_nb_lam], Fin[_nb_m], _T_mat_b],
    w1_sgn: _T_mat_b,
    f_loc: Arr[
        Fin[_nb_boxes],
        Fin[2],
        Fin[_nb_rad],
        Fin[2],
        Fin[_nb_m],
        Fin[_nb_rhs],
        _T_out_b,
    ],
):
    """Generic-K single-cone radial E2T contraction."""
    for b in f_loc.dom:
        for r in e2t_w0.dom:
            for m0 in f_loc.dom[b, 0, r, 0]:
                for k0 in f_loc.dom[b, 0, r, 0, m0]:
                    f_loc[b, 0, r, 0, m0, k0] = 0.0
                    f_loc[b, 1, r, 0, m0, k0] = 0.0
                    f_loc[b, 0, r, 1, m0, k0] = 0.0
                    f_loc[b, 1, r, 1, m0, k0] = 0.0
            for j in e2t_w0.dom[r]:
                for mi in e2t_w0.dom[r, j]:
                    w0 = let(e2t_w0[r, j, mi])
                    w1 = let(w1_sgn * e2t_w1[r, j, mi])
                    for k in f_loc.dom[b, 0, r, 0, mi]:
                        dc = d_cone[b, 0, j, mi, k]
                        ds = d_cone[b, 1, j, mi, k]
                        f_loc[b, 0, r, 0, mi, k] += w0 * dc
                        f_loc[b, 1, r, 0, mi, k] += w1 * dc
                        f_loc[b, 0, r, 1, mi, k] += w0 * ds
                        f_loc[b, 1, r, 1, mi, k] += w1 * ds


@kernel
def taylor_batch_dense_matvec_cpu_kernel(
    inp: Arr[Fin[_nb_boxes], Fin[_nb_in], Fin[_nb_rhs], _T_val_b],
    mat: Arr[Fin[_nb_out_d], Fin[_nb_in], _T_mat_b],
    scale: _T_mat_b,
    out: Arr[Fin[_nb_boxes], Fin[_nb_out_d], Fin[_nb_rhs], _T_out_b],
    *,
    accumulate: Const[bool] = False,
):
    """Generic-K dense projection / lift matmul."""
    for b in out.dom:
        for r in out.dom[b]:
            if not accumulate:
                for k0 in out.dom[b, r]:
                    out[b, r, k0] = 0.0
            for c in mat.dom[r]:
                mv = let(scale * mat[r, c])
                for k in out.dom[b, r]:
                    out[b, r, k] += mv * inp[b, c, k]


@kernel
def taylor_batch_svd_m2l_csr_cpu_kernel(
    w_src: Arr[Fin[_nb_src], Fin[_nb_rank], Fin[_nb_rhs], _T_val_b],
    c_quad: Arr[Fin[_nb_quad], Fin[_nb_rank], Fin[_nb_rank], _T_mat_b],
    u_sgn_lut: Arr[Fin[4], Fin[_nb_rank], _T_mat_b],
    v_sgn_lut: Arr[Fin[4], Fin[_nb_rank], _T_mat_b],
    cid_qid: Arr[Fin[_nb_cids], Fin[_nb_quad]],
    cid_fxy: Arr[Fin[_nb_cids], Fin[4]],
    pair_sbox: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_src]],
    pair_cid: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_cids]],
    v_out: Arr[Fin[_nb_tgt], Fin[_nb_rank], Fin[_nb_rhs], _T_out_b],
):
    """Generic-K 32-quadrant real SVD M2L."""
    for t in v_out.dom:
        for ro0 in v_out.dom[t]:
            for k0 in v_out.dom[t, ro0]:
                v_out[t, ro0, k0] = 0.0
        for j in pair_sbox.dom[t]:
            s = pair_sbox[t, j]
            c = pair_cid[t, j]
            q = cid_qid[c]
            fxy = cid_fxy[c]
            for ro in v_out.dom[t]:
                us = let(u_sgn_lut[fxy, ro])
                for ri in c_quad.dom[q, ro]:
                    coeff = let((us * v_sgn_lut[fxy, ri]) * c_quad[q, ro, ri])
                    for k in v_out.dom[t, ro]:
                        v_out[t, ro, k] += coeff * w_src[s, ri, k]


@kernel
def taylor_batch_list34_csr_cpu_kernel(
    x_src: Arr[Fin[_nb_src], Fin[_nb_in], Fin[_nb_rhs], _T_val_b],
    case_mats: Arr[Fin[_nb_cases], Fin[_nb_out_d], Fin[_nb_in], _T_mat_b],
    pair_sbox: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_src]],
    pair_case: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_cases]],
    pair_scale: Arr[Fin[_nb_tgt], _bpairs, _T_mat_b],
    dst_idx: Arr[Fin[_nb_tgt], Distinct[Fin[_nb_out]]],
    y_out: Arr[Fin[_nb_out], Fin[_nb_out_d], Fin[_nb_rhs], _T_out_b],
    *,
    accumulate: Const[bool] = False,
):
    """Batched AVX-512 adaptive 2:1 List-3 M2P / List-4 P2L CSR kernel."""
    for t in pair_sbox.dom:
        dt = dst_idx[t]
        if not accumulate:
            for r0 in y_out.dom[dt]:
                for k0 in y_out.dom[dt, r0]:
                    y_out[dt, r0, k0] = 0.0
        for j in pair_sbox.dom[t]:
            s = pair_sbox[t, j]
            cid = pair_case[t, j]
            sc = let(pair_scale[t, j])
            for r in y_out.dom[dt]:
                for c in x_src.dom[s]:
                    mv = let(sc * case_mats[cid, r, c])
                    for k in y_out.dom[dt, r]:
                        y_out[dt, r, k] += mv * x_src[s, c, k]


@kernel
def taylor_batch_parity_matvec_cpu_kernel(
    x: Arr[Fin[_nb_src], Fin[_nb_in], Fin[_nb_rhs], _T_val_b],
    mat_vals: Arr[Fin[_nb_out_d], _bprow, _T_mat_b],
    col_idx: Arr[Fin[_nb_out_d], _bprow, Fin[_nb_in]],
    src_idx: Arr[Fin[_nb_boxes], Fin[_nb_src]],
    dst_idx: Arr[Fin[_nb_boxes], Distinct[Fin[_nb_out]]],
    out: Arr[Fin[_nb_out], Fin[_nb_out_d], Fin[_nb_rhs], _T_out_b],
    *,
    accumulate: Const[bool] = False,
):
    """Generic-K parity-sparse matvec."""
    for b in src_idx.dom:
        sb = src_idx[b]
        db = dst_idx[b]
        for r in mat_vals.dom:
            if not accumulate:
                for k0 in out.dom[db, r]:
                    out[db, r, k0] = 0.0
            for p in mat_vals.dom[r]:
                mv = let(mat_vals[r, p])
                col = col_idx[r, p]
                for k in out.dom[db, r]:
                    out[db, r, k] += mv * x[sb, col, k]


@kernel
def taylor_batch_parity_matvec_box_scale_cpu_kernel(
    x: Arr[Fin[_nb_src], Fin[_nb_in], Fin[_nb_rhs], _T_val_b],
    mat_vals: Arr[Fin[_nb_out_d], _bprow, _T_mat_b],
    col_idx: Arr[Fin[_nb_out_d], _bprow, Fin[_nb_in]],
    src_idx: Arr[Fin[_nb_boxes], Fin[_nb_src]],
    dst_idx: Arr[Fin[_nb_boxes], Distinct[Fin[_nb_out]]],
    box_scale: Arr[Fin[_nb_boxes], _T_mat_b],
    out: Arr[Fin[_nb_out], Fin[_nb_out_d], Fin[_nb_rhs], _T_out_b],
):
    """Generic-K box-scaled parity-sparse matvec."""
    for b in src_idx.dom:
        sb = src_idx[b]
        db = dst_idx[b]
        sc = let(box_scale[b])
        for r in mat_vals.dom:
            for k0 in out.dom[db, r]:
                out[db, r, k0] = 0.0
            for p in mat_vals.dom[r]:
                mv = let(sc * mat_vals[r, p])
                col = col_idx[r, p]
                for k in out.dom[db, r]:
                    out[db, r, k] += mv * x[sb, col, k]


@kernel
def taylor_batch_octant_butterfly_scatter_cpu_kernel(
    y_oct: Arr[Fin[_nb_boxes], Fin[_nb_par], Fin[_nb_oct], Fin[_nb_rhs], _T_val_b],
    node_oct_idx: Arr[Fin[_nb_q], Fin[_nb_oct]],
    node_par_signs: Arr[Fin[_nb_q], Fin[_nb_par], _T_mat_b],
    tgt_gidx: Arr[Fin[_nb_boxes], Fin[_nb_q], Distinct[Fin[_nb_pts]]],
    pot: Arr[Fin[_nb_pts], Fin[_nb_rhs], _T_out_b],
    *,
    accumulate: Const[bool] = False,
):
    """Generic-K octant butterfly decode & scatter."""
    for b in y_oct.dom:
        for q in node_oct_idx.dom:
            gi = tgt_gidx[b, q]
            oi = node_oct_idx[q]
            if not accumulate:
                for k0 in pot.dom[gi]:
                    pot[gi, k0] = 0.0
            for p in node_par_signs.dom[q]:
                sg = let(node_par_signs[q, p])
                for k in pot.dom[gi]:
                    pot[gi, k] += sg * y_oct[b, p, oi, k]


@kernel
def taylor_batch_box_disp_mass_cpu_kernel(
    src_act: Arr[Fin[_nb_boxes], Fin[_nb_in], Fin[_nb_rhs], _T_val_b],
    disp_w_src: Arr[Fin[_nb_in], _T_mat_b],
    box_scale: Arr[Fin[_nb_boxes], _T_mat_b],
    out: Arr[Fin[_nb_boxes], Fin[_nb_rhs], _T_out_b],
):
    """Batched AVX-512 per-box displacement mass contraction."""
    for b in out.dom:
        sc = let(box_scale[b])
        for k0 in out.dom[b]:
            out[b, k0] = 0.0
        for m in disp_w_src.dom:
            w = let(sc * disp_w_src[m])
            for k in out.dom[b]:
                out[b, k] += w * src_act[b, m, k]


@kernel
def taylor_batch_add_disp_cpu_kernel(
    pair_sbox: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_src]],
    box_disp_mass: Arr[Fin[_nb_src], Fin[_nb_rhs], _T_val_b],
    u_h_col0: Arr[Fin[_nb_tgt], Fin[_nb_rhs], _T_out_b],
):
    """Batched AVX-512 accumulation of displacement mass into ``u_H[:, 0, :]``."""
    for ti in pair_sbox.dom:
        for p in pair_sbox.dom[ti]:
            sb = pair_sbox[ti, p]
            for k in u_h_col0.dom[ti]:
                u_h_col0[ti, k] += box_disp_mass[sb, k]


@kernel
def taylor_batch_compressed_list1_csr_cpu_kernel(
    src_l2: Arr[Fin[_nb_src], Fin[_nb_in], Fin[_nb_rhs], _T_val_b],
    t_cases: Arr[Fin[_nb_cases], Fin[_nb_in], Fin[_nb_out_d], _T_mat_b],
    pair_sbox: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_src]],
    pair_cid: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_cases]],
    pair_scale: Arr[Fin[_nb_tgt], _bpairs, _T_mat_b],
    u_h: Arr[Fin[_nb_tgt], Fin[_nb_out_d], Fin[_nb_rhs], _T_out_b],
):
    """Generic-K compressed List-1 CSR."""
    for ti in u_h.dom:
        for h0 in u_h.dom[ti]:
            for k0 in u_h.dom[ti, h0]:
                u_h[ti, h0, k0] = 0.0
        for p in pair_sbox.dom[ti]:
            sb = pair_sbox[ti, p]
            cid = pair_cid[ti, p]
            sc = let(pair_scale[ti, p])
            for m in src_l2.dom[sb]:
                for h in u_h.dom[ti]:
                    tv = let(sc * t_cases[cid, m, h])
                    for k in u_h.dom[ti, h]:
                        u_h[ti, h, k] += tv * src_l2[sb, m, k]


@kernel
def taylor_batch_stream_step_cpu_kernel(
    src_l2: Arr[Fin[_nb_src], Fin[_nb_in], Fin[_nb_rhs], _T_val_b],
    t_case: Arr[Fin[_nb_in], Fin[_nb_out_d], _T_mat_b],
    sbox_idx: Arr[Fin[_nb_pairs], Fin[_nb_src]],
    tbox_idx: Arr[Fin[_nb_pairs], Distinct[Fin[_nb_tgt]]],
    scale: Arr[Fin[_nb_pairs], _T_mat_b],
    u_h: Arr[Fin[_nb_tgt], Fin[_nb_out_d], Fin[_nb_rhs], _T_out_b],
    *,
    accumulate: Const[bool] = True,
):
    """Generic-K streamed List-1 case step."""
    for p in tbox_idx.dom:
        sb = sbox_idx[p]
        tb = tbox_idx[p]
        sc = let(scale[p])
        if not accumulate:
            for h0 in u_h.dom[tb]:
                for k0 in u_h.dom[tb, h0]:
                    u_h[tb, h0, k0] = 0.0
        for m in t_case.dom:
            for h in u_h.dom[tb]:
                tv = let(sc * t_case[m, h])
                for k in u_h.dom[tb, h]:
                    u_h[tb, h, k] += tv * src_l2[sb, m, k]


@kernel
def taylor_batch_orbit_pack_src_cpu_kernel(
    src_l2: Arr[Fin[_nb_src], Fin[_nb_in], Fin[_nb_rhs], _T_val_b],
    src_perm: Arr[Fin[_nb_in], Fin[_nb_in]],
    src_sgn: Arr[Fin[_nb_in], _T_mat_b],
    sbox_idx: Arr[Fin[_nb_pairs], Fin[_nb_src]],
    scale: Arr[Fin[_nb_pairs], _T_mat_b],
    x_packed: Arr[Fin[_nb_pairs], Fin[_nb_in], Fin[_nb_rhs], _T_out_b],
):
    """Generic-K orbit source pack."""
    for p in x_packed.dom:
        sc = let(scale[p])
        sb = sbox_idx[p]
        for m in x_packed.dom[p]:
            sg = let(sc * src_sgn[m])
            pm = src_perm[m]
            for k in x_packed.dom[p, m]:
                x_packed[p, m, k] = sg * src_l2[sb, pm, k]


@kernel
def taylor_batch_orbit_apply_scatter_cpu_kernel(
    x_packed: Arr[Fin[_nb_pairs], Fin[_nb_in], Fin[_nb_rhs], _T_val_b],
    t_orb: Arr[Fin[_nb_in], Fin[_nb_out_d], _T_mat_b],
    tgt_sgn: Arr[Fin[_nb_out_d], _T_mat_b],
    tbox_idx: Arr[Fin[_nb_pairs], Distinct[Fin[_nb_tgt]]],
    u_h: Arr[Fin[_nb_tgt], Fin[_nb_out_d], Fin[_nb_rhs], _T_out_b],
):
    """Generic-K orbit/SVD List-1 apply + sign-scaled scatter."""
    for p in tbox_idx.dom:
        tb = tbox_idx[p]
        for h in u_h.dom[tb]:
            ts = let(tgt_sgn[h])
            for m in x_packed.dom[p]:
                tv = let(ts * t_orb[m, h])
                for k in u_h.dom[tb, h]:
                    u_h[tb, h, k] += tv * x_packed[p, m, k]


@kernel
def taylor_batch_svd_proj_cpu_kernel(
    x_packed: Arr[Fin[_nb_pairs], Fin[_nb_in], Fin[_nb_rhs], _T_val_b],
    u_mat: Arr[Fin[_nb_in], Fin[_nb_rank], _T_mat_b],
    tmp: Arr[Fin[_nb_pairs], Fin[_nb_rank], Fin[_nb_rhs], _T_out_b],
):
    """Generic-K SVD List-1 projection."""
    for p in tmp.dom:
        for r in tmp.dom[p]:
            for k0 in tmp.dom[p, r]:
                tmp[p, r, k0] = 0.0
            for m in x_packed.dom[p]:
                uv = let(u_mat[m, r])
                for k in tmp.dom[p, r]:
                    tmp[p, r, k] += uv * x_packed[p, m, k]


# ---------------------------------------------------------------------------
# 6. Checked Native-C Schedules & Cached Compilers
# ---------------------------------------------------------------------------


def _is_tiled_k(n_rhs: int) -> bool:
    return n_rhs in (4, 8, 16)


def _list1_tile_ph(dt: np.dtype[Any], tile_k: int) -> tuple[int, int]:
    """Select AVX-512 register-tile ``(tile_p, tile_h)`` keeping ``acc`` in ZMMs."""
    # For fp64: 1 ZMM = 8 lanes (tile_k=8 -> 1 ZMM, tile_k=4 -> 1 YMM)
    # For fp32: 1 ZMM = 16 lanes (tile_k=16 -> 1 ZMM, tile_k=8 -> 1 YMM)
    # Target 12..18 ZMM accumulators out of 32 AVX-512 ZMM registers.
    if dt == np.dtype(np.float32) and tile_k == 16:
        return 3, 6
    if dt == np.dtype(np.float64) and tile_k == 8:
        return 3, 6
    return 3, 8


# --- Encode / Gather / Scatter / Reorder schedules ---


def _build_b_pack_lead_perm_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_pack_leading_perm_cpu_kernel.specialize(T_val_b=dt, T_out_b=dt)
    return Schedule(k, target="c").parallel(k.i).simd(k.k).with_host_isa()


def _build_b_pack_lead_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_pack_leading_cpu_kernel.specialize(T_val_b=dt, T_out_b=dt)
    return Schedule(k, target="c").parallel(k.i).simd(k.k).with_host_isa()


def _build_b_pack_trail_perm_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_pack_trailing_perm_cpu_kernel.specialize(T_val_b=dt, T_out_b=dt)
    return Schedule(k, target="c").parallel(k.i).simd(k.k).with_host_isa()


def _build_b_unpack_lead_perm_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_unpack_leading_perm_cpu_kernel.specialize(
        T_val_b=dt, T_out_b=dt
    )
    return Schedule(k, target="c").parallel(k.i).with_host_isa()


def _build_b_unpack_lead_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_unpack_leading_cpu_kernel.specialize(T_val_b=dt, T_out_b=dt)
    return Schedule(k, target="c").parallel(k.i).with_host_isa()


def _build_b_gather_k_major_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_gather_to_k_major_cpu_kernel.specialize(T_val_b=dt, T_out_b=dt)
    return Schedule(k, target="c").parallel(k.b).with_host_isa()


def _build_b_extract_k_minor_sched(dt: np.dtype[Any], with_scale: bool) -> Schedule:
    if with_scale:
        k = taylor_batch_extract_modes_scaled_to_k_minor_cpu_kernel.specialize(
            T_val_b=dt, T_mat_b=dt, T_out_b=dt
        )
    else:
        k = taylor_batch_extract_modes_to_k_minor_cpu_kernel.specialize(
            T_val_b=dt, T_out_b=dt
        )
    return Schedule(k, target="c").parallel(k.b).simd(k.k).with_host_isa()


def _build_b_gather_weights_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_gather_box_weights_cpu_kernel.specialize(T_val_b=dt, T_out_b=dt)
    return Schedule(k, target="c").parallel(k.b).simd(k.k).with_host_isa()


def _build_b_scatter_pot_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_scatter_pot_cpu_kernel.specialize(T_val_b=dt, T_out_b=dt)
    return Schedule(k, target="c").parallel(k.b).simd(k.k).with_host_isa()


# --- Register-tiled schedules ---


def _build_b_p2m_tiled_sched(dt: np.dtype[Any], tile_k: int) -> Schedule:
    k = taylor_batch_p2m_tiled_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, tile_k=int(tile_k)
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.ki).with_host_isa()


def _build_b_m2m_tiled_sched(
    dt: np.dtype[Any], tile_k: int, accumulate: bool
) -> Schedule:
    k = taylor_batch_m2m_apply_wh_tiled_cpu_kernel.specialize(
        T_val_b=dt,
        T_mat_b=dt,
        T_out_b=dt,
        tile_k=int(tile_k),
        accumulate=bool(accumulate),
    )
    return Schedule(k, target="c").parallel(k.p).simd(k.ki).with_host_isa()


def _build_b_l2p_tiled_sched(
    dt: np.dtype[Any], tile_k: int, accumulate: bool
) -> Schedule:
    k = taylor_batch_l2p_tiled_cpu_kernel.specialize(
        T_val_b=dt,
        T_mat_b=dt,
        T_out_b=dt,
        tile_k=int(tile_k),
        accumulate=bool(accumulate),
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.ki).with_host_isa()


def _build_b_sparse_tiled_sched(
    dt: np.dtype[Any], tile_k: int, accumulate: bool
) -> Schedule:
    k = taylor_batch_sparse_apply_tiled_cpu_kernel.specialize(
        T_val_b=dt,
        T_mat_b=dt,
        T_out_b=dt,
        tile_k=int(tile_k),
        accumulate=bool(accumulate),
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.ki).with_host_isa()


def _build_b_t2e_rad_tiled_sched(dt: np.dtype[Any], tile_k: int) -> Schedule:
    k = taylor_batch_t2e_radial_cone_tiled_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, tile_k=int(tile_k)
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.ki).with_host_isa()


def _build_b_t2e_az_tiled_sched(
    dt: np.dtype[Any], tile_b: int, tile_k: int
) -> Schedule:
    k = taylor_batch_t2e_azimuthal_tiled_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, tile_b=int(tile_b), tile_k=int(tile_k)
    )
    return (
        Schedule(k, target="c")
        .parallel(k.g)
        .unroll(k.bi)
        .simd(k.ki)
        .unroll(k.bi2)
        .simd(k.ki2)
        .with_host_isa()
    )


def _build_b_t2e_az_k_tiled_sched(dt: np.dtype[Any], tile_k: int) -> Schedule:
    k = taylor_batch_t2e_azimuthal_k_tiled_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, tile_k=int(tile_k)
    )
    return (
        Schedule(k, target="c").parallel(k.b).simd(k.ki).simd(k.ki2).with_host_isa()
    )


def _build_b_e2e_precomp_tiled_sched(
    dt: np.dtype[Any], tile_mu: int, tile_k: int
) -> Schedule:
    k = taylor_batch_e2e_precomp_csr_tiled_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, tile_mu=int(tile_mu), tile_k=int(tile_k)
    )
    return (
        Schedule(k, target="c").parallel(k.t).unroll(k.lm).simd(k.ki).with_host_isa()
    )


def _build_b_e2e_precomp_tail_tiled_sched(
    dt: np.dtype[Any], tile_k: int
) -> Schedule:
    k = taylor_batch_e2e_precomp_csr_tail_tiled_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, tile_k=int(tile_k)
    )
    return Schedule(k, target="c").parallel(k.t).simd(k.ki).with_host_isa()


def _build_b_e2e_fp16_tiled_sched(tile_mu: int, tile_k: int) -> Schedule:
    k = taylor_batch_e2e_precomp_fp16_csr_tiled_cpu_kernel.specialize(
        tile_mu=int(tile_mu), tile_k=int(tile_k)
    )
    return (
        Schedule(k, target="c").parallel(k.t).unroll(k.lm).simd(k.ki).with_host_isa()
    )


def _build_b_e2e_fp16_tail_tiled_sched(tile_k: int) -> Schedule:
    k = taylor_batch_e2e_precomp_fp16_csr_tail_tiled_cpu_kernel.specialize(
        tile_k=int(tile_k)
    )
    return Schedule(k, target="c").parallel(k.t).simd(k.ki).with_host_isa()


def _build_b_e2e_merge_tiled_sched(dt: np.dtype[Any], tile_k: int) -> Schedule:
    k = taylor_batch_e2e_merge_tiled_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, tile_k=int(tile_k)
    )
    return Schedule(k, target="c").parallel(k.sl).simd(k.ki).with_host_isa()


def _build_b_e2e_split_z_tiled_sched(dt: np.dtype[Any], tile_k: int) -> Schedule:
    k = taylor_batch_e2e_split_z_tiled_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, tile_k=int(tile_k)
    )
    return Schedule(k, target="c").parallel(k.t).simd(k.ki).with_host_isa()


def _build_b_e2e_split_y_tiled_sched(dt: np.dtype[Any], tile_k: int) -> Schedule:
    k = taylor_batch_e2e_split_y_tiled_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, tile_k=int(tile_k)
    )
    return Schedule(k, target="c").parallel(k.t).simd(k.ki).with_host_isa()


def _build_b_e2t_az_tiled_sched(dt: np.dtype[Any], tile_k: int) -> Schedule:
    k = taylor_batch_e2t_azimuthal_tiled_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, tile_k=int(tile_k), max_m=32
    )
    return (
        Schedule(k, target="c").parallel(k.b).simd(k.ki).simd(k.ki2).with_host_isa()
    )


def _build_b_e2t_rad_tiled_sched(dt: np.dtype[Any], tile_k: int) -> Schedule:
    k = taylor_batch_e2t_radial_cone_tiled_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, tile_k=int(tile_k)
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.ki).with_host_isa()


def _build_b_dense_matvec_tiled_sched(
    dt: np.dtype[Any], tile_k: int, accumulate: bool
) -> Schedule:
    k = taylor_batch_dense_matvec_tiled_cpu_kernel.specialize(
        T_val_b=dt,
        T_mat_b=dt,
        T_out_b=dt,
        tile_k=int(tile_k),
        accumulate=bool(accumulate),
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.ki).with_host_isa()


def _build_b_svd_m2l_tiled_sched(dt: np.dtype[Any], tile_k: int) -> Schedule:
    k = taylor_batch_svd_m2l_csr_tiled_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, tile_k=int(tile_k)
    )
    return Schedule(k, target="c").parallel(k.t).simd(k.ki).with_host_isa()


def _build_b_parity_matvec_tiled_sched(
    val_dt: np.dtype[Any], out_dt: np.dtype[Any], tile_k: int, accumulate: bool
) -> Schedule:
    k = taylor_batch_parity_matvec_tiled_cpu_kernel.specialize(
        T_val_b=val_dt,
        T_mat_b=val_dt,
        T_out_b=out_dt,
        tile_k=int(tile_k),
        accumulate=bool(accumulate),
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.ki).with_host_isa()


def _build_b_parity_matvec_bscale_tiled_sched(
    val_dt: np.dtype[Any], out_dt: np.dtype[Any], tile_k: int
) -> Schedule:
    k = taylor_batch_parity_matvec_bscale_tiled_cpu_kernel.specialize(
        T_val_b=val_dt, T_mat_b=val_dt, T_out_b=out_dt, tile_k=int(tile_k)
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.ki).with_host_isa()


def _build_b_octant_butterfly_tiled_sched(
    val_dt: np.dtype[Any], out_dt: np.dtype[Any], tile_k: int, accumulate: bool
) -> Schedule:
    k = taylor_batch_octant_butterfly_tiled_cpu_kernel.specialize(
        T_val_b=val_dt,
        T_mat_b=val_dt,
        T_out_b=out_dt,
        tile_k=int(tile_k),
        accumulate=bool(accumulate),
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.ki).with_host_isa()


def _build_b_orbit_pack_tiled_sched(dt: np.dtype[Any], tile_k: int) -> Schedule:
    k = taylor_batch_orbit_pack_tiled_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, tile_k=int(tile_k)
    )
    return Schedule(k, target="c").parallel(k.p).simd(k.ki).with_host_isa()


def _build_b_orbit_apply_tiled_sched(
    dt: np.dtype[Any], tile_p: int, tile_h: int, tile_k: int
) -> Schedule:
    k = taylor_batch_orbit_apply_tiled_cpu_kernel.specialize(
        T_val_b=dt,
        T_mat_b=dt,
        T_out_b=dt,
        tile_p=int(tile_p),
        tile_h=int(tile_h),
        tile_k=int(tile_k),
    )
    return (
        Schedule(k, target="c")
        .parallel(k.g)
        .unroll(k.pi)
        .unroll(k.lh)
        .simd(k.ki)
        .with_host_isa()
    )


def _build_b_orbit_apply_tail_tiled_sched(
    dt: np.dtype[Any], tile_k: int
) -> Schedule:
    k = taylor_batch_orbit_apply_tail_tiled_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, tile_k=int(tile_k)
    )
    return Schedule(k, target="c").parallel(k.p).simd(k.ki).with_host_isa()


def _build_b_svd_proj_tiled_sched(
    dt: np.dtype[Any], tile_p: int, tile_r: int, tile_k: int
) -> Schedule:
    k = taylor_batch_svd_proj_tiled_cpu_kernel.specialize(
        T_val_b=dt,
        T_mat_b=dt,
        T_out_b=dt,
        tile_p=int(tile_p),
        tile_r=int(tile_r),
        tile_k=int(tile_k),
    )
    return (
        Schedule(k, target="c")
        .parallel(k.g)
        .unroll(k.pi)
        .unroll(k.lr)
        .simd(k.ki)
        .with_host_isa()
    )


def _build_b_svd_proj_tail_tiled_sched(dt: np.dtype[Any], tile_k: int) -> Schedule:
    k = taylor_batch_svd_proj_tail_tiled_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, tile_k=int(tile_k)
    )
    return Schedule(k, target="c").parallel(k.p).simd(k.ki).with_host_isa()


def _build_b_stream_step_tiled_sched(
    dt: np.dtype[Any], tile_p: int, tile_h: int, tile_k: int, accumulate: bool
) -> Schedule:
    k = taylor_batch_stream_step_tiled_cpu_kernel.specialize(
        T_val_b=dt,
        T_mat_b=dt,
        T_out_b=dt,
        tile_p=int(tile_p),
        tile_h=int(tile_h),
        tile_k=int(tile_k),
        accumulate=bool(accumulate),
    )
    return (
        Schedule(k, target="c")
        .parallel(k.g)
        .unroll(k.pi)
        .unroll(k.lh)
        .simd(k.ki)
        .with_host_isa()
    )


def _build_b_stream_step_tail_tiled_sched(
    dt: np.dtype[Any], tile_k: int, accumulate: bool
) -> Schedule:
    k = taylor_batch_stream_step_tail_tiled_cpu_kernel.specialize(
        T_val_b=dt,
        T_mat_b=dt,
        T_out_b=dt,
        tile_k=int(tile_k),
        accumulate=bool(accumulate),
    )
    return Schedule(k, target="c").parallel(k.p).simd(k.ki).with_host_isa()


def _build_b_compressed_list1_tiled_sched(
    dt: np.dtype[Any], tile_h: int, tile_k: int
) -> Schedule:
    k = taylor_batch_compressed_list1_csr_tiled_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, tile_h=int(tile_h), tile_k=int(tile_k)
    )
    return (
        Schedule(k, target="c")
        .parallel(k.ti)
        .unroll(k.lh)
        .simd(k.ki)
        .with_host_isa()
    )


def _build_b_compressed_list1_tail_tiled_sched(
    dt: np.dtype[Any], tile_k: int
) -> Schedule:
    k = taylor_batch_compressed_list1_csr_tail_tiled_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, tile_k=int(tile_k)
    )
    return Schedule(k, target="c").parallel(k.ti).simd(k.ki).with_host_isa()


# --- Generic fallback schedules ---


def _build_b_p2m_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_p2m_cpu_kernel.specialize(T_val_b=dt, T_mat_b=dt, T_out_b=dt)
    return Schedule(k, target="c").parallel(k.b).simd(k.k).with_host_isa()


def _build_b_wh_fwd_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_octant_wh_fwd_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt
    )
    return Schedule(k, target="c").parallel(k.p).simd(k.r).with_host_isa()


def _build_b_m2m_sched(dt: np.dtype[Any], accumulate: bool) -> Schedule:
    k = taylor_batch_m2m_apply_wh_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, accumulate=bool(accumulate)
    )
    return Schedule(k, target="c").parallel(k.p).simd(k.r).with_host_isa()


def _build_b_l2l_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_l2l_apply_wh_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt
    )
    return Schedule(k, target="c").parallel(k.p).simd(k.r).with_host_isa()


def _build_b_wh_bwd_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_octant_wh_bwd_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt
    )
    return Schedule(k, target="c").parallel(k.i).simd(k.r).with_host_isa()


def _build_b_l2p_sched(dt: np.dtype[Any], accumulate: bool) -> Schedule:
    k = taylor_batch_l2p_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, accumulate=bool(accumulate)
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.k).with_host_isa()


def _build_b_sparse_sched(dt: np.dtype[Any], accumulate: bool) -> Schedule:
    k = taylor_batch_sparse_apply_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, accumulate=bool(accumulate)
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.k).with_host_isa()


def _build_b_t2e_rad_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_t2e_radial_cone_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.k).with_host_isa()


def _build_b_t2e_az_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_t2e_azimuthal_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.k).simd(k.k2).with_host_isa()


def _build_b_e2e_precomp_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_e2e_precomp_csr_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt
    )
    return Schedule(k, target="c").parallel(k.t).simd(k.k).with_host_isa()


def _build_b_e2e_fp16_sched() -> Schedule:
    k = taylor_batch_e2e_precomp_fp16_csr_cpu_kernel
    return Schedule(k, target="c").parallel(k.t).simd(k.k).with_host_isa()


def _build_b_monopole_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_monopole_csr_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt
    )
    return Schedule(k, target="c").parallel(k.t).simd(k.k).with_host_isa()


def _build_b_e2e_merge_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_e2e_merge_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt
    )
    return Schedule(k, target="c").parallel(k.sl).simd(k.k).with_host_isa()


def _build_b_e2e_split_z_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_e2e_split_z_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt
    )
    return Schedule(k, target="c").parallel(k.t).simd(k.k).with_host_isa()


def _build_b_e2e_split_y_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_e2e_split_y_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt
    )
    return Schedule(k, target="c").parallel(k.t).simd(k.k).with_host_isa()


def _build_b_e2t_az_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_e2t_azimuthal_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.k).simd(k.k2).with_host_isa()


def _build_b_e2t_rad_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_e2t_radial_cone_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.k).with_host_isa()


def _build_b_dense_matvec_sched(dt: np.dtype[Any], accumulate: bool) -> Schedule:
    k = taylor_batch_dense_matvec_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, accumulate=bool(accumulate)
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.k).with_host_isa()


def _build_b_svd_m2l_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_svd_m2l_csr_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt
    )
    return Schedule(k, target="c").parallel(k.t).simd(k.k).with_host_isa()


def _build_b_list34_sched(dt: np.dtype[Any], accumulate: bool) -> Schedule:
    k = taylor_batch_list34_csr_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, accumulate=bool(accumulate)
    )
    return Schedule(k, target="c").parallel(k.t).simd(k.k).with_host_isa()


def _build_b_parity_matvec_sched(
    val_dt: np.dtype[Any], out_dt: np.dtype[Any], accumulate: bool
) -> Schedule:
    k = taylor_batch_parity_matvec_cpu_kernel.specialize(
        T_val_b=val_dt, T_mat_b=val_dt, T_out_b=out_dt, accumulate=bool(accumulate)
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.k).with_host_isa()


def _build_b_parity_matvec_bscale_sched(
    val_dt: np.dtype[Any], out_dt: np.dtype[Any]
) -> Schedule:
    k = taylor_batch_parity_matvec_box_scale_cpu_kernel.specialize(
        T_val_b=val_dt, T_mat_b=val_dt, T_out_b=out_dt
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.k).with_host_isa()


def _build_b_octant_butterfly_sched(
    val_dt: np.dtype[Any], out_dt: np.dtype[Any], accumulate: bool
) -> Schedule:
    k = taylor_batch_octant_butterfly_scatter_cpu_kernel.specialize(
        T_val_b=val_dt, T_mat_b=val_dt, T_out_b=out_dt, accumulate=bool(accumulate)
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.k).with_host_isa()


def _build_b_box_disp_mass_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_box_disp_mass_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.k).with_host_isa()


def _build_b_add_disp_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_add_disp_cpu_kernel.specialize(T_val_b=dt, T_out_b=dt)
    return Schedule(k, target="c").parallel(k.ti).simd(k.k).with_host_isa()


def _build_b_compressed_list1_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_compressed_list1_csr_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt
    )
    return Schedule(k, target="c").parallel(k.ti).simd(k.k).with_host_isa()


def _build_b_stream_step_sched(dt: np.dtype[Any], accumulate: bool) -> Schedule:
    k = taylor_batch_stream_step_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, accumulate=bool(accumulate)
    )
    return Schedule(k, target="c").parallel(k.p).simd(k.k).with_host_isa()


def _build_b_orbit_pack_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_orbit_pack_src_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt
    )
    return Schedule(k, target="c").parallel(k.p).simd(k.k).with_host_isa()


def _build_b_orbit_apply_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_orbit_apply_scatter_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt
    )
    return Schedule(k, target="c").parallel(k.p).simd(k.k).with_host_isa()


def _build_b_svd_proj_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_svd_proj_cpu_kernel.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt
    )
    return Schedule(k, target="c").parallel(k.p).simd(k.k).with_host_isa()


def all_taylor_batch_native_c_schedules(
    dtype: Any = np.float64,
) -> tuple[Schedule, ...]:
    """Return all batched Native-C ``Schedule`` objects for ISL verification."""
    dt = np.dtype(dtype)
    tk = 16 if dt == np.dtype(np.float32) else 8
    tp, th = _list1_tile_ph(dt, tk)
    return (
        _build_b_pack_lead_perm_sched(dt),
        _build_b_pack_lead_sched(dt),
        _build_b_pack_trail_perm_sched(dt),
        _build_b_unpack_lead_perm_sched(dt),
        _build_b_unpack_lead_sched(dt),
        _build_b_gather_k_major_sched(dt),
        _build_b_extract_k_minor_sched(dt, False),
        _build_b_extract_k_minor_sched(dt, True),
        _build_b_gather_weights_sched(dt),
        _build_b_scatter_pot_sched(dt),
        # Register-tiled schedules
        _build_b_p2m_tiled_sched(dt, tk),
        _build_b_m2m_tiled_sched(dt, tk, False),
        _build_b_m2m_tiled_sched(dt, tk, True),
        _build_b_l2p_tiled_sched(dt, tk, False),
        _build_b_l2p_tiled_sched(dt, tk, True),
        _build_b_sparse_tiled_sched(dt, tk, False),
        _build_b_sparse_tiled_sched(dt, tk, True),
        _build_b_t2e_rad_tiled_sched(dt, tk),
        _build_b_t2e_az_tiled_sched(dt, 4, tk),
        _build_b_t2e_az_k_tiled_sched(dt, tk),
        _build_b_e2e_precomp_tiled_sched(dt, 8, tk),
        _build_b_e2e_precomp_tail_tiled_sched(dt, tk),
        _build_b_e2e_fp16_tiled_sched(8, 16),
        _build_b_e2e_fp16_tail_tiled_sched(16),
        _build_b_e2e_merge_tiled_sched(dt, tk),
        _build_b_e2e_split_z_tiled_sched(dt, tk),
        _build_b_e2e_split_y_tiled_sched(dt, tk),
        _build_b_e2t_az_tiled_sched(dt, tk),
        _build_b_e2t_rad_tiled_sched(dt, tk),
        _build_b_dense_matvec_tiled_sched(dt, tk, False),
        _build_b_dense_matvec_tiled_sched(dt, tk, True),
        _build_b_svd_m2l_tiled_sched(dt, tk),
        _build_b_parity_matvec_tiled_sched(dt, dt, tk, False),
        _build_b_parity_matvec_tiled_sched(dt, dt, tk, True),
        _build_b_parity_matvec_bscale_tiled_sched(dt, dt, tk),
        _build_b_octant_butterfly_tiled_sched(dt, dt, tk, False),
        _build_b_octant_butterfly_tiled_sched(dt, dt, tk, True),
        _build_b_orbit_pack_tiled_sched(dt, tk),
        _build_b_orbit_apply_tiled_sched(dt, tp, th, tk),
        _build_b_orbit_apply_tail_tiled_sched(dt, tk),
        _build_b_svd_proj_tiled_sched(dt, tp, th, tk),
        _build_b_svd_proj_tail_tiled_sched(dt, tk),
        _build_b_stream_step_tiled_sched(dt, tp, th, tk, False),
        _build_b_stream_step_tiled_sched(dt, tp, th, tk, True),
        _build_b_stream_step_tail_tiled_sched(dt, tk, False),
        _build_b_stream_step_tail_tiled_sched(dt, tk, True),
        _build_b_compressed_list1_tiled_sched(dt, 8, tk),
        _build_b_compressed_list1_tail_tiled_sched(dt, tk),
        # Generic fallback schedules
        _build_b_p2m_sched(dt),
        _build_b_wh_fwd_sched(dt),
        _build_b_m2m_sched(dt, False),
        _build_b_m2m_sched(dt, True),
        _build_b_l2l_sched(dt),
        _build_b_wh_bwd_sched(dt),
        _build_b_l2p_sched(dt, False),
        _build_b_l2p_sched(dt, True),
        _build_b_sparse_sched(dt, False),
        _build_b_sparse_sched(dt, True),
        _build_b_t2e_rad_sched(dt),
        _build_b_t2e_az_sched(dt),
        _build_b_e2e_precomp_sched(dt),
        _build_b_e2e_fp16_sched(),
        _build_b_monopole_sched(dt),
        _build_b_e2e_merge_sched(dt),
        _build_b_e2e_split_z_sched(dt),
        _build_b_e2e_split_y_sched(dt),
        _build_b_e2t_az_sched(dt),
        _build_b_e2t_rad_sched(dt),
        _build_b_dense_matvec_sched(dt, False),
        _build_b_dense_matvec_sched(dt, True),
        _build_b_svd_m2l_sched(dt),
        _build_b_list34_sched(dt, False),
        _build_b_list34_sched(dt, True),
        _build_b_parity_matvec_sched(dt, dt, False),
        _build_b_parity_matvec_sched(dt, dt, True),
        _build_b_parity_matvec_bscale_sched(dt, dt),
        _build_b_octant_butterfly_sched(dt, dt, False),
        _build_b_octant_butterfly_sched(dt, dt, True),
        _build_b_box_disp_mass_sched(dt),
        _build_b_add_disp_sched(dt),
        _build_b_compressed_list1_sched(dt),
        _build_b_stream_step_sched(dt, False),
        _build_b_stream_step_sched(dt, True),
        _build_b_orbit_pack_sched(dt),
        _build_b_orbit_apply_sched(dt),
        _build_b_svd_proj_sched(dt),
    )


# --- Cached compiled kernels ---


@lru_cache(maxsize=8)
def _b_pack_lead_perm_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_b_pack_lead_perm_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _b_pack_lead_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_b_pack_lead_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _b_pack_trail_perm_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_pack_trail_perm_sched(np.dtype(dt_str))
    )


@lru_cache(maxsize=8)
def _b_unpack_lead_perm_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_unpack_lead_perm_sched(np.dtype(dt_str))
    )


@lru_cache(maxsize=8)
def _b_unpack_lead_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_b_unpack_lead_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _b_gather_k_major_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_b_gather_k_major_sched(np.dtype(dt_str)))


@lru_cache(maxsize=16)
def _b_extract_k_minor_knl(dt_str: str, with_scale: bool) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_extract_k_minor_sched(np.dtype(dt_str), bool(with_scale))
    )


@lru_cache(maxsize=8)
def _b_gather_weights_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_b_gather_weights_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _b_scatter_pot_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_b_scatter_pot_sched(np.dtype(dt_str)))


@lru_cache(maxsize=24)
def _b_p2m_tiled_knl(dt_str: str, tile_k: int) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_p2m_tiled_sched(np.dtype(dt_str), int(tile_k))
    )


@lru_cache(maxsize=48)
def _b_m2m_tiled_knl(dt_str: str, tile_k: int, accumulate: bool) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_m2m_tiled_sched(np.dtype(dt_str), int(tile_k), bool(accumulate))
    )


@lru_cache(maxsize=48)
def _b_l2p_tiled_knl(dt_str: str, tile_k: int, accumulate: bool) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_l2p_tiled_sched(np.dtype(dt_str), int(tile_k), bool(accumulate))
    )


@lru_cache(maxsize=48)
def _b_sparse_tiled_knl(dt_str: str, tile_k: int, accumulate: bool) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_sparse_tiled_sched(np.dtype(dt_str), int(tile_k), bool(accumulate))
    )


@lru_cache(maxsize=24)
def _b_t2e_rad_tiled_knl(dt_str: str, tile_k: int) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_t2e_rad_tiled_sched(np.dtype(dt_str), int(tile_k))
    )


@lru_cache(maxsize=24)
def _b_t2e_az_tiled_knl(dt_str: str, tile_b: int, tile_k: int) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_t2e_az_tiled_sched(np.dtype(dt_str), int(tile_b), int(tile_k))
    )


@lru_cache(maxsize=24)
def _b_t2e_az_k_tiled_knl(dt_str: str, tile_k: int) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_t2e_az_k_tiled_sched(np.dtype(dt_str), int(tile_k))
    )


@lru_cache(maxsize=24)
def _b_e2e_precomp_tiled_knl(
    dt_str: str, tile_mu: int, tile_k: int
) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_e2e_precomp_tiled_sched(np.dtype(dt_str), int(tile_mu), int(tile_k))
    )


@lru_cache(maxsize=24)
def _b_e2e_precomp_tail_tiled_knl(dt_str: str, tile_k: int) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_e2e_precomp_tail_tiled_sched(np.dtype(dt_str), int(tile_k))
    )


@lru_cache(maxsize=12)
def _b_e2e_fp16_tiled_knl(tile_mu: int, tile_k: int) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_e2e_fp16_tiled_sched(int(tile_mu), int(tile_k))
    )


@lru_cache(maxsize=12)
def _b_e2e_fp16_tail_tiled_knl(tile_k: int) -> NativeCKernel:
    return compile_native_c_schedule(_build_b_e2e_fp16_tail_tiled_sched(int(tile_k)))


@lru_cache(maxsize=24)
def _b_e2e_merge_tiled_knl(dt_str: str, tile_k: int) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_e2e_merge_tiled_sched(np.dtype(dt_str), int(tile_k))
    )


@lru_cache(maxsize=24)
def _b_e2e_split_z_tiled_knl(dt_str: str, tile_k: int) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_e2e_split_z_tiled_sched(np.dtype(dt_str), int(tile_k))
    )


@lru_cache(maxsize=24)
def _b_e2e_split_y_tiled_knl(dt_str: str, tile_k: int) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_e2e_split_y_tiled_sched(np.dtype(dt_str), int(tile_k))
    )


@lru_cache(maxsize=24)
def _b_e2t_az_tiled_knl(dt_str: str, tile_k: int) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_e2t_az_tiled_sched(np.dtype(dt_str), int(tile_k))
    )


@lru_cache(maxsize=24)
def _b_e2t_rad_tiled_knl(dt_str: str, tile_k: int) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_e2t_rad_tiled_sched(np.dtype(dt_str), int(tile_k))
    )


@lru_cache(maxsize=48)
def _b_dense_matvec_tiled_knl(
    dt_str: str, tile_k: int, accumulate: bool
) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_dense_matvec_tiled_sched(
            np.dtype(dt_str), int(tile_k), bool(accumulate)
        )
    )


@lru_cache(maxsize=24)
def _b_svd_m2l_tiled_knl(dt_str: str, tile_k: int) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_svd_m2l_tiled_sched(np.dtype(dt_str), int(tile_k))
    )


@lru_cache(maxsize=64)
def _b_parity_matvec_tiled_knl(
    val_dt_str: str, out_dt_str: str, tile_k: int, accumulate: bool
) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_parity_matvec_tiled_sched(
            np.dtype(val_dt_str), np.dtype(out_dt_str), int(tile_k), bool(accumulate)
        )
    )


@lru_cache(maxsize=32)
def _b_parity_matvec_bscale_tiled_knl(
    val_dt_str: str, out_dt_str: str, tile_k: int
) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_parity_matvec_bscale_tiled_sched(
            np.dtype(val_dt_str), np.dtype(out_dt_str), int(tile_k)
        )
    )


@lru_cache(maxsize=64)
def _b_octant_butterfly_tiled_knl(
    val_dt_str: str, out_dt_str: str, tile_k: int, accumulate: bool
) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_octant_butterfly_tiled_sched(
            np.dtype(val_dt_str), np.dtype(out_dt_str), int(tile_k), bool(accumulate)
        )
    )


@lru_cache(maxsize=24)
def _b_orbit_pack_tiled_knl(dt_str: str, tile_k: int) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_orbit_pack_tiled_sched(np.dtype(dt_str), int(tile_k))
    )


@lru_cache(maxsize=32)
def _b_orbit_apply_tiled_knl(
    dt_str: str, tile_p: int, tile_h: int, tile_k: int
) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_orbit_apply_tiled_sched(
            np.dtype(dt_str), int(tile_p), int(tile_h), int(tile_k)
        )
    )


@lru_cache(maxsize=24)
def _b_orbit_apply_tail_tiled_knl(dt_str: str, tile_k: int) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_orbit_apply_tail_tiled_sched(np.dtype(dt_str), int(tile_k))
    )


@lru_cache(maxsize=32)
def _b_svd_proj_tiled_knl(
    dt_str: str, tile_p: int, tile_r: int, tile_k: int
) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_svd_proj_tiled_sched(
            np.dtype(dt_str), int(tile_p), int(tile_r), int(tile_k)
        )
    )


@lru_cache(maxsize=24)
def _b_svd_proj_tail_tiled_knl(dt_str: str, tile_k: int) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_svd_proj_tail_tiled_sched(np.dtype(dt_str), int(tile_k))
    )


@lru_cache(maxsize=48)
def _b_stream_step_tiled_knl(
    dt_str: str, tile_p: int, tile_h: int, tile_k: int, accumulate: bool
) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_stream_step_tiled_sched(
            np.dtype(dt_str), int(tile_p), int(tile_h), int(tile_k), bool(accumulate)
        )
    )


@lru_cache(maxsize=48)
def _b_stream_step_tail_tiled_knl(
    dt_str: str, tile_k: int, accumulate: bool
) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_stream_step_tail_tiled_sched(
            np.dtype(dt_str), int(tile_k), bool(accumulate)
        )
    )


@lru_cache(maxsize=24)
def _b_compressed_list1_tiled_knl(
    dt_str: str, tile_h: int, tile_k: int
) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_compressed_list1_tiled_sched(
            np.dtype(dt_str), int(tile_h), int(tile_k)
        )
    )


@lru_cache(maxsize=24)
def _b_compressed_list1_tail_tiled_knl(dt_str: str, tile_k: int) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_compressed_list1_tail_tiled_sched(np.dtype(dt_str), int(tile_k))
    )


# --- Generic cached kernels ---


@lru_cache(maxsize=8)
def _b_p2m_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_b_p2m_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _b_wh_fwd_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_b_wh_fwd_sched(np.dtype(dt_str)))


@lru_cache(maxsize=16)
def _b_m2m_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_m2m_sched(np.dtype(dt_str), bool(accumulate))
    )


@lru_cache(maxsize=8)
def _b_l2l_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_b_l2l_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _b_wh_bwd_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_b_wh_bwd_sched(np.dtype(dt_str)))


@lru_cache(maxsize=16)
def _b_l2p_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_l2p_sched(np.dtype(dt_str), bool(accumulate))
    )


@lru_cache(maxsize=16)
def _b_sparse_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_sparse_sched(np.dtype(dt_str), bool(accumulate))
    )


@lru_cache(maxsize=8)
def _b_t2e_rad_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_b_t2e_rad_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _b_t2e_az_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_b_t2e_az_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _b_e2e_precomp_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_b_e2e_precomp_sched(np.dtype(dt_str)))


@lru_cache(maxsize=4)
def _b_e2e_fp16_knl() -> NativeCKernel:
    return compile_native_c_schedule(_build_b_e2e_fp16_sched())


@lru_cache(maxsize=8)
def _b_monopole_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_b_monopole_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _b_e2e_merge_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_b_e2e_merge_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _b_e2e_split_z_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_b_e2e_split_z_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _b_e2e_split_y_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_b_e2e_split_y_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _b_e2t_az_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_b_e2t_az_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _b_e2t_rad_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_b_e2t_rad_sched(np.dtype(dt_str)))


@lru_cache(maxsize=16)
def _b_dense_matvec_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_dense_matvec_sched(np.dtype(dt_str), bool(accumulate))
    )


@lru_cache(maxsize=8)
def _b_svd_m2l_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_b_svd_m2l_sched(np.dtype(dt_str)))


@lru_cache(maxsize=16)
def _b_list34_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_list34_sched(np.dtype(dt_str), bool(accumulate))
    )


@lru_cache(maxsize=32)
def _b_parity_matvec_knl(
    val_dt_str: str, out_dt_str: str, accumulate: bool
) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_parity_matvec_sched(
            np.dtype(val_dt_str), np.dtype(out_dt_str), bool(accumulate)
        )
    )


@lru_cache(maxsize=16)
def _b_parity_matvec_bscale_knl(val_dt_str: str, out_dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_parity_matvec_bscale_sched(
            np.dtype(val_dt_str), np.dtype(out_dt_str)
        )
    )


@lru_cache(maxsize=16)
def _b_octant_butterfly_knl(
    val_dt_str: str, out_dt_str: str, accumulate: bool
) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_octant_butterfly_sched(
            np.dtype(val_dt_str), np.dtype(out_dt_str), bool(accumulate)
        )
    )


@lru_cache(maxsize=8)
def _b_box_disp_mass_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_b_box_disp_mass_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _b_add_disp_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_b_add_disp_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _b_compressed_list1_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_compressed_list1_sched(np.dtype(dt_str))
    )


@lru_cache(maxsize=16)
def _b_stream_step_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_b_stream_step_sched(np.dtype(dt_str), bool(accumulate))
    )


@lru_cache(maxsize=8)
def _b_orbit_pack_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_b_orbit_pack_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _b_orbit_apply_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_b_orbit_apply_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _b_svd_proj_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_b_svd_proj_sched(np.dtype(dt_str)))


def clear_taylor_batch_native_c_cache() -> None:
    """Clear all cached compiled batched Native-C schedules in :mod:`taylor_m2l`."""
    for obj in globals().values():
        cc = getattr(obj, "cache_clear", None)
        if callable(cc):
            cc()


# ---------------------------------------------------------------------------
# 7. Cached Transposed Static Table Helpers (Zero Per-Solve Overhead)
# ---------------------------------------------------------------------------


def _cached_transpose_2d(owner: Any, attr: str, arr: np.ndarray) -> np.ndarray:
    """Cache C-contiguous 2D transpose on *owner* under *attr*."""
    cached = getattr(owner, attr, None)
    if cached is not None:
        return cached
    out = np.ascontiguousarray(arr.T)
    with contextlib.suppress(Exception):
        object.__setattr__(owner, attr, out)
    return out


def _cached_transpose_last2(owner: Any, attr: str, arr: np.ndarray) -> np.ndarray:
    """Cache C-contiguous transpose of the last two axes of a 3D array."""
    cached = getattr(owner, attr, None)
    if cached is not None:
        return cached
    out = np.ascontiguousarray(np.swapaxes(arr, -1, -2))
    with contextlib.suppress(Exception):
        object.__setattr__(owner, attr, out)
    return out


# ---------------------------------------------------------------------------
# 8. Dispatch Helpers (Tiled vs Generic)
# ---------------------------------------------------------------------------


def _dispatch_orbit_apply(
    x_pack: np.ndarray,
    t_orb: np.ndarray,
    t_sgn: np.ndarray,
    tbox_idx: np.ndarray,
    u_view: np.ndarray,
    *,
    dt: np.dtype[Any],
    n_rhs: int,
) -> None:
    """Dispatch register-tiled ``(tile_p, tile_h, tile_k)`` or generic orbit GEMM."""
    n_p = int(tbox_idx.size)
    n_tgt = int(t_orb.shape[1])
    if n_p == 0 or n_tgt == 0:
        return
    dt_str = dt.str
    if not _is_tiled_k(n_rhs):
        _b_orbit_apply_knl(dt_str)(
            x_packed=x_pack,
            t_orb=t_orb,
            tgt_sgn=t_sgn,
            tbox_idx=tbox_idx,
            u_h=u_view,
        )
        return
    tp, th = _list1_tile_ph(dt, n_rhs)
    n_g = n_p // tp
    p_main = n_g * tp
    n_gh = n_tgt // th
    h_main = n_gh * th
    h_rem = n_tgt - h_main
    tail_knl = _b_orbit_apply_tail_tiled_knl(dt_str, n_rhs)
    if n_g > 0 and n_gh > 0:
        _b_orbit_apply_tiled_knl(dt_str, tp, th, n_rhs)(
            n_gh=n_gh,
            x_packed=x_pack[:p_main].reshape(n_g, tp, x_pack.shape[1], n_rhs),
            t_orb=t_orb,
            tgt_sgn=t_sgn,
            tbox_idx=tbox_idx[:p_main].reshape(n_g, tp),
            u_h=u_view,
        )
        if h_rem > 0:
            tail_knl(
                n_h=h_rem,
                h_offset=h_main,
                x_packed=x_pack[:p_main],
                t_orb=t_orb,
                tgt_sgn=t_sgn,
                tbox_idx=tbox_idx[:p_main],
                u_h=u_view,
            )
        if p_main < n_p:
            tail_knl(
                n_h=n_tgt,
                h_offset=0,
                x_packed=x_pack[p_main:],
                t_orb=t_orb,
                tgt_sgn=t_sgn,
                tbox_idx=tbox_idx[p_main:],
                u_h=u_view,
            )
    else:
        tail_knl(
            n_h=n_tgt,
            h_offset=0,
            x_packed=x_pack,
            t_orb=t_orb,
            tgt_sgn=t_sgn,
            tbox_idx=tbox_idx,
            u_h=u_view,
        )


def _dispatch_svd_proj(
    x_pack: np.ndarray,
    u_mat: np.ndarray,
    tmp_b: np.ndarray,
    *,
    dt: np.dtype[Any],
    n_rhs: int,
) -> None:
    """Dispatch register-tiled ``(tile_p, tile_r, tile_k)`` or generic SVD proj."""
    n_p = int(tmp_b.shape[0])
    rank_o = int(u_mat.shape[1])
    if n_p == 0 or rank_o == 0:
        return
    dt_str = dt.str
    if not _is_tiled_k(n_rhs):
        _b_svd_proj_knl(dt_str)(x_packed=x_pack, u_mat=u_mat, tmp=tmp_b)
        return
    tp, tr = _list1_tile_ph(dt, n_rhs)
    n_g = n_p // tp
    p_main = n_g * tp
    n_gr = rank_o // tr
    r_main = n_gr * tr
    r_rem = rank_o - r_main
    tail_knl = _b_svd_proj_tail_tiled_knl(dt_str, n_rhs)
    if n_g > 0 and n_gr > 0:
        _b_svd_proj_tiled_knl(dt_str, tp, tr, n_rhs)(
            n_gr=n_gr,
            x_packed=x_pack[:p_main].reshape(n_g, tp, x_pack.shape[1], n_rhs),
            u_mat=u_mat,
            tmp=tmp_b[:p_main].reshape(n_g, tp, rank_o, n_rhs),
        )
        if r_rem > 0:
            tail_knl(
                n_r=r_rem,
                r_offset=r_main,
                x_packed=x_pack[:p_main],
                u_mat=u_mat,
                tmp=tmp_b[:p_main],
            )
        if p_main < n_p:
            tail_knl(
                n_r=rank_o,
                r_offset=0,
                x_packed=x_pack[p_main:],
                u_mat=u_mat,
                tmp=tmp_b[p_main:],
            )
    else:
        tail_knl(
            n_r=rank_o,
            r_offset=0,
            x_packed=x_pack,
            u_mat=u_mat,
            tmp=tmp_b,
        )


def _dispatch_stream_step(
    src_l2: np.ndarray,
    t_case: np.ndarray,
    sbox_idx: np.ndarray,
    tbox_idx: np.ndarray,
    scale: np.ndarray,
    u_view: np.ndarray,
    *,
    dt: np.dtype[Any],
    n_rhs: int,
    accumulate: bool,
) -> None:
    """Dispatch register-tiled ``(tile_p, tile_h, tile_k)`` or generic stream."""
    n_p = int(tbox_idx.size)
    n_tgt = int(t_case.shape[1])
    if n_p == 0 or n_tgt == 0:
        return
    dt_str = dt.str
    sc_arr = (
        scale
        if np.dtype(scale.dtype) == dt
        else np.ascontiguousarray(scale, dtype=dt)
    )
    if not _is_tiled_k(n_rhs):
        _b_stream_step_knl(dt_str, bool(accumulate))(
            src_l2=src_l2,
            t_case=t_case,
            sbox_idx=sbox_idx,
            tbox_idx=tbox_idx,
            scale=sc_arr,
            u_h=u_view,
        )
        return
    tp, th = _list1_tile_ph(dt, n_rhs)
    n_g = n_p // tp
    p_main = n_g * tp
    n_gh = n_tgt // th
    h_main = n_gh * th
    h_rem = n_tgt - h_main
    tail_knl = _b_stream_step_tail_tiled_knl(dt_str, n_rhs, bool(accumulate))
    if n_g > 0 and n_gh > 0:
        _b_stream_step_tiled_knl(dt_str, tp, th, n_rhs, bool(accumulate))(
            n_gh=n_gh,
            src_l2=src_l2,
            t_case=t_case,
            sbox_idx=sbox_idx[:p_main].reshape(n_g, tp),
            tbox_idx=tbox_idx[:p_main].reshape(n_g, tp),
            scale=sc_arr[:p_main].reshape(n_g, tp),
            u_h=u_view,
        )
        if h_rem > 0:
            tail_knl(
                n_h=h_rem,
                h_offset=h_main,
                src_l2=src_l2,
                t_case=t_case,
                sbox_idx=sbox_idx[:p_main],
                tbox_idx=tbox_idx[:p_main],
                scale=sc_arr[:p_main],
                u_h=u_view,
            )
        if p_main < n_p:
            tail_knl(
                n_h=n_tgt,
                h_offset=0,
                src_l2=src_l2,
                t_case=t_case,
                sbox_idx=sbox_idx[p_main:],
                tbox_idx=tbox_idx[p_main:],
                scale=sc_arr[p_main:],
                u_h=u_view,
            )
    else:
        tail_knl(
            n_h=n_tgt,
            h_offset=0,
            src_l2=src_l2,
            t_case=t_case,
            sbox_idx=sbox_idx,
            tbox_idx=tbox_idx,
            scale=sc_arr,
            u_h=u_view,
        )


# ---------------------------------------------------------------------------
# 9. Batched PDE-Conforming Native-C Executors
# ---------------------------------------------------------------------------


def _run_parity_matvec_batch_native_c(
    x: np.ndarray,
    pmat: Any,
    out: np.ndarray,
    *,
    src_idx: np.ndarray,
    dst_idx: np.ndarray,
    box_scale: np.ndarray | None = None,
    accumulate: bool = False,
    queue: Any = None,
) -> np.ndarray:
    """Apply parity-sparse matrix across ``K`` simultaneous RHSs in Native-C."""
    from volumential.fmm.pde_conforming._native_c import (
        _mirror_parity_mat,
        _ParityMatHost,
    )

    pm = (
        pmat if isinstance(pmat, _ParityMatHost) else _mirror_parity_mat(queue, pmat)
    )
    if src_idx.size == 0 or out.size == 0:
        return out
    x_arr = np.ascontiguousarray(x)
    s_idx = np.ascontiguousarray(src_idx, dtype=np.int32)
    d_idx = np.ascontiguousarray(dst_idx, dtype=np.int32)
    val_dt = np.dtype(pm.mat_vals.dtype)
    out_dt = np.dtype(out.dtype)
    n_rhs = int(out.shape[2])
    mv_rows = Rows(pm.mat_vals, offsets=pm.row_starts)
    ci_rows = Rows(pm.col_idx, offsets=pm.row_starts)
    if box_scale is not None:
        knl = (
            _b_parity_matvec_bscale_tiled_knl(val_dt.str, out_dt.str, n_rhs)
            if _is_tiled_k(n_rhs)
            else _b_parity_matvec_bscale_knl(val_dt.str, out_dt.str)
        )
        knl(
            x=x_arr,
            mat_vals=mv_rows,
            col_idx=ci_rows,
            src_idx=s_idx,
            dst_idx=d_idx,
            box_scale=np.ascontiguousarray(box_scale, dtype=val_dt),
            out=out,
        )
    else:
        knl = (
            _b_parity_matvec_tiled_knl(
                val_dt.str, out_dt.str, n_rhs, bool(accumulate)
            )
            if _is_tiled_k(n_rhs)
            else _b_parity_matvec_knl(val_dt.str, out_dt.str, bool(accumulate))
        )
        knl(
            x=x_arr,
            mat_vals=mv_rows,
            col_idx=ci_rows,
            src_idx=s_idx,
            dst_idx=d_idx,
            out=out,
        )
    return out


def encode_pde_src_modes_batch_native_c(
    pde_engine: Any,
    values_batch_tree: np.ndarray,
    *,
    is_weighted: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode ``(n_pts, K)`` densities into ``(n_act, n_src_raw/n_src, K)``."""
    from volumential._runtime.native_c_backend import per_box_unscale_native_c

    pde_engine._ensure_native_c_host_state()
    n_act = int(pde_engine.plan.n_active_boxes)
    n_rhs = int(values_batch_tree.shape[1])
    dt = np.dtype(pde_engine.dtype)
    dt_str = dt.str
    vals_arr = np.ascontiguousarray(values_batch_tree, dtype=dt)

    # Direct parallel gather (n_pts, K) -> (K, n_act, n_q) with zero transpose copy
    f_k_act = pde_engine._nc_scratch.get(
        "b_f_k_act", (n_rhs, n_act, pde_engine.n_q), dt
    )
    _b_gather_k_major_knl(dt_str)(
        src_weights=vals_arr,
        box_gidx=pde_engine._box_gidx_c_host,
        f_k_act=f_k_act,
    )
    if pde_engine._use_fp16_storage and n_act > 0:
        f_flat2 = packed(f_k_act.reshape(n_rhs * n_act, pde_engine.n_q), np.float32)
        bits_f, sc_f = per_box_rescale_native_c(f_flat2, temporary=True)
        f_k_act = per_box_unscale_native_c(
            bits_f,
            sc_f,
            out=temporary_for("decoded", f_flat2, f_flat2.shape, np.float32),
        ).reshape(n_rhs, n_act, pde_engine.n_q)
    f_nd = f_k_act.reshape(n_rhs * n_act, *((pde_engine.q,) * pde_engine.dim))
    cheb_nd = tensor_contract_nd_native_c(
        f_nd,
        (
            pde_engine._nc_c1d_weighted_host
            if is_weighted
            else pde_engine._nc_c1d_host
        ),
        empty=lambda axis, *spec: pde_engine._nc_scratch.get(f"b_{axis}", *spec),
    )
    cheb_k = cheb_nd.reshape(n_rhs, n_act, pde_engine.n_q)
    src_raw = pde_engine._nc_scratch.get(
        "b_src_raw", (n_act, pde_engine.n_src_raw, n_rhs), dt
    )
    if is_weighted:
        _b_extract_k_minor_knl(dt_str, True)(
            cheb_k=cheb_k,
            mode_flat_idx=pde_engine._nc_mode_flat_idx_host,
            box_scale=pde_engine._nc_act_inv_vol_dt_host,
            src_raw=src_raw,
        )
    else:
        _b_extract_k_minor_knl(dt_str, False)(
            cheb_k=cheb_k,
            mode_flat_idx=pde_engine._nc_mode_flat_idx_host,
            src_raw=src_raw,
        )
    if pde_engine._p_act_parity is None:
        return src_raw, src_raw
    src_act = pde_engine._nc_scratch.get(
        "b_src_act", (n_act, pde_engine.n_src, n_rhs), dt
    )
    br = pde_engine._get_box_range_host(n_act)
    _run_parity_matvec_batch_native_c(
        src_raw,
        pde_engine._p_act_parity,
        src_act,
        src_idx=br,
        dst_idx=br,
        accumulate=False,
        queue=pde_engine.wrangler.queue,
    )
    return src_raw, src_act


def decode_pde_u_h_batch_native_c(
    pde_engine: Any,
    u_h_batch: np.ndarray,
    pot_batch: np.ndarray,
    *,
    accumulate: bool,
    extra_tail_by_lev: dict[
        int, tuple[np.ndarray, Any, np.ndarray, np.ndarray | None]
    ]
    | None = None,
) -> None:
    """Decode batched ``u_H (n_tboxes, n_tgt_H, K)`` into ``pot_batch``."""
    pde_engine._ensure_native_c_host_state()
    om = pde_engine._oct_meta
    plan = pde_engine.plan
    q = pde_engine.wrangler.queue
    dt = np.dtype(pde_engine.dtype)
    out_dt = np.dtype(pot_batch.dtype)
    n_rhs = int(pot_batch.shape[1])
    bf_knl = (
        _b_octant_butterfly_tiled_knl(dt.str, out_dt.str, n_rhs, bool(accumulate))
        if _is_tiled_k(n_rhs)
        else _b_octant_butterfly_knl(dt.str, out_dt.str, bool(accumulate))
    )

    if pde_engine.is_homogeneous:
        assert pde_engine._V_H_oct_unit_dev is not None
        y_oct_h = pde_engine._nc_scratch.get(
            "b_y_oct_h", (plan.n_tboxes, om.n_par * om.n_oct, n_rhs), dt
        )
        br = pde_engine._get_box_range_host(plan.n_tboxes)
        _run_parity_matvec_batch_native_c(
            u_h_batch,
            pde_engine._V_H_oct_unit_dev,
            y_oct_h,
            src_idx=br,
            dst_idx=br,
            accumulate=False,
            queue=q,
        )
        if extra_tail_by_lev:
            for tail_in, tail_pmat, tgt_pos_h, _ in extra_tail_by_lev.values():
                n_lv = int(tgt_pos_h.size)
                _run_parity_matvec_batch_native_c(
                    tail_in,
                    tail_pmat,
                    y_oct_h,
                    src_idx=pde_engine._get_box_range_host(n_lv),
                    dst_idx=tgt_pos_h,
                    accumulate=True,
                    queue=q,
                )
        bf_knl(
            y_oct=y_oct_h.reshape(plan.n_tboxes, om.n_par, om.n_oct, n_rhs),
            node_oct_idx=om.node_oct_idx_host,
            node_par_signs=om.node_par_signs_host,
            tgt_gidx=pde_engine._tgt_gidx_c_host,
            pot=pot_batch,
        )
        return

    for lv in pde_engine._active_tgt_levels:
        if extra_tail_by_lev and lv in extra_tail_by_lev:
            tail_in, tail_pmat, tgt_pos_lv, tgt_gidx_lv = extra_tail_by_lev[lv]
        else:
            tail_in, tail_pmat = None, None
            tgt_pos_lv = pde_engine._nc_tgt_pos_by_lev_host[lv]
            tgt_gidx_lv = pde_engine._nc_tgt_gidx_by_lev_host[lv]
        assert tgt_gidx_lv is not None
        n_lv = int(tgt_pos_lv.size)
        y_oct_lv = pde_engine._nc_scratch.get(
            f"b_y_oct_lv_{lv}", (n_lv, om.n_par * om.n_oct, n_rhs), dt
        )
        br_lv = pde_engine._get_box_range_host(n_lv)
        _run_parity_matvec_batch_native_c(
            u_h_batch,
            pde_engine._V_H_oct_by_lev_dev[lv],
            y_oct_lv,
            src_idx=tgt_pos_lv,
            dst_idx=br_lv,
            accumulate=False,
            queue=q,
        )
        if tail_in is not None and tail_pmat is not None:
            _run_parity_matvec_batch_native_c(
                tail_in,
                tail_pmat,
                y_oct_lv,
                src_idx=br_lv,
                dst_idx=br_lv,
                accumulate=True,
                queue=q,
            )
        bf_knl(
            y_oct=y_oct_lv.reshape(n_lv, om.n_par, om.n_oct, n_rhs),
            node_oct_idx=om.node_oct_idx_host,
            node_par_signs=om.node_par_signs_host,
            tgt_gidx=tgt_gidx_lv,
            pot=pot_batch,
        )


def _maybe_add_disp_mass_batch_native_c(
    u_h: np.ndarray,
    n_tboxes: int,
    box_disp_mass: np.ndarray | None,
    csr_starts: np.ndarray | None,
    pair_sbox: np.ndarray | None,
    n_pairs: int,
) -> None:
    if box_disp_mass is None or n_pairs <= 0:
        return
    assert csr_starts is not None and pair_sbox is not None
    col0 = packed(u_h[:n_tboxes, 0, :])
    _b_add_disp_knl(np.dtype(u_h.dtype).str)(
        pair_sbox=Rows(
            np.ascontiguousarray(pair_sbox[:n_pairs], dtype=np.int32),
            offsets=np.ascontiguousarray(csr_starts, dtype=np.int32),
        ),
        box_disp_mass=np.ascontiguousarray(box_disp_mass, dtype=u_h.dtype),
        u_h_col0=col0,
    )
    u_h[:n_tboxes, 0, :] = col0


def _run_orbit_list1_batch_native_c(
    src_l2: np.ndarray,
    orbit_tables: Any,
    orbit_plan: Any,
    u_h: np.ndarray,
    *,
    queue: Any,
    box_disp_mass: np.ndarray | None,
    csr_starts: np.ndarray | None,
    pair_sbox: np.ndarray | None,
    n_pairs: int,
) -> np.ndarray:
    """Execute orbit-resident List 1 across ``K`` simultaneous RHSs."""
    from volumential.fmm.pde_conforming._native_c import (
        _get_orbit_plan_host,
        _get_orbit_tables_host,
        _unpack_fp16_col_scaled_knl,
    )

    if u_h.size == 0:
        return u_h
    val_dt = np.dtype(u_h.dtype)
    dt_str = val_dt.str
    n_src_val = int(src_l2.shape[1])
    n_tgt_val = int(u_h.shape[1])
    n_rhs = int(u_h.shape[2])
    ot = _get_orbit_tables_host(queue, orbit_tables)
    op = _get_orbit_plan_host(queue, orbit_plan)
    keep_pool(op.scratch)

    zero_array_native_c(u_h)
    if not op.steps_by_tgt_tf:
        return u_h

    src_sgn_lut, tgt_sgn_lut = ot.get_sign_luts(val_dt)
    pack_knl = (
        _b_orbit_pack_tiled_knl(dt_str, n_rhs)
        if _is_tiled_k(n_rhs)
        else _b_orbit_pack_knl(dt_str)
    )

    has_non_id_tf = any(tf_id != 0 for tf_id, _ in op.steps_by_tgt_tf)
    u_pi = op.scratch.get("b_u_pi", u_h.shape, val_dt) if has_non_id_tf else None
    fp16_unpack_buf: np.ndarray | None = None
    last_unpacked_oid: int | None = None

    def _get_dense_orbit(oid: int) -> np.ndarray:
        nonlocal fp16_unpack_buf, last_unpacked_oid
        if ot.T_orbits is not None and oid in ot.T_orbits:
            return ot.T_orbits[oid]
        if ot.T_orbits_packed is not None:
            return ot.T_orbits_packed[oid]
        assert ot.fp16_bits is not None and ot.fp16_scales is not None
        if fp16_unpack_buf is None:
            fp16_unpack_buf = op.scratch.get(
                "b_fp16_orb", (n_src_val, n_tgt_val), np.float32
            )
        if last_unpacked_oid != oid:
            _unpack_fp16_col_scaled_knl()(
                in_bits=ot.fp16_bits[oid],
                col_scales=ot.fp16_scales[oid],
                out=fp16_unpack_buf,
            )
            last_unpacked_oid = oid
        return fp16_unpack_buf

    for tf_id, steps in op.steps_by_tgt_tf:
        if tf_id == 0:
            u_accum = u_h
        else:
            assert u_pi is not None
            zero_array_native_c(u_pi)
            u_accum = u_pi

        u_view = u_accum[: op.n_tboxes]
        for step in steps:
            oid = step.orbit_id
            src_perm_row = ot.src_perm_rows[step.perm_idx]
            bc_idx = int(step.b_code) & 7
            n_p = int(step.n_pairs)
            x_pack = op.scratch.get("b_x_pack", (n_p, n_src_val, n_rhs), val_dt)
            pack_knl(
                src_l2=src_l2,
                src_perm=src_perm_row,
                src_sgn=src_sgn_lut[bc_idx],
                sbox_idx=step.sbox_idx,
                scale=step.scale,
                x_packed=x_pack,
            )
            t_sgn = tgt_sgn_lut[bc_idx]

            if oid in ot.svd_ranks:
                rank_o = int(ot.svd_ranks[oid])
                if rank_o <= 0:
                    continue
                assert ot.svd_orbs is not None
                u_o, v_o = ot.svd_orbs[oid]
                tmp_b = op.scratch.get("b_svd_tmp", (n_p, rank_o, n_rhs), val_dt)
                _dispatch_svd_proj(x_pack, u_o, tmp_b, dt=val_dt, n_rhs=n_rhs)
                _dispatch_orbit_apply(
                    tmp_b,
                    v_o,
                    t_sgn,
                    step.tbox_idx,
                    u_view,
                    dt=val_dt,
                    n_rhs=n_rhs,
                )
            else:
                t_orb = _get_dense_orbit(oid)
                _dispatch_orbit_apply(
                    x_pack,
                    t_orb,
                    t_sgn,
                    step.tbox_idx,
                    u_view,
                    dt=val_dt,
                    n_rhs=n_rhs,
                )

        if tf_id != 0:
            assert u_pi is not None
            pmat = ot.tgt_perm_mats[tf_id]
            assert pmat is not None
            _run_parity_matvec_batch_native_c(
                u_pi[: op.n_tboxes],
                pmat,
                u_h[: op.n_tboxes],
                src_idx=op.box_range,
                dst_idx=op.box_range,
                accumulate=True,
                queue=queue,
            )

    _maybe_add_disp_mass_batch_native_c(
        u_h, op.n_tboxes, box_disp_mass, csr_starts, pair_sbox, n_pairs
    )
    return u_h


@lru_cache(maxsize=256)
def _pair_range(n: int) -> np.ndarray:
    """Return the numbers up to *n*, one array for all calls."""
    return np.arange(n, dtype=np.int32)


def _run_stream_list1_batch_native_c(
    src_l2: np.ndarray,
    stream_plan: Any,
    u_h: np.ndarray,
    *,
    t_cases_host: Any,
    fp16_bits_host: Any,
    fp16_scales_host: Any,
    svd_ranks: Any,
    svd_factors_host: Any,
    queue: Any,
    box_disp_mass: np.ndarray | None,
    csr_starts: np.ndarray | None,
    pair_sbox: np.ndarray | None,
    n_pairs: int,
) -> np.ndarray:
    """Execute streamed List 1 across ``K`` simultaneous RHSs (dense/FP16/SVD)."""
    from volumential.fmm.pde_conforming._native_c import (
        _mirror_stream_plan,
        _unpack_fp16_col_scaled_knl,
    )

    if u_h.size == 0:
        return u_h
    val_dt = np.dtype(u_h.dtype)
    n_src_val = int(src_l2.shape[1])
    n_tgt_val = int(u_h.shape[1])
    n_rhs = int(u_h.shape[2])
    sp = _mirror_stream_plan(queue, stream_plan)
    keep_pool(sp.scratch)
    zero_array_native_c(u_h)
    u_view = u_h[: sp.n_tboxes]

    ones_tgt = sp.scratch.get("b_ones", (n_tgt_val,), val_dt)
    ones_tgt.fill(1)
    fp16_unpack_buf: np.ndarray | None = None
    last_unpacked_cid: int | None = None

    for step in sp.steps:
        cid = int(step.case_id)
        n_p = int(step.n_pairs)
        if svd_ranks is not None and cid in svd_ranks:
            rank_c = int(svd_ranks[cid])
            if rank_c <= 0:
                continue
            assert svd_factors_host is not None
            u_c, v_c = svd_factors_host[cid]
            tmp_b = sp.scratch.get("b_svd_tmp", (n_p, rank_c, n_rhs), val_dt)
            p_range = _pair_range(n_p)
            _dispatch_stream_step(
                src_l2,
                np.ascontiguousarray(u_c, dtype=val_dt),
                step.sbox_idx,
                p_range,
                step.scale,
                tmp_b,
                dt=val_dt,
                n_rhs=n_rhs,
                accumulate=False,
            )
            _dispatch_orbit_apply(
                tmp_b,
                np.ascontiguousarray(v_c, dtype=val_dt),
                ones_tgt,
                step.tbox_idx,
                u_view,
                dt=val_dt,
                n_rhs=n_rhs,
            )
            continue

        if isinstance(t_cases_host, np.ndarray) or (
            isinstance(t_cases_host, dict) and cid in t_cases_host
        ):
            t_case = np.ascontiguousarray(t_cases_host[cid], dtype=val_dt)
        else:
            assert fp16_bits_host is not None and fp16_scales_host is not None
            if fp16_unpack_buf is None:
                fp16_unpack_buf = sp.scratch.get(
                    "b_fp16_case", (n_src_val, n_tgt_val), np.float32
                )
            if last_unpacked_cid != cid:
                _unpack_fp16_col_scaled_knl()(
                    in_bits=fp16_bits_host[cid],
                    col_scales=fp16_scales_host[cid],
                    out=fp16_unpack_buf,
                )
                last_unpacked_cid = cid
            t_case = fp16_unpack_buf

        _dispatch_stream_step(
            src_l2,
            t_case,
            step.sbox_idx,
            step.tbox_idx,
            step.scale,
            u_view,
            dt=val_dt,
            n_rhs=n_rhs,
            accumulate=True,
        )

    _maybe_add_disp_mass_batch_native_c(
        u_h, sp.n_tboxes, box_disp_mass, csr_starts, pair_sbox, n_pairs
    )
    return u_h


def eval_pde_direct_batch_native_c(
    pde_engine: Any,
    src_raw_batch: np.ndarray,
    src_act_batch: np.ndarray,
    pot_batch: np.ndarray,
    *,
    defer_decode: bool,
) -> np.ndarray | None:
    """Evaluate online ``u_p`` + batched List 1 for ``K`` simultaneous RHSs."""
    pde_engine._ensure_native_c_host_state()
    st = pde_engine._target_states[0]
    st_h = pde_engine._nc_target_host[0]
    om = pde_engine._oct_meta
    plan = st.plan
    q = pde_engine.wrangler.queue
    dt = np.dtype(pde_engine.dtype)
    out_dt = np.dtype(pot_batch.dtype)
    dt_str = dt.str
    n_rhs = int(pot_batch.shape[1])
    bf_ow = (
        _b_octant_butterfly_tiled_knl(dt_str, out_dt.str, n_rhs, False)
        if _is_tiled_k(n_rhs)
        else _b_octant_butterfly_knl(dt_str, out_dt.str, False)
    )

    if pde_engine.is_homogeneous:
        assert st.S_up_oct_unit is not None
        y_oct_up = pde_engine._nc_scratch.get(
            "b_y_oct_up", (plan.n_tboxes, om.n_par * om.n_oct, n_rhs), dt
        )
        _run_parity_matvec_batch_native_c(
            src_raw_batch,
            st.S_up_oct_unit,
            y_oct_up,
            src_idx=pde_engine._nc_tbox_active_host,
            dst_idx=pde_engine._get_box_range_host(plan.n_tboxes),
            box_scale=st_h["tbox_up_scale"],
            accumulate=False,
            queue=q,
        )
        bf_ow(
            y_oct=y_oct_up.reshape(plan.n_tboxes, om.n_par, om.n_oct, n_rhs),
            node_oct_idx=om.node_oct_idx_host,
            node_par_signs=om.node_par_signs_host,
            tgt_gidx=pde_engine._tgt_gidx_c_host,
            pot=pot_batch,
        )
    else:
        for lv in pde_engine._active_tgt_levels:
            tgt_act_lv = pde_engine._nc_tgt_act_by_lev_host[lv]
            tgt_gidx_lv = pde_engine._nc_tgt_gidx_by_lev_host[lv]
            n_lv = int(tgt_act_lv.size)
            y_oct_up = pde_engine._nc_scratch.get(
                f"b_y_oct_up_{lv}", (n_lv, om.n_par * om.n_oct, n_rhs), dt
            )
            _run_parity_matvec_batch_native_c(
                src_raw_batch,
                st.S_up_oct_by_lev[lv],
                y_oct_up,
                src_idx=tgt_act_lv,
                dst_idx=pde_engine._get_box_range_host(n_lv),
                accumulate=False,
                queue=q,
            )
            bf_ow(
                y_oct=y_oct_up.reshape(n_lv, om.n_par, om.n_oct, n_rhs),
                node_oct_idx=om.node_oct_idx_host,
                node_par_signs=om.node_par_signs_host,
                tgt_gidx=tgt_gidx_lv,
                pot=pot_batch,
            )

    box_disp_mass: np.ndarray | None = None
    if st_h["disp_w_src"] is not None:
        assert st_h["disp_source_factor"] is not None
        box_disp_buf = pde_engine._nc_scratch.get(
            "b_box_disp_mass", (plan.n_active_boxes, n_rhs), dt
        )
        _b_box_disp_mass_knl(dt_str)(
            src_act=src_act_batch,
            disp_w_src=st_h["disp_w_src"],
            box_scale=st_h["disp_source_factor"],
            out=box_disp_buf,
        )
        box_disp_mass = box_disp_buf

    if st.orbit_tables is not None and st.orbit_plan is not None:
        u_h_full = pde_engine._nc_scratch.get(
            "b_u_h_full_0",
            (plan.n_tboxes + st.orbit_plan.pad_rows, pde_engine.n_tgt_H, n_rhs),
            dt,
        )
        _run_orbit_list1_batch_native_c(
            src_act_batch,
            st.orbit_tables,
            st.orbit_plan,
            u_h_full,
            queue=q,
            box_disp_mass=box_disp_mass,
            csr_starts=st_h["csr_starts"],
            pair_sbox=st_h["pair_sbox"],
            n_pairs=plan.n_pairs,
        )
        u_h = u_h_full[: plan.n_tboxes]
    elif st.stream_plan is not None:
        u_h_full = pde_engine._nc_scratch.get(
            "b_u_h_stream_0",
            (plan.n_tboxes + st.stream_plan.pad_rows, pde_engine.n_tgt_H, n_rhs),
            dt,
        )
        _run_stream_list1_batch_native_c(
            src_act_batch,
            st.stream_plan,
            u_h_full,
            t_cases_host=st_h["T_cases_T"],
            fp16_bits_host=st_h["fp16_bits"],
            fp16_scales_host=st_h["fp16_scales"],
            svd_ranks=(st.svd_factors.ranks if st.svd_factors is not None else None),
            svd_factors_host=st_h["svd_factors_host"],
            queue=q,
            box_disp_mass=box_disp_mass,
            csr_starts=st_h["csr_starts"],
            pair_sbox=st_h["pair_sbox"],
            n_pairs=plan.n_pairs,
        )
        u_h = u_h_full[: plan.n_tboxes]
    elif (
        isinstance(st_h["T_cases_T"], np.ndarray)
        and st_h["csr_starts"] is not None
        and st_h["pair_sbox"] is not None
        and st_h["pair_cid"] is not None
        and st_h["pair_scale"] is not None
    ):
        u_h = pde_engine._nc_scratch.get(
            "b_u_h_csr_0", (plan.n_tboxes, pde_engine.n_tgt_H, n_rhs), dt
        )
        t_cases_orig = np.ascontiguousarray(st_h["T_cases_T"], dtype=dt)
        n_p = int(plan.n_pairs)
        if n_p > 0:
            starts_c = np.ascontiguousarray(st_h["csr_starts"], dtype=np.int32)
            ps_rows = Rows(
                np.ascontiguousarray(st_h["pair_sbox"][:n_p], dtype=np.int32),
                offsets=starts_c,
            )
            pc_rows = Rows(
                np.ascontiguousarray(st_h["pair_cid"][:n_p], dtype=np.int32),
                offsets=starts_c,
            )
            psc_rows = Rows(
                np.ascontiguousarray(st_h["pair_scale"][:n_p], dtype=dt),
                offsets=starts_c,
            )
            if _is_tiled_k(n_rhs):
                th = 8
                n_tgt = int(pde_engine.n_tgt_H)
                n_gh = n_tgt // th
                h_main = n_gh * th
                h_rem = n_tgt - h_main
                if n_gh > 0:
                    _b_compressed_list1_tiled_knl(dt_str, th, n_rhs)(
                        n_gh=n_gh,
                        src_l2=src_act_batch,
                        t_cases=t_cases_orig,
                        pair_sbox=ps_rows,
                        pair_cid=pc_rows,
                        pair_scale=psc_rows,
                        u_h=u_h,
                    )
                if h_rem > 0:
                    _b_compressed_list1_tail_tiled_knl(dt_str, n_rhs)(
                        n_h=h_rem,
                        h_offset=h_main,
                        src_l2=src_act_batch,
                        t_cases=t_cases_orig,
                        pair_sbox=ps_rows,
                        pair_cid=pc_rows,
                        pair_scale=psc_rows,
                        u_h=u_h,
                    )
            else:
                _b_compressed_list1_knl(dt_str)(
                    src_l2=src_act_batch,
                    t_cases=t_cases_orig,
                    pair_sbox=ps_rows,
                    pair_cid=pc_rows,
                    pair_scale=psc_rows,
                    u_h=u_h,
                )
            _maybe_add_disp_mass_batch_native_c(
                u_h,
                plan.n_tboxes,
                box_disp_mass,
                st_h["csr_starts"],
                st_h["pair_sbox"],
                n_p,
            )
        else:
            zero_array_native_c(u_h)
    else:
        raise RuntimeError(
            "Unsupported PDE-conforming List-1 plan type in batched Native-C"
        )

    if defer_decode:
        return u_h
    decode_pde_u_h_batch_native_c(pde_engine, u_h, pot_batch, accumulate=True)
    return None


# ---------------------------------------------------------------------------
# 10. Batched Far-Field Stage Executors (Box-Chunked M2L + Tiled AVX-512)
# ---------------------------------------------------------------------------


def _run_batch_e2e_precomp_native_c(
    w_re: np.ndarray,
    w_im: np.ndarray,
    phi_re: np.ndarray,
    phi_im: np.ndarray,
    pair_sbox_rows: Rows,
    pair_cid_rows: Rows,
    v_re: np.ndarray,
    v_im: np.ndarray,
    *,
    use_fp16_storage: bool,
) -> None:
    """Execute register-tiled precomputed-shift E2E across ``K`` RHSs."""
    if v_re.size == 0:
        return
    n_s, n_e, n_k = w_re.shape
    tile_mu = 8
    n_gmu = n_e // tile_mu
    mu_main = n_gmu * tile_mu
    mu_rem = n_e - mu_main
    if use_fp16_storage:
        # Compute independent FP16 scale for every (source box, RHS) pair so
        # columns with wildly different amplitudes preserve full precision.
        def rounded(name: str, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            w_bk = temporary_for(f"{name} by rhs", w, (n_s, n_k, n_e), np.float32)
            np.copyto(w_bk, np.swapaxes(w, 1, 2), casting="same_kind")
            bits, scales = per_box_rescale_native_c(
                w_bk.reshape(n_s * n_k, n_e), temporary=True
            )
            bits = np.swapaxes(bits.reshape(n_s, n_k, n_e), 1, 2)
            return packed(bits), scales.reshape(n_s, n_k)

        wr_b3, wr_s2 = rounded("re", w_re)
        wi_b3, wi_s2 = rounded("im", w_im)
        if _is_tiled_k(n_k):
            if n_gmu > 0:
                _b_e2e_fp16_tiled_knl(tile_mu, n_k)(
                    n_gmu=n_gmu,
                    w_re_bits=wr_b3,
                    w_im_bits=wi_b3,
                    w_re_scales=wr_s2,
                    w_im_scales=wi_s2,
                    phi_re=phi_re,
                    phi_im=phi_im,
                    pair_sbox=pair_sbox_rows,
                    pair_cid=pair_cid_rows,
                    v_re=v_re,
                    v_im=v_im,
                )
            if mu_rem > 0:
                _b_e2e_fp16_tail_tiled_knl(n_k)(
                    n_rem=mu_rem,
                    mu_offset=mu_main,
                    w_re_bits=wr_b3,
                    w_im_bits=wi_b3,
                    w_re_scales=wr_s2,
                    w_im_scales=wi_s2,
                    phi_re=phi_re,
                    phi_im=phi_im,
                    pair_sbox=pair_sbox_rows,
                    pair_cid=pair_cid_rows,
                    v_re=v_re,
                    v_im=v_im,
                )
            return
        _b_e2e_fp16_knl()(
            w_re_bits=wr_b3,
            w_im_bits=wi_b3,
            w_re_scales=wr_s2,
            w_im_scales=wi_s2,
            phi_re=phi_re,
            phi_im=phi_im,
            pair_sbox=pair_sbox_rows,
            pair_cid=pair_cid_rows,
            v_re=v_re,
            v_im=v_im,
        )
        return

    dt_str = np.dtype(v_re.dtype).str
    if _is_tiled_k(n_k):
        if n_gmu > 0:
            _b_e2e_precomp_tiled_knl(dt_str, tile_mu, n_k)(
                n_gmu=n_gmu,
                w_re=w_re,
                w_im=w_im,
                phi_re=phi_re,
                phi_im=phi_im,
                pair_sbox=pair_sbox_rows,
                pair_cid=pair_cid_rows,
                v_re=v_re,
                v_im=v_im,
            )
        if mu_rem > 0:
            _b_e2e_precomp_tail_tiled_knl(dt_str, n_k)(
                n_rem=mu_rem,
                mu_offset=mu_main,
                w_re=w_re,
                w_im=w_im,
                phi_re=phi_re,
                phi_im=phi_im,
                pair_sbox=pair_sbox_rows,
                pair_cid=pair_cid_rows,
                v_re=v_re,
                v_im=v_im,
            )
        return
    _b_e2e_precomp_knl(dt_str)(
        w_re=w_re,
        w_im=w_im,
        phi_re=phi_re,
        phi_im=phi_im,
        pair_sbox=pair_sbox_rows,
        pair_cid=pair_cid_rows,
        v_re=v_re,
        v_im=v_im,
    )


def _dispatch_t2e_az_chunk(
    c_chunk: np.ndarray,
    w_re_chunk: np.ndarray,
    w_im_chunk: np.ndarray,
    mh: Any,
    ax: int,
    *,
    dt_str: str,
    n_rhs: int,
) -> None:
    """Execute box-and-RHS register-tiled T2E azimuthal on a box chunk."""
    n_bc = int(c_chunk.shape[0])
    if n_bc == 0:
        return
    if not _is_tiled_k(n_rhs):
        _b_t2e_az_knl(dt_str)(
            c_flat=c_chunk,
            ring_mode_idx=mh.ring_mode_rows[ax],
            even_ch_idx=mh.even_ch_idx,
            odd_ch_idx=mh.odd_ch_idx,
            az_ev_t=mh.az_t2e_ev_t[ax],
            az_od_t=mh.az_t2e_od_t[ax],
            w_re=w_re_chunk,
            w_im=w_im_chunk,
        )
        return
    tile_b = 4
    n_g = n_bc // tile_b
    b_main = n_g * tile_b
    if n_g > 0:
        _b_t2e_az_tiled_knl(dt_str, tile_b, n_rhs)(
            c_flat=c_chunk[:b_main].reshape(
                n_g, tile_b, c_chunk.shape[1], c_chunk.shape[2], n_rhs
            ),
            ring_mode_idx=mh.ring_mode_rows[ax],
            even_ch_idx=mh.even_ch_idx,
            odd_ch_idx=mh.odd_ch_idx,
            az_ev_t=mh.az_t2e_ev_t[ax],
            az_od_t=mh.az_t2e_od_t[ax],
            w_re=w_re_chunk[:b_main].reshape(
                n_g, tile_b, w_re_chunk.shape[1], n_rhs
            ),
            w_im=w_im_chunk[:b_main].reshape(
                n_g, tile_b, w_im_chunk.shape[1], n_rhs
            ),
        )
    if b_main < n_bc:
        _b_t2e_az_k_tiled_knl(dt_str, n_rhs)(
            c_flat=c_chunk[b_main:],
            ring_mode_idx=mh.ring_mode_rows[ax],
            even_ch_idx=mh.even_ch_idx,
            odd_ch_idx=mh.odd_ch_idx,
            az_ev_t=mh.az_t2e_ev_t[ax],
            az_od_t=mh.az_t2e_od_t[ax],
            w_re=w_re_chunk[b_main:],
            w_im=w_im_chunk[b_main:],
        )


def run_taylor_level_monomial_exp_m2l_batch_native_c(
    queue: Any,
    plan_lv_dev: Any,
    mp_lev: np.ndarray,
    loc_lev: np.ndarray,
    *,
    dim: int,
    n_modes: int,
    use_fp16_e2e: bool,
    scratch_pool: HostScratchPool,
) -> None:
    """Execute L3-resident box-chunked batched ``monomial_exp`` M2L."""
    plan_lv = _mirror_level_m2l_plan(queue, plan_lv_dev)
    if not plan_lv.has_work or plan_lv.n_src_lev == 0:
        return
    assert plan_lv.monomial_ops is not None
    mh = plan_lv.monomial_ops
    ops = mh.ops
    dt = np.dtype(mh.work_dtype)
    dt_str = dt.str
    n_b = int(plan_lv.n_src_lev)
    n_rhs = int(mp_lev.shape[2])
    n_gamma = int(ops.n_gamma)
    n_m = int(ops.n_m)
    n_ch_p = 2 * n_m
    n_rad = int(ops.n_rad_slots)
    n_lam = int(ops.rule.n_lam)
    n_f = n_gamma * n_rad * n_ch_p
    if n_gamma != 2:
        from volumential.fmm.taylor_m2l._native_c import (
            run_taylor_level_monomial_exp_m2l_native_c,
        )

        for k_i in range(n_rhs):
            mp_k = packed(mp_lev[:, :, k_i])
            loc_k = packed(loc_lev[:, :, k_i])
            run_taylor_level_monomial_exp_m2l_native_c(
                queue,
                plan_lv_dev,
                mp_k,
                loc_k,
                dim=dim,
                n_modes=n_modes,
                use_fp16_e2e=use_fp16_e2e,
                scratch_pool=scratch_pool,
            )
            loc_lev[:, :, k_i] = loc_k
        return

    one = 1.0
    g_scale = float(ops.global_scale)
    tiled = _is_tiled_k(n_rhs)
    sp_ow = (
        _b_sparse_tiled_knl(dt_str, n_rhs, False)
        if tiled
        else _b_sparse_knl(dt_str, False)
    )
    sp_acc = (
        _b_sparse_tiled_knl(dt_str, n_rhs, True)
        if tiled
        else _b_sparse_knl(dt_str, True)
    )
    t2e_rad = (
        _b_t2e_rad_tiled_knl(dt_str, n_rhs) if tiled else _b_t2e_rad_knl(dt_str)
    )
    use_e2t_az_tiled = (
        tiled and int(mh.even_m_idx.size) <= 32 and int(mh.odd_m_idx.size) <= 32
    )
    e2t_az = (
        _b_e2t_az_tiled_knl(dt_str, n_rhs)
        if use_e2t_az_tiled
        else _b_e2t_az_knl(dt_str)
    )
    e2t_rad = (
        _b_e2t_rad_tiled_knl(dt_str, n_rhs) if tiled else _b_e2t_rad_knl(dt_str)
    )
    merge_knl = (
        _b_e2e_merge_tiled_knl(dt_str, n_rhs) if tiled else _b_e2e_merge_knl(dt_str)
    )
    split_z_knl = (
        _b_e2e_split_z_tiled_knl(dt_str, n_rhs)
        if tiled
        else _b_e2e_split_z_knl(dt_str)
    )
    split_y_knl = (
        _b_e2e_split_y_tiled_knl(dt_str, n_rhs)
        if tiled
        else _b_e2e_split_y_knl(dt_str)
    )

    c2f_val_t = _cached_transpose_2d(mh, "_b_c2f_val_t", mh.c2f_val)
    c2f_col_t = _cached_transpose_2d(mh, "_b_c2f_col_t", mh.c2f_col)
    f2c_val_t = _cached_transpose_2d(mh, "_b_f2c_val_t", mh.f2c_val)
    f2c_col_t = _cached_transpose_2d(mh, "_b_f2c_col_t", mh.f2c_col)
    sw_z2y_v_t = _cached_transpose_2d(mh, "_b_sw_z2y_v_t", mh.swap_z2y_val)
    sw_z2y_c_t = _cached_transpose_2d(mh, "_b_sw_z2y_c_t", mh.swap_z2y_col)
    sw_z2x_v_t = _cached_transpose_2d(mh, "_b_sw_z2x_v_t", mh.swap_z2x_val)
    sw_z2x_c_t = _cached_transpose_2d(mh, "_b_sw_z2x_c_t", mh.swap_z2x_col)
    sw_y2z_v_t = _cached_transpose_2d(mh, "_b_sw_y2z_v_t", mh.swap_y2z_t_val)
    sw_y2z_c_t = _cached_transpose_2d(mh, "_b_sw_y2z_c_t", mh.swap_y2z_t_col)
    sw_x2z_v_t = _cached_transpose_2d(mh, "_b_sw_x2z_v_t", mh.swap_x2z_t_val)
    sw_x2z_c_t = _cached_transpose_2d(mh, "_b_sw_x2z_c_t", mh.swap_x2z_t_col)

    b_chunk = min(n_b, _M2L_BOX_CHUNK)
    rot_ch = scratch_pool.get("b_rot_ch", (b_chunk, n_modes, n_rhs), dt)
    loc_rot_ch = scratch_pool.get("b_loc_rot_ch", (b_chunk, n_modes, n_rhs), dt)
    f_ch = scratch_pool.get("b_f_ch", (b_chunk, n_f, n_rhs), dt)
    f_loc_ch = scratch_pool.get("b_f_loc_ch", (b_chunk, n_f, n_rhs), dt)
    c_ch = scratch_pool.get("b_c_ch", (b_chunk, n_lam, n_ch_p, n_rhs), dt)
    d_ch = scratch_pool.get("b_d_ch", (b_chunk, 2, n_lam, n_m, n_rhs), dt)

    for ax in range(dim):
        cone_pos = 2 * ax
        cone_neg = 2 * ax + 1
        has_pos = plan_lv.direct_cones[cone_pos].n_pairs > 0
        has_neg = plan_lv.direct_cones[cone_neg].n_pairs > 0
        if not has_pos and not has_neg:
            continue

        n_exp_ax = int(ops.rule.mode_counts_by_axis[ax])
        w0_re = scratch_pool.get("b_w0_re", (n_b, n_exp_ax, n_rhs), dt)
        w0_im = scratch_pool.get("b_w0_im", (n_b, n_exp_ax, n_rhs), dt)
        v0_re = scratch_pool.get("b_v0_re", (n_b, n_exp_ax, n_rhs), dt)
        v0_im = scratch_pool.get("b_v0_im", (n_b, n_exp_ax, n_rhs), dt)

        for cone_id, odd_sgn, w1_sgn, is_active in (
            (cone_pos, 1.0, -1.0, has_pos),
            (cone_neg, -1.0, 1.0, has_neg),
        ):
            if not is_active:
                continue

            # L3-resident box-chunked T2E: rot -> c2f -> t2e_rad -> t2e_az -> w0
            for b0 in range(0, n_b, b_chunk):
                b1 = min(n_b, b0 + b_chunk)
                nb = b1 - b0
                mp_sl = mp_lev[b0:b1]
                if ax == 0:
                    mp_fr = mp_sl
                else:
                    sw_v = sw_z2y_v_t if ax == 1 else sw_z2x_v_t
                    sw_c = sw_z2y_c_t if ax == 1 else sw_z2x_c_t
                    rot_v = rot_ch[:nb]
                    sp_ow(
                        inp=mp_sl,
                        w_val_t=sw_v,
                        w_col_t=sw_c,
                        scale=one,
                        out=rot_v,
                    )
                    mp_fr = rot_v

                f_v = f_ch[:nb]
                c_v = c_ch[:nb]
                sp_ow(
                    inp=mp_fr,
                    w_val_t=c2f_val_t,
                    w_col_t=c2f_col_t,
                    scale=one,
                    out=f_v,
                )
                t2e_rad(
                    f_buf=f_v.reshape(nb, n_gamma, n_rad, n_ch_p, n_rhs),
                    lam2=mh.lam2,
                    t2e_lm=mh.t2e_lm,
                    t2e_lm_srho=mh.t2e_lm_srho,
                    odd_sgn=odd_sgn,
                    c_out=c_v,
                )
                _dispatch_t2e_az_chunk(
                    c_v,
                    w0_re[b0:b1],
                    w0_im[b0:b1],
                    mh,
                    ax,
                    dt_str=dt_str,
                    n_rhs=n_rhs,
                )

            # E2E shift (CGR99 merge-shift-split on ±z/±y, direct CSR on ±x)
            ms_z = plan_lv.merge_z[cone_id] if cone_id < 2 else None
            ms_y = plan_lv.merge_y[cone_id - 2] if 2 <= cone_id < 4 else None
            if ms_z is not None:
                u_re = scratch_pool.get(
                    "b_ms_u_re", (ms_z.n_src_slabs, n_exp_ax, n_rhs), dt
                )
                u_im = scratch_pool.get(
                    "b_ms_u_im", (ms_z.n_src_slabs, n_exp_ax, n_rhs), dt
                )
                q_re = scratch_pool.get(
                    "b_ms_q_re", (ms_z.n_tgt_slabs, n_exp_ax, n_rhs), dt
                )
                q_im = scratch_pool.get(
                    "b_ms_q_im", (ms_z.n_tgt_slabs, n_exp_ax, n_rhs), dt
                )
                merge_knl(
                    w_re=w0_re,
                    w_im=w0_im,
                    slab_children=ms_z.src_children,
                    slab_valid=ms_z.src_valid,
                    sh_re=ms_z.merge_re,
                    sh_im=ms_z.merge_im,
                    u_re=u_re,
                    u_im=u_im,
                )
                _run_batch_e2e_precomp_native_c(
                    u_re,
                    u_im,
                    ms_z.slab_phi_re,
                    ms_z.slab_phi_im,
                    ms_z.slab_sbox_rows,
                    ms_z.slab_cid_rows,
                    q_re,
                    q_im,
                    use_fp16_storage=use_fp16_e2e,
                )
                split_z_knl(
                    q_re=q_re,
                    q_im=q_im,
                    tgt_slab0=ms_z.tgt_slab0,
                    tgt_slab1=ms_z.tgt_slab1,
                    tgt_has1=ms_z.tgt_has1,
                    tgt_use_decay0=ms_z.tgt_use_decay0,
                    tgt_xy_id=ms_z.tgt_xy_id,
                    decay_one=ms_z.decay_one,
                    xy_re=ms_z.split_xy_re,
                    xy_im=ms_z.split_xy_im,
                    v_re=v0_re,
                    v_im=v0_im,
                )
            elif ms_y is not None:
                u_re = scratch_pool.get(
                    "b_ms_u_re", (ms_y.n_src_slabs, n_exp_ax, n_rhs), dt
                )
                u_im = scratch_pool.get(
                    "b_ms_u_im", (ms_y.n_src_slabs, n_exp_ax, n_rhs), dt
                )
                q_re = scratch_pool.get(
                    "b_ms_q_re", (ms_y.n_tgt_slabs, n_exp_ax, n_rhs), dt
                )
                q_im = scratch_pool.get(
                    "b_ms_q_im", (ms_y.n_tgt_slabs, n_exp_ax, n_rhs), dt
                )
                merge_knl(
                    w_re=w0_re,
                    w_im=w0_im,
                    slab_children=ms_y.src_children,
                    slab_valid=ms_y.src_valid,
                    sh_re=ms_y.merge_re,
                    sh_im=ms_y.merge_im,
                    u_re=u_re,
                    u_im=u_im,
                )
                _run_batch_e2e_precomp_native_c(
                    u_re,
                    u_im,
                    ms_y.slab_phi_re,
                    ms_y.slab_phi_im,
                    ms_y.slab_sbox_rows,
                    ms_y.slab_cid_rows,
                    q_re,
                    q_im,
                    use_fp16_storage=use_fp16_e2e,
                )
                split_y_knl(
                    q_re=q_re,
                    q_im=q_im,
                    tgt_slab=ms_y.tgt_slab,
                    tgt_x_id=ms_y.tgt_x_id,
                    x_re=ms_y.split_x_re,
                    x_im=ms_y.split_x_im,
                    v_re=v0_re,
                    v_im=v0_im,
                )
            else:
                csr_c = plan_lv.direct_cones[cone_id]
                assert (
                    csr_c.pair_sbox_rows is not None
                    and csr_c.pair_cid_rows is not None
                )
                _run_batch_e2e_precomp_native_c(
                    w0_re,
                    w0_im,
                    mh.cone_phi_re[cone_id],
                    mh.cone_phi_im[cone_id],
                    csr_c.pair_sbox_rows,
                    csr_c.pair_cid_rows,
                    v0_re,
                    v0_im,
                    use_fp16_storage=use_fp16_e2e,
                )

            # L3-resident box-chunked E2T: v0 -> e2t_az -> e2t_rad -> f2c -> loc_lev
            for b0 in range(0, n_b, b_chunk):
                b1 = min(n_b, b0 + b_chunk)
                nb = b1 - b0
                d_v = d_ch[:nb]
                fl_v = f_loc_ch[:nb]
                e2t_az(
                    v_re=v0_re[b0:b1],
                    v_im=v0_im[b0:b1],
                    ring_mode_idx=mh.ring_mode_rows[ax],
                    even_m_idx=mh.even_m_idx,
                    odd_m_idx=mh.odd_m_idx,
                    az_c_ev_t=mh.az_e2t_c_ev_t[ax],
                    az_s_ev_t=mh.az_e2t_s_ev_t[ax],
                    az_c_od_t=mh.az_e2t_c_od_t[ax],
                    az_s_od_t=mh.az_e2t_s_od_t[ax],
                    d_out=d_v,
                )
                e2t_rad(
                    d_cone=d_v,
                    e2t_w0=mh.e2t_w0,
                    e2t_w1=mh.e2t_w1,
                    w1_sgn=w1_sgn,
                    f_loc=fl_v.reshape(nb, n_gamma, n_rad, 2, n_m, n_rhs),
                )
                if ax == 0:
                    sp_acc(
                        inp=fl_v,
                        w_val_t=f2c_val_t,
                        w_col_t=f2c_col_t,
                        scale=g_scale,
                        out=loc_lev[b0:b1],
                    )
                else:
                    lr_v = loc_rot_ch[:nb]
                    sp_ow(
                        inp=fl_v,
                        w_val_t=f2c_val_t,
                        w_col_t=f2c_col_t,
                        scale=g_scale,
                        out=lr_v,
                    )
                    sw_tv = sw_y2z_v_t if ax == 1 else sw_x2z_v_t
                    sw_tc = sw_y2z_c_t if ax == 1 else sw_x2z_c_t
                    sp_acc(
                        inp=lr_v,
                        w_val_t=sw_tv,
                        w_col_t=sw_tc,
                        scale=one,
                        out=loc_lev[b0:b1],
                    )

    if abs(ops.monopole_const) > 0.0 and plan_lv.all_cousins_sbox_rows is not None:
        const_sc = float(
            ops.global_scale * ops.monopole_const * (ops.monopole_b_norm**2)
        )
        _b_monopole_knl(dt_str)(
            mpole=mp_lev,
            pair_sbox=plan_lv.all_cousins_sbox_rows,
            zero_mode=mh.zero_mode,
            const_scale=const_sc,
            loc=loc_lev,
        )


def run_taylor_level_svd_m2l_batch_native_c(
    queue: Any,
    plan_lv_dev: Any,
    mp_lev: np.ndarray,
    loc_lev: np.ndarray,
    *,
    dim: int,
    n_modes: int,
    scratch_pool: HostScratchPool,
) -> None:
    """Execute batched real :math:`2d`-cone SVD M2L across ``K`` RHSs."""
    plan_lv = _mirror_level_m2l_plan(queue, plan_lv_dev)
    if not plan_lv.has_work or plan_lv.n_src_lev == 0:
        return
    assert plan_lv.svd_ops is not None
    sh = plan_lv.svd_ops
    dt = np.dtype(sh.work_dtype)
    dt_str = dt.str
    n_b = int(plan_lv.n_src_lev)
    n_rhs = int(mp_lev.shape[2])
    one = 1.0
    ext_sc = float(sh.extent_scale)
    tiled = _is_tiled_k(n_rhs)

    sp_ow = (
        _b_sparse_tiled_knl(dt_str, n_rhs, False)
        if tiled
        else _b_sparse_knl(dt_str, False)
    )
    sp_acc = (
        _b_sparse_tiled_knl(dt_str, n_rhs, True)
        if tiled
        else _b_sparse_knl(dt_str, True)
    )
    dm_ow = (
        _b_dense_matvec_tiled_knl(dt_str, n_rhs, False)
        if tiled
        else _b_dense_matvec_knl(dt_str, False)
    )
    dm_acc = (
        _b_dense_matvec_tiled_knl(dt_str, n_rhs, True)
        if tiled
        else _b_dense_matvec_knl(dt_str, True)
    )
    svd_knl = (
        _b_svd_m2l_tiled_knl(dt_str, n_rhs) if tiled else _b_svd_m2l_knl(dt_str)
    )

    sw_z2y_v_t = _cached_transpose_2d(sh, "_b_sw_z2y_v_t", sh.swap_z2y_val)
    sw_z2y_c_t = _cached_transpose_2d(sh, "_b_sw_z2y_c_t", sh.swap_z2y_col)
    sw_z2x_v_t = _cached_transpose_2d(sh, "_b_sw_z2x_v_t", sh.swap_z2x_val)
    sw_z2x_c_t = _cached_transpose_2d(sh, "_b_sw_z2x_c_t", sh.swap_z2x_col)
    sw_y2z_v_t = _cached_transpose_2d(sh, "_b_sw_y2z_v_t", sh.swap_y2z_t_val)
    sw_y2z_c_t = _cached_transpose_2d(sh, "_b_sw_y2z_c_t", sh.swap_y2z_t_col)
    sw_x2z_v_t = _cached_transpose_2d(sh, "_b_sw_x2z_v_t", sh.swap_x2z_t_val)
    sw_x2z_c_t = _cached_transpose_2d(sh, "_b_sw_x2z_c_t", sh.swap_x2z_t_col)

    rot_re = scratch_pool.get("b_svd_rot", (n_b, n_modes, n_rhs), dt)
    loc_rot = scratch_pool.get("b_svd_loc_rot", (n_b, n_modes, n_rhs), dt)

    for ax in range(dim):
        cone_pos = 2 * ax
        cone_neg = 2 * ax + 1
        has_pos = plan_lv.direct_cones[cone_pos].n_pairs > 0
        has_neg = plan_lv.direct_cones[cone_neg].n_pairs > 0
        if not has_pos and not has_neg:
            continue

        if ax == 0:
            mf = mp_lev
        else:
            sw_v = sw_z2y_v_t if ax == 1 else sw_z2x_v_t
            sw_c = sw_z2y_c_t if ax == 1 else sw_z2x_c_t
            sp_ow(inp=mp_lev, w_val_t=sw_v, w_col_t=sw_c, scale=one, out=rot_re)
            mf = rot_re

        cp_h = sh.cone_pair[ax]
        rank = int(cp_h.rank)
        w_re = scratch_pool.get("b_svd_w", (n_b, rank, n_rhs), dt)
        v_re = scratch_pool.get("b_svd_v", (n_b, rank, n_rhs), dt)
        if ax > 0:
            zero_array_native_c(loc_rot)
        dst = loc_lev if ax == 0 else loc_rot

        vh_pos = _cached_transpose_2d(cp_h, "_b_vh_pos", cp_h.v_h_pos_re)
        vh_neg = _cached_transpose_2d(cp_h, "_b_vh_neg", cp_h.v_h_neg_re)
        ut_pos = _cached_transpose_2d(cp_h, "_b_ut_pos", cp_h.u_t_pos_re)
        ut_neg = _cached_transpose_2d(cp_h, "_b_ut_neg", cp_h.u_t_neg_re)
        c_quad = _cached_transpose_last2(cp_h, "_b_c_quad", cp_h.c_quad_t_re)

        for cone_id, is_pos, is_active in (
            (cone_pos, True, has_pos),
            (cone_neg, False, has_neg),
        ):
            if not is_active:
                continue
            csr_c = plan_lv.direct_cones[cone_id]
            assert (
                csr_c.pair_sbox_rows is not None and csr_c.pair_cid_rows is not None
            )
            dm_ow(inp=mf, mat=(vh_pos if is_pos else vh_neg), scale=one, out=w_re)
            svd_knl(
                w_src=w_re,
                c_quad=c_quad,
                u_sgn_lut=cp_h.u_sgn_lut,
                v_sgn_lut=cp_h.v_sgn_lut,
                cid_qid=sh.cid_qid[cone_id],
                cid_fxy=sh.cid_fxy[cone_id],
                pair_sbox=csr_c.pair_sbox_rows,
                pair_cid=csr_c.pair_cid_rows,
                v_out=v_re,
            )
            dm_acc(
                inp=v_re, mat=(ut_pos if is_pos else ut_neg), scale=ext_sc, out=dst
            )

        if ax > 0:
            sw_tv = sw_y2z_v_t if ax == 1 else sw_x2z_v_t
            sw_tc = sw_y2z_c_t if ax == 1 else sw_x2z_c_t
            sp_acc(inp=loc_rot, w_val_t=sw_tv, w_col_t=sw_tc, scale=one, out=loc_lev)


# ---------------------------------------------------------------------------
# 11. End-to-End Batched Multi-RHS Native-C Solve Driver
# ---------------------------------------------------------------------------


def _unwrap_single_pot(queue: Any, res: Any, dtype: np.dtype[Any]) -> np.ndarray:
    """Extract a 1D host potential array from a single-RHS ``solve`` result."""
    arr = res[0] if isinstance(res, np.ndarray) and res.dtype == object else res
    return np.asarray(to_host(queue, arr), dtype=dtype)


def _decompose_k_chunks(n_rhs: int, max_chunk: int) -> list[int]:
    """Decompose *n_rhs* into AVX-512 tile-aligned chunk sizes ``<= max_chunk``."""
    allowed = [c for c in (16, 8, 4) if c <= max_chunk]
    chunks: list[int] = []
    rem = int(n_rhs)
    while rem > 0:
        picked = 0
        for c in allowed:
            if rem >= c:
                picked = c
                break
        if picked == 0:
            picked = min(rem, max_chunk)
        chunks.append(picked)
        rem -= picked
    return chunks


def _run_chunk_solve_batch_native_c(
    engine: Any,
    sw_tree: np.ndarray,
    sf_tree: np.ndarray,
    *,
    list1_only: bool,
    exclude_list1: bool,
    stage_totals: dict[str, float] | None,
) -> np.ndarray:
    """Execute one tree-ordered chunk ``(n_pts, k_chunk)`` through batched FMM."""
    n_pts, n_rhs = int(sw_tree.shape[0]), int(sw_tree.shape[1])
    dt = np.dtype(engine.dtype)
    far_dt = np.dtype(engine.work_dtype)
    far_dt_str = far_dt.str
    adapter = engine.traversal
    scratch = engine._nc_scratch
    tiled = _is_tiled_k(n_rhs)

    def _rec(stage: str, elapsed: float) -> None:
        if stage_totals is not None:
            stage_totals[stage] = stage_totals.get(stage, 0.0) + elapsed

    pde_active = bool(
        engine._pde_conforming_active() and engine._pde_conforming_engine is not None
    )
    pde_eng = engine._pde_conforming_engine if pde_active else None
    if pde_eng is not None:
        pde_eng._ensure_setup()
        pde_eng._ensure_native_c_host_state()

    pot_tree = scratch.get("b_pot_tree", (n_pts, n_rhs), dt)
    zero_array_native_c(pot_tree)

    if list1_only:
        if pde_eng is not None:
            t0 = time.perf_counter()
            src_raw_b, src_act_b = encode_pde_src_modes_batch_native_c(
                pde_eng, sf_tree, is_weighted=False
            )
            eval_pde_direct_batch_native_c(
                pde_eng, src_raw_b, src_act_b, pot_tree, defer_decode=False
            )
            _rec("eval_direct", time.perf_counter() - t0)
        else:
            for k_i in range(n_rhs):
                res_k = engine.solve(
                    sw_tree[:, k_i],
                    sf_tree[:, k_i],
                    reorder_sources=False,
                    reorder_potentials=False,
                    list1_only=True,
                )
                pot_tree[:, k_i] = _unwrap_single_pot(engine.queue, res_k, dt)
        return pot_tree

    # 1. Form multipoles (P2M) — scratch-pooled, OpenMP-zeroed
    t0 = time.perf_counter()
    mpole_exps: list[np.ndarray] = []
    for lev in range(engine.nlevels):
        n_b_lv = int(
            engine._level_start_box_nrs[lev + 1] - engine._level_start_box_nrs[lev]
        )
        mp_lv = scratch.get(f"b_mp_{lev}", (n_b_lv, engine.n_modes, n_rhs), far_dt)
        zero_array_native_c(mp_lv)
        mpole_exps.append(mp_lv)
    cached_src_raw: np.ndarray | None = None
    cached_src_act: np.ndarray | None = None

    if pde_eng is not None:
        src_raw_b, src_act_b = encode_pde_src_modes_batch_native_c(
            pde_eng, sw_tree, is_weighted=True
        )
        if pde_eng.config.reuse_encoded_src:
            cached_src_raw = src_raw_b
            cached_src_act = src_act_b
        src_act_far = (
            src_act_b
            if np.dtype(src_act_b.dtype) == far_dt
            else packed(src_act_b, far_dt)
        )
        lstarts_s = adapter._structural_host["level_start_source_box_nrs"]
        sboxes = adapter._structural_host["source_boxes"]
        for lev in range(engine.nlevels):
            s0, s1 = int(lstarts_s[lev]), int(lstarts_s[lev + 1])
            if s0 == s1:
                continue
            lev_start_ibox = int(engine._level_start_box_nrs[lev])
            if lev not in pde_eng._p2m_box_host_cache:
                lev_boxes = sboxes[s0:s1]
                act_ids = np.ascontiguousarray(
                    pde_eng._box_to_active[lev_boxes], dtype=np.int32
                )
                dst_ids = np.ascontiguousarray(
                    lev_boxes - lev_start_ibox, dtype=np.int32
                )
                _, vol_scale_init = pde_eng._p2m_by_lev[lev]
                box_sc_h = (
                    np.full(int(dst_ids.size), vol_scale_init, dtype=far_dt)
                    if vol_scale_init != 1.0
                    else None
                )
                pde_eng._p2m_box_host_cache[lev] = (act_ids, dst_ids, box_sc_h)
            act_ids_h, dst_ids_h, box_sc_h = pde_eng._p2m_box_host_cache[lev]
            pmat, _ = pde_eng._p2m_by_lev[lev]
            _run_parity_matvec_batch_native_c(
                src_act_far,
                pmat,
                mpole_exps[lev],
                src_idx=act_ids_h,
                dst_idx=dst_ids_h,
                box_scale=box_sc_h,
                accumulate=False,
                queue=engine.queue,
            )
    else:
        lstarts_s = adapter._structural_host["level_start_source_box_nrs"]
        sboxes = adapter._structural_host["source_boxes"]
        sw_far = (
            sw_tree
            if np.dtype(sw_tree.dtype) == far_dt
            else packed(sw_tree, far_dt)
        )
        p2m_knl = (
            _b_p2m_tiled_knl(far_dt_str, n_rhs) if tiled else _b_p2m_knl(far_dt_str)
        )
        for lev in range(engine.nlevels):
            s0, s1 = int(lstarts_s[lev]), int(lstarts_s[lev + 1])
            if s0 == s1:
                continue
            lev_boxes = sboxes[s0:s1]
            box_gidx_h, dst_idx, p2m_mat_h, _ = (
                engine._get_leaf_box_gather_and_mats_host(lev, lev_boxes)
            )
            p2m_mat_t = engine._leaf_mat_transposed("p2m", lev, p2m_mat_h)
            p2m_knl(
                src_weights=sw_far,
                box_gidx=box_gidx_h,
                p2m_mat_t=p2m_mat_t,
                dst_idx=dst_idx,
                mpole=mpole_exps[lev],
            )
    _rec("form_multipoles", time.perf_counter() - t0)

    # 2. Coarsen multipoles (M2M)
    t0 = time.perf_counter()
    wh_signs_h = engine._wh_signs_host
    par_xor_t = _cached_transpose_2d(engine, "_b_par_xor_t", engine._par_xor_host)
    wh_fwd_knl = _b_wh_fwd_knl(far_dt_str)
    m2m_acc_knl = (
        _b_m2m_tiled_knl(far_dt_str, n_rhs, True)
        if tiled
        else _b_m2m_knl(far_dt_str, True)
    )
    n_orth = int(wh_signs_h.shape[0])
    for parent_lev in range(engine.nlevels - 2, 1, -1):
        hplan_dev = engine._get_hierarchy_plan(parent_lev)
        if hplan_dev is None:
            continue
        hplan = _mirror_hierarchy_plan(engine.queue, hplan_dev)
        if hplan.n_parents == 0:
            continue
        wh_buf = scratch.get(
            "b_wh_buf", (hplan.n_parents, n_orth, engine.n_modes, n_rhs), far_dt
        )
        wh_fwd_knl(
            mpole_child=mpole_exps[parent_lev + 1],
            child_ids=hplan.child_ids,
            child_valid=hplan.child_valid,
            wh_signs=wh_signs_h,
            wh_buf=wh_buf,
        )
        t_m2m_t = _cached_transpose_2d(hplan, "_b_t_m2m_t", hplan.t_m2m)
        m2m_acc_knl(
            wh_buf=wh_buf,
            t_m2m_t=t_m2m_t,
            par_xor_t=par_xor_t,
            dst_parent=hplan.parent_local_ids,
            mpole_parent=mpole_exps[parent_lev],
        )
    _rec("coarsen_multipoles", time.perf_counter() - t0)

    # 3. Direct near-field (List 1)
    pending_u_h: np.ndarray | None = None
    if not exclude_list1:
        t0 = time.perf_counter()
        if pde_eng is not None:
            can_reuse = cached_src_raw is not None and cached_src_act is not None
            if can_reuse and pde_eng.config.verify_reuse_encoded_src:
                from volumential.fmm.pde_conforming._native_c import (
                    run_verify_canonical_weights_native_c,
                )

                is_narrow = np.dtype(pde_eng.dtype) == np.dtype(np.float32)
                for k_chk in range(n_rhs):
                    diff_max, ref_max = run_verify_canonical_weights_native_c(
                        np.ascontiguousarray(sw_tree[:, k_chk]),
                        np.ascontiguousarray(sf_tree[:, k_chk]),
                        pde_eng._box_gidx_c_host,
                        pde_eng._nc_inv_w_unit_f64_host,
                        pde_eng._act_inv_vol_host,
                    )
                    if diff_max > (
                        (1e-5 if is_narrow else 1e-12) * max(ref_max, 1.0)
                        + (1e-6 if is_narrow else 1e-13)
                    ):
                        can_reuse = False
                        break
            if can_reuse:
                assert cached_src_raw is not None and cached_src_act is not None
                sr_b, sa_b = cached_src_raw, cached_src_act
            else:
                sr_b, sa_b = encode_pde_src_modes_batch_native_c(
                    pde_eng, sf_tree, is_weighted=False
                )
            defer_dec = bool(pde_eng.config.fuse_l2p)
            pending_u_h = eval_pde_direct_batch_native_c(
                pde_eng, sr_b, sa_b, pot_tree, defer_decode=defer_dec
            )
        elif engine._has_near_field:
            for k_i in range(n_rhs):
                res_k = engine.solve(
                    sw_tree[:, k_i],
                    sf_tree[:, k_i],
                    reorder_sources=False,
                    reorder_potentials=False,
                    list1_only=True,
                )
                pot_tree[:, k_i] += _unwrap_single_pot(engine.queue, res_k, dt)
        else:
            warn_missing_near_field(type(engine).__name__)
        _rec("eval_direct", time.perf_counter() - t0)

    # 4. Multipole-to-local (M2L) — scratch-pooled, OpenMP-zeroed
    t0 = time.perf_counter()
    local_exps: list[np.ndarray] = []
    for lev in range(engine.nlevels):
        n_b_lv = int(
            engine._level_start_box_nrs[lev + 1] - engine._level_start_box_nrs[lev]
        )
        loc_lv = scratch.get(f"b_loc_{lev}", (n_b_lv, engine.n_modes, n_rhs), far_dt)
        zero_array_native_c(loc_lv)
        local_exps.append(loc_lv)
    lstarts_totp = adapter._structural_host[
        "level_start_target_or_target_parent_box_nrs"
    ]
    for lev in range(2, engine.nlevels):
        if int(lstarts_totp[lev + 1]) <= int(lstarts_totp[lev]):
            continue
        plan_lv = engine._get_m2l_level_plan(lev)
        if not plan_lv.has_work:
            continue
        if engine.m2l_mode == "monomial_exp":
            run_taylor_level_monomial_exp_m2l_batch_native_c(
                engine.queue,
                plan_lv,
                mpole_exps[lev],
                local_exps[lev],
                dim=engine.dim,
                n_modes=engine.n_modes,
                use_fp16_e2e=engine._use_fp16_e2e,
                scratch_pool=scratch,
            )
        else:
            run_taylor_level_svd_m2l_batch_native_c(
                engine.queue,
                plan_lv,
                mpole_exps[lev],
                local_exps[lev],
                dim=engine.dim,
                n_modes=engine.n_modes,
                scratch_pool=scratch,
            )
    _rec("multipole_to_local", time.perf_counter() - t0)

    # 5. Adaptive 2:1 List 3 (M2P)
    t0 = time.perf_counter()
    if not engine._nc_l3_inputs_built:
        from volumential.fmm.native_driver import _build_list3_by_level_host

        l3_t, l3_s = engine.native_plan.traversal_plan.query_list3_pairs(queue=None)
        if l3_t.size > 0:
            engine._nc_l3_inputs_cache = _build_list3_by_level_host(
                l3_t,
                l3_s,
                adapter._structural_host["target_boxes"],
                engine.geometry.box_levels,
                engine.geometry.n_boxes,
                adapter.nlevels,
            )
        else:
            engine._nc_l3_inputs_cache = None
        engine._nc_l3_inputs_built = True
    if engine._nc_l3_inputs_cache is not None:
        tb_h, inf_h = engine._nc_l3_inputs_cache
        n_q_cell = int(engine.quad_order**engine.dim)
        l3_ow = _b_list34_knl(far_dt_str, False)
        sc_knl = _b_scatter_pot_knl(far_dt_str)
        if far_dt == dt:
            pot_far = pot_tree
        else:
            pot_far = scratch.get("b_pot_far_l3", (n_pts, n_rhs), far_dt)
            zero_array_native_c(pot_far)
        sep_list = (
            inf_h[0]
            if isinstance(inf_h, (list, tuple))
            and inf_h
            and isinstance(inf_h[0], (list, tuple))
            else inf_h
        )
        if engine._unequal_lists.active:
            engine._unequal_lists.list3(
                tb_h, sep_list, [mpole_exps], [pot_far], n_rhs=n_rhs
            )
            sep_list = []
        for src_lev in range(len(sep_list)):
            info_lv = sep_list[src_lev]
            if info_lv is None or int(getattr(info_lv, "count", 0)) == 0:
                continue
            plan_l3_dev = engine._list3_plan_cache.get(src_lev)
            if plan_l3_dev is None:
                tboxes_lv = np.asarray(
                    to_host(engine.queue, tb_h[src_lev]), dtype=np.int32
                )
                plan_l3_dev = engine._build_list3_level_plan(
                    src_lev, tboxes_lv, info_lv
                )
            if plan_l3_dev is None:
                continue
            pl3 = _mirror_list34_level_plan(engine.queue, plan_l3_dev)
            assert pl3.box_gidx is not None
            cm_l3 = _cached_transpose_last2(pl3, "_b_cm_re", pl3.case_mats_t_re)
            y_b = scratch.get("b_l3_y", (pl3.n_tgt_boxes, n_q_cell, n_rhs), far_dt)
            l3_ow(
                x_src=mpole_exps[src_lev],
                case_mats=cm_l3,
                pair_sbox=pl3.pair_sbox_rows,
                pair_case=pl3.pair_case_rows,
                pair_scale=pl3.pair_scale_rows,
                dst_idx=pl3.dst_idx,
                y_out=y_b,
            )
            sc_knl(y_box=y_b, box_gidx=pl3.box_gidx, pot=pot_far)
        if pot_far is not pot_tree:
            pot_tree += pot_far.astype(dt, copy=False)
    _rec("eval_multipoles", time.perf_counter() - t0)

    # 6. Adaptive 2:1 List 4 (P2L)
    t0 = time.perf_counter()
    if not engine._nc_l4_inputs_built:
        from volumential._runtime.traversal import _pairs_to_csr

        l4_t, l4_s = engine.native_plan.traversal_plan.query_list4_pairs(queue=None)
        if l4_t.size > 0:
            totp_h = adapter._structural_host["target_or_target_parent_boxes"]
            _, st_h, ls_h = _pairs_to_csr(totp_h, l4_t, l4_s)
            engine._nc_l4_inputs_cache = (st_h, ls_h)
        else:
            engine._nc_l4_inputs_cache = None
        engine._nc_l4_inputs_built = True
    if engine._nc_l4_inputs_cache is not None:
        st_h, ls_h = engine._nc_l4_inputs_cache
        n_q_cell = int(engine.quad_order**engine.dim)
        totp_arr = adapter.target_or_target_parent_boxes
        if engine._unequal_lists.active:
            engine._unequal_lists.list4(
                totp_arr,
                st_h,
                ls_h,
                [packed(sw_tree, far_dt)],
                [local_exps],
                n_rhs=n_rhs,
            )
            st_h = None
    if engine._nc_l4_inputs_cache is not None and st_h is not None:
        cache_key = (int(ls_h.size), int(st_h.size), int(totp_arr.size))
        if cache_key not in engine._list4_plan_cache:
            engine._list4_plan_cache[cache_key] = engine._build_list4_device_plan(
                adapter.level_start_target_or_target_parent_box_nrs,
                totp_arr,
                st_h,
                ls_h,
            )
        plan_l4_dev = engine._list4_plan_cache[cache_key]
        if plan_l4_dev is not None:
            pl4 = _mirror_list4_plan(engine.queue, plan_l4_dev)
            sw_far = packed(sw_tree, far_dt)
            x_src_b = scratch.get(
                "b_l4_x", (pl4.n_src_boxes, n_q_cell, n_rhs), far_dt
            )
            _b_gather_weights_knl(far_dt_str)(
                src_weights=sw_far, box_gidx=pl4.src_gidx, x_src=x_src_b
            )
            l4_acc = _b_list34_knl(far_dt_str, True)
            for lev, plv in pl4.level_plans:
                cm_l4 = _cached_transpose_last2(plv, "_b_cm_re", plv.case_mats_t_re)
                l4_acc(
                    x_src=x_src_b,
                    case_mats=cm_l4,
                    pair_sbox=plv.pair_sbox_rows,
                    pair_case=plv.pair_case_rows,
                    pair_scale=plv.pair_scale_rows,
                    dst_idx=plv.dst_idx,
                    y_out=local_exps[lev],
                )
    _rec("form_locals", time.perf_counter() - t0)

    # 7. Refine locals (L2L)
    t0 = time.perf_counter()
    l2l_knl = _b_l2l_knl(far_dt_str)
    wh_bwd_knl = _b_wh_bwd_knl(far_dt_str)
    for parent_lev in range(2, engine.nlevels - 1):
        hplan_dev = engine._get_hierarchy_plan(parent_lev)
        if hplan_dev is None:
            continue
        hplan = _mirror_hierarchy_plan(engine.queue, hplan_dev)
        if hplan.n_parents == 0 or hplan.n_active_children == 0:
            continue
        wh_loc = scratch.get(
            "b_wh_loc", (hplan.n_parents, n_orth, engine.n_modes, n_rhs), far_dt
        )
        l2l_knl(
            loc_parent=local_exps[parent_lev],
            src_parent=hplan.parent_local_ids,
            t_l2l_val=hplan.t_l2l_val,
            t_l2l_row=hplan.t_l2l_row,
            wh_loc=wh_loc,
        )
        wh_bwd_knl(
            wh_loc=wh_loc,
            wh_signs=wh_signs_h,
            child_parent_idx=hplan.active_child_parent,
            child_oct=hplan.active_child_oct,
            child_dst=hplan.active_child_dst,
            loc_child=local_exps[parent_lev + 1],
        )
    _rec("refine_locals", time.perf_counter() - t0)

    # 8. Evaluate locals (L2P)
    t0 = time.perf_counter()
    lstarts_t = adapter._structural_host["level_start_target_box_nrs"]
    tboxes_h = adapter._structural_host["target_boxes"]
    if pde_eng is not None:
        plan_pde = pde_eng.plan
        st0 = pde_eng._target_states[0]
        pde_dt = np.dtype(pde_eng.dtype)
        if pending_u_h is not None:
            u_h_b = pending_u_h
        else:
            u_h_b = pde_eng._nc_scratch.get(
                "b_u_h_l2p", (plan_pde.n_tboxes, pde_eng.n_tgt_H, n_rhs), pde_dt
            )
            zero_array_native_c(u_h_b)
        extra_tail_by_lev: dict[
            int, tuple[np.ndarray, Any, np.ndarray, np.ndarray | None]
        ] = {}
        for lev in range(engine.nlevels):
            s0, s1 = int(lstarts_t[lev]), int(lstarts_t[lev + 1])
            if s0 == s1:
                continue
            loc_view = local_exps[lev]
            lev_start_ibox = int(engine._level_start_box_nrs[lev])
            if lev not in pde_eng._l2p_box_host_cache:
                tboxes_lv = tboxes_h[s0:s1].astype(np.int32)
                tgt_pos = pde_eng._box_to_tgt_pos[tboxes_lv].astype(np.int32)
                valid = tgt_pos >= 0
                tboxes_lv, tgt_pos = tboxes_lv[valid], tgt_pos[valid]
                loc_ids = np.ascontiguousarray(
                    tboxes_lv - lev_start_ibox, dtype=np.int32
                )
                tgt_gidx_lv = (
                    None
                    if pde_eng.is_homogeneous
                    else np.ascontiguousarray(
                        pde_eng._tgt_gidx_c_host[tgt_pos], dtype=np.int32
                    )
                )
                pde_eng._l2p_box_host_cache[lev] = (
                    np.ascontiguousarray(tgt_pos, dtype=np.int32),
                    loc_ids,
                    tgt_gidx_lv,
                )
            tgt_pos_h, loc_ids_h, tgt_gidx_lv_h = pde_eng._l2p_box_host_cache[lev]
            if int(tgt_pos_h.size) == 0:
                continue
            loc_in = (
                loc_view
                if np.dtype(loc_view.dtype) == pde_dt
                else packed(loc_view, pde_dt)
            )
            info = st0.l2p_by_lev[lev]
            _run_parity_matvec_batch_native_c(
                loc_in,
                info["D_pmat"],
                u_h_b,
                src_idx=loc_ids_h,
                dst_idx=tgt_pos_h,
                accumulate=True,
                queue=engine.queue,
            )
            if info["tail_oct_pmat"] is not None:
                loc_lv_h = engine._solver_calls.hold(
                    f"b leaf tail {lev}", loc_in[loc_ids_h]
                )
                extra_tail_by_lev[lev] = (
                    loc_lv_h,
                    info["tail_oct_pmat"],
                    tgt_pos_h,
                    tgt_gidx_lv_h,
                )
        decode_pde_u_h_batch_native_c(
            pde_eng,
            u_h_b,
            pot_tree,
            accumulate=True,
            extra_tail_by_lev=extra_tail_by_lev or None,
        )
    else:
        l2p_knl = (
            _b_l2p_tiled_knl(far_dt_str, n_rhs, True)
            if tiled
            else _b_l2p_knl(far_dt_str, True)
        )
        if far_dt == dt:
            pot_far = pot_tree
        else:
            pot_far = scratch.get("b_pot_far_l2p", (n_pts, n_rhs), far_dt)
            zero_array_native_c(pot_far)
        for lev in range(engine.nlevels):
            s0, s1 = int(lstarts_t[lev]), int(lstarts_t[lev + 1])
            if s0 == s1:
                continue
            lev_boxes = tboxes_h[s0:s1]
            box_gidx_h, src_idx, _, l2p_mat_h = (
                engine._get_leaf_box_gather_and_mats_host(lev, lev_boxes)
            )
            l2p_mat_t = engine._leaf_mat_transposed("l2p", lev, l2p_mat_h)
            l2p_knl(
                loc=local_exps[lev],
                src_idx=src_idx,
                l2p_mat_t=l2p_mat_t,
                box_gidx=box_gidx_h,
                pot=pot_far,
            )
        if pot_far is not pot_tree:
            pot_tree += pot_far.astype(dt, copy=False)
    _rec("eval_locals", time.perf_counter() - t0)
    return pot_tree


def run_taylor_solve_batch_native_c(
    engine: Any,
    src_weights_batch: np.ndarray,
    src_func_batch: np.ndarray,
    *,
    rhs_axis: int = 0,
    timing_data: dict[str, Any] | None = None,
    reorder_sources: bool = True,
    reorder_potentials: bool = True,
    list1_only: bool = False,
    exclude_list1: bool = False,
    max_k_chunk: int | None = None,
) -> np.ndarray:
    """Solve ``K`` simultaneous RHS densities on :class:`TaylorM2LFarFieldEngine`.

    Parameters
    ----------
    engine:
        A :class:`~volumential.fmm.taylor_m2l.TaylorM2LFarFieldEngine` configured
        with ``backend="loopty-c"``.
    src_weights_batch:
        Weighted source densities of shape ``(K, n_pts)`` (``rhs_axis=0``) or
        ``(n_pts, K)`` (``rhs_axis=-1``).
    src_func_batch:
        Unweighted source densities matching *src_weights_batch* shape.
    rhs_axis:
        Batch axis (``0`` for ``(K, n_pts)``, ``-1`` or ``1`` for ``(n_pts, K)``).
    timing_data:
        Optional dictionary populated with stage timings in seconds.
    reorder_sources:
        Whether inputs are in user source order and must be reordered to tree order.
    reorder_potentials:
        Whether to reorder output potentials back to user target order.
    list1_only:
        If ``True``, evaluate only the near-field List-1 operator.
    exclude_list1:
        If ``True``, evaluate only the far-field operator (omitting List 1).
    max_k_chunk:
        Optional upper cap on simultaneous RHS columns processed per native-C
        pass (defaults to ``16`` for ``fp32`` and ``8`` for ``fp64`` so
        L2/L3 caches stay hot even for large ``K``).

    Returns
    -------
    numpy.ndarray
        Potentials matching the input batch layout and ``engine.dtype``.
    """
    sw_in = np.asarray(to_host(engine.queue, src_weights_batch))
    sf_in = np.asarray(to_host(engine.queue, src_func_batch))
    if sw_in.ndim != 2 or sf_in.ndim != 2 or sw_in.shape != sf_in.shape:
        raise ValueError(
            "solve_batch expects 2D src_weights_batch and src_func_batch of "
            f"matching shape, got {sw_in.shape} and {sf_in.shape}"
        )
    if rhs_axis not in (0, -1, 1):
        raise ValueError(f"rhs_axis must be 0 or -1, got {rhs_axis!r}")
    trailing = rhs_axis != 0
    n_pts_exp = int(engine.tree.nsources)
    if trailing:
        n_pts, n_rhs = int(sw_in.shape[0]), int(sw_in.shape[1])
    else:
        n_rhs, n_pts = int(sw_in.shape[0]), int(sw_in.shape[1])
    if n_pts != n_pts_exp:
        raise ValueError(
            f"Expected n_pts={n_pts_exp}, got shape {sw_in.shape} for "
            f"rhs_axis={rhs_axis}"
        )

    dt = np.dtype(engine.dtype)
    if n_rhs == 0:
        out_shape = (n_pts, 0) if trailing else (0, n_pts)
        return np.zeros(out_shape, dtype=dt)

    # Single-RHS / complex / Bessel-exp / RSR fast path: zero batch overhead,
    # zero OpenCL launches on loopty-c, exact 1.00x parity with solve()
    if (
        n_rhs == 1
        or engine.is_complex
        or (
            engine.m2l_mode == "monomial_exp"
            and engine.basis_kind in ("legendre", "recurrence")
        )
        or engine.m2m_mode == "rotate_shift_rotate"
    ):
        out_cols = np.empty((n_pts, n_rhs), dtype=dt)
        stage_totals_1: dict[str, float] | None = (
            {} if timing_data is not None else None
        )
        for k_i in range(n_rhs):
            sw_k = sw_in[:, k_i] if trailing else sw_in[k_i]
            sf_k = sf_in[:, k_i] if trailing else sf_in[k_i]
            td_k: dict[str, Any] | None = {} if stage_totals_1 is not None else None
            res_k = engine.solve(
                sw_k,
                sf_k,
                timing_data=td_k,
                reorder_sources=reorder_sources,
                reorder_potentials=reorder_potentials,
                list1_only=list1_only,
                exclude_list1=exclude_list1,
            )
            out_cols[:, k_i] = _unwrap_single_pot(engine.queue, res_k, dt)
            if stage_totals_1 is not None and td_k is not None:
                for st_name, st_val in td_k.items():
                    if isinstance(st_val, dict) and "wall_elapsed" in st_val:
                        v = float(st_val["wall_elapsed"])
                    elif isinstance(st_val, (int, float)):
                        v = float(st_val)
                    else:
                        continue
                    stage_totals_1[st_name] = stage_totals_1.get(st_name, 0.0) + v
        if timing_data is not None and stage_totals_1 is not None:
            timing_data.update(stage_totals_1)
        return out_cols if trailing else np.ascontiguousarray(out_cols.T)

    # Fused OpenMP pack/reorder + chunked execution + fused OpenMP unpack/reorder
    dt_str = dt.str
    scratch = engine._nc_scratch
    u2t_i32: np.ndarray | None = None
    if reorder_sources:
        if engine._user_source_ids_host is None:
            engine._user_source_ids_host = np.ascontiguousarray(
                to_host(engine.queue, engine.tree.user_source_ids)
            )
        u2t_i32 = getattr(engine, "_user_source_ids_i32_host", None)
        if u2t_i32 is None:
            u2t_i32 = np.ascontiguousarray(
                engine._user_source_ids_host, dtype=np.int32
            )
            engine._user_source_ids_i32_host = u2t_i32
    s2u_i32: np.ndarray | None = None
    if reorder_potentials:
        if engine._sorted_target_ids_host is None:
            engine._sorted_target_ids_host = np.ascontiguousarray(
                to_host(engine.queue, engine.tree.sorted_target_ids)
            )
        s2u_i32 = getattr(engine, "_sorted_target_ids_i32_host", None)
        if s2u_i32 is None:
            s2u_i32 = np.ascontiguousarray(
                engine._sorted_target_ids_host, dtype=np.int32
            )
            engine._sorted_target_ids_i32_host = s2u_i32

    sw_c = np.ascontiguousarray(sw_in, dtype=dt)
    sf_c = np.ascontiguousarray(sf_in, dtype=dt)

    if max_k_chunk is None:
        max_c = 16 if np.dtype(engine.work_dtype) == np.dtype(np.float32) else 8
    else:
        max_c = max(1, int(max_k_chunk))

    chunks = _decompose_k_chunks(n_rhs, max_c)
    stage_totals: dict[str, float] | None = {} if timing_data is not None else None
    out_arr = np.empty((n_pts, n_rhs) if trailing else (n_rhs, n_pts), dtype=dt)
    k0 = 0
    for c_sz in chunks:
        k1 = k0 + c_sz
        if c_sz == 1:
            sw_1 = np.ascontiguousarray(sw_c[:, k0] if trailing else sw_c[k0])
            sf_1 = np.ascontiguousarray(sf_c[:, k0] if trailing else sf_c[k0])
            td_k = {} if stage_totals is not None else None
            res_k = engine.solve(
                sw_1,
                sf_1,
                timing_data=td_k,
                reorder_sources=reorder_sources,
                reorder_potentials=reorder_potentials,
                list1_only=list1_only,
                exclude_list1=exclude_list1,
            )
            p_1 = _unwrap_single_pot(engine.queue, res_k, dt)
            if trailing:
                out_arr[:, k0] = p_1
            else:
                out_arr[k0] = p_1
            if stage_totals is not None and td_k is not None:
                for st_name, st_val in td_k.items():
                    if isinstance(st_val, dict) and "wall_elapsed" in st_val:
                        v = float(st_val["wall_elapsed"])
                    elif isinstance(st_val, (int, float)):
                        v = float(st_val)
                    else:
                        continue
                    stage_totals[st_name] = stage_totals.get(st_name, 0.0) + v
            k0 = k1
            continue

        # Pack chunk into scratch-pooled tree-ordered (n_pts, c_sz) in parallel.
        # The calls read arrays of the caller, so they are not kept.
        if not trailing:
            sw_tree = scratch.get("b_sw_tree", (n_pts, c_sz), dt)
            sf_tree = scratch.get("b_sf_tree", (n_pts, c_sz), dt)
            if u2t_i32 is not None:
                pk_knl = _b_pack_lead_perm_knl(dt_str)
                pk_knl.call_once(src_k_n=sw_c[k0:k1], perm=u2t_i32, dst_n_k=sw_tree)
                pk_knl.call_once(src_k_n=sf_c[k0:k1], perm=u2t_i32, dst_n_k=sf_tree)
            else:
                pk_knl = _b_pack_lead_knl(dt_str)
                pk_knl.call_once(src_k_n=sw_c[k0:k1], dst_n_k=sw_tree)
                pk_knl.call_once(src_k_n=sf_c[k0:k1], dst_n_k=sf_tree)
        else:
            sw_sl = np.ascontiguousarray(sw_c[:, k0:k1], dtype=dt)
            sf_sl = np.ascontiguousarray(sf_c[:, k0:k1], dtype=dt)
            if u2t_i32 is not None:
                sw_tree = scratch.get("b_sw_tree", (n_pts, c_sz), dt)
                sf_tree = scratch.get("b_sf_tree", (n_pts, c_sz), dt)
                pk_t = _b_pack_trail_perm_knl(dt_str)
                pk_t.call_once(src_n_k=sw_sl, perm=u2t_i32, dst_n_k=sw_tree)
                pk_t.call_once(src_n_k=sf_sl, perm=u2t_i32, dst_n_k=sf_tree)
            else:
                sw_tree = engine._solver_calls.hold("b weights", sw_sl)
                sf_tree = engine._solver_calls.hold("b values", sf_sl)

        pot_tree = _run_chunk_solve_batch_native_c(
            engine,
            sw_tree,
            sf_tree,
            list1_only=list1_only,
            exclude_list1=exclude_list1,
            stage_totals=stage_totals,
        )

        # Unpack & reorder directly into caller output array in parallel
        if not trailing:
            if s2u_i32 is not None:
                _b_unpack_lead_perm_knl(dt_str)(
                    src_n_k=pot_tree, perm=s2u_i32, dst_k_n=out_arr[k0:k1]
                )
            else:
                _b_unpack_lead_knl(dt_str)(src_n_k=pot_tree, dst_k_n=out_arr[k0:k1])
        elif s2u_i32 is not None:
            if c_sz == n_rhs:
                _b_pack_trail_perm_knl(dt_str)(
                    src_n_k=pot_tree, perm=s2u_i32, dst_n_k=out_arr
                )
            else:
                pot_u = scratch.get("b_pot_u", (n_pts, c_sz), dt)
                _b_pack_trail_perm_knl(dt_str)(
                    src_n_k=pot_tree, perm=s2u_i32, dst_n_k=pot_u
                )
                out_arr[:, k0:k1] = pot_u
        else:
            out_arr[:, k0:k1] = pot_tree
        k0 = k1

    if timing_data is not None and stage_totals is not None:
        timing_data.update(stage_totals)

    return out_arr


__all__ = [
    "all_taylor_batch_native_c_schedules",
    "clear_taylor_batch_native_c_cache",
    "decode_pde_u_h_batch_native_c",
    "encode_pde_src_modes_batch_native_c",
    "eval_pde_direct_batch_native_c",
    "run_taylor_level_monomial_exp_m2l_batch_native_c",
    "run_taylor_level_svd_m2l_batch_native_c",
    "run_taylor_solve_batch_native_c",
    "taylor_batch_add_disp_cpu_kernel",
    "taylor_batch_box_disp_mass_cpu_kernel",
    "taylor_batch_compressed_list1_csr_cpu_kernel",
    "taylor_batch_compressed_list1_csr_tail_tiled_cpu_kernel",
    "taylor_batch_compressed_list1_csr_tiled_cpu_kernel",
    "taylor_batch_dense_matvec_cpu_kernel",
    "taylor_batch_dense_matvec_tiled_cpu_kernel",
    "taylor_batch_e2e_merge_cpu_kernel",
    "taylor_batch_e2e_merge_tiled_cpu_kernel",
    "taylor_batch_e2e_precomp_csr_cpu_kernel",
    "taylor_batch_e2e_precomp_csr_tail_tiled_cpu_kernel",
    "taylor_batch_e2e_precomp_csr_tiled_cpu_kernel",
    "taylor_batch_e2e_precomp_fp16_csr_cpu_kernel",
    "taylor_batch_e2e_precomp_fp16_csr_tail_tiled_cpu_kernel",
    "taylor_batch_e2e_precomp_fp16_csr_tiled_cpu_kernel",
    "taylor_batch_e2e_split_y_cpu_kernel",
    "taylor_batch_e2e_split_y_tiled_cpu_kernel",
    "taylor_batch_e2e_split_z_cpu_kernel",
    "taylor_batch_e2e_split_z_tiled_cpu_kernel",
    "taylor_batch_e2t_azimuthal_cpu_kernel",
    "taylor_batch_e2t_azimuthal_tiled_cpu_kernel",
    "taylor_batch_e2t_radial_cone_cpu_kernel",
    "taylor_batch_e2t_radial_cone_tiled_cpu_kernel",
    "taylor_batch_extract_modes_scaled_to_k_minor_cpu_kernel",
    "taylor_batch_extract_modes_to_k_minor_cpu_kernel",
    "taylor_batch_gather_box_weights_cpu_kernel",
    "taylor_batch_gather_to_k_major_cpu_kernel",
    "taylor_batch_l2l_apply_wh_cpu_kernel",
    "taylor_batch_l2p_cpu_kernel",
    "taylor_batch_l2p_tiled_cpu_kernel",
    "taylor_batch_list34_csr_cpu_kernel",
    "taylor_batch_m2m_apply_wh_cpu_kernel",
    "taylor_batch_m2m_apply_wh_tiled_cpu_kernel",
    "taylor_batch_monopole_csr_cpu_kernel",
    "taylor_batch_octant_butterfly_scatter_cpu_kernel",
    "taylor_batch_octant_butterfly_tiled_cpu_kernel",
    "taylor_batch_octant_wh_bwd_cpu_kernel",
    "taylor_batch_octant_wh_fwd_cpu_kernel",
    "taylor_batch_orbit_apply_scatter_cpu_kernel",
    "taylor_batch_orbit_apply_tail_tiled_cpu_kernel",
    "taylor_batch_orbit_apply_tiled_cpu_kernel",
    "taylor_batch_orbit_pack_src_cpu_kernel",
    "taylor_batch_orbit_pack_tiled_cpu_kernel",
    "taylor_batch_p2m_cpu_kernel",
    "taylor_batch_p2m_tiled_cpu_kernel",
    "taylor_batch_pack_leading_cpu_kernel",
    "taylor_batch_pack_leading_perm_cpu_kernel",
    "taylor_batch_pack_trailing_perm_cpu_kernel",
    "taylor_batch_parity_matvec_box_scale_cpu_kernel",
    "taylor_batch_parity_matvec_bscale_tiled_cpu_kernel",
    "taylor_batch_parity_matvec_cpu_kernel",
    "taylor_batch_parity_matvec_tiled_cpu_kernel",
    "taylor_batch_scatter_pot_cpu_kernel",
    "taylor_batch_sparse_apply_cpu_kernel",
    "taylor_batch_sparse_apply_tiled_cpu_kernel",
    "taylor_batch_stream_step_cpu_kernel",
    "taylor_batch_stream_step_tail_tiled_cpu_kernel",
    "taylor_batch_stream_step_tiled_cpu_kernel",
    "taylor_batch_svd_m2l_csr_cpu_kernel",
    "taylor_batch_svd_m2l_csr_tiled_cpu_kernel",
    "taylor_batch_svd_proj_cpu_kernel",
    "taylor_batch_svd_proj_tail_tiled_cpu_kernel",
    "taylor_batch_svd_proj_tiled_cpu_kernel",
    "taylor_batch_t2e_azimuthal_cpu_kernel",
    "taylor_batch_t2e_azimuthal_k_tiled_cpu_kernel",
    "taylor_batch_t2e_azimuthal_tiled_cpu_kernel",
    "taylor_batch_t2e_radial_cone_cpu_kernel",
    "taylor_batch_t2e_radial_cone_tiled_cpu_kernel",
    "taylor_batch_unpack_leading_cpu_kernel",
    "taylor_batch_unpack_leading_perm_cpu_kernel",
]
