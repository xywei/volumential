# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportUndefinedVariable=false
"""Natural-boundary single-RHS far-field & pack/unpack kernels for batched TaylorM2L.

Every far-field operator is authored once as a textbook single-RHS ``@kernel``
and lifted onto generic runtime ``K`` or compile-time AVX-512 ``tile_k``
(``4``, ``8``, ``16``) via :meth:`~loopty.Schedule.batch` and
:meth:`~loopty.Schedule.split` (``tail="peel"``), eliminating all hand-written
``_tiled`` and ``_tail_tiled`` kernel clones.
"""

from __future__ import annotations

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Ragged,
    Real,
    dims,
    kernel,
    let,
    scratch,
)
from loopty.math import where

from volumential.fmm.taylor_m2l.kernels import _unpack_fp16_expr


(
    _nb_pts,
    _nb_boxes,
    _nb_d0,
    _nb_d1,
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
    "nb_pts nb_boxes nb_d0 nb_d1 nb_src nb_tgt nb_out nb_parents nb_children "
    "nb_orth nb_slabs nb_merge_k nb_q nb_modes nb_k_sp nb_k_l2l nb_lam nb_m "
    "nb_m_ev nb_m_od nb_ch_p nb_ch_ev nb_ch_od nb_rad nb_exp nb_cids nb_quad "
    "nb_rank nb_cases nb_in nb_out_d nb_par nb_oct nb_pairs nb_rhs"
)

_bpairs = Ragged("bpairs")
_bring_modes = Ragged("bring_modes")
_bprow = Ragged("bprow")

_T_val_b = DType("T_val_b", default=Real, kind="floating")
_T_mat_b = DType("T_mat_b", default=Real, kind="floating")
_T_out_b = DType("T_out_b", default=Real, kind="floating")

#: L3-resident box chunk size for box-independent T2E / E2T stages.
_M2L_BOX_CHUNK = 256


# ---------------------------------------------------------------------------
# 1. Pack / Unpack / Gather / Extract / Scatter Kernels (8 compact kernels)
# ---------------------------------------------------------------------------


@kernel
def taylor_batch_transpose_cpu_kernel(
    src: Arr[Fin[_nb_d0], Fin[_nb_d1], _T_val_b],
    dst: Arr[Fin[_nb_d1], Fin[_nb_d0], _T_out_b],
):
    """Parallel OpenMP 2D transpose (pack ``(K, N)->(N, K)`` or unpack)."""
    for i in dst.dom:
        for j in dst.dom[i]:
            dst[i, j] = src[j, i]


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
    """Extract and box-scale Chebyshev modes to ``(n_b, n_m, K)``."""
    for b in src_raw.dom:
        sc = let(box_scale[b])
        for m in mode_flat_idx.dom:
            mi = mode_flat_idx[m]
            for k in src_raw.dom[b, m]:
                src_raw[b, m, k] = sc * cheb_k[k, b, mi]


@kernel
def _taylor_gather_leaf_single(
    src_weights: Arr[Fin[_nb_pts], _T_val_b],
    box_gidx: Arr[Fin[_nb_boxes], Fin[_nb_q], Fin[_nb_pts]],
    x_src: Arr[Fin[_nb_boxes], Fin[_nb_q], _T_out_b],
):
    """Single-RHS leaf-weight gather lifted via ``Schedule.batch``."""
    for b in x_src.dom:
        for q in x_src.dom[b]:
            x_src[b, q] = src_weights[box_gidx[b, q]]


@kernel
def _taylor_scatter_pot_single(
    y_box: Arr[Fin[_nb_boxes], Fin[_nb_q], _T_val_b],
    box_gidx: Arr[Fin[_nb_boxes], Fin[_nb_q], Distinct[Fin[_nb_pts]]],
    pot: Arr[Fin[_nb_pts], _T_out_b],
):
    """Single-RHS per-box potential scatter-add lifted via ``Schedule.batch``."""
    for b in y_box.dom:
        for q in y_box.dom[b]:
            pot[box_gidx[b, q]] += y_box[b, q]


# ---------------------------------------------------------------------------
# 2. Natural Single-RHS Far-Field Operators (lifted via Schedule.batch)
# ---------------------------------------------------------------------------


@kernel
def _taylor_p2m_single(
    src_weights: Arr[Fin[_nb_pts], _T_val_b],
    box_gidx: Arr[Fin[_nb_boxes], Fin[_nb_q], Fin[_nb_pts]],
    p2m_mat_t: Arr[Fin[_nb_modes], Fin[_nb_q], _T_mat_b],
    dst_idx: Arr[Fin[_nb_boxes], Distinct[Fin[_nb_out]]],
    mpole: Arr[Fin[_nb_out], Fin[_nb_modes], _T_out_b],
):
    """Single-RHS Taylor P2M lifted via ``Schedule.batch``."""
    for b in box_gidx.dom:
        db = dst_idx[b]
        for m in p2m_mat_t.dom:
            acc = scratch(Fin[1], dtype=_T_out_b)
            acc[0] = 0.0
            for q in p2m_mat_t.dom[m]:
                pm = let(p2m_mat_t[m, q])
                gi = box_gidx[b, q]
                acc[0] += pm * src_weights[gi]
            mpole[db, m] = acc[0]


@kernel
def _taylor_octant_wh_fwd_single(
    mpole_child: Arr[Fin[_nb_src], Fin[_nb_modes], _T_val_b],
    child_ids: Arr[Fin[_nb_parents], Fin[_nb_orth], Fin[_nb_src]],
    child_valid: Arr[Fin[_nb_parents], Fin[_nb_orth], _T_mat_b],
    wh_signs: Arr[Fin[_nb_orth], Fin[_nb_orth], _T_mat_b],
    wh_buf: Arr[Fin[_nb_parents], Fin[_nb_orth], Fin[_nb_modes], _T_out_b],
):
    """Single-RHS forward Walsh--Hadamard octant butterfly."""
    for p in wh_buf.dom:
        for ko in wh_buf.dom[p]:
            for mu in wh_buf.dom[p, ko]:
                wh_buf[p, ko, mu] = 0.0
            for c in child_ids.dom[p]:
                sc = let(wh_signs[ko, c] * child_valid[p, c])
                cid = child_ids[p, c]
                for mu2 in wh_buf.dom[p, ko]:
                    wh_buf[p, ko, mu2] += sc * mpole_child[cid, mu2]


@kernel
def _taylor_m2m_apply_wh_single(
    wh_buf: Arr[Fin[_nb_parents], Fin[_nb_orth], Fin[_nb_modes], _T_val_b],
    t_m2m_t: Arr[Fin[_nb_modes], Fin[_nb_modes], _T_mat_b],
    par_xor_t: Arr[Fin[_nb_modes], Fin[_nb_modes], Fin[_nb_orth]],
    dst_parent: Arr[Fin[_nb_parents], Distinct[Fin[_nb_out]]],
    mpole_parent: Arr[Fin[_nb_out], Fin[_nb_modes], _T_out_b],
    *,
    accumulate: Const[bool] = True,
):
    """Single-RHS orthant Taylor M2M apply lifted via ``Schedule.batch``."""
    for p in wh_buf.dom:
        dp = dst_parent[p]
        for nu in t_m2m_t.dom:
            acc = scratch(Fin[1], dtype=_T_out_b)
            acc[0] = 0.0
            for mu in t_m2m_t.dom[nu]:
                tv = let(t_m2m_t[nu, mu])
                px = par_xor_t[nu, mu]
                acc[0] += tv * wh_buf[p, px, mu]
            if accumulate:
                mpole_parent[dp, nu] += acc[0]
            else:
                mpole_parent[dp, nu] = acc[0]


@kernel
def _taylor_l2l_apply_wh_single(
    loc_parent: Arr[Fin[_nb_src], Fin[_nb_modes], _T_val_b],
    src_parent: Arr[Fin[_nb_parents], Fin[_nb_src]],
    t_l2l_val: Arr[Fin[_nb_orth], Fin[_nb_k_l2l], Fin[_nb_modes], _T_mat_b],
    t_l2l_row: Arr[Fin[_nb_orth], Fin[_nb_k_l2l], Fin[_nb_modes], Fin[_nb_modes]],
    wh_loc: Arr[Fin[_nb_parents], Fin[_nb_orth], Fin[_nb_modes], _T_out_b],
):
    """Single-RHS L2L projection into packed Walsh--Hadamard sectors."""
    for p in wh_loc.dom:
        sp = src_parent[p]
        for ko in wh_loc.dom[p]:
            for mu0 in wh_loc.dom[p, ko]:
                wh_loc[p, ko, mu0] = 0.0
            for s in t_l2l_val.dom[ko]:
                for mu in wh_loc.dom[p, ko]:
                    tv = let(t_l2l_val[ko, s, mu])
                    rw = t_l2l_row[ko, s, mu]
                    wh_loc[p, ko, mu] += tv * loc_parent[sp, rw]


@kernel
def _taylor_octant_wh_bwd_single(
    wh_loc: Arr[Fin[_nb_parents], Fin[_nb_orth], Fin[_nb_modes], _T_val_b],
    wh_signs: Arr[Fin[_nb_orth], Fin[_nb_orth], _T_mat_b],
    child_parent_idx: Arr[Fin[_nb_children], Fin[_nb_parents]],
    child_oct: Arr[Fin[_nb_children], Fin[_nb_orth]],
    child_dst: Arr[Fin[_nb_children], Distinct[Fin[_nb_out]]],
    loc_child: Arr[Fin[_nb_out], Fin[_nb_modes], _T_out_b],
):
    """Single-RHS inverse Walsh--Hadamard butterfly for child locals."""
    for i in child_dst.dom:
        p = child_parent_idx[i]
        c = child_oct[i]
        cd = child_dst[i]
        for ko in wh_signs.dom:
            sg = let(wh_signs[ko, c])
            for mu in loc_child.dom[cd]:
                loc_child[cd, mu] += sg * wh_loc[p, ko, mu]


@kernel
def _taylor_l2p_single(
    loc: Arr[Fin[_nb_src], Fin[_nb_modes], _T_val_b],
    src_idx: Arr[Fin[_nb_boxes], Fin[_nb_src]],
    l2p_mat_t: Arr[Fin[_nb_q], Fin[_nb_modes], _T_mat_b],
    box_gidx: Arr[Fin[_nb_boxes], Fin[_nb_q], Distinct[Fin[_nb_pts]]],
    pot: Arr[Fin[_nb_pts], _T_out_b],
    *,
    accumulate: Const[bool] = False,
):
    """Single-RHS Taylor L2P lifted via ``Schedule.batch``."""
    for b in src_idx.dom:
        sb = src_idx[b]
        for q in l2p_mat_t.dom:
            gi = box_gidx[b, q]
            acc = scratch(Fin[1], dtype=_T_out_b)
            acc[0] = 0.0
            for m in l2p_mat_t.dom[q]:
                lm = let(l2p_mat_t[q, m])
                acc[0] += lm * loc[sb, m]
            if accumulate:
                pot[gi] += acc[0]
            else:
                pot[gi] = acc[0]


@kernel
def _taylor_sparse_apply_single(
    inp: Arr[Fin[_nb_boxes], Fin[_nb_in], _T_val_b],
    w_val_t: Arr[Fin[_nb_out_d], Fin[_nb_k_sp], _T_mat_b],
    w_col_t: Arr[Fin[_nb_out_d], Fin[_nb_k_sp], Fin[_nb_in]],
    scale: _T_mat_b,
    out: Arr[Fin[_nb_boxes], Fin[_nb_out_d], _T_out_b],
    *,
    accumulate: Const[bool] = False,
):
    """Single-RHS sparse block apply (swaps, C2F, F2C) via ``Schedule.batch``."""
    for b in out.dom:
        for r in out.dom[b]:
            acc = scratch(Fin[1], dtype=_T_out_b)
            acc[0] = 0.0
            for s in w_val_t.dom[r]:
                wv = let(scale * w_val_t[r, s])
                wc = w_col_t[r, s]
                acc[0] += wv * inp[b, wc]
            if accumulate:
                out[b, r] += acc[0]
            else:
                out[b, r] = acc[0]


@kernel
def _taylor_t2e_radial_cone_single(
    f_buf: Arr[Fin[_nb_boxes], Fin[2], Fin[_nb_rad], Fin[_nb_ch_p], _T_val_b],
    lam2: Arr[Fin[_nb_lam], _T_mat_b],
    t2e_lm: Arr[Fin[_nb_lam], Fin[_nb_ch_p], _T_mat_b],
    t2e_lm_srho: Arr[Fin[_nb_lam], Fin[_nb_ch_p], _T_mat_b],
    odd_sgn: _T_mat_b,
    c_out: Arr[Fin[_nb_boxes], Fin[_nb_lam], Fin[_nb_ch_p], _T_out_b],
):
    """Single-RHS single-cone Horner radial T2E lifted via ``Schedule.batch``."""
    for b in c_out.dom:
        for j in c_out.dom[b]:
            l2 = let(lam2[j])
            for c in c_out.dom[b, j]:
                lm_v = let(t2e_lm[j, c])
                lms_v = let(odd_sgn * t2e_lm_srho[j, c])
                acc = scratch(Fin[1], dtype=_T_out_b)
                acc[0] = 0.0
                for r in f_buf.dom[b, 0]:
                    acc[0] = acc[0] * l2 + (
                        lm_v * f_buf[b, 0, r, c] + lms_v * f_buf[b, 1, r, c]
                    )
                c_out[b, j, c] = acc[0]


@kernel
def _taylor_t2e_azimuthal_single(
    c_flat: Arr[Fin[_nb_boxes], Fin[_nb_lam], Fin[_nb_ch_p], _T_val_b],
    ring_mode_idx: Arr[Fin[_nb_lam], _bring_modes, Distinct[Fin[_nb_exp]]],
    even_ch_idx: Arr[Fin[_nb_ch_ev], Fin[_nb_ch_p]],
    odd_ch_idx: Arr[Fin[_nb_ch_od], Fin[_nb_ch_p]],
    az_ev_t: Arr[Fin[_nb_exp], Fin[_nb_ch_ev], _T_mat_b],
    az_od_t: Arr[Fin[_nb_exp], Fin[_nb_ch_od], _T_mat_b],
    w_re: Arr[Fin[_nb_boxes], Fin[_nb_exp], _T_out_b],
    w_im: Arr[Fin[_nb_boxes], Fin[_nb_exp], _T_out_b],
):
    """Single-RHS parity-packed azimuthal T2E lifted via ``Schedule.batch``."""
    for b in w_re.dom:
        for j in ring_mode_idx.dom:
            for r in ring_mode_idx.dom[j]:
                mu = ring_mode_idx[j, r]
                acc_re = scratch(Fin[1], dtype=_T_out_b)
                acc_im = scratch(Fin[1], dtype=_T_out_b)
                acc_re[0] = 0.0
                acc_im[0] = 0.0
                for ce in even_ch_idx.dom:
                    ae = let(az_ev_t[mu, ce])
                    ec = even_ch_idx[ce]
                    acc_re[0] += ae * c_flat[b, j, ec]
                for co in odd_ch_idx.dom:
                    ao = let(az_od_t[mu, co])
                    oc = odd_ch_idx[co]
                    acc_im[0] += ao * c_flat[b, j, oc]
                w_re[b, mu] = acc_re[0]
                w_im[b, mu] = acc_im[0]


@kernel
def _taylor_e2e_precomp_csr_single(
    w_re: Arr[Fin[_nb_src], Fin[_nb_exp], _T_val_b],
    w_im: Arr[Fin[_nb_src], Fin[_nb_exp], _T_val_b],
    phi_re: Arr[Fin[_nb_cids], Fin[_nb_exp], _T_mat_b],
    phi_im: Arr[Fin[_nb_cids], Fin[_nb_exp], _T_mat_b],
    pair_sbox: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_src]],
    pair_cid: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_cids]],
    v_re: Arr[Fin[_nb_tgt], Fin[_nb_exp], _T_out_b],
    v_im: Arr[Fin[_nb_tgt], Fin[_nb_exp], _T_out_b],
):
    """Single-RHS precomputed E2E CSR lifted via ``Schedule.batch`` + ``split``."""
    for t in v_re.dom:
        for mu0 in v_re.dom[t]:
            v_re[t, mu0] = 0.0
            v_im[t, mu0] = 0.0
        for j in pair_sbox.dom[t]:
            s = pair_sbox[t, j]
            c = pair_cid[t, j]
            for mu in v_re.dom[t]:
                pr = let(phi_re[c, mu])
                pi = let(phi_im[c, mu])
                wr = w_re[s, mu]
                wi = w_im[s, mu]
                v_re[t, mu] += pr * wr - pi * wi
                v_im[t, mu] += pr * wi + pi * wr


@kernel
def _taylor_e2e_precomp_fp16_csr_single(
    w_re_bits: Arr[Fin[_nb_src], Fin[_nb_exp], np.uint16],
    w_im_bits: Arr[Fin[_nb_src], Fin[_nb_exp], np.uint16],
    w_re_scales: Arr[Fin[_nb_src], np.float32],
    w_im_scales: Arr[Fin[_nb_src], np.float32],
    phi_re: Arr[Fin[_nb_cids], Fin[_nb_exp], np.float32],
    phi_im: Arr[Fin[_nb_cids], Fin[_nb_exp], np.float32],
    pair_sbox: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_src]],
    pair_cid: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_cids]],
    v_re: Arr[Fin[_nb_tgt], Fin[_nb_exp], np.float32],
    v_im: Arr[Fin[_nb_tgt], Fin[_nb_exp], np.float32],
):
    """Single-RHS FP16-storage E2E CSR lifted via ``Schedule.batch`` + ``split``."""
    for t in v_re.dom:
        for mu0 in v_re.dom[t]:
            v_re[t, mu0] = np.float32(0.0)
            v_im[t, mu0] = np.float32(0.0)
        for j in pair_sbox.dom[t]:
            s = pair_sbox[t, j]
            c = pair_cid[t, j]
            for mu in v_re.dom[t]:
                pr = let(phi_re[c, mu])
                pi = let(phi_im[c, mu])
                wr = _unpack_fp16_expr(w_re_bits[s, mu], w_re_scales[s])
                wi = _unpack_fp16_expr(w_im_bits[s, mu], w_im_scales[s])
                v_re[t, mu] += pr * wr - pi * wi
                v_im[t, mu] += pr * wi + pi * wr


@kernel
def _taylor_monopole_csr_single(
    mpole: Arr[Fin[_nb_src], Fin[_nb_modes], _T_val_b],
    pair_sbox: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_src]],
    zero_mode: Arr[Fin[1], Fin[_nb_modes]],
    const_scale: _T_mat_b,
    loc: Arr[Fin[_nb_tgt], Fin[_nb_modes], _T_out_b],
):
    """Single-RHS monopole constant-term CSR accumulation."""
    for t in pair_sbox.dom:
        m0 = zero_mode[0]
        for j in pair_sbox.dom[t]:
            loc[t, m0] += const_scale * mpole[pair_sbox[t, j], m0]


@kernel
def _taylor_e2e_merge_single(
    w_re: Arr[Fin[_nb_src], Fin[_nb_exp], _T_val_b],
    w_im: Arr[Fin[_nb_src], Fin[_nb_exp], _T_val_b],
    slab_children: Arr[Fin[_nb_slabs], Fin[_nb_merge_k], Fin[_nb_src]],
    slab_valid: Arr[Fin[_nb_slabs], Fin[_nb_merge_k], _T_mat_b],
    sh_re: Arr[Fin[_nb_merge_k], Fin[_nb_exp], _T_mat_b],
    sh_im: Arr[Fin[_nb_merge_k], Fin[_nb_exp], _T_mat_b],
    u_re: Arr[Fin[_nb_slabs], Fin[_nb_exp], _T_out_b],
    u_im: Arr[Fin[_nb_slabs], Fin[_nb_exp], _T_out_b],
):
    """Single-RHS CGR99 parent-slab merge lifted via ``Schedule.batch``."""
    for sl in u_re.dom:
        for mu in u_re.dom[sl]:
            ar = scratch(Fin[1], dtype=_T_out_b)
            ai = scratch(Fin[1], dtype=_T_out_b)
            ar[0] = 0.0
            ai[0] = 0.0
            for c in slab_children.dom[sl]:
                sc = slab_children[sl, c]
                val = let(slab_valid[sl, c])
                pr = let(val * sh_re[c, mu])
                pi = let(val * sh_im[c, mu])
                wr = w_re[sc, mu]
                wi = w_im[sc, mu]
                ar[0] += pr * wr - pi * wi
                ai[0] += pr * wi + pi * wr
            u_re[sl, mu] = ar[0]
            u_im[sl, mu] = ai[0]


@kernel
def _taylor_e2e_split_z_single(
    q_re: Arr[Fin[_nb_slabs], Fin[_nb_exp], _T_val_b],
    q_im: Arr[Fin[_nb_slabs], Fin[_nb_exp], _T_val_b],
    tgt_slab0: Arr[Fin[_nb_tgt], Fin[_nb_slabs]],
    tgt_slab1: Arr[Fin[_nb_tgt], Fin[_nb_slabs]],
    tgt_has1: Arr[Fin[_nb_tgt], _T_mat_b],
    tgt_use_decay0: Arr[Fin[_nb_tgt], np.int32],
    tgt_xy_id: Arr[Fin[_nb_tgt], Fin[4]],
    decay_one: Arr[Fin[_nb_exp], _T_mat_b],
    xy_re: Arr[Fin[4], Fin[_nb_exp], _T_mat_b],
    xy_im: Arr[Fin[4], Fin[_nb_exp], _T_mat_b],
    v_re: Arr[Fin[_nb_tgt], Fin[_nb_exp], _T_out_b],
    v_im: Arr[Fin[_nb_tgt], Fin[_nb_exp], _T_out_b],
):
    """Single-RHS CGR99 ``±z`` slab split lifted via ``Schedule.batch``."""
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
            ar = d0 * q_re[s0, mu] + h1 * q_re[s1, mu]
            ai = d0 * q_im[s0, mu] + h1 * q_im[s1, mu]
            v_re[t, mu] = pr * ar - pi * ai
            v_im[t, mu] = pr * ai + pi * ar


@kernel
def _taylor_e2e_split_y_single(
    q_re: Arr[Fin[_nb_slabs], Fin[_nb_exp], _T_val_b],
    q_im: Arr[Fin[_nb_slabs], Fin[_nb_exp], _T_val_b],
    tgt_slab: Arr[Fin[_nb_tgt], Fin[_nb_slabs]],
    tgt_x_id: Arr[Fin[_nb_tgt], Fin[2]],
    x_re: Arr[Fin[2], Fin[_nb_exp], _T_mat_b],
    x_im: Arr[Fin[2], Fin[_nb_exp], _T_mat_b],
    v_re: Arr[Fin[_nb_tgt], Fin[_nb_exp], _T_out_b],
    v_im: Arr[Fin[_nb_tgt], Fin[_nb_exp], _T_out_b],
):
    """Single-RHS CGR99 ``±y`` slab split lifted via ``Schedule.batch``."""
    for t in v_re.dom:
        sl = tgt_slab[t]
        xi = tgt_x_id[t]
        for mu in v_re.dom[t]:
            pr = let(x_re[xi, mu])
            pi = let(x_im[xi, mu])
            ar = q_re[sl, mu]
            ai = q_im[sl, mu]
            v_re[t, mu] = pr * ar - pi * ai
            v_im[t, mu] = pr * ai + pi * ar


@kernel
def _taylor_e2t_azimuthal_single(
    v_re: Arr[Fin[_nb_boxes], Fin[_nb_exp], _T_val_b],
    v_im: Arr[Fin[_nb_boxes], Fin[_nb_exp], _T_val_b],
    ring_mode_idx: Arr[Fin[_nb_lam], _bring_modes, Fin[_nb_exp]],
    even_m_idx: Arr[Fin[_nb_m_ev], Fin[_nb_m]],
    odd_m_idx: Arr[Fin[_nb_m_od], Fin[_nb_m]],
    az_c_ev_t: Arr[Fin[_nb_exp], Fin[_nb_m_ev], _T_mat_b],
    az_s_ev_t: Arr[Fin[_nb_exp], Fin[_nb_m_ev], _T_mat_b],
    az_c_od_t: Arr[Fin[_nb_exp], Fin[_nb_m_od], _T_mat_b],
    az_s_od_t: Arr[Fin[_nb_exp], Fin[_nb_m_od], _T_mat_b],
    d_out: Arr[Fin[_nb_boxes], Fin[2], Fin[_nb_lam], Fin[_nb_m], _T_out_b],
):
    """Single-RHS parity-packed adjoint E2T lifted via ``Schedule.batch``."""
    for b in d_out.dom:
        for j in ring_mode_idx.dom:
            dc_ev = scratch(Fin[_nb_m_ev], dtype=_T_out_b)
            ds_ev = scratch(Fin[_nb_m_ev], dtype=_T_out_b)
            dc_od = scratch(Fin[_nb_m_od], dtype=_T_out_b)
            ds_od = scratch(Fin[_nb_m_od], dtype=_T_out_b)
            for me0 in even_m_idx.dom:
                dc_ev[me0] = 0.0
                ds_ev[me0] = 0.0
            for mo0 in odd_m_idx.dom:
                dc_od[mo0] = 0.0
                ds_od[mo0] = 0.0
            for r in ring_mode_idx.dom[j]:
                mu = ring_mode_idx[j, r]
                for me in even_m_idx.dom:
                    ac = let(az_c_ev_t[mu, me])
                    as_ = let(az_s_ev_t[mu, me])
                    vr = v_re[b, mu]
                    dc_ev[me] += ac * vr
                    ds_ev[me] += as_ * vr
                for mo in odd_m_idx.dom:
                    aco = let(az_c_od_t[mu, mo])
                    aso = let(az_s_od_t[mu, mo])
                    vi = v_im[b, mu]
                    dc_od[mo] += aco * vi
                    ds_od[mo] += aso * vi
            for me1 in even_m_idx.dom:
                m_e = even_m_idx[me1]
                d_out[b, 0, j, m_e] = dc_ev[me1]
                d_out[b, 1, j, m_e] = ds_ev[me1]
            for mo1 in odd_m_idx.dom:
                m_o = odd_m_idx[mo1]
                d_out[b, 0, j, m_o] = dc_od[mo1]
                d_out[b, 1, j, m_o] = ds_od[mo1]


@kernel
def _taylor_e2t_radial_cone_single(
    d_cone: Arr[Fin[_nb_boxes], Fin[2], Fin[_nb_lam], Fin[_nb_m], _T_val_b],
    e2t_w0: Arr[Fin[_nb_rad], Fin[_nb_lam], Fin[_nb_m], _T_mat_b],
    e2t_w1: Arr[Fin[_nb_rad], Fin[_nb_lam], Fin[_nb_m], _T_mat_b],
    w1_sgn: _T_mat_b,
    f_loc: Arr[Fin[_nb_boxes], Fin[2], Fin[_nb_rad], Fin[2], Fin[_nb_m], _T_out_b],
):
    """Single-RHS single-cone radial E2T lifted via ``Schedule.batch``."""
    for b in f_loc.dom:
        for r in e2t_w0.dom:
            for mi in f_loc.dom[b, 0, r, 0]:
                a00 = scratch(Fin[1], dtype=_T_out_b)
                a10 = scratch(Fin[1], dtype=_T_out_b)
                a01 = scratch(Fin[1], dtype=_T_out_b)
                a11 = scratch(Fin[1], dtype=_T_out_b)
                a00[0] = 0.0
                a10[0] = 0.0
                a01[0] = 0.0
                a11[0] = 0.0
                for j in e2t_w0.dom[r]:
                    w0 = let(e2t_w0[r, j, mi])
                    w1 = let(w1_sgn * e2t_w1[r, j, mi])
                    dc = d_cone[b, 0, j, mi]
                    ds = d_cone[b, 1, j, mi]
                    a00[0] += w0 * dc
                    a10[0] += w1 * dc
                    a01[0] += w0 * ds
                    a11[0] += w1 * ds
                f_loc[b, 0, r, 0, mi] = a00[0]
                f_loc[b, 1, r, 0, mi] = a10[0]
                f_loc[b, 0, r, 1, mi] = a01[0]
                f_loc[b, 1, r, 1, mi] = a11[0]


@kernel
def _taylor_dense_matvec_single(
    inp: Arr[Fin[_nb_boxes], Fin[_nb_in], _T_val_b],
    mat: Arr[Fin[_nb_out_d], Fin[_nb_in], _T_mat_b],
    scale: _T_mat_b,
    out: Arr[Fin[_nb_boxes], Fin[_nb_out_d], _T_out_b],
    *,
    accumulate: Const[bool] = False,
):
    """Single-RHS dense projection/lift matmul lifted via ``Schedule.batch``."""
    for b in out.dom:
        for r in out.dom[b]:
            acc = scratch(Fin[1], dtype=_T_out_b)
            acc[0] = 0.0
            for c in mat.dom[r]:
                acc[0] += (scale * mat[r, c]) * inp[b, c]
            if accumulate:
                out[b, r] += acc[0]
            else:
                out[b, r] = acc[0]


@kernel
def _taylor_svd_m2l_csr_single(
    w_src: Arr[Fin[_nb_src], Fin[_nb_rank], _T_val_b],
    c_quad: Arr[Fin[_nb_quad], Fin[_nb_rank], Fin[_nb_rank], _T_mat_b],
    u_sgn_lut: Arr[Fin[4], Fin[_nb_rank], _T_mat_b],
    v_sgn_lut: Arr[Fin[4], Fin[_nb_rank], _T_mat_b],
    cid_qid: Arr[Fin[_nb_cids], Fin[_nb_quad]],
    cid_fxy: Arr[Fin[_nb_cids], Fin[4]],
    pair_sbox: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_src]],
    pair_cid: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_cids]],
    v_out: Arr[Fin[_nb_tgt], Fin[_nb_rank], _T_out_b],
):
    """Single-RHS 32-quadrant real SVD M2L lifted via ``Schedule.batch``."""
    for t in v_out.dom:
        for ro in v_out.dom[t]:
            acc = scratch(Fin[1], dtype=_T_out_b)
            acc[0] = 0.0
            for j in pair_sbox.dom[t]:
                s = pair_sbox[t, j]
                c = pair_cid[t, j]
                q = cid_qid[c]
                fxy = cid_fxy[c]
                us = let(u_sgn_lut[fxy, ro])
                for ri in c_quad.dom[q, ro]:
                    coeff = let((us * v_sgn_lut[fxy, ri]) * c_quad[q, ro, ri])
                    acc[0] += coeff * w_src[s, ri]
            v_out[t, ro] = acc[0]


@kernel
def _taylor_list34_csr_single(
    x_src: Arr[Fin[_nb_src], Fin[_nb_in], _T_val_b],
    case_mats: Arr[Fin[_nb_cases], Fin[_nb_out_d], Fin[_nb_in], _T_mat_b],
    pair_sbox: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_src]],
    pair_case: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_cases]],
    pair_scale: Arr[Fin[_nb_tgt], _bpairs, _T_mat_b],
    dst_idx: Arr[Fin[_nb_tgt], Distinct[Fin[_nb_out]]],
    y_out: Arr[Fin[_nb_out], Fin[_nb_out_d], _T_out_b],
    *,
    accumulate: Const[bool] = False,
):
    """Single-RHS adaptive 2:1 List-3 / List-4 CSR lifted via ``Schedule.batch``."""
    for t in pair_sbox.dom:
        dt = dst_idx[t]
        if not accumulate:
            for r0 in y_out.dom[dt]:
                y_out[dt, r0] = 0.0
        for j in pair_sbox.dom[t]:
            s = pair_sbox[t, j]
            cid = pair_case[t, j]
            sc = let(pair_scale[t, j])
            for r in y_out.dom[dt]:
                for c in x_src.dom[s]:
                    y_out[dt, r] += (sc * case_mats[cid, r, c]) * x_src[s, c]
