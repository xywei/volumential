# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportUndefinedVariable=false
"""Loopty Native-C AVX-512 OpenMP CPU backend for Wave-11 :mod:`taylor_m2l`.

Compiles verified, zero-refuted :mod:`loopty` ``Schedule(..., target="c")``
kernels directly into cached native shared libraries via
:mod:`volumential._runtime.native_c_backend` and runs every Wave-11 Taylor M2L
stage (1D/2D/3D, uniform & adaptive 2:1, ``fp64`` / ``fp32`` / ``fp16_mixed``,
``monomial_exp`` & ``svd``) directly on host NumPy buffers with zero PyOpenCL /
PoCL dispatch overhead.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Ragged,
    Real,
    Rows,
    Schedule,
    dims,
    kernel,
    let,
    reduce_sum,
    scratch,
)

from volumential._runtime.device import to_host
from volumential._runtime.native_c_backend import (
    HostScratchPool,
    NativeCKernel,
    compile_native_c_schedule,
    per_box_rescale_native_c,
    zero_array_native_c,
)
from volumential.fmm.taylor_m2l.kernels import (
    _unpack_fp16_expr,
    taylor_biharmonic_monopole_csr_kernel,
    taylor_dense_matvec_kernel,
    taylor_e2e_split_y_kernel,
    taylor_e2e_split_z_kernel,
    taylor_e2t_biharmonic_radial_horner_kernel,
    taylor_e2t_radial_horner_kernel,
    taylor_gather_box_weights_kernel,
    taylor_l2l_apply_wh_kernel,
    taylor_l2p_volume_kernel,
    taylor_list34_csr_cpu_kernel,
    taylor_m2m_apply_wh_kernel,
    taylor_octant_wh_backward_kernel,
    taylor_octant_wh_forward_kernel,
    taylor_p2m_volume_kernel,
    taylor_scatter_box_pot_kernel,
    taylor_t2e_biharmonic_radial_horner_kernel,
    taylor_t2e_radial_horner_kernel,
)


# ---------------------------------------------------------------------------
# 1. CPU Unit-Stride AVX-512 Loopty Kernels (Inner Mode/Rank Loop Vectorized)
# ---------------------------------------------------------------------------

(
    _n_boxes_c,
    _n_g_c,
    _n_src_c,
    _n_tgt_c,
    _n_slabs_c,
    _n_merge_k_c,
    _n_exp_c,
    _n_cids_c,
    _n_quad_c,
    _n_rank_c,
    _n_in_c,
    _n_out_c,
    _n_lam_c,
    _n_m_c,
    _n_m_ev_c,
    _n_m_od_c,
    _n_ch_p_c,
    _n_ch_ev_c,
    _n_ch_od_c,
    _n_rad_c,
    _k_sparse_c,
) = dims(
    "n_boxes_c n_g_c n_src_c n_tgt_c n_slabs_c n_merge_k_c n_exp_c n_cids_c "
    "n_quad_c n_rank_c n_in_c n_out_c n_lam_c n_m_c n_m_ev_c n_m_od_c "
    "n_ch_p_c n_ch_ev_c n_ch_od_c n_rad_c k_sparse_c"
)

_pairs_c = Ragged("pairs_c")
_ring_modes_c = Ragged("ring_modes_c")

_T_val_c = DType("T_val_c", default=Real, kind="floating")
_T_mat_c = DType("T_mat_c", default=Real, kind="floating")
_T_out_c = DType("T_out_c", default=Real, kind="floating")


@kernel
def taylor_sparse_apply_cpu_kernel(
    inp: Arr[Fin[_n_boxes_c], Fin[_n_in_c], _T_val_c],
    w_val: Arr[Fin[_k_sparse_c], Fin[_n_out_c], _T_mat_c],
    w_col: Arr[Fin[_k_sparse_c], Fin[_n_out_c], Fin[_n_in_c]],
    scale: _T_mat_c,
    out: Arr[Fin[_n_boxes_c], Fin[_n_out_c], _T_out_c],
    *,
    accumulate: Const[bool] = False,
):
    """Unit-stride AVX-512 AXPY sparse block apply (axis swaps, C2F, F2C)."""
    for b in out.dom:
        if not accumulate:
            for r0 in out.dom[b]:
                out[b, r0] = 0.0
        for k in w_val.dom:
            for r in out.dom[b]:
                out[b, r] += (scale * w_val[k, r]) * inp[b, w_col[k, r]]


@kernel
def taylor_t2e_radial_cpu_kernel(
    f_buf: Arr[Fin[_n_boxes_c], Fin[2], Fin[_n_rad_c], Fin[_n_ch_p_c], _T_val_c],
    lam2: Arr[Fin[_n_lam_c], _T_mat_c],
    t2e_lm: Arr[Fin[_n_lam_c], Fin[_n_ch_p_c], _T_mat_c],
    t2e_lm_srho: Arr[Fin[_n_lam_c], Fin[_n_ch_p_c], _T_mat_c],
    c_pos: Arr[Fin[_n_boxes_c], Fin[_n_lam_c], Fin[_n_ch_p_c], _T_out_c],
    c_neg: Arr[Fin[_n_boxes_c], Fin[_n_lam_c], Fin[_n_ch_p_c], _T_out_c],
):
    """Branch-free unit-stride AVX-512 Horner radial T2E kernel."""
    for b in c_pos.dom:
        for j in c_pos.dom[b]:
            l2 = let(lam2[j])
            for c0 in c_pos.dom[b, j]:
                c_pos[b, j, c0] = 0.0
                c_neg[b, j, c0] = 0.0
            for r in f_buf.dom[b, 0]:
                for c1 in c_pos.dom[b, j]:
                    ev = t2e_lm[j, c1] * f_buf[b, 0, r, c1]
                    od = t2e_lm_srho[j, c1] * f_buf[b, 1, r, c1]
                    c_pos[b, j, c1] = c_pos[b, j, c1] * l2 + (ev + od)
                    c_neg[b, j, c1] = c_neg[b, j, c1] * l2 + (ev - od)


@kernel
def taylor_e2t_radial_cpu_kernel(
    d_pos: Arr[Fin[_n_boxes_c], Fin[2], Fin[_n_lam_c], Fin[_n_m_c], _T_val_c],
    d_neg: Arr[Fin[_n_boxes_c], Fin[2], Fin[_n_lam_c], Fin[_n_m_c], _T_val_c],
    e2t_w0: Arr[Fin[_n_rad_c], Fin[_n_lam_c], Fin[_n_m_c], _T_mat_c],
    e2t_w1: Arr[Fin[_n_rad_c], Fin[_n_lam_c], Fin[_n_m_c], _T_mat_c],
    f_loc: Arr[
        Fin[_n_boxes_c], Fin[2], Fin[_n_rad_c], Fin[2], Fin[_n_m_c], _T_out_c
    ],
):
    """Branch-free unit-stride AVX-512 radial E2T contraction kernel."""
    for b in f_loc.dom:
        for r in e2t_w0.dom:
            for m0 in f_loc.dom[b, 0, r, 0]:
                f_loc[b, 0, r, 0, m0] = 0.0
                f_loc[b, 1, r, 0, m0] = 0.0
                f_loc[b, 0, r, 1, m0] = 0.0
                f_loc[b, 1, r, 1, m0] = 0.0
            for j in e2t_w0.dom[r]:
                for mi in e2t_w0.dom[r, j]:
                    w0 = e2t_w0[r, j, mi]
                    w1 = e2t_w1[r, j, mi]
                    dpc = d_pos[b, 0, j, mi]
                    dnc = d_neg[b, 0, j, mi]
                    dps = d_pos[b, 1, j, mi]
                    dns = d_neg[b, 1, j, mi]
                    f_loc[b, 0, r, 0, mi] += w0 * (dpc + dnc)
                    f_loc[b, 1, r, 0, mi] += w1 * (dnc - dpc)
                    f_loc[b, 0, r, 1, mi] += w0 * (dps + dns)
                    f_loc[b, 1, r, 1, mi] += w1 * (dns - dps)


@kernel
def taylor_t2e_azimuthal_ring_cpu_kernel(
    c_flat: Arr[Fin[_n_boxes_c], Fin[_n_lam_c], Fin[_n_ch_p_c], _T_val_c],
    ring_mode_idx: Arr[Fin[_n_lam_c], _ring_modes_c, Distinct[Fin[_n_exp_c]]],
    even_ch_idx: Arr[Fin[_n_ch_ev_c], Fin[_n_ch_p_c]],
    odd_ch_idx: Arr[Fin[_n_ch_od_c], Fin[_n_ch_p_c]],
    az_ev: Arr[Fin[_n_ch_ev_c], Fin[_n_exp_c], _T_mat_c],
    az_od: Arr[Fin[_n_ch_od_c], Fin[_n_exp_c], _T_mat_c],
    w_re: Arr[Fin[_n_boxes_c], Fin[_n_exp_c], _T_out_c],
    w_im: Arr[Fin[_n_boxes_c], Fin[_n_exp_c], _T_out_c],
):
    """Parity-packed unit-stride AVX-512 ring-contiguous azimuthal T2E."""
    for b in w_re.dom:
        for j in ring_mode_idx.dom:
            rl = ring_mode_idx.dom[j].size
            if rl > 0:
                st = ring_mode_idx[j, 0]
                if st + rl <= _n_exp_c:
                    for r0 in ring_mode_idx.dom[j]:
                        w_re[b, st + r0] = 0.0
                        w_im[b, st + r0] = 0.0
                    for ce in even_ch_idx.dom:
                        cv = let(c_flat[b, j, even_ch_idx[ce]])
                        for r in ring_mode_idx.dom[j]:
                            w_re[b, st + r] += cv * az_ev[ce, st + r]
                    for co in odd_ch_idx.dom:
                        cv = let(c_flat[b, j, odd_ch_idx[co]])
                        for r2 in ring_mode_idx.dom[j]:
                            w_im[b, st + r2] += cv * az_od[co, st + r2]


@kernel
def taylor_e2t_azimuthal_ring_cpu_kernel(
    v_re: Arr[Fin[_n_boxes_c], Fin[_n_exp_c], _T_val_c],
    v_im: Arr[Fin[_n_boxes_c], Fin[_n_exp_c], _T_val_c],
    ring_mode_idx: Arr[Fin[_n_lam_c], _ring_modes_c, Distinct[Fin[_n_exp_c]]],
    even_m_idx: Arr[Fin[_n_m_ev_c], Fin[_n_m_c]],
    odd_m_idx: Arr[Fin[_n_m_od_c], Fin[_n_m_c]],
    az_c_ev: Arr[Fin[_n_m_ev_c], Fin[_n_exp_c], _T_mat_c],
    az_s_ev: Arr[Fin[_n_m_ev_c], Fin[_n_exp_c], _T_mat_c],
    az_c_od: Arr[Fin[_n_m_od_c], Fin[_n_exp_c], _T_mat_c],
    az_s_od: Arr[Fin[_n_m_od_c], Fin[_n_exp_c], _T_mat_c],
    d_out: Arr[Fin[_n_boxes_c], Fin[2], Fin[_n_lam_c], Fin[_n_m_c], _T_out_c],
):
    """Parity-packed unit-stride AVX-512 ring-contiguous adjoint azimuthal E2T."""
    for b in d_out.dom:
        for j in ring_mode_idx.dom:
            rl = ring_mode_idx.dom[j].size
            for m0 in d_out.dom[b, 0, j]:
                d_out[b, 0, j, m0] = 0.0
                d_out[b, 1, j, m0] = 0.0
            if rl > 0:
                st = ring_mode_idx[j, 0]
                if st + rl <= _n_exp_c:
                    for me in even_m_idx.dom:
                        m_e = even_m_idx[me]
                        d_out[b, 0, j, m_e] += reduce_sum(
                            az_c_ev[me, st + r] * v_re[b, st + r]
                            for r in ring_mode_idx.dom[j]
                        )
                        d_out[b, 1, j, m_e] += reduce_sum(
                            az_s_ev[me, st + r] * v_re[b, st + r]
                            for r in ring_mode_idx.dom[j]
                        )
                    for mo in odd_m_idx.dom:
                        m_o = odd_m_idx[mo]
                        d_out[b, 0, j, m_o] += reduce_sum(
                            az_c_od[mo, st + r] * v_im[b, st + r]
                            for r in ring_mode_idx.dom[j]
                        )
                        d_out[b, 1, j, m_o] += reduce_sum(
                            az_s_od[mo, st + r] * v_im[b, st + r]
                            for r in ring_mode_idx.dom[j]
                        )


@kernel
def taylor_t2e_azimuthal_tiled_cpu_kernel(
    c_flat: Arr[
        Fin[_n_g_c], Fin[tile_b], Fin[_n_lam_c], Fin[_n_ch_p_c], _T_val_c  # noqa: F821
    ],
    ring_mode_idx: Arr[Fin[_n_lam_c], _ring_modes_c, Distinct[Fin[_n_exp_c]]],
    even_ch_idx: Arr[Fin[_n_ch_ev_c], Fin[_n_ch_p_c]],
    odd_ch_idx: Arr[Fin[_n_ch_od_c], Fin[_n_ch_p_c]],
    az_ev_t: Arr[Fin[_n_exp_c], Fin[_n_ch_ev_c], _T_mat_c],
    az_od_t: Arr[Fin[_n_exp_c], Fin[_n_ch_od_c], _T_mat_c],
    w_re: Arr[Fin[_n_g_c], Fin[tile_b], Fin[_n_exp_c], _T_out_c],  # noqa: F821
    w_im: Arr[Fin[_n_g_c], Fin[tile_b], Fin[_n_exp_c], _T_out_c],  # noqa: F821
    *,
    tile_b: Const[int] = 8,
):
    """Box-tiled AVX-512 parity-packed azimuthal T2E (8x az-table reuse)."""
    c_ev_t = Arr.zeros(
        (w_re.dom.size, ring_mode_idx.dom.size, even_ch_idx.dom.size, tile_b),
        dtype=_T_val_c,
    )
    c_od_t = Arr.zeros(
        (w_re.dom.size, ring_mode_idx.dom.size, odd_ch_idx.dom.size, tile_b),
        dtype=_T_val_c,
    )
    for g in w_re.dom:
        for j in ring_mode_idx.dom:
            for ce0 in even_ch_idx.dom:
                ec0 = even_ch_idx[ce0]
                for bi_p in w_re.dom[g]:
                    c_ev_t[g, j, ce0, bi_p] = c_flat[g, bi_p, j, ec0]
            for co0 in odd_ch_idx.dom:
                oc0 = odd_ch_idx[co0]
                for bi_q in w_re.dom[g]:
                    c_od_t[g, j, co0, bi_q] = c_flat[g, bi_q, j, oc0]
            for r in ring_mode_idx.dom[j]:
                mu = ring_mode_idx[j, r]
                acc_re = scratch(Fin[tile_b], dtype=_T_out_c)
                acc_im = scratch(Fin[tile_b], dtype=_T_out_c)
                for bi0 in acc_re.dom:
                    acc_re[bi0] = 0.0
                    acc_im[bi0] = 0.0
                for ce in even_ch_idx.dom:
                    ae = let(az_ev_t[mu, ce])
                    for bi in acc_re.dom:
                        acc_re[bi] += ae * c_ev_t[g, j, ce, bi]
                for co in odd_ch_idx.dom:
                    ao = let(az_od_t[mu, co])
                    for bi2 in acc_im.dom:
                        acc_im[bi2] += ao * c_od_t[g, j, co, bi2]
                for bi_o in acc_re.dom:
                    w_re[g, bi_o, mu] = acc_re[bi_o]
                    w_im[g, bi_o, mu] = acc_im[bi_o]


@kernel
def taylor_e2t_azimuthal_tiled_cpu_kernel(
    v_re: Arr[Fin[_n_g_c], Fin[tile_b], Fin[_n_exp_c], _T_val_c],  # noqa: F821
    v_im: Arr[Fin[_n_g_c], Fin[tile_b], Fin[_n_exp_c], _T_val_c],  # noqa: F821
    ring_mode_idx: Arr[Fin[_n_lam_c], _ring_modes_c, Distinct[Fin[_n_exp_c]]],
    even_m_idx: Arr[Fin[_n_m_ev_c], Fin[_n_m_c]],
    odd_m_idx: Arr[Fin[_n_m_od_c], Fin[_n_m_c]],
    az_c_ev_t: Arr[Fin[_n_exp_c], Fin[_n_m_ev_c], _T_mat_c],
    az_s_ev_t: Arr[Fin[_n_exp_c], Fin[_n_m_ev_c], _T_mat_c],
    az_c_od_t: Arr[Fin[_n_exp_c], Fin[_n_m_od_c], _T_mat_c],
    az_s_od_t: Arr[Fin[_n_exp_c], Fin[_n_m_od_c], _T_mat_c],
    d_out: Arr[
        Fin[_n_g_c], Fin[tile_b], Fin[2], Fin[_n_lam_c], Fin[_n_m_c], _T_out_c  # noqa: F821
    ],
    *,
    tile_b: Const[int] = 8,
    max_m: Const[int] = 32,
):
    """Box-tiled AVX-512 parity-packed adjoint azimuthal E2T (8x reuse)."""
    for g in d_out.dom:
        if _n_m_ev_c <= max_m and _n_m_od_c <= max_m:
            for j in ring_mode_idx.dom:
                dc_ev = scratch((max_m, tile_b), dtype=_T_out_c)
                ds_ev = scratch((max_m, tile_b), dtype=_T_out_c)
                dc_od = scratch((max_m, tile_b), dtype=_T_out_c)
                ds_od = scratch((max_m, tile_b), dtype=_T_out_c)
                for me0 in even_m_idx.dom:
                    for bi0 in d_out.dom[g]:
                        dc_ev[me0, bi0] = 0.0
                        ds_ev[me0, bi0] = 0.0
                for mo0 in odd_m_idx.dom:
                    for bi1 in d_out.dom[g]:
                        dc_od[mo0, bi1] = 0.0
                        ds_od[mo0, bi1] = 0.0
                for r in ring_mode_idx.dom[j]:
                    mu = ring_mode_idx[j, r]
                    vr = scratch(Fin[tile_b], dtype=_T_val_c)
                    vi = scratch(Fin[tile_b], dtype=_T_val_c)
                    for bi_l in vr.dom:
                        vr[bi_l] = v_re[g, bi_l, mu]
                        vi[bi_l] = v_im[g, bi_l, mu]
                    for me in even_m_idx.dom:
                        ac = let(az_c_ev_t[mu, me])
                        as_ = let(az_s_ev_t[mu, me])
                        for bi in vr.dom:
                            dc_ev[me, bi] += ac * vr[bi]
                            ds_ev[me, bi] += as_ * vr[bi]
                    for mo in odd_m_idx.dom:
                        ac_o = let(az_c_od_t[mu, mo])
                        as_o = let(az_s_od_t[mu, mo])
                        for bi2 in vi.dom:
                            dc_od[mo, bi2] += ac_o * vi[bi2]
                            ds_od[mo, bi2] += as_o * vi[bi2]
                for bi_z in d_out.dom[g]:
                    for m0 in d_out.dom[g, bi_z, 0, j]:
                        d_out[g, bi_z, 0, j, m0] = 0.0
                        d_out[g, bi_z, 1, j, m0] = 0.0
                    for me_o in even_m_idx.dom:
                        m_e = even_m_idx[me_o]
                        d_out[g, bi_z, 0, j, m_e] += dc_ev[me_o, bi_z]
                        d_out[g, bi_z, 1, j, m_e] += ds_ev[me_o, bi_z]
                    for mo_o in odd_m_idx.dom:
                        m_o = odd_m_idx[mo_o]
                        d_out[g, bi_z, 0, j, m_o] += dc_od[mo_o, bi_z]
                        d_out[g, bi_z, 1, j, m_o] += ds_od[mo_o, bi_z]


@kernel
def taylor_e2e_precomp_csr_cpu_kernel(
    w_re: Arr[Fin[_n_src_c], Fin[_n_exp_c], _T_val_c],
    w_im: Arr[Fin[_n_src_c], Fin[_n_exp_c], _T_val_c],
    phi_re: Arr[Fin[_n_cids_c], Fin[_n_exp_c], _T_mat_c],
    phi_im: Arr[Fin[_n_cids_c], Fin[_n_exp_c], _T_mat_c],
    pair_sbox: Arr[Fin[_n_tgt_c], _pairs_c, Fin[_n_src_c]],
    pair_cid: Arr[Fin[_n_tgt_c], _pairs_c, Fin[_n_cids_c]],
    v_re: Arr[Fin[_n_tgt_c], Fin[_n_exp_c], _T_out_c],
    v_im: Arr[Fin[_n_tgt_c], Fin[_n_exp_c], _T_out_c],
):
    """Unit-stride AVX-512 precomputed-shift diagonal E2E shift & accumulate."""
    for t in v_re.dom:
        for mu0 in v_re.dom[t]:
            v_re[t, mu0] = 0.0
            v_im[t, mu0] = 0.0
        for j in pair_sbox.dom[t]:
            s = pair_sbox[t, j]
            c = pair_cid[t, j]
            for mu in v_re.dom[t]:
                pr = phi_re[c, mu]
                pi = phi_im[c, mu]
                wr = w_re[s, mu]
                wi = w_im[s, mu]
                v_re[t, mu] += pr * wr - pi * wi
                v_im[t, mu] += pr * wi + pi * wr


@kernel
def taylor_e2e_precomp_fp16_csr_cpu_kernel(
    w_re_bits: Arr[Fin[_n_src_c], Fin[_n_exp_c], np.uint16],
    w_im_bits: Arr[Fin[_n_src_c], Fin[_n_exp_c], np.uint16],
    w_re_scales: Arr[Fin[_n_src_c], np.float32],
    w_im_scales: Arr[Fin[_n_src_c], np.float32],
    phi_re: Arr[Fin[_n_cids_c], Fin[_n_exp_c], np.float32],
    phi_im: Arr[Fin[_n_cids_c], Fin[_n_exp_c], np.float32],
    pair_sbox: Arr[Fin[_n_tgt_c], _pairs_c, Fin[_n_src_c]],
    pair_cid: Arr[Fin[_n_tgt_c], _pairs_c, Fin[_n_cids_c]],
    v_re: Arr[Fin[_n_tgt_c], Fin[_n_exp_c], np.float32],
    v_im: Arr[Fin[_n_tgt_c], Fin[_n_exp_c], np.float32],
):
    """Unit-stride AVX-512 FP16-storage precomputed-shift E2E."""
    for t in v_re.dom:
        for mu0 in v_re.dom[t]:
            v_re[t, mu0] = np.float32(0.0)
            v_im[t, mu0] = np.float32(0.0)
        for j in pair_sbox.dom[t]:
            s = pair_sbox[t, j]
            c = pair_cid[t, j]
            sr = let(w_re_scales[s])
            si = let(w_im_scales[s])
            for mu in v_re.dom[t]:
                pr = phi_re[c, mu]
                pi = phi_im[c, mu]
                wr = _unpack_fp16_expr(w_re_bits[s, mu], sr)
                wi = _unpack_fp16_expr(w_im_bits[s, mu], si)
                v_re[t, mu] += pr * wr - pi * wi
                v_im[t, mu] += pr * wi + pi * wr


@kernel
def taylor_e2e_biharmonic_precomp_csr_cpu_kernel(
    w0_re: Arr[Fin[_n_src_c], Fin[_n_exp_c], _T_val_c],
    w0_im: Arr[Fin[_n_src_c], Fin[_n_exp_c], _T_val_c],
    w1_re: Arr[Fin[_n_src_c], Fin[_n_exp_c], _T_val_c],
    w1_im: Arr[Fin[_n_src_c], Fin[_n_exp_c], _T_val_c],
    f_dd_pow: Arr[Fin[2], Fin[_n_exp_c], _T_mat_c],
    phi_re: Arr[Fin[_n_cids_c], Fin[_n_exp_c], _T_mat_c],
    phi_im: Arr[Fin[_n_cids_c], Fin[_n_exp_c], _T_mat_c],
    cid_dd_idx: Arr[Fin[_n_cids_c], Fin[2]],
    pair_sbox: Arr[Fin[_n_tgt_c], _pairs_c, Fin[_n_src_c]],
    pair_cid: Arr[Fin[_n_tgt_c], _pairs_c, Fin[_n_cids_c]],
    v0_re: Arr[Fin[_n_tgt_c], Fin[_n_exp_c], _T_out_c],
    v0_im: Arr[Fin[_n_tgt_c], Fin[_n_exp_c], _T_out_c],
    v1_re: Arr[Fin[_n_tgt_c], Fin[_n_exp_c], _T_out_c],
    v1_im: Arr[Fin[_n_tgt_c], Fin[_n_exp_c], _T_out_c],
):
    """Unit-stride AVX-512 2-channel Biharmonic precomputed-shift E2E."""
    for t in v0_re.dom:
        for mu0 in v0_re.dom[t]:
            v0_re[t, mu0] = 0.0
            v0_im[t, mu0] = 0.0
            v1_re[t, mu0] = 0.0
            v1_im[t, mu0] = 0.0
        for j in pair_sbox.dom[t]:
            s = pair_sbox[t, j]
            c = pair_cid[t, j]
            di = cid_dd_idx[c]
            for mu in v0_re.dom[t]:
                fd = f_dd_pow[di, mu]
                pr = phi_re[c, mu]
                pi = phi_im[c, mu]
                w0r = w0_re[s, mu]
                w0i = w0_im[s, mu]
                c0r = fd * w0r + w1_re[s, mu]
                c0i = fd * w0i + w1_im[s, mu]
                v0_re[t, mu] += pr * c0r - pi * c0i
                v0_im[t, mu] += pr * c0i + pi * c0r
                v1_re[t, mu] += pr * w0r - pi * w0i
                v1_im[t, mu] += pr * w0i + pi * w0r


@kernel
def taylor_t2e_azimuthal_cpu_kernel(
    c_flat: Arr[Fin[_n_boxes_c], Fin[_n_lam_c], Fin[_n_ch_p_c], _T_val_c],
    ring_of_mode: Arr[Fin[_n_exp_c], Fin[_n_lam_c]],
    az_re_t: Arr[Fin[_n_exp_c], Fin[_n_ch_p_c], _T_mat_c],
    az_im_t: Arr[Fin[_n_exp_c], Fin[_n_ch_p_c], _T_mat_c],
    w_re: Arr[Fin[_n_boxes_c], Fin[_n_exp_c], _T_out_c],
    w_im: Arr[Fin[_n_boxes_c], Fin[_n_exp_c], _T_out_c],
):
    """Unit-stride AVX-512 azimuthal T2E dot-product kernel."""
    for b in w_re.dom:
        for mu in w_re.dom[b]:
            j = ring_of_mode[mu]
            w_re[b, mu] = reduce_sum(
                az_re_t[mu, c] * c_flat[b, j, c] for c in c_flat.dom[b, j]
            )
            w_im[b, mu] = reduce_sum(
                az_im_t[mu, c] * c_flat[b, j, c] for c in c_flat.dom[b, j]
            )


@kernel
def taylor_e2t_azimuthal_cpu_kernel(
    v_re: Arr[Fin[_n_boxes_c], Fin[_n_exp_c], _T_val_c],
    v_im: Arr[Fin[_n_boxes_c], Fin[_n_exp_c], _T_val_c],
    ring_mode_idx: Arr[Fin[_n_lam_c], _ring_modes_c, Distinct[Fin[_n_exp_c]]],
    az_cos_re: Arr[Fin[_n_exp_c], Fin[_n_m_c], _T_mat_c],
    az_cos_im: Arr[Fin[_n_exp_c], Fin[_n_m_c], _T_mat_c],
    az_sin_re: Arr[Fin[_n_exp_c], Fin[_n_m_c], _T_mat_c],
    az_sin_im: Arr[Fin[_n_exp_c], Fin[_n_m_c], _T_mat_c],
    d_out: Arr[Fin[_n_boxes_c], Fin[2], Fin[_n_lam_c], Fin[_n_m_c], _T_out_c],
):
    """Unit-stride AVX-512 branch-free adjoint azimuthal E2T projection."""
    for b in d_out.dom:
        for j in ring_mode_idx.dom:
            for m0 in d_out.dom[b, 0, j]:
                d_out[b, 0, j, m0] = 0.0
                d_out[b, 1, j, m0] = 0.0
            for r in ring_mode_idx.dom[j]:
                mu = ring_mode_idx[j, r]
                vr = let(v_re[b, mu])
                vi = let(v_im[b, mu])
                for m in d_out.dom[b, 0, j]:
                    d_out[b, 0, j, m] += (
                        az_cos_re[mu, m] * vr + az_cos_im[mu, m] * vi
                    )
                    d_out[b, 1, j, m] += (
                        az_sin_re[mu, m] * vr + az_sin_im[mu, m] * vi
                    )


@kernel
def taylor_e2e_sep_csr_cpu_kernel(
    w_re: Arr[Fin[_n_src_c], Fin[_n_exp_c], _T_val_c],
    w_im: Arr[Fin[_n_src_c], Fin[_n_exp_c], _T_val_c],
    dec_pow: Arr[Fin[2], Fin[_n_exp_c], _T_mat_c],
    u_re_pow: Arr[Fin[4], Fin[_n_exp_c], _T_mat_c],
    u_im_pow: Arr[Fin[4], Fin[_n_exp_c], _T_mat_c],
    v_re_pow: Arr[Fin[4], Fin[_n_exp_c], _T_mat_c],
    v_im_pow: Arr[Fin[4], Fin[_n_exp_c], _T_mat_c],
    cid_du_abs: Arr[Fin[_n_cids_c], Fin[4]],
    cid_du_sgn: Arr[Fin[_n_cids_c], _T_mat_c],
    cid_dv_abs: Arr[Fin[_n_cids_c], Fin[4]],
    cid_dv_sgn: Arr[Fin[_n_cids_c], _T_mat_c],
    cid_dd_idx: Arr[Fin[_n_cids_c], Fin[2]],
    pair_sbox: Arr[Fin[_n_tgt_c], _pairs_c, Fin[_n_src_c]],
    pair_cid: Arr[Fin[_n_tgt_c], _pairs_c, Fin[_n_cids_c]],
    v_re: Arr[Fin[_n_tgt_c], Fin[_n_exp_c], _T_out_c],
    v_im: Arr[Fin[_n_tgt_c], Fin[_n_exp_c], _T_out_c],
):
    """Unit-stride AVX-512 separable 1D-factored E2E shift & accumulate."""
    for t in v_re.dom:
        for mu0 in v_re.dom[t]:
            v_re[t, mu0] = 0.0
            v_im[t, mu0] = 0.0
        for j in pair_sbox.dom[t]:
            s = pair_sbox[t, j]
            c = pair_cid[t, j]
            ua = cid_du_abs[c]
            va = cid_dv_abs[c]
            di = cid_dd_idx[c]
            us = let(cid_du_sgn[c])
            vs = let(cid_dv_sgn[c])
            for mu in v_re.dom[t]:
                d_val = dec_pow[di, mu]
                ur = u_re_pow[ua, mu]
                ui = us * u_im_pow[ua, mu]
                vr = v_re_pow[va, mu]
                vi = vs * v_im_pow[va, mu]
                pr = d_val * (ur * vr - ui * vi)
                pi = d_val * (ur * vi + ui * vr)
                wr = w_re[s, mu]
                wi = w_im[s, mu]
                v_re[t, mu] += pr * wr - pi * wi
                v_im[t, mu] += pr * wi + pi * wr


@kernel
def taylor_e2e_sep_fp16_csr_cpu_kernel(
    w_re_bits: Arr[Fin[_n_src_c], Fin[_n_exp_c], np.uint16],
    w_im_bits: Arr[Fin[_n_src_c], Fin[_n_exp_c], np.uint16],
    w_re_scales: Arr[Fin[_n_src_c], np.float32],
    w_im_scales: Arr[Fin[_n_src_c], np.float32],
    dec_pow: Arr[Fin[2], Fin[_n_exp_c], np.float32],
    u_re_pow: Arr[Fin[4], Fin[_n_exp_c], np.float32],
    u_im_pow: Arr[Fin[4], Fin[_n_exp_c], np.float32],
    v_re_pow: Arr[Fin[4], Fin[_n_exp_c], np.float32],
    v_im_pow: Arr[Fin[4], Fin[_n_exp_c], np.float32],
    cid_du_abs: Arr[Fin[_n_cids_c], Fin[4]],
    cid_du_sgn: Arr[Fin[_n_cids_c], np.float32],
    cid_dv_abs: Arr[Fin[_n_cids_c], Fin[4]],
    cid_dv_sgn: Arr[Fin[_n_cids_c], np.float32],
    cid_dd_idx: Arr[Fin[_n_cids_c], Fin[2]],
    pair_sbox: Arr[Fin[_n_tgt_c], _pairs_c, Fin[_n_src_c]],
    pair_cid: Arr[Fin[_n_tgt_c], _pairs_c, Fin[_n_cids_c]],
    v_re: Arr[Fin[_n_tgt_c], Fin[_n_exp_c], np.float32],
    v_im: Arr[Fin[_n_tgt_c], Fin[_n_exp_c], np.float32],
):
    """Unit-stride AVX-512 FP16-storage separable E2E with FP32 accumulation."""
    for t in v_re.dom:
        for mu0 in v_re.dom[t]:
            v_re[t, mu0] = np.float32(0.0)
            v_im[t, mu0] = np.float32(0.0)
        for j in pair_sbox.dom[t]:
            s = pair_sbox[t, j]
            c = pair_cid[t, j]
            ua = cid_du_abs[c]
            va = cid_dv_abs[c]
            di = cid_dd_idx[c]
            us = let(cid_du_sgn[c])
            vs = let(cid_dv_sgn[c])
            sr = let(w_re_scales[s])
            si = let(w_im_scales[s])
            for mu in v_re.dom[t]:
                d_val = dec_pow[di, mu]
                ur = u_re_pow[ua, mu]
                ui = us * u_im_pow[ua, mu]
                vr = v_re_pow[va, mu]
                vi = vs * v_im_pow[va, mu]
                pr = d_val * (ur * vr - ui * vi)
                pi = d_val * (ur * vi + ui * vr)
                wr = _unpack_fp16_expr(w_re_bits[s, mu], sr)
                wi = _unpack_fp16_expr(w_im_bits[s, mu], si)
                v_re[t, mu] += pr * wr - pi * wi
                v_im[t, mu] += pr * wi + pi * wr


@kernel
def taylor_e2e_biharmonic_sep_csr_cpu_kernel(
    w0_re: Arr[Fin[_n_src_c], Fin[_n_exp_c], _T_val_c],
    w0_im: Arr[Fin[_n_src_c], Fin[_n_exp_c], _T_val_c],
    w1_re: Arr[Fin[_n_src_c], Fin[_n_exp_c], _T_val_c],
    w1_im: Arr[Fin[_n_src_c], Fin[_n_exp_c], _T_val_c],
    f_dd_pow: Arr[Fin[2], Fin[_n_exp_c], _T_mat_c],
    dec_pow: Arr[Fin[2], Fin[_n_exp_c], _T_mat_c],
    u_re_pow: Arr[Fin[4], Fin[_n_exp_c], _T_mat_c],
    u_im_pow: Arr[Fin[4], Fin[_n_exp_c], _T_mat_c],
    v_re_pow: Arr[Fin[4], Fin[_n_exp_c], _T_mat_c],
    v_im_pow: Arr[Fin[4], Fin[_n_exp_c], _T_mat_c],
    cid_du_abs: Arr[Fin[_n_cids_c], Fin[4]],
    cid_du_sgn: Arr[Fin[_n_cids_c], _T_mat_c],
    cid_dv_abs: Arr[Fin[_n_cids_c], Fin[4]],
    cid_dv_sgn: Arr[Fin[_n_cids_c], _T_mat_c],
    cid_dd_idx: Arr[Fin[_n_cids_c], Fin[2]],
    pair_sbox: Arr[Fin[_n_tgt_c], _pairs_c, Fin[_n_src_c]],
    pair_cid: Arr[Fin[_n_tgt_c], _pairs_c, Fin[_n_cids_c]],
    v0_re: Arr[Fin[_n_tgt_c], Fin[_n_exp_c], _T_out_c],
    v0_im: Arr[Fin[_n_tgt_c], Fin[_n_exp_c], _T_out_c],
    v1_re: Arr[Fin[_n_tgt_c], Fin[_n_exp_c], _T_out_c],
    v1_im: Arr[Fin[_n_tgt_c], Fin[_n_exp_c], _T_out_c],
):
    """Unit-stride AVX-512 2-channel Biharmonic separable E2E shift."""
    for t in v0_re.dom:
        for mu0 in v0_re.dom[t]:
            v0_re[t, mu0] = 0.0
            v0_im[t, mu0] = 0.0
            v1_re[t, mu0] = 0.0
            v1_im[t, mu0] = 0.0
        for j in pair_sbox.dom[t]:
            s = pair_sbox[t, j]
            c = pair_cid[t, j]
            ua = cid_du_abs[c]
            va = cid_dv_abs[c]
            di = cid_dd_idx[c]
            us = let(cid_du_sgn[c])
            vs = let(cid_dv_sgn[c])
            for mu in v0_re.dom[t]:
                d_val = dec_pow[di, mu]
                fd = f_dd_pow[di, mu]
                ur = u_re_pow[ua, mu]
                ui = us * u_im_pow[ua, mu]
                vr = v_re_pow[va, mu]
                vi = vs * v_im_pow[va, mu]
                pr = d_val * (ur * vr - ui * vi)
                pi = d_val * (ur * vi + ui * vr)
                w0r = w0_re[s, mu]
                w0i = w0_im[s, mu]
                c0r = fd * w0r + w1_re[s, mu]
                c0i = fd * w0i + w1_im[s, mu]
                v0_re[t, mu] += pr * c0r - pi * c0i
                v0_im[t, mu] += pr * c0i + pi * c0r
                v1_re[t, mu] += pr * w0r - pi * w0i
                v1_im[t, mu] += pr * w0i + pi * w0r


@kernel
def taylor_e2e_merge_cpu_kernel(
    w_re: Arr[Fin[_n_src_c], Fin[_n_exp_c], _T_val_c],
    w_im: Arr[Fin[_n_src_c], Fin[_n_exp_c], _T_val_c],
    slab_children: Arr[Fin[_n_slabs_c], Fin[_n_merge_k_c], Fin[_n_src_c]],
    slab_valid: Arr[Fin[_n_slabs_c], Fin[_n_merge_k_c], _T_mat_c],
    sh_re: Arr[Fin[_n_merge_k_c], Fin[_n_exp_c], _T_mat_c],
    sh_im: Arr[Fin[_n_merge_k_c], Fin[_n_exp_c], _T_mat_c],
    u_re: Arr[Fin[_n_slabs_c], Fin[_n_exp_c], _T_out_c],
    u_im: Arr[Fin[_n_slabs_c], Fin[_n_exp_c], _T_out_c],
):
    """Unit-stride AVX-512 CGR99 parent-slab merge kernel."""
    for sl in u_re.dom:
        for mu0 in u_re.dom[sl]:
            u_re[sl, mu0] = 0.0
            u_im[sl, mu0] = 0.0
        for c in slab_children.dom[sl]:
            sc = slab_children[sl, c]
            val = let(slab_valid[sl, c])
            for mu in u_re.dom[sl]:
                wr = val * w_re[sc, mu]
                wi = val * w_im[sc, mu]
                pr = sh_re[c, mu]
                pi = sh_im[c, mu]
                u_re[sl, mu] += pr * wr - pi * wi
                u_im[sl, mu] += pr * wi + pi * wr


@kernel
def taylor_dense_matvec_complex_cpu_kernel(
    inp_re: Arr[Fin[_n_boxes_c], Fin[_n_in_c], _T_val_c],
    inp_im: Arr[Fin[_n_boxes_c], Fin[_n_in_c], _T_val_c],
    mat_re_t: Arr[Fin[_n_in_c], Fin[_n_out_c], _T_mat_c],
    mat_im_t: Arr[Fin[_n_in_c], Fin[_n_out_c], _T_mat_c],
    scale: _T_mat_c,
    out_re: Arr[Fin[_n_boxes_c], Fin[_n_out_c], _T_out_c],
    out_im: Arr[Fin[_n_boxes_c], Fin[_n_out_c], _T_out_c],
    *,
    accumulate: Const[bool] = False,
):
    """Unit-stride AVX-512 split-complex projection / lift matvec."""
    for b in out_re.dom:
        if not accumulate:
            for r0 in out_re.dom[b]:
                out_re[b, r0] = 0.0
                out_im[b, r0] = 0.0
        for c in mat_re_t.dom:
            xr = let(scale * inp_re[b, c])
            xi = let(scale * inp_im[b, c])
            for r in out_re.dom[b]:
                mr = mat_re_t[c, r]
                mi = mat_im_t[c, r]
                out_re[b, r] += mr * xr - mi * xi
                out_im[b, r] += mr * xi + mi * xr


@kernel
def taylor_svd_m2l_csr_cpu_kernel(
    w_src: Arr[Fin[_n_src_c], Fin[_n_rank_c], _T_val_c],
    c_quad_t: Arr[Fin[_n_quad_c], Fin[_n_rank_c], Fin[_n_rank_c], _T_mat_c],
    u_sgn_lut: Arr[Fin[4], Fin[_n_rank_c], _T_mat_c],
    v_sgn_lut: Arr[Fin[4], Fin[_n_rank_c], _T_mat_c],
    cid_qid: Arr[Fin[_n_cids_c], Fin[_n_quad_c]],
    cid_fxy: Arr[Fin[_n_cids_c], Fin[4]],
    pair_sbox: Arr[Fin[_n_tgt_c], _pairs_c, Fin[_n_src_c]],
    pair_cid: Arr[Fin[_n_tgt_c], _pairs_c, Fin[_n_cids_c]],
    v_out: Arr[Fin[_n_tgt_c], Fin[_n_rank_c], _T_out_c],
):
    """Unit-stride AVX-512 parity-compressed 32-quadrant real SVD M2L."""
    for t in v_out.dom:
        for ro0 in v_out.dom[t]:
            v_out[t, ro0] = 0.0
        for j in pair_sbox.dom[t]:
            s = pair_sbox[t, j]
            c = pair_cid[t, j]
            q = cid_qid[c]
            fxy = cid_fxy[c]
            for ri in c_quad_t.dom[q]:
                ws = let(v_sgn_lut[fxy, ri] * w_src[s, ri])
                for ro in v_out.dom[t]:
                    v_out[t, ro] += (u_sgn_lut[fxy, ro] * ws) * c_quad_t[q, ri, ro]


@kernel
def taylor_svd_m2l_complex_csr_cpu_kernel(
    w_re: Arr[Fin[_n_src_c], Fin[_n_rank_c], _T_val_c],
    w_im: Arr[Fin[_n_src_c], Fin[_n_rank_c], _T_val_c],
    c_re_t: Arr[Fin[_n_quad_c], Fin[_n_rank_c], Fin[_n_rank_c], _T_mat_c],
    c_im_t: Arr[Fin[_n_quad_c], Fin[_n_rank_c], Fin[_n_rank_c], _T_mat_c],
    u_sgn_lut: Arr[Fin[4], Fin[_n_rank_c], _T_mat_c],
    v_sgn_lut: Arr[Fin[4], Fin[_n_rank_c], _T_mat_c],
    cid_qid: Arr[Fin[_n_cids_c], Fin[_n_quad_c]],
    cid_fxy: Arr[Fin[_n_cids_c], Fin[4]],
    pair_sbox: Arr[Fin[_n_tgt_c], _pairs_c, Fin[_n_src_c]],
    pair_cid: Arr[Fin[_n_tgt_c], _pairs_c, Fin[_n_cids_c]],
    v_re: Arr[Fin[_n_tgt_c], Fin[_n_rank_c], _T_out_c],
    v_im: Arr[Fin[_n_tgt_c], Fin[_n_rank_c], _T_out_c],
):
    """Unit-stride AVX-512 parity-compressed 32-quadrant complex SVD M2L."""
    for t in v_re.dom:
        for ro0 in v_re.dom[t]:
            v_re[t, ro0] = 0.0
            v_im[t, ro0] = 0.0
        for j in pair_sbox.dom[t]:
            s = pair_sbox[t, j]
            c = pair_cid[t, j]
            q = cid_qid[c]
            fxy = cid_fxy[c]
            for ri in c_re_t.dom[q]:
                vs = let(v_sgn_lut[fxy, ri])
                wr = let(vs * w_re[s, ri])
                wi = let(vs * w_im[s, ri])
                for ro in v_re.dom[t]:
                    us = u_sgn_lut[fxy, ro]
                    cr = c_re_t[q, ri, ro]
                    ci = c_im_t[q, ri, ro]
                    v_re[t, ro] += us * (cr * wr - ci * wi)
                    v_im[t, ro] += us * (cr * wi + ci * wr)


# ---------------------------------------------------------------------------
# 2. Checked Native-C Schedules & Cached Compilers
# ---------------------------------------------------------------------------


def _build_p2m_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_p2m_volume_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return Schedule(k, target="c").parallel(k.b).with_host_isa()


def _build_octant_wh_fwd_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_octant_wh_forward_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        Schedule(k, target="c")
        .expand_reduction(k.wh_buf)
        .parallel(k.p)
        .simd(k.mu)
        .with_host_isa()
    )


def _build_m2m_wh_sched(dt: np.dtype[Any], accumulate: bool) -> Schedule:
    k = taylor_m2m_apply_wh_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt, accumulate=bool(accumulate)
    )
    return Schedule(k, target="c").parallel(k.p).with_host_isa()


def _build_l2l_wh_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_l2l_apply_wh_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        Schedule(k, target="c")
        .expand_reduction(k.wh_loc)
        .parallel(k.p)
        .simd(k.mu)
        .with_host_isa()
    )


def _build_octant_wh_bwd_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_octant_wh_backward_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        Schedule(k, target="c")
        .expand_reduction(k.loc_child)
        .parallel(k.i)
        .simd(k.mu)
        .with_host_isa()
    )


def _build_l2p_sched(dt: np.dtype[Any], accumulate: bool) -> Schedule:
    k = taylor_l2p_volume_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt, accumulate=bool(accumulate)
    )
    return Schedule(k, target="c").parallel(k.b).with_host_isa()


def _build_sparse_apply_sched(dt: np.dtype[Any], accumulate: bool) -> Schedule:
    k = taylor_sparse_apply_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt, accumulate=bool(accumulate)
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.r).with_host_isa()


def _build_t2e_radial_sched(dt: np.dtype[Any], biharmonic: bool) -> Schedule:
    base_k = (
        taylor_t2e_biharmonic_radial_horner_kernel
        if biharmonic
        else taylor_t2e_radial_horner_kernel
    )
    k = base_k.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        Schedule(k, target="c")
        .assume(k.n_ch_p <= 64)
        .contract(
            k.acc,
            lambda b, j, r, c, g: (g, c),
            registers=False,
            memory="private",
        )
        .parallel(k.b)
        .with_host_isa()
    )


def _build_t2e_radial_fast_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_t2e_radial_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return (
        Schedule(k, target="c")
        .parallel(k.b)
        .simd(k.c1)
        .with_host_isa()
    )


def _build_t2e_azimuthal_tiled_sched(
    dt: np.dtype[Any], tile_b: int = 8
) -> Schedule:
    k = taylor_t2e_azimuthal_tiled_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt, tile_b=int(tile_b)
    )
    return (
        Schedule(k, target="c")
        .assume(k.n_ch_ev_c <= 64)
        .assume(k.n_ch_od_c <= 64)
        .contract(
            k.c_ev_t,
            lambda g, j, ce, bi: (ce, bi),
            registers=False,
            memory="private",
        )
        .contract(
            k.c_od_t,
            lambda g, j, co, bi: (co, bi),
            registers=False,
            memory="private",
        )
        .parallel(k.g)
        .simd(k.bi)
        .simd(k.bi2)
        .with_host_isa()
    )


def _build_e2t_azimuthal_tiled_sched(
    dt: np.dtype[Any], tile_b: int = 8
) -> Schedule:
    k = taylor_e2t_azimuthal_tiled_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt, tile_b=int(tile_b), max_m=32
    )
    return (
        Schedule(k, target="c")
        .parallel(k.g)
        .simd(k.bi)
        .simd(k.bi2)
        .with_host_isa()
    )


def _build_t2e_azimuthal_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_t2e_azimuthal_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return Schedule(k, target="c").parallel(k.b).with_host_isa()


def _build_t2e_azimuthal_ring_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_t2e_azimuthal_ring_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return Schedule(k, target="c").parallel(k.b).with_host_isa()


def _build_e2e_sep_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_e2e_sep_csr_cpu_kernel.specialize(T_val_c=dt, T_mat_c=dt, T_out_c=dt)
    return Schedule(k, target="c").parallel(k.t).simd(k.mu).with_host_isa()


def _build_e2e_precomp_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_e2e_precomp_csr_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return Schedule(k, target="c").parallel(k.t).simd(k.mu).with_host_isa()


def _build_e2e_precomp_fp16_sched() -> Schedule:
    k = taylor_e2e_precomp_fp16_csr_cpu_kernel
    return Schedule(k, target="c").parallel(k.t).simd(k.mu).with_host_isa()


def _build_e2e_bih_precomp_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_e2e_biharmonic_precomp_csr_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return Schedule(k, target="c").parallel(k.t).simd(k.mu).with_host_isa()


def _build_e2e_sep_fp16_sched() -> Schedule:
    k = taylor_e2e_sep_fp16_csr_cpu_kernel
    return Schedule(k, target="c").parallel(k.t).simd(k.mu).with_host_isa()


def _build_e2e_bih_sep_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_e2e_biharmonic_sep_csr_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return Schedule(k, target="c").parallel(k.t).simd(k.mu).with_host_isa()


def _build_bih_monopole_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_biharmonic_monopole_csr_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt
    )
    return Schedule(k, target="c").parallel(k.t).with_host_isa()


def _build_e2e_merge_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_e2e_merge_cpu_kernel.specialize(T_val_c=dt, T_mat_c=dt, T_out_c=dt)
    return Schedule(k, target="c").parallel(k.sl).simd(k.mu).with_host_isa()


def _build_e2e_split_z_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_e2e_split_z_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return Schedule(k, target="c").parallel(k.t).simd(k.mu).with_host_isa()


def _build_e2e_split_y_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_e2e_split_y_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return Schedule(k, target="c").parallel(k.t).simd(k.mu).with_host_isa()


def _build_e2t_azimuthal_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_e2t_azimuthal_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.m).with_host_isa()


def _build_e2t_azimuthal_ring_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_e2t_azimuthal_ring_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return Schedule(k, target="c").parallel(k.b).with_host_isa()


def _build_e2t_radial_sched(dt: np.dtype[Any], biharmonic: bool) -> Schedule:
    base_k = (
        taylor_e2t_biharmonic_radial_horner_kernel
        if biharmonic
        else taylor_e2t_radial_horner_kernel
    )
    k = base_k.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        Schedule(k, target="c")
        .assume(k.n_m <= 32)
        .contract(
            k.lp,
            lambda b, j, r, mi: mi,
            registers=False,
            memory="private",
        )
        .parallel(k.b)
        .with_host_isa()
    )


def _build_e2t_radial_fast_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_e2t_radial_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.mi).with_host_isa()


def _build_dense_matvec_sched(dt: np.dtype[Any], accumulate: bool) -> Schedule:
    k = taylor_dense_matvec_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt, accumulate=bool(accumulate)
    )
    return Schedule(k, target="c").parallel(k.b).with_host_isa()


def _build_dense_matvec_complex_sched(
    dt: np.dtype[Any], accumulate: bool
) -> Schedule:
    k = taylor_dense_matvec_complex_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt, accumulate=bool(accumulate)
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.r).with_host_isa()


def _build_svd_m2l_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_svd_m2l_csr_cpu_kernel.specialize(T_val_c=dt, T_mat_c=dt, T_out_c=dt)
    return Schedule(k, target="c").parallel(k.t).simd(k.ro).with_host_isa()


def _build_svd_m2l_complex_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_svd_m2l_complex_csr_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return Schedule(k, target="c").parallel(k.t).simd(k.ro).with_host_isa()


def _build_list34_sched(dt: np.dtype[Any], accumulate: bool) -> Schedule:
    k = taylor_list34_csr_cpu_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt, accumulate=bool(accumulate)
    )
    sched = Schedule(k, target="c").parallel(k.t)
    sched = sched.simd(k.r if accumulate else k.r[1])
    return sched.with_host_isa()


def _build_gather_weights_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_gather_box_weights_kernel.specialize(T_val=dt, T_out=dt)
    return Schedule(k, target="c").parallel(k.b).with_host_isa()


def _build_scatter_pot_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_scatter_box_pot_kernel.specialize(T_val=dt, T_out=dt)
    return Schedule(k, target="c").parallel(k.b).with_host_isa()


def all_taylor_native_c_schedules(
    dtype: Any = np.float64,
) -> tuple[Schedule, ...]:
    """Return every Native-C ``Schedule`` used by :mod:`taylor_m2l` for ISL gates."""
    from volumential.fmm.taylor_m2l._helmholtz_exp import (
        all_helmholtz_prop_native_c_schedules,
    )

    dt = np.dtype(dtype)
    prop_scheds = tuple(s for _, s in all_helmholtz_prop_native_c_schedules(dt))
    return (
        _build_p2m_sched(dt),
        _build_octant_wh_fwd_sched(dt),
        _build_m2m_wh_sched(dt, False),
        _build_m2m_wh_sched(dt, True),
        _build_l2l_wh_sched(dt),
        _build_octant_wh_bwd_sched(dt),
        _build_l2p_sched(dt, False),
        _build_l2p_sched(dt, True),
        _build_sparse_apply_sched(dt, False),
        _build_sparse_apply_sched(dt, True),
        _build_t2e_radial_sched(dt, False),
        _build_t2e_radial_sched(dt, True),
        _build_t2e_radial_fast_sched(dt),
        _build_t2e_azimuthal_sched(dt),
        _build_t2e_azimuthal_ring_sched(dt),
        _build_t2e_azimuthal_tiled_sched(dt, 8),
        _build_e2e_sep_sched(dt),
        _build_e2e_sep_fp16_sched(),
        _build_e2e_bih_sep_sched(dt),
        _build_e2e_precomp_sched(dt),
        _build_e2e_precomp_fp16_sched(),
        _build_e2e_bih_precomp_sched(dt),
        _build_bih_monopole_sched(dt),
        _build_e2e_merge_sched(dt),
        _build_e2e_split_z_sched(dt),
        _build_e2e_split_y_sched(dt),
        _build_e2t_azimuthal_sched(dt),
        _build_e2t_azimuthal_ring_sched(dt),
        _build_e2t_azimuthal_tiled_sched(dt, 8),
        _build_e2t_radial_sched(dt, False),
        _build_e2t_radial_sched(dt, True),
        _build_e2t_radial_fast_sched(dt),
        _build_dense_matvec_sched(dt, False),
        _build_dense_matvec_sched(dt, True),
        _build_dense_matvec_complex_sched(dt, False),
        _build_dense_matvec_complex_sched(dt, True),
        _build_svd_m2l_sched(dt),
        _build_svd_m2l_complex_sched(dt),
        _build_list34_sched(dt, False),
        _build_list34_sched(dt, True),
        _build_gather_weights_sched(dt),
        _build_scatter_pot_sched(dt),
        *prop_scheds,
    )


@lru_cache(maxsize=8)
def _p2m_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_p2m_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _octant_wh_fwd_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_octant_wh_fwd_sched(np.dtype(dt_str)))


@lru_cache(maxsize=16)
def _m2m_wh_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_m2m_wh_sched(np.dtype(dt_str), bool(accumulate))
    )


@lru_cache(maxsize=8)
def _l2l_wh_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_l2l_wh_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _octant_wh_bwd_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_octant_wh_bwd_sched(np.dtype(dt_str)))


@lru_cache(maxsize=16)
def _l2p_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_l2p_sched(np.dtype(dt_str), bool(accumulate))
    )


@lru_cache(maxsize=16)
def _sparse_apply_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_sparse_apply_sched(np.dtype(dt_str), bool(accumulate))
    )


@lru_cache(maxsize=16)
def _t2e_radial_knl(dt_str: str, biharmonic: bool) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_t2e_radial_sched(np.dtype(dt_str), bool(biharmonic))
    )


@lru_cache(maxsize=8)
def _t2e_radial_fast_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_t2e_radial_fast_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _t2e_azimuthal_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_t2e_azimuthal_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _t2e_azimuthal_ring_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_t2e_azimuthal_ring_sched(np.dtype(dt_str))
    )


@lru_cache(maxsize=8)
def _t2e_azimuthal_tiled_knl(dt_str: str, tile_b: int = 8) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_t2e_azimuthal_tiled_sched(np.dtype(dt_str), int(tile_b))
    )


@lru_cache(maxsize=8)
def _e2t_azimuthal_tiled_knl(dt_str: str, tile_b: int = 8) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_e2t_azimuthal_tiled_sched(np.dtype(dt_str), int(tile_b))
    )


@lru_cache(maxsize=8)
def _e2e_sep_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_e2e_sep_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _e2e_precomp_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_e2e_precomp_sched(np.dtype(dt_str)))


@lru_cache(maxsize=4)
def _e2e_precomp_fp16_knl() -> NativeCKernel:
    return compile_native_c_schedule(_build_e2e_precomp_fp16_sched())


@lru_cache(maxsize=8)
def _e2e_bih_precomp_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_e2e_bih_precomp_sched(np.dtype(dt_str)))


@lru_cache(maxsize=4)
def _e2e_sep_fp16_knl() -> NativeCKernel:
    return compile_native_c_schedule(_build_e2e_sep_fp16_sched())


@lru_cache(maxsize=8)
def _e2e_bih_sep_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_e2e_bih_sep_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _bih_monopole_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_bih_monopole_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _e2e_merge_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_e2e_merge_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _e2e_split_z_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_e2e_split_z_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _e2e_split_y_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_e2e_split_y_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _e2t_azimuthal_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_e2t_azimuthal_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _e2t_azimuthal_ring_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_e2t_azimuthal_ring_sched(np.dtype(dt_str))
    )


@lru_cache(maxsize=16)
def _e2t_radial_knl(dt_str: str, biharmonic: bool) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_e2t_radial_sched(np.dtype(dt_str), bool(biharmonic))
    )


@lru_cache(maxsize=8)
def _e2t_radial_fast_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_e2t_radial_fast_sched(np.dtype(dt_str)))


@lru_cache(maxsize=16)
def _dense_matvec_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_dense_matvec_sched(np.dtype(dt_str), bool(accumulate))
    )


@lru_cache(maxsize=16)
def _dense_matvec_complex_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_dense_matvec_complex_sched(np.dtype(dt_str), bool(accumulate))
    )


@lru_cache(maxsize=8)
def _svd_m2l_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_svd_m2l_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _svd_m2l_complex_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_svd_m2l_complex_sched(np.dtype(dt_str)))


@lru_cache(maxsize=16)
def _list34_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_list34_sched(np.dtype(dt_str), bool(accumulate))
    )


@lru_cache(maxsize=8)
def _gather_weights_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_gather_weights_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _scatter_pot_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_scatter_pot_sched(np.dtype(dt_str)))


def clear_taylor_native_c_cache() -> None:
    """Clear all cached compiled Native-C schedules in :mod:`taylor_m2l`."""
    from volumential.fmm.taylor_m2l._helmholtz_exp import (
        clear_helmholtz_prop_caches,
    )

    for obj in globals().values():
        cc = getattr(obj, "cache_clear", None)
        if callable(cc):
            cc()
    clear_helmholtz_prop_caches()


# ---------------------------------------------------------------------------
# 3. Cached Host Mirrors for Static Level Plans & Operators
# ---------------------------------------------------------------------------


def _h_arr(queue: Any, arr: Any) -> np.ndarray:
    """Return a C-contiguous host NumPy mirror of *arr*."""
    return np.ascontiguousarray(to_host(queue, arr))


def _h_rows(queue: Any, rows: Rows | None) -> Rows | None:
    """Return a host NumPy :class:`loopty.Rows` mirror of *rows*."""
    if rows is None:
        return None
    return Rows(
        _h_arr(queue, rows.values),
        offsets=_h_arr(queue, rows.offsets),
    )


@dataclass(frozen=True)
class _DirectConeHost:
    """Host mirror of :class:`DirectConeCSR`."""

    n_pairs: int
    pair_sbox_rows: Rows | None
    pair_cid_rows: Rows | None


@dataclass(frozen=True)
class _MergeShiftZHost:
    """Host mirror of :class:`MergeShiftZPlan`."""

    n_src_slabs: int
    n_tgt_slabs: int
    src_children: np.ndarray
    src_valid: np.ndarray
    merge_re: np.ndarray
    merge_im: np.ndarray
    slab_sbox_rows: Rows
    slab_cid_rows: Rows
    slab_du_abs: np.ndarray
    slab_du_sgn: np.ndarray
    slab_dv_abs: np.ndarray
    slab_dv_sgn: np.ndarray
    slab_dd3: np.ndarray
    slab_phi_re: np.ndarray
    slab_phi_im: np.ndarray
    tgt_slab0: np.ndarray
    tgt_slab1: np.ndarray
    tgt_has1: np.ndarray
    tgt_use_decay0: np.ndarray
    tgt_xy_id: np.ndarray
    decay_one: np.ndarray
    split_xy_re: np.ndarray
    split_xy_im: np.ndarray


@dataclass(frozen=True)
class _MergeShiftYHost:
    """Host mirror of :class:`MergeShiftYPlan`."""

    n_src_slabs: int
    n_tgt_slabs: int
    src_children: np.ndarray
    src_valid: np.ndarray
    merge_re: np.ndarray
    merge_im: np.ndarray
    slab_sbox_rows: Rows
    slab_cid_rows: Rows
    slab_du_abs: np.ndarray
    slab_du_sgn: np.ndarray
    slab_dv_abs: np.ndarray
    slab_dv_sgn: np.ndarray
    slab_dd3: np.ndarray
    slab_phi_re: np.ndarray
    slab_phi_im: np.ndarray
    tgt_slab: np.ndarray
    tgt_x_id: np.ndarray
    split_x_re: np.ndarray
    split_x_im: np.ndarray


@dataclass(frozen=True)
class _MonomialOpsHost:
    """Host mirror of :class:`MonomialLevelDeviceOps`."""

    ops: Any
    work_dtype: np.dtype[Any]
    c2f_val: np.ndarray
    c2f_col: np.ndarray
    f2c_val: np.ndarray
    f2c_col: np.ndarray
    lam_pows: np.ndarray
    s_rho: np.ndarray
    ch_bits_lsb: np.ndarray
    m_bits_lsb: np.ndarray
    r_valid_m: np.ndarray
    even_m_rev: np.ndarray
    odd_m_rev: np.ndarray
    zero_m: np.ndarray
    zero_mode: np.ndarray
    ring_of_mode: tuple[np.ndarray, ...]
    ring_mode_rev_idx: tuple[np.ndarray, ...]
    ring_valid: tuple[np.ndarray, ...]
    jm_ring: np.ndarray
    jm_is_odd: np.ndarray
    e2t_reinsch_coeff: tuple[np.ndarray, ...]
    e2t_reinsch_sgn: tuple[np.ndarray, ...]
    e2t_cos_out_scale: tuple[np.ndarray, ...]
    e2t_sin_out_scale: tuple[np.ndarray, ...]
    cos_phi: tuple[np.ndarray, ...]
    sin_phi: tuple[np.ndarray, ...]
    c2_mode: tuple[np.ndarray, ...]
    s2_mode: tuple[np.ndarray, ...]
    sgn2_mode: tuple[np.ndarray, ...]
    coef2_mode: tuple[np.ndarray, ...]
    f_dd_pow: tuple[np.ndarray, ...]
    dec_pow: tuple[np.ndarray, ...]
    u_re_pow: tuple[np.ndarray, ...]
    u_im_pow: tuple[np.ndarray, ...]
    v_re_pow: tuple[np.ndarray, ...]
    v_im_pow: tuple[np.ndarray, ...]
    cid_du_abs: tuple[np.ndarray, ...]
    cid_du_sgn: tuple[np.ndarray, ...]
    cid_dv_abs: tuple[np.ndarray, ...]
    cid_dv_sgn: tuple[np.ndarray, ...]
    cid_dd3: tuple[np.ndarray, ...]
    swap_z2y_val: np.ndarray
    swap_z2y_col: np.ndarray
    swap_z2x_val: np.ndarray
    swap_z2x_col: np.ndarray
    swap_y2z_t_val: np.ndarray
    swap_y2z_t_col: np.ndarray
    swap_x2z_t_val: np.ndarray
    swap_x2z_t_col: np.ndarray
    ring_mode_rows: tuple[Rows, ...]
    az_t2e_re_t: tuple[np.ndarray, ...]
    az_t2e_im_t: tuple[np.ndarray, ...]
    az_e2t_cos_re: tuple[np.ndarray, ...]
    az_e2t_cos_im: tuple[np.ndarray, ...]
    az_e2t_sin_re: tuple[np.ndarray, ...]
    az_e2t_sin_im: tuple[np.ndarray, ...]
    lam2: np.ndarray
    t2e_lm: np.ndarray
    t2e_lm_srho: np.ndarray
    e2t_w0: np.ndarray
    e2t_w1: np.ndarray
    ring_starts: tuple[np.ndarray, ...]
    even_ch_idx: np.ndarray
    odd_ch_idx: np.ndarray
    even_m_idx: np.ndarray
    odd_m_idx: np.ndarray
    az_t2e_ev: tuple[np.ndarray, ...]
    az_t2e_od: tuple[np.ndarray, ...]
    az_t2e_ev_t: tuple[np.ndarray, ...]
    az_t2e_od_t: tuple[np.ndarray, ...]
    az_e2t_c_ev: tuple[np.ndarray, ...]
    az_e2t_s_ev: tuple[np.ndarray, ...]
    az_e2t_c_od: tuple[np.ndarray, ...]
    az_e2t_s_od: tuple[np.ndarray, ...]
    az_e2t_c_ev_t: tuple[np.ndarray, ...]
    az_e2t_s_ev_t: tuple[np.ndarray, ...]
    az_e2t_c_od_t: tuple[np.ndarray, ...]
    az_e2t_s_od_t: tuple[np.ndarray, ...]
    cone_phi_re: tuple[np.ndarray, ...]
    cone_phi_im: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class _SVDConePairHost:
    """Host mirror of :class:`SVDConePairDeviceOps` with precomputed 4-sign LUTs."""

    rank: int
    v_h_pos_re: np.ndarray
    v_h_pos_im: np.ndarray | None
    v_h_neg_re: np.ndarray
    v_h_neg_im: np.ndarray | None
    u_t_pos_re: np.ndarray
    u_t_pos_im: np.ndarray | None
    u_t_neg_re: np.ndarray
    u_t_neg_im: np.ndarray | None
    c_quad_t_re: np.ndarray
    c_quad_t_im: np.ndarray | None
    u_sgn_lut: np.ndarray
    v_sgn_lut: np.ndarray


@dataclass(frozen=True)
class _SVDOpsHost:
    """Host mirror of :class:`SVDLevelDeviceOps`."""

    ops: Any
    work_dtype: np.dtype[Any]
    extent_scale: float
    cone_pair: tuple[_SVDConePairHost, ...]
    cid_qid: tuple[np.ndarray, ...]
    cid_fxy: tuple[np.ndarray, ...]
    swap_z2y_val: np.ndarray
    swap_z2y_col: np.ndarray
    swap_z2x_val: np.ndarray
    swap_z2x_col: np.ndarray
    swap_y2z_t_val: np.ndarray
    swap_y2z_t_col: np.ndarray
    swap_x2z_t_val: np.ndarray
    swap_x2z_t_col: np.ndarray


@dataclass(frozen=True)
class _LevelM2LHost:
    """Host mirror of :class:`LevelM2LPlan`."""

    level: int
    n_src_lev: int
    n_tgt_lev: int
    has_work: bool
    monomial_ops: _MonomialOpsHost | None
    svd_ops: _SVDOpsHost | None
    direct_cones: tuple[_DirectConeHost, ...]
    all_cousins_sbox_rows: Rows | None
    merge_z: tuple[_MergeShiftZHost | None, _MergeShiftZHost | None]
    merge_y: tuple[_MergeShiftYHost | None, _MergeShiftYHost | None]


@dataclass(frozen=True)
class _HierarchyHost:
    """Host mirror of :class:`LevelHierarchyPlan`."""

    parent_level: int
    child_level: int
    n_parents: int
    n_active_children: int
    child_ids: np.ndarray
    child_valid: np.ndarray
    parent_local_ids: np.ndarray
    active_child_parent: np.ndarray
    active_child_oct: np.ndarray
    active_child_dst: np.ndarray
    t_m2m: np.ndarray
    t_l2l_val: np.ndarray
    t_l2l_row: np.ndarray


@dataclass(frozen=True)
class _List34LevelHost:
    """Host mirror of :class:`List34LevelPlan`."""

    n_tgt_boxes: int
    n_pairs: int
    case_mats_t_re: np.ndarray
    case_mats_t_im: np.ndarray | None
    pair_sbox_rows: Rows
    pair_case_rows: Rows
    pair_scale_rows: Rows
    dst_idx: np.ndarray
    box_gidx: np.ndarray | None


@dataclass(frozen=True)
class _List4Host:
    """Host mirror of :class:`List4DevicePlan`."""

    n_src_boxes: int
    n_cases: int
    src_gidx: np.ndarray
    level_plans: tuple[tuple[int, _List34LevelHost], ...]


def _precompute_e2e_phi(
    dec_pow: np.ndarray,
    u_re_pow: np.ndarray,
    u_im_pow: np.ndarray,
    v_re_pow: np.ndarray,
    v_im_pow: np.ndarray,
    cid_du_abs: np.ndarray,
    cid_du_sgn: np.ndarray,
    cid_dv_abs: np.ndarray,
    cid_dv_sgn: np.ndarray,
    cid_dd_idx: np.ndarray,
    dtype: np.dtype[Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute dense ``(n_cids, n_exp)`` complex shift arrays on host."""
    d_val = np.asarray(dec_pow, dtype=np.float64)[cid_dd_idx]
    ur = np.asarray(u_re_pow, dtype=np.float64)[cid_du_abs]
    ui = (
        np.asarray(cid_du_sgn, dtype=np.float64)[:, None]
        * np.asarray(u_im_pow, dtype=np.float64)[cid_du_abs]
    )
    vr = np.asarray(v_re_pow, dtype=np.float64)[cid_dv_abs]
    vi = (
        np.asarray(cid_dv_sgn, dtype=np.float64)[:, None]
        * np.asarray(v_im_pow, dtype=np.float64)[cid_dv_abs]
    )
    phi_re = np.ascontiguousarray(d_val * (ur * vr - ui * vi), dtype=dtype)
    phi_im = np.ascontiguousarray(d_val * (ur * vi + ui * vr), dtype=dtype)
    return phi_re, phi_im


def _mirror_monomial_ops(queue: Any, mdev: Any) -> _MonomialOpsHost:
    cached = getattr(mdev, "_native_c_host", None)
    if cached is not None:
        return cached
    ops = mdev.ops
    rule = ops.rule
    dt = np.dtype(mdev.work_dtype)
    d = len(mdev.ring_of_mode_dev)
    n_m = int(ops.n_m)
    m_arr = np.arange(n_m, dtype=np.int64)
    even_mask = (m_arr & 1) == 0
    odd_mask = ~even_mask

    if d < 3:
        ev_ch_list = [0, 2] if n_m > 2 else [0]
        od_ch_list = [1] if n_m > 1 else [0]
        ev_m_list = [0]
        od_m_list = [1] if n_m > 1 else [0]
    else:
        ev_ch_list = list(range(0, n_m, 2)) + [n_m + m for m in range(2, n_m, 2)]
        od_ch_list = list(range(1, n_m, 2)) + [n_m + m for m in range(1, n_m, 2)]
        if not od_ch_list:
            od_ch_list = [0]
        ev_m_list = list(range(0, n_m, 2))
        od_m_list = list(range(1, n_m, 2)) or [0]

    even_ch_idx = np.ascontiguousarray(ev_ch_list, dtype=np.int32)
    odd_ch_idx = np.ascontiguousarray(od_ch_list, dtype=np.int32)
    even_m_idx = np.ascontiguousarray(ev_m_list, dtype=np.int32)
    odd_m_idx = np.ascontiguousarray(od_m_list, dtype=np.int32)

    rm_rows_list: list[Rows] = []
    ring_starts_list: list[np.ndarray] = []
    t2e_re_list: list[np.ndarray] = []
    t2e_im_list: list[np.ndarray] = []
    e2t_cre_list: list[np.ndarray] = []
    e2t_cim_list: list[np.ndarray] = []
    e2t_sre_list: list[np.ndarray] = []
    e2t_sim_list: list[np.ndarray] = []
    az_t2e_ev_list: list[np.ndarray] = []
    az_t2e_od_list: list[np.ndarray] = []
    az_e2t_c_ev_list: list[np.ndarray] = []
    az_e2t_s_ev_list: list[np.ndarray] = []
    az_e2t_c_od_list: list[np.ndarray] = []
    az_e2t_s_od_list: list[np.ndarray] = []

    for ax in range(d):
        n_exp_ax = int(rule.mode_counts_by_axis[ax])
        starts_ax = np.ascontiguousarray(
            rule.ring_starts_by_axis[ax], dtype=np.int32
        )
        rm_rows_list.append(
            Rows(np.arange(n_exp_ax, dtype=np.int32), offsets=starts_ax)
        )
        ring_starts_list.append(np.ascontiguousarray(starts_ax[:-1], dtype=np.int32))
        az_re = np.zeros((n_exp_ax, 2 * n_m), dtype=np.float64)
        az_im = np.zeros((n_exp_ax, 2 * n_m), dtype=np.float64)
        c_re = np.zeros((n_exp_ax, n_m), dtype=np.float64)
        c_im = np.zeros((n_exp_ax, n_m), dtype=np.float64)
        s_re = np.zeros((n_exp_ax, n_m), dtype=np.float64)
        s_im = np.zeros((n_exp_ax, n_m), dtype=np.float64)
        if d < 3:
            az_re[:, 0] = 1.0
            if n_m > 2:
                az_re[:, 2] = 1.0
            if n_m > 1:
                az_im[:, 1] = 1.0
            rw = np.asarray(rule.rad_weights, dtype=np.float64)
            c_re[:, 0] = rw
            if n_m > 1:
                c_im[:, 1] = rw
        else:
            c1 = np.asarray(rule.cos_phi_by_axis[ax], dtype=np.float64)
            s1 = np.asarray(rule.sin_phi_by_axis[ax], dtype=np.float64)
            phi = np.arctan2(s1, c1)
            ang = phi[:, None] * m_arr[None, :].astype(np.float64)
            cm = np.cos(ang)
            sm = np.sin(ang)
            az_re[:, :n_m] = np.where(even_mask[None, :], cm, 0.0)
            az_re[:, n_m:] = np.where(even_mask[None, :], sm, 0.0)
            az_im[:, :n_m] = np.where(odd_mask[None, :], cm, 0.0)
            az_im[:, n_m:] = np.where(odd_mask[None, :], sm, 0.0)
            rom_ax = np.asarray(rule.ring_of_mode_by_axis[ax], dtype=np.int64)
            h_ax = np.asarray(rule.ring_counts_by_axis[ax], dtype=np.float64)
            rw = np.asarray(rule.rad_weights, dtype=np.float64)
            w_sc = (rw[rom_ax] / h_ax[rom_ax])[:, None]
            c_re = np.where(even_mask[None, :], w_sc * cm, 0.0)
            c_im = np.where(odd_mask[None, :], w_sc * cm, 0.0)
            s_re = np.where(even_mask[None, :], w_sc * sm, 0.0)
            s_im = np.where(odd_mask[None, :], w_sc * sm, 0.0)
        t2e_re_list.append(np.ascontiguousarray(az_re, dtype=dt))
        t2e_im_list.append(np.ascontiguousarray(az_im, dtype=dt))
        e2t_cre_list.append(np.ascontiguousarray(c_re, dtype=dt))
        e2t_cim_list.append(np.ascontiguousarray(c_im, dtype=dt))
        e2t_sre_list.append(np.ascontiguousarray(s_re, dtype=dt))
        e2t_sim_list.append(np.ascontiguousarray(s_im, dtype=dt))
        az_t2e_ev_list.append(
            np.ascontiguousarray(az_re[:, even_ch_idx].T, dtype=dt)
        )
        az_t2e_od_list.append(
            np.ascontiguousarray(az_im[:, odd_ch_idx].T, dtype=dt)
        )
        az_e2t_c_ev_list.append(
            np.ascontiguousarray(c_re[:, even_m_idx].T, dtype=dt)
        )
        az_e2t_s_ev_list.append(
            np.ascontiguousarray(s_re[:, even_m_idx].T, dtype=dt)
        )
        az_e2t_c_od_list.append(
            np.ascontiguousarray(c_im[:, odd_m_idx].T, dtype=dt)
        )
        az_e2t_s_od_list.append(
            np.ascontiguousarray(s_im[:, odd_m_idx].T, dtype=dt)
        )

    lam_pows_h = _h_arr(queue, mdev.lam_pows_dev)
    s_rho_h = _h_arr(queue, mdev.s_rho_dev)
    ch_bits_h = _h_arr(queue, mdev.ch_bits_lsb_dev)
    m_bits_h = _h_arr(queue, mdev.m_bits_lsb_dev)
    r_valid_m_h = _h_arr(queue, mdev.r_valid_m_dev)

    lam_pows_64 = np.asarray(lam_pows_h, dtype=np.float64)
    s_rho_64 = np.asarray(s_rho_h, dtype=np.float64)
    n_lam = int(lam_pows_64.shape[1])
    n_rad = int(r_valid_m_h.shape[0])
    lam2_h = np.ascontiguousarray(lam_pows_h[1], dtype=dt)

    t2e_lm_64 = np.ones((n_lam, 2 * n_m), dtype=np.float64)
    for bit in range(5):
        bmask = ch_bits_h[bit] != 0
        t2e_lm_64[:, bmask] *= lam_pows_64[bit, :, None]
    t2e_lm_h = np.ascontiguousarray(t2e_lm_64, dtype=dt)
    t2e_lm_srho_h = np.ascontiguousarray(t2e_lm_64 * s_rho_64[:, None], dtype=dt)

    lp_64 = np.zeros((n_lam, n_rad, n_m), dtype=np.float64)
    lp_r0 = np.ones((n_lam, n_m), dtype=np.float64)
    for bit in range(5):
        bmask_m = m_bits_h[bit] != 0
        lp_r0[:, bmask_m] *= lam_pows_64[bit, :, None]
    r_valid_64 = np.asarray(r_valid_m_h, dtype=np.float64)
    lp_64[:, 0, :] = lp_r0
    for r_i in range(1, n_rad):
        lp_64[:, r_i, :] = (
            lp_64[:, r_i - 1, :]
            * lam_pows_64[1, :, None]
            * r_valid_64[r_i, None, :]
        )
    # Reverse radial index so e2t_w0[r_rev, j, mi] targets f_loc[..., r_rev, ...]
    e2t_w0_64 = np.transpose(lp_64[:, ::-1, :], (1, 0, 2))
    e2t_w0_h = np.ascontiguousarray(e2t_w0_64, dtype=dt)
    e2t_w1_h = np.ascontiguousarray(e2t_w0_64 * s_rho_64[None, :, None], dtype=dt)

    dec_pow_t = tuple(_h_arr(queue, a) for a in mdev.dec_pow_dev)
    u_re_pow_t = tuple(_h_arr(queue, a) for a in mdev.u_re_pow_dev)
    u_im_pow_t = tuple(_h_arr(queue, a) for a in mdev.u_im_pow_dev)
    v_re_pow_t = tuple(_h_arr(queue, a) for a in mdev.v_re_pow_dev)
    v_im_pow_t = tuple(_h_arr(queue, a) for a in mdev.v_im_pow_dev)
    cid_du_abs_t = tuple(_h_arr(queue, a) for a in mdev.cid_du_abs_dev)
    cid_du_sgn_t = tuple(_h_arr(queue, a) for a in mdev.cid_du_sgn_dev)
    cid_dv_abs_t = tuple(_h_arr(queue, a) for a in mdev.cid_dv_abs_dev)
    cid_dv_sgn_t = tuple(_h_arr(queue, a) for a in mdev.cid_dv_sgn_dev)
    cid_dd3_t = tuple(_h_arr(queue, a) for a in mdev.cid_dd3_dev)

    cone_phi_re_list: list[np.ndarray] = []
    cone_phi_im_list: list[np.ndarray] = []
    for cone_id in range(2 * d):
        ax_c = cone_id // 2
        pr_c, pi_c = _precompute_e2e_phi(
            dec_pow_t[ax_c],
            u_re_pow_t[ax_c],
            u_im_pow_t[ax_c],
            v_re_pow_t[ax_c],
            v_im_pow_t[ax_c],
            cid_du_abs_t[cone_id],
            cid_du_sgn_t[cone_id],
            cid_dv_abs_t[cone_id],
            cid_dv_sgn_t[cone_id],
            cid_dd3_t[cone_id],
            dt,
        )
        cone_phi_re_list.append(pr_c)
        cone_phi_im_list.append(pi_c)

    host = _MonomialOpsHost(
        ops=mdev.ops,
        work_dtype=mdev.work_dtype,
        c2f_val=_h_arr(queue, mdev.c2f_val_dev),
        c2f_col=_h_arr(queue, mdev.c2f_col_dev),
        f2c_val=_h_arr(queue, mdev.f2c_val_dev),
        f2c_col=_h_arr(queue, mdev.f2c_col_dev),
        lam_pows=lam_pows_h,
        s_rho=s_rho_h,
        ch_bits_lsb=ch_bits_h,
        m_bits_lsb=m_bits_h,
        r_valid_m=r_valid_m_h,
        even_m_rev=_h_arr(queue, mdev.even_m_rev_dev),
        odd_m_rev=_h_arr(queue, mdev.odd_m_rev_dev),
        zero_m=_h_arr(queue, mdev.zero_m_dev),
        zero_mode=_h_arr(queue, mdev.zero_mode_dev),
        ring_of_mode=tuple(_h_arr(queue, a) for a in mdev.ring_of_mode_dev),
        ring_mode_rev_idx=tuple(
            _h_arr(queue, a) for a in mdev.ring_mode_rev_idx_dev
        ),
        ring_valid=tuple(_h_arr(queue, a) for a in mdev.ring_valid_dev),
        jm_ring=_h_arr(queue, mdev.jm_ring_dev),
        jm_is_odd=_h_arr(queue, mdev.jm_is_odd_dev),
        e2t_reinsch_coeff=tuple(
            _h_arr(queue, a) for a in mdev.e2t_reinsch_coeff_dev
        ),
        e2t_reinsch_sgn=tuple(_h_arr(queue, a) for a in mdev.e2t_reinsch_sgn_dev),
        e2t_cos_out_scale=tuple(
            _h_arr(queue, a) for a in mdev.e2t_cos_out_scale_dev
        ),
        e2t_sin_out_scale=tuple(
            _h_arr(queue, a) for a in mdev.e2t_sin_out_scale_dev
        ),
        cos_phi=tuple(_h_arr(queue, a) for a in mdev.cos_phi_dev),
        sin_phi=tuple(_h_arr(queue, a) for a in mdev.sin_phi_dev),
        c2_mode=tuple(_h_arr(queue, a) for a in mdev.c2_mode_dev),
        s2_mode=tuple(_h_arr(queue, a) for a in mdev.s2_mode_dev),
        sgn2_mode=tuple(_h_arr(queue, a) for a in mdev.sgn2_mode_dev),
        coef2_mode=tuple(_h_arr(queue, a) for a in mdev.coef2_mode_dev),
        f_dd_pow=tuple(_h_arr(queue, a) for a in mdev.f_dd_pow_dev),
        dec_pow=dec_pow_t,
        u_re_pow=u_re_pow_t,
        u_im_pow=u_im_pow_t,
        v_re_pow=v_re_pow_t,
        v_im_pow=v_im_pow_t,
        cid_du_abs=cid_du_abs_t,
        cid_du_sgn=cid_du_sgn_t,
        cid_dv_abs=cid_dv_abs_t,
        cid_dv_sgn=cid_dv_sgn_t,
        cid_dd3=cid_dd3_t,
        swap_z2y_val=_h_arr(queue, mdev.swap_z2y_val_dev),
        swap_z2y_col=_h_arr(queue, mdev.swap_z2y_col_dev),
        swap_z2x_val=_h_arr(queue, mdev.swap_z2x_val_dev),
        swap_z2x_col=_h_arr(queue, mdev.swap_z2x_col_dev),
        swap_y2z_t_val=_h_arr(queue, mdev.swap_y2z_t_val_dev),
        swap_y2z_t_col=_h_arr(queue, mdev.swap_y2z_t_col_dev),
        swap_x2z_t_val=_h_arr(queue, mdev.swap_x2z_t_val_dev),
        swap_x2z_t_col=_h_arr(queue, mdev.swap_x2z_t_col_dev),
        ring_mode_rows=tuple(rm_rows_list),
        az_t2e_re_t=tuple(t2e_re_list),
        az_t2e_im_t=tuple(t2e_im_list),
        az_e2t_cos_re=tuple(e2t_cre_list),
        az_e2t_cos_im=tuple(e2t_cim_list),
        az_e2t_sin_re=tuple(e2t_sre_list),
        az_e2t_sin_im=tuple(e2t_sim_list),
        lam2=lam2_h,
        t2e_lm=t2e_lm_h,
        t2e_lm_srho=t2e_lm_srho_h,
        e2t_w0=e2t_w0_h,
        e2t_w1=e2t_w1_h,
        ring_starts=tuple(ring_starts_list),
        even_ch_idx=even_ch_idx,
        odd_ch_idx=odd_ch_idx,
        even_m_idx=even_m_idx,
        odd_m_idx=odd_m_idx,
        az_t2e_ev=tuple(az_t2e_ev_list),
        az_t2e_od=tuple(az_t2e_od_list),
        az_t2e_ev_t=tuple(np.ascontiguousarray(a.T) for a in az_t2e_ev_list),
        az_t2e_od_t=tuple(np.ascontiguousarray(a.T) for a in az_t2e_od_list),
        az_e2t_c_ev=tuple(az_e2t_c_ev_list),
        az_e2t_s_ev=tuple(az_e2t_s_ev_list),
        az_e2t_c_od=tuple(az_e2t_c_od_list),
        az_e2t_s_od=tuple(az_e2t_s_od_list),
        az_e2t_c_ev_t=tuple(np.ascontiguousarray(a.T) for a in az_e2t_c_ev_list),
        az_e2t_s_ev_t=tuple(np.ascontiguousarray(a.T) for a in az_e2t_s_ev_list),
        az_e2t_c_od_t=tuple(np.ascontiguousarray(a.T) for a in az_e2t_c_od_list),
        az_e2t_s_od_t=tuple(np.ascontiguousarray(a.T) for a in az_e2t_s_od_list),
        cone_phi_re=tuple(cone_phi_re_list),
        cone_phi_im=tuple(cone_phi_im_list),
    )
    with contextlib.suppress(Exception):
        object.__setattr__(mdev, "_native_c_host", host)
    return host


def _mirror_svd_ops(queue: Any, sdev: Any) -> _SVDOpsHost:
    cached = getattr(sdev, "_native_c_host", None)
    if cached is not None:
        return cached
    dt = np.dtype(sdev.work_dtype)
    pairs: list[_SVDConePairHost] = []
    for cp in sdev.cone_pair_dev:
        usx = _h_arr(queue, cp.u_sx_dev)
        usy = _h_arr(queue, cp.u_sy_dev)
        vsx = _h_arr(queue, cp.v_sx_dev)
        vsy = _h_arr(queue, cp.v_sy_dev)
        ones = np.ones_like(usx)
        u_lut = np.ascontiguousarray(
            np.stack([ones, usx, usy, usx * usy], axis=0), dtype=dt
        )
        v_lut = np.ascontiguousarray(
            np.stack([ones, vsx, vsy, vsx * vsy], axis=0), dtype=dt
        )
        pairs.append(
            _SVDConePairHost(
                rank=int(cp.rank),
                v_h_pos_re=_h_arr(queue, cp.v_h_pos_re),
                v_h_pos_im=(
                    _h_arr(queue, cp.v_h_pos_im)
                    if cp.v_h_pos_im is not None
                    else None
                ),
                v_h_neg_re=_h_arr(queue, cp.v_h_neg_re),
                v_h_neg_im=(
                    _h_arr(queue, cp.v_h_neg_im)
                    if cp.v_h_neg_im is not None
                    else None
                ),
                u_t_pos_re=_h_arr(queue, cp.u_t_pos_re),
                u_t_pos_im=(
                    _h_arr(queue, cp.u_t_pos_im)
                    if cp.u_t_pos_im is not None
                    else None
                ),
                u_t_neg_re=_h_arr(queue, cp.u_t_neg_re),
                u_t_neg_im=(
                    _h_arr(queue, cp.u_t_neg_im)
                    if cp.u_t_neg_im is not None
                    else None
                ),
                c_quad_t_re=_h_arr(queue, cp.c_quad_t_re),
                c_quad_t_im=(
                    _h_arr(queue, cp.c_quad_t_im)
                    if cp.c_quad_t_im is not None
                    else None
                ),
                u_sgn_lut=u_lut,
                v_sgn_lut=v_lut,
            )
        )
    cid_fxy = tuple(
        np.ascontiguousarray(
            (_h_arr(queue, fx) != 0).astype(np.int32)
            | ((_h_arr(queue, fy) != 0).astype(np.int32) << 1),
            dtype=np.int32,
        )
        for fx, fy in zip(sdev.cid_fx_dev, sdev.cid_fy_dev, strict=True)
    )
    host = _SVDOpsHost(
        ops=sdev.ops,
        work_dtype=dt,
        extent_scale=float(sdev.extent_scale),
        cone_pair=tuple(pairs),
        cid_qid=tuple(_h_arr(queue, a) for a in sdev.cid_qid_dev),
        cid_fxy=cid_fxy,
        swap_z2y_val=_h_arr(queue, sdev.swap_z2y_val_dev),
        swap_z2y_col=_h_arr(queue, sdev.swap_z2y_col_dev),
        swap_z2x_val=_h_arr(queue, sdev.swap_z2x_val_dev),
        swap_z2x_col=_h_arr(queue, sdev.swap_z2x_col_dev),
        swap_y2z_t_val=_h_arr(queue, sdev.swap_y2z_t_val_dev),
        swap_y2z_t_col=_h_arr(queue, sdev.swap_y2z_t_col_dev),
        swap_x2z_t_val=_h_arr(queue, sdev.swap_x2z_t_val_dev),
        swap_x2z_t_col=_h_arr(queue, sdev.swap_x2z_t_col_dev),
    )
    with contextlib.suppress(Exception):
        object.__setattr__(sdev, "_native_c_host", host)
    return host


def _mirror_merge_z(
    queue: Any, mz: Any, mh: _MonomialOpsHost | None
) -> _MergeShiftZHost | None:
    if mz is None:
        return None
    assert mh is not None
    sbox_r = _h_rows(queue, mz.slab_sbox_rows)
    cid_r = _h_rows(queue, mz.slab_cid_rows)
    assert sbox_r is not None and cid_r is not None
    du_abs = _h_arr(queue, mz.slab_du_abs_dev)
    du_sgn = _h_arr(queue, mz.slab_du_sgn_dev)
    dv_abs = _h_arr(queue, mz.slab_dv_abs_dev)
    dv_sgn = _h_arr(queue, mz.slab_dv_sgn_dev)
    dd3 = _h_arr(queue, mz.slab_dd3_dev)
    phi_re, phi_im = _precompute_e2e_phi(
        mh.dec_pow[0],
        mh.u_re_pow[0],
        mh.u_im_pow[0],
        mh.v_re_pow[0],
        mh.v_im_pow[0],
        du_abs,
        du_sgn,
        dv_abs,
        dv_sgn,
        dd3,
        np.dtype(mh.work_dtype),
    )
    return _MergeShiftZHost(
        n_src_slabs=int(mz.n_src_slabs),
        n_tgt_slabs=int(mz.n_tgt_slabs),
        src_children=_h_arr(queue, mz.src_children_dev),
        src_valid=_h_arr(queue, mz.src_valid_dev),
        merge_re=_h_arr(queue, mz.merge_re_dev),
        merge_im=_h_arr(queue, mz.merge_im_dev),
        slab_sbox_rows=sbox_r,
        slab_cid_rows=cid_r,
        slab_du_abs=du_abs,
        slab_du_sgn=du_sgn,
        slab_dv_abs=dv_abs,
        slab_dv_sgn=dv_sgn,
        slab_dd3=dd3,
        slab_phi_re=phi_re,
        slab_phi_im=phi_im,
        tgt_slab0=_h_arr(queue, mz.tgt_slab0_dev),
        tgt_slab1=_h_arr(queue, mz.tgt_slab1_dev),
        tgt_has1=_h_arr(queue, mz.tgt_has1_dev),
        tgt_use_decay0=_h_arr(queue, mz.tgt_use_decay0_dev),
        tgt_xy_id=_h_arr(queue, mz.tgt_xy_id_dev),
        decay_one=_h_arr(queue, mz.decay_one_dev),
        split_xy_re=_h_arr(queue, mz.split_xy_re_dev),
        split_xy_im=_h_arr(queue, mz.split_xy_im_dev),
    )


def _mirror_merge_y(
    queue: Any, my: Any, mh: _MonomialOpsHost | None
) -> _MergeShiftYHost | None:
    if my is None:
        return None
    assert mh is not None
    sbox_r = _h_rows(queue, my.slab_sbox_rows)
    cid_r = _h_rows(queue, my.slab_cid_rows)
    assert sbox_r is not None and cid_r is not None
    du_abs = _h_arr(queue, my.slab_du_abs_dev)
    du_sgn = _h_arr(queue, my.slab_du_sgn_dev)
    dv_abs = _h_arr(queue, my.slab_dv_abs_dev)
    dv_sgn = _h_arr(queue, my.slab_dv_sgn_dev)
    dd3 = _h_arr(queue, my.slab_dd3_dev)
    phi_re, phi_im = _precompute_e2e_phi(
        mh.dec_pow[1],
        mh.u_re_pow[1],
        mh.u_im_pow[1],
        mh.v_re_pow[1],
        mh.v_im_pow[1],
        du_abs,
        du_sgn,
        dv_abs,
        dv_sgn,
        dd3,
        np.dtype(mh.work_dtype),
    )
    return _MergeShiftYHost(
        n_src_slabs=int(my.n_src_slabs),
        n_tgt_slabs=int(my.n_tgt_slabs),
        src_children=_h_arr(queue, my.src_children_dev),
        src_valid=_h_arr(queue, my.src_valid_dev),
        merge_re=_h_arr(queue, my.merge_re_dev),
        merge_im=_h_arr(queue, my.merge_im_dev),
        slab_sbox_rows=sbox_r,
        slab_cid_rows=cid_r,
        slab_du_abs=du_abs,
        slab_du_sgn=du_sgn,
        slab_dv_abs=dv_abs,
        slab_dv_sgn=dv_sgn,
        slab_dd3=dd3,
        slab_phi_re=phi_re,
        slab_phi_im=phi_im,
        tgt_slab=_h_arr(queue, my.tgt_slab_dev),
        tgt_x_id=_h_arr(queue, my.tgt_x_id_dev),
        split_x_re=_h_arr(queue, my.split_x_re_dev),
        split_x_im=_h_arr(queue, my.split_x_im_dev),
    )


def _mirror_level_m2l_plan(queue: Any, plan_lv: Any) -> _LevelM2LHost:
    cached = getattr(plan_lv, "_native_c_host", None)
    if cached is not None:
        return cached
    mh = (
        _mirror_monomial_ops(queue, plan_lv.monomial_ops)
        if plan_lv.monomial_ops is not None
        else None
    )
    host = _LevelM2LHost(
        level=int(plan_lv.level),
        n_src_lev=int(plan_lv.n_src_lev),
        n_tgt_lev=int(plan_lv.n_tgt_lev),
        has_work=bool(plan_lv.has_work),
        monomial_ops=mh,
        svd_ops=(
            _mirror_svd_ops(queue, plan_lv.svd_ops)
            if plan_lv.svd_ops is not None
            else None
        ),
        direct_cones=tuple(
            _DirectConeHost(
                n_pairs=int(c.n_pairs),
                pair_sbox_rows=_h_rows(queue, c.pair_sbox_rows),
                pair_cid_rows=_h_rows(queue, c.pair_cid_rows),
            )
            for c in plan_lv.direct_cones
        ),
        all_cousins_sbox_rows=_h_rows(queue, plan_lv.all_cousins_sbox_rows),
        merge_z=(
            _mirror_merge_z(queue, plan_lv.merge_z[0], mh),
            _mirror_merge_z(queue, plan_lv.merge_z[1], mh),
        ),
        merge_y=(
            _mirror_merge_y(queue, plan_lv.merge_y[0], mh),
            _mirror_merge_y(queue, plan_lv.merge_y[1], mh),
        ),
    )
    with contextlib.suppress(Exception):
        object.__setattr__(plan_lv, "_native_c_host", host)
    return host


def _mirror_hierarchy_plan(queue: Any, hplan: Any) -> _HierarchyHost:
    cached = getattr(hplan, "_native_c_host", None)
    if cached is not None:
        return cached
    host = _HierarchyHost(
        parent_level=int(hplan.parent_level),
        child_level=int(hplan.child_level),
        n_parents=int(hplan.n_parents),
        n_active_children=int(hplan.n_active_children),
        child_ids=_h_arr(queue, hplan.child_ids_dev),
        child_valid=_h_arr(queue, hplan.child_valid_dev),
        parent_local_ids=_h_arr(queue, hplan.parent_local_ids_dev),
        active_child_parent=_h_arr(queue, hplan.active_child_parent_dev),
        active_child_oct=_h_arr(queue, hplan.active_child_oct_dev),
        active_child_dst=_h_arr(queue, hplan.active_child_dst_dev),
        t_m2m=_h_arr(queue, hplan.t_m2m_dev),
        t_l2l_val=_h_arr(queue, hplan.t_l2l_val_dev),
        t_l2l_row=_h_arr(queue, hplan.t_l2l_row_dev),
    )
    with contextlib.suppress(Exception):
        object.__setattr__(hplan, "_native_c_host", host)
    return host


def _mirror_list34_level_plan(queue: Any, plan_lv: Any) -> _List34LevelHost:
    cached = getattr(plan_lv, "_native_c_host", None)
    if cached is not None:
        return cached
    ps = _h_rows(queue, plan_lv.pair_sbox_rows)
    pc = _h_rows(queue, plan_lv.pair_case_rows)
    psc = _h_rows(queue, plan_lv.pair_scale_rows)
    assert ps is not None and pc is not None and psc is not None
    host = _List34LevelHost(
        n_tgt_boxes=int(plan_lv.n_tgt_boxes),
        n_pairs=int(plan_lv.n_pairs),
        case_mats_t_re=_h_arr(queue, plan_lv.case_mats_t_re_dev),
        case_mats_t_im=(
            _h_arr(queue, plan_lv.case_mats_t_im_dev)
            if plan_lv.case_mats_t_im_dev is not None
            else None
        ),
        pair_sbox_rows=ps,
        pair_case_rows=pc,
        pair_scale_rows=psc,
        dst_idx=_h_arr(queue, plan_lv.dst_idx_dev),
        box_gidx=(
            _h_arr(queue, plan_lv.box_gidx_dev)
            if plan_lv.box_gidx_dev is not None
            else None
        ),
    )
    with contextlib.suppress(Exception):
        object.__setattr__(plan_lv, "_native_c_host", host)
    return host


def _mirror_list4_plan(queue: Any, plan_l4: Any) -> _List4Host:
    cached = getattr(plan_l4, "_native_c_host", None)
    if cached is not None:
        return cached
    host = _List4Host(
        n_src_boxes=int(plan_l4.n_src_boxes),
        n_cases=int(plan_l4.n_cases),
        src_gidx=_h_arr(queue, plan_l4.src_gidx_dev),
        level_plans=tuple(
            (int(lev), _mirror_list34_level_plan(queue, plv))
            for lev, plv in plan_l4.level_plans
        ),
    )
    with contextlib.suppress(Exception):
        object.__setattr__(plan_l4, "_native_c_host", host)
    return host


# ---------------------------------------------------------------------------
# 4. Native-C Stage Executors for TaylorM2LFarFieldEngine
# ---------------------------------------------------------------------------


def _run_t2e_azimuthal_native_c(
    dt_str: str,
    mh: _MonomialOpsHost,
    ax: int,
    c_flat: np.ndarray,
    w_re: np.ndarray,
    w_im: np.ndarray,
) -> None:
    """Dispatch box-tiled AVX-512 azimuthal T2E with exact remainder tail."""
    n_b = int(c_flat.shape[0])
    n_lam = int(c_flat.shape[1])
    n_ch_p = int(c_flat.shape[2])
    n_exp_ax = int(w_re.shape[1])
    tile_b = 8
    can_tile = (
        n_b >= tile_b
        and int(mh.even_ch_idx.size) <= 64
        and int(mh.odd_ch_idx.size) <= 64
    )
    if can_tile:
        n_g = n_b // tile_b
        n_main = n_g * tile_b
        _t2e_azimuthal_tiled_knl(dt_str, tile_b)(
            c_flat=c_flat[:n_main].reshape(n_g, tile_b, n_lam, n_ch_p),
            ring_mode_idx=mh.ring_mode_rows[ax],
            even_ch_idx=mh.even_ch_idx,
            odd_ch_idx=mh.odd_ch_idx,
            az_ev_t=mh.az_t2e_ev_t[ax],
            az_od_t=mh.az_t2e_od_t[ax],
            w_re=w_re[:n_main].reshape(n_g, tile_b, n_exp_ax),
            w_im=w_im[:n_main].reshape(n_g, tile_b, n_exp_ax),
        )
        if n_main < n_b:
            _t2e_azimuthal_ring_knl(dt_str)(
                c_flat=c_flat[n_main:],
                ring_mode_idx=mh.ring_mode_rows[ax],
                even_ch_idx=mh.even_ch_idx,
                odd_ch_idx=mh.odd_ch_idx,
                az_ev=mh.az_t2e_ev[ax],
                az_od=mh.az_t2e_od[ax],
                w_re=w_re[n_main:],
                w_im=w_im[n_main:],
            )
        return
    _t2e_azimuthal_ring_knl(dt_str)(
        c_flat=c_flat,
        ring_mode_idx=mh.ring_mode_rows[ax],
        even_ch_idx=mh.even_ch_idx,
        odd_ch_idx=mh.odd_ch_idx,
        az_ev=mh.az_t2e_ev[ax],
        az_od=mh.az_t2e_od[ax],
        w_re=w_re,
        w_im=w_im,
    )


def _run_e2t_azimuthal_native_c(
    dt_str: str,
    mh: _MonomialOpsHost,
    ax: int,
    v_re: np.ndarray,
    v_im: np.ndarray,
    d_out: np.ndarray,
) -> None:
    """Dispatch box-tiled AVX-512 adjoint azimuthal E2T with remainder tail."""
    n_b = int(d_out.shape[0])
    n_lam = int(d_out.shape[2])
    n_m = int(d_out.shape[3])
    n_exp_ax = int(v_re.shape[1])
    tile_b = 8
    can_tile = (
        n_b >= tile_b
        and int(mh.even_m_idx.size) <= 32
        and int(mh.odd_m_idx.size) <= 32
    )
    if can_tile:
        n_g = n_b // tile_b
        n_main = n_g * tile_b
        _e2t_azimuthal_tiled_knl(dt_str, tile_b)(
            v_re=v_re[:n_main].reshape(n_g, tile_b, n_exp_ax),
            v_im=v_im[:n_main].reshape(n_g, tile_b, n_exp_ax),
            ring_mode_idx=mh.ring_mode_rows[ax],
            even_m_idx=mh.even_m_idx,
            odd_m_idx=mh.odd_m_idx,
            az_c_ev_t=mh.az_e2t_c_ev_t[ax],
            az_s_ev_t=mh.az_e2t_s_ev_t[ax],
            az_c_od_t=mh.az_e2t_c_od_t[ax],
            az_s_od_t=mh.az_e2t_s_od_t[ax],
            d_out=d_out[:n_main].reshape(n_g, tile_b, 2, n_lam, n_m),
        )
        if n_main < n_b:
            _e2t_azimuthal_ring_knl(dt_str)(
                v_re=v_re[n_main:],
                v_im=v_im[n_main:],
                ring_mode_idx=mh.ring_mode_rows[ax],
                even_m_idx=mh.even_m_idx,
                odd_m_idx=mh.odd_m_idx,
                az_c_ev=mh.az_e2t_c_ev[ax],
                az_s_ev=mh.az_e2t_s_ev[ax],
                az_c_od=mh.az_e2t_c_od[ax],
                az_s_od=mh.az_e2t_s_od[ax],
                d_out=d_out[n_main:],
            )
        return
    _e2t_azimuthal_ring_knl(dt_str)(
        v_re=v_re,
        v_im=v_im,
        ring_mode_idx=mh.ring_mode_rows[ax],
        even_m_idx=mh.even_m_idx,
        odd_m_idx=mh.odd_m_idx,
        az_c_ev=mh.az_e2t_c_ev[ax],
        az_s_ev=mh.az_e2t_s_ev[ax],
        az_c_od=mh.az_e2t_c_od[ax],
        az_s_od=mh.az_e2t_s_od[ax],
        d_out=d_out,
    )


def _run_precomp_e2e_csr_native_c(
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
    """Execute precomputed-shift diagonal E2E (FP64, FP32, FP16) in Native-C."""
    if v_re.size == 0:
        return
    if use_fp16_storage:
        wr_b, wr_s = per_box_rescale_native_c(w_re)
        wi_b, wi_s = per_box_rescale_native_c(w_im)
        _e2e_precomp_fp16_knl()(
            w_re_bits=wr_b,
            w_im_bits=wi_b,
            w_re_scales=wr_s,
            w_im_scales=wi_s,
            phi_re=phi_re,
            phi_im=phi_im,
            pair_sbox=pair_sbox_rows,
            pair_cid=pair_cid_rows,
            v_re=v_re,
            v_im=v_im,
        )
        return
    _e2e_precomp_knl(np.dtype(v_re.dtype).str)(
        w_re=w_re,
        w_im=w_im,
        phi_re=phi_re,
        phi_im=phi_im,
        pair_sbox=pair_sbox_rows,
        pair_cid=pair_cid_rows,
        v_re=v_re,
        v_im=v_im,
    )


def _run_sep_e2e_csr_native_c(
    w_re: np.ndarray,
    w_im: np.ndarray,
    dec_pow: np.ndarray,
    u_re_pow: np.ndarray,
    u_im_pow: np.ndarray,
    v_re_pow: np.ndarray,
    v_im_pow: np.ndarray,
    cid_du_abs: np.ndarray,
    cid_du_sgn: np.ndarray,
    cid_dv_abs: np.ndarray,
    cid_dv_sgn: np.ndarray,
    cid_dd_idx: np.ndarray,
    pair_sbox_rows: Rows,
    pair_cid_rows: Rows,
    v_re: np.ndarray,
    v_im: np.ndarray,
    *,
    use_fp16_storage: bool,
) -> None:
    """Execute separable 1D-factored E2E (FP64, FP32, or FP16-mixed) in Native-C."""
    if v_re.size == 0:
        return
    if use_fp16_storage:
        wr_b, wr_s = per_box_rescale_native_c(w_re)
        wi_b, wi_s = per_box_rescale_native_c(w_im)
        _e2e_sep_fp16_knl()(
            w_re_bits=wr_b,
            w_im_bits=wi_b,
            w_re_scales=wr_s,
            w_im_scales=wi_s,
            dec_pow=dec_pow,
            u_re_pow=u_re_pow,
            u_im_pow=u_im_pow,
            v_re_pow=v_re_pow,
            v_im_pow=v_im_pow,
            cid_du_abs=cid_du_abs,
            cid_du_sgn=cid_du_sgn,
            cid_dv_abs=cid_dv_abs,
            cid_dv_sgn=cid_dv_sgn,
            cid_dd_idx=cid_dd_idx,
            pair_sbox=pair_sbox_rows,
            pair_cid=pair_cid_rows,
            v_re=v_re,
            v_im=v_im,
        )
        return
    _e2e_sep_knl(np.dtype(v_re.dtype).str)(
        w_re=w_re,
        w_im=w_im,
        dec_pow=dec_pow,
        u_re_pow=u_re_pow,
        u_im_pow=u_im_pow,
        v_re_pow=v_re_pow,
        v_im_pow=v_im_pow,
        cid_du_abs=cid_du_abs,
        cid_du_sgn=cid_du_sgn,
        cid_dv_abs=cid_dv_abs,
        cid_dv_sgn=cid_dv_sgn,
        cid_dd_idx=cid_dd_idx,
        pair_sbox=pair_sbox_rows,
        pair_cid=pair_cid_rows,
        v_re=v_re,
        v_im=v_im,
    )


def run_taylor_p2m_native_c(
    src_weights: np.ndarray,
    box_gidx: np.ndarray,
    p2m_mat: np.ndarray,
    dst_idx: np.ndarray,
    mpole: np.ndarray,
) -> None:
    """Run ``taylor_p2m_volume_kernel`` directly on host NumPy buffers."""
    if box_gidx.size == 0 or mpole.size == 0:
        return
    _p2m_knl(np.dtype(mpole.dtype).str)(
        src_weights=src_weights,
        box_gidx=box_gidx,
        p2m_mat=p2m_mat,
        dst_idx=dst_idx,
        mpole=mpole,
    )


def run_taylor_m2m_native_c(
    queue: Any,
    hplan_dev: Any,
    wh_signs: np.ndarray,
    par_xor: np.ndarray,
    mp_child: np.ndarray,
    mp_parent: np.ndarray,
    scratch_pool: HostScratchPool,
) -> None:
    """Run :math:`2^d` orthant Walsh--Hadamard M2M on host NumPy buffers."""
    hplan = _mirror_hierarchy_plan(queue, hplan_dev)
    if hplan.n_parents == 0:
        return
    dt = np.dtype(mp_parent.dtype)
    n_orth = int(wh_signs.shape[0])
    n_modes = int(mp_parent.shape[1])
    wh_buf = scratch_pool.get("wh_buf", (hplan.n_parents, n_orth, n_modes), dt)
    _octant_wh_fwd_knl(dt.str)(
        mpole_child=mp_child,
        child_ids=hplan.child_ids,
        child_valid=hplan.child_valid,
        wh_signs=wh_signs,
        wh_buf=wh_buf,
    )
    _m2m_wh_knl(dt.str, True)(
        wh_buf=wh_buf,
        t_m2m=hplan.t_m2m,
        par_xor=par_xor,
        dst_parent=hplan.parent_local_ids,
        mpole_parent=mp_parent,
    )


def run_taylor_l2l_native_c(
    queue: Any,
    hplan_dev: Any,
    wh_signs: np.ndarray,
    loc_parent: np.ndarray,
    loc_child: np.ndarray,
    scratch_pool: HostScratchPool,
) -> None:
    """Run :math:`2^d` orthant Walsh--Hadamard L2L on host NumPy buffers."""
    hplan = _mirror_hierarchy_plan(queue, hplan_dev)
    if hplan.n_parents == 0 or hplan.n_active_children == 0:
        return
    dt = np.dtype(loc_child.dtype)
    n_orth = int(wh_signs.shape[0])
    n_modes = int(loc_child.shape[1])
    wh_loc = scratch_pool.get("wh_loc", (hplan.n_parents, n_orth, n_modes), dt)
    _l2l_wh_knl(dt.str)(
        loc_parent=loc_parent,
        src_parent=hplan.parent_local_ids,
        t_l2l_val=hplan.t_l2l_val,
        t_l2l_row=hplan.t_l2l_row,
        wh_loc=wh_loc,
    )
    _octant_wh_bwd_knl(dt.str)(
        wh_loc=wh_loc,
        wh_signs=wh_signs,
        child_parent_idx=hplan.active_child_parent,
        child_oct=hplan.active_child_oct,
        child_dst=hplan.active_child_dst,
        loc_child=loc_child,
    )


def run_taylor_l2p_native_c(
    loc: np.ndarray,
    src_idx: np.ndarray,
    l2p_mat: np.ndarray,
    box_gidx: np.ndarray,
    pot: np.ndarray,
    *,
    accumulate: bool = False,
) -> None:
    """Run ``taylor_l2p_volume_kernel`` directly on host NumPy buffers."""
    if src_idx.size == 0 or pot.size == 0:
        return
    _l2p_knl(np.dtype(pot.dtype).str, bool(accumulate))(
        loc=loc,
        src_idx=src_idx,
        l2p_mat=l2p_mat,
        box_gidx=box_gidx,
        pot=pot,
    )


def run_taylor_level_monomial_exp_m2l_native_c(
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
    """Execute ``monomial_exp`` :math:`2d`-cone M2L on host NumPy arrays."""
    plan_lv = _mirror_level_m2l_plan(queue, plan_lv_dev)
    if not plan_lv.has_work or plan_lv.n_src_lev == 0:
        return
    assert plan_lv.monomial_ops is not None
    mh = plan_lv.monomial_ops
    ops = mh.ops
    dt = np.dtype(mh.work_dtype)
    dt_str = dt.str
    n_b = plan_lv.n_src_lev
    n_gamma = ops.n_gamma
    n_m = ops.n_m
    n_ch_p = 2 * n_m
    n_rad = ops.n_rad_slots
    n_lam = ops.rule.n_lam
    n_f = n_gamma * n_rad * n_ch_p
    is_bih = n_gamma == 4
    one = 1.0
    lifting_ops = (
        plan_lv_dev.monomial_ops.lifting_ops
        if plan_lv_dev.monomial_ops is not None
        else None
    )
    g_scale = float(
        lifting_ops.global_scale
        if lifting_ops is not None
        else ops.global_scale
    )

    sparse_ow = _sparse_apply_knl(dt_str, False)
    sparse_acc = _sparse_apply_knl(dt_str, True)
    t2e_rad = (
        _t2e_radial_knl(dt_str, True)
        if is_bih
        else _t2e_radial_fast_knl(dt_str)
    )
    e2t_rad = (
        _e2t_radial_knl(dt_str, True)
        if is_bih
        else _e2t_radial_fast_knl(dt_str)
    )

    rot_tmp = scratch_pool.get("rot_tmp", (n_b, n_modes), dt)
    loc_rot = scratch_pool.get("loc_rot", (n_b, n_modes), dt)
    f_buf = scratch_pool.get("f_buf", (n_b, n_f), dt)
    f_loc = scratch_pool.get("f_loc", (n_b, n_f), dt)
    f_buf_4d = f_buf.reshape((n_b, n_gamma, n_rad, n_ch_p))
    f_loc_5d = f_loc.reshape((n_b, n_gamma, n_rad, 2, n_m))

    c_pos0 = scratch_pool.get("c_pos0", (n_b, n_lam, n_ch_p), dt)
    c_neg0 = scratch_pool.get("c_neg0", (n_b, n_lam, n_ch_p), dt)
    if is_bih:
        c_pos1 = scratch_pool.get("c_pos1", (n_b, n_lam, n_ch_p), dt)
        c_neg1 = scratch_pool.get("c_neg1", (n_b, n_lam, n_ch_p), dt)
    else:
        c_pos1 = c_neg1 = None

    for ax in range(dim):
        cone_pos = 2 * ax
        cone_neg = 2 * ax + 1
        has_pos = plan_lv.direct_cones[cone_pos].n_pairs > 0
        has_neg = plan_lv.direct_cones[cone_neg].n_pairs > 0
        if not has_pos and not has_neg:
            continue

        if ax == 0:
            mp_frame = mp_lev
        else:
            sw_v = mh.swap_z2y_val if ax == 1 else mh.swap_z2x_val
            sw_c = mh.swap_z2y_col if ax == 1 else mh.swap_z2x_col
            sparse_ow(inp=mp_lev, w_val=sw_v, w_col=sw_c, scale=one, out=rot_tmp)
            mp_frame = rot_tmp

        sparse_ow(
            inp=mp_frame, w_val=mh.c2f_val, w_col=mh.c2f_col, scale=one, out=f_buf
        )

        if not is_bih:
            t2e_rad(
                f_buf=f_buf_4d,
                lam2=mh.lam2,
                t2e_lm=mh.t2e_lm,
                t2e_lm_srho=mh.t2e_lm_srho,
                c_pos=c_pos0,
                c_neg=c_neg0,
            )
        else:
            assert c_pos1 is not None and c_neg1 is not None
            t2e_rad(
                f_buf=f_buf_4d,
                lam_pows=mh.lam_pows,
                s_rho=mh.s_rho,
                ch_bits_lsb=mh.ch_bits_lsb,
                c_pos0=c_pos0,
                c_neg0=c_neg0,
                c_pos1=c_pos1,
                c_neg1=c_neg1,
            )

        n_exp_ax = ops.rule.mode_counts_by_axis[ax]
        w0_re = scratch_pool.get("w0_re", (n_b, n_exp_ax), dt)
        w0_im = scratch_pool.get("w0_im", (n_b, n_exp_ax), dt)
        v0_re = scratch_pool.get("v0_re", (n_b, n_exp_ax), dt)
        v0_im = scratch_pool.get("v0_im", (n_b, n_exp_ax), dt)
        if is_bih:
            w1_re = scratch_pool.get("w1_re", (n_b, n_exp_ax), dt)
            w1_im = scratch_pool.get("w1_im", (n_b, n_exp_ax), dt)
            v1_re = scratch_pool.get("v1_re", (n_b, n_exp_ax), dt)
            v1_im = scratch_pool.get("v1_im", (n_b, n_exp_ax), dt)
        else:
            w1_re = w1_im = v1_re = v1_im = None

        d_pos0 = scratch_pool.get("d_pos0", (n_b, 2, n_lam, n_m), dt)
        d_neg0 = scratch_pool.get("d_neg0", (n_b, 2, n_lam, n_m), dt)
        if is_bih:
            d_pos1: np.ndarray | None = scratch_pool.get(
                "d_pos1", (n_b, 2, n_lam, n_m), dt
            )
            d_neg1: np.ndarray | None = scratch_pool.get(
                "d_neg1", (n_b, 2, n_lam, n_m), dt
            )
        else:
            d_pos1 = d_neg1 = None

        for cone_id, cr0, cr1, dr0, dr1, is_active in (
            (cone_pos, c_pos0, c_pos1, d_pos0, d_pos1, has_pos),
            (cone_neg, c_neg0, c_neg1, d_neg0, d_neg1, has_neg),
        ):
            if not is_active:
                zero_array_native_c(dr0)
                if is_bih and dr1 is not None:
                    zero_array_native_c(dr1)
                continue

            _run_t2e_azimuthal_native_c(dt_str, mh, ax, cr0, w0_re, w0_im)
            if is_bih:
                assert cr1 is not None and w1_re is not None and w1_im is not None
                _run_t2e_azimuthal_native_c(dt_str, mh, ax, cr1, w1_re, w1_im)

            if is_bih:
                assert (
                    w1_re is not None
                    and w1_im is not None
                    and v1_re is not None
                    and v1_im is not None
                )
                csr_c = plan_lv.direct_cones[cone_id]
                assert (
                    csr_c.pair_sbox_rows is not None
                    and csr_c.pair_cid_rows is not None
                )
                _e2e_bih_precomp_knl(dt_str)(
                    w0_re=w0_re,
                    w0_im=w0_im,
                    w1_re=w1_re,
                    w1_im=w1_im,
                    f_dd_pow=mh.f_dd_pow[ax],
                    phi_re=mh.cone_phi_re[cone_id],
                    phi_im=mh.cone_phi_im[cone_id],
                    cid_dd_idx=mh.cid_dd3[cone_id],
                    pair_sbox=csr_c.pair_sbox_rows,
                    pair_cid=csr_c.pair_cid_rows,
                    v0_re=v0_re,
                    v0_im=v0_im,
                    v1_re=v1_re,
                    v1_im=v1_im,
                )
            else:
                ms_z = plan_lv.merge_z[cone_id] if cone_id < 2 else None
                ms_y = plan_lv.merge_y[cone_id - 2] if 2 <= cone_id < 4 else None
                if ms_z is not None:
                    u_re = scratch_pool.get(
                        "ms_u_re", (ms_z.n_src_slabs, n_exp_ax), dt
                    )
                    u_im = scratch_pool.get(
                        "ms_u_im", (ms_z.n_src_slabs, n_exp_ax), dt
                    )
                    q_re = scratch_pool.get(
                        "ms_q_re", (ms_z.n_tgt_slabs, n_exp_ax), dt
                    )
                    q_im = scratch_pool.get(
                        "ms_q_im", (ms_z.n_tgt_slabs, n_exp_ax), dt
                    )
                    _e2e_merge_knl(dt_str)(
                        w_re=w0_re,
                        w_im=w0_im,
                        slab_children=ms_z.src_children,
                        slab_valid=ms_z.src_valid,
                        sh_re=ms_z.merge_re,
                        sh_im=ms_z.merge_im,
                        u_re=u_re,
                        u_im=u_im,
                    )
                    _run_precomp_e2e_csr_native_c(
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
                    _e2e_split_z_knl(dt_str)(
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
                        "ms_u_re", (ms_y.n_src_slabs, n_exp_ax), dt
                    )
                    u_im = scratch_pool.get(
                        "ms_u_im", (ms_y.n_src_slabs, n_exp_ax), dt
                    )
                    q_re = scratch_pool.get(
                        "ms_q_re", (ms_y.n_tgt_slabs, n_exp_ax), dt
                    )
                    q_im = scratch_pool.get(
                        "ms_q_im", (ms_y.n_tgt_slabs, n_exp_ax), dt
                    )
                    _e2e_merge_knl(dt_str)(
                        w_re=w0_re,
                        w_im=w0_im,
                        slab_children=ms_y.src_children,
                        slab_valid=ms_y.src_valid,
                        sh_re=ms_y.merge_re,
                        sh_im=ms_y.merge_im,
                        u_re=u_re,
                        u_im=u_im,
                    )
                    _run_precomp_e2e_csr_native_c(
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
                    _e2e_split_y_knl(dt_str)(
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
                    _run_precomp_e2e_csr_native_c(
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

            if lifting_ops is not None:
                from volumential.fmm.taylor_m2l._lifting import (
                    apply_cone_lifting_native_c,
                )

                apply_cone_lifting_native_c(
                    lifting_ops,
                    cone_id,
                    dt_str,
                    v0_re,
                    v0_im,
                    w0_re,
                    w0_im,
                    v1_re=v1_re,
                    v1_im=v1_im,
                    out1_re=w1_re,
                    out1_im=w1_im,
                )
                e2t_v0_re, e2t_v0_im = w0_re, w0_im
                e2t_v1_re, e2t_v1_im = w1_re, w1_im
            else:
                e2t_v0_re, e2t_v0_im = v0_re, v0_im
                e2t_v1_re, e2t_v1_im = v1_re, v1_im

            _run_e2t_azimuthal_native_c(
                dt_str, mh, ax, e2t_v0_re, e2t_v0_im, dr0
            )
            if is_bih:
                assert (
                    e2t_v1_re is not None
                    and e2t_v1_im is not None
                    and dr1 is not None
                )
                _run_e2t_azimuthal_native_c(
                    dt_str, mh, ax, e2t_v1_re, e2t_v1_im, dr1
                )

        if not is_bih:
            e2t_rad(
                d_pos=d_pos0,
                d_neg=d_neg0,
                e2t_w0=mh.e2t_w0,
                e2t_w1=mh.e2t_w1,
                f_loc=f_loc_5d,
            )
        else:
            assert d_pos1 is not None and d_neg1 is not None
            e2t_rad(
                d_pos0=d_pos0,
                d_neg0=d_neg0,
                d_pos1=d_pos1,
                d_neg1=d_neg1,
                lam_pows=mh.lam_pows,
                s_rho=mh.s_rho,
                m_bits_lsb=mh.m_bits_lsb,
                r_valid_m=mh.r_valid_m,
                f_loc=f_loc_5d,
            )

        if ax == 0:
            sparse_acc(
                inp=f_loc,
                w_val=mh.f2c_val,
                w_col=mh.f2c_col,
                scale=g_scale,
                out=loc_lev,
            )
        else:
            sparse_ow(
                inp=f_loc,
                w_val=mh.f2c_val,
                w_col=mh.f2c_col,
                scale=g_scale,
                out=loc_rot,
            )
            sw_tv = mh.swap_y2z_t_val if ax == 1 else mh.swap_x2z_t_val
            sw_tc = mh.swap_y2z_t_col if ax == 1 else mh.swap_x2z_t_col
            sparse_acc(inp=loc_rot, w_val=sw_tv, w_col=sw_tc, scale=one, out=loc_lev)

    if lifting_ops is not None:
        from volumential.fmm.taylor_m2l._lifting import (
            apply_cone_monopole_native_c,
        )

        apply_cone_monopole_native_c(
            lifting_ops,
            plan_lv,
            mh,
            mp_lev,
            loc_lev,
            dt_str=dt_str,
            monopole_knl=_bih_monopole_knl(dt_str),
        )
    elif abs(ops.monopole_const) > 0.0 and plan_lv.all_cousins_sbox_rows is not None:
        const_sc = float(
            ops.global_scale * ops.monopole_const * (ops.monopole_b_norm**2)
        )
        _bih_monopole_knl(dt_str)(
            mpole=mp_lev,
            pair_sbox=plan_lv.all_cousins_sbox_rows,
            zero_mode=mh.zero_mode,
            const_scale=const_sc,
            loc=loc_lev,
        )


def run_taylor_level_svd_m2l_native_c(
    queue: Any,
    plan_lv_dev: Any,
    mp_lev: Any,
    loc_lev: Any,
    *,
    dim: int,
    n_modes: int,
    is_complex: bool,
    scratch_pool: HostScratchPool,
) -> None:
    """Execute universal :math:`2d`-cone SVD M2L (real or complex) in Native-C."""
    plan_lv = _mirror_level_m2l_plan(queue, plan_lv_dev)
    if not plan_lv.has_work or plan_lv.n_src_lev == 0:
        return
    assert plan_lv.svd_ops is not None
    sh = plan_lv.svd_ops
    dt = np.dtype(sh.work_dtype)
    dt_str = dt.str
    n_b = plan_lv.n_src_lev
    one = 1.0
    ext_sc = float(sh.extent_scale)

    sparse_ow = _sparse_apply_knl(dt_str, False)
    sparse_acc = _sparse_apply_knl(dt_str, True)

    rot_re = scratch_pool.get("svd_rot_re", (n_b, n_modes), dt)
    loc_rot_re = scratch_pool.get("svd_loc_rot_re", (n_b, n_modes), dt)
    if is_complex:
        rot_im = scratch_pool.get("svd_rot_im", (n_b, n_modes), dt)
        loc_rot_im = scratch_pool.get("svd_loc_rot_im", (n_b, n_modes), dt)
    else:
        rot_im = loc_rot_im = None

    mp_re = mp_lev.re if is_complex else mp_lev
    mp_im = mp_lev.im if is_complex else None
    lo_re = loc_lev.re if is_complex else loc_lev
    lo_im = loc_lev.im if is_complex else None

    for ax in range(dim):
        cone_pos = 2 * ax
        cone_neg = 2 * ax + 1
        has_pos = plan_lv.direct_cones[cone_pos].n_pairs > 0
        has_neg = plan_lv.direct_cones[cone_neg].n_pairs > 0
        if not has_pos and not has_neg:
            continue

        if ax == 0:
            mf_re, mf_im = mp_re, mp_im
        else:
            sw_v = sh.swap_z2y_val if ax == 1 else sh.swap_z2x_val
            sw_c = sh.swap_z2y_col if ax == 1 else sh.swap_z2x_col
            sparse_ow(inp=mp_re, w_val=sw_v, w_col=sw_c, scale=one, out=rot_re)
            if is_complex:
                assert mp_im is not None and rot_im is not None
                sparse_ow(inp=mp_im, w_val=sw_v, w_col=sw_c, scale=one, out=rot_im)
            mf_re, mf_im = rot_re, rot_im

        cp_h = sh.cone_pair[ax]
        rank = cp_h.rank
        w_re = scratch_pool.get("svd_w_re", (n_b, rank), dt)
        v_re = scratch_pool.get("svd_v_re", (n_b, rank), dt)
        if is_complex:
            w_im = scratch_pool.get("svd_w_im", (n_b, rank), dt)
            v_im = scratch_pool.get("svd_v_im", (n_b, rank), dt)
        else:
            w_im = v_im = None

        if ax > 0:
            zero_array_native_c(loc_rot_re)
            if is_complex and loc_rot_im is not None:
                zero_array_native_c(loc_rot_im)

        dst_re = lo_re if ax == 0 else loc_rot_re
        dst_im = lo_im if ax == 0 else loc_rot_im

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
            vh_re = cp_h.v_h_pos_re if is_pos else cp_h.v_h_neg_re
            ut_re = cp_h.u_t_pos_re if is_pos else cp_h.u_t_neg_re

            if not is_complex:
                _dense_matvec_knl(dt_str, False)(
                    inp=mf_re, mat_t=vh_re, scale=one, out=w_re
                )
                _svd_m2l_knl(dt_str)(
                    w_src=w_re,
                    c_quad_t=cp_h.c_quad_t_re,
                    u_sgn_lut=cp_h.u_sgn_lut,
                    v_sgn_lut=cp_h.v_sgn_lut,
                    cid_qid=sh.cid_qid[cone_id],
                    cid_fxy=sh.cid_fxy[cone_id],
                    pair_sbox=csr_c.pair_sbox_rows,
                    pair_cid=csr_c.pair_cid_rows,
                    v_out=v_re,
                )
                _dense_matvec_knl(dt_str, True)(
                    inp=v_re, mat_t=ut_re, scale=ext_sc, out=dst_re
                )
            else:
                vh_im = cp_h.v_h_pos_im if is_pos else cp_h.v_h_neg_im
                ut_im = cp_h.u_t_pos_im if is_pos else cp_h.u_t_neg_im
                assert (
                    mf_im is not None
                    and w_im is not None
                    and v_im is not None
                    and dst_im is not None
                    and vh_im is not None
                    and ut_im is not None
                    and cp_h.c_quad_t_im is not None
                )
                _dense_matvec_complex_knl(dt_str, False)(
                    inp_re=mf_re,
                    inp_im=mf_im,
                    mat_re_t=vh_re,
                    mat_im_t=vh_im,
                    scale=one,
                    out_re=w_re,
                    out_im=w_im,
                )
                _svd_m2l_complex_knl(dt_str)(
                    w_re=w_re,
                    w_im=w_im,
                    c_re_t=cp_h.c_quad_t_re,
                    c_im_t=cp_h.c_quad_t_im,
                    u_sgn_lut=cp_h.u_sgn_lut,
                    v_sgn_lut=cp_h.v_sgn_lut,
                    cid_qid=sh.cid_qid[cone_id],
                    cid_fxy=sh.cid_fxy[cone_id],
                    pair_sbox=csr_c.pair_sbox_rows,
                    pair_cid=csr_c.pair_cid_rows,
                    v_re=v_re,
                    v_im=v_im,
                )
                _dense_matvec_complex_knl(dt_str, True)(
                    inp_re=v_re,
                    inp_im=v_im,
                    mat_re_t=ut_re,
                    mat_im_t=ut_im,
                    scale=ext_sc,
                    out_re=dst_re,
                    out_im=dst_im,
                )

        if ax > 0:
            sw_tv = sh.swap_y2z_t_val if ax == 1 else sh.swap_x2z_t_val
            sw_tc = sh.swap_y2z_t_col if ax == 1 else sh.swap_x2z_t_col
            sparse_acc(
                inp=loc_rot_re, w_val=sw_tv, w_col=sw_tc, scale=one, out=lo_re
            )
            if is_complex:
                assert loc_rot_im is not None and lo_im is not None
                sparse_acc(
                    inp=loc_rot_im, w_val=sw_tv, w_col=sw_tc, scale=one, out=lo_im
                )


def run_taylor_list3_level_native_c(
    queue: Any,
    plan_l3_dev: Any,
    mp_lev: Any,
    pot_re: np.ndarray,
    pot_im: np.ndarray | None,
    *,
    n_q: int,
    is_complex: bool,
    scratch_pool: HostScratchPool,
) -> None:
    """Execute one level of adaptive 2:1 List-3 M2P directly on host arrays."""
    pl3 = _mirror_list34_level_plan(queue, plan_l3_dev)
    assert pl3.box_gidx is not None
    dt = np.dtype(pot_re.dtype)
    dt_str = dt.str
    y_re = scratch_pool.get("l3_y_re", (pl3.n_tgt_boxes, n_q), dt)
    l3_ow = _list34_knl(dt_str, False)
    l3_acc = _list34_knl(dt_str, True)
    sc_knl = _scatter_pot_knl(dt_str)

    if not is_complex:
        l3_ow(
            x_src=mp_lev,
            case_mats_t=pl3.case_mats_t_re,
            pair_sbox=pl3.pair_sbox_rows,
            pair_case=pl3.pair_case_rows,
            pair_scale=pl3.pair_scale_rows,
            dst_idx=pl3.dst_idx,
            y_out=y_re,
        )
        sc_knl(y_box=y_re, box_gidx=pl3.box_gidx, pot=pot_re)
        return

    assert pot_im is not None and pl3.case_mats_t_im is not None
    y_im = scratch_pool.get("l3_y_im", (pl3.n_tgt_boxes, n_q), dt)
    tmp_re = scratch_pool.get("l3_tmp_re", (pl3.n_tgt_boxes, n_q), dt)
    l3_ow(
        x_src=mp_lev.re,
        case_mats_t=pl3.case_mats_t_re,
        pair_sbox=pl3.pair_sbox_rows,
        pair_case=pl3.pair_case_rows,
        pair_scale=pl3.pair_scale_rows,
        dst_idx=pl3.dst_idx,
        y_out=y_re,
    )
    l3_ow(
        x_src=mp_lev.im,
        case_mats_t=pl3.case_mats_t_im,
        pair_sbox=pl3.pair_sbox_rows,
        pair_case=pl3.pair_case_rows,
        pair_scale=pl3.pair_scale_rows,
        dst_idx=pl3.dst_idx,
        y_out=tmp_re,
    )
    y_re -= tmp_re
    l3_ow(
        x_src=mp_lev.im,
        case_mats_t=pl3.case_mats_t_re,
        pair_sbox=pl3.pair_sbox_rows,
        pair_case=pl3.pair_case_rows,
        pair_scale=pl3.pair_scale_rows,
        dst_idx=pl3.dst_idx,
        y_out=y_im,
    )
    l3_acc(
        x_src=mp_lev.re,
        case_mats_t=pl3.case_mats_t_im,
        pair_sbox=pl3.pair_sbox_rows,
        pair_case=pl3.pair_case_rows,
        pair_scale=pl3.pair_scale_rows,
        dst_idx=pl3.dst_idx,
        y_out=y_im,
    )
    sc_knl(y_box=y_re, box_gidx=pl3.box_gidx, pot=pot_re)
    sc_knl(y_box=y_im, box_gidx=pl3.box_gidx, pot=pot_im)


def run_taylor_list4_native_c(
    queue: Any,
    plan_l4_dev: Any,
    sw_re: np.ndarray,
    sw_im: np.ndarray | None,
    local_exps: list[Any],
    *,
    n_q: int,
    is_complex: bool,
    scratch_pool: HostScratchPool,
) -> None:
    """Execute adaptive 2:1 List-4 P2L across all target levels on host arrays."""
    pl4 = _mirror_list4_plan(queue, plan_l4_dev)
    dt = np.dtype(sw_re.dtype)
    dt_str = dt.str
    g_knl = _gather_weights_knl(dt_str)
    l4_ow = _list34_knl(dt_str, False)
    l4_acc = _list34_knl(dt_str, True)

    x_src_re = scratch_pool.get("l4_x_re", (pl4.n_src_boxes, n_q), dt)
    g_knl(src_weights=sw_re, box_gidx=pl4.src_gidx, x_src=x_src_re)
    if is_complex:
        assert sw_im is not None
        x_src_im = scratch_pool.get("l4_x_im", (pl4.n_src_boxes, n_q), dt)
        g_knl(src_weights=sw_im, box_gidx=pl4.src_gidx, x_src=x_src_im)
    else:
        x_src_im = None

    for lev, plv in pl4.level_plans:
        if not is_complex:
            l4_acc(
                x_src=x_src_re,
                case_mats_t=plv.case_mats_t_re,
                pair_sbox=plv.pair_sbox_rows,
                pair_case=plv.pair_case_rows,
                pair_scale=plv.pair_scale_rows,
                dst_idx=plv.dst_idx,
                y_out=local_exps[lev],
            )
        else:
            assert x_src_im is not None and plv.case_mats_t_im is not None
            lo_c = local_exps[lev]
            tmp_re = scratch_pool.get("l4_tmp_re", lo_c.re.shape, dt)
            zero_array_native_c(tmp_re)
            l4_acc(
                x_src=x_src_re,
                case_mats_t=plv.case_mats_t_re,
                pair_sbox=plv.pair_sbox_rows,
                pair_case=plv.pair_case_rows,
                pair_scale=plv.pair_scale_rows,
                dst_idx=plv.dst_idx,
                y_out=lo_c.re,
            )
            l4_ow(
                x_src=x_src_im,
                case_mats_t=plv.case_mats_t_im,
                pair_sbox=plv.pair_sbox_rows,
                pair_case=plv.pair_case_rows,
                pair_scale=plv.pair_scale_rows,
                dst_idx=plv.dst_idx,
                y_out=tmp_re,
            )
            lo_c.re -= tmp_re
            l4_acc(
                x_src=x_src_im,
                case_mats_t=plv.case_mats_t_re,
                pair_sbox=plv.pair_sbox_rows,
                pair_case=plv.pair_case_rows,
                pair_scale=plv.pair_scale_rows,
                dst_idx=plv.dst_idx,
                y_out=lo_c.im,
            )
            l4_acc(
                x_src=x_src_re,
                case_mats_t=plv.case_mats_t_im,
                pair_sbox=plv.pair_sbox_rows,
                pair_case=plv.pair_case_rows,
                pair_scale=plv.pair_scale_rows,
                dst_idx=plv.dst_idx,
                y_out=lo_c.im,
            )


__all__ = [
    "all_taylor_native_c_schedules",
    "clear_taylor_native_c_cache",
    "run_taylor_l2l_native_c",
    "run_taylor_l2p_native_c",
    "run_taylor_level_monomial_exp_m2l_native_c",
    "run_taylor_level_svd_m2l_native_c",
    "run_taylor_list3_level_native_c",
    "run_taylor_list4_native_c",
    "run_taylor_m2m_native_c",
    "run_taylor_p2m_native_c",
    "taylor_dense_matvec_complex_cpu_kernel",
    "taylor_e2e_biharmonic_precomp_csr_cpu_kernel",
    "taylor_e2e_biharmonic_sep_csr_cpu_kernel",
    "taylor_e2e_merge_cpu_kernel",
    "taylor_e2e_precomp_csr_cpu_kernel",
    "taylor_e2e_precomp_fp16_csr_cpu_kernel",
    "taylor_e2e_sep_csr_cpu_kernel",
    "taylor_e2e_sep_fp16_csr_cpu_kernel",
    "taylor_e2t_azimuthal_ring_cpu_kernel",
    "taylor_e2t_azimuthal_tiled_cpu_kernel",
    "taylor_e2t_radial_cpu_kernel",
    "taylor_sparse_apply_cpu_kernel",
    "taylor_svd_m2l_complex_csr_cpu_kernel",
    "taylor_svd_m2l_csr_cpu_kernel",
    "taylor_t2e_azimuthal_ring_cpu_kernel",
    "taylor_t2e_azimuthal_tiled_cpu_kernel",
    "taylor_t2e_radial_cpu_kernel",
]
