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
    BoundCalls,
    HostScratchPool,
    NativeCKernel,
    call_directly,
    compile_native_c_kernel,
    per_box_rescale_native_c,
    zero_array_native_c,
)
from volumential.fmm.taylor_m2l.kernels import (
    _unpack_fp16_expr,
    taylor_biharmonic_monopole_csr_kernel,
    taylor_dense_matvec_kernel,
    taylor_e2e_split_y_kernel,
    taylor_e2e_split_z_kernel,
    taylor_e2t_bessel_radial_kernel,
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
    taylor_t2e_bessel_radial_kernel,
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
    _n_ch_re_c,
    _n_ch_im_c,
    _n_modes_c,
    _n_ev_c,
    _n_od_c,
    _n_bw_c,
    _n_par_c,
    _n_par_box_c,
    _n_ch_box_c,
    _n_act_ch_c,
    _n_mc_c,
    _n_mid_c,
    _n_mp_c,
    _n_q_c,
    _n_pts_c,
) = dims(
    "n_boxes_c n_g_c n_src_c n_tgt_c n_slabs_c n_merge_k_c n_exp_c n_cids_c "
    "n_quad_c n_rank_c n_in_c n_out_c n_lam_c n_m_c n_m_ev_c n_m_od_c "
    "n_ch_p_c n_ch_ev_c n_ch_od_c n_rad_c k_sparse_c n_ch_re_c "
    "n_ch_im_c n_modes_c n_ev_c n_od_c n_bw_c n_par_c n_par_box_c n_ch_box_c "
    "n_act_ch_c n_mc_c n_mid_c n_mp_c n_q_c n_pts_c"
)

_pairs_c = Ragged("pairs_c")
_ring_modes_c = Ragged("ring_modes_c")
_rad_ev_c = Ragged("rad_ev_c")
_rad_od_c = Ragged("rad_od_c")
_rsr_t1_c = Ragged("rsr_t1_c")
_rsr_t2_c = Ragged("rsr_t2_c")
_rsr_t3_c = Ragged("rsr_t3_c")
_rsr_wm_c = Ragged("rsr_wm_c")
_rsr_wp_c = Ragged("rsr_wp_c")
_rsr_t1e_c = Ragged("rsr_t1e_c")
_rsr_t1o_c = Ragged("rsr_t1o_c")
_rsr_t2e_c = Ragged("rsr_t2e_c")
_rsr_t2o_c = Ragged("rsr_t2o_c")
_rsr_t3e_c = Ragged("rsr_t3e_c")
_rsr_t3o_c = Ragged("rsr_t3o_c")
_rsr_oct_ch_c = Ragged("rsr_oct_ch_c")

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


@kernel
def taylor_bessel_wigner_axpy_cpu_kernel(
    inp: Arr[Fin[_n_boxes_c], Fin[_n_modes_c], _T_val_c],
    w_val: Arr[Fin[_n_bw_c], Fin[_n_modes_c], _T_mat_c],
    w_col: Arr[Fin[_n_bw_c], Fin[_n_modes_c], Fin[_n_modes_c]],
    out: Arr[Fin[_n_boxes_c], Fin[_n_modes_c], _T_out_c],
    *,
    accumulate: Const[bool] = False,
):
    """Unit-stride AVX-512 AXPY block-diagonal axis rotation for SO(3) Bessel."""
    for b in out.dom:
        if not accumulate:
            for r0 in out.dom[b]:
                out[b, r0] = 0.0
        for k in w_val.dom:
            for r in out.dom[b]:
                out[b, r] += w_val[k, r] * inp[b, w_col[k, r]]


@kernel
def taylor_bessel_m2e_radial_tiled_cpu_kernel(
    mpole: Arr[Fin[_n_g_c], Fin[tile_b], Fin[_n_modes_c], _T_val_c],  # noqa: F821
    ev_id: Arr[Fin[_n_ch_p_c], _rad_ev_c, Fin[_n_ev_c]],
    od_id: Arr[Fin[_n_ch_p_c], _rad_od_c, Fin[_n_od_c]],
    ev_mode_flat: Arr[Fin[_n_ev_c], Fin[_n_modes_c]],
    od_mode_flat: Arr[Fin[_n_od_c], Fin[_n_modes_c]],
    rad_ev_val: Arr[Fin[_n_lam_c], Fin[_n_ev_c], _T_mat_c],
    rad_od_val: Arr[Fin[_n_lam_c], Fin[_n_od_c], _T_mat_c],
    c_pos_t: Arr[
        Fin[_n_g_c], Fin[_n_lam_c], Fin[_n_ch_p_c], Fin[tile_b], _T_out_c  # noqa: F821
    ],
    c_neg_t: Arr[
        Fin[_n_g_c], Fin[_n_lam_c], Fin[_n_ch_p_c], Fin[tile_b], _T_out_c  # noqa: F821
    ],
    *,
    tile_b: Const[int] = 8,
):
    """Box-tiled gather-free AVX-512 parity-split radial T2E (8x table reuse,
    zero transpose between radial and azimuthal stages)."""
    for g in mpole.dom:
        mp_ev_t = scratch((ev_mode_flat.dom, Fin[tile_b]), dtype=_T_val_c)
        mp_od_t = scratch((od_mode_flat.dom, Fin[tile_b]), dtype=_T_val_c)
        for ie0 in ev_mode_flat.dom:
            se0 = ev_mode_flat[ie0]
            for bi_p in mpole.dom[g]:
                mp_ev_t[ie0, bi_p] = mpole[g, bi_p, se0]
        for io0 in od_mode_flat.dom:
            so0 = od_mode_flat[io0]
            for bi_q in mpole.dom[g]:
                mp_od_t[io0, bi_q] = mpole[g, bi_q, so0]
        for j in c_pos_t.dom[g]:
            for c in c_pos_t.dom[g, j]:
                acc_ev = scratch((Fin[tile_b],), dtype=_T_out_c)
                acc_od = scratch((Fin[tile_b],), dtype=_T_out_c)
                for bi0 in acc_ev.dom:
                    acc_ev[bi0] = 0.0
                    acc_od[bi0] = 0.0
                for re in ev_id.dom[c]:
                    ie = ev_id[c, re]
                    w_e = let(rad_ev_val[j, ie])
                    for bi in acc_ev.dom:
                        acc_ev[bi] += w_e * mp_ev_t[ie, bi]
                for ro in od_id.dom[c]:
                    io = od_id[c, ro]
                    w_o = let(rad_od_val[j, io])
                    for bi2 in acc_od.dom:
                        acc_od[bi2] += w_o * mp_od_t[io, bi2]
                for bi_o in acc_ev.dom:
                    c_pos_t[g, j, c, bi_o] = acc_ev[bi_o] + acc_od[bi_o]
                    c_neg_t[g, j, c, bi_o] = acc_ev[bi_o] - acc_od[bi_o]


@kernel
def taylor_bessel_m2e_azimuthal_tiled_cpu_kernel(
    c_ring_t: Arr[
        Fin[_n_g_c], Fin[_n_lam_c], Fin[_n_ch_p_c], Fin[tile_b], _T_val_c  # noqa: F821
    ],
    ring_mode_idx: Arr[Fin[_n_lam_c], _ring_modes_c, Distinct[Fin[_n_exp_c]]],
    ch_re_idx: Arr[Fin[_n_ch_re_c], Fin[_n_ch_p_c]],
    ch_im_idx: Arr[Fin[_n_ch_im_c], Fin[_n_ch_p_c]],
    az_re_t: Arr[Fin[_n_exp_c], Fin[_n_ch_re_c], _T_mat_c],
    az_im_t: Arr[Fin[_n_exp_c], Fin[_n_ch_im_c], _T_mat_c],
    w_re: Arr[Fin[_n_g_c], Fin[tile_b], Fin[_n_exp_c], _T_out_c],  # noqa: F821
    w_im: Arr[Fin[_n_g_c], Fin[tile_b], Fin[_n_exp_c], _T_out_c],  # noqa: F821
    *,
    tile_b: Const[int] = 8,
):
    """Box-tiled AVX-512 parity-packed azimuthal T2E (2x parity flop cut +
    8x table reuse, zero transpose from radial stage)."""
    for g in w_re.dom:
        for j in ring_mode_idx.dom:
            for r in ring_mode_idx.dom[j]:
                mu = ring_mode_idx[j, r]
                acc_re = scratch((Fin[tile_b],), dtype=_T_out_c)
                acc_im = scratch((Fin[tile_b],), dtype=_T_out_c)
                for bi0 in acc_re.dom:
                    acc_re[bi0] = 0.0
                    acc_im[bi0] = 0.0
                for ce in ch_re_idx.dom:
                    c_e = ch_re_idx[ce]
                    ae = let(az_re_t[mu, ce])
                    for bi in acc_re.dom:
                        acc_re[bi] += ae * c_ring_t[g, j, c_e, bi]
                for co in ch_im_idx.dom:
                    c_o = ch_im_idx[co]
                    ao = let(az_im_t[mu, co])
                    for bi2 in acc_im.dom:
                        acc_im[bi2] += ao * c_ring_t[g, j, c_o, bi2]
                for bi_o in acc_re.dom:
                    w_re[g, bi_o, mu] = acc_re[bi_o]
                    w_im[g, bi_o, mu] = acc_im[bi_o]


@kernel
def taylor_bessel_e2l_azimuthal_tiled_cpu_kernel(
    v_re: Arr[Fin[_n_g_c], Fin[tile_b], Fin[_n_exp_c], _T_val_c],  # noqa: F821
    v_im: Arr[Fin[_n_g_c], Fin[tile_b], Fin[_n_exp_c], _T_val_c],  # noqa: F821
    ring_mode_idx: Arr[Fin[_n_lam_c], _ring_modes_c, Distinct[Fin[_n_exp_c]]],
    ch_re_idx: Arr[Fin[_n_ch_re_c], Distinct[Fin[_n_ch_p_c]]],
    ch_im_idx: Arr[Fin[_n_ch_im_c], Distinct[Fin[_n_ch_p_c]]],
    az_adj_re_t: Arr[Fin[_n_exp_c], Fin[_n_ch_re_c], _T_mat_c],
    az_adj_im_t: Arr[Fin[_n_exp_c], Fin[_n_ch_im_c], _T_mat_c],
    d_ring_t: Arr[
        Fin[_n_g_c], Fin[_n_lam_c], Fin[_n_ch_p_c], Fin[tile_b], _T_out_c  # noqa: F821
    ],
    *,
    tile_b: Const[int] = 8,
):
    """Box-tiled AVX-512 parity-packed adjoint azimuthal E2T (8x reuse, zero
    transpose into radial E2T)."""
    for g in d_ring_t.dom:
        for j in ring_mode_idx.dom:
            for c0 in d_ring_t.dom[g, j]:
                for bi0 in d_ring_t.dom[g, j, c0]:
                    d_ring_t[g, j, c0, bi0] = 0.0
            for r in ring_mode_idx.dom[j]:
                mu = ring_mode_idx[j, r]
                vr = scratch((Fin[tile_b],), dtype=_T_val_c)
                vi = scratch((Fin[tile_b],), dtype=_T_val_c)
                for bi_l in vr.dom:
                    vr[bi_l] = v_re[g, bi_l, mu]
                    vi[bi_l] = v_im[g, bi_l, mu]
                for ce in ch_re_idx.dom:
                    c_e = ch_re_idx[ce]
                    ae = let(az_adj_re_t[mu, ce])
                    for bi in vr.dom:
                        d_ring_t[g, j, c_e, bi] += ae * vr[bi]
                for co in ch_im_idx.dom:
                    c_o = ch_im_idx[co]
                    ao = let(az_adj_im_t[mu, co])
                    for bi2 in vi.dom:
                        d_ring_t[g, j, c_o, bi2] += ao * vi[bi2]


@kernel
def taylor_bessel_e2l_radial_tiled_cpu_kernel(
    d_pos_t: Arr[
        Fin[_n_g_c], Fin[_n_lam_c], Fin[_n_ch_p_c], Fin[tile_b], _T_val_c  # noqa: F821
    ],
    d_neg_t: Arr[
        Fin[_n_g_c], Fin[_n_lam_c], Fin[_n_ch_p_c], Fin[tile_b], _T_val_c  # noqa: F821
    ],
    ev_id: Arr[Fin[_n_ch_p_c], _rad_ev_c, Fin[_n_ev_c]],
    od_id: Arr[Fin[_n_ch_p_c], _rad_od_c, Fin[_n_od_c]],
    rad_e2t_ev: Arr[Fin[_n_lam_c], Fin[_n_ev_c], _T_mat_c],
    rad_e2t_od: Arr[Fin[_n_lam_c], Fin[_n_od_c], _T_mat_c],
    ev_mode_flat: Arr[Fin[_n_ev_c], Distinct[Fin[_n_modes_c]]],
    od_mode_flat: Arr[Fin[_n_od_c], Distinct[Fin[_n_modes_c]]],
    scale: _T_mat_c,
    loc_out: Arr[Fin[_n_g_c], Fin[tile_b], Fin[_n_modes_c], _T_out_c],  # noqa: F821
    *,
    tile_b: Const[int] = 8,
    accumulate: Const[bool] = False,
):
    """Box-tiled gather-free AVX-512 parity-split radial E2T (8x table reuse)."""
    for g in loc_out.dom:
        loc_ev_t = scratch((ev_mode_flat.dom, Fin[tile_b]), dtype=_T_out_c)
        loc_od_t = scratch((od_mode_flat.dom, Fin[tile_b]), dtype=_T_out_c)
        for ie0 in ev_mode_flat.dom:
            for bi0 in loc_out.dom[g]:
                loc_ev_t[ie0, bi0] = 0.0
        for io0 in od_mode_flat.dom:
            for bi1 in loc_out.dom[g]:
                loc_od_t[io0, bi1] = 0.0
        for j in d_pos_t.dom[g]:
            for c in d_pos_t.dom[g, j]:
                d_sum = scratch((Fin[tile_b],), dtype=_T_val_c)
                d_diff = scratch((Fin[tile_b],), dtype=_T_val_c)
                for bi_d in d_sum.dom:
                    dp = d_pos_t[g, j, c, bi_d]
                    dn = d_neg_t[g, j, c, bi_d]
                    d_sum[bi_d] = dp + dn
                    d_diff[bi_d] = dn - dp
                for re in ev_id.dom[c]:
                    ie = ev_id[c, re]
                    w_e = let(rad_e2t_ev[j, ie])
                    for bi in d_sum.dom:
                        loc_ev_t[ie, bi] += w_e * d_sum[bi]
                for ro in od_id.dom[c]:
                    io = od_id[c, ro]
                    w_o = let(rad_e2t_od[j, io])
                    for bi2 in d_diff.dom:
                        loc_od_t[io, bi2] += w_o * d_diff[bi2]
        for ie_o in ev_mode_flat.dom:
            se = ev_mode_flat[ie_o]
            for bi_e in loc_out.dom[g]:
                if accumulate:
                    loc_out[g, bi_e, se] += scale * loc_ev_t[ie_o, bi_e]
                else:
                    loc_out[g, bi_e, se] = scale * loc_ev_t[ie_o, bi_e]
        for io_o in od_mode_flat.dom:
            so = od_mode_flat[io_o]
            for bi_o in loc_out.dom[g]:
                if accumulate:
                    loc_out[g, bi_o, so] += scale * loc_od_t[io_o, bi_o]
                else:
                    loc_out[g, bi_o, so] = scale * loc_od_t[io_o, bi_o]


@kernel
def taylor_rsr_cyclic_m2m_cpu_kernel(
    mpole_child: Arr[Fin[_n_ch_box_c], Fin[_n_mc_c], _T_val_c],
    # Reshaped (n_g, tile_p, 2, 2, 2) view of (n_g, tile_p, 8) as [g, bi, sz, sy, sx]
    child_ids: Arr[
        Fin[_n_g_c], Fin[tile_p], Fin[2], Fin[2], Fin[2], Fin[_n_ch_box_c]  # noqa: F821
    ],
    child_valid: Arr[
        Fin[_n_g_c], Fin[tile_p], Fin[2], Fin[2], Fin[2], _T_mat_c  # noqa: F821
    ],
    ch_sz: Arr[Fin[_n_mc_c], _T_mat_c],
    mid_sz: Arr[Fin[_n_mid_c], _T_mat_c],
    mid_pz: Arr[Fin[_n_mid_c], Fin[2]],
    par_pz: Arr[Fin[_n_mp_c], Fin[2]],
    t1_col: Arr[Fin[_n_mid_c], _rsr_t1_c, Fin[_n_mc_c]],
    t1_val: Arr[Fin[_n_mid_c], _rsr_t1_c, _T_mat_c],
    t2_col: Arr[Fin[_n_mid_c], _rsr_t2_c, Fin[_n_mid_c]],
    t2_val: Arr[Fin[_n_mid_c], _rsr_t2_c, _T_mat_c],
    t3_col: Arr[Fin[_n_mp_c], _rsr_t3_c, Fin[_n_mid_c]],
    t3_val: Arr[Fin[_n_mp_c], _rsr_t3_c, _T_mat_c],
    wm_t_col: Arr[Fin[_n_mid_c], _rsr_wm_c, Fin[_n_mid_c]],
    wm_t_val: Arr[Fin[_n_mid_c], _rsr_wm_c, _T_mat_c],
    wp_t_col: Arr[Fin[_n_mp_c], _rsr_wp_c, Fin[_n_mp_c]],
    wp_t_val: Arr[Fin[_n_mp_c], _rsr_wp_c, _T_mat_c],
    dst_parent: Arr[
        Fin[_n_g_c], Fin[tile_p], Distinct[Fin[_n_par_box_c]]  # noqa: F821
    ],
    mpole_parent: Arr[Fin[_n_par_box_c], Fin[_n_mp_c], _T_out_c],
    *,
    tile_p: Const[int] = 8,
):
    """Single-kernel parent-tiled AVX-512 Fused Cyclic ``8 -> 4 -> 2 -> 1``
    ``C · T_z`` RSR M2M (``4.67 p^3`` FMAs/parent, 8 parents in lockstep,
    L1/L2-resident stack buffers, zero global intermediate round-trips)."""
    for g in child_ids.dom:
        eo_ch = scratch(
            (Fin[2], Fin[2], Fin[2], mpole_child.dom[0], Fin[tile_p]), dtype=_T_out_c
        )
        u1 = scratch((Fin[2], Fin[2], mid_pz.dom, Fin[tile_p]), dtype=_T_out_c)
        w1 = scratch((Fin[2], Fin[2], mid_pz.dom, Fin[tile_p]), dtype=_T_out_c)
        eo_m = scratch((Fin[2], Fin[2], mid_pz.dom, Fin[tile_p]), dtype=_T_out_c)
        eo_x = scratch((Fin[2], mid_pz.dom, Fin[tile_p]), dtype=_T_out_c)
        t2 = scratch((Fin[2], mid_pz.dom, Fin[tile_p]), dtype=_T_out_c)
        ux = scratch((Fin[2], mid_pz.dom, Fin[tile_p]), dtype=_T_out_c)
        par_t = scratch((par_pz.dom, Fin[tile_p]), dtype=_T_out_c)

        for sx in ux.dom:
            for sy in w1.dom[sx]:
                # Stage 1: Gather z-pair (sz=0, 1) -> even/odd eo_ch, apply T_1
                for mu0 in mpole_child.dom[0]:
                    sz_c = let(ch_sz[mu0])
                    for bi0 in child_ids.dom[g]:
                        mp0 = (
                            child_valid[g, bi0, 0, sy, sx]
                            * mpole_child[child_ids[g, bi0, 0, sy, sx], mu0]
                        )
                        mn0 = (
                            sz_c
                            * child_valid[g, bi0, 1, sy, sx]
                            * mpole_child[child_ids[g, bi0, 1, sy, sx], mu0]
                        )
                        eo_ch[sx, sy, 0, mu0, bi0] = mp0 + mn0
                        eo_ch[sx, sy, 1, mu0, bi0] = mp0 - mn0

                for r0 in mid_pz.dom:
                    p0 = mid_pz[r0]
                    for bi_z0 in u1.dom[sx, sy, r0]:
                        u1[sx, sy, r0, bi_z0] = 0.0
                    for j0 in t1_col.dom[r0]:
                        c0 = t1_col[r0, j0]
                        w0 = let(t1_val[r0, j0])
                        for bi_t0 in u1.dom[sx, sy, r0]:
                            u1[sx, sy, r0, bi_t0] += (
                                w0 * eo_ch[sx, sy, p0, c0, bi_t0]
                            )

                # Stage 2: Cyclic rotation W_m^T -> w1[sx, sy]
                for r1 in mid_pz.dom:
                    for bi_z1 in w1.dom[sx, sy, r1]:
                        w1[sx, sy, r1, bi_z1] = 0.0
                    for j1 in wm_t_col.dom[r1]:
                        c1 = wm_t_col[r1, j1]
                        w1v = let(wm_t_val[r1, j1])
                        for bi_w1 in w1.dom[sx, sy, r1]:
                            w1[sx, sy, r1, bi_w1] += w1v * u1[sx, sy, c1, bi_w1]

            # Stage 3: Collapse y-pair w1[sx, 0..1] -> eo_m[sx], apply T_2 -> t2[sx]
            for r2e in mid_pz.dom:
                sz_m2 = let(mid_sz[r2e])
                for bi_e2 in child_ids.dom[g]:
                    up2 = w1[sx, 0, r2e, bi_e2]
                    un2 = sz_m2 * w1[sx, 1, r2e, bi_e2]
                    eo_m[sx, 0, r2e, bi_e2] = up2 + un2
                    eo_m[sx, 1, r2e, bi_e2] = up2 - un2

            for r2 in mid_pz.dom:
                p2 = mid_pz[r2]
                for bi_z2 in t2.dom[sx, r2]:
                    t2[sx, r2, bi_z2] = 0.0
                for j2 in t2_col.dom[r2]:
                    c2 = t2_col[r2, j2]
                    w2 = let(t2_val[r2, j2])
                    for bi_t2 in t2.dom[sx, r2]:
                        t2[sx, r2, bi_t2] += w2 * eo_m[sx, p2, c2, bi_t2]

            # Stage 4: Cyclic rotation W_m^T -> ux[sx]
            for r3 in mid_pz.dom:
                for bi_z3 in ux.dom[sx, r3]:
                    ux[sx, r3, bi_z3] = 0.0
                for j3 in wm_t_col.dom[r3]:
                    c3 = wm_t_col[r3, j3]
                    w3 = let(wm_t_val[r3, j3])
                    for bi_w3 in ux.dom[sx, r3]:
                        ux[sx, r3, bi_w3] += w3 * t2[sx, c3, bi_w3]

        # Stage 5: Collapse x-pair ux[0, 1] -> eo_x, apply T_3 -> par_t
        for r4e in mid_pz.dom:
            sz_m4 = let(mid_sz[r4e])
            for bi_e4 in child_ids.dom[g]:
                up4 = ux[0, r4e, bi_e4]
                un4 = sz_m4 * ux[1, r4e, bi_e4]
                eo_x[0, r4e, bi_e4] = up4 + un4
                eo_x[1, r4e, bi_e4] = up4 - un4

        for r4 in par_pz.dom:
            p4 = par_pz[r4]
            for bi_z4 in par_t.dom[r4]:
                par_t[r4, bi_z4] = 0.0
            for j4 in t3_col.dom[r4]:
                c4 = t3_col[r4, j4]
                w4 = let(t3_val[r4, j4])
                for bi_t4 in par_t.dom[r4]:
                    par_t[r4, bi_t4] += w4 * eo_x[p4, c4, bi_t4]

        # Stage 6: Final W_p^T -> accumulate directly into mpole_parent
        for r5 in par_pz.dom:
            for j5 in wp_t_col.dom[r5]:
                c5 = wp_t_col[r5, j5]
                w5 = let(wp_t_val[r5, j5])
                for bi_w5 in par_t.dom[r5]:
                    mpole_parent[dst_parent[g, bi_w5], r5] += w5 * par_t[c5, bi_w5]


@kernel
def taylor_rsr_cyclic_l2l_cpu_kernel(
    loc_parent: Arr[Fin[_n_par_box_c], Fin[_n_mp_c], _T_val_c],
    src_parent: Arr[Fin[_n_g_c], Fin[tile_p], Fin[_n_par_box_c]],  # noqa: F821
    ch_sz: Arr[Fin[_n_mc_c], _T_mat_c],
    mid_sz: Arr[Fin[_n_mid_c], _T_mat_c],
    wp_col: Arr[Fin[_n_mp_c], _rsr_wp_c, Fin[_n_mp_c]],
    wp_val: Arr[Fin[_n_mp_c], _rsr_wp_c, _T_mat_c],
    wm_col: Arr[Fin[_n_mid_c], _rsr_wm_c, Fin[_n_mid_c]],
    wm_val: Arr[Fin[_n_mid_c], _rsr_wm_c, _T_mat_c],
    t3e_col: Arr[Fin[_n_mid_c], _rsr_t3e_c, Fin[_n_mp_c]],
    t3e_val: Arr[Fin[_n_mid_c], _rsr_t3e_c, _T_mat_c],
    t3o_col: Arr[Fin[_n_mid_c], _rsr_t3o_c, Fin[_n_mp_c]],
    t3o_val: Arr[Fin[_n_mid_c], _rsr_t3o_c, _T_mat_c],
    t2e_col: Arr[Fin[_n_mid_c], _rsr_t2e_c, Fin[_n_mid_c]],
    t2e_val: Arr[Fin[_n_mid_c], _rsr_t2e_c, _T_mat_c],
    t2o_col: Arr[Fin[_n_mid_c], _rsr_t2o_c, Fin[_n_mid_c]],
    t2o_val: Arr[Fin[_n_mid_c], _rsr_t2o_c, _T_mat_c],
    t1e_col: Arr[Fin[_n_mc_c], _rsr_t1e_c, Fin[_n_mid_c]],
    t1e_val: Arr[Fin[_n_mc_c], _rsr_t1e_c, _T_mat_c],
    t1o_col: Arr[Fin[_n_mc_c], _rsr_t1o_c, Fin[_n_mid_c]],
    t1o_val: Arr[Fin[_n_mc_c], _rsr_t1o_c, _T_mat_c],
    # 2-axis ragged per-group active-child scatter (provably Distinct across g)
    grp_child_dst: Arr[Fin[_n_g_c], _rsr_oct_ch_c, Distinct[Fin[_n_ch_box_c]]],
    grp_child_bi: Arr[Fin[_n_g_c], _rsr_oct_ch_c, Fin[tile_p]],  # noqa: F821
    grp_child_oct: Arr[Fin[_n_g_c], _rsr_oct_ch_c, Fin[8]],
    loc_child: Arr[Fin[_n_ch_box_c], Fin[_n_mc_c], _T_out_c],
    *,
    tile_p: Const[int] = 8,
):
    """Single-kernel parent-tiled AVX-512 Fused Cyclic ``1 -> 2 -> 4 -> 8``
    ``C · T_z`` RSR L2L (exact transpose of M2M, ``4.67 p^3`` FMAs/parent,
    8 parents in lockstep, zero global intermediate round-trips)."""
    for g in src_parent.dom:
        lp_t = scratch((loc_parent.dom[0], Fin[tile_p]), dtype=_T_out_c)
        v0 = scratch((loc_parent.dom[0], Fin[tile_p]), dtype=_T_out_c)
        vx = scratch((Fin[2], mid_sz.dom, Fin[tile_p]), dtype=_T_out_c)
        vy_in = scratch((Fin[2], mid_sz.dom, Fin[tile_p]), dtype=_T_out_c)
        vy = scratch((Fin[2], Fin[2], mid_sz.dom, Fin[tile_p]), dtype=_T_out_c)
        vz_in = scratch((Fin[2], Fin[2], mid_sz.dom, Fin[tile_p]), dtype=_T_out_c)
        vc_all = scratch((Fin[8], ch_sz.dom, Fin[tile_p]), dtype=_T_out_c)

        # Stage 1: Gather parent locals + W_p -> v0
        for r_in in loc_parent.dom[0]:
            for bi_in in src_parent.dom[g]:
                lp_t[r_in, bi_in] = loc_parent[src_parent[g, bi_in], r_in]
        for r0 in wp_col.dom:
            for bi_z0 in v0.dom[r0]:
                v0[r0, bi_z0] = 0.0
            for j0 in wp_col.dom[r0]:
                c0 = wp_col[r0, j0]
                w0 = let(wp_val[r0, j0])
                for bi_w0 in v0.dom[r0]:
                    v0[r0, bi_w0] += w0 * lp_t[c0, bi_w0]

        # Stage 2: T_3^T(v0) -> vx[0] (sx=0), vx[1] (sx=1)
        for r1 in mid_sz.dom:
            sz_m1 = let(mid_sz[r1])
            for bi_z1 in vx.dom[0, r1]:
                vx[0, r1, bi_z1] = 0.0
                vx[1, r1, bi_z1] = 0.0
            for j1e in t3e_col.dom[r1]:
                c1e = t3e_col[r1, j1e]
                w1e = let(t3e_val[r1, j1e])
                for bi_e1 in vx.dom[0, r1]:
                    ve1 = w1e * v0[c1e, bi_e1]
                    vx[0, r1, bi_e1] += ve1
                    vx[1, r1, bi_e1] += sz_m1 * ve1
            for j1o in t3o_col.dom[r1]:
                c1o = t3o_col[r1, j1o]
                w1o = let(t3o_val[r1, j1o])
                for bi_o1 in vx.dom[0, r1]:
                    vo1 = w1o * v0[c1o, bi_o1]
                    vx[0, r1, bi_o1] += vo1
                    vx[1, r1, bi_o1] -= sz_m1 * vo1

        # Stage 3-6: Loop sx in {0, 1}, sy in {0, 1}
        for sx in vx.dom:
            for r2 in wm_col.dom:
                for bi_z2 in vy_in.dom[sx, r2]:
                    vy_in[sx, r2, bi_z2] = 0.0
                for j2 in wm_col.dom[r2]:
                    c2 = wm_col[r2, j2]
                    w2 = let(wm_val[r2, j2])
                    for bi_w2 in vy_in.dom[sx, r2]:
                        vy_in[sx, r2, bi_w2] += w2 * vx[sx, c2, bi_w2]

            for r3 in mid_sz.dom:
                sz_m3 = let(mid_sz[r3])
                for bi_z3 in vy.dom[sx, 0, r3]:
                    vy[sx, 0, r3, bi_z3] = 0.0
                    vy[sx, 1, r3, bi_z3] = 0.0
                for j3e in t2e_col.dom[r3]:
                    c3e = t2e_col[r3, j3e]
                    w3e = let(t2e_val[r3, j3e])
                    for bi_e3 in vy.dom[sx, 0, r3]:
                        ve3 = w3e * vy_in[sx, c3e, bi_e3]
                        vy[sx, 0, r3, bi_e3] += ve3
                        vy[sx, 1, r3, bi_e3] += sz_m3 * ve3
                for j3o in t2o_col.dom[r3]:
                    c3o = t2o_col[r3, j3o]
                    w3o = let(t2o_val[r3, j3o])
                    for bi_o3 in vy.dom[sx, 0, r3]:
                        vo3 = w3o * vy_in[sx, c3o, bi_o3]
                        vy[sx, 0, r3, bi_o3] += vo3
                        vy[sx, 1, r3, bi_o3] -= sz_m3 * vo3

            for sy in vy.dom[sx]:
                for r4 in wm_col.dom:
                    for bi_z4 in vz_in.dom[sx, sy, r4]:
                        vz_in[sx, sy, r4, bi_z4] = 0.0
                    for j4 in wm_col.dom[r4]:
                        c4 = wm_col[r4, j4]
                        w4 = let(wm_val[r4, j4])
                        for bi_w4 in vz_in.dom[sx, sy, r4]:
                            vz_in[sx, sy, r4, bi_w4] += w4 * vy[sx, sy, c4, bi_w4]

                for r5 in ch_sz.dom:
                    sz_c5 = let(ch_sz[r5])
                    oc_p = sx + sy * 2
                    oc_n = oc_p + 4
                    for bi_z5 in vc_all.dom[0, r5]:
                        vc_all[oc_p, r5, bi_z5] = 0.0
                        vc_all[oc_n, r5, bi_z5] = 0.0
                    for j5e in t1e_col.dom[r5]:
                        c5e = t1e_col[r5, j5e]
                        w5e = let(t1e_val[r5, j5e])
                        for bi_e5 in vc_all.dom[0, r5]:
                            ve5 = w5e * vz_in[sx, sy, c5e, bi_e5]
                            vc_all[oc_p, r5, bi_e5] += ve5
                            vc_all[oc_n, r5, bi_e5] += sz_c5 * ve5
                    for j5o in t1o_col.dom[r5]:
                        c5o = t1o_col[r5, j5o]
                        w5o = let(t1o_val[r5, j5o])
                        for bi_o5 in vc_all.dom[0, r5]:
                            vo5 = w5o * vz_in[sx, sy, c5o, bi_o5]
                            vc_all[oc_p, r5, bi_o5] += vo5
                            vc_all[oc_n, r5, bi_o5] -= sz_c5 * vo5

        for ic in grp_child_dst.dom[g]:
            dst = grp_child_dst[g, ic]
            bi_sc = grp_child_bi[g, ic]
            oc_sc = grp_child_oct[g, ic]
            for mu_out in ch_sz.dom:
                loc_child[dst, mu_out] += vc_all[oc_sc, mu_out, bi_sc]


@kernel
def taylor_l2p_contig_cpu_kernel(
    loc: Arr[Fin[_n_src_c], Fin[_n_modes_c], _T_val_c],
    src_idx: Arr[Fin[_n_boxes_c], Fin[_n_src_c]],
    l2p_mat_t: Arr[Fin[_n_q_c], Fin[_n_modes_c], _T_mat_c],
    box_gidx: Arr[Fin[_n_boxes_c], Fin[_n_q_c], Distinct[Fin[_n_pts_c]]],
    pot: Arr[Fin[_n_pts_c], _T_out_c],
    *,
    accumulate: Const[bool] = False,
):
    """Unit-stride AVX-512 volume ``L2P`` with transposed
    ``l2p_mat_t (n_q, n_modes)``.

    Eliminates power-of-two L1D/L2 cache set aliasing (e.g. ``n_q = 512`` =>
    4096-byte stride) by contracting contiguously along ``m`` for both
    ``l2p_mat_t[q, m]`` and ``loc[src_idx[b], m]``.
    """
    for b in src_idx.dom:
        sb = src_idx[b]
        for q in l2p_mat_t.dom:
            val = reduce_sum(l2p_mat_t[q, m] * loc[sb, m] for m in l2p_mat_t.dom[q])
            if accumulate:
                pot[box_gidx[b, q]] += val
            else:
                pot[box_gidx[b, q]] = val


@kernel
def taylor_p2m_contig_cpu_kernel(
    src_weights: Arr[Fin[_n_pts_c], _T_val_c],
    box_gidx: Arr[Fin[_n_boxes_c], Fin[_n_q_c], Fin[_n_pts_c]],
    p2m_mat_t: Arr[Fin[_n_modes_c], Fin[_n_q_c], _T_mat_c],
    dst_idx: Arr[Fin[_n_boxes_c], Distinct[Fin[_n_out_c]]],
    mpole: Arr[Fin[_n_out_c], Fin[_n_modes_c], _T_out_c],
):
    """Unit-stride AVX-512 volume ``P2M`` with transposed
    ``p2m_mat_t (n_modes, n_q)``.
    """
    for b in box_gidx.dom:
        db = dst_idx[b]
        for m in p2m_mat_t.dom:
            mpole[db, m] = reduce_sum(
                p2m_mat_t[m, q] * src_weights[box_gidx[b, q]]
                for q in p2m_mat_t.dom[m]
            )


@kernel
def taylor_scatter_box_pot_ow_cpu_kernel(
    y_box: Arr[Fin[_n_boxes_c], Fin[_n_q_c], _T_val_c],
    box_gidx: Arr[Fin[_n_boxes_c], Fin[_n_q_c], Distinct[Fin[_n_pts_c]]],
    pot: Arr[Fin[_n_pts_c], _T_out_c],
):
    """Overwrite per-box potentials into tree-ordered target buffer."""
    for b in y_box.dom:
        for q in y_box.dom[b]:
            pot[box_gidx[b, q]] = y_box[b, q]


# ---------------------------------------------------------------------------
# 2. Checked Native-C Schedules & Cached Compilers
# ---------------------------------------------------------------------------


def _spec_p2m(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = taylor_p2m_volume_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_octant_wh_fwd(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = taylor_octant_wh_forward_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        k,
        lambda s: (
            s.expand_reduction(k.wh_buf).parallel(k.p).simd(k.mu).with_host_isa()
        ),
    )


def _spec_m2m_wh(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    k = taylor_m2m_apply_wh_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt, accumulate=bool(accumulate)
    )
    return k, lambda s: s.parallel(k.p).with_host_isa()


def _spec_l2l_wh(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = taylor_l2l_apply_wh_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        k,
        lambda s: (
            s.expand_reduction(k.wh_loc).parallel(k.p).simd(k.mu).with_host_isa()
        ),
    )


def _spec_octant_wh_bwd(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = taylor_octant_wh_backward_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        k,
        lambda s: (
            s.expand_reduction(k.loc_child).parallel(k.i).simd(k.mu).with_host_isa()
        ),
    )


def _spec_l2p(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    k = taylor_l2p_volume_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt, accumulate=bool(accumulate)
    )
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_l2p_contig(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    k = taylor_l2p_contig_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt, accumulate=bool(accumulate)
    )
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_p2m_contig(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = taylor_p2m_contig_cpu_kernel.specialize(T_val_c=dt, T_mat_c=dt, T_out_c=dt)
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_scatter_pot_ow(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = taylor_scatter_box_pot_ow_cpu_kernel.specialize(T_val_c=dt, T_out_c=dt)
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_sparse_apply(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    k = taylor_sparse_apply_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt, accumulate=bool(accumulate)
    )
    return k, lambda s: s.parallel(k.b).simd(k.r).with_host_isa()


def _spec_t2e_bessel_radial(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = taylor_t2e_bessel_radial_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return k, lambda s: s.parallel(k.b).simd(k.c).with_host_isa()


def _spec_e2t_bessel_radial(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    k = taylor_e2t_bessel_radial_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt, accumulate=bool(accumulate)
    )
    return k, lambda s: s.parallel(k.b).simd(k.mu).with_host_isa()


def _spec_t2e_radial(dt: np.dtype[Any], biharmonic: bool) -> tuple[Any, Any]:
    base_k = (
        taylor_t2e_biharmonic_radial_horner_kernel
        if biharmonic
        else taylor_t2e_radial_horner_kernel
    )
    k = base_k.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        k,
        lambda s: (
            s.assume(k.n_ch_p <= 64)
            .contract(
                k.acc,
                lambda b, j, r, c, g: (g, c),
                registers=False,
                memory="private",
            )
            .parallel(k.b)
            .with_host_isa()
        ),
    )


def _spec_t2e_radial_fast(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = taylor_t2e_radial_cpu_kernel.specialize(T_val_c=dt, T_mat_c=dt, T_out_c=dt)
    return k, lambda s: s.parallel(k.b).simd(k.c1).with_host_isa()


def _spec_t2e_azimuthal_tiled(dt: np.dtype[Any], tile_b: int = 8) -> tuple[Any, Any]:
    k = taylor_t2e_azimuthal_tiled_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt, tile_b=int(tile_b)
    )
    return (
        k,
        lambda s: (
            s.assume(k.n_ch_ev_c <= 64)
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
        ),
    )


def _spec_e2t_azimuthal_tiled(dt: np.dtype[Any], tile_b: int = 8) -> tuple[Any, Any]:
    k = taylor_e2t_azimuthal_tiled_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt, tile_b=int(tile_b), max_m=32
    )
    return k, lambda s: s.parallel(k.g).simd(k.bi).simd(k.bi2).with_host_isa()


def _spec_t2e_azimuthal(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = taylor_t2e_azimuthal_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_t2e_azimuthal_ring(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = taylor_t2e_azimuthal_ring_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_e2e_sep(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = taylor_e2e_sep_csr_cpu_kernel.specialize(T_val_c=dt, T_mat_c=dt, T_out_c=dt)
    return k, lambda s: s.parallel(k.t).simd(k.mu).with_host_isa()


def _spec_e2e_precomp(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = taylor_e2e_precomp_csr_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return k, lambda s: s.parallel(k.t).simd(k.mu).with_host_isa()


def _spec_e2e_precomp_fp16() -> tuple[Any, Any]:
    k = taylor_e2e_precomp_fp16_csr_cpu_kernel
    return k, lambda s: s.parallel(k.t).simd(k.mu).with_host_isa()


def _spec_e2e_bih_precomp(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = taylor_e2e_biharmonic_precomp_csr_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return k, lambda s: s.parallel(k.t).simd(k.mu).with_host_isa()


def _spec_e2e_sep_fp16() -> tuple[Any, Any]:
    k = taylor_e2e_sep_fp16_csr_cpu_kernel
    return k, lambda s: s.parallel(k.t).simd(k.mu).with_host_isa()


def _spec_e2e_bih_sep(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = taylor_e2e_biharmonic_sep_csr_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return k, lambda s: s.parallel(k.t).simd(k.mu).with_host_isa()


def _spec_bih_monopole(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = taylor_biharmonic_monopole_csr_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt
    )
    return k, lambda s: s.parallel(k.t).with_host_isa()


def _spec_e2e_merge(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = taylor_e2e_merge_cpu_kernel.specialize(T_val_c=dt, T_mat_c=dt, T_out_c=dt)
    return k, lambda s: s.parallel(k.sl).simd(k.mu).with_host_isa()


def _spec_e2e_split_z(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = taylor_e2e_split_z_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return k, lambda s: s.parallel(k.t).simd(k.mu).with_host_isa()


def _spec_e2e_split_y(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = taylor_e2e_split_y_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return k, lambda s: s.parallel(k.t).simd(k.mu).with_host_isa()


def _spec_e2t_azimuthal(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = taylor_e2t_azimuthal_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return k, lambda s: s.parallel(k.b).simd(k.m).with_host_isa()


def _spec_e2t_azimuthal_ring(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = taylor_e2t_azimuthal_ring_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_e2t_radial(dt: np.dtype[Any], biharmonic: bool) -> tuple[Any, Any]:
    base_k = (
        taylor_e2t_biharmonic_radial_horner_kernel
        if biharmonic
        else taylor_e2t_radial_horner_kernel
    )
    k = base_k.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        k,
        lambda s: (
            s.assume(k.n_m <= 32)
            .contract(
                k.lp,
                lambda b, j, r, mi: mi,
                registers=False,
                memory="private",
            )
            .parallel(k.b)
            .with_host_isa()
        ),
    )


def _spec_e2t_radial_fast(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = taylor_e2t_radial_cpu_kernel.specialize(T_val_c=dt, T_mat_c=dt, T_out_c=dt)
    return k, lambda s: s.parallel(k.b).simd(k.mi).with_host_isa()


def _spec_dense_matvec(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    k = taylor_dense_matvec_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt, accumulate=bool(accumulate)
    )
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_dense_matvec_complex(
    dt: np.dtype[Any], accumulate: bool
) -> tuple[Any, Any]:
    k = taylor_dense_matvec_complex_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt, accumulate=bool(accumulate)
    )
    return k, lambda s: s.parallel(k.b).simd(k.r).with_host_isa()


def _spec_svd_m2l(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = taylor_svd_m2l_csr_cpu_kernel.specialize(T_val_c=dt, T_mat_c=dt, T_out_c=dt)
    return k, lambda s: s.parallel(k.t).simd(k.ro).with_host_isa()


def _spec_svd_m2l_complex(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = taylor_svd_m2l_complex_csr_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return k, lambda s: s.parallel(k.t).simd(k.ro).with_host_isa()


def _spec_list34(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    acc = bool(accumulate)
    k = taylor_list34_csr_cpu_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt, accumulate=acc
    )
    return k, lambda s: s.parallel(k.t).simd(k.r if acc else k.r[1]).with_host_isa()


def _spec_gather_weights(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = taylor_gather_box_weights_kernel.specialize(T_val=dt, T_out=dt)
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_scatter_pot(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = taylor_scatter_box_pot_kernel.specialize(T_val=dt, T_out=dt)
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_bessel_wigner_axpy(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    k = taylor_bessel_wigner_axpy_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt, accumulate=bool(accumulate)
    )
    return k, lambda s: s.parallel(k.b).simd(k.r).with_host_isa()


def _spec_bessel_m2e_radial_tiled(
    dt: np.dtype[Any], tile_b: int = 8
) -> tuple[Any, Any]:
    k = taylor_bessel_m2e_radial_tiled_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt, tile_b=int(tile_b)
    )
    return k, lambda s: s.parallel(k.g).simd(k.bi).simd(k.bi2).with_host_isa()


def _spec_bessel_m2e_azimuthal_tiled(
    dt: np.dtype[Any], tile_b: int = 8
) -> tuple[Any, Any]:
    k = taylor_bessel_m2e_azimuthal_tiled_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt, tile_b=int(tile_b)
    )
    return k, lambda s: s.parallel(k.g).simd(k.bi).simd(k.bi2).with_host_isa()


def _spec_bessel_e2l_azimuthal_tiled(
    dt: np.dtype[Any], tile_b: int = 8
) -> tuple[Any, Any]:
    k = taylor_bessel_e2l_azimuthal_tiled_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt, tile_b=int(tile_b)
    )
    return k, lambda s: s.parallel(k.g).simd(k.bi).simd(k.bi2).with_host_isa()


def _spec_bessel_e2l_radial_tiled(
    dt: np.dtype[Any], accumulate: bool, tile_b: int = 8
) -> tuple[Any, Any]:
    k = taylor_bessel_e2l_radial_tiled_cpu_kernel.specialize(
        T_val_c=dt,
        T_mat_c=dt,
        T_out_c=dt,
        tile_b=int(tile_b),
        accumulate=bool(accumulate),
    )
    return k, lambda s: s.parallel(k.g).simd(k.bi).simd(k.bi2).with_host_isa()


def _spec_rsr_cyclic_m2m(dt: np.dtype[Any], tile_p: int = 8) -> tuple[Any, Any]:
    k = taylor_rsr_cyclic_m2m_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt, tile_p=int(tile_p)
    )
    return k, lambda s: s.parallel(k.g).with_host_isa()


def _spec_rsr_cyclic_l2l(dt: np.dtype[Any], tile_p: int = 8) -> tuple[Any, Any]:
    k = taylor_rsr_cyclic_l2l_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt, tile_p=int(tile_p)
    )
    return k, lambda s: s.parallel(k.g).with_host_isa()


def _sched_from_spec(spec: tuple[Any, Any]) -> Schedule:
    k, fn = spec
    return fn(Schedule(k, target="c"))


def _compile_from_spec(spec: tuple[Any, Any]) -> NativeCKernel:
    k, fn = spec
    return compile_native_c_kernel(k, fn)


def all_taylor_native_c_schedules(
    dtype: Any = np.float64,
) -> tuple[Schedule, ...]:
    """Return every Native-C ``Schedule`` used by :mod:`taylor_m2l` for ISL gates."""
    from volumential.fmm.taylor_m2l._helmholtz_exp import (
        all_helmholtz_prop_native_c_schedules,
    )

    dt = np.dtype(dtype)
    prop_scheds = tuple(s for _, s in all_helmholtz_prop_native_c_schedules(dt))
    specs = (
        _spec_p2m(dt),
        _spec_octant_wh_fwd(dt),
        _spec_m2m_wh(dt, False),
        _spec_m2m_wh(dt, True),
        _spec_l2l_wh(dt),
        _spec_octant_wh_bwd(dt),
        _spec_l2p(dt, False),
        _spec_l2p(dt, True),
        _spec_l2p_contig(dt, False),
        _spec_l2p_contig(dt, True),
        _spec_p2m_contig(dt),
        _spec_scatter_pot_ow(dt),
        _spec_sparse_apply(dt, False),
        _spec_sparse_apply(dt, True),
        _spec_t2e_radial(dt, False),
        _spec_t2e_radial(dt, True),
        _spec_t2e_radial_fast(dt),
        _spec_t2e_bessel_radial(dt),
        _spec_t2e_azimuthal(dt),
        _spec_t2e_azimuthal_ring(dt),
        _spec_t2e_azimuthal_tiled(dt, 8),
        _spec_e2e_sep(dt),
        _spec_e2e_sep_fp16(),
        _spec_e2e_bih_sep(dt),
        _spec_e2e_precomp(dt),
        _spec_e2e_precomp_fp16(),
        _spec_e2e_bih_precomp(dt),
        _spec_bih_monopole(dt),
        _spec_e2e_merge(dt),
        _spec_e2e_split_z(dt),
        _spec_e2e_split_y(dt),
        _spec_e2t_azimuthal(dt),
        _spec_e2t_azimuthal_ring(dt),
        _spec_e2t_azimuthal_tiled(dt, 8),
        _spec_e2t_radial(dt, False),
        _spec_e2t_radial(dt, True),
        _spec_e2t_radial_fast(dt),
        _spec_e2t_bessel_radial(dt, False),
        _spec_e2t_bessel_radial(dt, True),
        _spec_dense_matvec(dt, False),
        _spec_dense_matvec(dt, True),
        _spec_dense_matvec_complex(dt, False),
        _spec_dense_matvec_complex(dt, True),
        _spec_svd_m2l(dt),
        _spec_svd_m2l_complex(dt),
        _spec_list34(dt, False),
        _spec_list34(dt, True),
        _spec_gather_weights(dt),
        _spec_scatter_pot(dt),
    )
    tail_specs = (
        _spec_bessel_wigner_axpy(dt, False),
        _spec_bessel_wigner_axpy(dt, True),
        _spec_bessel_m2e_radial_tiled(dt, 8),
        _spec_bessel_m2e_azimuthal_tiled(dt, 8),
        _spec_bessel_e2l_azimuthal_tiled(dt, 8),
        _spec_bessel_e2l_radial_tiled(dt, False, 8),
        _spec_bessel_e2l_radial_tiled(dt, True, 8),
        _spec_rsr_cyclic_m2m(dt, 8),
        _spec_rsr_cyclic_m2m(dt, 1),
        _spec_rsr_cyclic_l2l(dt, 8),
        _spec_rsr_cyclic_l2l(dt, 1),
    )
    return (
        *(_sched_from_spec(sp) for sp in specs),
        *prop_scheds,
        *(_sched_from_spec(sp) for sp in tail_specs),
    )


@lru_cache(maxsize=8)
def _p2m_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_p2m(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _octant_wh_fwd_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_octant_wh_fwd(np.dtype(dt_str)))


@lru_cache(maxsize=16)
def _m2m_wh_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return _compile_from_spec(_spec_m2m_wh(np.dtype(dt_str), bool(accumulate)))


@lru_cache(maxsize=8)
def _l2l_wh_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_l2l_wh(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _octant_wh_bwd_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_octant_wh_bwd(np.dtype(dt_str)))


@lru_cache(maxsize=16)
def _l2p_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return _compile_from_spec(_spec_l2p(np.dtype(dt_str), bool(accumulate)))


@lru_cache(maxsize=16)
def _l2p_contig_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return _compile_from_spec(_spec_l2p_contig(np.dtype(dt_str), bool(accumulate)))


@lru_cache(maxsize=8)
def _p2m_contig_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_p2m_contig(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _scatter_pot_ow_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_scatter_pot_ow(np.dtype(dt_str)))


@lru_cache(maxsize=16)
def _sparse_apply_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return _compile_from_spec(_spec_sparse_apply(np.dtype(dt_str), bool(accumulate)))


@lru_cache(maxsize=8)
def _t2e_bessel_radial_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_t2e_bessel_radial(np.dtype(dt_str)))


@lru_cache(maxsize=16)
def _e2t_bessel_radial_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return _compile_from_spec(
        _spec_e2t_bessel_radial(np.dtype(dt_str), bool(accumulate))
    )


@lru_cache(maxsize=16)
def _t2e_radial_knl(dt_str: str, biharmonic: bool) -> NativeCKernel:
    return _compile_from_spec(_spec_t2e_radial(np.dtype(dt_str), bool(biharmonic)))


@lru_cache(maxsize=8)
def _t2e_radial_fast_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_t2e_radial_fast(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _t2e_azimuthal_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_t2e_azimuthal(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _t2e_azimuthal_ring_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_t2e_azimuthal_ring(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _t2e_azimuthal_tiled_knl(dt_str: str, tile_b: int = 8) -> NativeCKernel:
    return _compile_from_spec(
        _spec_t2e_azimuthal_tiled(np.dtype(dt_str), int(tile_b))
    )


@lru_cache(maxsize=8)
def _e2t_azimuthal_tiled_knl(dt_str: str, tile_b: int = 8) -> NativeCKernel:
    return _compile_from_spec(
        _spec_e2t_azimuthal_tiled(np.dtype(dt_str), int(tile_b))
    )


@lru_cache(maxsize=8)
def _e2e_sep_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_e2e_sep(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _e2e_precomp_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_e2e_precomp(np.dtype(dt_str)))


@lru_cache(maxsize=4)
def _e2e_precomp_fp16_knl() -> NativeCKernel:
    return _compile_from_spec(_spec_e2e_precomp_fp16())


@lru_cache(maxsize=8)
def _e2e_bih_precomp_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_e2e_bih_precomp(np.dtype(dt_str)))


@lru_cache(maxsize=4)
def _e2e_sep_fp16_knl() -> NativeCKernel:
    return _compile_from_spec(_spec_e2e_sep_fp16())


@lru_cache(maxsize=8)
def _e2e_bih_sep_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_e2e_bih_sep(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _bih_monopole_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_bih_monopole(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _e2e_merge_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_e2e_merge(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _e2e_split_z_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_e2e_split_z(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _e2e_split_y_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_e2e_split_y(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _e2t_azimuthal_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_e2t_azimuthal(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _e2t_azimuthal_ring_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_e2t_azimuthal_ring(np.dtype(dt_str)))


@lru_cache(maxsize=16)
def _e2t_radial_knl(dt_str: str, biharmonic: bool) -> NativeCKernel:
    return _compile_from_spec(_spec_e2t_radial(np.dtype(dt_str), bool(biharmonic)))


@lru_cache(maxsize=8)
def _e2t_radial_fast_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_e2t_radial_fast(np.dtype(dt_str)))


@lru_cache(maxsize=16)
def _dense_matvec_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return _compile_from_spec(_spec_dense_matvec(np.dtype(dt_str), bool(accumulate)))


@lru_cache(maxsize=16)
def _dense_matvec_complex_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return _compile_from_spec(
        _spec_dense_matvec_complex(np.dtype(dt_str), bool(accumulate))
    )


@lru_cache(maxsize=8)
def _svd_m2l_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_svd_m2l(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _svd_m2l_complex_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_svd_m2l_complex(np.dtype(dt_str)))


@lru_cache(maxsize=16)
def _list34_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return _compile_from_spec(_spec_list34(np.dtype(dt_str), bool(accumulate)))


@lru_cache(maxsize=8)
def _gather_weights_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_gather_weights(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _scatter_pot_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_scatter_pot(np.dtype(dt_str)))


@lru_cache(maxsize=16)
def _bessel_wigner_axpy_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return _compile_from_spec(
        _spec_bessel_wigner_axpy(np.dtype(dt_str), bool(accumulate))
    )


@lru_cache(maxsize=16)
def _bessel_m2e_rad_tiled_knl(dt_str: str, tile_b: int = 8) -> NativeCKernel:
    return _compile_from_spec(
        _spec_bessel_m2e_radial_tiled(np.dtype(dt_str), int(tile_b))
    )


@lru_cache(maxsize=16)
def _bessel_m2e_az_tiled_knl(dt_str: str, tile_b: int = 8) -> NativeCKernel:
    return _compile_from_spec(
        _spec_bessel_m2e_azimuthal_tiled(np.dtype(dt_str), int(tile_b))
    )


@lru_cache(maxsize=16)
def _bessel_e2l_az_tiled_knl(dt_str: str, tile_b: int = 8) -> NativeCKernel:
    return _compile_from_spec(
        _spec_bessel_e2l_azimuthal_tiled(np.dtype(dt_str), int(tile_b))
    )


@lru_cache(maxsize=16)
def _bessel_e2l_rad_tiled_knl(
    dt_str: str, accumulate: bool, tile_b: int = 8
) -> NativeCKernel:
    return _compile_from_spec(
        _spec_bessel_e2l_radial_tiled(
            np.dtype(dt_str), bool(accumulate), int(tile_b)
        )
    )


@lru_cache(maxsize=16)
def _rsr_cyclic_m2m_knl(dt_str: str, tile_p: int = 8) -> NativeCKernel:
    return _compile_from_spec(_spec_rsr_cyclic_m2m(np.dtype(dt_str), int(tile_p)))


@lru_cache(maxsize=16)
def _rsr_cyclic_l2l_knl(dt_str: str, tile_p: int = 8) -> NativeCKernel:
    return _compile_from_spec(_spec_rsr_cyclic_l2l(np.dtype(dt_str), int(tile_p)))


def clear_taylor_native_c_cache() -> None:
    """Clear all cached compiled Native-C schedules and operator caches in
    :mod:`taylor_m2l`.
    """
    import sys

    from volumential.fmm.taylor_m2l._helmholtz_exp import (
        clear_helmholtz_prop_caches,
    )

    for obj in list(globals().values()):
        if type(obj).__name__ == "_lru_cache_wrapper":
            obj.cache_clear()
    clear_helmholtz_prop_caches()
    for mod_name in (
        "volumential.fmm.taylor_m2l.recurrence_basis",
        "volumential.fmm.taylor_m2l.rsr_m2m",
        "volumential.fmm.taylor_m2l.legendre_basis",
        "volumential.fmm.taylor_m2l.operators",
        "volumential.fmm.pde_recurrence.compiled_kernels",
    ):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        for obj in list(vars(mod).values()):
            if type(obj).__name__ == "_lru_cache_wrapper":
                obj.cache_clear()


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
class _BesselOpsHost:
    """Host mirror of :class:`BesselLevelDeviceOps`."""

    ops: Any
    work_dtype: np.dtype[Any]
    w_ev0: np.ndarray
    w_od0: np.ndarray
    w_ev1: np.ndarray | None
    w_od1: np.ndarray | None
    idx_ev: np.ndarray
    idx_od: np.ndarray
    e2t_w0: np.ndarray
    e2t_w1: np.ndarray | None
    e2t_cs: np.ndarray
    e2t_m: np.ndarray
    e2t_pz_sgn: np.ndarray
    zero_mode: np.ndarray
    ring_of_mode: tuple[np.ndarray, ...]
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
    pre_val_by_axis: tuple[np.ndarray | None, ...]
    pre_col_by_axis: tuple[np.ndarray | None, ...]
    post_val_by_axis: tuple[np.ndarray | None, ...]
    post_col_by_axis: tuple[np.ndarray | None, ...]
    ring_mode_rows: tuple[Rows, ...]
    az_t2e_re_t: tuple[np.ndarray, ...]
    az_t2e_im_t: tuple[np.ndarray, ...]
    az_e2t_cos_re: tuple[np.ndarray, ...]
    az_e2t_cos_im: tuple[np.ndarray, ...]
    az_e2t_sin_re: tuple[np.ndarray, ...]
    az_e2t_sin_im: tuple[np.ndarray, ...]
    # Tiled AVX-512 parity-packed 3D SO(3) Bessel radial + azimuthal + AXPY tables
    can_use_tiled_3d: bool
    tiled_ev_id: Rows | None
    tiled_od_id: Rows | None
    tiled_ev_mode_flat: np.ndarray | None
    tiled_od_mode_flat: np.ndarray | None
    tiled_rad_ev_val0: np.ndarray | None
    tiled_rad_od_val0: np.ndarray | None
    tiled_rad_e2t_ev0: np.ndarray | None
    tiled_rad_e2t_od0: np.ndarray | None
    tiled_ch_re_idx: np.ndarray | None
    tiled_ch_im_idx: np.ndarray | None
    tiled_az_re_t: tuple[np.ndarray, ...]
    tiled_az_im_t: tuple[np.ndarray, ...]
    tiled_az_adj_re_t: tuple[np.ndarray, ...]
    tiled_az_adj_im_t: tuple[np.ndarray, ...]
    pre_val_axpy_by_axis: tuple[np.ndarray | None, ...]
    pre_col_axpy_by_axis: tuple[np.ndarray | None, ...]
    post_val_axpy_by_axis: tuple[np.ndarray | None, ...]
    post_col_axpy_by_axis: tuple[np.ndarray | None, ...]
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
    bessel_ops: _BesselOpsHost | None = None


@dataclass(frozen=True)
class _RSROpsHost:
    """Host mirror of cyclic :class:`RSROperators` cast to ``work_dtype`` with
    Loopty :class:`Rows` CSR views."""

    n_modes_mid: int
    wm_col: Rows
    wm_val: Rows
    wm_t_col: Rows
    wm_t_val: Rows
    wp_col: Rows
    wp_val: Rows
    wp_t_col: Rows
    wp_t_val: Rows
    t1_col: Rows
    t1_val: Rows
    t1_l2l_ev_col: Rows
    t1_l2l_ev_val: Rows
    t1_l2l_od_col: Rows
    t1_l2l_od_val: Rows
    t2_col: Rows
    t2_val: Rows
    t2_l2l_ev_col: Rows
    t2_l2l_ev_val: Rows
    t2_l2l_od_col: Rows
    t2_l2l_od_val: Rows
    t3_col: Rows
    t3_val: Rows
    t3_l2l_ev_col: Rows
    t3_l2l_ev_val: Rows
    t3_l2l_od_col: Rows
    t3_l2l_od_val: Rows
    ch_sz: np.ndarray
    mid_sz: np.ndarray
    mid_pz: np.ndarray
    par_pz: np.ndarray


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
    par_xor: np.ndarray | None = None
    rsr_ops: _RSROpsHost | None = None
    grp_child_dst_bulk8: Rows | None = None
    grp_child_bi_bulk8: Rows | None = None
    grp_child_oct_bulk8: Rows | None = None
    grp_child_dst_tail1: Rows | None = None
    grp_child_bi_tail1: Rows | None = None
    grp_child_oct_tail1: Rows | None = None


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
        az_t2e_od_list.append(np.ascontiguousarray(az_im[:, odd_ch_idx].T, dtype=dt))
        az_e2t_c_ev_list.append(
            np.ascontiguousarray(c_re[:, even_m_idx].T, dtype=dt)
        )
        az_e2t_s_ev_list.append(
            np.ascontiguousarray(s_re[:, even_m_idx].T, dtype=dt)
        )
        az_e2t_c_od_list.append(np.ascontiguousarray(c_im[:, odd_m_idx].T, dtype=dt))
        az_e2t_s_od_list.append(np.ascontiguousarray(s_im[:, odd_m_idx].T, dtype=dt))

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
            lp_64[:, r_i - 1, :] * lam_pows_64[1, :, None] * r_valid_64[r_i, None, :]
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


def _mirror_bessel_ops(queue: Any, bdev: Any) -> _BesselOpsHost:
    cached = getattr(bdev, "_native_c_host", None)
    if cached is not None:
        return cached
    ops = bdev.ops
    rule = ops.rule
    dt = np.dtype(bdev.work_dtype)
    d = len(bdev.ring_of_mode_dev)
    n_m = int(ops.n_m)
    m_arr = np.arange(n_m, dtype=np.int64)
    even_mask = (m_arr & 1) == 0
    odd_mask = ~even_mask

    rm_rows_list: list[Rows] = []
    t2e_re_list: list[np.ndarray] = []
    t2e_im_list: list[np.ndarray] = []
    e2t_cre_list: list[np.ndarray] = []
    e2t_cim_list: list[np.ndarray] = []
    e2t_sre_list: list[np.ndarray] = []
    e2t_sim_list: list[np.ndarray] = []

    for ax in range(d):
        n_exp_ax = int(rule.mode_counts_by_axis[ax])
        starts_ax = np.ascontiguousarray(
            rule.ring_starts_by_axis[ax], dtype=np.int32
        )
        rm_rows_list.append(
            Rows(np.arange(n_exp_ax, dtype=np.int32), offsets=starts_ax)
        )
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

    w_ev0_h = _h_arr(queue, bdev.w_ev0_dev)
    w_od0_h = _h_arr(queue, bdev.w_od0_dev)
    idx_ev_h = _h_arr(queue, bdev.idx_ev_dev)
    idx_od_h = _h_arr(queue, bdev.idx_od_dev)
    e2t_w0_h = _h_arr(queue, bdev.e2t_w0_dev)
    e2t_cs_h = _h_arr(queue, bdev.e2t_cs_dev)
    e2t_m_h = _h_arr(queue, bdev.e2t_m_dev)
    e2t_pz_sgn_h = _h_arr(queue, bdev.e2t_pz_sgn_dev)
    pre_v_list = tuple(
        _h_arr(queue, a) if a is not None else None for a in bdev.pre_val_dev_by_axis
    )
    pre_c_list = tuple(
        _h_arr(queue, a) if a is not None else None for a in bdev.pre_col_dev_by_axis
    )
    post_v_list = tuple(
        _h_arr(queue, a) if a is not None else None
        for a in bdev.post_val_dev_by_axis
    )
    post_c_list = tuple(
        _h_arr(queue, a) if a is not None else None
        for a in bdev.post_col_dev_by_axis
    )
    # pre_v_list / post_v_list are already packed as (k_bw, n_modes) unit-stride
    pre_v_axpy = pre_v_list
    pre_c_axpy = pre_c_list
    post_v_axpy = post_v_list
    post_c_axpy = post_c_list

    # Build zero-transpose tile_b=8 parity-packed tables for 3D 2nd-order L_z Bessel
    can_tiled = bool(
        d == 3
        and int(ops.n_gamma) == 2
        and bool(ops.use_lz_decoupling)
        and int(e2t_w0_h.shape[0]) == 1
        and int(e2t_w0_h.shape[2]) > 1
    )
    tiled_ev_id: Rows | None = None
    tiled_od_id: Rows | None = None
    tiled_ev_flat: np.ndarray | None = None
    tiled_od_flat: np.ndarray | None = None
    tiled_rad_ev0: np.ndarray | None = None
    tiled_rad_od0: np.ndarray | None = None
    tiled_e2t_ev0: np.ndarray | None = None
    tiled_e2t_od0: np.ndarray | None = None
    tiled_ch_re: np.ndarray | None = None
    tiled_ch_im: np.ndarray | None = None
    tiled_az_re: list[np.ndarray] = []
    tiled_az_im: list[np.ndarray] = []
    tiled_az_adj_re: list[np.ndarray] = []
    tiled_az_adj_im: list[np.ndarray] = []

    if can_tiled:
        n_ch_p = 2 * n_m
        n_modes_b = int(e2t_w0_h.shape[2])
        mode_ch = e2t_cs_h[0].astype(np.int64) * n_m + e2t_m_h[0].astype(np.int64)
        ev_offs = np.zeros(n_ch_p + 1, dtype=np.int32)
        od_offs = np.zeros(n_ch_p + 1, dtype=np.int32)
        ev_modes: list[int] = []
        od_modes: list[int] = []
        ev_t2e_cols: list[np.ndarray] = []
        od_t2e_cols: list[np.ndarray] = []
        ev_e2t_cols: list[np.ndarray] = []
        od_e2t_cols: list[np.ndarray] = []

        # Map (r, c) -> mode mu in idx_ev_h / idx_od_h for exact weight lookup
        for c in range(n_ch_p):
            ev_map = {
                int(idx_ev_h[r, c]): r
                for r in range(idx_ev_h.shape[0])
                if float(np.max(np.abs(w_ev0_h[r, :, c]))) > 0.0
            }
            od_map = {
                int(idx_od_h[r, c]): r
                for r in range(idx_od_h.shape[0])
                if float(np.max(np.abs(w_od0_h[r, :, c]))) > 0.0
            }
            for mu in range(n_modes_b):
                if int(mode_ch[mu]) != c:
                    continue
                if float(e2t_pz_sgn_h[mu]) > 0.0:
                    r_slot = ev_map.get(mu)
                    if r_slot is not None:
                        ev_modes.append(mu)
                        ev_t2e_cols.append(w_ev0_h[r_slot, :, c])
                        ev_e2t_cols.append(e2t_w0_h[0, :, mu])
                else:
                    r_slot = od_map.get(mu)
                    if r_slot is not None:
                        od_modes.append(mu)
                        od_t2e_cols.append(w_od0_h[r_slot, :, c])
                        od_e2t_cols.append(e2t_w0_h[0, :, mu])
            ev_offs[c + 1] = len(ev_modes)
            od_offs[c + 1] = len(od_modes)

        if (
            len(ev_modes) == 0
            or len(od_modes) == 0
            or (len(ev_modes) + len(od_modes) != n_modes_b)
        ):
            can_tiled = False
        else:
            tiled_ev_id = Rows(
                np.arange(len(ev_modes), dtype=np.int32), offsets=ev_offs
            )
            tiled_od_id = Rows(
                np.arange(len(od_modes), dtype=np.int32), offsets=od_offs
            )
            tiled_ev_flat = np.ascontiguousarray(ev_modes, dtype=np.int32)
            tiled_od_flat = np.ascontiguousarray(od_modes, dtype=np.int32)
            tiled_rad_ev0 = np.ascontiguousarray(
                np.stack(ev_t2e_cols, axis=1), dtype=dt
            )
            tiled_rad_od0 = np.ascontiguousarray(
                np.stack(od_t2e_cols, axis=1), dtype=dt
            )
            tiled_e2t_ev0 = np.ascontiguousarray(
                np.stack(ev_e2t_cols, axis=1), dtype=dt
            )
            tiled_e2t_od0 = np.ascontiguousarray(
                np.stack(od_e2t_cols, axis=1), dtype=dt
            )
            ch_re = [
                cs * n_m + m
                for cs in (0, 1)
                for m in range(n_m)
                if (m & 1) == 0 and not (cs == 1 and m == 0)
            ]
            ch_im = [
                cs * n_m + m for cs in (0, 1) for m in range(n_m) if (m & 1) == 1
            ]
            if not ch_re or not ch_im:
                can_tiled = False
            else:
                tiled_ch_re = np.ascontiguousarray(ch_re, dtype=np.int32)
                tiled_ch_im = np.ascontiguousarray(ch_im, dtype=np.int32)
                for ax in range(d):
                    tiled_az_re.append(
                        np.ascontiguousarray(t2e_re_list[ax][:, ch_re], dtype=dt)
                    )
                    tiled_az_im.append(
                        np.ascontiguousarray(t2e_im_list[ax][:, ch_im], dtype=dt)
                    )
                    n_exp_ax = int(t2e_re_list[ax].shape[0])
                    adj_re = np.empty((n_exp_ax, len(ch_re)), dtype=dt)
                    for i_c, ch_id in enumerate(ch_re):
                        cs_i, m_i = divmod(ch_id, n_m)
                        adj_re[:, i_c] = (
                            e2t_cre_list[ax][:, m_i]
                            if cs_i == 0
                            else e2t_sre_list[ax][:, m_i]
                        )
                    adj_im = np.empty((n_exp_ax, len(ch_im)), dtype=dt)
                    for i_c, ch_id in enumerate(ch_im):
                        cs_i, m_i = divmod(ch_id, n_m)
                        adj_im[:, i_c] = (
                            e2t_cim_list[ax][:, m_i]
                            if cs_i == 0
                            else e2t_sim_list[ax][:, m_i]
                        )
                    tiled_az_adj_re.append(np.ascontiguousarray(adj_re, dtype=dt))
                    tiled_az_adj_im.append(np.ascontiguousarray(adj_im, dtype=dt))

    dec_pow_t = tuple(_h_arr(queue, a) for a in bdev.dec_pow_dev)
    u_re_pow_t = tuple(_h_arr(queue, a) for a in bdev.u_re_pow_dev)
    u_im_pow_t = tuple(_h_arr(queue, a) for a in bdev.u_im_pow_dev)
    v_re_pow_t = tuple(_h_arr(queue, a) for a in bdev.v_re_pow_dev)
    v_im_pow_t = tuple(_h_arr(queue, a) for a in bdev.v_im_pow_dev)
    cid_du_abs_t = tuple(_h_arr(queue, a) for a in bdev.cid_du_abs_dev)
    cid_du_sgn_t = tuple(_h_arr(queue, a) for a in bdev.cid_du_sgn_dev)
    cid_dv_abs_t = tuple(_h_arr(queue, a) for a in bdev.cid_dv_abs_dev)
    cid_dv_sgn_t = tuple(_h_arr(queue, a) for a in bdev.cid_dv_sgn_dev)
    cid_dd3_t = tuple(_h_arr(queue, a) for a in bdev.cid_dd3_dev)
    cone_phi_re_l: list[np.ndarray] = []
    cone_phi_im_l: list[np.ndarray] = []
    for cid_i in range(2 * d):
        ax_i = cid_i // 2
        pr, pi = _precompute_e2e_phi(
            dec_pow_t[ax_i],
            u_re_pow_t[ax_i],
            u_im_pow_t[ax_i],
            v_re_pow_t[ax_i],
            v_im_pow_t[ax_i],
            cid_du_abs_t[cid_i],
            cid_du_sgn_t[cid_i],
            cid_dv_abs_t[cid_i],
            cid_dv_sgn_t[cid_i],
            cid_dd3_t[cid_i],
            dt,
        )
        cone_phi_re_l.append(pr)
        cone_phi_im_l.append(pi)

    host = _BesselOpsHost(
        ops=ops,
        work_dtype=dt,
        w_ev0=w_ev0_h,
        w_od0=w_od0_h,
        w_ev1=_h_arr(queue, bdev.w_ev1_dev) if bdev.w_ev1_dev is not None else None,
        w_od1=_h_arr(queue, bdev.w_od1_dev) if bdev.w_od1_dev is not None else None,
        idx_ev=idx_ev_h,
        idx_od=idx_od_h,
        e2t_w0=e2t_w0_h,
        e2t_w1=(
            _h_arr(queue, bdev.e2t_w1_dev) if bdev.e2t_w1_dev is not None else None
        ),
        e2t_cs=e2t_cs_h,
        e2t_m=e2t_m_h,
        e2t_pz_sgn=e2t_pz_sgn_h,
        zero_mode=_h_arr(queue, bdev.zero_mode_dev),
        ring_of_mode=tuple(_h_arr(queue, a) for a in bdev.ring_of_mode_dev),
        f_dd_pow=tuple(_h_arr(queue, a) for a in bdev.f_dd_pow_dev),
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
        pre_val_by_axis=pre_v_list,
        pre_col_by_axis=pre_c_list,
        post_val_by_axis=post_v_list,
        post_col_by_axis=post_c_list,
        ring_mode_rows=tuple(rm_rows_list),
        az_t2e_re_t=tuple(t2e_re_list),
        az_t2e_im_t=tuple(t2e_im_list),
        az_e2t_cos_re=tuple(e2t_cre_list),
        az_e2t_cos_im=tuple(e2t_cim_list),
        az_e2t_sin_re=tuple(e2t_sre_list),
        az_e2t_sin_im=tuple(e2t_sim_list),
        can_use_tiled_3d=can_tiled,
        tiled_ev_id=tiled_ev_id,
        tiled_od_id=tiled_od_id,
        tiled_ev_mode_flat=tiled_ev_flat,
        tiled_od_mode_flat=tiled_od_flat,
        tiled_rad_ev_val0=tiled_rad_ev0,
        tiled_rad_od_val0=tiled_rad_od0,
        tiled_rad_e2t_ev0=tiled_e2t_ev0,
        tiled_rad_e2t_od0=tiled_e2t_od0,
        tiled_ch_re_idx=tiled_ch_re,
        tiled_ch_im_idx=tiled_ch_im,
        tiled_az_re_t=tuple(tiled_az_re),
        tiled_az_im_t=tuple(tiled_az_im),
        tiled_az_adj_re_t=tuple(tiled_az_adj_re),
        tiled_az_adj_im_t=tuple(tiled_az_adj_im),
        pre_val_axpy_by_axis=pre_v_axpy,
        pre_col_axpy_by_axis=pre_c_axpy,
        post_val_axpy_by_axis=post_v_axpy,
        post_col_axpy_by_axis=post_c_axpy,
        cone_phi_re=tuple(cone_phi_re_l),
        cone_phi_im=tuple(cone_phi_im_l),
    )
    with contextlib.suppress(Exception):
        object.__setattr__(bdev, "_native_c_host", host)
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
    queue: Any, mz: Any, mh: _MonomialOpsHost | _BesselOpsHost | None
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
    queue: Any, my: Any, mh: _MonomialOpsHost | _BesselOpsHost | None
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
    bh = (
        _mirror_bessel_ops(queue, plan_lv.bessel_ops)
        if getattr(plan_lv, "bessel_ops", None) is not None
        else None
    )
    exp_ops = mh if mh is not None else bh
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
            _mirror_merge_z(queue, plan_lv.merge_z[0], exp_ops),
            _mirror_merge_z(queue, plan_lv.merge_z[1], exp_ops),
        ),
        merge_y=(
            _mirror_merge_y(queue, plan_lv.merge_y[0], exp_ops),
            _mirror_merge_y(queue, plan_lv.merge_y[1], exp_ops),
        ),
        bessel_ops=bh,
    )
    with contextlib.suppress(Exception):
        object.__setattr__(plan_lv, "_native_c_host", host)
    return host


def _mirror_rsr_ops(rsr: Any, dt: np.dtype[Any]) -> _RSROpsHost:
    """Cast cyclic :class:`RSROperators` tables to *dt* and wrap CSR arrays
    in :class:`Rows`."""
    cache = getattr(rsr, "_native_c_host_by_dt", None)
    if isinstance(cache, dict) and dt.str in cache:
        return cache[dt.str]

    def _rows_pair(
        offs: np.ndarray, cols: np.ndarray, vals: np.ndarray
    ) -> tuple[Rows, Rows]:
        offs_c = np.ascontiguousarray(offs, dtype=np.int32)
        cols_c = np.ascontiguousarray(cols, dtype=np.int32)
        vals_c = np.ascontiguousarray(vals, dtype=dt)
        return Rows(cols_c, offsets=offs_c), Rows(vals_c, offsets=offs_c)

    wm_col, wm_val = _rows_pair(rsr.wm_offs, rsr.wm_cols, rsr.wm_vals)
    wm_t_col, wm_t_val = _rows_pair(rsr.wm_t_offs, rsr.wm_t_cols, rsr.wm_t_vals)
    wp_col, wp_val = _rows_pair(rsr.wp_offs, rsr.wp_cols, rsr.wp_vals)
    wp_t_col, wp_t_val = _rows_pair(rsr.wp_t_offs, rsr.wp_t_cols, rsr.wp_t_vals)
    t1_col, t1_val = _rows_pair(rsr.t1_m2m_offs, rsr.t1_m2m_cols, rsr.t1_m2m_vals)
    t1e_col, t1e_val = _rows_pair(
        rsr.t1_l2l_ev_offs, rsr.t1_l2l_ev_cols, rsr.t1_l2l_ev_vals
    )
    t1o_col, t1o_val = _rows_pair(
        rsr.t1_l2l_od_offs, rsr.t1_l2l_od_cols, rsr.t1_l2l_od_vals
    )
    t2_col, t2_val = _rows_pair(rsr.t2_m2m_offs, rsr.t2_m2m_cols, rsr.t2_m2m_vals)
    t2e_col, t2e_val = _rows_pair(
        rsr.t2_l2l_ev_offs, rsr.t2_l2l_ev_cols, rsr.t2_l2l_ev_vals
    )
    t2o_col, t2o_val = _rows_pair(
        rsr.t2_l2l_od_offs, rsr.t2_l2l_od_cols, rsr.t2_l2l_od_vals
    )
    t3_col, t3_val = _rows_pair(rsr.t3_m2m_offs, rsr.t3_m2m_cols, rsr.t3_m2m_vals)
    t3e_col, t3e_val = _rows_pair(
        rsr.t3_l2l_ev_offs, rsr.t3_l2l_ev_cols, rsr.t3_l2l_ev_vals
    )
    t3o_col, t3o_val = _rows_pair(
        rsr.t3_l2l_od_offs, rsr.t3_l2l_od_cols, rsr.t3_l2l_od_vals
    )

    host = _RSROpsHost(
        n_modes_mid=int(rsr.basis_mid.n_modes),
        wm_col=wm_col,
        wm_val=wm_val,
        wm_t_col=wm_t_col,
        wm_t_val=wm_t_val,
        wp_col=wp_col,
        wp_val=wp_val,
        wp_t_col=wp_t_col,
        wp_t_val=wp_t_val,
        t1_col=t1_col,
        t1_val=t1_val,
        t1_l2l_ev_col=t1e_col,
        t1_l2l_ev_val=t1e_val,
        t1_l2l_od_col=t1o_col,
        t1_l2l_od_val=t1o_val,
        t2_col=t2_col,
        t2_val=t2_val,
        t2_l2l_ev_col=t2e_col,
        t2_l2l_ev_val=t2e_val,
        t2_l2l_od_col=t2o_col,
        t2_l2l_od_val=t2o_val,
        t3_col=t3_col,
        t3_val=t3_val,
        t3_l2l_ev_col=t3e_col,
        t3_l2l_ev_val=t3e_val,
        t3_l2l_od_col=t3o_col,
        t3_l2l_od_val=t3o_val,
        ch_sz=np.ascontiguousarray(rsr.ch_sz, dtype=dt),
        mid_sz=np.ascontiguousarray(rsr.mid_sz, dtype=dt),
        mid_pz=np.ascontiguousarray(rsr.mid_pz, dtype=np.int32),
        par_pz=np.ascontiguousarray(rsr.par_pz, dtype=np.int32),
    )
    with contextlib.suppress(Exception):
        if not isinstance(cache, dict):
            cache = {}
            object.__setattr__(rsr, "_native_c_host_by_dt", cache)
        cache[dt.str] = host
    return host


def _build_grp_child_scatter_rows(
    act_p: np.ndarray,
    act_o: np.ndarray,
    act_d: np.ndarray,
    p_start: int,
    p_end: int,
    tile_p: int,
) -> tuple[Rows, Rows, Rows]:
    """Build per-group ``(dst, bi, oct)`` ragged CSR scatter tables for parents
    in ``[p_start, p_end)`` grouped by ``tile_p``."""
    n_sub = int(p_end - p_start)
    n_g = n_sub // int(tile_p)
    mask = (act_p >= p_start) & (act_p < p_end)
    if np.any(mask):
        p_rel = act_p[mask] - p_start
        g_id = p_rel // int(tile_p)
        bi_id = (p_rel % int(tile_p)).astype(np.int32)
        oct_id = act_o[mask].astype(np.int32)
        dst_id = act_d[mask].astype(np.int32)
        order = np.argsort(g_id, kind="stable")
        g_s = g_id[order]
        counts = np.bincount(g_s, minlength=n_g).astype(np.int32)
        offs = np.zeros(n_g + 1, dtype=np.int32)
        np.cumsum(counts, out=offs[1:])
        return (
            Rows(np.ascontiguousarray(dst_id[order], dtype=np.int32), offsets=offs),
            Rows(np.ascontiguousarray(bi_id[order], dtype=np.int32), offsets=offs),
            Rows(np.ascontiguousarray(oct_id[order], dtype=np.int32), offsets=offs),
        )
    offs = np.zeros(n_g + 1, dtype=np.int32)
    empty = np.zeros(0, dtype=np.int32)
    return (
        Rows(empty, offsets=offs),
        Rows(empty, offsets=offs),
        Rows(empty, offsets=offs),
    )


def _mirror_hierarchy_plan(queue: Any, hplan: Any) -> _HierarchyHost:
    cached = getattr(hplan, "_native_c_host", None)
    if cached is not None:
        return cached
    child_valid = _h_arr(queue, hplan.child_valid_dev)
    rsr_raw = getattr(hplan, "rsr_ops", None)
    rsr_host = (
        _mirror_rsr_ops(rsr_raw, np.dtype(child_valid.dtype))
        if rsr_raw is not None
        else None
    )
    act_p = _h_arr(queue, hplan.active_child_parent_dev)
    act_o = _h_arr(queue, hplan.active_child_oct_dev)
    act_d = _h_arr(queue, hplan.active_child_dst_dev)
    n_par = int(hplan.n_parents)
    g_dst8 = g_bi8 = g_oct8 = None
    g_dst1 = g_bi1 = g_oct1 = None
    if rsr_host is not None and n_par > 0:
        n_bulk = (n_par // 8) * 8
        if n_bulk > 0:
            g_dst8, g_bi8, g_oct8 = _build_grp_child_scatter_rows(
                act_p, act_o, act_d, 0, n_bulk, 8
            )
        if n_bulk < n_par:
            g_dst1, g_bi1, g_oct1 = _build_grp_child_scatter_rows(
                act_p, act_o, act_d, n_bulk, n_par, 1
            )
    host = _HierarchyHost(
        parent_level=int(hplan.parent_level),
        child_level=int(hplan.child_level),
        n_parents=n_par,
        n_active_children=int(hplan.n_active_children),
        child_ids=_h_arr(queue, hplan.child_ids_dev),
        child_valid=child_valid,
        parent_local_ids=_h_arr(queue, hplan.parent_local_ids_dev),
        active_child_parent=act_p,
        active_child_oct=act_o,
        active_child_dst=act_d,
        t_m2m=_h_arr(queue, hplan.t_m2m_dev),
        t_l2l_val=_h_arr(queue, hplan.t_l2l_val_dev),
        t_l2l_row=_h_arr(queue, hplan.t_l2l_row_dev),
        par_xor=(
            _h_arr(queue, hplan.par_xor_dev)
            if getattr(hplan, "par_xor_dev", None) is not None
            else None
        ),
        rsr_ops=rsr_host,
        grp_child_dst_bulk8=g_dst8,
        grp_child_bi_bulk8=g_bi8,
        grp_child_oct_bulk8=g_oct8,
        grp_child_dst_tail1=g_dst1,
        grp_child_bi_tail1=g_bi1,
        grp_child_oct_tail1=g_oct1,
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
    calls: BoundCalls | None = None,
) -> None:
    """Execute precomputed-shift diagonal E2E (FP64, FP32, FP16) in Native-C."""
    on = call_directly if calls is None else calls.on
    if v_re.size == 0:
        return
    if use_fp16_storage:
        if calls is not None:
            calls.do_not_keep()
        wr_b, wr_s = per_box_rescale_native_c(w_re)
        wi_b, wi_s = per_box_rescale_native_c(w_im)
        on(_e2e_precomp_fp16_knl())(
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
    on(_e2e_precomp_knl(np.dtype(v_re.dtype).str))(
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


def _is_contiguous_range_idx(idx: np.ndarray) -> int | None:
    """Return start index if 1D *idx* equals ``arange(s0, s0 + len(idx))``."""
    n = int(idx.size)
    if n == 0:
        return 0
    s0 = int(idx[0])
    if int(idx[-1]) != s0 + n - 1:
        return None
    if n <= 2 or bool(np.array_equal(idx, np.arange(s0, s0 + n, dtype=idx.dtype))):
        return s0
    return None


def run_taylor_p2m_native_c(
    src_weights: np.ndarray,
    box_gidx: np.ndarray,
    p2m_mat: np.ndarray,
    dst_idx: np.ndarray,
    mpole: np.ndarray,
    *,
    p2m_mat_t: np.ndarray | None = None,
    scratch_pool: HostScratchPool | None = None,
    mode: str = "auto",
) -> None:
    """Run volume ``P2M`` on host NumPy buffers via chunked BLAS GEMM + Loopty
    OpenMP gather (or unit-stride transposed Loopty ``P2M`` for small levels).
    """
    if box_gidx.size == 0 or mpole.size == 0:
        return
    n_boxes = int(box_gidx.shape[0])
    n_q, n_modes = int(p2m_mat.shape[0]), int(p2m_mat.shape[1])
    dt = np.dtype(mpole.dtype)
    use_gemm = mode == "gemm" or (
        mode == "auto" and n_boxes >= 64 and n_q * n_modes >= 4096
    )
    if not use_gemm:
        mat_t = (
            p2m_mat_t
            if p2m_mat_t is not None
            else np.ascontiguousarray(p2m_mat.T, dtype=dt)
        )
        _p2m_contig_knl(dt.str)(
            src_weights=src_weights,
            box_gidx=box_gidx,
            p2m_mat_t=mat_t,
            dst_idx=dst_idx,
            mpole=mpole,
        )
        return

    b_chunk = min(n_boxes, max(128, min(1024, (1 << 19) // max(n_q, 1))))
    gather_knl = _gather_weights_knl(dt.str)
    w_buf = (
        scratch_pool.get("p2m_w_chunk", (b_chunk, n_q), dt)
        if scratch_pool is not None
        else np.empty((b_chunk, n_q), dtype=dt)
    )
    d0_contig = _is_contiguous_range_idx(dst_idx)
    mp_buf = (
        None
        if d0_contig is not None
        else (
            scratch_pool.get("p2m_mp_chunk", (b_chunk, n_modes), dt)
            if scratch_pool is not None
            else np.empty((b_chunk, n_modes), dtype=dt)
        )
    )
    for b0 in range(0, n_boxes, b_chunk):
        b1 = min(b0 + b_chunk, n_boxes)
        nb = b1 - b0
        w_view = w_buf[:nb]
        gather_knl(
            src_weights=src_weights,
            box_gidx=box_gidx[b0:b1],
            x_src=w_view,
        )
        if d0_contig is not None:
            np.matmul(
                w_view,
                p2m_mat,
                out=mpole[d0_contig + b0 : d0_contig + b1],
            )
        else:
            assert mp_buf is not None
            mp_view = mp_buf[:nb]
            np.matmul(w_view, p2m_mat, out=mp_view)
            mpole[dst_idx[b0:b1]] = mp_view


def run_taylor_m2m_native_c(
    queue: Any,
    hplan_dev: Any,
    wh_signs: np.ndarray,
    par_xor: np.ndarray,
    mp_child: np.ndarray,
    mp_parent: np.ndarray,
    scratch_pool: HostScratchPool,
    *,
    calls: BoundCalls | None = None,
) -> None:
    """Run :math:`2^d` orthant Walsh--Hadamard M2M on host NumPy buffers."""
    on = call_directly if calls is None else calls.on
    hplan = _mirror_hierarchy_plan(queue, hplan_dev)
    if hplan.n_parents == 0:
        return
    dt = np.dtype(mp_parent.dtype)
    n_orth = int(wh_signs.shape[0])
    n_modes_c = int(mp_child.shape[1])
    wh_buf = scratch_pool.get("wh_buf", (hplan.n_parents, n_orth, n_modes_c), dt)
    on(_octant_wh_fwd_knl(dt.str))(
        mpole_child=mp_child,
        child_ids=hplan.child_ids,
        child_valid=hplan.child_valid,
        wh_signs=wh_signs,
        wh_buf=wh_buf,
    )
    on(_m2m_wh_knl(dt.str, True))(
        wh_buf=wh_buf,
        t_m2m=hplan.t_m2m,
        par_xor=hplan.par_xor if hplan.par_xor is not None else par_xor,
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
    *,
    calls: BoundCalls | None = None,
) -> None:
    """Run :math:`2^d` orthant Walsh--Hadamard L2L on host NumPy buffers."""
    on = call_directly if calls is None else calls.on
    hplan = _mirror_hierarchy_plan(queue, hplan_dev)
    if hplan.n_parents == 0 or hplan.n_active_children == 0:
        return
    dt = np.dtype(loc_child.dtype)
    n_orth = int(wh_signs.shape[0])
    n_modes = int(loc_child.shape[1])
    wh_loc = scratch_pool.get("wh_loc", (hplan.n_parents, n_orth, n_modes), dt)
    on(_l2l_wh_knl(dt.str))(
        loc_parent=loc_parent,
        src_parent=hplan.parent_local_ids,
        t_l2l_val=hplan.t_l2l_val,
        t_l2l_row=hplan.t_l2l_row,
        wh_loc=wh_loc,
    )
    on(_octant_wh_bwd_knl(dt.str))(
        wh_loc=wh_loc,
        wh_signs=wh_signs,
        child_parent_idx=hplan.active_child_parent,
        child_oct=hplan.active_child_oct,
        child_dst=hplan.active_child_dst,
        loc_child=loc_child,
    )


def run_taylor_rsr_m2m_native_c(
    queue: Any,
    hplan_dev: Any,
    mp_child: np.ndarray,
    mp_parent: np.ndarray,
    scratch_pool: HostScratchPool,
    *,
    calls: BoundCalls | None = None,
) -> None:
    """Run single-kernel parent-tiled (``tile_p = 8``) AVX-512 Fused Cyclic
    ``8 -> 4 -> 2 -> 1`` ``C · T_z`` RSR M2M on host NumPy buffers (zero
    OpenCL launches, zero global intermediate buffers)."""
    on = call_directly if calls is None else calls.on
    _ = scratch_pool
    hplan = _mirror_hierarchy_plan(queue, hplan_dev)
    n_par = int(hplan.n_parents)
    if n_par == 0:
        return
    assert hplan.rsr_ops is not None
    rsr = hplan.rsr_ops
    dt_str = np.dtype(mp_parent.dtype).str

    n_g8 = n_par // 8
    n_bulk = n_g8 * 8
    if n_g8 > 0:
        on(_rsr_cyclic_m2m_knl(dt_str, 8))(
            mpole_child=mp_child,
            child_ids=hplan.child_ids[:n_bulk].reshape((n_g8, 8, 2, 2, 2)),
            child_valid=hplan.child_valid[:n_bulk].reshape((n_g8, 8, 2, 2, 2)),
            ch_sz=rsr.ch_sz,
            mid_sz=rsr.mid_sz,
            mid_pz=rsr.mid_pz,
            par_pz=rsr.par_pz,
            t1_col=rsr.t1_col,
            t1_val=rsr.t1_val,
            t2_col=rsr.t2_col,
            t2_val=rsr.t2_val,
            t3_col=rsr.t3_col,
            t3_val=rsr.t3_val,
            wm_t_col=rsr.wm_t_col,
            wm_t_val=rsr.wm_t_val,
            wp_t_col=rsr.wp_t_col,
            wp_t_val=rsr.wp_t_val,
            dst_parent=hplan.parent_local_ids[:n_bulk].reshape((n_g8, 8)),
            mpole_parent=mp_parent,
        )
    if n_bulk < n_par:
        n_tail = n_par - n_bulk
        on(_rsr_cyclic_m2m_knl(dt_str, 1))(
            mpole_child=mp_child,
            child_ids=hplan.child_ids[n_bulk:].reshape((n_tail, 1, 2, 2, 2)),
            child_valid=hplan.child_valid[n_bulk:].reshape((n_tail, 1, 2, 2, 2)),
            ch_sz=rsr.ch_sz,
            mid_sz=rsr.mid_sz,
            mid_pz=rsr.mid_pz,
            par_pz=rsr.par_pz,
            t1_col=rsr.t1_col,
            t1_val=rsr.t1_val,
            t2_col=rsr.t2_col,
            t2_val=rsr.t2_val,
            t3_col=rsr.t3_col,
            t3_val=rsr.t3_val,
            wm_t_col=rsr.wm_t_col,
            wm_t_val=rsr.wm_t_val,
            wp_t_col=rsr.wp_t_col,
            wp_t_val=rsr.wp_t_val,
            dst_parent=hplan.parent_local_ids[n_bulk:].reshape((n_tail, 1)),
            mpole_parent=mp_parent,
        )


def run_taylor_rsr_l2l_native_c(
    queue: Any,
    hplan_dev: Any,
    loc_parent: np.ndarray,
    loc_child: np.ndarray,
    scratch_pool: HostScratchPool,
    *,
    calls: BoundCalls | None = None,
) -> None:
    """Run single-kernel parent-tiled (``tile_p = 8``) AVX-512 Fused Cyclic
    ``1 -> 2 -> 4 -> 8`` ``C · T_z`` RSR L2L on host NumPy buffers (zero
    OpenCL launches, zero global intermediate buffers)."""
    on = call_directly if calls is None else calls.on
    _ = scratch_pool
    hplan = _mirror_hierarchy_plan(queue, hplan_dev)
    n_par = int(hplan.n_parents)
    if n_par == 0 or hplan.n_active_children == 0:
        return
    assert hplan.rsr_ops is not None
    rsr = hplan.rsr_ops
    dt_str = np.dtype(loc_child.dtype).str

    n_g8 = n_par // 8
    n_bulk = n_g8 * 8
    if (
        n_g8 > 0
        and hplan.grp_child_dst_bulk8 is not None
        and hplan.grp_child_bi_bulk8 is not None
        and hplan.grp_child_oct_bulk8 is not None
    ):
        on(_rsr_cyclic_l2l_knl(dt_str, 8))(
            loc_parent=loc_parent,
            src_parent=hplan.parent_local_ids[:n_bulk].reshape((n_g8, 8)),
            ch_sz=rsr.ch_sz,
            mid_sz=rsr.mid_sz,
            wp_col=rsr.wp_col,
            wp_val=rsr.wp_val,
            wm_col=rsr.wm_col,
            wm_val=rsr.wm_val,
            t3e_col=rsr.t3_l2l_ev_col,
            t3e_val=rsr.t3_l2l_ev_val,
            t3o_col=rsr.t3_l2l_od_col,
            t3o_val=rsr.t3_l2l_od_val,
            t2e_col=rsr.t2_l2l_ev_col,
            t2e_val=rsr.t2_l2l_ev_val,
            t2o_col=rsr.t2_l2l_od_col,
            t2o_val=rsr.t2_l2l_od_val,
            t1e_col=rsr.t1_l2l_ev_col,
            t1e_val=rsr.t1_l2l_ev_val,
            t1o_col=rsr.t1_l2l_od_col,
            t1o_val=rsr.t1_l2l_od_val,
            grp_child_dst=hplan.grp_child_dst_bulk8,
            grp_child_bi=hplan.grp_child_bi_bulk8,
            grp_child_oct=hplan.grp_child_oct_bulk8,
            loc_child=loc_child,
        )
    if (
        n_bulk < n_par
        and hplan.grp_child_dst_tail1 is not None
        and hplan.grp_child_bi_tail1 is not None
        and hplan.grp_child_oct_tail1 is not None
    ):
        n_tail = n_par - n_bulk
        on(_rsr_cyclic_l2l_knl(dt_str, 1))(
            loc_parent=loc_parent,
            src_parent=hplan.parent_local_ids[n_bulk:].reshape((n_tail, 1)),
            ch_sz=rsr.ch_sz,
            mid_sz=rsr.mid_sz,
            wp_col=rsr.wp_col,
            wp_val=rsr.wp_val,
            wm_col=rsr.wm_col,
            wm_val=rsr.wm_val,
            t3e_col=rsr.t3_l2l_ev_col,
            t3e_val=rsr.t3_l2l_ev_val,
            t3o_col=rsr.t3_l2l_od_col,
            t3o_val=rsr.t3_l2l_od_val,
            t2e_col=rsr.t2_l2l_ev_col,
            t2e_val=rsr.t2_l2l_ev_val,
            t2o_col=rsr.t2_l2l_od_col,
            t2o_val=rsr.t2_l2l_od_val,
            t1e_col=rsr.t1_l2l_ev_col,
            t1e_val=rsr.t1_l2l_ev_val,
            t1o_col=rsr.t1_l2l_od_col,
            t1o_val=rsr.t1_l2l_od_val,
            grp_child_dst=hplan.grp_child_dst_tail1,
            grp_child_bi=hplan.grp_child_bi_tail1,
            grp_child_oct=hplan.grp_child_oct_tail1,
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
    l2p_mat_t: np.ndarray | None = None,
    scratch_pool: HostScratchPool | None = None,
    mode: str = "auto",
) -> None:
    """Run volume ``L2P`` on host NumPy buffers via chunked BLAS GEMM + Loopty
    OpenMP scatter (eliminating power-of-two L1D/L2 cache aliasing on
    ``q = 8, n_q = 512``) or unit-stride transposed Loopty ``L2P`` for small
    levels.
    """
    if src_idx.size == 0 or pot.size == 0:
        return
    n_boxes = int(src_idx.shape[0])
    n_modes, n_q = int(l2p_mat.shape[0]), int(l2p_mat.shape[1])
    dt = np.dtype(pot.dtype)
    use_gemm = mode == "gemm" or (
        mode == "auto" and n_boxes >= 64 and n_q * n_modes >= 4096
    )
    if not use_gemm:
        mat_t = (
            l2p_mat_t
            if l2p_mat_t is not None
            else np.ascontiguousarray(l2p_mat.T, dtype=dt)
        )
        _l2p_contig_knl(dt.str, bool(accumulate))(
            loc=loc,
            src_idx=src_idx,
            l2p_mat_t=mat_t,
            box_gidx=box_gidx,
            pot=pot,
        )
        return

    b_chunk = min(n_boxes, max(128, min(1024, (1 << 19) // max(n_q, 1))))
    scatter_knl = (
        _scatter_pot_knl(dt.str) if accumulate else _scatter_pot_ow_knl(dt.str)
    )
    y_buf = (
        scratch_pool.get("l2p_y_chunk", (b_chunk, n_q), dt)
        if scratch_pool is not None
        else np.empty((b_chunk, n_q), dtype=dt)
    )
    s0_contig = _is_contiguous_range_idx(src_idx)
    for b0 in range(0, n_boxes, b_chunk):
        b1 = min(b0 + b_chunk, n_boxes)
        nb = b1 - b0
        loc_blk = (
            loc[s0_contig + b0 : s0_contig + b1]
            if s0_contig is not None
            else loc[src_idx[b0:b1]]
        )
        y_view = y_buf[:nb]
        np.matmul(loc_blk, l2p_mat, out=y_view)
        scatter_knl(y_box=y_view, box_gidx=box_gidx[b0:b1], pot=pot)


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
        lifting_ops.global_scale if lifting_ops is not None else ops.global_scale
    )

    sparse_ow = _sparse_apply_knl(dt_str, False)
    sparse_acc = _sparse_apply_knl(dt_str, True)
    t2e_rad = (
        _t2e_radial_knl(dt_str, True) if is_bih else _t2e_radial_fast_knl(dt_str)
    )
    e2t_rad = (
        _e2t_radial_knl(dt_str, True) if is_bih else _e2t_radial_fast_knl(dt_str)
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

            _run_e2t_azimuthal_native_c(dt_str, mh, ax, e2t_v0_re, e2t_v0_im, dr0)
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


def run_taylor_level_bessel_exp_m2l_native_c(
    queue: Any,
    plan_lv_dev: Any,
    mp_lev: np.ndarray,
    loc_lev: np.ndarray,
    *,
    dim: int,
    n_modes: int,
    use_fp16_e2e: bool,
    scratch_pool: HostScratchPool,
    calls: BoundCalls | None = None,
) -> None:
    """Execute Legendre Spherical Bessel :math:`2d`-cone M2L on host NumPy."""
    on = call_directly if calls is None else calls.on
    zero = zero_array_native_c if calls is None else calls.zero
    plan_lv = _mirror_level_m2l_plan(queue, plan_lv_dev)
    if not plan_lv.has_work or plan_lv.n_src_lev == 0:
        return
    assert plan_lv.bessel_ops is not None
    bh = plan_lv.bessel_ops
    ops = bh.ops
    dt = np.dtype(bh.work_dtype)
    dt_str = dt.str
    n_b = plan_lv.n_src_lev
    n_gamma = ops.n_gamma
    n_m = ops.n_m
    n_ch_p = 2 * n_m
    n_lam = ops.rule.n_lam
    is_bih = n_gamma == 4
    one = 1.0
    g_scale = float(ops.global_scale)

    sparse_ow = on(_sparse_apply_knl(dt_str, False))
    sparse_acc = on(_sparse_apply_knl(dt_str, True))
    t2e_rad = on(_t2e_bessel_radial_knl(dt_str))
    t2e_az = on(_t2e_azimuthal_knl(dt_str))
    e2t_az = on(_e2t_azimuthal_knl(dt_str))
    e2t_rad_ow = on(_e2t_bessel_radial_knl(dt_str, False))
    e2t_rad_acc = on(_e2t_bessel_radial_knl(dt_str, True))

    rot_tmp = scratch_pool.get("b_rot_tmp", (n_b, n_modes), dt)
    loc_rot = scratch_pool.get("b_loc_rot", (n_b, n_modes), dt)

    # Zero-transpose tile_b=8 parity-packed fast path for 3D 2nd-order L_z Bessel
    n_g8 = n_b // 8
    n_bulk = n_g8 * 8
    use_tiled_bulk = bool(bh.can_use_tiled_3d and not is_bih and n_g8 > 0)
    if use_tiled_bulk:
        c_pos0_t = scratch_pool.get("b_c_pos0_t", (n_g8, n_lam, n_ch_p, 8), dt)
        c_neg0_t = scratch_pool.get("b_c_neg0_t", (n_g8, n_lam, n_ch_p, 8), dt)
        d_pos0_t = scratch_pool.get("b_d_pos0_t", (n_g8, n_lam, n_ch_p, 8), dt)
        d_neg0_t = scratch_pool.get("b_d_neg0_t", (n_g8, n_lam, n_ch_p, 8), dt)
        t2e_rad_t = on(_bessel_m2e_rad_tiled_knl(dt_str, 8))
        t2e_az_t = on(_bessel_m2e_az_tiled_knl(dt_str, 8))
        e2t_az_t = on(_bessel_e2l_az_tiled_knl(dt_str, 8))
        e2t_rad_t_ow = on(_bessel_e2l_rad_tiled_knl(dt_str, False, 8))
        e2t_rad_t_acc = on(_bessel_e2l_rad_tiled_knl(dt_str, True, 8))
        wig_ow = on(_bessel_wigner_axpy_knl(dt_str, False))
        wig_acc = on(_bessel_wigner_axpy_knl(dt_str, True))
    else:
        c_pos0_t = c_neg0_t = d_pos0_t = d_neg0_t = None
        t2e_rad_t = t2e_az_t = e2t_az_t = e2t_rad_t_ow = e2t_rad_t_acc = None
        wig_ow = wig_acc = None

    n_tail = (n_b - n_bulk) if use_tiled_bulk else n_b
    if n_tail > 0:
        c_pos0 = scratch_pool.get("b_c_pos0", (n_tail, n_lam, n_ch_p), dt)
        c_neg0 = scratch_pool.get("b_c_neg0", (n_tail, n_lam, n_ch_p), dt)
    else:
        c_pos0 = c_neg0 = None
    if is_bih:
        c_pos1 = scratch_pool.get("b_c_pos1", (n_b, n_lam, n_ch_p), dt)
        c_neg1 = scratch_pool.get("b_c_neg1", (n_b, n_lam, n_ch_p), dt)
    else:
        c_pos1 = c_neg1 = None

    for ax in range(dim):
        cone_pos = 2 * ax
        cone_neg = 2 * ax + 1
        has_pos = plan_lv.direct_cones[cone_pos].n_pairs > 0
        has_neg = plan_lv.direct_cones[cone_neg].n_pairs > 0
        if not has_pos and not has_neg:
            continue

        pre_v = bh.pre_val_by_axis[ax]
        pre_c = bh.pre_col_by_axis[ax]
        if pre_v is None or pre_c is None:
            mp_frame = mp_lev
        elif use_tiled_bulk and wig_ow is not None:
            pv_a = bh.pre_val_axpy_by_axis[ax]
            pc_a = bh.pre_col_axpy_by_axis[ax]
            assert pv_a is not None and pc_a is not None
            wig_ow(inp=mp_lev, w_val=pv_a, w_col=pc_a, out=rot_tmp)
            mp_frame = rot_tmp
        else:
            sparse_ow(inp=mp_lev, w_val=pre_v, w_col=pre_c, scale=one, out=rot_tmp)
            mp_frame = rot_tmp

        if use_tiled_bulk:
            assert (
                t2e_rad_t is not None
                and c_pos0_t is not None
                and c_neg0_t is not None
                and bh.tiled_ev_id is not None
                and bh.tiled_od_id is not None
                and bh.tiled_ev_mode_flat is not None
                and bh.tiled_od_mode_flat is not None
                and bh.tiled_rad_ev_val0 is not None
                and bh.tiled_rad_od_val0 is not None
            )
            t2e_rad_t(
                mpole=mp_frame[:n_bulk].reshape((n_g8, 8, n_modes)),
                ev_id=bh.tiled_ev_id,
                od_id=bh.tiled_od_id,
                ev_mode_flat=bh.tiled_ev_mode_flat,
                od_mode_flat=bh.tiled_od_mode_flat,
                rad_ev_val=bh.tiled_rad_ev_val0,
                rad_od_val=bh.tiled_rad_od_val0,
                c_pos_t=c_pos0_t,
                c_neg_t=c_neg0_t,
            )
            if n_tail > 0:
                assert c_pos0 is not None and c_neg0 is not None
                t2e_rad(
                    mp_frame=mp_frame[n_bulk:],
                    w_ev=bh.w_ev0,
                    idx_ev=bh.idx_ev,
                    w_od=bh.w_od0,
                    idx_od=bh.idx_od,
                    c_pos=c_pos0,
                    c_neg=c_neg0,
                )
        else:
            assert c_pos0 is not None and c_neg0 is not None
            t2e_rad(
                mp_frame=mp_frame,
                w_ev=bh.w_ev0,
                idx_ev=bh.idx_ev,
                w_od=bh.w_od0,
                idx_od=bh.idx_od,
                c_pos=c_pos0,
                c_neg=c_neg0,
            )
            if is_bih:
                assert (
                    bh.w_ev1 is not None
                    and bh.w_od1 is not None
                    and c_pos1 is not None
                    and c_neg1 is not None
                )
                t2e_rad(
                    mp_frame=mp_frame,
                    w_ev=bh.w_ev1,
                    idx_ev=bh.idx_ev,
                    w_od=bh.w_od1,
                    idx_od=bh.idx_od,
                    c_pos=c_pos1,
                    c_neg=c_neg1,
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

        if n_tail > 0:
            d_pos0 = scratch_pool.get("b_d_pos0", (n_tail, 2, n_lam, n_m), dt)
            d_neg0 = scratch_pool.get("b_d_neg0", (n_tail, 2, n_lam, n_m), dt)
        else:
            d_pos0 = d_neg0 = None
        if is_bih:
            d_pos1: np.ndarray | None = scratch_pool.get(
                "b_d_pos1", (n_b, 2, n_lam, n_m), dt
            )
            d_neg1: np.ndarray | None = scratch_pool.get(
                "b_d_neg1", (n_b, 2, n_lam, n_m), dt
            )
        else:
            d_pos1 = d_neg1 = None

        for cone_id, cr0_t, dr0_t, cr0, cr1, dr0, dr1, is_active in (
            (cone_pos, c_pos0_t, d_pos0_t, c_pos0, c_pos1, d_pos0, d_pos1, has_pos),
            (cone_neg, c_neg0_t, d_neg0_t, c_neg0, c_neg1, d_neg0, d_neg1, has_neg),
        ):
            if not is_active:
                if use_tiled_bulk and dr0_t is not None:
                    zero(dr0_t)
                if dr0 is not None:
                    zero(dr0)
                if is_bih and dr1 is not None:
                    zero(dr1)
                continue

            if use_tiled_bulk:
                assert (
                    t2e_az_t is not None
                    and cr0_t is not None
                    and bh.tiled_ch_re_idx is not None
                    and bh.tiled_ch_im_idx is not None
                )
                t2e_az_t(
                    c_ring_t=cr0_t,
                    ring_mode_idx=bh.ring_mode_rows[ax],
                    ch_re_idx=bh.tiled_ch_re_idx,
                    ch_im_idx=bh.tiled_ch_im_idx,
                    az_re_t=bh.tiled_az_re_t[ax],
                    az_im_t=bh.tiled_az_im_t[ax],
                    w_re=w0_re[:n_bulk].reshape((n_g8, 8, n_exp_ax)),
                    w_im=w0_im[:n_bulk].reshape((n_g8, 8, n_exp_ax)),
                )
                if n_tail > 0:
                    assert cr0 is not None
                    t2e_az(
                        c_flat=cr0,
                        ring_of_mode=bh.ring_of_mode[ax],
                        az_re_t=bh.az_t2e_re_t[ax],
                        az_im_t=bh.az_t2e_im_t[ax],
                        w_re=w0_re[n_bulk:],
                        w_im=w0_im[n_bulk:],
                    )
            else:
                assert cr0 is not None
                t2e_az(
                    c_flat=cr0,
                    ring_of_mode=bh.ring_of_mode[ax],
                    az_re_t=bh.az_t2e_re_t[ax],
                    az_im_t=bh.az_t2e_im_t[ax],
                    w_re=w0_re,
                    w_im=w0_im,
                )
                if is_bih:
                    assert (
                        cr1 is not None and w1_re is not None and w1_im is not None
                    )
                    t2e_az(
                        c_flat=cr1,
                        ring_of_mode=bh.ring_of_mode[ax],
                        az_re_t=bh.az_t2e_re_t[ax],
                        az_im_t=bh.az_t2e_im_t[ax],
                        w_re=w1_re,
                        w_im=w1_im,
                    )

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
                on(_e2e_bih_sep_knl(dt_str))(
                    w0_re=w0_re,
                    w0_im=w0_im,
                    w1_re=w1_re,
                    w1_im=w1_im,
                    f_dd_pow=bh.f_dd_pow[ax],
                    dec_pow=bh.dec_pow[ax],
                    u_re_pow=bh.u_re_pow[ax],
                    u_im_pow=bh.u_im_pow[ax],
                    v_re_pow=bh.v_re_pow[ax],
                    v_im_pow=bh.v_im_pow[ax],
                    cid_du_abs=bh.cid_du_abs[cone_id],
                    cid_du_sgn=bh.cid_du_sgn[cone_id],
                    cid_dv_abs=bh.cid_dv_abs[cone_id],
                    cid_dv_sgn=bh.cid_dv_sgn[cone_id],
                    cid_dd_idx=bh.cid_dd3[cone_id],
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
                    on(_e2e_merge_knl(dt_str))(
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
                        calls=calls,
                    )
                    on(_e2e_split_z_knl(dt_str))(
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
                    on(_e2e_merge_knl(dt_str))(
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
                        calls=calls,
                    )
                    on(_e2e_split_y_knl(dt_str))(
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
                        bh.cone_phi_re[cone_id],
                        bh.cone_phi_im[cone_id],
                        csr_c.pair_sbox_rows,
                        csr_c.pair_cid_rows,
                        v0_re,
                        v0_im,
                        use_fp16_storage=use_fp16_e2e,
                        calls=calls,
                    )

            if use_tiled_bulk:
                assert (
                    e2t_az_t is not None
                    and dr0_t is not None
                    and bh.tiled_ch_re_idx is not None
                    and bh.tiled_ch_im_idx is not None
                )
                e2t_az_t(
                    v_re=v0_re[:n_bulk].reshape((n_g8, 8, n_exp_ax)),
                    v_im=v0_im[:n_bulk].reshape((n_g8, 8, n_exp_ax)),
                    ring_mode_idx=bh.ring_mode_rows[ax],
                    ch_re_idx=bh.tiled_ch_re_idx,
                    ch_im_idx=bh.tiled_ch_im_idx,
                    az_adj_re_t=bh.tiled_az_adj_re_t[ax],
                    az_adj_im_t=bh.tiled_az_adj_im_t[ax],
                    d_ring_t=dr0_t,
                )
                if n_tail > 0:
                    assert dr0 is not None
                    e2t_az(
                        v_re=v0_re[n_bulk:],
                        v_im=v0_im[n_bulk:],
                        ring_mode_idx=bh.ring_mode_rows[ax],
                        az_cos_re=bh.az_e2t_cos_re[ax],
                        az_cos_im=bh.az_e2t_cos_im[ax],
                        az_sin_re=bh.az_e2t_sin_re[ax],
                        az_sin_im=bh.az_e2t_sin_im[ax],
                        d_out=dr0,
                    )
            else:
                assert dr0 is not None
                e2t_az(
                    v_re=v0_re,
                    v_im=v0_im,
                    ring_mode_idx=bh.ring_mode_rows[ax],
                    az_cos_re=bh.az_e2t_cos_re[ax],
                    az_cos_im=bh.az_e2t_cos_im[ax],
                    az_sin_re=bh.az_e2t_sin_re[ax],
                    az_sin_im=bh.az_e2t_sin_im[ax],
                    d_out=dr0,
                )
                if is_bih:
                    assert (
                        v1_re is not None and v1_im is not None and dr1 is not None
                    )
                    e2t_az(
                        v_re=v1_re,
                        v_im=v1_im,
                        ring_mode_idx=bh.ring_mode_rows[ax],
                        az_cos_re=bh.az_e2t_cos_re[ax],
                        az_cos_im=bh.az_e2t_cos_im[ax],
                        az_sin_re=bh.az_e2t_sin_re[ax],
                        az_sin_im=bh.az_e2t_sin_im[ax],
                        d_out=dr1,
                    )

        post_v = bh.post_val_by_axis[ax]
        post_c = bh.post_col_by_axis[ax]
        if use_tiled_bulk:
            assert (
                d_pos0_t is not None
                and d_neg0_t is not None
                and e2t_rad_t_ow is not None
                and e2t_rad_t_acc is not None
                and bh.tiled_ev_id is not None
                and bh.tiled_od_id is not None
                and bh.tiled_ev_mode_flat is not None
                and bh.tiled_od_mode_flat is not None
                and bh.tiled_rad_e2t_ev0 is not None
                and bh.tiled_rad_e2t_od0 is not None
            )
            if post_v is None or post_c is None:
                e2t_rad_t_acc(
                    d_pos_t=d_pos0_t,
                    d_neg_t=d_neg0_t,
                    ev_id=bh.tiled_ev_id,
                    od_id=bh.tiled_od_id,
                    rad_e2t_ev=bh.tiled_rad_e2t_ev0,
                    rad_e2t_od=bh.tiled_rad_e2t_od0,
                    ev_mode_flat=bh.tiled_ev_mode_flat,
                    od_mode_flat=bh.tiled_od_mode_flat,
                    scale=g_scale,
                    loc_out=loc_lev[:n_bulk].reshape((n_g8, 8, n_modes)),
                )
                if n_tail > 0:
                    assert d_pos0 is not None and d_neg0 is not None
                    e2t_rad_acc(
                        d_pos=d_pos0,
                        d_neg=d_neg0,
                        w_e2t=bh.e2t_w0,
                        ch_cs=bh.e2t_cs,
                        ch_m=bh.e2t_m,
                        pz_sgn=bh.e2t_pz_sgn,
                        scale=g_scale,
                        loc_out=loc_lev[n_bulk:],
                    )
            else:
                e2t_rad_t_ow(
                    d_pos_t=d_pos0_t,
                    d_neg_t=d_neg0_t,
                    ev_id=bh.tiled_ev_id,
                    od_id=bh.tiled_od_id,
                    rad_e2t_ev=bh.tiled_rad_e2t_ev0,
                    rad_e2t_od=bh.tiled_rad_e2t_od0,
                    ev_mode_flat=bh.tiled_ev_mode_flat,
                    od_mode_flat=bh.tiled_od_mode_flat,
                    scale=g_scale,
                    loc_out=loc_rot[:n_bulk].reshape((n_g8, 8, n_modes)),
                )
                if n_tail > 0:
                    assert d_pos0 is not None and d_neg0 is not None
                    e2t_rad_ow(
                        d_pos=d_pos0,
                        d_neg=d_neg0,
                        w_e2t=bh.e2t_w0,
                        ch_cs=bh.e2t_cs,
                        ch_m=bh.e2t_m,
                        pz_sgn=bh.e2t_pz_sgn,
                        scale=g_scale,
                        loc_out=loc_rot[n_bulk:],
                    )
                assert wig_acc is not None
                qv_a = bh.post_val_axpy_by_axis[ax]
                qc_a = bh.post_col_axpy_by_axis[ax]
                assert qv_a is not None and qc_a is not None
                wig_acc(inp=loc_rot, w_val=qv_a, w_col=qc_a, out=loc_lev)
        elif post_v is None or post_c is None:
            assert d_pos0 is not None and d_neg0 is not None
            e2t_rad_acc(
                d_pos=d_pos0,
                d_neg=d_neg0,
                w_e2t=bh.e2t_w0,
                ch_cs=bh.e2t_cs,
                ch_m=bh.e2t_m,
                pz_sgn=bh.e2t_pz_sgn,
                scale=g_scale,
                loc_out=loc_lev,
            )
            if is_bih:
                assert (
                    bh.e2t_w1 is not None
                    and d_pos1 is not None
                    and d_neg1 is not None
                )
                e2t_rad_acc(
                    d_pos=d_pos1,
                    d_neg=d_neg1,
                    w_e2t=bh.e2t_w1,
                    ch_cs=bh.e2t_cs,
                    ch_m=bh.e2t_m,
                    pz_sgn=bh.e2t_pz_sgn,
                    scale=g_scale,
                    loc_out=loc_lev,
                )
        else:
            assert d_pos0 is not None and d_neg0 is not None
            e2t_rad_ow(
                d_pos=d_pos0,
                d_neg=d_neg0,
                w_e2t=bh.e2t_w0,
                ch_cs=bh.e2t_cs,
                ch_m=bh.e2t_m,
                pz_sgn=bh.e2t_pz_sgn,
                scale=g_scale,
                loc_out=loc_rot,
            )
            if is_bih:
                assert (
                    bh.e2t_w1 is not None
                    and d_pos1 is not None
                    and d_neg1 is not None
                )
                e2t_rad_acc(
                    d_pos=d_pos1,
                    d_neg=d_neg1,
                    w_e2t=bh.e2t_w1,
                    ch_cs=bh.e2t_cs,
                    ch_m=bh.e2t_m,
                    pz_sgn=bh.e2t_pz_sgn,
                    scale=g_scale,
                    loc_out=loc_rot,
                )
            sparse_acc(
                inp=loc_rot, w_val=post_v, w_col=post_c, scale=one, out=loc_lev
            )

    if abs(ops.monopole_const) > 0.0 and plan_lv.all_cousins_sbox_rows is not None:
        const_sc = float(
            ops.global_scale * ops.monopole_const * (ops.monopole_b_norm**2)
        )
        on(_bih_monopole_knl(dt_str))(
            mpole=mp_lev,
            pair_sbox=plan_lv.all_cousins_sbox_rows,
            zero_mode=bh.zero_mode,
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
    "run_taylor_level_bessel_exp_m2l_native_c",
    "run_taylor_level_monomial_exp_m2l_native_c",
    "run_taylor_level_svd_m2l_native_c",
    "run_taylor_list3_level_native_c",
    "run_taylor_list4_native_c",
    "run_taylor_m2m_native_c",
    "run_taylor_p2m_native_c",
    "run_taylor_rsr_l2l_native_c",
    "run_taylor_rsr_m2m_native_c",
    "taylor_bessel_e2l_azimuthal_tiled_cpu_kernel",
    "taylor_bessel_e2l_radial_tiled_cpu_kernel",
    "taylor_bessel_m2e_azimuthal_tiled_cpu_kernel",
    "taylor_bessel_m2e_radial_tiled_cpu_kernel",
    "taylor_bessel_wigner_axpy_cpu_kernel",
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
    "taylor_rsr_cyclic_l2l_cpu_kernel",
    "taylor_rsr_cyclic_m2m_cpu_kernel",
    "taylor_sparse_apply_cpu_kernel",
    "taylor_svd_m2l_complex_csr_cpu_kernel",
    "taylor_svd_m2l_csr_cpu_kernel",
    "taylor_t2e_azimuthal_ring_cpu_kernel",
    "taylor_t2e_azimuthal_tiled_cpu_kernel",
    "taylor_t2e_radial_cpu_kernel",
]
