# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportUndefinedVariable=false
"""CPU AVX-512 Loopty ``@kernel`` definitions for Wave-11 :mod:`taylor_m2l`."""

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
    reduce_sum,
    scratch,
)

from volumential.fmm.taylor_m2l.kernels import _unpack_fp16_expr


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
    has_scale: Const[bool] = True,
):
    """Unit-stride AVX-512 AXPY sparse block apply (axis swaps, C2F, F2C, Wigner)."""
    for b in out.dom:
        if not accumulate:
            for r0 in out.dom[b]:
                out[b, r0] = 0.0
        for k in w_val.dom:
            for r in out.dom[b]:
                if has_scale:
                    out[b, r] += (scale * w_val[k, r]) * inp[b, w_col[k, r]]
                else:
                    out[b, r] += w_val[k, r] * inp[b, w_col[k, r]]


#: Unit-stride AVX-512 AXPY block-diagonal axis rotation for SO(3) Bessel.
taylor_bessel_wigner_axpy_cpu_kernel = taylor_sparse_apply_cpu_kernel.specialize(
    has_scale=False
)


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
            for r0 in ring_mode_idx.dom[j]:
                mu0 = ring_mode_idx[j, r0]
                w_re[b, mu0] = 0.0
                w_im[b, mu0] = 0.0
            for ce in even_ch_idx.dom:
                cv = let(c_flat[b, j, even_ch_idx[ce]])
                for r in ring_mode_idx.dom[j]:
                    mu = ring_mode_idx[j, r]
                    w_re[b, mu] += cv * az_ev[ce, mu]
            for co in odd_ch_idx.dom:
                cv = let(c_flat[b, j, odd_ch_idx[co]])
                for r2 in ring_mode_idx.dom[j]:
                    mu2 = ring_mode_idx[j, r2]
                    w_im[b, mu2] += cv * az_od[co, mu2]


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
            for m0 in d_out.dom[b, 0, j]:
                d_out[b, 0, j, m0] = 0.0
                d_out[b, 1, j, m0] = 0.0
            for me in even_m_idx.dom:
                m_e = even_m_idx[me]
                d_out[b, 0, j, m_e] += reduce_sum(
                    az_c_ev[me, ring_mode_idx[j, r]]
                    * v_re[b, ring_mode_idx[j, r]]
                    for r in ring_mode_idx.dom[j]
                )
                d_out[b, 1, j, m_e] += reduce_sum(
                    az_s_ev[me, ring_mode_idx[j, r]]
                    * v_re[b, ring_mode_idx[j, r]]
                    for r in ring_mode_idx.dom[j]
                )
            for mo in odd_m_idx.dom:
                m_o = odd_m_idx[mo]
                d_out[b, 0, j, m_o] += reduce_sum(
                    az_c_od[mo, ring_mode_idx[j, r]]
                    * v_im[b, ring_mode_idx[j, r]]
                    for r in ring_mode_idx.dom[j]
                )
                d_out[b, 1, j, m_o] += reduce_sum(
                    az_s_od[mo, ring_mode_idx[j, r]]
                    * v_im[b, ring_mode_idx[j, r]]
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
    """Box-tiled gather-free AVX-512 parity-split radial T2E (8x table reuse)."""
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
    """Box-tiled AVX-512 parity-packed azimuthal T2E (zero transpose)."""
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
    """Box-tiled AVX-512 parity-packed adjoint azimuthal E2T (zero transpose)."""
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
    """Parent-tiled AVX-512 Fused Cyclic ``8 -> 4 -> 2 -> 1`` RSR M2M."""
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

                for r1 in mid_pz.dom:
                    for bi_z1 in w1.dom[sx, sy, r1]:
                        w1[sx, sy, r1, bi_z1] = 0.0
                    for j1 in wm_t_col.dom[r1]:
                        c1 = wm_t_col[r1, j1]
                        w1v = let(wm_t_val[r1, j1])
                        for bi_w1 in w1.dom[sx, sy, r1]:
                            w1[sx, sy, r1, bi_w1] += w1v * u1[sx, sy, c1, bi_w1]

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

            for r3 in mid_pz.dom:
                for bi_z3 in ux.dom[sx, r3]:
                    ux[sx, r3, bi_z3] = 0.0
                for j3 in wm_t_col.dom[r3]:
                    c3 = wm_t_col[r3, j3]
                    w3 = let(wm_t_val[r3, j3])
                    for bi_w3 in ux.dom[sx, r3]:
                        ux[sx, r3, bi_w3] += w3 * t2[sx, c3, bi_w3]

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
    grp_child_dst: Arr[Fin[_n_g_c], _rsr_oct_ch_c, Distinct[Fin[_n_ch_box_c]]],
    grp_child_bi: Arr[Fin[_n_g_c], _rsr_oct_ch_c, Fin[tile_p]],  # noqa: F821
    grp_child_oct: Arr[Fin[_n_g_c], _rsr_oct_ch_c, Fin[8]],
    loc_child: Arr[Fin[_n_ch_box_c], Fin[_n_mc_c], _T_out_c],
    *,
    tile_p: Const[int] = 8,
):
    """Parent-tiled AVX-512 Fused Cyclic ``1 -> 2 -> 4 -> 8`` RSR L2L."""
    for g in src_parent.dom:
        lp_t = scratch((loc_parent.dom[0], Fin[tile_p]), dtype=_T_out_c)
        v0 = scratch((loc_parent.dom[0], Fin[tile_p]), dtype=_T_out_c)
        vx = scratch((Fin[2], mid_sz.dom, Fin[tile_p]), dtype=_T_out_c)
        vy_in = scratch((Fin[2], mid_sz.dom, Fin[tile_p]), dtype=_T_out_c)
        vy = scratch((Fin[2], Fin[2], mid_sz.dom, Fin[tile_p]), dtype=_T_out_c)
        vz_in = scratch((Fin[2], Fin[2], mid_sz.dom, Fin[tile_p]), dtype=_T_out_c)
        vc_all = scratch((Fin[8], ch_sz.dom, Fin[tile_p]), dtype=_T_out_c)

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
    """Unit-stride AVX-512 volume ``L2P`` with transposed ``l2p_mat_t``."""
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
    """Unit-stride AVX-512 volume ``P2M`` with transposed ``p2m_mat_t``."""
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
