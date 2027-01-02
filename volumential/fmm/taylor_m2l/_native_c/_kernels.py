# SPDX-License-Identifier: MIT
# ruff: noqa: F821
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false
# pyright: reportGeneralTypeIssues=false, reportUndefinedVariable=false
"""CPU AVX-512 Loopty ``@kernel`` definitions for Wave-11 :mod:`taylor_m2l`."""

from __future__ import annotations

from collections.abc import Callable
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
    dims,
    kernel,
    let,
    reduce_sum,
    scratch,
)

from volumential.fmm.taylor_m2l.kernels import (
    _unpack_fp16_expr,
    taylor_dense_matvec_complex_kernel,
    taylor_e2e_biharmonic_sep_csr_kernel,
    taylor_e2e_merge_kernel,
    taylor_e2e_sep_csr_kernel,
    taylor_e2e_sep_fp16_csr_kernel,
    taylor_scatter_box_pot_kernel,
)


(
    _n_boxes_c, _n_g_c, _n_src_c, _n_tgt_c, _n_slabs_c, _n_merge_k_c, _n_exp_c,
    _n_cids_c, _n_quad_c, _n_rank_c, _n_in_c, _n_out_c, _n_lam_c, _n_m_c,
    _n_m_ev_c, _n_m_od_c, _n_ch_p_c, _n_ch_ev_c, _n_ch_od_c, _n_rad_c,
    _k_sparse_c, _n_ch_re_c, _n_ch_im_c, _n_modes_c, _n_ev_c, _n_od_c, _n_bw_c,
    _n_par_c, _n_par_box_c, _n_ch_box_c, _n_act_ch_c, _n_mc_c, _n_mid_c, _n_mp_c,
    _n_q_c, _n_pts_c,
) = dims(
    "n_boxes_c n_g_c n_src_c n_tgt_c n_slabs_c n_merge_k_c n_exp_c n_cids_c "
    "n_quad_c n_rank_c n_in_c n_out_c n_lam_c n_m_c n_m_ev_c n_m_od_c "
    "n_ch_p_c n_ch_ev_c n_ch_od_c n_rad_c k_sparse_c n_ch_re_c n_ch_im_c "
    "n_modes_c n_ev_c n_od_c n_bw_c n_par_c n_par_box_c n_ch_box_c "
    "n_act_ch_c n_mc_c n_mid_c n_mp_c n_q_c n_pts_c"
)
(
    _pairs_c, _ring_modes_c, _rad_ev_c, _rad_od_c, _rsr_t1_c, _rsr_t2_c,
    _rsr_t3_c, _rsr_wm_c, _rsr_wp_c, _rsr_t1e_c, _rsr_t1o_c, _rsr_t2e_c,
    _rsr_t2o_c, _rsr_t3e_c, _rsr_t3o_c, _rsr_oct_ch_c,
) = (
    Ragged(s) for s in (
        "pairs_c", "ring_modes_c", "rad_ev_c", "rad_od_c", "rsr_t1_c",
        "rsr_t2_c", "rsr_t3_c", "rsr_wm_c", "rsr_wp_c", "rsr_t1e_c", "rsr_t1o_c",
        "rsr_t2e_c", "rsr_t2o_c", "rsr_t3e_c", "rsr_t3o_c", "rsr_oct_ch_c",
    )
)
_T_val_c = DType("T_val_c", default=Real, kind="floating")
_T_mat_c = DType("T_mat_c", default=Real, kind="floating")
_T_out_c = DType("T_out_c", default=Real, kind="floating")


def _emit_rsr_csr(
    col: Any, val: Any, src: Any, dst: Any, pfx: tuple[Any, ...], g_dom: Any, *,
    pz: Any = None,
) -> None:
    for r in col.dom:
        for bi0 in g_dom:
            dst[(*pfx, r, bi0)] = 0.0
        for j in col.dom[r]:
            c, w = col[r, j], let(val[r, j])
            s_pfx = (*pfx, pz[r], c) if pz is not None else (*pfx, c)
            for bi in g_dom:
                dst[(*pfx, r, bi)] += w * src[(*s_pfx, bi)]


def _emit_rsr_eo_fold(
    sz: Any, src: Any, dst: Any, s_pfx: tuple[Any, ...], d_pfx: tuple[Any, ...],
    g_dom: Any,
) -> None:
    for r in sz.dom:
        sz_v = let(sz[r])
        for bi in g_dom:
            up, un = src[(*s_pfx, 0, r, bi)], sz_v * src[(*s_pfx, 1, r, bi)]
            dst[(*d_pfx, 0, r, bi)] = up + un
            dst[(*d_pfx, 1, r, bi)] = up - un


def _emit_rsr_eo_split(
    sz: Any, te_c: Any, te_v: Any, to_c: Any, to_v: Any, src: Any, dst: Any,
    s_pfx: tuple[Any, ...], d0_pfx: tuple[Any, ...], d1_pfx: tuple[Any, ...],
    g_dom: Any,
) -> None:
    for r in sz.dom:
        sz_v = let(sz[r])
        for bi0 in g_dom:
            dst[(*d0_pfx, r, bi0)], dst[(*d1_pfx, r, bi0)] = 0.0, 0.0
        for tc, tv, sgn in ((te_c, te_v, 1.0), (to_c, to_v, -1.0)):
            for jj in tc.dom[r]:
                cc, ww = tc[r, jj], let(tv[r, jj])
                for bi in g_dom:
                    vv = ww * src[(*s_pfx, cc, bi)]
                    dst[(*d0_pfx, r, bi)] += vv
                    if sgn > 0.0:
                        dst[(*d1_pfx, r, bi)] += sz_v * vv
                    else:
                        dst[(*d1_pfx, r, bi)] -= sz_v * vv


def _emit_e2e_precomp(
    v_re: Any, v_im: Any, pair_sbox: Any, pair_cid: Any, zero: Any,
    pair_body: Callable[[Any, Any, Any, Any], None],
) -> None:
    for t in v_re.dom:
        for mu0 in v_re.dom[t]:
            v_re[t, mu0], v_im[t, mu0] = zero, zero
        for j in pair_sbox.dom[t]:
            pair_body(t, pair_sbox[t, j], pair_cid[t, j], v_re.dom[t])


def _emit_bessel_e2l_store(
    loc_out: Any, loc_part: Any, mode_flat: Any, scale: Any,
    g: Any, g_dom: Any, accumulate: bool,
) -> None:
    for i_o in mode_flat.dom:
        s_o = mode_flat[i_o]
        for bi_o in g_dom:
            if accumulate:
                loc_out[g, bi_o, s_o] += scale * loc_part[i_o, bi_o]
            else:
                loc_out[g, bi_o, s_o] = scale * loc_part[i_o, bi_o]


@kernel
def taylor_sparse_apply_cpu_kernel(
    inp: Arr[Fin[_n_boxes_c], Fin[_n_in_c], _T_val_c],
    w_val: Arr[Fin[_k_sparse_c], Fin[_n_out_c], _T_mat_c],
    w_col: Arr[Fin[_k_sparse_c], Fin[_n_out_c], Fin[_n_in_c]],
    scale: _T_mat_c,
    out: Arr[Fin[_n_boxes_c], Fin[_n_out_c], _T_out_c],
    *, accumulate: Const[bool] = False, has_scale: Const[bool] = True,
):
    """Unit-stride AVX-512 AXPY sparse block apply (axis swaps, C2F, F2C)."""
    for b in out.dom:
        if not accumulate:
            for r0 in out.dom[b]:
                out[b, r0] = 0.0
        for k in w_val.dom:
            for r in out.dom[b]:
                w = (scale * w_val[k, r]) if has_scale else w_val[k, r]
                out[b, r] += w * inp[b, w_col[k, r]]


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
                c_pos[b, j, c0], c_neg[b, j, c0] = 0.0, 0.0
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
                for g0 in (0, 1):
                    for cs0 in (0, 1):
                        f_loc[b, g0, r, cs0, m0] = 0.0
            for j in e2t_w0.dom[r]:
                for mi in e2t_w0.dom[r, j]:
                    w0, w1 = e2t_w0[r, j, mi], e2t_w1[r, j, mi]
                    for cs in (0, 1):
                        dp, dn = d_pos[b, cs, j, mi], d_neg[b, cs, j, mi]
                        f_loc[b, 0, r, cs, mi] += w0 * (dp + dn)
                        f_loc[b, 1, r, cs, mi] += w1 * (dn - dp)


@kernel
def taylor_t2e_azimuthal_tiled_cpu_kernel(
    c_flat: Arr[
        Fin[_n_g_c], Fin[tile_b], Fin[_n_lam_c], Fin[_n_ch_p_c], _T_val_c
    ],
    ring_mode_idx: Arr[Fin[_n_lam_c], _ring_modes_c, Distinct[Fin[_n_exp_c]]],
    even_ch_idx: Arr[Fin[_n_ch_ev_c], Fin[_n_ch_p_c]],
    odd_ch_idx: Arr[Fin[_n_ch_od_c], Fin[_n_ch_p_c]],
    az_ev_t: Arr[Fin[_n_exp_c], Fin[_n_ch_ev_c], _T_mat_c],
    az_od_t: Arr[Fin[_n_exp_c], Fin[_n_ch_od_c], _T_mat_c],
    w_re: Arr[Fin[_n_g_c], Fin[tile_b], Fin[_n_exp_c], _T_out_c],
    w_im: Arr[Fin[_n_g_c], Fin[tile_b], Fin[_n_exp_c], _T_out_c],
    *, tile_b: Const[int] = 8,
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
            for idx_p, dst_p in ((even_ch_idx, c_ev_t), (odd_ch_idx, c_od_t)):
                for c0 in idx_p.dom:
                    ci0 = idx_p[c0]
                    for bi_p in w_re.dom[g]:
                        dst_p[g, j, c0, bi_p] = c_flat[g, bi_p, j, ci0]
            for r in ring_mode_idx.dom[j]:
                mu = ring_mode_idx[j, r]
                acc_re = scratch(Fin[tile_b], dtype=_T_out_c)
                acc_im = scratch(Fin[tile_b], dtype=_T_out_c)
                for bi0 in acc_re.dom:
                    acc_re[bi0], acc_im[bi0] = 0.0, 0.0
                for ce in even_ch_idx.dom:
                    ae = let(az_ev_t[mu, ce])
                    for bi in acc_re.dom:
                        acc_re[bi] += ae * c_ev_t[g, j, ce, bi]
                for co in odd_ch_idx.dom:
                    ao = let(az_od_t[mu, co])
                    for bi2 in acc_im.dom:
                        acc_im[bi2] += ao * c_od_t[g, j, co, bi2]
                for bi_o in acc_re.dom:
                    w_re[g, bi_o, mu], w_im[g, bi_o, mu] = acc_re[bi_o], acc_im[bi_o]


taylor_t2e_azimuthal_ring_cpu_kernel = (
    taylor_t2e_azimuthal_tiled_cpu_kernel.specialize(tile_b=1)
)


@kernel
def taylor_e2t_azimuthal_tiled_cpu_kernel(
    v_re: Arr[Fin[_n_g_c], Fin[tile_b], Fin[_n_exp_c], _T_val_c],
    v_im: Arr[Fin[_n_g_c], Fin[tile_b], Fin[_n_exp_c], _T_val_c],
    ring_mode_idx: Arr[Fin[_n_lam_c], _ring_modes_c, Distinct[Fin[_n_exp_c]]],
    even_m_idx: Arr[Fin[_n_m_ev_c], Fin[_n_m_c]],
    odd_m_idx: Arr[Fin[_n_m_od_c], Fin[_n_m_c]],
    az_c_ev_t: Arr[Fin[_n_exp_c], Fin[_n_m_ev_c], _T_mat_c],
    az_s_ev_t: Arr[Fin[_n_exp_c], Fin[_n_m_ev_c], _T_mat_c],
    az_c_od_t: Arr[Fin[_n_exp_c], Fin[_n_m_od_c], _T_mat_c],
    az_s_od_t: Arr[Fin[_n_exp_c], Fin[_n_m_od_c], _T_mat_c],
    d_out: Arr[
        Fin[_n_g_c], Fin[tile_b], Fin[2], Fin[_n_lam_c], Fin[_n_m_c], _T_out_c
    ],
    *, tile_b: Const[int] = 8, max_m: Const[int] = 32,
):
    """Box-tiled AVX-512 parity-packed adjoint azimuthal E2T (8x reuse)."""
    for g in d_out.dom:
        if _n_m_ev_c <= max_m and _n_m_od_c <= max_m:
            for j in ring_mode_idx.dom:
                dc_ev = scratch((max_m, tile_b), dtype=_T_out_c)
                ds_ev = scratch((max_m, tile_b), dtype=_T_out_c)
                dc_od = scratch((max_m, tile_b), dtype=_T_out_c)
                ds_od = scratch((max_m, tile_b), dtype=_T_out_c)
                for idx_z, dc_z, ds_z in (
                    (even_m_idx, dc_ev, ds_ev), (odd_m_idx, dc_od, ds_od)
                ):
                    for m_z in idx_z.dom:
                        for bi_z0 in d_out.dom[g]:
                            dc_z[m_z, bi_z0], ds_z[m_z, bi_z0] = 0.0, 0.0
                for r in ring_mode_idx.dom[j]:
                    mu = ring_mode_idx[j, r]
                    vr = scratch(Fin[tile_b], dtype=_T_val_c)
                    vi = scratch(Fin[tile_b], dtype=_T_val_c)
                    for bi_l in vr.dom:
                        vr[bi_l], vi[bi_l] = v_re[g, bi_l, mu], v_im[g, bi_l, mu]
                    for me in even_m_idx.dom:
                        ac, as_ = let(az_c_ev_t[mu, me]), let(az_s_ev_t[mu, me])
                        for bi in vr.dom:
                            dc_ev[me, bi] += ac * vr[bi]
                            ds_ev[me, bi] += as_ * vr[bi]
                    for mo in odd_m_idx.dom:
                        aco, aso = let(az_c_od_t[mu, mo]), let(az_s_od_t[mu, mo])
                        for bi2 in vi.dom:
                            dc_od[mo, bi2] += aco * vi[bi2]
                            ds_od[mo, bi2] += aso * vi[bi2]
                for bi_z in d_out.dom[g]:
                    for m0 in d_out.dom[g, bi_z, 0, j]:
                        d_out[g, bi_z, 0, j, m0] = 0.0
                        d_out[g, bi_z, 1, j, m0] = 0.0
                    for idx_o, dc_o, ds_o in (
                        (even_m_idx, dc_ev, ds_ev), (odd_m_idx, dc_od, ds_od)
                    ):
                        for mi_o in idx_o.dom:
                            m_o = idx_o[mi_o]
                            d_out[g, bi_z, 0, j, m_o] += dc_o[mi_o, bi_z]
                            d_out[g, bi_z, 1, j, m_o] += ds_o[mi_o, bi_z]


taylor_e2t_azimuthal_ring_cpu_kernel = (
    taylor_e2t_azimuthal_tiled_cpu_kernel.specialize(tile_b=1)
)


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
    def _body(t: Any, s: Any, c: Any, mu_dom: Any) -> None:
        for mu in mu_dom:
            pr, pi, wr, wi = phi_re[c, mu], phi_im[c, mu], w_re[s, mu], w_im[s, mu]
            v_re[t, mu] += pr * wr - pi * wi
            v_im[t, mu] += pr * wi + pi * wr

    _emit_e2e_precomp(v_re, v_im, pair_sbox, pair_cid, 0.0, _body)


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
    def _body(t: Any, s: Any, c: Any, mu_dom: Any) -> None:
        sr, si = let(w_re_scales[s]), let(w_im_scales[s])
        for mu in mu_dom:
            pr, pi = phi_re[c, mu], phi_im[c, mu]
            wr = _unpack_fp16_expr(w_re_bits[s, mu], sr)
            wi = _unpack_fp16_expr(w_im_bits[s, mu], si)
            v_re[t, mu] += pr * wr - pi * wi
            v_im[t, mu] += pr * wi + pi * wr

    _emit_e2e_precomp(v_re, v_im, pair_sbox, pair_cid, np.float32(0.0), _body)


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
            v0_re[t, mu0], v0_im[t, mu0] = 0.0, 0.0
            v1_re[t, mu0], v1_im[t, mu0] = 0.0, 0.0
        for j in pair_sbox.dom[t]:
            s, c = pair_sbox[t, j], pair_cid[t, j]
            di = cid_dd_idx[c]
            for mu in v0_re.dom[t]:
                fd, pr, pi = f_dd_pow[di, mu], phi_re[c, mu], phi_im[c, mu]
                w0r, w0i = w0_re[s, mu], w0_im[s, mu]
                c0r, c0i = fd * w0r + w1_re[s, mu], fd * w0i + w1_im[s, mu]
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
                d_out[b, 0, j, m0], d_out[b, 1, j, m0] = 0.0, 0.0
            for r in ring_mode_idx.dom[j]:
                mu = ring_mode_idx[j, r]
                vr, vi = let(v_re[b, mu]), let(v_im[b, mu])
                for m in d_out.dom[b, 0, j]:
                    d_out[b, 0, j, m] += (
                        az_cos_re[mu, m] * vr + az_cos_im[mu, m] * vi
                    )
                    d_out[b, 1, j, m] += (
                        az_sin_re[mu, m] * vr + az_sin_im[mu, m] * vi
                    )


taylor_e2e_sep_csr_cpu_kernel = taylor_e2e_sep_csr_kernel
taylor_e2e_sep_fp16_csr_cpu_kernel = taylor_e2e_sep_fp16_csr_kernel
taylor_e2e_biharmonic_sep_csr_cpu_kernel = taylor_e2e_biharmonic_sep_csr_kernel
taylor_e2e_merge_cpu_kernel = taylor_e2e_merge_kernel
taylor_dense_matvec_complex_cpu_kernel = taylor_dense_matvec_complex_kernel
taylor_scatter_box_pot_ow_cpu_kernel = taylor_scatter_box_pot_kernel.specialize(
    accumulate=False
)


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
            s, c = pair_sbox[t, j], pair_cid[t, j]
            q, fxy = cid_qid[c], cid_fxy[c]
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
            v_re[t, ro0], v_im[t, ro0] = 0.0, 0.0
        for j in pair_sbox.dom[t]:
            s, c = pair_sbox[t, j], pair_cid[t, j]
            q, fxy = cid_qid[c], cid_fxy[c]
            for ri in c_re_t.dom[q]:
                vs = let(v_sgn_lut[fxy, ri])
                wr, wi = let(vs * w_re[s, ri]), let(vs * w_im[s, ri])
                for ro in v_re.dom[t]:
                    us = u_sgn_lut[fxy, ro]
                    cr, ci = c_re_t[q, ri, ro], c_im_t[q, ri, ro]
                    v_re[t, ro] += us * (cr * wr - ci * wi)
                    v_im[t, ro] += us * (cr * wi + ci * wr)


@kernel
def taylor_bessel_m2e_radial_tiled_cpu_kernel(
    mpole: Arr[Fin[_n_g_c], Fin[tile_b], Fin[_n_modes_c], _T_val_c],
    ev_id: Arr[Fin[_n_ch_p_c], _rad_ev_c, Fin[_n_ev_c]],
    od_id: Arr[Fin[_n_ch_p_c], _rad_od_c, Fin[_n_od_c]],
    ev_mode_flat: Arr[Fin[_n_ev_c], Fin[_n_modes_c]],
    od_mode_flat: Arr[Fin[_n_od_c], Fin[_n_modes_c]],
    rad_ev_val: Arr[Fin[_n_lam_c], Fin[_n_ev_c], _T_mat_c],
    rad_od_val: Arr[Fin[_n_lam_c], Fin[_n_od_c], _T_mat_c],
    c_pos_t: Arr[
        Fin[_n_g_c], Fin[_n_lam_c], Fin[_n_ch_p_c], Fin[tile_b], _T_out_c
    ],
    c_neg_t: Arr[
        Fin[_n_g_c], Fin[_n_lam_c], Fin[_n_ch_p_c], Fin[tile_b], _T_out_c
    ],
    *, tile_b: Const[int] = 8,
):
    """Box-tiled gather-free AVX-512 parity-split radial T2E (8x reuse)."""
    for g in mpole.dom:
        mp_ev = scratch((ev_mode_flat.dom, Fin[tile_b]), dtype=_T_val_c)
        mp_od = scratch((od_mode_flat.dom, Fin[tile_b]), dtype=_T_val_c)
        for idx_f, dst_m in ((ev_mode_flat, mp_ev), (od_mode_flat, mp_od)):
            for i0 in idx_f.dom:
                s0 = idx_f[i0]
                for bi_p in mpole.dom[g]:
                    dst_m[i0, bi_p] = mpole[g, bi_p, s0]
        for j in c_pos_t.dom[g]:
            for c in c_pos_t.dom[g, j]:
                acc_ev = scratch((Fin[tile_b],), dtype=_T_out_c)
                acc_od = scratch((Fin[tile_b],), dtype=_T_out_c)
                for bi0 in acc_ev.dom:
                    acc_ev[bi0], acc_od[bi0] = 0.0, 0.0
                for re in ev_id.dom[c]:
                    ie, we = ev_id[c, re], let(rad_ev_val[j, ev_id[c, re]])
                    for bi in acc_ev.dom:
                        acc_ev[bi] += we * mp_ev[ie, bi]
                for ro in od_id.dom[c]:
                    io, wo = od_id[c, ro], let(rad_od_val[j, od_id[c, ro]])
                    for bi2 in acc_od.dom:
                        acc_od[bi2] += wo * mp_od[io, bi2]
                for bi_o in acc_ev.dom:
                    c_pos_t[g, j, c, bi_o] = acc_ev[bi_o] + acc_od[bi_o]
                    c_neg_t[g, j, c, bi_o] = acc_ev[bi_o] - acc_od[bi_o]


@kernel
def taylor_bessel_m2e_azimuthal_tiled_cpu_kernel(
    c_ring_t: Arr[
        Fin[_n_g_c], Fin[_n_lam_c], Fin[_n_ch_p_c], Fin[tile_b], _T_val_c
    ],
    ring_mode_idx: Arr[Fin[_n_lam_c], _ring_modes_c, Distinct[Fin[_n_exp_c]]],
    ch_re_idx: Arr[Fin[_n_ch_re_c], Fin[_n_ch_p_c]],
    ch_im_idx: Arr[Fin[_n_ch_im_c], Fin[_n_ch_p_c]],
    az_re_t: Arr[Fin[_n_exp_c], Fin[_n_ch_re_c], _T_mat_c],
    az_im_t: Arr[Fin[_n_exp_c], Fin[_n_ch_im_c], _T_mat_c],
    w_re: Arr[Fin[_n_g_c], Fin[tile_b], Fin[_n_exp_c], _T_out_c],
    w_im: Arr[Fin[_n_g_c], Fin[tile_b], Fin[_n_exp_c], _T_out_c],
    *, tile_b: Const[int] = 8, use_l1_pack: Const[bool] = False,
):
    """Box-tiled AVX-512 parity-packed azimuthal T2E/M2E (optional L1 pack)."""
    for g in w_re.dom:
        if use_l1_pack:
            c_re_loc = scratch((ch_re_idx.dom, Fin[tile_b]), dtype=_T_val_c)
            c_im_loc = scratch((ch_im_idx.dom, Fin[tile_b]), dtype=_T_val_c)
        for j in ring_mode_idx.dom:
            if use_l1_pack:
                for idx_c, loc_c in (
                    (ch_re_idx, c_re_loc), (ch_im_idx, c_im_loc)
                ):
                    for c0 in idx_c.dom:
                        ci0 = idx_c[c0]
                        for bi_l in w_re.dom[g]:
                            loc_c[c0, bi_l] = c_ring_t[g, j, ci0, bi_l]
            for r in ring_mode_idx.dom[j]:
                mu = ring_mode_idx[j, r]
                acc_re = scratch((Fin[tile_b],), dtype=_T_out_c)
                acc_im = scratch((Fin[tile_b],), dtype=_T_out_c)
                for bi0 in acc_re.dom:
                    acc_re[bi0], acc_im[bi0] = 0.0, 0.0
                for ce in ch_re_idx.dom:
                    ae = let(az_re_t[mu, ce])
                    if use_l1_pack:
                        for bi in acc_re.dom:
                            acc_re[bi] += ae * c_re_loc[ce, bi]
                    else:
                        c_e = ch_re_idx[ce]
                        for bi in acc_re.dom:
                            acc_re[bi] += ae * c_ring_t[g, j, c_e, bi]
                for co in ch_im_idx.dom:
                    ao = let(az_im_t[mu, co])
                    if use_l1_pack:
                        for bi2 in acc_im.dom:
                            acc_im[bi2] += ao * c_im_loc[co, bi2]
                    else:
                        c_o = ch_im_idx[co]
                        for bi2 in acc_im.dom:
                            acc_im[bi2] += ao * c_ring_t[g, j, c_o, bi2]
                for bi_o in acc_re.dom:
                    w_re[g, bi_o, mu], w_im[g, bi_o, mu] = acc_re[bi_o], acc_im[bi_o]


@kernel
def taylor_bessel_e2l_azimuthal_tiled_cpu_kernel(
    v_re: Arr[Fin[_n_g_c], Fin[tile_b], Fin[_n_exp_c], _T_val_c],
    v_im: Arr[Fin[_n_g_c], Fin[tile_b], Fin[_n_exp_c], _T_val_c],
    ring_mode_idx: Arr[Fin[_n_lam_c], _ring_modes_c, Distinct[Fin[_n_exp_c]]],
    ch_re_idx: Arr[Fin[_n_ch_re_c], Distinct[Fin[_n_ch_p_c]]],
    ch_im_idx: Arr[Fin[_n_ch_im_c], Distinct[Fin[_n_ch_p_c]]],
    az_adj_re_t: Arr[Fin[_n_exp_c], Fin[_n_ch_re_c], _T_mat_c],
    az_adj_im_t: Arr[Fin[_n_exp_c], Fin[_n_ch_im_c], _T_mat_c],
    d_ring_t: Arr[
        Fin[_n_g_c], Fin[_n_lam_c], Fin[_n_ch_p_c], Fin[tile_b], _T_out_c
    ],
    *, tile_b: Const[int] = 8,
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
                    vr[bi_l], vi[bi_l] = v_re[g, bi_l, mu], v_im[g, bi_l, mu]
                for ce in ch_re_idx.dom:
                    c_e, ae = ch_re_idx[ce], let(az_adj_re_t[mu, ce])
                    for bi in vr.dom:
                        d_ring_t[g, j, c_e, bi] += ae * vr[bi]
                for co in ch_im_idx.dom:
                    c_o, ao = ch_im_idx[co], let(az_adj_im_t[mu, co])
                    for bi2 in vi.dom:
                        d_ring_t[g, j, c_o, bi2] += ao * vi[bi2]


@kernel
def taylor_bessel_e2l_radial_tiled_cpu_kernel(
    d_pos_t: Arr[
        Fin[_n_g_c], Fin[_n_lam_c], Fin[_n_ch_p_c], Fin[tile_b], _T_val_c
    ],
    d_neg_t: Arr[
        Fin[_n_g_c], Fin[_n_lam_c], Fin[_n_ch_p_c], Fin[tile_b], _T_val_c
    ],
    ev_id: Arr[Fin[_n_ch_p_c], _rad_ev_c, Fin[_n_ev_c]],
    od_id: Arr[Fin[_n_ch_p_c], _rad_od_c, Fin[_n_od_c]],
    rad_e2t_ev: Arr[Fin[_n_lam_c], Fin[_n_ev_c], _T_mat_c],
    rad_e2t_od: Arr[Fin[_n_lam_c], Fin[_n_od_c], _T_mat_c],
    ev_mode_flat: Arr[Fin[_n_ev_c], Distinct[Fin[_n_modes_c]]],
    od_mode_flat: Arr[Fin[_n_od_c], Distinct[Fin[_n_modes_c]]],
    scale: _T_mat_c,
    loc_out: Arr[Fin[_n_g_c], Fin[tile_b], Fin[_n_modes_c], _T_out_c],
    *, tile_b: Const[int] = 8, accumulate: Const[bool] = False,
    neg_odd: Const[bool] = True,
):
    """Box-tiled gather-free AVX-512 parity-split radial E2T/E2L (8x reuse)."""
    for g in loc_out.dom:
        loc_ev = scratch((ev_mode_flat.dom, Fin[tile_b]), dtype=_T_out_c)
        loc_od = scratch((od_mode_flat.dom, Fin[tile_b]), dtype=_T_out_c)
        for idx_z, loc_z in ((ev_mode_flat, loc_ev), (od_mode_flat, loc_od)):
            for i0 in idx_z.dom:
                for bi0 in loc_out.dom[g]:
                    loc_z[i0, bi0] = 0.0
        for j in d_pos_t.dom[g]:
            for c in d_pos_t.dom[g, j]:
                d_sum = scratch((Fin[tile_b],), dtype=_T_val_c)
                d_diff = scratch((Fin[tile_b],), dtype=_T_val_c)
                for bi_d in d_sum.dom:
                    dp, dn = d_pos_t[g, j, c, bi_d], d_neg_t[g, j, c, bi_d]
                    d_sum[bi_d] = dp + dn
                    d_diff[bi_d] = (dn - dp) if neg_odd else (dp - dn)
                for re in ev_id.dom[c]:
                    ie, we = ev_id[c, re], let(rad_e2t_ev[j, ev_id[c, re]])
                    for bi in d_sum.dom:
                        loc_ev[ie, bi] += we * d_sum[bi]
                for ro in od_id.dom[c]:
                    io, wo = od_id[c, ro], let(rad_e2t_od[j, od_id[c, ro]])
                    for bi2 in d_diff.dom:
                        loc_od[io, bi2] += wo * d_diff[bi2]
        for lp, mf in ((loc_ev, ev_mode_flat), (loc_od, od_mode_flat)):
            _emit_bessel_e2l_store(
                loc_out, lp, mf, scale, g, loc_out.dom[g], accumulate
            )


@kernel
def taylor_rsr_cyclic_m2m_cpu_kernel(
    mpole_child: Arr[Fin[_n_ch_box_c], Fin[_n_mc_c], _T_val_c],
    child_ids: Arr[
        Fin[_n_g_c], Fin[tile_p], Fin[2], Fin[2], Fin[2], Fin[_n_ch_box_c]
    ],
    child_valid: Arr[
        Fin[_n_g_c], Fin[tile_p], Fin[2], Fin[2], Fin[2], _T_mat_c
    ],
    ch_sz: Arr[Fin[_n_mc_c], _T_mat_c], mid_sz: Arr[Fin[_n_mid_c], _T_mat_c],
    mid_pz: Arr[Fin[_n_mid_c], Fin[2]], par_pz: Arr[Fin[_n_mp_c], Fin[2]],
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
    dst_parent: Arr[Fin[_n_g_c], Fin[tile_p], Distinct[Fin[_n_par_box_c]]],
    mpole_parent: Arr[Fin[_n_par_box_c], Fin[_n_mp_c], _T_out_c],
    *, tile_p: Const[int] = 8,
):
    """Parent-tiled AVX-512 Fused Cyclic ``8 -> 4 -> 2 -> 1`` RSR M2M."""
    for g in child_ids.dom:
        gd = child_ids.dom[g]
        eo_ch = scratch(
            (Fin[2], Fin[2], Fin[2], mpole_child.dom[0], Fin[tile_p]),
            dtype=_T_out_c,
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
                    for bi0 in gd:
                        mp0 = (
                            child_valid[g, bi0, 0, sy, sx]
                            * mpole_child[child_ids[g, bi0, 0, sy, sx], mu0]
                        )
                        mn0 = (
                            sz_c * child_valid[g, bi0, 1, sy, sx]
                            * mpole_child[child_ids[g, bi0, 1, sy, sx], mu0]
                        )
                        eo_ch[sx, sy, 0, mu0, bi0] = mp0 + mn0
                        eo_ch[sx, sy, 1, mu0, bi0] = mp0 - mn0
                _emit_rsr_csr(t1_col, t1_val, eo_ch, u1, (sx, sy), gd, pz=mid_pz)
                _emit_rsr_csr(wm_t_col, wm_t_val, u1, w1, (sx, sy), gd)
            _emit_rsr_eo_fold(mid_sz, w1, eo_m, (sx,), (sx,), gd)
            _emit_rsr_csr(t2_col, t2_val, eo_m, t2, (sx,), gd, pz=mid_pz)
            _emit_rsr_csr(wm_t_col, wm_t_val, t2, ux, (sx,), gd)
        _emit_rsr_eo_fold(mid_sz, ux, eo_x, (), (), gd)
        _emit_rsr_csr(t3_col, t3_val, eo_x, par_t, (), gd, pz=par_pz)
        for r5 in par_pz.dom:
            for j5 in wp_t_col.dom[r5]:
                c5, w5 = wp_t_col[r5, j5], let(wp_t_val[r5, j5])
                for bi_w5 in par_t.dom[r5]:
                    mpole_parent[dst_parent[g, bi_w5], r5] += w5 * par_t[c5, bi_w5]


@kernel
def taylor_rsr_cyclic_l2l_cpu_kernel(
    loc_parent: Arr[Fin[_n_par_box_c], Fin[_n_mp_c], _T_val_c],
    src_parent: Arr[Fin[_n_g_c], Fin[tile_p], Fin[_n_par_box_c]],
    ch_sz: Arr[Fin[_n_mc_c], _T_mat_c], mid_sz: Arr[Fin[_n_mid_c], _T_mat_c],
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
    grp_child_bi: Arr[Fin[_n_g_c], _rsr_oct_ch_c, Fin[tile_p]],
    grp_child_oct: Arr[Fin[_n_g_c], _rsr_oct_ch_c, Fin[8]],
    loc_child: Arr[Fin[_n_ch_box_c], Fin[_n_mc_c], _T_out_c],
    *, tile_p: Const[int] = 8,
):
    """Parent-tiled AVX-512 Fused Cyclic ``1 -> 2 -> 4 -> 8`` RSR L2L."""
    for g in src_parent.dom:
        gd = src_parent.dom[g]
        lp_t = scratch((loc_parent.dom[0], Fin[tile_p]), dtype=_T_out_c)
        v0 = scratch((loc_parent.dom[0], Fin[tile_p]), dtype=_T_out_c)
        vx = scratch((Fin[2], mid_sz.dom, Fin[tile_p]), dtype=_T_out_c)
        vy_in = scratch((Fin[2], mid_sz.dom, Fin[tile_p]), dtype=_T_out_c)
        vy = scratch((Fin[2], Fin[2], mid_sz.dom, Fin[tile_p]), dtype=_T_out_c)
        vz_in = scratch((Fin[2], Fin[2], mid_sz.dom, Fin[tile_p]), dtype=_T_out_c)
        vc_all = scratch((Fin[8], ch_sz.dom, Fin[tile_p]), dtype=_T_out_c)
        for r_in in loc_parent.dom[0]:
            for bi_in in gd:
                lp_t[r_in, bi_in] = loc_parent[src_parent[g, bi_in], r_in]
        _emit_rsr_csr(wp_col, wp_val, lp_t, v0, (), gd)
        _emit_rsr_eo_split(
            mid_sz, t3e_col, t3e_val, t3o_col, t3o_val, v0, vx, (), (0,), (1,), gd
        )
        for sx in vx.dom:
            _emit_rsr_csr(wm_col, wm_val, vx, vy_in, (sx,), gd)
            _emit_rsr_eo_split(
                mid_sz, t2e_col, t2e_val, t2o_col, t2o_val,
                vy_in, vy, (sx,), (sx, 0), (sx, 1), gd,
            )
            for sy in vy.dom[sx]:
                _emit_rsr_csr(wm_col, wm_val, vy, vz_in, (sx, sy), gd)
                oc_p = sx + sy * 2
                _emit_rsr_eo_split(
                    ch_sz, t1e_col, t1e_val, t1o_col, t1o_val,
                    vz_in, vc_all, (sx, sy), (oc_p,), (oc_p + 4,), gd,
                )
        for ic in grp_child_dst.dom[g]:
            dst, bi_sc, oc_sc = (
                grp_child_dst[g, ic], grp_child_bi[g, ic], grp_child_oct[g, ic]
            )
            for mu_out in ch_sz.dom:
                loc_child[dst, mu_out] += vc_all[oc_sc, mu_out, bi_sc]


@kernel
def taylor_l2p_contig_cpu_kernel(
    loc: Arr[Fin[_n_src_c], Fin[_n_modes_c], _T_val_c],
    src_idx: Arr[Fin[_n_boxes_c], Fin[_n_src_c]],
    l2p_mat_t: Arr[Fin[_n_q_c], Fin[_n_modes_c], _T_mat_c],
    box_gidx: Arr[Fin[_n_boxes_c], Fin[_n_q_c], Distinct[Fin[_n_pts_c]]],
    pot: Arr[Fin[_n_pts_c], _T_out_c], *, accumulate: Const[bool] = False,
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
