# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
# pyright: reportGeneralTypeIssues=false
"""Register-resident ``monomial_exp`` and Bessel radial/azimuthal/E2E kernels."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from loopty import Arr, Const, Fin, kernel, let, reduce_sum, scratch
from loopty.math import where

from volumential.fmm.taylor_m2l.kernels import _common as _c


def _lam_bit_pow(bits: Any, lp: Any, j: Any, idx: Any) -> Any:
    """Compute ``lam^m`` via 5-bit binary decomposition."""
    return (
        where(bits[0, idx] != 0, lp[0, j], 1.0)
        * where(bits[1, idx] != 0, lp[1, j], 1.0)
        * where(bits[2, idx] != 0, lp[2, j], 1.0)
        * where(bits[3, idx] != 0, lp[3, j], 1.0)
        * where(bits[4, idx] != 0, lp[4, j], 1.0)
    )


def _sep_phi(
    dec_pow: Any, u_re: Any, u_im: Any, v_re: Any, v_im: Any,
    du_abs: Any, du_sgn: Any, dv_abs: Any, dv_sgn: Any, dd_idx: Any,
    c: Any, mu: Any,
) -> tuple[Any, Any]:
    """Compute separable 1D-factored 3D shift ``(phi_re, phi_im)``."""
    ua, va = du_abs[c], dv_abs[c]
    dv = dec_pow[dd_idx[c], mu]
    ur, ui = u_re[ua, mu], du_sgn[c] * u_im[ua, mu]
    vr, vi = v_re[va, mu], dv_sgn[c] * v_im[va, mu]
    return dv * (ur * vr - ui * vi), dv * (ur * vi + ui * vr)


def _emit_horner_t2e_step(
    f_buf: Any, acc: Any, lam_pows: Any, b: Any, j: Any, r: Any, c: Any,
    gammas: tuple[int, ...],
) -> None:
    """Emit one Horner radial step over *gammas*."""
    for g_i in gammas:
        if r == 0:
            acc[b, j, r, c, g_i] = f_buf[b, g_i, r, c]
        else:
            acc[b, j, r, c, g_i] = (
                acc[b, j, r - 1, c, g_i] * lam_pows[1, j] + f_buf[b, g_i, r, c]
            )


def _emit_e2t_lp_step(
    lp: Any, m_bits_lsb: Any, lam_pows: Any, r_valid_m: Any,
    b: Any, j: Any, r: Any, mi: Any,
) -> None:
    """Emit one E2T radial power step into *lp*."""
    if r == 0:
        lp[b, j, r, mi] = _lam_bit_pow(m_bits_lsb, lam_pows, j, mi)
    else:
        lp[b, j, r, mi] = (
            lp[b, j, r - 1, mi] * lam_pows[1, j] * r_valid_m[r, mi]
        )


def _emit_reinsch_step(
    st: Any, c_ring: Any, b: Any, mu: Any, j: Any, step: Any,
    m_idx: Any, coef2: Any, sgn2: Any,
) -> None:
    """Emit one 2-channel Reinsch Goertzel--Clenshaw step."""
    for cs in (0, 1):
        k0, k1 = 2 * cs, 2 * cs + 1
        if step == 0:
            st[b, mu, step, k0] = c_ring[b, j, cs, m_idx]
            st[b, mu, step, k1] = c_ring[b, j, cs, m_idx]
        else:
            st[b, mu, step, k0] = (
                c_ring[b, j, cs, m_idx]
                + coef2 * st[b, mu, step - 1, k1]
                + sgn2 * st[b, mu, step - 1, k0]
            )
            st[b, mu, step, k1] = (
                st[b, mu, step, k0] + sgn2 * st[b, mu, step - 1, k1]
            )


def _emit_sep_e2e_scalar(
    v_re: Any, v_im: Any, pair_sbox: Any, pair_cid: Any,
    dec_pow: Any, u_re: Any, u_im: Any, v_re_p: Any, v_im_p: Any,
    du_abs: Any, du_sgn: Any, dv_abs: Any, dv_sgn: Any, dd_idx: Any,
    load_w: Callable[[Any, Any], tuple[Any, Any]], *, dtype: Any, zero: Any,
) -> None:
    """Emit scalar separable CSR E2E body for FP64/FP32 or FP16 storage."""
    for t in v_re.dom:
        for mu in v_re.dom[t]:
            acc = scratch(Fin[2], dtype=dtype)
            acc[0], acc[1] = zero, zero
            for j in pair_sbox.dom[t]:
                s, c = pair_sbox[t, j], pair_cid[t, j]
                pr, pi = _sep_phi(
                    dec_pow, u_re, u_im, v_re_p, v_im_p,
                    du_abs, du_sgn, dv_abs, dv_sgn, dd_idx, c, mu,
                )
                wr, wi = load_w(s, mu)
                acc[0] += pr * wr - pi * wi
                acc[1] += pr * wi + pi * wr
            v_re[t, mu], v_im[t, mu] = acc[0], acc[1]


@kernel
def taylor_t2e_bessel_radial_kernel(
    mp_frame: Arr[Fin[_c.n_boxes], Fin[_c.n_modes], _c.T_val],
    w_ev: Arr[Fin[_c.n_sec_ev], Fin[_c.n_lam], Fin[_c.n_ch_p], _c.T_mat],
    idx_ev: Arr[Fin[_c.n_sec_ev], Fin[_c.n_ch_p], Fin[_c.n_modes]],
    w_od: Arr[Fin[_c.n_sec_od], Fin[_c.n_lam], Fin[_c.n_ch_p], _c.T_mat],
    idx_od: Arr[Fin[_c.n_sec_od], Fin[_c.n_ch_p], Fin[_c.n_modes]],
    c_pos: Arr[Fin[_c.n_boxes], Fin[_c.n_lam], Fin[_c.n_ch_p], _c.T_out],
    c_neg: Arr[Fin[_c.n_boxes], Fin[_c.n_lam], Fin[_c.n_ch_p], _c.T_out],
):
    """Evaluate paired ``+d`` and ``-d`` Spherical Bessel radial T2E rings."""
    for b in c_pos.dom:
        for j in c_pos.dom[b]:
            for c in c_pos.dom[b, j]:
                ev = reduce_sum(
                    w_ev[k, j, c] * mp_frame[b, idx_ev[k, c]] for k in w_ev.dom
                )
                od = reduce_sum(
                    w_od[k, j, c] * mp_frame[b, idx_od[k, c]] for k in w_od.dom
                )
                c_pos[b, j, c], c_neg[b, j, c] = ev + od, ev - od


@kernel
def taylor_e2t_bessel_radial_kernel(
    d_pos: Arr[Fin[_c.n_boxes], Fin[2], Fin[_c.n_lam], Fin[_c.n_m], _c.T_val],
    d_neg: Arr[Fin[_c.n_boxes], Fin[2], Fin[_c.n_lam], Fin[_c.n_m], _c.T_val],
    w_e2t: Arr[Fin[_c.n_ch_pm], Fin[_c.n_lam], Fin[_c.n_modes], _c.T_mat],
    ch_cs: Arr[Fin[_c.n_ch_pm], Fin[_c.n_modes], Fin[2]],
    ch_m: Arr[Fin[_c.n_ch_pm], Fin[_c.n_modes], Fin[_c.n_m]],
    pz_sgn: Arr[Fin[_c.n_modes], _c.T_mat],
    scale: _c.T_mat,
    loc_out: Arr[Fin[_c.n_boxes], Fin[_c.n_modes], _c.T_out],
    *, accumulate: Const[bool] = False,
):
    """Contract paired ``+d`` and ``-d`` azimuthal rings via Bessel adjoint."""
    for b in loc_out.dom:
        for mu in loc_out.dom[b]:
            sgn = pz_sgn[mu]
            val = scale * reduce_sum(
                w_e2t[k, j, mu] * (
                    sgn * d_pos[b, ch_cs[k, mu], j, ch_m[k, mu]]
                    + d_neg[b, ch_cs[k, mu], j, ch_m[k, mu]]
                )
                for k in w_e2t.dom for j in d_pos.dom[b, 0]
            )
            if accumulate:
                loc_out[b, mu] += val
            else:
                loc_out[b, mu] = val


@kernel
def taylor_t2e_radial_horner_kernel(
    f_buf: Arr[Fin[_c.n_boxes], Fin[2], Fin[_c.n_rad], Fin[_c.n_ch_p], _c.T_val],
    lam_pows: Arr[Fin[5], Fin[_c.n_lam], _c.T_mat],
    s_rho: Arr[Fin[_c.n_lam], _c.T_mat],
    ch_bits_lsb: Arr[Fin[5], Fin[_c.n_ch_p], np.int32],
    c_pos: Arr[Fin[_c.n_boxes], Fin[_c.n_lam], Fin[_c.n_ch_p], _c.T_out],
    c_neg: Arr[Fin[_c.n_boxes], Fin[_c.n_lam], Fin[_c.n_ch_p], _c.T_out],
):
    """Evaluate 2nd-order monomial T2E radial polynomials via register Horner."""
    nr = f_buf.dom[0, 0].size
    acc = Arr.zeros(
        (c_pos.dom.size, c_pos.dom[0].size, nr, c_pos.dom[0, 0].size, 2),
        dtype=_c.T_out,
    )
    for b in c_pos.dom:
        for j in c_pos.dom[b]:
            for r in f_buf.dom[b, 0]:
                for c in c_pos.dom[b, j]:
                    _emit_horner_t2e_step(f_buf, acc, lam_pows, b, j, r, c, (0, 1))
                    if r == nr - 1:
                        lm = _lam_bit_pow(ch_bits_lsb, lam_pows, j, c)
                        ev = lm * acc[b, j, r, c, 0]
                        od = (lm * s_rho[j]) * acc[b, j, r, c, 1]
                        c_pos[b, j, c], c_neg[b, j, c] = ev + od, ev - od


@kernel
def taylor_t2e_biharmonic_radial_horner_kernel(
    f_buf: Arr[Fin[_c.n_boxes], Fin[4], Fin[_c.n_rad], Fin[_c.n_ch_p], _c.T_val],
    lam_pows: Arr[Fin[5], Fin[_c.n_lam], _c.T_mat],
    s_rho: Arr[Fin[_c.n_lam], _c.T_mat],
    ch_bits_lsb: Arr[Fin[5], Fin[_c.n_ch_p], np.int32],
    c_pos0: Arr[Fin[_c.n_boxes], Fin[_c.n_lam], Fin[_c.n_ch_p], _c.T_out],
    c_neg0: Arr[Fin[_c.n_boxes], Fin[_c.n_lam], Fin[_c.n_ch_p], _c.T_out],
    c_pos1: Arr[Fin[_c.n_boxes], Fin[_c.n_lam], Fin[_c.n_ch_p], _c.T_out],
    c_neg1: Arr[Fin[_c.n_boxes], Fin[_c.n_lam], Fin[_c.n_ch_p], _c.T_out],
):
    """Evaluate 4th-order Biharmonic 2-channel T2E radial via register Horner."""
    nr = f_buf.dom[0, 0].size
    acc = Arr.zeros(
        (c_pos0.dom.size, c_pos0.dom[0].size, nr, c_pos0.dom[0, 0].size, 4),
        dtype=_c.T_out,
    )
    for b in c_pos0.dom:
        for j in c_pos0.dom[b]:
            for r in f_buf.dom[b, 0]:
                for c in c_pos0.dom[b, j]:
                    _emit_horner_t2e_step(
                        f_buf, acc, lam_pows, b, j, r, c, (0, 1, 2, 3)
                    )
                    if r == nr - 1:
                        sr = s_rho[j]
                        sr2 = sr * sr
                        lm = _lam_bit_pow(ch_bits_lsb, lam_pows, j, c)
                        p0 = lm * acc[b, j, r, c, 0]
                        p1 = (lm * sr) * acc[b, j, r, c, 1]
                        p2 = (lm * sr2) * acc[b, j, r, c, 2]
                        p3 = (lm * sr2 * sr) * acc[b, j, r, c, 3]
                        ev0, od0 = p0 + p2, p1 + p3
                        ev1, od1 = -2.0 * p2, -p1 - 3.0 * p3
                        c_pos0[b, j, c], c_neg0[b, j, c] = ev0 + od0, ev0 - od0
                        c_pos1[b, j, c], c_neg1[b, j, c] = ev1 + od1, ev1 - od1


@kernel
def taylor_t2e_azimuthal_rec_kernel(
    c_ring: Arr[Fin[_c.n_boxes], Fin[_c.n_lam], Fin[2], Fin[_c.n_m], _c.T_val],
    ring_of_mode: Arr[Fin[_c.n_exp], Fin[_c.n_lam]],
    cos_phi: Arr[Fin[_c.n_exp], _c.T_mat], sin_phi: Arr[Fin[_c.n_exp], _c.T_mat],
    c2_mode: Arr[Fin[_c.n_exp], _c.T_mat], s2_mode: Arr[Fin[_c.n_exp], _c.T_mat],
    sgn2_mode: Arr[Fin[_c.n_exp], _c.T_mat],
    coef2_mode: Arr[Fin[_c.n_exp], _c.T_mat],
    even_m_rev: Arr[Fin[_c.n_p_even], Fin[_c.n_m]],
    odd_m_rev: Arr[Fin[_c.n_p_odd], Fin[_c.n_m]],
    zero_m: Arr[Fin[1], Fin[_c.n_m]],
    w_re: Arr[Fin[_c.n_boxes], Fin[_c.n_exp], _c.T_out],
    w_im: Arr[Fin[_c.n_boxes], Fin[_c.n_exp], _c.T_out],
):
    """Synthesize directional exponential modes via Reinsch Goertzel--Clenshaw."""
    n_pe, n_po = even_m_rev.dom.size, odd_m_rev.dom.size
    se = Arr.zeros((w_re.dom.size, w_re.dom[0].size, n_pe, 4), dtype=_c.T_out)
    so = Arr.zeros((w_re.dom.size, w_re.dom[0].size, n_po, 4), dtype=_c.T_out)
    for b in w_re.dom:
        for mu in w_re.dom[b]:
            j, m0 = ring_of_mode[mu], zero_m[0]
            c1, s1 = let(cos_phi[mu]), let(sin_phi[mu])
            c2, s2 = let(c2_mode[mu]), let(s2_mode[mu])
            sgn2, coef2 = let(sgn2_mode[mu]), let(coef2_mode[mu])
            for e in even_m_rev.dom:
                _emit_reinsch_step(
                    se, c_ring, b, mu, j, e, even_m_rev[e], coef2, sgn2
                )
                if e == n_pe - 1:
                    w_re[b, mu] = (
                        c_ring[b, j, 0, m0] + sgn2 * se[b, mu, e, 0]
                        + (c2 - sgn2) * se[b, mu, e, 1] + s2 * se[b, mu, e, 3]
                    )
            for o in odd_m_rev.dom:
                _emit_reinsch_step(
                    so, c_ring, b, mu, j, o, odd_m_rev[o], coef2, sgn2
                )
                if o == n_po - 1:
                    oc = where(
                        sgn2 > 0.0, so[b, mu, o, 0],
                        2.0 * so[b, mu, o, 1] - so[b, mu, o, 0],
                    )
                    os_ = where(
                        sgn2 > 0.0, 2.0 * so[b, mu, o, 3] - so[b, mu, o, 2],
                        so[b, mu, o, 2],
                    )
                    w_im[b, mu] = oc * c1 + os_ * s1


@kernel
def taylor_e2e_sep_csr_kernel(
    w_re: Arr[Fin[_c.n_src_boxes], Fin[_c.n_exp], _c.T_val],
    w_im: Arr[Fin[_c.n_src_boxes], Fin[_c.n_exp], _c.T_val],
    dec_pow: Arr[Fin[2], Fin[_c.n_exp], _c.T_mat],
    u_re_pow: Arr[Fin[4], Fin[_c.n_exp], _c.T_mat],
    u_im_pow: Arr[Fin[4], Fin[_c.n_exp], _c.T_mat],
    v_re_pow: Arr[Fin[4], Fin[_c.n_exp], _c.T_mat],
    v_im_pow: Arr[Fin[4], Fin[_c.n_exp], _c.T_mat],
    cid_du_abs: Arr[Fin[_c.n_cids], Fin[4]],
    cid_du_sgn: Arr[Fin[_c.n_cids], _c.T_mat],
    cid_dv_abs: Arr[Fin[_c.n_cids], Fin[4]],
    cid_dv_sgn: Arr[Fin[_c.n_cids], _c.T_mat],
    cid_dd_idx: Arr[Fin[_c.n_cids], Fin[2]],
    pair_sbox: Arr[Fin[_c.n_tgt_boxes], _c.pairs, Fin[_c.n_src_boxes]],
    pair_cid: Arr[Fin[_c.n_tgt_boxes], _c.pairs, Fin[_c.n_cids]],
    v_re: Arr[Fin[_c.n_tgt_boxes], Fin[_c.n_exp], _c.T_out],
    v_im: Arr[Fin[_c.n_tgt_boxes], Fin[_c.n_exp], _c.T_out],
):
    """Separable 1D-factored diagonal E2E shift & accumulate across CSR cousins."""
    _emit_sep_e2e_scalar(
        v_re, v_im, pair_sbox, pair_cid, dec_pow, u_re_pow, u_im_pow,
        v_re_pow, v_im_pow, cid_du_abs, cid_du_sgn, cid_dv_abs, cid_dv_sgn,
        cid_dd_idx, lambda s, mu: (w_re[s, mu], w_im[s, mu]),
        dtype=_c.T_out, zero=0.0,
    )


@kernel
def taylor_e2e_sep_fp16_csr_kernel(
    w_re_bits: Arr[Fin[_c.n_src_boxes], Fin[_c.n_exp], np.uint16],
    w_im_bits: Arr[Fin[_c.n_src_boxes], Fin[_c.n_exp], np.uint16],
    w_re_scales: Arr[Fin[_c.n_src_boxes], np.float32],
    w_im_scales: Arr[Fin[_c.n_src_boxes], np.float32],
    dec_pow: Arr[Fin[2], Fin[_c.n_exp], np.float32],
    u_re_pow: Arr[Fin[4], Fin[_c.n_exp], np.float32],
    u_im_pow: Arr[Fin[4], Fin[_c.n_exp], np.float32],
    v_re_pow: Arr[Fin[4], Fin[_c.n_exp], np.float32],
    v_im_pow: Arr[Fin[4], Fin[_c.n_exp], np.float32],
    cid_du_abs: Arr[Fin[_c.n_cids], Fin[4]],
    cid_du_sgn: Arr[Fin[_c.n_cids], np.float32],
    cid_dv_abs: Arr[Fin[_c.n_cids], Fin[4]],
    cid_dv_sgn: Arr[Fin[_c.n_cids], np.float32],
    cid_dd_idx: Arr[Fin[_c.n_cids], Fin[2]],
    pair_sbox: Arr[Fin[_c.n_tgt_boxes], _c.pairs, Fin[_c.n_src_boxes]],
    pair_cid: Arr[Fin[_c.n_tgt_boxes], _c.pairs, Fin[_c.n_cids]],
    v_re: Arr[Fin[_c.n_tgt_boxes], Fin[_c.n_exp], np.float32],
    v_im: Arr[Fin[_c.n_tgt_boxes], Fin[_c.n_exp], np.float32],
):
    """Separable 1D-factored E2E unpacking FP16 modes with FP32 accumulation."""
    _emit_sep_e2e_scalar(
        v_re, v_im, pair_sbox, pair_cid, dec_pow, u_re_pow, u_im_pow,
        v_re_pow, v_im_pow, cid_du_abs, cid_du_sgn, cid_dv_abs, cid_dv_sgn,
        cid_dd_idx,
        lambda s, mu: (
            _c._unpack_fp16_expr(w_re_bits[s, mu], w_re_scales[s]),
            _c._unpack_fp16_expr(w_im_bits[s, mu], w_im_scales[s]),
        ),
        dtype=np.float32, zero=np.float32(0.0),
    )


@kernel
def taylor_e2e_biharmonic_sep_csr_kernel(
    w0_re: Arr[Fin[_c.n_src_boxes], Fin[_c.n_exp], _c.T_val],
    w0_im: Arr[Fin[_c.n_src_boxes], Fin[_c.n_exp], _c.T_val],
    w1_re: Arr[Fin[_c.n_src_boxes], Fin[_c.n_exp], _c.T_val],
    w1_im: Arr[Fin[_c.n_src_boxes], Fin[_c.n_exp], _c.T_val],
    f_dd_pow: Arr[Fin[2], Fin[_c.n_exp], _c.T_mat],
    dec_pow: Arr[Fin[2], Fin[_c.n_exp], _c.T_mat],
    u_re_pow: Arr[Fin[4], Fin[_c.n_exp], _c.T_mat],
    u_im_pow: Arr[Fin[4], Fin[_c.n_exp], _c.T_mat],
    v_re_pow: Arr[Fin[4], Fin[_c.n_exp], _c.T_mat],
    v_im_pow: Arr[Fin[4], Fin[_c.n_exp], _c.T_mat],
    cid_du_abs: Arr[Fin[_c.n_cids], Fin[4]],
    cid_du_sgn: Arr[Fin[_c.n_cids], _c.T_mat],
    cid_dv_abs: Arr[Fin[_c.n_cids], Fin[4]],
    cid_dv_sgn: Arr[Fin[_c.n_cids], _c.T_mat],
    cid_dd_idx: Arr[Fin[_c.n_cids], Fin[2]],
    pair_sbox: Arr[Fin[_c.n_tgt_boxes], _c.pairs, Fin[_c.n_src_boxes]],
    pair_cid: Arr[Fin[_c.n_tgt_boxes], _c.pairs, Fin[_c.n_cids]],
    v0_re: Arr[Fin[_c.n_tgt_boxes], Fin[_c.n_exp], _c.T_out],
    v0_im: Arr[Fin[_c.n_tgt_boxes], Fin[_c.n_exp], _c.T_out],
    v1_re: Arr[Fin[_c.n_tgt_boxes], Fin[_c.n_exp], _c.T_out],
    v1_im: Arr[Fin[_c.n_tgt_boxes], Fin[_c.n_exp], _c.T_out],
):
    """2-channel symbolic ``(1 + lam*z) exp(-lam*z)`` Biharmonic separable E2E."""
    for t in v0_re.dom:
        for mu in v0_re.dom[t]:
            acc = scratch(Fin[4], dtype=_c.T_out)
            for k0 in (0, 1, 2, 3):
                acc[k0] = 0.0
            for j in pair_sbox.dom[t]:
                s, c = pair_sbox[t, j], pair_cid[t, j]
                pr, pi = _sep_phi(
                    dec_pow, u_re_pow, u_im_pow, v_re_pow, v_im_pow,
                    cid_du_abs, cid_du_sgn, cid_dv_abs, cid_dv_sgn,
                    cid_dd_idx, c, mu,
                )
                fd = f_dd_pow[cid_dd_idx[c], mu]
                w0r, w0i = w0_re[s, mu], w0_im[s, mu]
                c0r, c0i = fd * w0r + w1_re[s, mu], fd * w0i + w1_im[s, mu]
                acc[0] += pr * c0r - pi * c0i
                acc[1] += pr * c0i + pi * c0r
                acc[2] += pr * w0r - pi * w0i
                acc[3] += pr * w0i + pi * w0r
            v0_re[t, mu], v0_im[t, mu] = acc[0], acc[1]
            v1_re[t, mu], v1_im[t, mu] = acc[2], acc[3]


@kernel
def taylor_biharmonic_monopole_csr_kernel(
    mpole: Arr[Fin[_c.n_src_boxes], Fin[_c.n_modes], _c.T_val],
    pair_sbox: Arr[Fin[_c.n_tgt_boxes], _c.pairs, Fin[_c.n_src_boxes]],
    zero_mode: Arr[Fin[1], Fin[_c.n_modes]],
    const_scale: _c.T_mat,
    loc: Arr[Fin[_c.n_tgt_boxes], Fin[_c.n_modes], _c.T_out],
):
    """Accumulate the analytic Biharmonic ``C_const * M_0`` monopole term."""
    for t in pair_sbox.dom:
        m0 = zero_mode[0]
        s_m0 = reduce_sum(mpole[pair_sbox[t, j], m0] for j in pair_sbox.dom[t])
        loc[t, m0] += const_scale * s_m0


@kernel
def taylor_e2e_merge_kernel(
    w_re: Arr[Fin[_c.n_src_boxes], Fin[_c.n_exp], _c.T_val],
    w_im: Arr[Fin[_c.n_src_boxes], Fin[_c.n_exp], _c.T_val],
    slab_children: Arr[Fin[_c.n_slabs], Fin[_c.n_merge_k], Fin[_c.n_src_boxes]],
    slab_valid: Arr[Fin[_c.n_slabs], Fin[_c.n_merge_k], _c.T_mat],
    sh_re: Arr[Fin[_c.n_merge_k], Fin[_c.n_exp], _c.T_mat],
    sh_im: Arr[Fin[_c.n_merge_k], Fin[_c.n_exp], _c.T_mat],
    u_re: Arr[Fin[_c.n_slabs], Fin[_c.n_exp], _c.T_out],
    u_im: Arr[Fin[_c.n_slabs], Fin[_c.n_exp], _c.T_out],
):
    """Merge 2 or 4 child exponential arrays into parent-slab representations."""
    for sl in u_re.dom:
        for mu in u_re.dom[sl]:
            acc = scratch(Fin[2], dtype=_c.T_out)
            acc[0], acc[1] = 0.0, 0.0
            for c in slab_children.dom[sl]:
                sc, val = slab_children[sl, c], slab_valid[sl, c]
                wr, wi = val * w_re[sc, mu], val * w_im[sc, mu]
                pr, pi = sh_re[c, mu], sh_im[c, mu]
                acc[0] += pr * wr - pi * wi
                acc[1] += pr * wi + pi * wr
            u_re[sl, mu], u_im[sl, mu] = acc[0], acc[1]


@kernel
def taylor_e2e_split_z_kernel(
    q_re: Arr[Fin[_c.n_slabs], Fin[_c.n_exp], _c.T_val],
    q_im: Arr[Fin[_c.n_slabs], Fin[_c.n_exp], _c.T_val],
    tgt_slab0: Arr[Fin[_c.n_tgt_boxes], Fin[_c.n_slabs]],
    tgt_slab1: Arr[Fin[_c.n_tgt_boxes], Fin[_c.n_slabs]],
    tgt_has1: Arr[Fin[_c.n_tgt_boxes], _c.T_mat],
    tgt_use_decay0: Arr[Fin[_c.n_tgt_boxes], np.int32],
    tgt_xy_id: Arr[Fin[_c.n_tgt_boxes], Fin[4]],
    decay_one: Arr[Fin[_c.n_exp], _c.T_mat],
    xy_re: Arr[Fin[4], Fin[_c.n_exp], _c.T_mat],
    xy_im: Arr[Fin[4], Fin[_c.n_exp], _c.T_mat],
    v_re: Arr[Fin[_c.n_tgt_boxes], Fin[_c.n_exp], _c.T_out],
    v_im: Arr[Fin[_c.n_tgt_boxes], Fin[_c.n_exp], _c.T_out],
):
    """Distribute shifted ``±z`` parent slabs back to child target boxes."""
    for t in v_re.dom:
        for mu in v_re.dom[t]:
            s0, s1, h1 = tgt_slab0[t], tgt_slab1[t], tgt_has1[t]
            d0 = where(tgt_use_decay0[t] != 0, decay_one[mu], 1.0)
            ar = d0 * q_re[s0, mu] + h1 * q_re[s1, mu]
            ai = d0 * q_im[s0, mu] + h1 * q_im[s1, mu]
            xy = tgt_xy_id[t]
            pr, pi = xy_re[xy, mu], xy_im[xy, mu]
            v_re[t, mu], v_im[t, mu] = pr * ar - pi * ai, pr * ai + pi * ar


@kernel
def taylor_e2e_split_y_kernel(
    q_re: Arr[Fin[_c.n_slabs], Fin[_c.n_exp], _c.T_val],
    q_im: Arr[Fin[_c.n_slabs], Fin[_c.n_exp], _c.T_val],
    tgt_slab: Arr[Fin[_c.n_tgt_boxes], Fin[_c.n_slabs]],
    tgt_x_id: Arr[Fin[_c.n_tgt_boxes], Fin[2]],
    x_re: Arr[Fin[2], Fin[_c.n_exp], _c.T_mat],
    x_im: Arr[Fin[2], Fin[_c.n_exp], _c.T_mat],
    v_re: Arr[Fin[_c.n_tgt_boxes], Fin[_c.n_exp], _c.T_out],
    v_im: Arr[Fin[_c.n_tgt_boxes], Fin[_c.n_exp], _c.T_out],
):
    """Distribute shifted ``±y`` 1D-merged slabs back to child target boxes."""
    for t in v_re.dom:
        for mu in v_re.dom[t]:
            sl, xi = tgt_slab[t], tgt_x_id[t]
            ar, ai = q_re[sl, mu], q_im[sl, mu]
            pr, pi = x_re[xi, mu], x_im[xi, mu]
            v_re[t, mu], v_im[t, mu] = pr * ar - pi * ai, pr * ai + pi * ar


@kernel
def taylor_e2t_azimuthal_rec_kernel(
    v_re: Arr[Fin[_c.n_boxes], Fin[_c.n_exp], _c.T_val],
    v_im: Arr[Fin[_c.n_boxes], Fin[_c.n_exp], _c.T_val],
    ring_mode_rev_idx: Arr[Fin[_c.n_lam], Fin[_c.n_rmax], Fin[_c.n_exp]],
    ring_valid: Arr[Fin[_c.n_lam], Fin[_c.n_rmax], _c.T_mat],
    jm_ring: Arr[Fin[_c.n_jm], Fin[_c.n_lam]],
    jm_is_odd: Arr[Fin[_c.n_jm], np.int32],
    reinsch_coeff: Arr[Fin[_c.n_jm], _c.T_mat],
    reinsch_sgn: Arr[Fin[_c.n_jm], _c.T_mat],
    cos_out_scale: Arr[Fin[_c.n_jm], _c.T_mat],
    sin_out_scale: Arr[Fin[_c.n_jm], _c.T_mat],
    d_out: Arr[Fin[_c.n_boxes], Fin[2], Fin[_c.n_jm], _c.T_out],
):
    """Single-launch adjoint azimuthal Reinsch Goertzel--Clenshaw recurrence."""
    n_rm = ring_mode_rev_idx.dom[0].size
    st = Arr.zeros((d_out.dom.size, n_rm, jm_ring.dom.size, 2), dtype=_c.T_out)
    for b in d_out.dom:
        for r in ring_mode_rev_idx.dom[0]:
            for k in jm_ring.dom:
                jl = jm_ring[k]
                mu = ring_mode_rev_idx[jl, r]
                xv = ring_valid[jl, r] * where(
                    jm_is_odd[k] != 0, v_im[b, mu], v_re[b, mu]
                )
                coeff, sgn = reinsch_coeff[k], reinsch_sgn[k]
                if r == 0:
                    st[b, r, k, 0], st[b, r, k, 1] = xv, xv
                else:
                    st[b, r, k, 0] = (
                        xv + coeff * st[b, r - 1, k, 1]
                        + sgn * st[b, r - 1, k, 0]
                    )
                    st[b, r, k, 1] = st[b, r, k, 0] + sgn * st[b, r - 1, k, 1]
                if r == n_rm - 1:
                    sv, uv = st[b, r, k, 0], st[b, r, k, 1]
                    d_out[b, 0, k] = cos_out_scale[k] * where(
                        sgn > 0.0, sv, 2.0 * uv - sv
                    )
                    d_out[b, 1, k] = sin_out_scale[k] * where(
                        sgn > 0.0, 2.0 * uv - sv, sv
                    )


@kernel
def taylor_e2t_radial_horner_kernel(
    d_pos: Arr[Fin[_c.n_boxes], Fin[2], Fin[_c.n_lam], Fin[_c.n_m], _c.T_val],
    d_neg: Arr[Fin[_c.n_boxes], Fin[2], Fin[_c.n_lam], Fin[_c.n_m], _c.T_val],
    lam_pows: Arr[Fin[5], Fin[_c.n_lam], _c.T_mat],
    s_rho: Arr[Fin[_c.n_lam], _c.T_mat],
    m_bits_lsb: Arr[Fin[5], Fin[_c.n_m], np.int32],
    r_valid_m: Arr[Fin[_c.n_rad], Fin[_c.n_m], _c.T_mat],
    f_loc: Arr[
        Fin[_c.n_boxes], Fin[2], Fin[_c.n_rad], Fin[2], Fin[_c.n_m], _c.T_out
    ],
):
    """Contract paired ``+d`` and ``-d`` radial rings into 2nd-order slots."""
    nr = f_loc.dom[0, 0].size
    lp = Arr.zeros(
        (d_pos.dom.size, d_pos.dom[0, 0].size, nr, d_pos.dom[0, 0, 0].size),
        dtype=_c.T_out,
    )
    for b in d_pos.dom:
        for j in d_pos.dom[b, 0]:
            for r in f_loc.dom[b, 0]:
                for mi in d_pos.dom[b, 0, j]:
                    _emit_e2t_lp_step(
                        lp, m_bits_lsb, lam_pows, r_valid_m, b, j, r, mi
                    )
                    lpv = lp[b, j, r, mi]
                    lps, r_rev = lpv * s_rho[j], nr - 1 - r
                    for cs in (0, 1):
                        dp, dn = d_pos[b, cs, j, mi], d_neg[b, cs, j, mi]
                        t0, t1 = lpv * (dp + dn), lps * (dn - dp)
                        if j == 0:
                            f_loc[b, 0, r_rev, cs, mi] = t0
                            f_loc[b, 1, r_rev, cs, mi] = t1
                        else:
                            f_loc[b, 0, r_rev, cs, mi] += t0
                            f_loc[b, 1, r_rev, cs, mi] += t1


@kernel
def taylor_e2t_biharmonic_radial_horner_kernel(
    d_pos0: Arr[Fin[_c.n_boxes], Fin[2], Fin[_c.n_lam], Fin[_c.n_m], _c.T_val],
    d_neg0: Arr[Fin[_c.n_boxes], Fin[2], Fin[_c.n_lam], Fin[_c.n_m], _c.T_val],
    d_pos1: Arr[Fin[_c.n_boxes], Fin[2], Fin[_c.n_lam], Fin[_c.n_m], _c.T_val],
    d_neg1: Arr[Fin[_c.n_boxes], Fin[2], Fin[_c.n_lam], Fin[_c.n_m], _c.T_val],
    lam_pows: Arr[Fin[5], Fin[_c.n_lam], _c.T_mat],
    s_rho: Arr[Fin[_c.n_lam], _c.T_mat],
    m_bits_lsb: Arr[Fin[5], Fin[_c.n_m], np.int32],
    r_valid_m: Arr[Fin[_c.n_rad], Fin[_c.n_m], _c.T_mat],
    f_loc: Arr[
        Fin[_c.n_boxes], Fin[4], Fin[_c.n_rad], Fin[2], Fin[_c.n_m], _c.T_out
    ],
):
    """Contract paired ``+d`` and ``-d`` 2-channel Biharmonic rings."""
    nr = f_loc.dom[0, 0].size
    lp = Arr.zeros(
        (d_pos0.dom.size, d_pos0.dom[0, 0].size, nr, d_pos0.dom[0, 0, 0].size),
        dtype=_c.T_out,
    )
    for b in d_pos0.dom:
        for j in d_pos0.dom[b, 0]:
            for r in f_loc.dom[b, 0]:
                for mi in d_pos0.dom[b, 0, j]:
                    _emit_e2t_lp_step(
                        lp, m_bits_lsb, lam_pows, r_valid_m, b, j, r, mi
                    )
                    lpv, sr = lp[b, j, r, mi], s_rho[j]
                    sr2, r_rev = sr * sr, nr - 1 - r
                    for cs in (0, 1):
                        dp0, dn0 = d_pos0[b, cs, j, mi], d_neg0[b, cs, j, mi]
                        dp1, dn1 = d_pos1[b, cs, j, mi], d_neg1[b, cs, j, mi]
                        ts = (
                            lpv * (dp0 + dn0),
                            (lpv * sr) * ((dn0 - dn1) - (dp0 - dp1)),
                            (lpv * sr2) * ((dp0 - 2.0 * dp1) + (dn0 - 2.0 * dn1)),
                            (lpv * sr2 * sr)
                            * ((dn0 - 3.0 * dn1) - (dp0 - 3.0 * dp1)),
                        )
                        for gi, tv in enumerate(ts):
                            if j == 0:
                                f_loc[b, gi, r_rev, cs, mi] = tv
                            else:
                                f_loc[b, gi, r_rev, cs, mi] += tv
