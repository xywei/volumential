# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false, reportGeneralTypeIssues=false
"""Register-resident ``monomial_exp`` and Bessel radial/azimuthal/E2E kernels."""

from __future__ import annotations

import numpy as np
from loopty import Arr, Const, Fin, kernel, let, reduce_sum, scratch
from loopty.math import where

from volumential.fmm.taylor_m2l.kernels._common import (
    T_mat,
    T_out,
    T_val,
    _unpack_fp16_expr,
    n_boxes,
    n_ch_p,
    n_ch_pm,
    n_cids,
    n_exp,
    n_jm,
    n_lam,
    n_m,
    n_merge_k,
    n_modes,
    n_p_even,
    n_p_odd,
    n_rad,
    n_rmax,
    n_sec_ev,
    n_sec_od,
    n_slabs,
    n_src_boxes,
    n_tgt_boxes,
    pairs,
)


@kernel
def taylor_t2e_bessel_radial_kernel(
    mp_frame: Arr[Fin[n_boxes], Fin[n_modes], T_val],
    w_ev: Arr[Fin[n_sec_ev], Fin[n_lam], Fin[n_ch_p], T_mat],
    idx_ev: Arr[Fin[n_sec_ev], Fin[n_ch_p], Fin[n_modes]],
    w_od: Arr[Fin[n_sec_od], Fin[n_lam], Fin[n_ch_p], T_mat],
    idx_od: Arr[Fin[n_sec_od], Fin[n_ch_p], Fin[n_modes]],
    c_pos: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch_p], T_out],
    c_neg: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch_p], T_out],
):
    """Evaluate paired ``+d`` and ``-d`` Spherical Bessel radial T2E rings.

    Maps parity-blocked (or :math:`L_z`-decoupled) orthonormal Legendre
    multipoles directly into directional Fourier ring buffers ``c_pos`` and
    ``c_neg`` with unit-stride ``c`` accesses and zero monomials.
    """
    for b in c_pos.dom:
        for j in c_pos.dom[b]:
            for c in c_pos.dom[b, j]:
                ev = reduce_sum(
                    w_ev[k, j, c] * mp_frame[b, idx_ev[k, c]] for k in w_ev.dom
                )
                od = reduce_sum(
                    w_od[k, j, c] * mp_frame[b, idx_od[k, c]] for k in w_od.dom
                )
                c_pos[b, j, c] = ev + od
                c_neg[b, j, c] = ev - od


@kernel
def taylor_e2t_bessel_radial_kernel(
    d_pos: Arr[Fin[n_boxes], Fin[2], Fin[n_lam], Fin[n_m], T_val],
    d_neg: Arr[Fin[n_boxes], Fin[2], Fin[n_lam], Fin[n_m], T_val],
    w_e2t: Arr[Fin[n_ch_pm], Fin[n_lam], Fin[n_modes], T_mat],
    ch_cs: Arr[Fin[n_ch_pm], Fin[n_modes], Fin[2]],
    ch_m: Arr[Fin[n_ch_pm], Fin[n_modes], Fin[n_m]],
    pz_sgn: Arr[Fin[n_modes], T_mat],
    scale: T_mat,
    loc_out: Arr[Fin[n_boxes], Fin[n_modes], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Contract paired ``+d`` and ``-d`` azimuthal rings into Legendre local
    modes via Spherical Bessel radial adjoint.

    When :math:`L_z` decoupling is active (or in 1D/2D), ``n_ch_pm == 1`` and
    the contraction executes in :math:`O(n_\\lambda p^2)` FLOPs per box.
    """
    for b in loc_out.dom:
        for mu in loc_out.dom[b]:
            sgn = pz_sgn[mu]
            val = scale * reduce_sum(
                w_e2t[k, j, mu]
                * (
                    sgn * d_pos[b, ch_cs[k, mu], j, ch_m[k, mu]]
                    + d_neg[b, ch_cs[k, mu], j, ch_m[k, mu]]
                )
                for k in w_e2t.dom
                for j in d_pos.dom[b, 0]
            )
            if accumulate:
                loc_out[b, mu] += val
            else:
                loc_out[b, mu] = val


@kernel
def taylor_t2e_radial_horner_kernel(
    f_buf: Arr[Fin[n_boxes], Fin[2], Fin[n_rad], Fin[n_ch_p], T_val],
    lam_pows: Arr[Fin[5], Fin[n_lam], T_mat],
    s_rho: Arr[Fin[n_lam], T_mat],
    ch_bits_lsb: Arr[Fin[5], Fin[n_ch_p], np.int32],
    c_pos: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch_p], T_out],
    c_neg: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch_p], T_out],
):
    """Evaluate 2nd-order monomial T2E radial polynomials via register Horner.

    Zero ``lam_pow_deg`` tables: reads only 1D ``lam_pows`` and ``s_rho[j]``,
    evaluates the polynomial in ``lam^2`` by Horner's rule across descending
    radial slots, and scales by ``lam^m`` via 5-bit binary powers with ``c``
    innermost for 100% coalesced GPU loads and AVX SIMD vectorization on CPU.
    """
    nr = f_buf.dom[0, 0].size
    acc = Arr.zeros(
        (c_pos.dom.size, c_pos.dom[0].size, nr, c_pos.dom[0, 0].size, 2),
        dtype=T_out,
    )
    for b in c_pos.dom:
        for j in c_pos.dom[b]:
            for r in f_buf.dom[b, 0]:
                for c in c_pos.dom[b, j]:
                    if r == 0:
                        acc[b, j, r, c, 0] = f_buf[b, 0, r, c]
                        acc[b, j, r, c, 1] = f_buf[b, 1, r, c]
                    else:
                        acc[b, j, r, c, 0] = (
                            acc[b, j, r - 1, c, 0] * lam_pows[1, j]
                            + f_buf[b, 0, r, c]
                        )
                        acc[b, j, r, c, 1] = (
                            acc[b, j, r - 1, c, 1] * lam_pows[1, j]
                            + f_buf[b, 1, r, c]
                        )
                    if r == nr - 1:
                        lm = (
                            where(ch_bits_lsb[0, c] != 0, lam_pows[0, j], 1.0)
                            * where(ch_bits_lsb[1, c] != 0, lam_pows[1, j], 1.0)
                            * where(ch_bits_lsb[2, c] != 0, lam_pows[2, j], 1.0)
                            * where(ch_bits_lsb[3, c] != 0, lam_pows[3, j], 1.0)
                            * where(ch_bits_lsb[4, c] != 0, lam_pows[4, j], 1.0)
                        )
                        ev = lm * acc[b, j, r, c, 0]
                        od = (lm * s_rho[j]) * acc[b, j, r, c, 1]
                        c_pos[b, j, c] = ev + od
                        c_neg[b, j, c] = ev - od


@kernel
def taylor_t2e_biharmonic_radial_horner_kernel(
    f_buf: Arr[Fin[n_boxes], Fin[4], Fin[n_rad], Fin[n_ch_p], T_val],
    lam_pows: Arr[Fin[5], Fin[n_lam], T_mat],
    s_rho: Arr[Fin[n_lam], T_mat],
    ch_bits_lsb: Arr[Fin[5], Fin[n_ch_p], np.int32],
    c_pos0: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch_p], T_out],
    c_neg0: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch_p], T_out],
    c_pos1: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch_p], T_out],
    c_neg1: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch_p], T_out],
):
    """Evaluate 4th-order Biharmonic 2-channel T2E radial polynomials via
    register Horner directly from 1D ``lam_pows`` and ``s_rho``.
    """
    nr = f_buf.dom[0, 0].size
    acc = Arr.zeros(
        (c_pos0.dom.size, c_pos0.dom[0].size, nr, c_pos0.dom[0, 0].size, 4),
        dtype=T_out,
    )
    for b in c_pos0.dom:
        for j in c_pos0.dom[b]:
            for r in f_buf.dom[b, 0]:
                for c in c_pos0.dom[b, j]:
                    if r == 0:
                        acc[b, j, r, c, 0] = f_buf[b, 0, r, c]
                        acc[b, j, r, c, 1] = f_buf[b, 1, r, c]
                        acc[b, j, r, c, 2] = f_buf[b, 2, r, c]
                        acc[b, j, r, c, 3] = f_buf[b, 3, r, c]
                    else:
                        acc[b, j, r, c, 0] = (
                            acc[b, j, r - 1, c, 0] * lam_pows[1, j]
                            + f_buf[b, 0, r, c]
                        )
                        acc[b, j, r, c, 1] = (
                            acc[b, j, r - 1, c, 1] * lam_pows[1, j]
                            + f_buf[b, 1, r, c]
                        )
                        acc[b, j, r, c, 2] = (
                            acc[b, j, r - 1, c, 2] * lam_pows[1, j]
                            + f_buf[b, 2, r, c]
                        )
                        acc[b, j, r, c, 3] = (
                            acc[b, j, r - 1, c, 3] * lam_pows[1, j]
                            + f_buf[b, 3, r, c]
                        )
                    if r == nr - 1:
                        sr = s_rho[j]
                        sr2 = sr * sr
                        sr3 = sr2 * sr
                        lm = (
                            where(ch_bits_lsb[0, c] != 0, lam_pows[0, j], 1.0)
                            * where(ch_bits_lsb[1, c] != 0, lam_pows[1, j], 1.0)
                            * where(ch_bits_lsb[2, c] != 0, lam_pows[2, j], 1.0)
                            * where(ch_bits_lsb[3, c] != 0, lam_pows[3, j], 1.0)
                            * where(ch_bits_lsb[4, c] != 0, lam_pows[4, j], 1.0)
                        )
                        p0 = lm * acc[b, j, r, c, 0]
                        p1 = (lm * sr) * acc[b, j, r, c, 1]
                        p2 = (lm * sr2) * acc[b, j, r, c, 2]
                        p3 = (lm * sr3) * acc[b, j, r, c, 3]
                        ev0 = p0 + p2
                        od0 = p1 + p3
                        c_pos0[b, j, c] = ev0 + od0
                        c_neg0[b, j, c] = ev0 - od0
                        ev1 = -2.0 * p2
                        od1 = -p1 - 3.0 * p3
                        c_pos1[b, j, c] = ev1 + od1
                        c_neg1[b, j, c] = ev1 - od1


@kernel
def taylor_t2e_azimuthal_rec_kernel(
    c_ring: Arr[Fin[n_boxes], Fin[n_lam], Fin[2], Fin[n_m], T_val],
    ring_of_mode: Arr[Fin[n_exp], Fin[n_lam]],
    cos_phi: Arr[Fin[n_exp], T_mat],
    sin_phi: Arr[Fin[n_exp], T_mat],
    c2_mode: Arr[Fin[n_exp], T_mat],
    s2_mode: Arr[Fin[n_exp], T_mat],
    sgn2_mode: Arr[Fin[n_exp], T_mat],
    coef2_mode: Arr[Fin[n_exp], T_mat],
    even_m_rev: Arr[Fin[n_p_even], Fin[n_m]],
    odd_m_rev: Arr[Fin[n_p_odd], Fin[n_m]],
    zero_m: Arr[Fin[1], Fin[n_m]],
    w_re: Arr[Fin[n_boxes], Fin[n_exp], T_out],
    w_im: Arr[Fin[n_boxes], Fin[n_exp], T_out],
):
    """Synthesize directional exponential modes via Reinsch Goertzel--Clenshaw.

    Zero dense ``az_re`` / ``az_im`` tables and zero inner-loop trig calls:
    reads only 1D per-mode recurrence scalars and evaluates even and odd
    azimuthal harmonic sums via contracted 2-slot Reinsch shift registers.
    """
    n_pe = even_m_rev.dom.size
    n_po = odd_m_rev.dom.size
    se = Arr.zeros((w_re.dom.size, w_re.dom[0].size, n_pe, 4), dtype=T_out)
    so = Arr.zeros((w_re.dom.size, w_re.dom[0].size, n_po, 4), dtype=T_out)
    for b in w_re.dom:
        for mu in w_re.dom[b]:
            j = ring_of_mode[mu]
            m0 = zero_m[0]
            c1 = let(cos_phi[mu])
            s1 = let(sin_phi[mu])
            c2 = let(c2_mode[mu])
            s2 = let(s2_mode[mu])
            sgn2 = let(sgn2_mode[mu])
            coef2 = let(coef2_mode[mu])
            for e in even_m_rev.dom:
                me = even_m_rev[e]
                if e == 0:
                    se[b, mu, e, 0] = c_ring[b, j, 0, me]
                    se[b, mu, e, 1] = c_ring[b, j, 0, me]
                    se[b, mu, e, 2] = c_ring[b, j, 1, me]
                    se[b, mu, e, 3] = c_ring[b, j, 1, me]
                else:
                    se[b, mu, e, 0] = (
                        c_ring[b, j, 0, me]
                        + coef2 * se[b, mu, e - 1, 1]
                        + sgn2 * se[b, mu, e - 1, 0]
                    )
                    se[b, mu, e, 1] = se[b, mu, e, 0] + sgn2 * se[b, mu, e - 1, 1]
                    se[b, mu, e, 2] = (
                        c_ring[b, j, 1, me]
                        + coef2 * se[b, mu, e - 1, 3]
                        + sgn2 * se[b, mu, e - 1, 2]
                    )
                    se[b, mu, e, 3] = se[b, mu, e, 2] + sgn2 * se[b, mu, e - 1, 3]
                if e == n_pe - 1:
                    w_re[b, mu] = (
                        c_ring[b, j, 0, m0]
                        + sgn2 * se[b, mu, e, 0]
                        + (c2 - sgn2) * se[b, mu, e, 1]
                        + s2 * se[b, mu, e, 3]
                    )
            for o in odd_m_rev.dom:
                mo = odd_m_rev[o]
                if o == 0:
                    so[b, mu, o, 0] = c_ring[b, j, 0, mo]
                    so[b, mu, o, 1] = c_ring[b, j, 0, mo]
                    so[b, mu, o, 2] = c_ring[b, j, 1, mo]
                    so[b, mu, o, 3] = c_ring[b, j, 1, mo]
                else:
                    so[b, mu, o, 0] = (
                        c_ring[b, j, 0, mo]
                        + coef2 * so[b, mu, o - 1, 1]
                        + sgn2 * so[b, mu, o - 1, 0]
                    )
                    so[b, mu, o, 1] = so[b, mu, o, 0] + sgn2 * so[b, mu, o - 1, 1]
                    so[b, mu, o, 2] = (
                        c_ring[b, j, 1, mo]
                        + coef2 * so[b, mu, o - 1, 3]
                        + sgn2 * so[b, mu, o - 1, 2]
                    )
                    so[b, mu, o, 3] = so[b, mu, o, 2] + sgn2 * so[b, mu, o - 1, 3]
                if o == n_po - 1:
                    oc = where(
                        sgn2 > 0.0,
                        so[b, mu, o, 0],
                        2.0 * so[b, mu, o, 1] - so[b, mu, o, 0],
                    )
                    os_ = where(
                        sgn2 > 0.0,
                        2.0 * so[b, mu, o, 3] - so[b, mu, o, 2],
                        so[b, mu, o, 2],
                    )
                    w_im[b, mu] = oc * c1 + os_ * s1


@kernel
def taylor_e2e_sep_csr_kernel(
    w_re: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    w_im: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    dec_pow: Arr[Fin[2], Fin[n_exp], T_mat],
    u_re_pow: Arr[Fin[4], Fin[n_exp], T_mat],
    u_im_pow: Arr[Fin[4], Fin[n_exp], T_mat],
    v_re_pow: Arr[Fin[4], Fin[n_exp], T_mat],
    v_im_pow: Arr[Fin[4], Fin[n_exp], T_mat],
    cid_du_abs: Arr[Fin[n_cids], Fin[4]],
    cid_du_sgn: Arr[Fin[n_cids], T_mat],
    cid_dv_abs: Arr[Fin[n_cids], Fin[4]],
    cid_dv_sgn: Arr[Fin[n_cids], T_mat],
    cid_dd_idx: Arr[Fin[n_cids], Fin[2]],
    pair_sbox: Arr[Fin[n_tgt_boxes], pairs, Fin[n_src_boxes]],
    pair_cid: Arr[Fin[n_tgt_boxes], pairs, Fin[n_cids]],
    v_re: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
    v_im: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
):
    """Separable 1D-factored diagonal E2E shift & accumulate across CSR cousins.

    Replaces ``98 x 2 x n_exp`` dense shift tables with tiny 1D L1/L2-resident
    factor tables (``18 x n_exp`` total, 11x smaller) and evaluates all 3D
    shifts in registers at high GPU occupancy.
    """
    for t in v_re.dom:
        for mu in v_re.dom[t]:
            acc = scratch(Fin[2], dtype=T_out)
            acc[0] = 0.0
            acc[1] = 0.0
            for j in pair_sbox.dom[t]:
                s = pair_sbox[t, j]
                c = pair_cid[t, j]
                ua = cid_du_abs[c]
                va = cid_dv_abs[c]
                d_val = dec_pow[cid_dd_idx[c], mu]
                ur = u_re_pow[ua, mu]
                ui = cid_du_sgn[c] * u_im_pow[ua, mu]
                vr = v_re_pow[va, mu]
                vi = cid_dv_sgn[c] * v_im_pow[va, mu]
                pr = d_val * (ur * vr - ui * vi)
                pi = d_val * (ur * vi + ui * vr)
                wr = w_re[s, mu]
                wi = w_im[s, mu]
                acc[0] += pr * wr - pi * wi
                acc[1] += pr * wi + pi * wr
            v_re[t, mu] = acc[0]
            v_im[t, mu] = acc[1]


@kernel
def taylor_e2e_sep_fp16_csr_kernel(
    w_re_bits: Arr[Fin[n_src_boxes], Fin[n_exp], np.uint16],
    w_im_bits: Arr[Fin[n_src_boxes], Fin[n_exp], np.uint16],
    w_re_scales: Arr[Fin[n_src_boxes], np.float32],
    w_im_scales: Arr[Fin[n_src_boxes], np.float32],
    dec_pow: Arr[Fin[2], Fin[n_exp], np.float32],
    u_re_pow: Arr[Fin[4], Fin[n_exp], np.float32],
    u_im_pow: Arr[Fin[4], Fin[n_exp], np.float32],
    v_re_pow: Arr[Fin[4], Fin[n_exp], np.float32],
    v_im_pow: Arr[Fin[4], Fin[n_exp], np.float32],
    cid_du_abs: Arr[Fin[n_cids], Fin[4]],
    cid_du_sgn: Arr[Fin[n_cids], np.float32],
    cid_dv_abs: Arr[Fin[n_cids], Fin[4]],
    cid_dv_sgn: Arr[Fin[n_cids], np.float32],
    cid_dd_idx: Arr[Fin[n_cids], Fin[2]],
    pair_sbox: Arr[Fin[n_tgt_boxes], pairs, Fin[n_src_boxes]],
    pair_cid: Arr[Fin[n_tgt_boxes], pairs, Fin[n_cids]],
    v_re: Arr[Fin[n_tgt_boxes], Fin[n_exp], np.float32],
    v_im: Arr[Fin[n_tgt_boxes], Fin[n_exp], np.float32],
):
    """Separable 1D-factored E2E unpacking FP16 modes with FP32 accumulation."""
    for t in v_re.dom:
        for mu in v_re.dom[t]:
            acc = scratch(Fin[2], dtype=np.float32)
            acc[0] = np.float32(0.0)
            acc[1] = np.float32(0.0)
            for j in pair_sbox.dom[t]:
                s = pair_sbox[t, j]
                c = pair_cid[t, j]
                ua = cid_du_abs[c]
                va = cid_dv_abs[c]
                d_val = dec_pow[cid_dd_idx[c], mu]
                ur = u_re_pow[ua, mu]
                ui = cid_du_sgn[c] * u_im_pow[ua, mu]
                vr = v_re_pow[va, mu]
                vi = cid_dv_sgn[c] * v_im_pow[va, mu]
                pr = d_val * (ur * vr - ui * vi)
                pi = d_val * (ur * vi + ui * vr)
                wr = _unpack_fp16_expr(w_re_bits[s, mu], w_re_scales[s])
                wi = _unpack_fp16_expr(w_im_bits[s, mu], w_im_scales[s])
                acc[0] += pr * wr - pi * wi
                acc[1] += pr * wi + pi * wr
            v_re[t, mu] = acc[0]
            v_im[t, mu] = acc[1]


@kernel
def taylor_e2e_biharmonic_sep_csr_kernel(
    w0_re: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    w0_im: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    w1_re: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    w1_im: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    f_dd_pow: Arr[Fin[2], Fin[n_exp], T_mat],
    dec_pow: Arr[Fin[2], Fin[n_exp], T_mat],
    u_re_pow: Arr[Fin[4], Fin[n_exp], T_mat],
    u_im_pow: Arr[Fin[4], Fin[n_exp], T_mat],
    v_re_pow: Arr[Fin[4], Fin[n_exp], T_mat],
    v_im_pow: Arr[Fin[4], Fin[n_exp], T_mat],
    cid_du_abs: Arr[Fin[n_cids], Fin[4]],
    cid_du_sgn: Arr[Fin[n_cids], T_mat],
    cid_dv_abs: Arr[Fin[n_cids], Fin[4]],
    cid_dv_sgn: Arr[Fin[n_cids], T_mat],
    cid_dd_idx: Arr[Fin[n_cids], Fin[2]],
    pair_sbox: Arr[Fin[n_tgt_boxes], pairs, Fin[n_src_boxes]],
    pair_cid: Arr[Fin[n_tgt_boxes], pairs, Fin[n_cids]],
    v0_re: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
    v0_im: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
    v1_re: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
    v1_im: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
):
    """2-channel symbolic ``(1 + lam*z) exp(-lam*z)`` Biharmonic separable E2E."""
    for t in v0_re.dom:
        for mu in v0_re.dom[t]:
            acc = scratch(Fin[4], dtype=T_out)
            acc[0] = 0.0
            acc[1] = 0.0
            acc[2] = 0.0
            acc[3] = 0.0
            for j in pair_sbox.dom[t]:
                s = pair_sbox[t, j]
                c = pair_cid[t, j]
                ua = cid_du_abs[c]
                va = cid_dv_abs[c]
                di = cid_dd_idx[c]
                d_val = dec_pow[di, mu]
                fd = f_dd_pow[di, mu]
                ur = u_re_pow[ua, mu]
                ui = cid_du_sgn[c] * u_im_pow[ua, mu]
                vr = v_re_pow[va, mu]
                vi = cid_dv_sgn[c] * v_im_pow[va, mu]
                pr = d_val * (ur * vr - ui * vi)
                pi = d_val * (ur * vi + ui * vr)
                w0r = w0_re[s, mu]
                w0i = w0_im[s, mu]
                c0r = fd * w0r + w1_re[s, mu]
                c0i = fd * w0i + w1_im[s, mu]
                acc[0] += pr * c0r - pi * c0i
                acc[1] += pr * c0i + pi * c0r
                acc[2] += pr * w0r - pi * w0i
                acc[3] += pr * w0i + pi * w0r
            v0_re[t, mu] = acc[0]
            v0_im[t, mu] = acc[1]
            v1_re[t, mu] = acc[2]
            v1_im[t, mu] = acc[3]


@kernel
def taylor_biharmonic_monopole_csr_kernel(
    mpole: Arr[Fin[n_src_boxes], Fin[n_modes], T_val],
    pair_sbox: Arr[Fin[n_tgt_boxes], pairs, Fin[n_src_boxes]],
    zero_mode: Arr[Fin[1], Fin[n_modes]],
    const_scale: T_mat,
    loc: Arr[Fin[n_tgt_boxes], Fin[n_modes], T_out],
):
    """Accumulate the analytic Biharmonic ``C_const * M_0`` monopole term across
    cousins.
    """
    for t in pair_sbox.dom:
        m0 = zero_mode[0]
        s_m0 = reduce_sum(mpole[pair_sbox[t, j], m0] for j in pair_sbox.dom[t])
        loc[t, m0] += const_scale * s_m0


@kernel
def taylor_e2e_merge_kernel(
    w_re: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    w_im: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    slab_children: Arr[Fin[n_slabs], Fin[n_merge_k], Fin[n_src_boxes]],
    slab_valid: Arr[Fin[n_slabs], Fin[n_merge_k], T_mat],
    sh_re: Arr[Fin[n_merge_k], Fin[n_exp], T_mat],
    sh_im: Arr[Fin[n_merge_k], Fin[n_exp], T_mat],
    u_re: Arr[Fin[n_slabs], Fin[n_exp], T_out],
    u_im: Arr[Fin[n_slabs], Fin[n_exp], T_out],
):
    """Merge 2 or 4 child exponential arrays into parent-slab representations."""
    for sl in u_re.dom:
        for mu in u_re.dom[sl]:
            acc = scratch(Fin[2], dtype=T_out)
            acc[0] = 0.0
            acc[1] = 0.0
            for c in slab_children.dom[sl]:
                sc = slab_children[sl, c]
                val = slab_valid[sl, c]
                wr = val * w_re[sc, mu]
                wi = val * w_im[sc, mu]
                pr = sh_re[c, mu]
                pi = sh_im[c, mu]
                acc[0] += pr * wr - pi * wi
                acc[1] += pr * wi + pi * wr
            u_re[sl, mu] = acc[0]
            u_im[sl, mu] = acc[1]


@kernel
def taylor_e2e_split_z_kernel(
    q_re: Arr[Fin[n_slabs], Fin[n_exp], T_val],
    q_im: Arr[Fin[n_slabs], Fin[n_exp], T_val],
    tgt_slab0: Arr[Fin[n_tgt_boxes], Fin[n_slabs]],
    tgt_slab1: Arr[Fin[n_tgt_boxes], Fin[n_slabs]],
    tgt_has1: Arr[Fin[n_tgt_boxes], T_mat],
    tgt_use_decay0: Arr[Fin[n_tgt_boxes], np.int32],
    tgt_xy_id: Arr[Fin[n_tgt_boxes], Fin[4]],
    decay_one: Arr[Fin[n_exp], T_mat],
    xy_re: Arr[Fin[4], Fin[n_exp], T_mat],
    xy_im: Arr[Fin[4], Fin[n_exp], T_mat],
    v_re: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
    v_im: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
):
    """Distribute shifted ``±z`` parent slabs back to child target boxes."""
    for t in v_re.dom:
        for mu in v_re.dom[t]:
            s0 = tgt_slab0[t]
            s1 = tgt_slab1[t]
            h1 = tgt_has1[t]
            d0 = where(tgt_use_decay0[t] != 0, decay_one[mu], 1.0)
            ar = d0 * q_re[s0, mu] + h1 * q_re[s1, mu]
            ai = d0 * q_im[s0, mu] + h1 * q_im[s1, mu]
            xy = tgt_xy_id[t]
            pr = xy_re[xy, mu]
            pi = xy_im[xy, mu]
            v_re[t, mu] = pr * ar - pi * ai
            v_im[t, mu] = pr * ai + pi * ar


@kernel
def taylor_e2e_split_y_kernel(
    q_re: Arr[Fin[n_slabs], Fin[n_exp], T_val],
    q_im: Arr[Fin[n_slabs], Fin[n_exp], T_val],
    tgt_slab: Arr[Fin[n_tgt_boxes], Fin[n_slabs]],
    tgt_x_id: Arr[Fin[n_tgt_boxes], Fin[2]],
    x_re: Arr[Fin[2], Fin[n_exp], T_mat],
    x_im: Arr[Fin[2], Fin[n_exp], T_mat],
    v_re: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
    v_im: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
):
    """Distribute shifted ``±y`` 1D-merged slabs back to child target boxes."""
    for t in v_re.dom:
        for mu in v_re.dom[t]:
            sl = tgt_slab[t]
            xi = tgt_x_id[t]
            ar = q_re[sl, mu]
            ai = q_im[sl, mu]
            pr = x_re[xi, mu]
            pi = x_im[xi, mu]
            v_re[t, mu] = pr * ar - pi * ai
            v_im[t, mu] = pr * ai + pi * ar


@kernel
def taylor_e2t_azimuthal_rec_kernel(
    v_re: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    v_im: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    ring_mode_rev_idx: Arr[Fin[n_lam], Fin[n_rmax], Fin[n_exp]],
    ring_valid: Arr[Fin[n_lam], Fin[n_rmax], T_mat],
    jm_ring: Arr[Fin[n_jm], Fin[n_lam]],
    jm_is_odd: Arr[Fin[n_jm], np.int32],
    reinsch_coeff: Arr[Fin[n_jm], T_mat],
    reinsch_sgn: Arr[Fin[n_jm], T_mat],
    cos_out_scale: Arr[Fin[n_jm], T_mat],
    sin_out_scale: Arr[Fin[n_jm], T_mat],
    d_out: Arr[Fin[n_boxes], Fin[2], Fin[n_jm], T_out],
):
    """Single-launch adjoint azimuthal Reinsch Goertzel--Clenshaw recurrence.

    Zero dense ``az_adj`` tables, zero trig calls, and zero bucket splits:
    runs one stabilized zero-mod-2 contracted recurrence across all flattened
    ``(ring, m)`` pairs per cone and writes coalesced cosine and sine outputs
    directly.
    """
    n_rm = ring_mode_rev_idx.dom[0].size
    st = Arr.zeros((d_out.dom.size, n_rm, jm_ring.dom.size, 2), dtype=T_out)
    for b in d_out.dom:
        for r in ring_mode_rev_idx.dom[0]:
            for k in jm_ring.dom:
                jl = jm_ring[k]
                mu = ring_mode_rev_idx[jl, r]
                xv = ring_valid[jl, r] * where(
                    jm_is_odd[k] != 0, v_im[b, mu], v_re[b, mu]
                )
                coeff = reinsch_coeff[k]
                sgn = reinsch_sgn[k]
                if r == 0:
                    st[b, r, k, 0] = xv
                    st[b, r, k, 1] = xv
                else:
                    st[b, r, k, 0] = (
                        xv + coeff * st[b, r - 1, k, 1] + sgn * st[b, r - 1, k, 0]
                    )
                    st[b, r, k, 1] = st[b, r, k, 0] + sgn * st[b, r - 1, k, 1]
                if r == n_rm - 1:
                    sv = st[b, r, k, 0]
                    uv = st[b, r, k, 1]
                    diff_u = where(sgn > 0.0, sv, 2.0 * uv - sv)
                    sum_u = where(sgn > 0.0, 2.0 * uv - sv, sv)
                    d_out[b, 0, k] = cos_out_scale[k] * diff_u
                    d_out[b, 1, k] = sin_out_scale[k] * sum_u


@kernel
def taylor_e2t_radial_horner_kernel(
    d_pos: Arr[Fin[n_boxes], Fin[2], Fin[n_lam], Fin[n_m], T_val],
    d_neg: Arr[Fin[n_boxes], Fin[2], Fin[n_lam], Fin[n_m], T_val],
    lam_pows: Arr[Fin[5], Fin[n_lam], T_mat],
    s_rho: Arr[Fin[n_lam], T_mat],
    m_bits_lsb: Arr[Fin[5], Fin[n_m], np.int32],
    r_valid_m: Arr[Fin[n_rad], Fin[n_m], T_mat],
    f_loc: Arr[Fin[n_boxes], Fin[2], Fin[n_rad], Fin[2], Fin[n_m], T_out],
):
    """Contract paired ``+d`` and ``-d`` radial rings into 2nd-order Taylor
    Fourier slots directly from 1D ``lam_pows`` via shared cos/sin powers.
    """
    nr = f_loc.dom[0, 0].size
    lp = Arr.zeros(
        (d_pos.dom.size, d_pos.dom[0, 0].size, nr, d_pos.dom[0, 0, 0].size),
        dtype=T_out,
    )
    for b in d_pos.dom:
        for j in d_pos.dom[b, 0]:
            for r in f_loc.dom[b, 0]:
                for mi in d_pos.dom[b, 0, j]:
                    if r == 0:
                        lp[b, j, r, mi] = (
                            where(m_bits_lsb[0, mi] != 0, lam_pows[0, j], 1.0)
                            * where(m_bits_lsb[1, mi] != 0, lam_pows[1, j], 1.0)
                            * where(m_bits_lsb[2, mi] != 0, lam_pows[2, j], 1.0)
                            * where(m_bits_lsb[3, mi] != 0, lam_pows[3, j], 1.0)
                            * where(m_bits_lsb[4, mi] != 0, lam_pows[4, j], 1.0)
                        )
                    else:
                        lp[b, j, r, mi] = (
                            lp[b, j, r - 1, mi] * lam_pows[1, j] * r_valid_m[r, mi]
                        )
                    lpv = lp[b, j, r, mi]
                    lps = lpv * s_rho[j]
                    r_rev = nr - 1 - r
                    t0c = lpv * (d_pos[b, 0, j, mi] + d_neg[b, 0, j, mi])
                    t1c = lps * (d_neg[b, 0, j, mi] - d_pos[b, 0, j, mi])
                    t0s = lpv * (d_pos[b, 1, j, mi] + d_neg[b, 1, j, mi])
                    t1s = lps * (d_neg[b, 1, j, mi] - d_pos[b, 1, j, mi])
                    if j == 0:
                        f_loc[b, 0, r_rev, 0, mi] = t0c
                        f_loc[b, 1, r_rev, 0, mi] = t1c
                        f_loc[b, 0, r_rev, 1, mi] = t0s
                        f_loc[b, 1, r_rev, 1, mi] = t1s
                    else:
                        f_loc[b, 0, r_rev, 0, mi] += t0c
                        f_loc[b, 1, r_rev, 0, mi] += t1c
                        f_loc[b, 0, r_rev, 1, mi] += t0s
                        f_loc[b, 1, r_rev, 1, mi] += t1s


@kernel
def taylor_e2t_biharmonic_radial_horner_kernel(
    d_pos0: Arr[Fin[n_boxes], Fin[2], Fin[n_lam], Fin[n_m], T_val],
    d_neg0: Arr[Fin[n_boxes], Fin[2], Fin[n_lam], Fin[n_m], T_val],
    d_pos1: Arr[Fin[n_boxes], Fin[2], Fin[n_lam], Fin[n_m], T_val],
    d_neg1: Arr[Fin[n_boxes], Fin[2], Fin[n_lam], Fin[n_m], T_val],
    lam_pows: Arr[Fin[5], Fin[n_lam], T_mat],
    s_rho: Arr[Fin[n_lam], T_mat],
    m_bits_lsb: Arr[Fin[5], Fin[n_m], np.int32],
    r_valid_m: Arr[Fin[n_rad], Fin[n_m], T_mat],
    f_loc: Arr[Fin[n_boxes], Fin[4], Fin[n_rad], Fin[2], Fin[n_m], T_out],
):
    """Contract paired ``+d`` and ``-d`` 2-channel Biharmonic rings into 4th-order
    slots directly from 1D ``lam_pows`` via shared cos/sin powers.
    """
    nr = f_loc.dom[0, 0].size
    lp = Arr.zeros(
        (d_pos0.dom.size, d_pos0.dom[0, 0].size, nr, d_pos0.dom[0, 0, 0].size),
        dtype=T_out,
    )
    for b in d_pos0.dom:
        for j in d_pos0.dom[b, 0]:
            for r in f_loc.dom[b, 0]:
                for mi in d_pos0.dom[b, 0, j]:
                    if r == 0:
                        lp[b, j, r, mi] = (
                            where(m_bits_lsb[0, mi] != 0, lam_pows[0, j], 1.0)
                            * where(m_bits_lsb[1, mi] != 0, lam_pows[1, j], 1.0)
                            * where(m_bits_lsb[2, mi] != 0, lam_pows[2, j], 1.0)
                            * where(m_bits_lsb[3, mi] != 0, lam_pows[3, j], 1.0)
                            * where(m_bits_lsb[4, mi] != 0, lam_pows[4, j], 1.0)
                        )
                    else:
                        lp[b, j, r, mi] = (
                            lp[b, j, r - 1, mi] * lam_pows[1, j] * r_valid_m[r, mi]
                        )
                    lpv = lp[b, j, r, mi]
                    sr = s_rho[j]
                    sr2 = sr * sr
                    sr3 = sr2 * sr
                    r_rev = nr - 1 - r
                    dp0c = d_pos0[b, 0, j, mi]
                    dn0c = d_neg0[b, 0, j, mi]
                    dp1c = d_pos1[b, 0, j, mi]
                    dn1c = d_neg1[b, 0, j, mi]
                    dp0s = d_pos0[b, 1, j, mi]
                    dn0s = d_neg0[b, 1, j, mi]
                    dp1s = d_pos1[b, 1, j, mi]
                    dn1s = d_neg1[b, 1, j, mi]
                    t0c = lpv * (dp0c + dn0c)
                    t1c = (lpv * sr) * ((dn0c - dn1c) - (dp0c - dp1c))
                    t2c = (lpv * sr2) * ((dp0c - 2.0 * dp1c) + (dn0c - 2.0 * dn1c))
                    t3c = (lpv * sr3) * ((dn0c - 3.0 * dn1c) - (dp0c - 3.0 * dp1c))
                    t0s = lpv * (dp0s + dn0s)
                    t1s = (lpv * sr) * ((dn0s - dn1s) - (dp0s - dp1s))
                    t2s = (lpv * sr2) * ((dp0s - 2.0 * dp1s) + (dn0s - 2.0 * dn1s))
                    t3s = (lpv * sr3) * ((dn0s - 3.0 * dn1s) - (dp0s - 3.0 * dp1s))
                    if j == 0:
                        f_loc[b, 0, r_rev, 0, mi] = t0c
                        f_loc[b, 1, r_rev, 0, mi] = t1c
                        f_loc[b, 2, r_rev, 0, mi] = t2c
                        f_loc[b, 3, r_rev, 0, mi] = t3c
                        f_loc[b, 0, r_rev, 1, mi] = t0s
                        f_loc[b, 1, r_rev, 1, mi] = t1s
                        f_loc[b, 2, r_rev, 1, mi] = t2s
                        f_loc[b, 3, r_rev, 1, mi] = t3s
                    else:
                        f_loc[b, 0, r_rev, 0, mi] += t0c
                        f_loc[b, 1, r_rev, 0, mi] += t1c
                        f_loc[b, 2, r_rev, 0, mi] += t2c
                        f_loc[b, 3, r_rev, 0, mi] += t3c
                        f_loc[b, 0, r_rev, 1, mi] += t0s
                        f_loc[b, 1, r_rev, 1, mi] += t1s
                        f_loc[b, 2, r_rev, 1, mi] += t2s
                        f_loc[b, 3, r_rev, 1, mi] += t3s
