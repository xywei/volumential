# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false, reportGeneralTypeIssues=false
"""Declarative Loopty kernels for propagating-band Helmholtz M2L."""

from __future__ import annotations

import numpy as np
from loopty import (
    Arr,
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
from loopty.math import where


(
    _n_boxes, _n_src_boxes, _n_tgt_boxes, _n_rad, _n_lam, _n_m, _n_ch_p,
    _n_exp, _n_cids, _n_rmax, _n_jm, _n_p_even, _n_p_odd,
) = dims(
    "n_boxes n_src_boxes n_tgt_boxes n_rad n_lam n_m n_ch_p "
    "n_exp n_cids n_rmax n_jm n_p_even n_p_odd"
)
_pairs, _ring_modes = Ragged("pairs"), Ragged("ring_modes")
T_val = DType("T_val", default=Real, kind="floating")
T_mat = DType("T_mat", default=Real, kind="floating")
T_out = DType("T_out", default=Real, kind="floating")


@kernel
def helmholtz_prop_t2e_radial_kernel(
    f_re: Arr[Fin[_n_boxes], Fin[2], Fin[_n_rad], Fin[_n_ch_p], T_val],
    f_im: Arr[Fin[_n_boxes], Fin[2], Fin[_n_rad], Fin[_n_ch_p], T_val],
    xi_pows: Arr[Fin[5], Fin[_n_lam], T_mat],
    kz_rho: Arr[Fin[_n_lam], T_mat],
    ch_bits_lsb: Arr[Fin[5], Fin[_n_ch_p], np.int32],
    c_pos_re: Arr[Fin[_n_boxes], Fin[_n_lam], Fin[_n_ch_p], T_out],
    c_pos_im: Arr[Fin[_n_boxes], Fin[_n_lam], Fin[_n_ch_p], T_out],
    c_neg_re: Arr[Fin[_n_boxes], Fin[_n_lam], Fin[_n_ch_p], T_out],
    c_neg_im: Arr[Fin[_n_boxes], Fin[_n_lam], Fin[_n_ch_p], T_out],
):
    """Evaluate propagating Helmholtz T2E radial polynomials via Horner."""
    nr = f_re.dom[0, 0].size
    acc = Arr.zeros(
        (c_pos_re.dom.size, c_pos_re.dom[0].size, nr, c_pos_re.dom[0, 0].size, 4),
        dtype=T_out,
    )
    for b in c_pos_re.dom:
        for j in c_pos_re.dom[b]:
            for r in f_re.dom[b, 0]:
                for c in c_pos_re.dom[b, j]:
                    if r == 0:
                        acc[b, j, r, c, 0] = f_re[b, 0, r, c]
                        acc[b, j, r, c, 1] = f_re[b, 1, r, c]
                        acc[b, j, r, c, 2] = f_im[b, 0, r, c]
                        acc[b, j, r, c, 3] = f_im[b, 1, r, c]
                    else:
                        x2, p = xi_pows[1, j], r - 1
                        r0, r1 = f_re[b, 0, r, c], f_re[b, 1, r, c]
                        i0, i1 = f_im[b, 0, r, c], f_im[b, 1, r, c]
                        acc[b, j, r, c, 0] = acc[b, j, p, c, 0] * x2 + r0
                        acc[b, j, r, c, 1] = acc[b, j, p, c, 1] * x2 + r1
                        acc[b, j, r, c, 2] = acc[b, j, p, c, 2] * x2 + i0
                        acc[b, j, r, c, 3] = acc[b, j, p, c, 3] * x2 + i1
                    if r == nr - 1:
                        lm = (
                            where(ch_bits_lsb[0, c] != 0, xi_pows[0, j], 1.0)
                            * where(ch_bits_lsb[1, c] != 0, xi_pows[1, j], 1.0)
                            * where(ch_bits_lsb[2, c] != 0, xi_pows[2, j], 1.0)
                            * where(ch_bits_lsb[3, c] != 0, xi_pows[3, j], 1.0)
                            * where(ch_bits_lsb[4, c] != 0, xi_pows[4, j], 1.0)
                        )
                        kr = lm * kz_rho[j]
                        er, or_ = lm * acc[b, j, r, c, 0], kr * acc[b, j, r, c, 1]
                        ei, oi = lm * acc[b, j, r, c, 2], kr * acc[b, j, r, c, 3]
                        c_pos_re[b, j, c], c_pos_im[b, j, c] = er + oi, ei - or_
                        c_neg_re[b, j, c], c_neg_im[b, j, c] = er - oi, ei + or_


@kernel
def helmholtz_prop_t2e_azimuthal_rec_kernel(
    c_re: Arr[Fin[_n_boxes], Fin[_n_lam], Fin[2], Fin[_n_m], T_val],
    c_im: Arr[Fin[_n_boxes], Fin[_n_lam], Fin[2], Fin[_n_m], T_val],
    ring_of_mode: Arr[Fin[_n_exp], Fin[_n_lam]],
    cos_phi: Arr[Fin[_n_exp], T_mat],
    sin_phi: Arr[Fin[_n_exp], T_mat],
    c2_mode: Arr[Fin[_n_exp], T_mat],
    s2_mode: Arr[Fin[_n_exp], T_mat],
    sgn2_mode: Arr[Fin[_n_exp], T_mat],
    coef2_mode: Arr[Fin[_n_exp], T_mat],
    even_m_rev: Arr[Fin[_n_p_even], Fin[_n_m]],
    odd_m_rev: Arr[Fin[_n_p_odd], Fin[_n_m]],
    zero_m: Arr[Fin[1], Fin[_n_m]],
    w_re: Arr[Fin[_n_boxes], Fin[_n_exp], T_out],
    w_im: Arr[Fin[_n_boxes], Fin[_n_exp], T_out],
):
    """Synthesize full-circle propagating plane waves via Reinsch recurrence."""
    n_pe, n_po = even_m_rev.dom.size, odd_m_rev.dom.size
    se = Arr.zeros((w_re.dom.size, w_re.dom[0].size, n_pe, 8), dtype=T_out)
    so = Arr.zeros((w_re.dom.size, w_re.dom[0].size, n_po, 8), dtype=T_out)
    for b in w_re.dom:
        for mu in w_re.dom[b]:
            j, m0 = ring_of_mode[mu], zero_m[0]
            c1, s1 = let(cos_phi[mu]), let(sin_phi[mu])
            c2, s2 = let(c2_mode[mu]), let(s2_mode[mu])
            g, f = let(sgn2_mode[mu]), let(coef2_mode[mu])
            ev = scratch(Fin[2], dtype=T_out)
            ev[0], ev[1] = 0.0, 0.0
            for e in even_m_rev.dom:
                me, p = even_m_rev[e], e - 1
                r0, r1 = c_re[b, j, 0, me], c_re[b, j, 1, me]
                i0, i1 = c_im[b, j, 0, me], c_im[b, j, 1, me]
                if e == 0:
                    se[b, mu, e, 0], se[b, mu, e, 1] = r0, r0
                    se[b, mu, e, 2], se[b, mu, e, 3] = r1, r1
                    se[b, mu, e, 4], se[b, mu, e, 5] = i0, i0
                    se[b, mu, e, 6], se[b, mu, e, 7] = i1, i1
                else:
                    se[b, mu, e, 0] = r0 + f * se[b, mu, p, 1] + g * se[b, mu, p, 0]
                    se[b, mu, e, 1] = se[b, mu, e, 0] + g * se[b, mu, p, 1]
                    se[b, mu, e, 2] = r1 + f * se[b, mu, p, 3] + g * se[b, mu, p, 2]
                    se[b, mu, e, 3] = se[b, mu, e, 2] + g * se[b, mu, p, 3]
                    se[b, mu, e, 4] = i0 + f * se[b, mu, p, 5] + g * se[b, mu, p, 4]
                    se[b, mu, e, 5] = se[b, mu, e, 4] + g * se[b, mu, p, 5]
                    se[b, mu, e, 6] = i1 + f * se[b, mu, p, 7] + g * se[b, mu, p, 6]
                    se[b, mu, e, 7] = se[b, mu, e, 6] + g * se[b, mu, p, 7]
                if e == n_pe - 1:
                    ev[0] = (
                        c_re[b, j, 0, m0] + g * se[b, mu, e, 0]
                        + (c2 - g) * se[b, mu, e, 1] + s2 * se[b, mu, e, 3]
                    )
                    ev[1] = (
                        c_im[b, j, 0, m0] + g * se[b, mu, e, 4]
                        + (c2 - g) * se[b, mu, e, 5] + s2 * se[b, mu, e, 7]
                    )
            for o in odd_m_rev.dom:
                mo, p = odd_m_rev[o], o - 1
                r0, r1 = c_re[b, j, 0, mo], c_re[b, j, 1, mo]
                i0, i1 = c_im[b, j, 0, mo], c_im[b, j, 1, mo]
                if o == 0:
                    so[b, mu, o, 0], so[b, mu, o, 1] = r0, r0
                    so[b, mu, o, 2], so[b, mu, o, 3] = r1, r1
                    so[b, mu, o, 4], so[b, mu, o, 5] = i0, i0
                    so[b, mu, o, 6], so[b, mu, o, 7] = i1, i1
                else:
                    so[b, mu, o, 0] = r0 + f * so[b, mu, p, 1] + g * so[b, mu, p, 0]
                    so[b, mu, o, 1] = so[b, mu, o, 0] + g * so[b, mu, p, 1]
                    so[b, mu, o, 2] = r1 + f * so[b, mu, p, 3] + g * so[b, mu, p, 2]
                    so[b, mu, o, 3] = so[b, mu, o, 2] + g * so[b, mu, p, 3]
                    so[b, mu, o, 4] = i0 + f * so[b, mu, p, 5] + g * so[b, mu, p, 4]
                    so[b, mu, o, 5] = so[b, mu, o, 4] + g * so[b, mu, p, 5]
                    so[b, mu, o, 6] = i1 + f * so[b, mu, p, 7] + g * so[b, mu, p, 6]
                    so[b, mu, o, 7] = so[b, mu, o, 6] + g * so[b, mu, p, 7]
                if o == n_po - 1:
                    q0, q1 = so[b, mu, o, 0], so[b, mu, o, 1]
                    q2, q3 = so[b, mu, o, 2], so[b, mu, o, 3]
                    q4, q5 = so[b, mu, o, 4], so[b, mu, o, 5]
                    q6, q7 = so[b, mu, o, 6], so[b, mu, o, 7]
                    oc_r = where(g > 0.0, q0, 2.0 * q1 - q0)
                    os_r = where(g > 0.0, 2.0 * q3 - q2, q2)
                    oc_i = where(g > 0.0, q4, 2.0 * q5 - q4)
                    os_i = where(g > 0.0, 2.0 * q7 - q6, q6)
                    w_re[b, mu] = ev[0] - (oc_i * c1 + os_i * s1)
                    w_im[b, mu] = ev[1] + (oc_r * c1 + os_r * s1)


@kernel
def helmholtz_prop_e2e_sep_csr_kernel(
    w_re: Arr[Fin[_n_src_boxes], Fin[_n_exp], T_val],
    w_im: Arr[Fin[_n_src_boxes], Fin[_n_exp], T_val],
    dec_re_pow: Arr[Fin[2], Fin[_n_exp], T_mat],
    dec_im_pow: Arr[Fin[2], Fin[_n_exp], T_mat],
    u_re_pow: Arr[Fin[4], Fin[_n_exp], T_mat],
    u_im_pow: Arr[Fin[4], Fin[_n_exp], T_mat],
    v_re_pow: Arr[Fin[4], Fin[_n_exp], T_mat],
    v_im_pow: Arr[Fin[4], Fin[_n_exp], T_mat],
    cid_du_abs: Arr[Fin[_n_cids], Fin[4]],
    cid_du_sgn: Arr[Fin[_n_cids], T_mat],
    cid_dv_abs: Arr[Fin[_n_cids], Fin[4]],
    cid_dv_sgn: Arr[Fin[_n_cids], T_mat],
    cid_dd_idx: Arr[Fin[_n_cids], Fin[2]],
    pair_sbox: Arr[Fin[_n_tgt_boxes], _pairs, Fin[_n_src_boxes]],
    pair_cid: Arr[Fin[_n_tgt_boxes], _pairs, Fin[_n_cids]],
    v_re: Arr[Fin[_n_tgt_boxes], Fin[_n_exp], T_out],
    v_im: Arr[Fin[_n_tgt_boxes], Fin[_n_exp], T_out],
):
    """Separable 1D-factored complex-shift propagating E2E across CSR cousins."""
    for t in v_re.dom:
        for mu in v_re.dom[t]:
            acc = scratch(Fin[2], dtype=T_out)
            acc[0], acc[1] = 0.0, 0.0
            for j in pair_sbox.dom[t]:
                s, c = pair_sbox[t, j], pair_cid[t, j]
                ua, va, di = cid_du_abs[c], cid_dv_abs[c], cid_dd_idx[c]
                dr, dm = dec_re_pow[di, mu], dec_im_pow[di, mu]
                ur, ui = u_re_pow[ua, mu], cid_du_sgn[c] * u_im_pow[ua, mu]
                vr, vi = v_re_pow[va, mu], cid_dv_sgn[c] * v_im_pow[va, mu]
                uvr, uvi = ur * vr - ui * vi, ur * vi + ui * vr
                pr, pi = dr * uvr - dm * uvi, dr * uvi + dm * uvr
                wr, wi = w_re[s, mu], w_im[s, mu]
                acc[0] += pr * wr - pi * wi
                acc[1] += pr * wi + pi * wr
            v_re[t, mu], v_im[t, mu] = acc[0], acc[1]


helmholtz_prop_e2e_sep_csr_cpu_kernel = helmholtz_prop_e2e_sep_csr_kernel


@kernel
def helmholtz_prop_e2t_azimuthal_rec_kernel(
    v_re: Arr[Fin[_n_boxes], Fin[_n_exp], T_val],
    v_im: Arr[Fin[_n_boxes], Fin[_n_exp], T_val],
    ring_mode_rev_idx: Arr[Fin[_n_lam], Fin[_n_rmax], Fin[_n_exp]],
    ring_valid: Arr[Fin[_n_lam], Fin[_n_rmax], T_mat],
    jm_ring: Arr[Fin[_n_jm], Fin[_n_lam]],
    jm_is_odd: Arr[Fin[_n_jm], np.int32],
    reinsch_coeff: Arr[Fin[_n_jm], T_mat],
    reinsch_sgn: Arr[Fin[_n_jm], T_mat],
    half_c: Arr[Fin[_n_jm], T_mat],
    sin_c: Arr[Fin[_n_jm], T_mat],
    w_scale: Arr[Fin[_n_jm], T_mat],
    d_re: Arr[Fin[_n_boxes], Fin[2], Fin[_n_jm], T_out],
    d_im: Arr[Fin[_n_boxes], Fin[2], Fin[_n_jm], T_out],
):
    """Unified zero-cancellation Reinsch adjoint azimuthal E2T (2D & 3D)."""
    n_rm = ring_mode_rev_idx.dom[0].size
    st = Arr.zeros((d_re.dom.size, n_rm, jm_ring.dom.size, 4), dtype=T_out)
    for b in d_re.dom:
        for r in ring_mode_rev_idx.dom[0]:
            for k in jm_ring.dom:
                jl, rp = jm_ring[k], r - 1
                mu, rv = ring_mode_rev_idx[jl, r], ring_valid[jl, r]
                vr, vi = v_re[b, mu], v_im[b, mu]
                xr = rv * where(jm_is_odd[k] != 0, vi, vr)
                xi = rv * where(jm_is_odd[k] != 0, -vr, vi)
                cf, sg = reinsch_coeff[k], reinsch_sgn[k]
                if r == 0:
                    st[b, r, k, 0], st[b, r, k, 1] = xr, xr
                    st[b, r, k, 2], st[b, r, k, 3] = xi, xi
                else:
                    st[b, r, k, 0] = xr + cf * st[b, rp, k, 1] + sg * st[b, rp, k, 0]
                    st[b, r, k, 1] = st[b, r, k, 0] + sg * st[b, rp, k, 1]
                    st[b, r, k, 2] = xi + cf * st[b, rp, k, 3] + sg * st[b, rp, k, 2]
                    st[b, r, k, 3] = st[b, r, k, 2] + sg * st[b, rp, k, 3]
                if r == n_rm - 1:
                    dr, ur = st[b, r, k, 0], st[b, r, k, 1]
                    di, ui = st[b, r, k, 2], st[b, r, k, 3]
                    hc, sc, ws = half_c[k], sin_c[k], w_scale[k]
                    d_re[b, 0, k] = ws * (dr + hc * (ur - dr))
                    d_re[b, 1, k] = ws * sc * (ur - dr)
                    d_im[b, 0, k] = ws * (di + hc * (ui - di))
                    d_im[b, 1, k] = ws * sc * (ui - di)


@kernel
def helmholtz_prop_e2t_radial_kernel(
    d_pos_re: Arr[Fin[_n_boxes], Fin[2], Fin[_n_lam], Fin[_n_m], T_val],
    d_pos_im: Arr[Fin[_n_boxes], Fin[2], Fin[_n_lam], Fin[_n_m], T_val],
    d_neg_re: Arr[Fin[_n_boxes], Fin[2], Fin[_n_lam], Fin[_n_m], T_val],
    d_neg_im: Arr[Fin[_n_boxes], Fin[2], Fin[_n_lam], Fin[_n_m], T_val],
    xi_pows: Arr[Fin[5], Fin[_n_lam], T_mat],
    kz_rho: Arr[Fin[_n_lam], T_mat],
    m_bits_lsb: Arr[Fin[5], Fin[_n_m], np.int32],
    r_valid_m: Arr[Fin[_n_rad], Fin[_n_m], T_mat],
    f_loc_re: Arr[Fin[_n_boxes], Fin[2], Fin[_n_rad], Fin[2], Fin[_n_m], T_out],
    f_loc_im: Arr[Fin[_n_boxes], Fin[2], Fin[_n_rad], Fin[2], Fin[_n_m], T_out],
):
    """Contract paired ``+d`` and ``-d`` propagating rings into Fourier slots."""
    nr = f_loc_re.dom[0, 0].size
    lp = Arr.zeros(
        (d_pos_re.dom.size, d_pos_re.dom[0, 0].size, nr, d_pos_re.dom[0, 0, 0].size),
        dtype=T_out,
    )
    for b in d_pos_re.dom:
        for j in d_pos_re.dom[b, 0]:
            for r in f_loc_re.dom[b, 0]:
                for mi in d_pos_re.dom[b, 0, j]:
                    if r == 0:
                        lp[b, j, r, mi] = (
                            where(m_bits_lsb[0, mi] != 0, xi_pows[0, j], 1.0)
                            * where(m_bits_lsb[1, mi] != 0, xi_pows[1, j], 1.0)
                            * where(m_bits_lsb[2, mi] != 0, xi_pows[2, j], 1.0)
                            * where(m_bits_lsb[3, mi] != 0, xi_pows[3, j], 1.0)
                            * where(m_bits_lsb[4, mi] != 0, xi_pows[4, j], 1.0)
                        )
                    else:
                        lp[b, j, r, mi] = (
                            lp[b, j, r - 1, mi] * xi_pows[1, j] * r_valid_m[r, mi]
                        )
                    lpv = lp[b, j, r, mi]
                    lpk, rr = lpv * kz_rho[j], nr - 1 - r
                    t0cr = lpv * (d_pos_re[b, 0, j, mi] + d_neg_re[b, 0, j, mi])
                    t0ci = lpv * (d_pos_im[b, 0, j, mi] + d_neg_im[b, 0, j, mi])
                    t1cr = lpk * (d_neg_im[b, 0, j, mi] - d_pos_im[b, 0, j, mi])
                    t1ci = lpk * (d_pos_re[b, 0, j, mi] - d_neg_re[b, 0, j, mi])
                    t0sr = lpv * (d_pos_re[b, 1, j, mi] + d_neg_re[b, 1, j, mi])
                    t0si = lpv * (d_pos_im[b, 1, j, mi] + d_neg_im[b, 1, j, mi])
                    t1sr = lpk * (d_neg_im[b, 1, j, mi] - d_pos_im[b, 1, j, mi])
                    t1si = lpk * (d_pos_re[b, 1, j, mi] - d_neg_re[b, 1, j, mi])
                    if j == 0:
                        f_loc_re[b, 0, rr, 0, mi] = t0cr
                        f_loc_im[b, 0, rr, 0, mi] = t0ci
                        f_loc_re[b, 1, rr, 0, mi] = t1cr
                        f_loc_im[b, 1, rr, 0, mi] = t1ci
                        f_loc_re[b, 0, rr, 1, mi] = t0sr
                        f_loc_im[b, 0, rr, 1, mi] = t0si
                        f_loc_re[b, 1, rr, 1, mi] = t1sr
                        f_loc_im[b, 1, rr, 1, mi] = t1si
                    else:
                        f_loc_re[b, 0, rr, 0, mi] += t0cr
                        f_loc_im[b, 0, rr, 0, mi] += t0ci
                        f_loc_re[b, 1, rr, 0, mi] += t1cr
                        f_loc_im[b, 1, rr, 0, mi] += t1ci
                        f_loc_re[b, 0, rr, 1, mi] += t0sr
                        f_loc_im[b, 0, rr, 1, mi] += t0si
                        f_loc_re[b, 1, rr, 1, mi] += t1sr
                        f_loc_im[b, 1, rr, 1, mi] += t1si


@kernel
def helmholtz_prop_t2e_azimuthal_cpu_kernel(
    c_re: Arr[Fin[_n_boxes], Fin[_n_lam], Fin[_n_ch_p], T_val],
    c_im: Arr[Fin[_n_boxes], Fin[_n_lam], Fin[_n_ch_p], T_val],
    ring_of_mode: Arr[Fin[_n_exp], Fin[_n_lam]],
    az_re_t: Arr[Fin[_n_exp], Fin[_n_ch_p], T_mat],
    az_im_t: Arr[Fin[_n_exp], Fin[_n_ch_p], T_mat],
    w_re: Arr[Fin[_n_boxes], Fin[_n_exp], T_out],
    w_im: Arr[Fin[_n_boxes], Fin[_n_exp], T_out],
):
    """Unit-stride AVX-512 propagating T2E azimuthal dot-product kernel."""
    for b in w_re.dom:
        for mu in w_re.dom[b]:
            j = ring_of_mode[mu]
            w_re[b, mu] = reduce_sum(
                az_re_t[mu, c] * c_re[b, j, c] - az_im_t[mu, c] * c_im[b, j, c]
                for c in c_re.dom[b, j]
            )
            w_im[b, mu] = reduce_sum(
                az_re_t[mu, c] * c_im[b, j, c] + az_im_t[mu, c] * c_re[b, j, c]
                for c in c_re.dom[b, j]
            )


@kernel
def helmholtz_prop_e2t_azimuthal_cpu_kernel(
    v_re: Arr[Fin[_n_boxes], Fin[_n_exp], T_val],
    v_im: Arr[Fin[_n_boxes], Fin[_n_exp], T_val],
    ring_mode_idx: Arr[Fin[_n_lam], _ring_modes, Fin[_n_exp]],
    az_cos_re: Arr[Fin[_n_exp], Fin[_n_m], T_mat],
    az_cos_im: Arr[Fin[_n_exp], Fin[_n_m], T_mat],
    az_sin_re: Arr[Fin[_n_exp], Fin[_n_m], T_mat],
    az_sin_im: Arr[Fin[_n_exp], Fin[_n_m], T_mat],
    d_re: Arr[Fin[_n_boxes], Fin[2], Fin[_n_lam], Fin[_n_m], T_out],
    d_im: Arr[Fin[_n_boxes], Fin[2], Fin[_n_lam], Fin[_n_m], T_out],
):
    """Unit-stride AVX-512 branch-free complex propagating E2T projection."""
    for b in d_re.dom:
        for j in ring_mode_idx.dom:
            for m0 in d_re.dom[b, 0, j]:
                d_re[b, 0, j, m0], d_re[b, 1, j, m0] = 0.0, 0.0
                d_im[b, 0, j, m0], d_im[b, 1, j, m0] = 0.0, 0.0
            for r in ring_mode_idx.dom[j]:
                mu = ring_mode_idx[j, r]
                vr, vi = let(v_re[b, mu]), let(v_im[b, mu])
                for m in d_re.dom[b, 0, j]:
                    cr, ci = az_cos_re[mu, m], az_cos_im[mu, m]
                    sr, si = az_sin_re[mu, m], az_sin_im[mu, m]
                    d_re[b, 0, j, m] += cr * vr + ci * vi
                    d_im[b, 0, j, m] += cr * vi - ci * vr
                    d_re[b, 1, j, m] += sr * vr + si * vi
                    d_im[b, 1, j, m] += sr * vi - si * vr
