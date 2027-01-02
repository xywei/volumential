# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Checked Loopty LIR low-frequency 3D M2M, L2L, and plane-wave M2L kernels."""

from __future__ import annotations

import numpy as np
from loopty import Arr, DType, Fin, Real, Schedule, dims, kernel, local_scratch


_T_lt = DType("T_lt", default=Real, kind="floating")
(
    _n_par_lt, _n_ch_lt, _n_d_lt, _n_doff_lt, _phi_s_lt, _nm_p_lt, _nm_c_lt,
    _n_mmin_lt, _p_p1_lt, _p_c1_lt, _n_box_pw, _n_rad_pw, _n_dir_pw,
    _n_rad1_pw, _n_dft_pw, _n_rot_pw, _n_rotoff_pw, _n_ptr_pw, _n_pe_pw,
    _n_ne_pw, _nm_pw, _p1_pw, _n_hm_pw,
) = dims(
    "n_par_lt n_ch_lt n_d_lt n_doff_lt phi_s_lt nm_p_lt nm_c_lt "
    "n_mmin_lt p_p1_lt p_c1_lt n_box_pw n_rad_pw n_dir_pw n_rad1_pw "
    "n_dft_pw n_rot_pw n_rotoff_pw n_ptr_pw n_pe_pw n_ne_pw nm_pw p1_pw n_hm_pw"
)

_I, _A, _F, _R, _T = np.int32, Arr, Fin, Real, _T_lt
_Fd, _Fdo, _Fph = _F[_n_d_lt], _F[_n_doff_lt], _F[_phi_s_lt]
_Fpar, _Fch, _Fnmp, _Fnmc = _F[_n_par_lt], _F[_n_ch_lt], _F[_nm_p_lt], _F[_nm_c_lt]
_Fmm, _Fpp1, _Fpc1 = _F[_n_mmin_lt], _F[_p_p1_lt], _F[_p_c1_lt]
_Fbx, _Frad = _F[_n_box_pw], _F[_n_rad_pw]
_Frad1, _Fdir = _F[_n_rad1_pw], _F[_n_dir_pw]
_Fdft, _Frot, _Froto = _F[_n_dft_pw], _F[_n_rot_pw], _F[_n_rotoff_pw]
_Fptr, _Fpe, _Fne, _Fnmpw, _Fp1pw = (
    _F[_n_ptr_pw], _F[_n_pe_pw], _F[_n_ne_pw], _F[_nm_pw], _F[_p1_pw]
)
_Ad, _Ado, _Aphi4 = _A[_Fd, _R], _A[_Fdo, _I], _A[_F[4], _Fph, _R]
_Anmpw, _Arot, _Aroto = _A[_Fnmpw, _R], _A[_Frot, _R], _A[_Froto, _I]
_Ar1i, _Ari, _Adft = _A[_Frad1, _I], _A[_Frad, _I], _A[_Fdft, _R]
_Adir, _AbxD, _AbxM = _A[_Fdir, _R], _A[_Fbx, _Fdir, _R], _A[_Fbx, _Fnmpw, _T]
_Aq = _A[_Fp1pw, _Frad, _Fp1pw, _R]
_Auv, _Aw = _A[_F[49], _Fdir, _R], _A[_F[2], _Fdir, _R]
_Aptr, _Ape, _A_ne = _A[_Fptr, _I], _A[_Fpe, _I], _A[_Fne, _I]


@kernel(non_polyhedral=True)
def _apply_real_wigner_3d(
    p: _I, d_flat: _Ad, d_off: _Ado, transpose: _I,
    in_r: _Anmpw, in_i: _Anmpw, out_r: _Anmpw, out_i: _Anmpw,
):
    """Apply block-diagonal real Wigner d-matrix D[n] (or D[n]^T) to SH modes."""
    for n in range(p + 1):
        sz, base, off = 2 * n + 1, n * n, d_off[n]
        if transpose == 0:
            for i in range(sz):
                row_off, sr, si = off + i * sz, 0.0, 0.0
                for j in range(sz):
                    v = d_flat[row_off + j]
                    sr += v * in_r[base + j]
                    si += v * in_i[base + j]
                out_r[base + i] = sr
                out_i[base + i] = si
        else:
            for i in range(sz):
                out_r[base + i] = 0.0
                out_i[base + i] = 0.0
            for j in range(sz):
                row_off, xrj, xij = off + j * sz, in_r[base + j], in_i[base + j]
                for i in range(sz):
                    v = d_flat[row_off + i]
                    out_r[base + i] += v * xrj
                    out_i[base + i] += v * xij


@kernel(non_polyhedral=True)
def _apply_complex_wigner_3d(
    p: _I, dr_flat: _Arot, di_flat: _Arot, d_off: _Aroto, adjoint: _I,
    in_r: _Anmpw, in_i: _Anmpw, out_r: _Anmpw, out_i: _Anmpw,
):
    """Apply block-diagonal complex unitary Wigner rotation D or D^H."""
    for n in range(p + 1):
        sz, base, off = 2 * n + 1, n * n, d_off[n]
        if adjoint == 0:
            for i in range(sz):
                row_off, sr, si = off + i * sz, 0.0, 0.0
                for j in range(sz):
                    rr, ri = dr_flat[row_off + j], di_flat[row_off + j]
                    xr, xi = in_r[base + j], in_i[base + j]
                    sr += rr * xr - ri * xi
                    si += rr * xi + ri * xr
                out_r[base + i] = sr
                out_i[base + i] = si
        else:
            for i in range(sz):
                out_r[base + i] = 0.0
                out_i[base + i] = 0.0
            for j in range(sz):
                row_off, xrj, xij = off + j * sz, in_r[base + j], in_i[base + j]
                for i in range(sz):
                    rr, ri = dr_flat[row_off + i], di_flat[row_off + i]
                    out_r[base + i] += rr * xrj + ri * xij
                    out_i[base + i] += rr * xij - ri * xrj


@kernel(non_polyhedral=True)
def _apply_z_twist_3d(
    p: _I, sign: _I, c_phi: _A[_Fph, _R], s_phi: _A[_Fph, _R],
    in_r: _Anmpw, in_i: _Anmpw, out_r: _Anmpw, out_i: _Anmpw,
):
    """Apply azimuthal z-twist exp(i * sign * m * phi_q) to SH modes."""
    for n in range(p + 1):
        base = n * n + n
        out_r[base] = in_r[base]
        out_i[base] = in_i[base]
        for m in range(1, n + 1):
            cm, sm = c_phi[m], (-s_phi[m] if sign <= 0 else s_phi[m])
            xrp, xip = in_r[base + m], in_i[base + m]
            out_r[base + m] = xrp * cm - xip * sm
            out_i[base + m] = xrp * sm + xip * cm
            xrm, xim = in_r[base - m], in_i[base - m]
            out_r[base - m] = xrm * cm + xim * sm
            out_i[base - m] = xim * cm - xrm * sm


@kernel(non_polyhedral=True)
def _coax_octant_transfer_3d_sub(
    oct_i: _I, p_src: _I, p_dst: _I, p_min: _I,
    d_pos_flat: _Ad, d_neg_flat: _Ad, d_off: _Ado,
    c_phi_tab: _Aphi4, s_phi_tab: _Aphi4,
    coax_r: _A[_Fmm, _Fpp1, _Fpc1, _R], coax_i: _A[_Fmm, _Fpp1, _Fpc1, _R],
    t0r: _A[_Fnmc, _R], t0i: _A[_Fnmc, _R],
    out_r: _A[_Fnmp, _R], out_i: _A[_Fnmp, _R],
):
    """Apply octant point-and-shoot z-twist + Wigner + coaxial matvec + inverse."""
    q_xy, oz = oct_i % 4, oct_i // 4
    t1r = local_scratch((_nm_c_lt,), _R, init=0.0)
    t1i = local_scratch((_nm_c_lt,), _R, init=0.0)
    t2r = local_scratch((_nm_c_lt,), _R, init=0.0)
    t2i = local_scratch((_nm_c_lt,), _R, init=0.0)
    t3r = local_scratch((_nm_p_lt,), _R, init=0.0)
    t3i = local_scratch((_nm_p_lt,), _R, init=0.0)
    t4r = local_scratch((_nm_p_lt,), _R, init=0.0)
    t4i = local_scratch((_nm_p_lt,), _R, init=0.0)
    cf_row = local_scratch((_phi_s_lt,), _R, init=0.0)
    sf_row = local_scratch((_phi_s_lt,), _R, init=0.0)
    for k in Fin[_phi_s_lt]:
        cf_row[k] = c_phi_tab[q_xy, k]
        sf_row[k] = s_phi_tab[q_xy, k]
    _apply_z_twist_3d(p_src, 1, cf_row, sf_row, t0r, t0i, t1r, t1i)
    if oz != 0:
        _apply_real_wigner_3d(p_src, d_pos_flat, d_off, 0, t1r, t1i, t2r, t2i)
    else:
        _apply_real_wigner_3d(p_src, d_neg_flat, d_off, 0, t1r, t1i, t2r, t2i)
    for m in range(-p_min, p_min + 1):
        am = -m if m < 0 else m
        for nd in range(am, p_dst + 1):
            sr, si = 0.0, 0.0
            for ns in range(am, p_src + 1):
                id_s = ns * ns + ns + m
                xr, xi = t2r[id_s], t2i[id_s]
                cr_, ci_ = coax_r[am, nd, ns], coax_i[am, nd, ns]
                sr += cr_ * xr - ci_ * xi
                si += cr_ * xi + ci_ * xr
            id_d = nd * nd + nd + m
            t3r[id_d] = sr
            t3i[id_d] = si
    if oz != 0:
        _apply_real_wigner_3d(p_dst, d_pos_flat, d_off, 1, t3r, t3i, t4r, t4i)
    else:
        _apply_real_wigner_3d(p_dst, d_neg_flat, d_off, 1, t3r, t3i, t4r, t4i)
    _apply_z_twist_3d(p_dst, -1, cf_row, sf_row, t4r, t4i, out_r, out_i)


@kernel(non_polyhedral=True)
def eval_m2m_low_3d_lir(
    parent_children_loc: _A[_Fpar, _F[8], _I], p_p: _I, p_c: _I, p_min: _I,
    d_pos_flat: _Ad, d_neg_flat: _Ad, d_off: _Ado,
    c_phi_tab: _Aphi4, s_phi_tab: _Aphi4,
    coax_r: _A[_Fmm, _Fpp1, _Fpc1, _R], coax_i: _A[_Fmm, _Fpp1, _Fpc1, _R],
    mc_r: _A[_Fch, _Fnmc, _T], mc_i: _A[_Fch, _Fnmc, _T],
    mp_r: _A[_Fpar, _Fnmp, _T], mp_i: _A[_Fpar, _Fnmp, _T],
):
    """Low-frequency 3D coaxial point-and-shoot M2M across 8 child octants."""
    for pi in Fin[_n_par_lt]:
        t0r = local_scratch((_nm_c_lt,), _R, init=0.0)
        t0i = local_scratch((_nm_c_lt,), _R, init=0.0)
        out_r = local_scratch((_nm_p_lt,), _R, init=0.0)
        out_i = local_scratch((_nm_p_lt,), _R, init=0.0)
        for oct_i in range(8):
            cloc = parent_children_loc[pi, oct_i]
            if cloc < 0:
                continue
            for k in Fin[_nm_c_lt]:
                t0r[k] = float(mc_r[cloc, k])
                t0i[k] = float(mc_i[cloc, k])
            _coax_octant_transfer_3d_sub(
                oct_i, p_c, p_p, p_min, d_pos_flat, d_neg_flat, d_off,
                c_phi_tab, s_phi_tab, coax_r, coax_i, t0r, t0i, out_r, out_i,
            )
            for k in Fin[_nm_p_lt]:
                mp_r[pi, k] = float(mp_r[pi, k]) + out_r[k]
                mp_i[pi, k] = float(mp_i[pi, k]) + out_i[k]


@kernel(non_polyhedral=True)
def eval_l2l_low_3d_lir(
    child_parent_loc: _A[_Fch, _I], child_oct: _A[_Fch, _I],
    p_p: _I, p_c: _I, p_min: _I, d_pos_flat: _Ad, d_neg_flat: _Ad, d_off: _Ado,
    c_phi_tab: _Aphi4, s_phi_tab: _Aphi4,
    coax_r: _A[_Fmm, _Fpc1, _Fpp1, _R], coax_i: _A[_Fmm, _Fpc1, _Fpp1, _R],
    lp_r: _A[_Fpar, _Fnmp, _T], lp_i: _A[_Fpar, _Fnmp, _T],
    lc_r: _A[_Fch, _Fnmc, _T], lc_i: _A[_Fch, _Fnmc, _T],
):
    """Low-frequency 3D coaxial point-and-shoot L2L from parent to child boxes."""
    for ci in Fin[_n_ch_lt]:
        ploc = child_parent_loc[ci]
        if ploc < 0:
            continue
        t0r = local_scratch((_nm_p_lt,), _R, init=0.0)
        t0i = local_scratch((_nm_p_lt,), _R, init=0.0)
        out_r = local_scratch((_nm_c_lt,), _R, init=0.0)
        out_i = local_scratch((_nm_c_lt,), _R, init=0.0)
        for k in Fin[_nm_p_lt]:
            t0r[k] = float(lp_r[ploc, k])
            t0i[k] = float(lp_i[ploc, k])
        _coax_octant_transfer_3d_sub(
            child_oct[ci], p_p, p_c, p_min, d_pos_flat, d_neg_flat, d_off,
            c_phi_tab, s_phi_tab, coax_r, coax_i, t0r, t0i, out_r, out_i,
        )
        for k in Fin[_nm_c_lt]:
            lc_r[ci, k] = float(lc_r[ci, k]) + out_r[k]
            lc_i[ci, k] = float(lc_i[ci, k]) + out_i[k]


@kernel(non_polyhedral=True)
def eval_m2l_pw_dft_prep_3d_lir(
    ring_off: _Ar1i, ring_m: _Ari, dft_off: _Ar1i, dft_klim: _Ari,
    cos_phi: _Adir, sin_phi: _Adir, dft_c: _Adft, dft_s: _Adft,
):
    """Build contiguous per-ring azimuthal cosine/sine DFT lookup tables."""
    for j in Fin[_n_rad_pw]:
        m_ring, kl, d0, doff = ring_m[j], dft_klim[j], ring_off[j], dft_off[j]
        for k in range(kl + 1):
            base, idx_a = doff + k * m_ring, 0
            for q in range(m_ring):
                dft_c[base + q] = cos_phi[d0 + idx_a]
                dft_s[base + q] = sin_phi[d0 + idx_a]
                idx_a += k
                if idx_a >= m_ring:
                    idx_a -= m_ring


@kernel(non_polyhedral=True)
def eval_m2l_pw_m2e_3d_lir(
    p: _I, use_rot: _I, max_m: _I, n_what: _I,
    rot_r: _Arot, rot_i: _Arot, rot_off: _Aroto,
    ring_off: _Ar1i, ring_m: _Ari, dft_off: _Ar1i, dft_klim: _Ari,
    dft_c: _Adft, dft_s: _Adft, qm2e_r: _Aq, qm2e_i: _Aq,
    m_r: _AbxM, m_i: _AbxM,
    wp_r: _AbxD, wp_i: _AbxD, wn_r: _AbxD, wn_i: _AbxD,
):
    """Stage 1 of 6-cone plane-wave M2L: convert SH moments to +/-axis waves."""
    for b in Fin[_n_box_pw]:
        m_in_r = local_scratch((_nm_pw,), _R, init=0.0)
        m_in_i = local_scratch((_nm_pw,), _R, init=0.0)
        mrot_r = local_scratch((_nm_pw,), _R, init=0.0)
        mrot_i = local_scratch((_nm_pw,), _R, init=0.0)
        fp_r = local_scratch((max_m,), _R, init=0.0)
        fp_i = local_scratch((max_m,), _R, init=0.0)
        fn_r = local_scratch((max_m,), _R, init=0.0)
        fn_i = local_scratch((max_m,), _R, init=0.0)
        wp_hat_r = local_scratch((n_what,), _R, init=0.0)
        wp_hat_i = local_scratch((n_what,), _R, init=0.0)
        wn_hat_r = local_scratch((n_what,), _R, init=0.0)
        wn_hat_i = local_scratch((n_what,), _R, init=0.0)
        for k in Fin[_nm_pw]:
            m_in_r[k] = float(m_r[b, k])
            m_in_i[k] = float(m_i[b, k])
        if use_rot != 0:
            _apply_complex_wigner_3d(
                p, rot_r, rot_i, rot_off, 0, m_in_r, m_in_i, mrot_r, mrot_i
            )
        else:
            for k in Fin[_nm_pw]:
                mrot_r[k] = m_in_r[k]
                mrot_i[k] = m_in_i[k]
        for j in Fin[_n_rad_pw]:
            m_ring, d0, kl, doff = ring_m[j], ring_off[j], dft_klim[j], dft_off[j]
            for m in range(-p, p + 1):
                am = -m if m < 0 else m
                ev_r, ev_i, od_r, od_i = 0.0, 0.0, 0.0, 0.0
                for n in range(am, p + 1, 2):
                    idx = n * n + n + m
                    qr, qi = qm2e_r[am, j, n], qm2e_i[am, j, n]
                    mr_, mi_ = mrot_r[idx], mrot_i[idx]
                    ev_r += qr * mr_ - qi * mi_
                    ev_i += qr * mi_ + qi * mr_
                for n in range(am + 1, p + 1, 2):
                    idx = n * n + n + m
                    qr, qi = qm2e_r[am, j, n], qm2e_i[am, j, n]
                    mr_, mi_ = mrot_r[idx], mrot_i[idx]
                    od_r += qr * mr_ - qi * mi_
                    od_i += qr * mi_ + qi * mr_
                wp_hat_r[m + p] = ev_r + od_r
                wp_hat_i[m + p] = ev_i + od_i
                wn_hat_r[m + p] = ev_r - od_r
                wn_hat_i[m + p] = ev_i - od_i
            for q in range(m_ring):
                fp_r[q] = 0.0
                fp_i[q] = 0.0
                fn_r[q] = 0.0
                fn_i[q] = 0.0
            for m in range(-p, p + 1):
                k_m = m % m_ring
                if k_m < 0:
                    k_m += m_ring
                fp_r[k_m] += wp_hat_r[m + p]
                fp_i[k_m] += wp_hat_i[m + p]
                fn_r[k_m] += wn_hat_r[m + p]
                fn_i[k_m] += wn_hat_i[m + p]
            f0pr, f0pi, f0nr, f0ni = fp_r[0], fp_i[0], fn_r[0], fn_i[0]
            for q in range(m_ring):
                wp_r[b, d0 + q] = f0pr
                wp_i[b, d0 + q] = f0pi
                wn_r[b, d0 + q] = f0nr
                wn_i[b, d0 + q] = f0ni
            k_pair_end = min((m_ring - 1) // 2, kl)
            for k in range(1, k_pair_end + 1):
                km, k_off = m_ring - k, doff + k * m_ring
                p_sr, p_si = fp_r[k] + fp_r[km], fp_i[k] + fp_i[km]
                p_dr, p_di = -(fp_i[k] - fp_i[km]), fp_r[k] - fp_r[km]
                n_sr, n_si = fn_r[k] + fn_r[km], fn_i[k] + fn_i[km]
                n_dr, n_di = -(fn_i[k] - fn_i[km]), fn_r[k] - fn_r[km]
                for q in range(m_ring):
                    ck, sk = dft_c[k_off + q], dft_s[k_off + q]
                    wp_r[b, d0 + q] += p_sr * ck + p_dr * sk
                    wp_i[b, d0 + q] += p_si * ck + p_di * sk
                    wn_r[b, d0 + q] += n_sr * ck + n_dr * sk
                    wn_i[b, d0 + q] += n_si * ck + n_di * sk
            if (m_ring % 2) == 0 and (m_ring // 2) <= kl:
                kh = m_ring // 2
                kh_off = doff + kh * m_ring
                pr_h, pi_h, nr_h, ni_h = fp_r[kh], fp_i[kh], fn_r[kh], fn_i[kh]
                for q in range(m_ring):
                    ck = dft_c[kh_off + q]
                    wp_r[b, d0 + q] += pr_h * ck
                    wp_i[b, d0 + q] += pi_h * ck
                    wn_r[b, d0 + q] += nr_h * ck
                    wn_i[b, d0 + q] += ni_h * ck


@kernel(non_polyhedral=True)
def _pw_cone_accum_3d_sub(
    e0: _I, e1: _I, cone_src: _Ape, cone_uv: _Ape, cone_dw: _Ape,
    t_uv_r: _Auv, t_uv_i: _Auv, t_w_r: _Aw, t_w_i: _Aw,
    w_r: _AbxD, w_i: _AbxD, v_r: _Adir, v_i: _Adir,
):
    """Accumulate one (+ or -) plane-wave cone over dw=2 and dw=3 cousins."""
    a2_r = local_scratch((_n_dir_pw,), _R, init=0.0)
    a2_i = local_scratch((_n_dir_pw,), _R, init=0.0)
    a3_r = local_scratch((_n_dir_pw,), _R, init=0.0)
    a3_i = local_scratch((_n_dir_pw,), _R, init=0.0)
    for e in range(e0, e1):
        s, uv = cone_src[e], cone_uv[e]
        is_dw2 = cone_dw[e] == 2
        for d in Fin[_n_dir_pw]:
            tr, ti, wr, wi = t_uv_r[uv, d], t_uv_i[uv, d], w_r[s, d], w_i[s, d]
            pr, pi_v = tr * wr - ti * wi, tr * wi + ti * wr
            if is_dw2:
                a2_r[d] += pr
                a2_i[d] += pi_v
            else:
                a3_r[d] += pr
                a3_i[d] += pi_v
    for d in Fin[_n_dir_pw]:
        v_r[d] = (t_w_r[0, d] * a2_r[d] - t_w_i[0, d] * a2_i[d]) + (
            t_w_r[1, d] * a3_r[d] - t_w_i[1, d] * a3_i[d]
        )
        v_i[d] = (t_w_r[0, d] * a2_i[d] + t_w_i[0, d] * a2_r[d]) + (
            t_w_r[1, d] * a3_i[d] + t_w_i[1, d] * a3_r[d]
        )


@kernel(non_polyhedral=True)
def _pw_ring_dft_side_3d_sub(
    m_ring: _I, d0: _I, kl: _I, doff: _I, has_side: _I,
    dft_c: _Adft, dft_s: _Adft, v_r: _Adir, v_i: _Adir,
    h_r: _A[_F[_n_hm_pw], _R], h_i: _A[_F[_n_hm_pw], _R],
):
    """Evaluate one (+/-) ring azimuthal DFT for E2L into ``(h_r, h_i)``."""
    k_pair_end = min((m_ring - 1) // 2, kl)
    if has_side == 0:
        h_r[0] = 0.0
        h_i[0] = 0.0
        for k in range(1, k_pair_end + 1):
            km = m_ring - k
            h_r[k] = 0.0
            h_i[k] = 0.0
            h_r[km] = 0.0
            h_i[km] = 0.0
        if (m_ring % 2) == 0 and (m_ring // 2) <= kl:
            h_r[m_ring // 2] = 0.0
            h_i[m_ring // 2] = 0.0
    else:
        s0r, s0i = 0.0, 0.0
        for q in range(m_ring):
            s0r += v_r[d0 + q]
            s0i += v_i[d0 + q]
        h_r[0] = s0r
        h_i[0] = s0i
        for k in range(1, k_pair_end + 1):
            km, k_off = m_ring - k, doff + k * m_ring
            cr_, ci_, sr_, si_ = 0.0, 0.0, 0.0, 0.0
            for q in range(m_ring):
                ck, sk = dft_c[k_off + q], dft_s[k_off + q]
                vr, vi = v_r[d0 + q], v_i[d0 + q]
                cr_ += vr * ck
                ci_ += vi * ck
                sr_ += vr * sk
                si_ += vi * sk
            h_r[k] = cr_ + si_
            h_i[k] = ci_ - sr_
            h_r[km] = cr_ - si_
            h_i[km] = ci_ + sr_
        if (m_ring % 2) == 0 and (m_ring // 2) <= kl:
            kh = m_ring // 2
            kh_off, cr_, ci_ = doff + kh * m_ring, 0.0, 0.0
            for q in range(m_ring):
                ck = dft_c[kh_off + q]
                cr_ += v_r[d0 + q] * ck
                ci_ += v_i[d0 + q] * ck
            h_r[kh] = cr_
            h_i[kh] = ci_


@kernel(non_polyhedral=True)
def eval_m2l_pw_e2el_3d_lir(
    p: _I, use_rot: _I, max_m: _I, rot_r: _Arot, rot_i: _Arot, rot_off: _Aroto,
    ring_off: _Ar1i, ring_m: _Ari, dft_off: _Ar1i, dft_klim: _Ari,
    dft_c: _Adft, dft_s: _Adft, qe2l_r: _Aq, qe2l_i: _Aq,
    t_uv_r: _Auv, t_uv_i: _Auv, t_w_r: _Aw, t_w_i: _Aw,
    pos_ptr: _Aptr, pos_src: _Ape, pos_uv: _Ape, pos_dw: _Ape,
    neg_ptr: _Aptr, neg_src: _A_ne, neg_uv: _A_ne, neg_dw: _A_ne,
    wp_r: _AbxD, wp_i: _AbxD, wn_r: _AbxD, wn_i: _AbxD,
    l_r: _AbxM, l_i: _AbxM,
):
    """Stage 2 of 6-cone plane-wave M2L: fused E2E + E2L per target box."""
    for t in Fin[_n_box_pw]:
        pp0, pp1, np0, np1 = pos_ptr[t], pos_ptr[t + 1], neg_ptr[t], neg_ptr[t + 1]
        if pp0 >= pp1 and np0 >= np1:
            continue
        vp_r = local_scratch((_n_dir_pw,), _R, init=0.0)
        vp_i = local_scratch((_n_dir_pw,), _R, init=0.0)
        vn_r = local_scratch((_n_dir_pw,), _R, init=0.0)
        vn_i = local_scratch((_n_dir_pw,), _R, init=0.0)
        hp_r = local_scratch((max_m,), _R, init=0.0)
        hp_i = local_scratch((max_m,), _R, init=0.0)
        hn_r = local_scratch((max_m,), _R, init=0.0)
        hn_i = local_scratch((max_m,), _R, init=0.0)
        lrot_r = local_scratch((_nm_pw,), _R, init=0.0)
        lrot_i = local_scratch((_nm_pw,), _R, init=0.0)
        lout_r = local_scratch((_nm_pw,), _R, init=0.0)
        lout_i = local_scratch((_nm_pw,), _R, init=0.0)
        has_pos, has_neg = (1 if pp0 < pp1 else 0), (1 if np0 < np1 else 0)
        if has_pos != 0:
            _pw_cone_accum_3d_sub(
                pp0, pp1, pos_src, pos_uv, pos_dw,
                t_uv_r, t_uv_i, t_w_r, t_w_i, wp_r, wp_i, vp_r, vp_i,
            )
        if has_neg != 0:
            _pw_cone_accum_3d_sub(
                np0, np1, neg_src, neg_uv, neg_dw,
                t_uv_r, t_uv_i, t_w_r, t_w_i, wn_r, wn_i, vn_r, vn_i,
            )
        for j in Fin[_n_rad_pw]:
            m_ring, d0, kl, doff = ring_m[j], ring_off[j], dft_klim[j], dft_off[j]
            _pw_ring_dft_side_3d_sub(
                m_ring, d0, kl, doff, has_pos, dft_c, dft_s, vp_r, vp_i, hp_r, hp_i
            )
            _pw_ring_dft_side_3d_sub(
                m_ring, d0, kl, doff, has_neg, dft_c, dft_s, vn_r, vn_i, hn_r, hn_i
            )
            for m in range(-p, p + 1):
                am = -m if m < 0 else m
                k_m = m % m_ring
                if k_m < 0:
                    k_m += m_ring
                ev_r, ev_i = hp_r[k_m] + hn_r[k_m], hp_i[k_m] + hn_i[k_m]
                od_r, od_i = hp_r[k_m] - hn_r[k_m], hp_i[k_m] - hn_i[k_m]
                for n in range(am, p + 1, 2):
                    idx = n * n + n + m
                    qr, qi = qe2l_r[am, j, n], qe2l_i[am, j, n]
                    lrot_r[idx] += qr * ev_r - qi * ev_i
                    lrot_i[idx] += qr * ev_i + qi * ev_r
                for n in range(am + 1, p + 1, 2):
                    idx = n * n + n + m
                    qr, qi = qe2l_r[am, j, n], qe2l_i[am, j, n]
                    lrot_r[idx] += qr * od_r - qi * od_i
                    lrot_i[idx] += qr * od_i + qi * od_r
        if use_rot != 0:
            _apply_complex_wigner_3d(
                p, rot_r, rot_i, rot_off, 1, lrot_r, lrot_i, lout_r, lout_i
            )
            for k in Fin[_nm_pw]:
                l_r[t, k] = float(l_r[t, k]) + lout_r[k]
                l_i[t, k] = float(l_i[t, k]) + lout_i[k]
        else:
            for k in Fin[_nm_pw]:
                l_r[t, k] = float(l_r[t, k]) + lrot_r[k]
                l_i[t, k] = float(l_i[t, k]) + lrot_i[k]


_F64_LT = np.dtype(np.float64)


def build_low_trans_schedules(
    real_dtype: np.dtype = _F64_LT, *, openmp: bool = True
) -> dict[str, Schedule]:
    """Build checked Loopty schedules for low-frequency M2M, L2L, and PW M2L."""
    dt = np.dtype(real_dtype)
    s_m2m = Schedule(eval_m2m_low_3d_lir.specialize(T_lt=dt), target="c")
    s_l2l = Schedule(eval_l2l_low_3d_lir.specialize(T_lt=dt), target="c")
    s_dft = Schedule(eval_m2l_pw_dft_prep_3d_lir, target="c")
    s_m2e = Schedule(eval_m2l_pw_m2e_3d_lir.specialize(T_lt=dt), target="c")
    s_e2el = Schedule(eval_m2l_pw_e2el_3d_lir.specialize(T_lt=dt), target="c")
    if openmp:
        s_m2m = s_m2m.parallelize_disjoint("pi").schedule_dynamic(
            "pi", policy="dynamic", chunk=4
        )
        s_l2l = s_l2l.parallelize_disjoint("ci").schedule_dynamic(
            "ci", policy="dynamic", chunk=4
        )
        s_m2e = s_m2e.parallelize_disjoint("b")
        s_e2el = s_e2el.parallelize_disjoint("t").schedule_dynamic(
            "t", policy="dynamic", chunk=4
        )
    return {
        "eval_m2m_low_3d_lir": s_m2m,
        "eval_l2l_low_3d_lir": s_l2l,
        "eval_m2l_pw_dft_prep_3d_lir": s_dft,
        "eval_m2l_pw_m2e_3d_lir": s_m2e,
        "eval_m2l_pw_e2el_3d_lir": s_e2el,
    }
