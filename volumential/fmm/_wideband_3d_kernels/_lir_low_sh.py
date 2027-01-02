# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Checked Loopty LIR low-frequency 3D spherical-harmonic kernels."""

from __future__ import annotations

import numpy as np
from loopty import Arr, DType, Fin, Real, Schedule, dims, kernel, local_scratch
from loopty.math import ceil, cos, cosh, exp, sin, sinh, sqrt


_T_sh = DType("T_sh", default=Real, kind="floating")
(
    _p1_d, _nm_d, _nm1_d, _n_leaf_sh, _n_box_sh, _n_loc_sh, _n_src_sh,
    _n_tgt_sh, _n_cr_sh, _n_dip_sh, _n_grad_sh, _n_ptr_sh, _n_edge_sh,
) = dims(
    "p1_d nm_d nm1_d n_leaf_sh n_box_sh n_loc_sh n_src_sh n_tgt_sh "
    "n_cr_sh n_dip_sh n_grad_sh n_ptr_sh n_edge_sh"
)

_I, _A, _F, _R, _T = np.int32, Arr, Fin, Real, _T_sh
_Ap1, _Ap2 = _A[_F[_p1_d], _R], _A[_F[_p1_d], _F[_p1_d], _R]
_Anm, _Anm1 = _A[_F[_nm_d], _R], _A[_F[_nm1_d], _R]
_Alfi, _Apti, _Aedi, _Abxi = (
    _A[_F[_n_leaf_sh], _I], _A[_F[_n_ptr_sh], _I],
    _A[_F[_n_edge_sh], _I], _A[_F[_n_box_sh], _I],
)
_Abx, _Asr = _A[_F[_n_box_sh], _T], _A[_F[_n_src_sh], _T]
_Atg, _Acr = _A[_F[_n_tgt_sh], _T], _A[_F[_n_cr_sh], _T]
_Adp, _Agr = _A[_F[_n_dip_sh], _T], _A[_F[_n_grad_sh], _T]
_A_loc = _A[_F[_n_loc_sh], _F[_nm_d], _T]


@kernel(non_polyhedral=True)
def _eval_schmidt_pnm_3d(p: _I, u: _R, p_buf: _Ap2):
    """Evaluate Schmidt semi-normalized associated Legendre tilde_P_n^m(u)."""
    s2 = 1.0 - u * u
    s = sqrt(s2) if s2 > 0.0 else 0.0
    p_buf[0, 0] = 1.0
    for m in range(1, p + 1):
        p_buf[m, m] = sqrt(float(2 * m - 1) / float(2 * m)) * s * p_buf[m - 1, m - 1]
    for m in range(p):
        p_buf[m + 1, m] = sqrt(float(2 * m + 1)) * u * p_buf[m, m]
        for n in range(m + 2, p + 1):
            denom = sqrt(float(n * n - m * m))
            c1 = float(2 * n - 1) / denom
            c2 = sqrt(float((n - 1) * (n - 1) - m * m)) / denom
            p_buf[n, m] = c1 * u * p_buf[n - 1, m] - c2 * p_buf[n - 2, m]


@kernel(non_polyhedral=True)
def _eval_scaled_jn_hat_3d(p: _I, zr: _R, zi: _R, jr: _Ap1, ji: _Ap1):
    """Evaluate scaled spherical Bessel j_hat_n(z) = (2n+1)!! j_n(z) / z^n."""
    zabs = sqrt(zr * zr + zi * zi)
    z2r, z2i = zr * zr - zi * zi, 2.0 * zr * zi
    if zabs < 0.5:
        for n in range(p + 1):
            tr, ti, ar, ai = 1.0, 0.0, 1.0, 0.0
            for r in range(1, 33):
                inv_d = -0.5 / float(r * (2 * n + 2 * r + 1))
                ntr = (tr * z2r - ti * z2i) * inv_d
                nti = (tr * z2i + ti * z2r) * inv_d
                tr, ti = ntr, nti
                ar += tr
                ai += ti
                if abs(tr) + abs(ti) < 1.0e-16 * (abs(ar) + abs(ai)):
                    break
            jr[n] = ar
            ji[n] = ai
    else:
        m_top = max(p + 25, int(ceil(zabs)) + 30)
        rr, ri = 1.0, 0.0
        for step_i in range(m_top + 1):
            n = m_top - step_i
            sc = 1.0 / float((2 * n + 3) * (2 * n + 5))
            dr = 1.0 - (z2r * rr - z2i * ri) * sc
            di = -(z2r * ri + z2i * rr) * sc
            inv_d2 = 1.0 / (dr * dr + di * di)
            rr, ri = dr * inv_d2, -di * inv_d2
            if n < p:
                jr[n + 1] = rr
                ji[n + 1] = ri
        sin_zr, cos_zr = sin(zr), cos(zr)
        num_r = sin_zr * cosh(zi) if zi != 0.0 else sin_zr
        num_i = cos_zr * sinh(zi) if zi != 0.0 else 0.0
        inv_z2 = 1.0 / (zr * zr + zi * zi)
        jr[0] = (num_r * zr + num_i * zi) * inv_z2
        ji[0] = (num_i * zr - num_r * zi) * inv_z2
        for n in range(p):
            cr_, ci_, r_r, r_i = jr[n], ji[n], jr[n + 1], ji[n + 1]
            jr[n + 1] = cr_ * r_r - ci_ * r_i
            ji[n + 1] = cr_ * r_i + ci_ * r_r


@kernel(non_polyhedral=True)
def _eval_scaled_hn_3d(
    p: _I, r: _R, kr: _R, ki: _R, s: _R, hr: _Ap1, hi: _Ap1
):
    """Evaluate scaled spherical Hankel H_n(kr; s)."""
    inv_r, ang = 1.0 / r, kr * r
    damp = exp(-ki * r) * inv_r if ki != 0.0 else inv_r
    hr[0] = damp * cos(ang)
    hi[0] = damp * sin(ang)
    if p > 0:
        sr_rat = s * inv_r
        f1r, f1i = sr_rat * (1.0 + ki * r), sr_rat * (-kr * r)
        hr[1] = f1r * hr[0] - f1i * hi[0]
        hi[1] = f1r * hi[0] + f1i * hr[0]
        ks2r, ks2i = (kr * kr - ki * ki) * s * s, (2.0 * kr * ki) * s * s
        for n in range(2, p + 1):
            sc = 1.0 / float((2 * n - 1) * (2 * n - 3))
            tr = (ks2r * hr[n - 2] - ks2i * hi[n - 2]) * sc
            ti = (ks2r * hi[n - 2] + ks2i * hr[n - 2]) * sc
            hr[n] = sr_rat * hr[n - 1] - tr
            hi[n] = sr_rat * hi[n - 1] - ti


@kernel(non_polyhedral=True)
def _eval_sh_point_3d(
    p: _I, is_singular: _I, dx: _R, dy: _R, dz: _R, kr: _R, ki: _R, s: _R,
    p_buf: _Ap2, rad_r: _Ap1, rad_i: _Ap1, cm_buf: _Ap1, sm_buf: _Ap1,
    out_r: _Anm1, out_i: _Anm1,
):
    """Evaluate regular (``Psi_tilde``, 0) or singular (``Phi_tilde``, 1) SH."""
    r = sqrt(dx * dx + dy * dy + dz * dz)
    u = (dz / r) if r > 0.0 else 1.0
    rho = sqrt(dx * dx + dy * dy)
    cphi = (dx / rho) if rho > 0.0 else 1.0
    sphi = (dy / rho) if rho > 0.0 else 0.0
    cm_buf[0] = 1.0
    sm_buf[0] = 0.0
    for m in range(1, p + 1):
        cm_buf[m] = cm_buf[m - 1] * cphi - sm_buf[m - 1] * sphi
        sm_buf[m] = sm_buf[m - 1] * cphi + cm_buf[m - 1] * sphi
    _eval_schmidt_pnm_3d(p, u, p_buf)
    if is_singular == 0:
        _eval_scaled_jn_hat_3d(p, kr * r, ki * r, rad_r, rad_i)
    else:
        _eval_scaled_hn_3d(p, r, kr, ki, s, rad_r, rad_i)
    inv_s, rp = 1.0 / s, 1.0
    for n in range(p + 1):
        fr = (rp * rad_r[n]) if is_singular == 0 else rad_r[n]
        fi = (rp * rad_i[n]) if is_singular == 0 else rad_i[n]
        base, p0 = n * n + n, p_buf[n, 0]
        out_r[base] = fr * p0
        out_i[base] = fi * p0
        for m in range(1, n + 1):
            pm, cm, sm = p_buf[n, m], cm_buf[m], sm_buf[m]
            ar, ai = fr * pm, fi * pm
            out_r[base + m] = ar * cm - ai * sm
            out_i[base + m] = ar * sm + ai * cm
            out_r[base - m] = ar * cm + ai * sm
            out_i[base - m] = ai * cm - ar * sm
        if is_singular == 0:
            rp *= r * inv_s


@kernel(non_polyhedral=True)
def _modal_deriv_coeffs_3d(
    n: _I, m: _I, kind: _I, inv_s: _R, ks2r: _R, ks2i: _R, out: _A[_F[10], _R]
):
    """Fill (cdn_r, cdn_i, cup_r, cup_i, w_dn, w_up, a_dn, a_up, b_dn, b_up)."""
    cdn_r, cdn_i, cup_r, cup_i = 0.0, 0.0, 0.0, 0.0
    if kind == 0:
        cdn_r = inv_s
        sc = inv_s / float((2 * n + 1) * (2 * n + 3))
        cup_r, cup_i = ks2r * sc, ks2i * sc
    else:
        if n >= 1:
            sc = inv_s / float((2 * n - 1) * (2 * n + 1))
            cdn_r, cdn_i = ks2r * sc, ks2i * sc
        cup_r = inv_s
    am = -m if m < 0 else m
    w_dn = sqrt(float(n * n - m * m)) if (n >= 1 and am <= n - 1) else 0.0
    w_up = sqrt(float((n + 1) * (n + 1) - m * m))
    a_dn, b_dn = 0.0, 0.0
    if m >= 0:
        v = (n - m - 1) * (n - m)
        a_dn = -sqrt(float(v)) if v > 0 else 0.0
        a_up = sqrt(float((n + m + 1) * (n + m + 2)))
    else:
        mm = -m
        a_dn = sqrt(float((n + mm - 1) * (n + mm)))
        a_up = -sqrt(float((n - mm + 1) * (n - mm + 2)))
    amp = -(m + 1) if (m + 1) < 0 else (m + 1)
    if not (n >= 1 and amp <= n - 1):
        a_dn = 0.0
    if m <= 0:
        mm = -m
        v = (n - mm - 1) * (n - mm)
        b_dn = -sqrt(float(v)) if v > 0 else 0.0
        b_up = sqrt(float((n + mm + 1) * (n + mm + 2)))
    else:
        b_dn = sqrt(float((n + m - 1) * (n + m)))
        b_up = -sqrt(float((n - m + 1) * (n - m + 2)))
    amm = -(m - 1) if (m - 1) < 0 else (m - 1)
    if not (n >= 1 and amm <= n - 1):
        b_dn = 0.0
    out[0] = cdn_r
    out[1] = cdn_i
    out[2] = cup_r
    out[3] = cup_i
    out[4] = w_dn
    out[5] = w_up
    out[6] = a_dn
    out[7] = a_up
    out[8] = b_dn
    out[9] = b_up


@kernel(non_polyhedral=True)
def _apply_modal_deriv_3d(
    p: _I, kind: _I, kr: _R, ki: _R, s: _R, ar: _Anm1, ai: _Anm1,
    dxr: _Anm, dxi: _Anm, dyr: _Anm, dyi: _Anm, dzr: _Anm, dzi: _Anm,
):
    """Apply exact singularity-free modal derivative to Psi/Phi modes."""
    inv_s = 1.0 / s
    ks2r, ks2i = (kr * kr - ki * ki) * s * s, (2.0 * kr * ki) * s * s
    cf = local_scratch((10,), _R, init=0.0)
    for n in range(p + 1):
        b_dn_row = (n - 1) * (n - 1) + (n - 1)
        b_up_row = (n + 1) * (n + 1) + (n + 1)
        for m in range(-n, n + 1):
            idx = n * n + n + m
            _modal_deriv_coeffs_3d(n, m, kind, inv_s, ks2r, ks2i, cf)
            cdn_r, cdn_i, cup_r, cup_i = cf[0], cf[1], cf[2], cf[3]
            w_dn, w_up, a_dn, a_up, b_dn, b_up = (
                cf[4], cf[5], cf[6], cf[7], cf[8], cf[9]
            )
            zr = -w_up * (cup_r * ar[b_up_row + m] - cup_i * ai[b_up_row + m])
            zi = -w_up * (cup_r * ai[b_up_row + m] + cup_i * ar[b_up_row + m])
            if w_dn != 0.0:
                zr += w_dn * (cdn_r * ar[b_dn_row + m] - cdn_i * ai[b_dn_row + m])
                zi += w_dn * (cdn_r * ai[b_dn_row + m] + cdn_i * ar[b_dn_row + m])
            dzr[idx] = zr
            dzi[idx] = zi
            id_pu, id_mu = b_up_row + m + 1, b_up_row + m - 1
            dpr = -a_up * (cup_r * ar[id_pu] - cup_i * ai[id_pu])
            dpi = -a_up * (cup_r * ai[id_pu] + cup_i * ar[id_pu])
            if a_dn != 0.0:
                id_pd = b_dn_row + m + 1
                dpr += a_dn * (cdn_r * ar[id_pd] - cdn_i * ai[id_pd])
                dpi += a_dn * (cdn_r * ai[id_pd] + cdn_i * ar[id_pd])
            dmr = -b_up * (cup_r * ar[id_mu] - cup_i * ai[id_mu])
            dmi = -b_up * (cup_r * ai[id_mu] + cup_i * ar[id_mu])
            if b_dn != 0.0:
                id_md = b_dn_row + m - 1
                dmr += b_dn * (cdn_r * ar[id_md] - cdn_i * ai[id_md])
                dmi += b_dn * (cdn_r * ai[id_md] + cdn_i * ar[id_md])
            dxr[idx] = 0.5 * (dpr + dmr)
            dxi[idx] = 0.5 * (dpi + dmi)
            dyr[idx] = 0.5 * (dpi - dmi)
            dyi[idx] = -0.5 * (dpr - dmr)


@kernel(non_polyhedral=True)
def _apply_modal_deriv_transpose_3d(
    p: _I, kind: _I, kr: _R, ki: _R, s: _R, cr: _Anm, ci: _Anm,
    cxr: _Anm1, cxi: _Anm1, cyr: _Anm1, cyi: _Anm1, czr: _Anm1, czi: _Anm1,
):
    """Apply unconjugated adjoint of modal derivative to coefficients C(n, m)."""
    for k in range((p + 2) * (p + 2)):
        cxr[k] = 0.0
        cxi[k] = 0.0
        cyr[k] = 0.0
        cyi[k] = 0.0
        czr[k] = 0.0
        czi[k] = 0.0
    inv_s = 1.0 / s
    ks2r, ks2i = (kr * kr - ki * ki) * s * s, (2.0 * kr * ki) * s * s
    cf = local_scratch((10,), _R, init=0.0)
    for n in range(p + 1):
        b_dn_row = (n - 1) * (n - 1) + (n - 1)
        b_up_row = (n + 1) * (n + 1) + (n + 1)
        for m in range(-n, n + 1):
            idx = n * n + n + m
            vr, vi = cr[idx], ci[idx]
            if vr == 0.0 and vi == 0.0:
                continue
            _modal_deriv_coeffs_3d(n, m, kind, inv_s, ks2r, ks2i, cf)
            dn_r, dn_i = cf[0] * vr - cf[1] * vi, cf[0] * vi + cf[1] * vr
            up_r, up_i = cf[2] * vr - cf[3] * vi, cf[2] * vi + cf[3] * vr
            w_dn, w_up, a_dn, a_up, b_dn, b_up = (
                cf[4], cf[5], cf[6], cf[7], cf[8], cf[9]
            )
            if w_dn != 0.0:
                czr[b_dn_row + m] += w_dn * dn_r
                czi[b_dn_row + m] += w_dn * dn_i
            czr[b_up_row + m] -= w_up * up_r
            czi[b_up_row + m] -= w_up * up_i
            if a_dn != 0.0:
                id_p, tr, ti = b_dn_row + m + 1, 0.5 * a_dn * dn_r, 0.5 * a_dn * dn_i
                cxr[id_p] += tr
                cxi[id_p] += ti
                cyr[id_p] += ti
                cyi[id_p] -= tr
            id_pu = b_up_row + m + 1
            tr_pu, ti_pu = -0.5 * a_up * up_r, -0.5 * a_up * up_i
            cxr[id_pu] += tr_pu
            cxi[id_pu] += ti_pu
            cyr[id_pu] += ti_pu
            cyi[id_pu] -= tr_pu
            if b_dn != 0.0:
                id_m, tr, ti = b_dn_row + m - 1, 0.5 * b_dn * dn_r, 0.5 * b_dn * dn_i
                cxr[id_m] += tr
                cxi[id_m] += ti
                cyr[id_m] -= ti
                cyi[id_m] += tr
            id_mu = b_up_row + m - 1
            tr_mu, ti_mu = -0.5 * b_up * up_r, -0.5 * b_up * up_i
            cxr[id_mu] += tr_mu
            cxi[id_mu] += ti_mu
            cyr[id_mu] -= ti_mu
            cyi[id_mu] += tr_mu


@kernel(non_polyhedral=True)
def _accum_flip_m_3d_sub(
    p: _I, dr: _Anm, di: _Anm, acc_r: _Anm, acc_i: _Anm
):
    """Accumulate ``(dr, di)[n^2+n-m]`` into ``(acc_r, acc_i)[n^2+n+m]``."""
    for n in range(p + 1):
        base = n * n + n
        for m in range(-n, n + 1):
            acc_r[base + m] += dr[base - m]
            acc_i[base + m] += di[base - m]


@kernel(non_polyhedral=True)
def eval_sh_src_to_exp_3d_lir(
    tgt_box_ids: _Alfi, tgt_loc_ids: _Alfi, src_ptr: _Apti, src_box_ids: _Aedi,
    src_start: _Abxi, src_end: _Abxi, cx: _Abx, cy: _Abx, cz: _Abx,
    sx: _Asr, sy: _Asr, sz: _Asr, has_chg: _I, cr: _Acr, ci: _Acr, has_dip: _I,
    pxr: _Adp, pxi: _Adp, pyr: _Adp, pyi: _Adp, pzr: _Adp, pzi: _Adp,
    kr: _R, ki: _R, p: _I, p1: _I, p1_dim: _I, nmodes1: _I, rscale: _R,
    is_singular: _I, out_r: _A_loc, out_i: _A_loc,
):
    """Unified low-frequency 3D P2M (``is_singular=0``) and List-4 P2L (``1``)."""
    for ti in Fin[_n_leaf_sh]:
        p0, p1_ = src_ptr[ti], src_ptr[ti + 1]
        if p0 >= p1_:
            continue
        tb, tloc = tgt_box_ids[ti], tgt_loc_ids[ti]
        bx, by, bz = float(cx[tb]), float(cy[tb]), float(cz[tb])
        p_buf = local_scratch((p1_dim, p1_dim), _R, init=0.0)
        rad_r = local_scratch((p1_dim,), _R, init=0.0)
        rad_i = local_scratch((p1_dim,), _R, init=0.0)
        cm = local_scratch((p1_dim,), _R, init=0.0)
        sm = local_scratch((p1_dim,), _R, init=0.0)
        bas_r = local_scratch((nmodes1,), _R, init=0.0)
        bas_i = local_scratch((nmodes1,), _R, init=0.0)
        axr = local_scratch((nmodes1,), _R, init=0.0)
        axi = local_scratch((nmodes1,), _R, init=0.0)
        ayr = local_scratch((nmodes1,), _R, init=0.0)
        ayi = local_scratch((nmodes1,), _R, init=0.0)
        azr = local_scratch((nmodes1,), _R, init=0.0)
        azi = local_scratch((nmodes1,), _R, init=0.0)
        dxr = local_scratch((_nm_d,), _R, init=0.0)
        dxi = local_scratch((_nm_d,), _R, init=0.0)
        dyr = local_scratch((_nm_d,), _R, init=0.0)
        dyi = local_scratch((_nm_d,), _R, init=0.0)
        dzr = local_scratch((_nm_d,), _R, init=0.0)
        dzi = local_scratch((_nm_d,), _R, init=0.0)
        for e in range(p0, p1_):
            sb = src_box_ids[e]
            for j in range(src_start[sb], src_end[sb]):
                _eval_sh_point_3d(
                    p1, is_singular,
                    float(sx[j]) - bx, float(sy[j]) - by, float(sz[j]) - bz,
                    kr, ki, rscale, p_buf, rad_r, rad_i, cm, sm, bas_r, bas_i,
                )
                if has_chg != 0:
                    qr, qi = float(cr[j]), float(ci[j])
                    for n in range(p + 1):
                        base = n * n + n
                        for m in range(-n, n + 1):
                            pr, pi_ = bas_r[base - m], bas_i[base - m]
                            out_r[tloc, base + m] = (
                                float(out_r[tloc, base + m]) + (qr * pr - qi * pi_)
                            )
                            out_i[tloc, base + m] = (
                                float(out_i[tloc, base + m]) + (qr * pi_ + qi * pr)
                            )
                if has_dip != 0:
                    x0, x1 = float(pxr[j]), float(pxi[j])
                    y0, y1 = float(pyr[j]), float(pyi[j])
                    z0, z1 = float(pzr[j]), float(pzi[j])
                    for k in range(nmodes1):
                        pr, pi_ = bas_r[k], bas_i[k]
                        axr[k] += x0 * pr - x1 * pi_
                        axi[k] += x0 * pi_ + x1 * pr
                        ayr[k] += y0 * pr - y1 * pi_
                        ayi[k] += y0 * pi_ + y1 * pr
                        azr[k] += z0 * pr - z1 * pi_
                        azi[k] += z0 * pi_ + z1 * pr
        if has_dip != 0:
            acc_r = local_scratch((_nm_d,), _R, init=0.0)
            acc_i = local_scratch((_nm_d,), _R, init=0.0)
            _apply_modal_deriv_3d(
                p, is_singular, kr, ki, rscale, axr, axi,
                dxr, dxi, dyr, dyi, dzr, dzi,
            )
            _accum_flip_m_3d_sub(p, dxr, dxi, acc_r, acc_i)
            _apply_modal_deriv_3d(
                p, is_singular, kr, ki, rscale, ayr, ayi,
                dxr, dxi, dyr, dyi, dzr, dzi,
            )
            _accum_flip_m_3d_sub(p, dyr, dyi, acc_r, acc_i)
            _apply_modal_deriv_3d(
                p, is_singular, kr, ki, rscale, azr, azi,
                dxr, dxi, dyr, dyi, dzr, dzi,
            )
            _accum_flip_m_3d_sub(p, dzr, dzi, acc_r, acc_i)
            for k in Fin[_nm_d]:
                out_r[tloc, k] = float(out_r[tloc, k]) + acc_r[k]
                out_i[tloc, k] = float(out_i[tloc, k]) + acc_i[k]


@kernel(non_polyhedral=True)
def eval_sh_exp_to_tgt_3d_lir(
    tgt_leaf_ids: _Alfi, src_ptr: _Apti, src_box_ids: _Aedi, src_loc_ids: _Aedi,
    tgt_start: _Abxi, tgt_end: _Abxi, cx: _Abx, cy: _Abx, cz: _Abx,
    tx: _Atg, ty: _Atg, tz: _Atg, kr: _R, ki: _R,
    p: _I, p1: _I, p1_dim: _I, nmodes1: _I, rscale: _R, pg: _I, is_singular: _I,
    exp_r: _A_loc, exp_i: _A_loc, pot_r: _Atg, pot_i: _Atg,
    gx_r: _Agr, gx_i: _Agr, gy_r: _Agr, gy_i: _Agr, gz_r: _Agr, gz_i: _Agr,
):
    """Unified low-frequency 3D L2P (``is_singular=0``) and List-3 M2P (``1``)."""
    for ti in Fin[_n_leaf_sh]:
        tb = tgt_leaf_ids[ti]
        ts, te, p0, p1_ = tgt_start[tb], tgt_end[tb], src_ptr[ti], src_ptr[ti + 1]
        if ts >= te or p0 >= p1_:
            continue
        p_buf = local_scratch((p1_dim, p1_dim), _R, init=0.0)
        rad_r = local_scratch((p1_dim,), _R, init=0.0)
        rad_i = local_scratch((p1_dim,), _R, init=0.0)
        cm = local_scratch((p1_dim,), _R, init=0.0)
        sm = local_scratch((p1_dim,), _R, init=0.0)
        bas_r = local_scratch((nmodes1,), _R, init=0.0)
        bas_i = local_scratch((nmodes1,), _R, init=0.0)
        loc_r = local_scratch((_nm_d,), _R, init=0.0)
        loc_i = local_scratch((_nm_d,), _R, init=0.0)
        mxr = local_scratch((nmodes1,), _R, init=0.0)
        mxi = local_scratch((nmodes1,), _R, init=0.0)
        myr = local_scratch((nmodes1,), _R, init=0.0)
        myi = local_scratch((nmodes1,), _R, init=0.0)
        mzr = local_scratch((nmodes1,), _R, init=0.0)
        mzi = local_scratch((nmodes1,), _R, init=0.0)
        for e in range(p0, p1_):
            sb, sloc = src_box_ids[e], src_loc_ids[e]
            bx, by, bz = float(cx[sb]), float(cy[sb]), float(cz[sb])
            for k in Fin[_nm_d]:
                loc_r[k] = float(exp_r[sloc, k])
                loc_i[k] = float(exp_i[sloc, k])
            if pg == 2:
                _apply_modal_deriv_transpose_3d(
                    p, is_singular, kr, ki, rscale, loc_r, loc_i,
                    mxr, mxi, myr, myi, mzr, mzi,
                )
            for i in range(ts, te):
                _eval_sh_point_3d(
                    p1, is_singular,
                    float(tx[i]) - bx, float(ty[i]) - by, float(tz[i]) - bz,
                    kr, ki, rscale, p_buf, rad_r, rad_i, cm, sm, bas_r, bas_i,
                )
                pr, pi_ = 0.0, 0.0
                for k in Fin[_nm_d]:
                    pr += loc_r[k] * bas_r[k] - loc_i[k] * bas_i[k]
                    pi_ += loc_r[k] * bas_i[k] + loc_i[k] * bas_r[k]
                pot_r[i] = float(pot_r[i]) + pr
                pot_i[i] = float(pot_i[i]) + pi_
                if pg == 2:
                    xr, xi, yr, yi, zr, zi = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                    for k in range(nmodes1):
                        wr, wi = bas_r[k], bas_i[k]
                        xr += mxr[k] * wr - mxi[k] * wi
                        xi += mxr[k] * wi + mxi[k] * wr
                        yr += myr[k] * wr - myi[k] * wi
                        yi += myr[k] * wi + myi[k] * wr
                        zr += mzr[k] * wr - mzi[k] * wi
                        zi += mzr[k] * wi + mzi[k] * wr
                    gx_r[i] = float(gx_r[i]) + xr
                    gx_i[i] = float(gx_i[i]) + xi
                    gy_r[i] = float(gy_r[i]) + yr
                    gy_i[i] = float(gy_i[i]) + yi
                    gz_r[i] = float(gz_r[i]) + zr
                    gz_i[i] = float(gz_i[i]) + zi


_F64_SH = np.dtype(np.float64)


def build_low_sh_schedules(
    real_dtype: np.dtype = _F64_SH, *, openmp: bool = True
) -> dict[str, Schedule]:
    """Build checked Loopty schedules for unified low-frequency SH stages."""
    dt = np.dtype(real_dtype)
    s_s2e = Schedule(eval_sh_src_to_exp_3d_lir.specialize(T_sh=dt), target="c")
    s_e2t = Schedule(eval_sh_exp_to_tgt_3d_lir.specialize(T_sh=dt), target="c")
    if openmp:
        s_s2e = s_s2e.parallelize_disjoint(
            "ti",
            waive_reason="Distinct target boxes map to distinct tgt_loc_ids rows.",
        ).schedule_dynamic("ti", policy="dynamic", chunk=4)
        s_e2t = s_e2t.parallelize_disjoint(
            "ti",
            waive_reason=(
                "Distinct target leaves own pairwise-disjoint target ranges."
            ),
        ).schedule_dynamic("ti", policy="dynamic", chunk=4)
    return {"eval_sh_src_to_exp_3d_lir": s_s2e, "eval_sh_exp_to_tgt_3d_lir": s_e2t}
