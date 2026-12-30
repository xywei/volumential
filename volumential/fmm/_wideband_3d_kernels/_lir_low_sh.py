# SPDX-License-Identifier: MIT
"""Checked Loopty LIR low-frequency 3D spherical-harmonic kernels.

Migrates ``eval_p2m_low_3d_c``, ``eval_l2p_low_3d_c``, ``eval_list3_low_3d_c``,
and ``eval_list4_low_3d_c`` (plus shared Schmidt associated Legendre, scaled
spherical Bessel/Hankel, and singularity-free modal derivative helpers) onto
checked ``@kernel(non_polyhedral=True)`` Loopty LIR stages.
"""

from __future__ import annotations

import numpy as np
from loopty import Arr, Fin, Real, Schedule, dims, kernel, local_scratch
from loopty.math import ceil, cos, cosh, exp, sin, sinh, sqrt


(
    _p1_d,
    _nm_d,
    _nm1_d,
    _n_leaf_sh,
    _n_box_sh,
    _n_loc_sh,
    _n_src_sh,
    _n_tgt_sh,
    _n_cr_sh,
    _n_dip_sh,
    _n_grad_sh,
    _n_ptr_sh,
    _n_edge_sh,
) = dims(
    "p1_d nm_d nm1_d n_leaf_sh n_box_sh n_loc_sh n_src_sh n_tgt_sh "
    "n_cr_sh n_dip_sh n_grad_sh n_ptr_sh n_edge_sh"
)


# ---------------------------------------------------------------------------
# 1. Shared Low-Frequency Special-Function & Modal-Derivative Sub-@kernels
# ---------------------------------------------------------------------------


@kernel(non_polyhedral=True)
def _eval_schmidt_pnm_3d(
    p: np.int32,  # pyright: ignore
    u: Real,  # pyright: ignore
    p_buf: Arr[Fin[_p1_d], Fin[_p1_d], Real],  # pyright: ignore
):
    """Evaluate Schmidt semi-normalized associated Legendre tilde_P_n^m(u)."""
    s2 = 1.0 - u * u
    s = 0.0
    if s2 > 0.0:
        s = sqrt(s2)
    p_buf[0, 0] = 1.0
    for m in range(1, p + 1):
        fac = sqrt(float(2 * m - 1) / float(2 * m))
        p_buf[m, m] = fac * s * p_buf[m - 1, m - 1]
    for m in range(p):
        p_buf[m + 1, m] = sqrt(float(2 * m + 1)) * u * p_buf[m, m]
        for n in range(m + 2, p + 1):
            denom = sqrt(float(n * n - m * m))
            c1 = float(2 * n - 1) / denom
            c2 = sqrt(float((n - 1) * (n - 1) - m * m)) / denom
            p_buf[n, m] = c1 * u * p_buf[n - 1, m] - c2 * p_buf[n - 2, m]


@kernel(non_polyhedral=True)
def _eval_scaled_jn_hat_3d(
    p: np.int32,  # pyright: ignore
    zr: Real,  # pyright: ignore
    zi: Real,  # pyright: ignore
    jr: Arr[Fin[_p1_d], Real],  # pyright: ignore
    ji: Arr[Fin[_p1_d], Real],  # pyright: ignore
):
    """Evaluate scaled spherical Bessel j_hat_n(z) = (2n+1)!! j_n(z) / z^n."""
    zabs = sqrt(zr * zr + zi * zi)
    z2r = zr * zr - zi * zi
    z2i = 2.0 * zr * zi

    if zabs < 0.5:
        for n in range(p + 1):
            tr = 1.0
            ti = 0.0
            ar = 1.0
            ai = 0.0
            for r in range(1, 33):
                inv_d = -0.5 / float(r * (2 * n + 2 * r + 1))
                ntr = (tr * z2r - ti * z2i) * inv_d
                nti = (tr * z2i + ti * z2r) * inv_d
                tr = ntr
                ti = nti
                ar += tr
                ai += ti
                if abs(tr) + abs(ti) < 1.0e-16 * (abs(ar) + abs(ai)):
                    break
            jr[n] = ar
            ji[n] = ai
    else:
        m_top = max(p + 25, int(ceil(zabs)) + 30)

        rr = 1.0
        ri = 0.0
        for step_i in range(m_top + 1):
            n = m_top - step_i
            sc = 1.0 / float((2 * n + 3) * (2 * n + 5))
            prod_r = (z2r * rr - z2i * ri) * sc
            prod_i = (z2r * ri + z2i * rr) * sc
            dr = 1.0 - prod_r
            di = -prod_i
            inv_d2 = 1.0 / (dr * dr + di * di)
            rr = dr * inv_d2
            ri = -di * inv_d2
            if n < p:
                jr[n + 1] = rr
                ji[n + 1] = ri

        sin_zr = sin(zr)
        cos_zr = cos(zr)
        num_r = sin_zr
        num_i = 0.0
        if zi != 0.0:
            num_r = sin_zr * cosh(zi)
            num_i = cos_zr * sinh(zi)
        inv_z2 = 1.0 / (zr * zr + zi * zi)
        jr[0] = (num_r * zr + num_i * zi) * inv_z2
        ji[0] = (num_i * zr - num_r * zi) * inv_z2

        for n in range(p):
            cr_ = jr[n]
            ci_ = ji[n]
            r_r = jr[n + 1]
            r_i = ji[n + 1]
            jr[n + 1] = cr_ * r_r - ci_ * r_i
            ji[n + 1] = cr_ * r_i + ci_ * r_r


@kernel(non_polyhedral=True)
def _eval_scaled_hn_3d(
    p: np.int32,  # pyright: ignore
    r: Real,  # pyright: ignore
    kr: Real,  # pyright: ignore
    ki: Real,  # pyright: ignore
    s: Real,  # pyright: ignore
    hr: Arr[Fin[_p1_d], Real],  # pyright: ignore
    hi: Arr[Fin[_p1_d], Real],  # pyright: ignore
):
    """Evaluate scaled spherical Hankel H_n(kr; s)."""
    inv_r = 1.0 / r
    ang = kr * r
    sr_ = sin(ang)
    cr_ = cos(ang)
    damp = inv_r
    if ki != 0.0:
        damp = exp(-ki * r) * inv_r
    hr[0] = damp * cr_
    hi[0] = damp * sr_
    if p > 0:
        sr_rat = s * inv_r
        f1r = sr_rat * (1.0 + ki * r)
        f1i = sr_rat * (-kr * r)
        hr[1] = f1r * hr[0] - f1i * hi[0]
        hi[1] = f1r * hi[0] + f1i * hr[0]
        ks2r = (kr * kr - ki * ki) * s * s
        ks2i = (2.0 * kr * ki) * s * s
        for n in range(2, p + 1):
            sc = 1.0 / float((2 * n - 1) * (2 * n - 3))
            tr = (ks2r * hr[n - 2] - ks2i * hi[n - 2]) * sc
            ti = (ks2r * hi[n - 2] + ks2i * hr[n - 2]) * sc
            hr[n] = sr_rat * hr[n - 1] - tr
            hi[n] = sr_rat * hi[n - 1] - ti


@kernel(non_polyhedral=True)
def _eval_psi_tilde_point_3d(
    p: np.int32,  # pyright: ignore
    dx: Real,  # pyright: ignore
    dy: Real,  # pyright: ignore
    dz: Real,  # pyright: ignore
    kr: Real,  # pyright: ignore
    ki: Real,  # pyright: ignore
    s: Real,  # pyright: ignore
    p_buf: Arr[Fin[_p1_d], Fin[_p1_d], Real],  # pyright: ignore
    jr_buf: Arr[Fin[_p1_d], Real],  # pyright: ignore
    ji_buf: Arr[Fin[_p1_d], Real],  # pyright: ignore
    cm_buf: Arr[Fin[_p1_d], Real],  # pyright: ignore
    sm_buf: Arr[Fin[_p1_d], Real],  # pyright: ignore
    out_r: Arr[Fin[_nm1_d], Real],  # pyright: ignore
    out_i: Arr[Fin[_nm1_d], Real],  # pyright: ignore
):
    """Evaluate regular scaled spherical-harmonic basis Psi_tilde_n^m."""
    r = sqrt(dx * dx + dy * dy + dz * dz)
    u = 1.0
    if r > 0.0:
        u = dz / r
    rho = sqrt(dx * dx + dy * dy)
    cphi = 1.0
    sphi = 0.0
    if rho > 0.0:
        cphi = dx / rho
        sphi = dy / rho

    cm_buf[0] = 1.0
    sm_buf[0] = 0.0
    for m in range(1, p + 1):
        cm_buf[m] = cm_buf[m - 1] * cphi - sm_buf[m - 1] * sphi
        sm_buf[m] = sm_buf[m - 1] * cphi + cm_buf[m - 1] * sphi

    _eval_schmidt_pnm_3d(p, u, p_buf)
    _eval_scaled_jn_hat_3d(p, kr * r, ki * r, jr_buf, ji_buf)

    inv_s = 1.0 / s
    rp = 1.0
    for n in range(p + 1):
        fr = rp * jr_buf[n]
        fi = rp * ji_buf[n]
        base = n * n + n
        p0 = p_buf[n, 0]
        out_r[base] = fr * p0
        out_i[base] = fi * p0
        for m in range(1, n + 1):
            pm = p_buf[n, m]
            ar = fr * pm
            ai = fi * pm
            cm = cm_buf[m]
            sm = sm_buf[m]
            out_r[base + m] = ar * cm - ai * sm
            out_i[base + m] = ar * sm + ai * cm
            out_r[base - m] = ar * cm + ai * sm
            out_i[base - m] = ai * cm - ar * sm
        rp *= r * inv_s


@kernel(non_polyhedral=True)
def _eval_phi_tilde_point_3d(
    p: np.int32,  # pyright: ignore
    dx: Real,  # pyright: ignore
    dy: Real,  # pyright: ignore
    dz: Real,  # pyright: ignore
    kr: Real,  # pyright: ignore
    ki: Real,  # pyright: ignore
    s: Real,  # pyright: ignore
    p_buf: Arr[Fin[_p1_d], Fin[_p1_d], Real],  # pyright: ignore
    hr_buf: Arr[Fin[_p1_d], Real],  # pyright: ignore
    hi_buf: Arr[Fin[_p1_d], Real],  # pyright: ignore
    cm_buf: Arr[Fin[_p1_d], Real],  # pyright: ignore
    sm_buf: Arr[Fin[_p1_d], Real],  # pyright: ignore
    out_r: Arr[Fin[_nm1_d], Real],  # pyright: ignore
    out_i: Arr[Fin[_nm1_d], Real],  # pyright: ignore
):
    """Evaluate singular scaled spherical-harmonic basis Phi_tilde_n^m."""
    r = sqrt(dx * dx + dy * dy + dz * dz)
    u = dz / r
    rho = sqrt(dx * dx + dy * dy)
    cphi = 1.0
    sphi = 0.0
    if rho > 0.0:
        cphi = dx / rho
        sphi = dy / rho

    cm_buf[0] = 1.0
    sm_buf[0] = 0.0
    for m in range(1, p + 1):
        cm_buf[m] = cm_buf[m - 1] * cphi - sm_buf[m - 1] * sphi
        sm_buf[m] = sm_buf[m - 1] * cphi + cm_buf[m - 1] * sphi

    _eval_schmidt_pnm_3d(p, u, p_buf)
    _eval_scaled_hn_3d(p, r, kr, ki, s, hr_buf, hi_buf)

    for n in range(p + 1):
        fr = hr_buf[n]
        fi = hi_buf[n]
        base = n * n + n
        p0 = p_buf[n, 0]
        out_r[base] = fr * p0
        out_i[base] = fi * p0
        for m in range(1, n + 1):
            pm = p_buf[n, m]
            ar = fr * pm
            ai = fi * pm
            cm = cm_buf[m]
            sm = sm_buf[m]
            out_r[base + m] = ar * cm - ai * sm
            out_i[base + m] = ar * sm + ai * cm
            out_r[base - m] = ar * cm + ai * sm
            out_i[base - m] = ai * cm - ar * sm


@kernel(non_polyhedral=True)
def _apply_modal_deriv_3d(
    p: np.int32,  # pyright: ignore
    kind: np.int32,  # pyright: ignore
    kr: Real,  # pyright: ignore
    ki: Real,  # pyright: ignore
    s: Real,  # pyright: ignore
    ar: Arr[Fin[_nm1_d], Real],  # pyright: ignore
    ai: Arr[Fin[_nm1_d], Real],  # pyright: ignore
    dxr: Arr[Fin[_nm_d], Real],  # pyright: ignore
    dxi: Arr[Fin[_nm_d], Real],  # pyright: ignore
    dyr: Arr[Fin[_nm_d], Real],  # pyright: ignore
    dyi: Arr[Fin[_nm_d], Real],  # pyright: ignore
    dzr: Arr[Fin[_nm_d], Real],  # pyright: ignore
    dzi: Arr[Fin[_nm_d], Real],  # pyright: ignore
):
    """Apply exact singularity-free modal derivative to Psi/Phi modes."""
    inv_s = 1.0 / s
    ks2r = (kr * kr - ki * ki) * s * s
    ks2i = (2.0 * kr * ki) * s * s

    for n in range(p + 1):
        cdn_r = 0.0
        cdn_i = 0.0
        cup_r = 0.0
        cup_i = 0.0
        if kind == 0:
            cdn_r = inv_s
            sc = inv_s / float((2 * n + 1) * (2 * n + 3))
            cup_r = ks2r * sc
            cup_i = ks2i * sc
        else:
            if n >= 1:
                sc = inv_s / float((2 * n - 1) * (2 * n + 1))
                cdn_r = ks2r * sc
                cdn_i = ks2i * sc
            cup_r = inv_s

        for m in range(-n, n + 1):
            idx = n * n + n + m
            am = m
            if am < 0:
                am = -am

            zr = 0.0
            zi = 0.0
            if n >= 1 and am <= n - 1:
                w = sqrt(float(n * n - m * m))
                id_dn = (n - 1) * (n - 1) + (n - 1) + m
                zr += w * (cdn_r * ar[id_dn] - cdn_i * ai[id_dn])
                zi += w * (cdn_r * ai[id_dn] + cdn_i * ar[id_dn])
            w_up = sqrt(float((n + 1) * (n + 1) - m * m))
            id_up = (n + 1) * (n + 1) + (n + 1) + m
            zr -= w_up * (cup_r * ar[id_up] - cup_i * ai[id_up])
            zi -= w_up * (cup_r * ai[id_up] + cup_i * ar[id_up])
            dzr[idx] = zr
            dzi[idx] = zi

            a_dn = 0.0
            a_up = 0.0
            if m >= 0:
                v = (n - m - 1) * (n - m)
                if v > 0:
                    a_dn = -sqrt(float(v))
                a_up = sqrt(float((n + m + 1) * (n + m + 2)))
            else:
                mm = -m
                a_dn = sqrt(float((n + mm - 1) * (n + mm)))
                a_up = -sqrt(float((n - mm + 1) * (n - mm + 2)))
            amp = m + 1
            if amp < 0:
                amp = -amp
            dpr = 0.0
            dpi = 0.0
            if n >= 1 and amp <= n - 1 and a_dn != 0.0:
                id_dn = (n - 1) * (n - 1) + (n - 1) + (m + 1)
                dpr += a_dn * (cdn_r * ar[id_dn] - cdn_i * ai[id_dn])
                dpi += a_dn * (cdn_r * ai[id_dn] + cdn_i * ar[id_dn])
            id_up = (n + 1) * (n + 1) + (n + 1) + (m + 1)
            dpr -= a_up * (cup_r * ar[id_up] - cup_i * ai[id_up])
            dpi -= a_up * (cup_r * ai[id_up] + cup_i * ar[id_up])

            b_dn = 0.0
            b_up = 0.0
            if m <= 0:
                mm = -m
                v = (n - mm - 1) * (n - mm)
                if v > 0:
                    b_dn = -sqrt(float(v))
                b_up = sqrt(float((n + mm + 1) * (n + mm + 2)))
            else:
                b_dn = sqrt(float((n + m - 1) * (n + m)))
                b_up = -sqrt(float((n - m + 1) * (n - m + 2)))
            amm = m - 1
            if amm < 0:
                amm = -amm
            dmr = 0.0
            dmi = 0.0
            if n >= 1 and amm <= n - 1 and b_dn != 0.0:
                id_dn = (n - 1) * (n - 1) + (n - 1) + (m - 1)
                dmr += b_dn * (cdn_r * ar[id_dn] - cdn_i * ai[id_dn])
                dmi += b_dn * (cdn_r * ai[id_dn] + cdn_i * ar[id_dn])
            id_up = (n + 1) * (n + 1) + (n + 1) + (m - 1)
            dmr -= b_up * (cup_r * ar[id_up] - cup_i * ai[id_up])
            dmi -= b_up * (cup_r * ai[id_up] + cup_i * ar[id_up])

            dxr[idx] = 0.5 * (dpr + dmr)
            dxi[idx] = 0.5 * (dpi + dmi)
            dyr[idx] = 0.5 * (dpi - dmi)
            dyi[idx] = -0.5 * (dpr - dmr)


@kernel(non_polyhedral=True)
def _apply_modal_deriv_transpose_3d(
    p: np.int32,  # pyright: ignore
    kind: np.int32,  # pyright: ignore
    kr: Real,  # pyright: ignore
    ki: Real,  # pyright: ignore
    s: Real,  # pyright: ignore
    cr: Arr[Fin[_nm_d], Real],  # pyright: ignore
    ci: Arr[Fin[_nm_d], Real],  # pyright: ignore
    cxr: Arr[Fin[_nm1_d], Real],  # pyright: ignore
    cxi: Arr[Fin[_nm1_d], Real],  # pyright: ignore
    cyr: Arr[Fin[_nm1_d], Real],  # pyright: ignore
    cyi: Arr[Fin[_nm1_d], Real],  # pyright: ignore
    czr: Arr[Fin[_nm1_d], Real],  # pyright: ignore
    czi: Arr[Fin[_nm1_d], Real],  # pyright: ignore
):
    """Apply unconjugated adjoint of modal derivative to coefficients C(n, m)."""
    nmodes1 = (p + 2) * (p + 2)
    for k in range(nmodes1):
        cxr[k] = 0.0
        cxi[k] = 0.0
        cyr[k] = 0.0
        cyi[k] = 0.0
        czr[k] = 0.0
        czi[k] = 0.0

    inv_s = 1.0 / s
    ks2r = (kr * kr - ki * ki) * s * s
    ks2i = (2.0 * kr * ki) * s * s

    for n in range(p + 1):
        cdn_r = 0.0
        cdn_i = 0.0
        cup_r = 0.0
        cup_i = 0.0
        if kind == 0:
            cdn_r = inv_s
            sc = inv_s / float((2 * n + 1) * (2 * n + 3))
            cup_r = ks2r * sc
            cup_i = ks2i * sc
        else:
            if n >= 1:
                sc = inv_s / float((2 * n - 1) * (2 * n + 1))
                cdn_r = ks2r * sc
                cdn_i = ks2i * sc
            cup_r = inv_s

        for m in range(-n, n + 1):
            idx = n * n + n + m
            vr = cr[idx]
            vi = ci[idx]
            if vr == 0.0 and vi == 0.0:
                continue

            dn_r = cdn_r * vr - cdn_i * vi
            dn_i = cdn_r * vi + cdn_i * vr
            up_r = cup_r * vr - cup_i * vi
            up_i = cup_r * vi + cup_i * vr

            am = m
            if am < 0:
                am = -am
            if n >= 1 and am <= n - 1:
                w = sqrt(float(n * n - m * m))
                id_z = (n - 1) * (n - 1) + (n - 1) + m
                czr[id_z] += w * dn_r
                czi[id_z] += w * dn_i
            w_up = sqrt(float((n + 1) * (n + 1) - m * m))
            id_zu = (n + 1) * (n + 1) + (n + 1) + m
            czr[id_zu] -= w_up * up_r
            czi[id_zu] -= w_up * up_i

            a_dn = 0.0
            a_up = 0.0
            if m >= 0:
                v = (n - m - 1) * (n - m)
                if v > 0:
                    a_dn = -sqrt(float(v))
                a_up = sqrt(float((n + m + 1) * (n + m + 2)))
            else:
                mm = -m
                a_dn = sqrt(float((n + mm - 1) * (n + mm)))
                a_up = -sqrt(float((n - mm + 1) * (n - mm + 2)))
            amp = m + 1
            if amp < 0:
                amp = -amp
            if n >= 1 and amp <= n - 1 and a_dn != 0.0:
                id_p = (n - 1) * (n - 1) + (n - 1) + (m + 1)
                tr = 0.5 * a_dn * dn_r
                ti = 0.5 * a_dn * dn_i
                cxr[id_p] += tr
                cxi[id_p] += ti
                cyr[id_p] += ti
                cyi[id_p] -= tr
            id_pu = (n + 1) * (n + 1) + (n + 1) + (m + 1)
            tr_pu = -0.5 * a_up * up_r
            ti_pu = -0.5 * a_up * up_i
            cxr[id_pu] += tr_pu
            cxi[id_pu] += ti_pu
            cyr[id_pu] += ti_pu
            cyi[id_pu] -= tr_pu

            b_dn = 0.0
            b_up = 0.0
            if m <= 0:
                mm = -m
                v = (n - mm - 1) * (n - mm)
                if v > 0:
                    b_dn = -sqrt(float(v))
                b_up = sqrt(float((n + mm + 1) * (n + mm + 2)))
            else:
                b_dn = sqrt(float((n + m - 1) * (n + m)))
                b_up = -sqrt(float((n - m + 1) * (n - m + 2)))
            amm = m - 1
            if amm < 0:
                amm = -amm
            if n >= 1 and amm <= n - 1 and b_dn != 0.0:
                id_m = (n - 1) * (n - 1) + (n - 1) + (m - 1)
                tr = 0.5 * b_dn * dn_r
                ti = 0.5 * b_dn * dn_i
                cxr[id_m] += tr
                cxi[id_m] += ti
                cyr[id_m] -= ti
                cyi[id_m] += tr
            id_mu = (n + 1) * (n + 1) + (n + 1) + (m - 1)
            tr_mu = -0.5 * b_up * up_r
            ti_mu = -0.5 * b_up * up_i
            cxr[id_mu] += tr_mu
            cxi[id_mu] += ti_mu
            cyr[id_mu] -= ti_mu
            cyi[id_mu] += tr_mu


# ---------------------------------------------------------------------------
# 2. Low-Frequency P2M, L2P, List-3 (M2P), and List-4 (P2L) Stages
# ---------------------------------------------------------------------------


@kernel(non_polyhedral=True)
def eval_p2m_low_3d_lir(
    leaf_box_ids: Arr[Fin[_n_leaf_sh], np.int32],  # pyright: ignore
    leaf_loc_ids: Arr[Fin[_n_leaf_sh], np.int32],  # pyright: ignore
    src_start: Arr[Fin[_n_box_sh], np.int32],  # pyright: ignore
    src_end: Arr[Fin[_n_box_sh], np.int32],  # pyright: ignore
    cx: Arr[Fin[_n_box_sh], Real],  # pyright: ignore
    cy: Arr[Fin[_n_box_sh], Real],  # pyright: ignore
    cz: Arr[Fin[_n_box_sh], Real],  # pyright: ignore
    sx: Arr[Fin[_n_src_sh], Real],  # pyright: ignore
    sy: Arr[Fin[_n_src_sh], Real],  # pyright: ignore
    sz: Arr[Fin[_n_src_sh], Real],  # pyright: ignore
    has_chg: np.int32,  # pyright: ignore
    cr: Arr[Fin[_n_cr_sh], Real],  # pyright: ignore
    ci: Arr[Fin[_n_cr_sh], Real],  # pyright: ignore
    has_dip: np.int32,  # pyright: ignore
    pxr: Arr[Fin[_n_dip_sh], Real],  # pyright: ignore
    pxi: Arr[Fin[_n_dip_sh], Real],  # pyright: ignore
    pyr: Arr[Fin[_n_dip_sh], Real],  # pyright: ignore
    pyi: Arr[Fin[_n_dip_sh], Real],  # pyright: ignore
    pzr: Arr[Fin[_n_dip_sh], Real],  # pyright: ignore
    pzi: Arr[Fin[_n_dip_sh], Real],  # pyright: ignore
    kr: Real,  # pyright: ignore
    ki: Real,  # pyright: ignore
    p: np.int32,  # pyright: ignore
    p1: np.int32,  # pyright: ignore
    p1_dim: np.int32,  # pyright: ignore
    nmodes1: np.int32,  # pyright: ignore
    rscale: Real,  # pyright: ignore
    m_r: Arr[Fin[_n_loc_sh], Fin[_nm_d], Real],  # pyright: ignore
    m_i: Arr[Fin[_n_loc_sh], Fin[_nm_d], Real],  # pyright: ignore
):
    """Low-frequency 3D leaf P2M (charges + dipoles) into scaled SH moments."""
    for li in Fin[_n_leaf_sh]:
        b = leaf_box_ids[li]
        ss = src_start[b]
        se = src_end[b]
        if ss >= se:
            continue
        loc = leaf_loc_ids[li]
        bx = cx[b]
        by = cy[b]
        bz = cz[b]

        p_buf = local_scratch((p1_dim, p1_dim), Real, init=0.0)
        jr = local_scratch((p1_dim,), Real, init=0.0)
        ji = local_scratch((p1_dim,), Real, init=0.0)
        cm = local_scratch((p1_dim,), Real, init=0.0)
        sm = local_scratch((p1_dim,), Real, init=0.0)
        psi_r = local_scratch((nmodes1,), Real, init=0.0)
        psi_i = local_scratch((nmodes1,), Real, init=0.0)
        axr = local_scratch((nmodes1,), Real, init=0.0)
        axi = local_scratch((nmodes1,), Real, init=0.0)
        ayr = local_scratch((nmodes1,), Real, init=0.0)
        ayi = local_scratch((nmodes1,), Real, init=0.0)
        azr = local_scratch((nmodes1,), Real, init=0.0)
        azi = local_scratch((nmodes1,), Real, init=0.0)
        dxr = local_scratch((_nm_d,), Real, init=0.0)
        dxi = local_scratch((_nm_d,), Real, init=0.0)
        dyr = local_scratch((_nm_d,), Real, init=0.0)
        dyi = local_scratch((_nm_d,), Real, init=0.0)
        dzr = local_scratch((_nm_d,), Real, init=0.0)
        dzi = local_scratch((_nm_d,), Real, init=0.0)

        for j in range(ss, se):
            _eval_psi_tilde_point_3d(
                p1,
                sx[j] - bx,
                sy[j] - by,
                sz[j] - bz,
                kr,
                ki,
                rscale,
                p_buf,
                jr,
                ji,
                cm,
                sm,
                psi_r,
                psi_i,
            )
            if has_chg != 0:
                qr = cr[j]
                qi = ci[j]
                for n in range(p + 1):
                    base = n * n + n
                    for m in range(-n, n + 1):
                        pr = psi_r[base - m]
                        pi_ = psi_i[base - m]
                        m_r[loc, base + m] += qr * pr - qi * pi_
                        m_i[loc, base + m] += qr * pi_ + qi * pr
            if has_dip != 0:
                x0 = pxr[j]
                x1 = pxi[j]
                y0 = pyr[j]
                y1 = pyi[j]
                z0 = pzr[j]
                z1 = pzi[j]
                for k in range(nmodes1):
                    pr = psi_r[k]
                    pi_ = psi_i[k]
                    axr[k] += x0 * pr - x1 * pi_
                    axi[k] += x0 * pi_ + x1 * pr
                    ayr[k] += y0 * pr - y1 * pi_
                    ayi[k] += y0 * pi_ + y1 * pr
                    azr[k] += z0 * pr - z1 * pi_
                    azi[k] += z0 * pi_ + z1 * pr

        if has_dip != 0:
            _apply_modal_deriv_3d(
                p, 0, kr, ki, rscale, axr, axi, dxr, dxi, dyr, dyi, dzr, dzi
            )
            for n in range(p + 1):
                base = n * n + n
                for m in range(-n, n + 1):
                    m_r[loc, base + m] += dxr[base - m]
                    m_i[loc, base + m] += dxi[base - m]
            _apply_modal_deriv_3d(
                p, 0, kr, ki, rscale, ayr, ayi, dxr, dxi, dyr, dyi, dzr, dzi
            )
            for n in range(p + 1):
                base = n * n + n
                for m in range(-n, n + 1):
                    m_r[loc, base + m] += dyr[base - m]
                    m_i[loc, base + m] += dyi[base - m]
            _apply_modal_deriv_3d(
                p, 0, kr, ki, rscale, azr, azi, dxr, dxi, dyr, dyi, dzr, dzi
            )
            for n in range(p + 1):
                base = n * n + n
                for m in range(-n, n + 1):
                    m_r[loc, base + m] += dzr[base - m]
                    m_i[loc, base + m] += dzi[base - m]


@kernel(non_polyhedral=True)
def eval_l2p_low_3d_lir(
    leaf_box_ids: Arr[Fin[_n_leaf_sh], np.int32],  # pyright: ignore
    leaf_loc_ids: Arr[Fin[_n_leaf_sh], np.int32],  # pyright: ignore
    tgt_start: Arr[Fin[_n_box_sh], np.int32],  # pyright: ignore
    tgt_end: Arr[Fin[_n_box_sh], np.int32],  # pyright: ignore
    cx: Arr[Fin[_n_box_sh], Real],  # pyright: ignore
    cy: Arr[Fin[_n_box_sh], Real],  # pyright: ignore
    cz: Arr[Fin[_n_box_sh], Real],  # pyright: ignore
    tx: Arr[Fin[_n_tgt_sh], Real],  # pyright: ignore
    ty: Arr[Fin[_n_tgt_sh], Real],  # pyright: ignore
    tz: Arr[Fin[_n_tgt_sh], Real],  # pyright: ignore
    kr: Real,  # pyright: ignore
    ki: Real,  # pyright: ignore
    p: np.int32,  # pyright: ignore
    p1: np.int32,  # pyright: ignore
    p1_dim: np.int32,  # pyright: ignore
    nmodes1: np.int32,  # pyright: ignore
    rscale: Real,  # pyright: ignore
    pg: np.int32,  # pyright: ignore
    l_r: Arr[Fin[_n_loc_sh], Fin[_nm_d], Real],  # pyright: ignore
    l_i: Arr[Fin[_n_loc_sh], Fin[_nm_d], Real],  # pyright: ignore
    pot_r: Arr[Fin[_n_tgt_sh], Real],  # pyright: ignore
    pot_i: Arr[Fin[_n_tgt_sh], Real],  # pyright: ignore
    gx_r: Arr[Fin[_n_grad_sh], Real],  # pyright: ignore
    gx_i: Arr[Fin[_n_grad_sh], Real],  # pyright: ignore
    gy_r: Arr[Fin[_n_grad_sh], Real],  # pyright: ignore
    gy_i: Arr[Fin[_n_grad_sh], Real],  # pyright: ignore
    gz_r: Arr[Fin[_n_grad_sh], Real],  # pyright: ignore
    gz_i: Arr[Fin[_n_grad_sh], Real],  # pyright: ignore
):
    """Low-frequency 3D leaf L2P (potential + optional gradient)."""
    for li in Fin[_n_leaf_sh]:
        b = leaf_box_ids[li]
        ts = tgt_start[b]
        te = tgt_end[b]
        if ts >= te:
            continue
        loc = leaf_loc_ids[li]
        bx = cx[b]
        by = cy[b]
        bz = cz[b]

        p_buf = local_scratch((p1_dim, p1_dim), Real, init=0.0)
        jr = local_scratch((p1_dim,), Real, init=0.0)
        ji = local_scratch((p1_dim,), Real, init=0.0)
        cm = local_scratch((p1_dim,), Real, init=0.0)
        sm = local_scratch((p1_dim,), Real, init=0.0)
        psi_r = local_scratch((nmodes1,), Real, init=0.0)
        psi_i = local_scratch((nmodes1,), Real, init=0.0)
        loc_r = local_scratch((_nm_d,), Real, init=0.0)
        loc_i = local_scratch((_nm_d,), Real, init=0.0)
        lxr = local_scratch((nmodes1,), Real, init=0.0)
        lxi = local_scratch((nmodes1,), Real, init=0.0)
        lyr = local_scratch((nmodes1,), Real, init=0.0)
        lyi = local_scratch((nmodes1,), Real, init=0.0)
        lzr = local_scratch((nmodes1,), Real, init=0.0)
        lzi = local_scratch((nmodes1,), Real, init=0.0)

        for k in Fin[_nm_d]:
            loc_r[k] = l_r[loc, k]
            loc_i[k] = l_i[loc, k]

        if pg == 2:
            _apply_modal_deriv_transpose_3d(
                p,
                0,
                kr,
                ki,
                rscale,
                loc_r,
                loc_i,
                lxr,
                lxi,
                lyr,
                lyi,
                lzr,
                lzi,
            )

        for i in range(ts, te):
            _eval_psi_tilde_point_3d(
                p1,
                tx[i] - bx,
                ty[i] - by,
                tz[i] - bz,
                kr,
                ki,
                rscale,
                p_buf,
                jr,
                ji,
                cm,
                sm,
                psi_r,
                psi_i,
            )
            pr = 0.0
            pi_ = 0.0
            for k in Fin[_nm_d]:
                pr += loc_r[k] * psi_r[k] - loc_i[k] * psi_i[k]
                pi_ += loc_r[k] * psi_i[k] + loc_i[k] * psi_r[k]
            pot_r[i] += pr
            pot_i[i] += pi_

            if pg == 2:
                xr = 0.0
                xi = 0.0
                yr = 0.0
                yi = 0.0
                zr = 0.0
                zi = 0.0
                for k in range(nmodes1):
                    wr = psi_r[k]
                    wi = psi_i[k]
                    xr += lxr[k] * wr - lxi[k] * wi
                    xi += lxr[k] * wi + lxi[k] * wr
                    yr += lyr[k] * wr - lyi[k] * wi
                    yi += lyr[k] * wi + lyi[k] * wr
                    zr += lzr[k] * wr - lzi[k] * wi
                    zi += lzr[k] * wi + lzi[k] * wr
                gx_r[i] += xr
                gx_i[i] += xi
                gy_r[i] += yr
                gy_i[i] += yi
                gz_r[i] += zr
                gz_i[i] += zi


@kernel(non_polyhedral=True)
def eval_list3_low_3d_lir(
    tgt_leaf_ids: Arr[Fin[_n_leaf_sh], np.int32],  # pyright: ignore
    l3_ptr: Arr[Fin[_n_ptr_sh], np.int32],  # pyright: ignore
    l3_src_box_ids: Arr[Fin[_n_edge_sh], np.int32],  # pyright: ignore
    l3_src_loc_ids: Arr[Fin[_n_edge_sh], np.int32],  # pyright: ignore
    tgt_start: Arr[Fin[_n_box_sh], np.int32],  # pyright: ignore
    tgt_end: Arr[Fin[_n_box_sh], np.int32],  # pyright: ignore
    cx: Arr[Fin[_n_box_sh], Real],  # pyright: ignore
    cy: Arr[Fin[_n_box_sh], Real],  # pyright: ignore
    cz: Arr[Fin[_n_box_sh], Real],  # pyright: ignore
    tx: Arr[Fin[_n_tgt_sh], Real],  # pyright: ignore
    ty: Arr[Fin[_n_tgt_sh], Real],  # pyright: ignore
    tz: Arr[Fin[_n_tgt_sh], Real],  # pyright: ignore
    kr: Real,  # pyright: ignore
    ki: Real,  # pyright: ignore
    p: np.int32,  # pyright: ignore
    p1: np.int32,  # pyright: ignore
    p1_dim: np.int32,  # pyright: ignore
    nmodes1: np.int32,  # pyright: ignore
    rscale: Real,  # pyright: ignore
    pg: np.int32,  # pyright: ignore
    m_r: Arr[Fin[_n_loc_sh], Fin[_nm_d], Real],  # pyright: ignore
    m_i: Arr[Fin[_n_loc_sh], Fin[_nm_d], Real],  # pyright: ignore
    pot_r: Arr[Fin[_n_tgt_sh], Real],  # pyright: ignore
    pot_i: Arr[Fin[_n_tgt_sh], Real],  # pyright: ignore
    gx_r: Arr[Fin[_n_grad_sh], Real],  # pyright: ignore
    gx_i: Arr[Fin[_n_grad_sh], Real],  # pyright: ignore
    gy_r: Arr[Fin[_n_grad_sh], Real],  # pyright: ignore
    gy_i: Arr[Fin[_n_grad_sh], Real],  # pyright: ignore
    gz_r: Arr[Fin[_n_grad_sh], Real],  # pyright: ignore
    gz_i: Arr[Fin[_n_grad_sh], Real],  # pyright: ignore
):
    """Low-frequency List-3 M2P from level source boxes to target leaves."""
    for ti in Fin[_n_leaf_sh]:
        tb = tgt_leaf_ids[ti]
        ts = tgt_start[tb]
        te = tgt_end[tb]
        p0 = l3_ptr[ti]
        p1_ = l3_ptr[ti + 1]
        if ts >= te or p0 >= p1_:
            continue

        p_buf = local_scratch((p1_dim, p1_dim), Real, init=0.0)
        hr = local_scratch((p1_dim,), Real, init=0.0)
        hi = local_scratch((p1_dim,), Real, init=0.0)
        cm = local_scratch((p1_dim,), Real, init=0.0)
        sm = local_scratch((p1_dim,), Real, init=0.0)
        phi_r = local_scratch((nmodes1,), Real, init=0.0)
        phi_i = local_scratch((nmodes1,), Real, init=0.0)
        loc_r = local_scratch((_nm_d,), Real, init=0.0)
        loc_i = local_scratch((_nm_d,), Real, init=0.0)
        mxr = local_scratch((nmodes1,), Real, init=0.0)
        mxi = local_scratch((nmodes1,), Real, init=0.0)
        myr = local_scratch((nmodes1,), Real, init=0.0)
        myi = local_scratch((nmodes1,), Real, init=0.0)
        mzr = local_scratch((nmodes1,), Real, init=0.0)
        mzi = local_scratch((nmodes1,), Real, init=0.0)

        for e in range(p0, p1_):
            sb = l3_src_box_ids[e]
            sloc = l3_src_loc_ids[e]
            bx = cx[sb]
            by = cy[sb]
            bz = cz[sb]

            for k in Fin[_nm_d]:
                loc_r[k] = m_r[sloc, k]
                loc_i[k] = m_i[sloc, k]

            if pg == 2:
                _apply_modal_deriv_transpose_3d(
                    p,
                    1,
                    kr,
                    ki,
                    rscale,
                    loc_r,
                    loc_i,
                    mxr,
                    mxi,
                    myr,
                    myi,
                    mzr,
                    mzi,
                )

            for i in range(ts, te):
                _eval_phi_tilde_point_3d(
                    p1,
                    tx[i] - bx,
                    ty[i] - by,
                    tz[i] - bz,
                    kr,
                    ki,
                    rscale,
                    p_buf,
                    hr,
                    hi,
                    cm,
                    sm,
                    phi_r,
                    phi_i,
                )
                pr = 0.0
                pi_ = 0.0
                for k in Fin[_nm_d]:
                    pr += loc_r[k] * phi_r[k] - loc_i[k] * phi_i[k]
                    pi_ += loc_r[k] * phi_i[k] + loc_i[k] * phi_r[k]
                pot_r[i] += pr
                pot_i[i] += pi_

                if pg == 2:
                    xr = 0.0
                    xi = 0.0
                    yr = 0.0
                    yi = 0.0
                    zr = 0.0
                    zi = 0.0
                    for k in range(nmodes1):
                        wr = phi_r[k]
                        wi = phi_i[k]
                        xr += mxr[k] * wr - mxi[k] * wi
                        xi += mxr[k] * wi + mxi[k] * wr
                        yr += myr[k] * wr - myi[k] * wi
                        yi += myr[k] * wi + myi[k] * wr
                        zr += mzr[k] * wr - mzi[k] * wi
                        zi += mzr[k] * wi + mzi[k] * wr
                    gx_r[i] += xr
                    gx_i[i] += xi
                    gy_r[i] += yr
                    gy_i[i] += yi
                    gz_r[i] += zr
                    gz_i[i] += zi


@kernel(non_polyhedral=True)
def eval_list4_low_3d_lir(
    tgt_box_ids: Arr[Fin[_n_leaf_sh], np.int32],  # pyright: ignore
    tgt_loc_ids: Arr[Fin[_n_leaf_sh], np.int32],  # pyright: ignore
    l4_ptr: Arr[Fin[_n_ptr_sh], np.int32],  # pyright: ignore
    l4_src_box_ids: Arr[Fin[_n_edge_sh], np.int32],  # pyright: ignore
    src_start: Arr[Fin[_n_box_sh], np.int32],  # pyright: ignore
    src_end: Arr[Fin[_n_box_sh], np.int32],  # pyright: ignore
    cx: Arr[Fin[_n_box_sh], Real],  # pyright: ignore
    cy: Arr[Fin[_n_box_sh], Real],  # pyright: ignore
    cz: Arr[Fin[_n_box_sh], Real],  # pyright: ignore
    sx: Arr[Fin[_n_src_sh], Real],  # pyright: ignore
    sy: Arr[Fin[_n_src_sh], Real],  # pyright: ignore
    sz: Arr[Fin[_n_src_sh], Real],  # pyright: ignore
    has_chg: np.int32,  # pyright: ignore
    cr: Arr[Fin[_n_cr_sh], Real],  # pyright: ignore
    ci: Arr[Fin[_n_cr_sh], Real],  # pyright: ignore
    has_dip: np.int32,  # pyright: ignore
    pxr: Arr[Fin[_n_dip_sh], Real],  # pyright: ignore
    pxi: Arr[Fin[_n_dip_sh], Real],  # pyright: ignore
    pyr: Arr[Fin[_n_dip_sh], Real],  # pyright: ignore
    pyi: Arr[Fin[_n_dip_sh], Real],  # pyright: ignore
    pzr: Arr[Fin[_n_dip_sh], Real],  # pyright: ignore
    pzi: Arr[Fin[_n_dip_sh], Real],  # pyright: ignore
    kr: Real,  # pyright: ignore
    ki: Real,  # pyright: ignore
    p: np.int32,  # pyright: ignore
    p1: np.int32,  # pyright: ignore
    p1_dim: np.int32,  # pyright: ignore
    nmodes1: np.int32,  # pyright: ignore
    rscale: Real,  # pyright: ignore
    l_r: Arr[Fin[_n_loc_sh], Fin[_nm_d], Real],  # pyright: ignore
    l_i: Arr[Fin[_n_loc_sh], Fin[_nm_d], Real],  # pyright: ignore
):
    """Low-frequency List-4 P2L from coarser source leaves into target boxes."""
    for ti in Fin[_n_leaf_sh]:
        p0 = l4_ptr[ti]
        p1_ = l4_ptr[ti + 1]
        if p0 >= p1_:
            continue
        tb = tgt_box_ids[ti]
        tloc = tgt_loc_ids[ti]
        bx = cx[tb]
        by = cy[tb]
        bz = cz[tb]

        p_buf = local_scratch((p1_dim, p1_dim), Real, init=0.0)
        hr = local_scratch((p1_dim,), Real, init=0.0)
        hi = local_scratch((p1_dim,), Real, init=0.0)
        cm = local_scratch((p1_dim,), Real, init=0.0)
        sm = local_scratch((p1_dim,), Real, init=0.0)
        phi_r = local_scratch((nmodes1,), Real, init=0.0)
        phi_i = local_scratch((nmodes1,), Real, init=0.0)
        axr = local_scratch((nmodes1,), Real, init=0.0)
        axi = local_scratch((nmodes1,), Real, init=0.0)
        ayr = local_scratch((nmodes1,), Real, init=0.0)
        ayi = local_scratch((nmodes1,), Real, init=0.0)
        azr = local_scratch((nmodes1,), Real, init=0.0)
        azi = local_scratch((nmodes1,), Real, init=0.0)
        dxr = local_scratch((_nm_d,), Real, init=0.0)
        dxi = local_scratch((_nm_d,), Real, init=0.0)
        dyr = local_scratch((_nm_d,), Real, init=0.0)
        dyi = local_scratch((_nm_d,), Real, init=0.0)
        dzr = local_scratch((_nm_d,), Real, init=0.0)
        dzi = local_scratch((_nm_d,), Real, init=0.0)

        for e in range(p0, p1_):
            sb = l4_src_box_ids[e]
            ss = src_start[sb]
            se = src_end[sb]
            for j in range(ss, se):
                _eval_phi_tilde_point_3d(
                    p1,
                    sx[j] - bx,
                    sy[j] - by,
                    sz[j] - bz,
                    kr,
                    ki,
                    rscale,
                    p_buf,
                    hr,
                    hi,
                    cm,
                    sm,
                    phi_r,
                    phi_i,
                )
                if has_chg != 0:
                    qr = cr[j]
                    qi = ci[j]
                    for n in range(p + 1):
                        base = n * n + n
                        for m in range(-n, n + 1):
                            pr = phi_r[base - m]
                            pi_ = phi_i[base - m]
                            l_r[tloc, base + m] += qr * pr - qi * pi_
                            l_i[tloc, base + m] += qr * pi_ + qi * pr
                if has_dip != 0:
                    x0 = pxr[j]
                    x1 = pxi[j]
                    y0 = pyr[j]
                    y1 = pyi[j]
                    z0 = pzr[j]
                    z1 = pzi[j]
                    for k in range(nmodes1):
                        pr = phi_r[k]
                        pi_ = phi_i[k]
                        axr[k] += x0 * pr - x1 * pi_
                        axi[k] += x0 * pi_ + x1 * pr
                        ayr[k] += y0 * pr - y1 * pi_
                        ayi[k] += y0 * pi_ + y1 * pr
                        azr[k] += z0 * pr - z1 * pi_
                        azi[k] += z0 * pi_ + z1 * pr

        if has_dip != 0:
            _apply_modal_deriv_3d(
                p, 1, kr, ki, rscale, axr, axi, dxr, dxi, dyr, dyi, dzr, dzi
            )
            for n in range(p + 1):
                base = n * n + n
                for m in range(-n, n + 1):
                    l_r[tloc, base + m] += dxr[base - m]
                    l_i[tloc, base + m] += dxi[base - m]
            _apply_modal_deriv_3d(
                p, 1, kr, ki, rscale, ayr, ayi, dxr, dxi, dyr, dyi, dzr, dzi
            )
            for n in range(p + 1):
                base = n * n + n
                for m in range(-n, n + 1):
                    l_r[tloc, base + m] += dyr[base - m]
                    l_i[tloc, base + m] += dyi[base - m]
            _apply_modal_deriv_3d(
                p, 1, kr, ki, rscale, azr, azi, dxr, dxi, dyr, dyi, dzr, dzi
            )
            for n in range(p + 1):
                base = n * n + n
                for m in range(-n, n + 1):
                    l_r[tloc, base + m] += dzr[base - m]
                    l_i[tloc, base + m] += dzi[base - m]


def build_low_sh_schedules(*, openmp: bool = True) -> dict[str, Schedule]:
    """Build checked Loopty schedules for low-frequency P2M, L2P, List-3/4."""
    s_p2m = Schedule(eval_p2m_low_3d_lir, target="c")
    s_l2p = Schedule(eval_l2p_low_3d_lir, target="c")
    s_l3 = Schedule(eval_list3_low_3d_lir, target="c")
    s_l4 = Schedule(eval_list4_low_3d_lir, target="c")
    if openmp:
        s_p2m = s_p2m.parallelize_disjoint(
            "li",
            waive_reason="Distinct leaves map to distinct leaf_loc_ids rows.",
        ).schedule_dynamic("li", policy="dynamic", chunk=4)
        s_l2p = s_l2p.parallelize_disjoint(
            "li",
            waive_reason=(
                "Distinct target leaves own pairwise-disjoint target ranges."
            ),
        ).schedule_dynamic("li", policy="dynamic", chunk=4)
        s_l3 = s_l3.parallelize_disjoint(
            "ti",
            waive_reason=(
                "Distinct target leaves own pairwise-disjoint target ranges."
            ),
        ).schedule_dynamic("ti", policy="dynamic", chunk=2)
        s_l4 = s_l4.parallelize_disjoint(
            "ti",
            waive_reason="Distinct target boxes map to distinct tgt_loc_ids rows.",
        ).schedule_dynamic("ti", policy="dynamic", chunk=2)
    return {
        "eval_p2m_low_3d_lir": s_p2m,
        "eval_l2p_low_3d_lir": s_l2p,
        "eval_list3_low_3d_lir": s_l3,
        "eval_list4_low_3d_lir": s_l4,
    }
