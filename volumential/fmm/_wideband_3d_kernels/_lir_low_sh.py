# SPDX-License-Identifier: MIT
"""Checked Loopty LIR low-frequency 3D spherical-harmonic kernels.

Migrates ``eval_p2m_low_3d_c``, ``eval_l2p_low_3d_c``, ``eval_list3_low_3d_c``,
and ``eval_list4_low_3d_c`` (plus shared Schmidt associated Legendre, scaled
spherical Bessel/Hankel, and singularity-free modal derivative helpers) onto
checked ``@kernel(non_polyhedral=True)`` Loopty LIR stages.
"""

from __future__ import annotations

import numpy as np
from loopty import Arr, DType, Fin, Real, Schedule, dims, kernel, local_scratch
from loopty.math import ceil, cos, cosh, exp, sin, sinh, sqrt


_T_sh = DType("T_sh", default=Real, kind="floating")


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
def _eval_sh_point_3d(
    p: np.int32,  # pyright: ignore
    is_singular: np.int32,  # pyright: ignore
    dx: Real,  # pyright: ignore
    dy: Real,  # pyright: ignore
    dz: Real,  # pyright: ignore
    kr: Real,  # pyright: ignore
    ki: Real,  # pyright: ignore
    s: Real,  # pyright: ignore
    p_buf: Arr[Fin[_p1_d], Fin[_p1_d], Real],  # pyright: ignore
    rad_r: Arr[Fin[_p1_d], Real],  # pyright: ignore
    rad_i: Arr[Fin[_p1_d], Real],  # pyright: ignore
    cm_buf: Arr[Fin[_p1_d], Real],  # pyright: ignore
    sm_buf: Arr[Fin[_p1_d], Real],  # pyright: ignore
    out_r: Arr[Fin[_nm1_d], Real],  # pyright: ignore
    out_i: Arr[Fin[_nm1_d], Real],  # pyright: ignore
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

    inv_s = 1.0 / s
    rp = 1.0
    for n in range(p + 1):
        fr = (rp * rad_r[n]) if is_singular == 0 else rad_r[n]
        fi = (rp * rad_i[n]) if is_singular == 0 else rad_i[n]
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
        if is_singular == 0:
            rp *= r * inv_s


@kernel(non_polyhedral=True)
def _modal_deriv_coeffs_3d(
    n: np.int32,  # pyright: ignore
    m: np.int32,  # pyright: ignore
    kind: np.int32,  # pyright: ignore
    inv_s: Real,  # pyright: ignore
    ks2r: Real,  # pyright: ignore
    ks2i: Real,  # pyright: ignore
    out: Arr[Fin[10], Real],  # pyright: ignore
):
    """Fill (cdn_r, cdn_i, cup_r, cup_i, w_dn, w_up, a_dn, a_up, b_dn, b_up)."""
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
    am = -m if m < 0 else m
    w_dn = sqrt(float(n * n - m * m)) if (n >= 1 and am <= n - 1) else 0.0
    w_up = sqrt(float((n + 1) * (n + 1) - m * m))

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
    amp = -(m + 1) if (m + 1) < 0 else (m + 1)
    if not (n >= 1 and amp <= n - 1):
        a_dn = 0.0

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
    cf = local_scratch((10,), Real, init=0.0)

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

            id_pu = b_up_row + m + 1
            dpr = -a_up * (cup_r * ar[id_pu] - cup_i * ai[id_pu])
            dpi = -a_up * (cup_r * ai[id_pu] + cup_i * ar[id_pu])
            if a_dn != 0.0:
                id_pd = b_dn_row + m + 1
                dpr += a_dn * (cdn_r * ar[id_pd] - cdn_i * ai[id_pd])
                dpi += a_dn * (cdn_r * ai[id_pd] + cdn_i * ar[id_pd])

            id_mu = b_up_row + m - 1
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
    cf = local_scratch((10,), Real, init=0.0)

    for n in range(p + 1):
        b_dn_row = (n - 1) * (n - 1) + (n - 1)
        b_up_row = (n + 1) * (n + 1) + (n + 1)
        for m in range(-n, n + 1):
            idx = n * n + n + m
            vr = cr[idx]
            vi = ci[idx]
            if vr == 0.0 and vi == 0.0:
                continue
            _modal_deriv_coeffs_3d(n, m, kind, inv_s, ks2r, ks2i, cf)
            dn_r = cf[0] * vr - cf[1] * vi
            dn_i = cf[0] * vi + cf[1] * vr
            up_r = cf[2] * vr - cf[3] * vi
            up_i = cf[2] * vi + cf[3] * vr
            w_dn, w_up, a_dn, a_up, b_dn, b_up = (
                cf[4], cf[5], cf[6], cf[7], cf[8], cf[9]
            )

            if w_dn != 0.0:
                czr[b_dn_row + m] += w_dn * dn_r
                czi[b_dn_row + m] += w_dn * dn_i
            czr[b_up_row + m] -= w_up * up_r
            czi[b_up_row + m] -= w_up * up_i

            if a_dn != 0.0:
                id_p = b_dn_row + m + 1
                tr = 0.5 * a_dn * dn_r
                ti = 0.5 * a_dn * dn_i
                cxr[id_p] += tr
                cxi[id_p] += ti
                cyr[id_p] += ti
                cyi[id_p] -= tr
            id_pu = b_up_row + m + 1
            tr_pu = -0.5 * a_up * up_r
            ti_pu = -0.5 * a_up * up_i
            cxr[id_pu] += tr_pu
            cxi[id_pu] += ti_pu
            cyr[id_pu] += ti_pu
            cyi[id_pu] -= tr_pu

            if b_dn != 0.0:
                id_m = b_dn_row + m - 1
                tr = 0.5 * b_dn * dn_r
                ti = 0.5 * b_dn * dn_i
                cxr[id_m] += tr
                cxi[id_m] += ti
                cyr[id_m] -= ti
                cyi[id_m] += tr
            id_mu = b_up_row + m - 1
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
def eval_sh_src_to_exp_3d_lir(
    tgt_box_ids: Arr[Fin[_n_leaf_sh], np.int32],  # pyright: ignore
    tgt_loc_ids: Arr[Fin[_n_leaf_sh], np.int32],  # pyright: ignore
    src_ptr: Arr[Fin[_n_ptr_sh], np.int32],  # pyright: ignore
    src_box_ids: Arr[Fin[_n_edge_sh], np.int32],  # pyright: ignore
    src_start: Arr[Fin[_n_box_sh], np.int32],  # pyright: ignore
    src_end: Arr[Fin[_n_box_sh], np.int32],  # pyright: ignore
    cx: Arr[Fin[_n_box_sh], _T_sh],  # pyright: ignore
    cy: Arr[Fin[_n_box_sh], _T_sh],  # pyright: ignore
    cz: Arr[Fin[_n_box_sh], _T_sh],  # pyright: ignore
    sx: Arr[Fin[_n_src_sh], _T_sh],  # pyright: ignore
    sy: Arr[Fin[_n_src_sh], _T_sh],  # pyright: ignore
    sz: Arr[Fin[_n_src_sh], _T_sh],  # pyright: ignore
    has_chg: np.int32,  # pyright: ignore
    cr: Arr[Fin[_n_cr_sh], _T_sh],  # pyright: ignore
    ci: Arr[Fin[_n_cr_sh], _T_sh],  # pyright: ignore
    has_dip: np.int32,  # pyright: ignore
    pxr: Arr[Fin[_n_dip_sh], _T_sh],  # pyright: ignore
    pxi: Arr[Fin[_n_dip_sh], _T_sh],  # pyright: ignore
    pyr: Arr[Fin[_n_dip_sh], _T_sh],  # pyright: ignore
    pyi: Arr[Fin[_n_dip_sh], _T_sh],  # pyright: ignore
    pzr: Arr[Fin[_n_dip_sh], _T_sh],  # pyright: ignore
    pzi: Arr[Fin[_n_dip_sh], _T_sh],  # pyright: ignore
    kr: Real,  # pyright: ignore
    ki: Real,  # pyright: ignore
    p: np.int32,  # pyright: ignore
    p1: np.int32,  # pyright: ignore
    p1_dim: np.int32,  # pyright: ignore
    nmodes1: np.int32,  # pyright: ignore
    rscale: Real,  # pyright: ignore
    is_singular: np.int32,  # pyright: ignore
    out_r: Arr[Fin[_n_loc_sh], Fin[_nm_d], _T_sh],  # pyright: ignore
    out_i: Arr[Fin[_n_loc_sh], Fin[_nm_d], _T_sh],  # pyright: ignore
):
    """Unified low-frequency 3D P2M (``is_singular=0``) and List-4 P2L (``1``)."""
    for ti in Fin[_n_leaf_sh]:
        p0 = src_ptr[ti]
        p1_ = src_ptr[ti + 1]
        if p0 >= p1_:
            continue
        tb = tgt_box_ids[ti]
        tloc = tgt_loc_ids[ti]
        bx = float(cx[tb])
        by = float(cy[tb])
        bz = float(cz[tb])

        p_buf = local_scratch((p1_dim, p1_dim), Real, init=0.0)
        rad_r = local_scratch((p1_dim,), Real, init=0.0)
        rad_i = local_scratch((p1_dim,), Real, init=0.0)
        cm = local_scratch((p1_dim,), Real, init=0.0)
        sm = local_scratch((p1_dim,), Real, init=0.0)
        bas_r = local_scratch((nmodes1,), Real, init=0.0)
        bas_i = local_scratch((nmodes1,), Real, init=0.0)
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
            sb = src_box_ids[e]
            for j in range(src_start[sb], src_end[sb]):
                _eval_sh_point_3d(
                    p1, is_singular,
                    float(sx[j]) - bx, float(sy[j]) - by, float(sz[j]) - bz,
                    kr, ki, rscale, p_buf, rad_r, rad_i, cm, sm, bas_r, bas_i,
                )
                if has_chg != 0:
                    qr = float(cr[j])
                    qi = float(ci[j])
                    for n in range(p + 1):
                        base = n * n + n
                        for m in range(-n, n + 1):
                            pr = bas_r[base - m]
                            pi_ = bas_i[base - m]
                            out_r[tloc, base + m] = float(
                                out_r[tloc, base + m]
                            ) + (qr * pr - qi * pi_)
                            out_i[tloc, base + m] = float(
                                out_i[tloc, base + m]
                            ) + (qr * pi_ + qi * pr)
                if has_dip != 0:
                    x0 = float(pxr[j])
                    x1 = float(pxi[j])
                    y0 = float(pyr[j])
                    y1 = float(pyi[j])
                    z0 = float(pzr[j])
                    z1 = float(pzi[j])
                    for k in range(nmodes1):
                        pr = bas_r[k]
                        pi_ = bas_i[k]
                        axr[k] += x0 * pr - x1 * pi_
                        axi[k] += x0 * pi_ + x1 * pr
                        ayr[k] += y0 * pr - y1 * pi_
                        ayi[k] += y0 * pi_ + y1 * pr
                        azr[k] += z0 * pr - z1 * pi_
                        azi[k] += z0 * pi_ + z1 * pr

        if has_dip != 0:
            _apply_modal_deriv_3d(
                p, is_singular, kr, ki, rscale, axr, axi,
                dxr, dxi, dyr, dyi, dzr, dzi,
            )
            for n in range(p + 1):
                base = n * n + n
                for m in range(-n, n + 1):
                    out_r[tloc, base + m] = (
                        float(out_r[tloc, base + m]) + dxr[base - m]
                    )
                    out_i[tloc, base + m] = (
                        float(out_i[tloc, base + m]) + dxi[base - m]
                    )
            _apply_modal_deriv_3d(
                p, is_singular, kr, ki, rscale, ayr, ayi,
                dxr, dxi, dyr, dyi, dzr, dzi,
            )
            for n in range(p + 1):
                base = n * n + n
                for m in range(-n, n + 1):
                    out_r[tloc, base + m] = (
                        float(out_r[tloc, base + m]) + dyr[base - m]
                    )
                    out_i[tloc, base + m] = (
                        float(out_i[tloc, base + m]) + dyi[base - m]
                    )
            _apply_modal_deriv_3d(
                p, is_singular, kr, ki, rscale, azr, azi,
                dxr, dxi, dyr, dyi, dzr, dzi,
            )
            for n in range(p + 1):
                base = n * n + n
                for m in range(-n, n + 1):
                    out_r[tloc, base + m] = (
                        float(out_r[tloc, base + m]) + dzr[base - m]
                    )
                    out_i[tloc, base + m] = (
                        float(out_i[tloc, base + m]) + dzi[base - m]
                    )


@kernel(non_polyhedral=True)
def eval_sh_exp_to_tgt_3d_lir(
    tgt_leaf_ids: Arr[Fin[_n_leaf_sh], np.int32],  # pyright: ignore
    src_ptr: Arr[Fin[_n_ptr_sh], np.int32],  # pyright: ignore
    src_box_ids: Arr[Fin[_n_edge_sh], np.int32],  # pyright: ignore
    src_loc_ids: Arr[Fin[_n_edge_sh], np.int32],  # pyright: ignore
    tgt_start: Arr[Fin[_n_box_sh], np.int32],  # pyright: ignore
    tgt_end: Arr[Fin[_n_box_sh], np.int32],  # pyright: ignore
    cx: Arr[Fin[_n_box_sh], _T_sh],  # pyright: ignore
    cy: Arr[Fin[_n_box_sh], _T_sh],  # pyright: ignore
    cz: Arr[Fin[_n_box_sh], _T_sh],  # pyright: ignore
    tx: Arr[Fin[_n_tgt_sh], _T_sh],  # pyright: ignore
    ty: Arr[Fin[_n_tgt_sh], _T_sh],  # pyright: ignore
    tz: Arr[Fin[_n_tgt_sh], _T_sh],  # pyright: ignore
    kr: Real,  # pyright: ignore
    ki: Real,  # pyright: ignore
    p: np.int32,  # pyright: ignore
    p1: np.int32,  # pyright: ignore
    p1_dim: np.int32,  # pyright: ignore
    nmodes1: np.int32,  # pyright: ignore
    rscale: Real,  # pyright: ignore
    pg: np.int32,  # pyright: ignore
    is_singular: np.int32,  # pyright: ignore
    exp_r: Arr[Fin[_n_loc_sh], Fin[_nm_d], _T_sh],  # pyright: ignore
    exp_i: Arr[Fin[_n_loc_sh], Fin[_nm_d], _T_sh],  # pyright: ignore
    pot_r: Arr[Fin[_n_tgt_sh], _T_sh],  # pyright: ignore
    pot_i: Arr[Fin[_n_tgt_sh], _T_sh],  # pyright: ignore
    gx_r: Arr[Fin[_n_grad_sh], _T_sh],  # pyright: ignore
    gx_i: Arr[Fin[_n_grad_sh], _T_sh],  # pyright: ignore
    gy_r: Arr[Fin[_n_grad_sh], _T_sh],  # pyright: ignore
    gy_i: Arr[Fin[_n_grad_sh], _T_sh],  # pyright: ignore
    gz_r: Arr[Fin[_n_grad_sh], _T_sh],  # pyright: ignore
    gz_i: Arr[Fin[_n_grad_sh], _T_sh],  # pyright: ignore
):
    """Unified low-frequency 3D L2P (``is_singular=0``) and List-3 M2P (``1``)."""
    for ti in Fin[_n_leaf_sh]:
        tb = tgt_leaf_ids[ti]
        ts = tgt_start[tb]
        te = tgt_end[tb]
        p0 = src_ptr[ti]
        p1_ = src_ptr[ti + 1]
        if ts >= te or p0 >= p1_:
            continue

        p_buf = local_scratch((p1_dim, p1_dim), Real, init=0.0)
        rad_r = local_scratch((p1_dim,), Real, init=0.0)
        rad_i = local_scratch((p1_dim,), Real, init=0.0)
        cm = local_scratch((p1_dim,), Real, init=0.0)
        sm = local_scratch((p1_dim,), Real, init=0.0)
        bas_r = local_scratch((nmodes1,), Real, init=0.0)
        bas_i = local_scratch((nmodes1,), Real, init=0.0)
        loc_r = local_scratch((_nm_d,), Real, init=0.0)
        loc_i = local_scratch((_nm_d,), Real, init=0.0)
        mxr = local_scratch((nmodes1,), Real, init=0.0)
        mxi = local_scratch((nmodes1,), Real, init=0.0)
        myr = local_scratch((nmodes1,), Real, init=0.0)
        myi = local_scratch((nmodes1,), Real, init=0.0)
        mzr = local_scratch((nmodes1,), Real, init=0.0)
        mzi = local_scratch((nmodes1,), Real, init=0.0)

        for e in range(p0, p1_):
            sb = src_box_ids[e]
            sloc = src_loc_ids[e]
            bx = float(cx[sb])
            by = float(cy[sb])
            bz = float(cz[sb])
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
                pr = 0.0
                pi_ = 0.0
                for k in Fin[_nm_d]:
                    pr += loc_r[k] * bas_r[k] - loc_i[k] * bas_i[k]
                    pi_ += loc_r[k] * bas_i[k] + loc_i[k] * bas_r[k]
                pot_r[i] = float(pot_r[i]) + pr
                pot_i[i] = float(pot_i[i]) + pi_
                if pg == 2:
                    xr = 0.0
                    xi = 0.0
                    yr = 0.0
                    yi = 0.0
                    zr = 0.0
                    zi = 0.0
                    for k in range(nmodes1):
                        wr = bas_r[k]
                        wi = bas_i[k]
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
    real_dtype: np.dtype = _F64_SH,
    *,
    openmp: bool = True,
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
    return {
        "eval_sh_src_to_exp_3d_lir": s_s2e,
        "eval_sh_exp_to_tgt_3d_lir": s_e2t,
    }
