# SPDX-License-Identifier: MIT
"""Checked non-polyhedral Target-Specific O(p) Loopty kernels."""

from __future__ import annotations

import numpy as np
from loopty import Arr, Const, Fin, Int, Real, dims, kernel, local_scratch
from loopty.math import exp, sqrt

from volumential.fmm._bie_common.special_lir import (
    spherical_jn_sub,
    spherical_yn_sub,
)
from volumential.fmm._universal_ts_kernels._helpers import (
    cheb_panel_basis_knl,
    yukawa_target_ratios_knl,
)


(
    _nb, _ns, _nt, _nt_i, _nt_s, _nt_v, _n_chg, _n_ci, _n_nrm, _n_dip,
    _n_di, _n_soff, _n_pe, _n_cf, _n_dcf,
) = dims(
    "nb ns nt nt_i nt_s nt_v n_chg n_ci n_nrm n_dip n_di n_soff n_pe n_cf n_dcf"
)
_INV_4PI: float = 0.0795774715459476678844418816862571810


@kernel(non_polyhedral=True)
def ts_bessel_3d_knl(
    order: Int, param: Real, n_src_shared: Int, has_drift: Int,
    bx: Real, by: Real, bz: Real,
    centers: Arr[Fin[_nb], Fin[3], Real],  # pyright: ignore
    sources: Arr[Fin[_ns], Fin[3], Real],  # pyright: ignore
    targets: Arr[Fin[_nt], Fin[3], Real],  # pyright: ignore
    tgt_offsets: Arr[Fin[_nb + 1], np.int32],  # pyright: ignore
    out_re: Arr[Fin[_nt], Real],  # pyright: ignore
    charges_re: Arr[Fin[_n_chg], Real] | None = None,  # pyright: ignore
    charges_im: Arr[Fin[_n_ci], Real] | None = None,  # pyright: ignore
    normals: Arr[Fin[_n_nrm], Fin[3], Real] | None = None,  # pyright: ignore
    dipoles_re: Arr[Fin[_n_dip], Real] | None = None,  # pyright: ignore
    dipoles_im: Arr[Fin[_n_di], Real] | None = None,  # pyright: ignore
    src_offsets: Arr[Fin[_n_soff], np.int32] | None = None,  # pyright: ignore
    out_im: Arr[Fin[_nt_i], Real] | None = None,  # pyright: ignore
    *,
    is_helmholtz: Const[bool] = False,  # pyright: ignore
) -> None:
    """Target-specific O(p) 3D Yukawa / advection-diffusion & Helmholtz."""
    p_src = (
        (order + 1) if (normals is not None and dipoles_re is not None) else order
    )
    pref = param * _INV_4PI
    for b in Fin[_nb]:
        cx, cy, cz = centers[b, 0], centers[b, 1], centers[b, 2]
        s0 = int(src_offsets[b]) if src_offsets is not None else 0
        s1 = int(src_offsets[b + 1]) if src_offsets is not None else n_src_shared
        t0, t1 = int(tgt_offsets[b]), int(tgt_offsets[b + 1])
        buf_r = local_scratch((68,), Real)
        jl_rr = local_scratch((68 if is_helmholtz else 1,), Real)
        yl_rr = local_scratch((68 if is_helmholtz else 1,), Real)
        i0_arr = local_scratch((1,), Real)
        for it in range(t0, t1):
            ux = targets[it, 0] - cx
            uy, uz = targets[it, 1] - cy, targets[it, 2] - cz
            r = sqrt(ux * ux + uy * uy + uz * uz)
            inv_r = (1.0 / r) if (r > 1e-15) else 0.0
            uhx, uhy, uhz = ux * inv_r, uy * inv_r, uz * inv_r
            i0_bar, gu = 1.0, 1.0
            if is_helmholtz:
                spherical_jn_sub(order, param * r, buf_r)
            else:
                yukawa_target_ratios_knl(param * r, order, buf_r, i0_arr)
                i0_bar = i0_arr[0]
                if has_drift != 0:
                    gu = exp(bx * ux + by * uy + bz * uz)
            acc_re, acc_im = 0.0, 0.0
            for j in range(s0, s1):
                vx = sources[j, 0] - cx
                vy, vz = sources[j, 1] - cy, sources[j, 2] - cz
                rr = sqrt(vx * vx + vy * vy + vz * vz)
                inv_rr = 1.0 / rr
                vhx, vhy, vhz = vx * inv_rr, vy * inv_rr, vz * inv_rr
                t, zz = uhx * vhx + uhy * vhy + uhz * vhz, param * rr
                p_m2, p_m1, pp_m1, nv, nu_perp, bn = 1.0, t, 0.0, 0.0, 0.0, 0.0
                if normals is not None and dipoles_re is not None:
                    nx, ny, nz = normals[j, 0], normals[j, 1], normals[j, 2]
                    nv = nx * vhx + ny * vhy + nz * vhz
                    nu_perp = (nx * uhx + ny * uhy + nz * uhz - t * nv) * inv_rr
                    if not is_helmholtz and has_drift != 0:
                        bn = bx * nx + by * ny + bz * nz
                if is_helmholtz:
                    spherical_jn_sub(p_src, zz, jl_rr)
                    spherical_yn_sub(p_src, zz, yl_rr)
                    sm_re, sm_im = buf_r[0] * jl_rr[0], buf_r[0] * yl_rr[0]
                    sd_re = (
                        buf_r[0] * (-param * jl_rr[1]) * nv
                        if (normals is not None and dipoles_re is not None)
                        else 0.0
                    )
                    sd_im = (
                        buf_r[0] * (-param * yl_rr[1]) * nv
                        if (normals is not None and dipoles_re is not None)
                        else 0.0
                    )
                    inv_zz, w_l, q_curr, gv = 0.0, 0.0, 0.0, 1.0
                else:
                    inv_zz = 1.0 / zz
                    gv = (
                        exp(-(bx * vx + by * vy + bz * vz))
                        if has_drift != 0 else 1.0
                    )
                    w_l = i0_bar * inv_zz * exp(-param * (rr - r))
                    q_curr, sm_re, sm_im, sd_im = 1.0 + inv_zz, w_l, 0.0, 0.0
                    sd_re = (
                        w_l * (-param * q_curr) * nv
                        if (normals is not None and dipoles_re is not None)
                        else 0.0
                    )
                for ell in range(1, order + 1):
                    fe = float(ell)
                    pl = (
                        t if ell == 1
                        else ((2.0 * fe - 1.0) * t * p_m1 - (fe - 1.0) * p_m2) / fe
                    )
                    ppl = (
                        1.0 if ell == 1 else (t * pp_m1 + fe * p_m1)
                    ) if (normals is not None and dipoles_re is not None) else 0.0
                    if is_helmholtz:
                        fac = (2.0 * fe + 1.0) * buf_r[ell]
                        jr, yr = jl_rr[ell], yl_rr[ell]
                        sm_re, sm_im = sm_re + fac * jr * pl, sm_im + fac * yr * pl
                        if normals is not None and dipoles_re is not None:
                            dhr = (fe * inv_rr) * jr - param * jl_rr[ell + 1]
                            dhi = (fe * inv_rr) * yr - param * yl_rr[ell + 1]
                            sd_re = sd_re + fac * (
                                dhr * nv * pl + jr * nu_perp * ppl
                            )
                            sd_im = sd_im + fac * (
                                dhi * nv * pl + yr * nu_perp * ppl
                            )
                    else:
                        w_l = w_l * buf_r[ell] * q_curr
                        q_curr = (2.0 * fe + 1.0) * inv_zz + 1.0 / q_curr
                        term = (2.0 * fe + 1.0) * w_l
                        sm_re = sm_re + term * pl
                        if normals is not None and dipoles_re is not None:
                            dr_l = (fe * inv_rr - param * q_curr) * nv * pl
                            sd_re = sd_re + term * (dr_l + nu_perp * ppl)
                    if normals is not None and dipoles_re is not None:
                        pp_m1 = ppl
                    if ell >= 2:
                        p_m2, p_m1 = p_m1, pl
                if is_helmholtz:
                    if charges_re is not None:
                        qr = charges_re[j]
                        qi = charges_im[j] if charges_im is not None else 0.0
                        acc_re = acc_re + qr * (-sm_im) - qi * sm_re
                        acc_im = acc_im + qr * sm_re - qi * sm_im
                    if normals is not None and dipoles_re is not None:
                        dr = dipoles_re[j]
                        di = dipoles_im[j] if dipoles_im is not None else 0.0
                        acc_re = acc_re + dr * (-sd_im) - di * sd_re
                        acc_im = acc_im + dr * sd_re - di * sd_im
                else:
                    mono = (
                        (charges_re[j] * sm_re) if charges_re is not None else 0.0
                    )
                    dip = (
                        dipoles_re[j] * (sd_re - bn * sm_re)
                        if (normals is not None and dipoles_re is not None)
                        else 0.0
                    )
                    acc_re = acc_re + gv * (mono + dip)
            out_re[it] = pref * (acc_re if is_helmholtz else gu * acc_re)
            if is_helmholtz and out_im is not None:
                out_im[it] = pref * acc_im


@kernel(non_polyhedral=True)
def ts_auto_zonal_3d_knl(
    order: Int, n_panels: Int, n_r: Int, n_rr: Int, r_max: Real,
    n_src_shared: Int,
    panel_edges: Arr[Fin[_n_pe], Real],  # pyright: ignore
    coeffs: Arr[Fin[_n_cf], Real],  # pyright: ignore
    centers: Arr[Fin[_nb], Fin[3], Real],  # pyright: ignore
    sources: Arr[Fin[_ns], Fin[3], Real],  # pyright: ignore
    targets: Arr[Fin[_nt], Fin[3], Real],  # pyright: ignore
    tgt_offsets: Arr[Fin[_nb + 1], np.int32],  # pyright: ignore
    dcoeffs_dr: Arr[Fin[_n_dcf], Real] | None = None,  # pyright: ignore
    charges: Arr[Fin[_n_chg], Real] | None = None,  # pyright: ignore
    normals: Arr[Fin[_n_nrm], Fin[3], Real] | None = None,  # pyright: ignore
    dipoles: Arr[Fin[_n_dip], Real] | None = None,  # pyright: ignore
    src_offsets: Arr[Fin[_n_soff], np.int32] | None = None,  # pyright: ignore
    out_s: Arr[Fin[_nt_s], Real] | None = None,  # pyright: ignore
    out_v: Arr[Fin[_nt_v], Fin[3], Real] | None = None,  # pyright: ignore
    *,
    is_vector: Const[bool] = False,  # pyright: ignore
) -> None:
    """Target-specific O(p) piecewise-Chebyshev automatic scalar/vector zonal."""
    n_l, stride_l = order + 1, n_r * n_rr
    stride_k, a_stride_k = n_l * stride_l, n_l * n_rr
    stride_inv, a_stride_inv = n_panels * stride_k, n_panels * a_stride_k
    n_inv = 5 if is_vector else 1
    da_total = (
        a_stride_inv
        if (
            not is_vector and dcoeffs_dr is not None
            and normals is not None and dipoles is not None
        )
        else 1
    )
    for b in Fin[_nb]:
        cx, cy, cz = centers[b, 0], centers[b, 1], centers[b, 2]
        s0 = int(src_offsets[b]) if src_offsets is not None else 0
        s1 = int(src_offsets[b + 1]) if src_offsets is not None else n_src_shared
        t0, t1 = int(tgt_offsets[b]), int(tgt_offsets[b + 1])
        a_tab = local_scratch((n_inv * a_stride_inv,), Real)
        da_tab = local_scratch((da_total,), Real)
        t_r = local_scratch((n_r,), Real)
        t_rr = local_scratch((n_rr,), Real)
        al = local_scratch((5 if is_vector else 1,), Real)
        p_idx = local_scratch((1,), Int)
        for it in range(t0, t1):
            ux = targets[it, 0] - cx
            uy, uz = targets[it, 1] - cy, targets[it, 2] - cz
            r = sqrt(ux * ux + uy * uy + uz * uz)
            inv_r = (1.0 / r) if (r > 1e-15) else 0.0
            uhx, uhy, uhz = ux * inv_r, uy * inv_r, uz * inv_r
            cheb_panel_basis_knl(r, 0, n_r, r_max, panel_edges, t_r, p_idx)
            for inv in range(n_inv):
                for k in range(n_panels):
                    for ell in range(n_l):
                        c_off = inv * stride_inv + k * stride_k + ell * stride_l
                        a_off = inv * a_stride_inv + k * a_stride_k + ell * n_rr
                        for bb in range(n_rr):
                            s, ds = 0.0, 0.0
                            for a in range(n_r):
                                ci = c_off + a * n_rr + bb
                                s = s + coeffs[ci] * t_r[a]
                                if (
                                    not is_vector and dcoeffs_dr is not None
                                    and normals is not None and dipoles is not None
                                ):
                                    ds = ds + dcoeffs_dr[ci] * t_r[a]
                            a_tab[a_off + bb] = s
                            if (
                                not is_vector and dcoeffs_dr is not None
                                and normals is not None and dipoles is not None
                            ):
                                da_tab[a_off + bb] = ds
            acc, ox, oy, oz = 0.0, 0.0, 0.0, 0.0
            for j in range(s0, s1):
                vx = sources[j, 0] - cx
                vy, vz = sources[j, 1] - cy, sources[j, 2] - cz
                rr = sqrt(vx * vx + vy * vy + vz * vz)
                inv_rr = 1.0 / rr
                vhx, vhy, vhz = vx * inv_rr, vy * inv_rr, vz * inv_rr
                t = uhx * vhx + uhy * vhy + uhz * vhz
                cheb_panel_basis_knl(
                    rr, n_panels, n_rr, r_max, panel_edges, t_rr, p_idx
                )
                lo, p_m2, p_m1, pp_m1 = p_idx[0], 1.0, t, 0.0
                if is_vector:
                    for inv in range(5):
                        al[inv] = 0.0
                sum_m, sum_d, nv, nu_perp = 0.0, 0.0, 0.0, 0.0
                if not is_vector and normals is not None and dipoles is not None:
                    nx, ny, nz = normals[j, 0], normals[j, 1], normals[j, 2]
                    nv = nx * vhx + ny * vhy + nz * vhz
                    nu_perp = (nx * uhx + ny * uhy + nz * uhz - t * nv) * inv_rr
                for ell in range(n_l):
                    fe = float(ell)
                    pl = (
                        1.0 if ell == 0 else (
                            t if ell == 1 else (
                                ((2.0 * fe - 1.0) * t * p_m1 - (fe - 1.0) * p_m2)
                                / fe
                            )
                        )
                    )
                    if is_vector:
                        for inv in range(5):
                            ro = inv * a_stride_inv + lo * a_stride_k + ell * n_rr
                            gl = 0.0
                            for bb in range(n_rr):
                                gl = gl + a_tab[ro + bb] * t_rr[bb]
                            al[inv] = al[inv] + gl * pl
                    else:
                        ro, gl, dgl = lo * a_stride_k + ell * n_rr, 0.0, 0.0
                        for bb in range(n_rr):
                            gl = gl + a_tab[ro + bb] * t_rr[bb]
                            if (
                                dcoeffs_dr is not None
                                and normals is not None and dipoles is not None
                            ):
                                dgl = dgl + da_tab[ro + bb] * t_rr[bb]
                        sum_m = sum_m + gl * pl
                        if normals is not None and dipoles is not None:
                            ppl = (
                                0.0 if ell == 0
                                else (1.0 if ell == 1 else (t * pp_m1 + fe * p_m1))
                            )
                            sum_d = sum_d + dgl * nv * pl + gl * nu_perp * ppl
                            pp_m1 = ppl
                    if ell >= 2:
                        p_m2, p_m1 = p_m1, pl
                if is_vector and normals is not None:
                    fx, fy, fz = normals[j, 0], normals[j, 1], normals[j, 2]
                    uf = uhx * fx + uhy * fy + uhz * fz
                    vf = vhx * fx + vhy * fy + vhz * fz
                    cu, cv = al[1] * uf + al[3] * vf, al[4] * uf + al[2] * vf
                    ox = ox + al[0] * fx + cu * uhx + cv * vhx
                    oy = oy + al[0] * fy + cu * uhy + cv * vhy
                    oz = oz + al[0] * fz + cu * uhz + cv * vhz
                else:
                    if charges is not None:
                        acc = acc + charges[j] * sum_m
                    if normals is not None and dipoles is not None:
                        acc = acc + dipoles[j] * sum_d
            if is_vector and out_v is not None:
                out_v[it, 0] = ox
                out_v[it, 1] = oy
                out_v[it, 2] = oz
            elif not is_vector and out_s is not None:
                out_s[it] = acc
