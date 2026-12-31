# SPDX-License-Identifier: MIT
"""Checked non-polyhedral Target-Specific O(p) Loopty kernels."""

from __future__ import annotations

import numpy as np
from loopty import Arr, Fin, Int, Real, dims, kernel, local_scratch
from loopty.math import exp, sqrt

from volumential.fmm._universal_ts_kernels._helpers import (
    cheb_basis_knl,
    cheb_panel_basis_knl,
    spherical_jn_all_knl,
    spherical_yn_all_knl,
    yukawa_target_ratios_knl,
)


(_nb, _ns, _nt, _n_chg, _n_nrm, _n_dip, _n_soff, _n_pe, _n_cf, _n_dcf) = dims(
    "nb ns nt n_chg n_nrm n_dip n_soff n_pe n_cf n_dcf"
)

_INV_4PI: float = 0.0795774715459476678844418816862571810


@kernel(non_polyhedral=True)
def ts_yukawa_3d_knl(
    order: Int,
    kappa: Real,
    has_chg: Int,
    has_dip: Int,
    use_src_off: Int,
    n_src_shared: Int,
    has_drift: Int,
    bx: Real,
    by: Real,
    bz: Real,
    centers: Arr[Fin[_nb], Fin[3], Real],  # pyright: ignore
    sources: Arr[Fin[_ns], Fin[3], Real],  # pyright: ignore
    charges: Arr[Fin[_n_chg], Real],  # pyright: ignore
    normals: Arr[Fin[_n_nrm], Fin[3], Real],  # pyright: ignore
    dipoles: Arr[Fin[_n_dip], Real],  # pyright: ignore
    src_offsets: Arr[Fin[_n_soff], np.int32],  # pyright: ignore
    targets: Arr[Fin[_nt], Fin[3], Real],  # pyright: ignore
    tgt_offsets: Arr[Fin[_nb + 1], np.int32],  # pyright: ignore
    out: Arr[Fin[_nt], Real],  # pyright: ignore
) -> None:
    """Target-specific O(p) 3D Yukawa and advection-diffusion evaluator."""
    for b in Fin[_nb]:
        cx = centers[b, 0]
        cy = centers[b, 1]
        cz = centers[b, 2]
        s0 = int(src_offsets[b]) if use_src_off != 0 else 0
        s1 = int(src_offsets[b + 1]) if use_src_off != 0 else n_src_shared
        t0 = int(tgt_offsets[b])
        t1 = int(tgt_offsets[b + 1])
        r_rat = local_scratch((68,), Real)
        i0_arr = local_scratch((1,), Real)
        for it in range(t0, t1):
            ux = targets[it, 0] - cx
            uy = targets[it, 1] - cy
            uz = targets[it, 2] - cz
            r = sqrt(ux * ux + uy * uy + uz * uz)
            inv_r = (1.0 / r) if (r > 1e-15) else 0.0
            uhx = ux * inv_r
            uhy = uy * inv_r
            uhz = uz * inv_r
            yukawa_target_ratios_knl(kappa * r, order, r_rat, i0_arr)
            i0_bar = i0_arr[0]
            gauge_u = exp(bx * ux + by * uy + bz * uz) if has_drift != 0 else 1.0
            acc = 0.0
            for j in range(s0, s1):
                vx = sources[j, 0] - cx
                vy = sources[j, 1] - cy
                vz = sources[j, 2] - cz
                rr = sqrt(vx * vx + vy * vy + vz * vz)
                inv_rr = 1.0 / rr
                vhx = vx * inv_rr
                vhy = vy * inv_rr
                vhz = vz * inv_rr
                t = uhx * vhx + uhy * vhy + uhz * vhz
                inv_zz = 1.0 / (kappa * rr)
                gauge_v = (
                    exp(-(bx * vx + by * vy + bz * vz)) if has_drift != 0 else 1.0
                )
                w_l = i0_bar * inv_zz * exp(-kappa * (rr - r))
                q_curr = 1.0 + inv_zz
                p_m2 = 1.0
                p_m1 = t
                pp_m1 = 0.0
                sum_m = w_l
                sum_d = 0.0
                nv = 0.0
                nu_perp = 0.0
                bn = 0.0
                if has_dip != 0:
                    nx = normals[j, 0]
                    ny = normals[j, 1]
                    nz = normals[j, 2]
                    nv = nx * vhx + ny * vhy + nz * vhz
                    nu_perp = (nx * uhx + ny * uhy + nz * uhz - t * nv) * inv_rr
                    bn = (bx * nx + by * ny + bz * nz) if has_drift != 0 else 0.0
                    sum_d = w_l * (-kappa * q_curr) * nv
                for ell in range(1, order + 1):
                    pl = (
                        t
                        if ell == 1
                        else (float(2 * ell - 1) * t * p_m1 - float(ell - 1) * p_m2)
                        / float(ell)
                    )
                    w_l = w_l * r_rat[ell] * q_curr
                    q_next = float(2 * ell + 1) * inv_zz + 1.0 / q_curr
                    term = float(2 * ell + 1) * w_l
                    sum_m = sum_m + term * pl
                    if has_dip != 0:
                        ppl = 1.0 if ell == 1 else (t * pp_m1 + float(ell) * p_m1)
                        sum_d = sum_d + term * (
                            (float(ell) * inv_rr - kappa * q_next) * nv * pl
                            + nu_perp * ppl
                        )
                        pp_m1 = ppl
                    if ell >= 2:
                        p_m2 = p_m1
                        p_m1 = pl
                    q_curr = q_next
                mono = (charges[j] * sum_m) if has_chg != 0 else 0.0
                dip = (dipoles[j] * (sum_d - bn * sum_m)) if has_dip != 0 else 0.0
                acc = acc + gauge_v * (mono + dip)
            out[it] = (kappa * _INV_4PI) * gauge_u * acc


@kernel(non_polyhedral=True)
def ts_helmholtz_3d_knl(
    order: Int,
    wavenumber: Real,
    has_chg: Int,
    has_chg_im: Int,
    has_dip: Int,
    has_dip_im: Int,
    use_src_off: Int,
    n_src_shared: Int,
    centers: Arr[Fin[_nb], Fin[3], Real],  # pyright: ignore
    sources: Arr[Fin[_ns], Fin[3], Real],  # pyright: ignore
    charges_re: Arr[Fin[_n_chg], Real],  # pyright: ignore
    charges_im: Arr[Fin[_n_chg], Real],  # pyright: ignore
    normals: Arr[Fin[_n_nrm], Fin[3], Real],  # pyright: ignore
    dipoles_re: Arr[Fin[_n_dip], Real],  # pyright: ignore
    dipoles_im: Arr[Fin[_n_dip], Real],  # pyright: ignore
    src_offsets: Arr[Fin[_n_soff], np.int32],  # pyright: ignore
    targets: Arr[Fin[_nt], Fin[3], Real],  # pyright: ignore
    tgt_offsets: Arr[Fin[_nb + 1], np.int32],  # pyright: ignore
    out_re: Arr[Fin[_nt], Real],  # pyright: ignore
    out_im: Arr[Fin[_nt], Real],  # pyright: ignore
) -> None:
    """Target-specific O(p) 3D complex Helmholtz evaluator."""
    p_src = (order + 1) if has_dip != 0 else order
    pref = wavenumber * _INV_4PI
    for b in Fin[_nb]:
        cx = centers[b, 0]
        cy = centers[b, 1]
        cz = centers[b, 2]
        s0 = int(src_offsets[b]) if use_src_off != 0 else 0
        s1 = int(src_offsets[b + 1]) if use_src_off != 0 else n_src_shared
        t0 = int(tgt_offsets[b])
        t1 = int(tgt_offsets[b + 1])
        jl_r = local_scratch((68,), Real)
        jl_rr = local_scratch((68,), Real)
        yl_rr = local_scratch((68,), Real)
        for it in range(t0, t1):
            ux = targets[it, 0] - cx
            uy = targets[it, 1] - cy
            uz = targets[it, 2] - cz
            r = sqrt(ux * ux + uy * uy + uz * uz)
            inv_r = (1.0 / r) if (r > 1e-15) else 0.0
            uhx = ux * inv_r
            uhy = uy * inv_r
            uhz = uz * inv_r
            spherical_jn_all_knl(wavenumber * r, order, jl_r)
            acc_re = 0.0
            acc_im = 0.0
            for j in range(s0, s1):
                vx = sources[j, 0] - cx
                vy = sources[j, 1] - cy
                vz = sources[j, 2] - cz
                rr = sqrt(vx * vx + vy * vy + vz * vz)
                inv_rr = 1.0 / rr
                vhx = vx * inv_rr
                vhy = vy * inv_rr
                vhz = vz * inv_rr
                t = uhx * vhx + uhy * vhy + uhz * vhz
                zz = wavenumber * rr
                spherical_jn_all_knl(zz, p_src, jl_rr)
                spherical_yn_all_knl(zz, p_src, yl_rr)
                p_m2 = 1.0
                p_m1 = t
                pp_m1 = 0.0
                sm_re = jl_r[0] * jl_rr[0]
                sm_im = jl_r[0] * yl_rr[0]
                sd_re = 0.0
                sd_im = 0.0
                nv = 0.0
                nu_perp = 0.0
                if has_dip != 0:
                    nx = normals[j, 0]
                    ny = normals[j, 1]
                    nz = normals[j, 2]
                    nv = nx * vhx + ny * vhy + nz * vhz
                    nu_perp = (nx * uhx + ny * uhy + nz * uhz - t * nv) * inv_rr
                    sd_re = jl_r[0] * (-wavenumber * jl_rr[1]) * nv
                    sd_im = jl_r[0] * (-wavenumber * yl_rr[1]) * nv
                for ell in range(1, order + 1):
                    pl = (
                        t
                        if ell == 1
                        else (float(2 * ell - 1) * t * p_m1 - float(ell - 1) * p_m2)
                        / float(ell)
                    )
                    fac = float(2 * ell + 1) * jl_r[ell]
                    sm_re = sm_re + fac * jl_rr[ell] * pl
                    sm_im = sm_im + fac * yl_rr[ell] * pl
                    if has_dip != 0:
                        ppl = 1.0 if ell == 1 else (t * pp_m1 + float(ell) * p_m1)
                        dhr = (float(ell) * inv_rr) * jl_rr[
                            ell
                        ] - wavenumber * jl_rr[ell + 1]
                        dhi = (float(ell) * inv_rr) * yl_rr[
                            ell
                        ] - wavenumber * yl_rr[ell + 1]
                        sd_re = sd_re + fac * (
                            dhr * nv * pl + jl_rr[ell] * nu_perp * ppl
                        )
                        sd_im = sd_im + fac * (
                            dhi * nv * pl + yl_rr[ell] * nu_perp * ppl
                        )
                        pp_m1 = ppl
                    if ell >= 2:
                        p_m2 = p_m1
                        p_m1 = pl
                if has_chg != 0:
                    qr = charges_re[j]
                    qi = charges_im[j] if has_chg_im != 0 else 0.0
                    acc_re = acc_re + qr * (-sm_im) - qi * sm_re
                    acc_im = acc_im + qr * sm_re + qi * (-sm_im)
                if has_dip != 0:
                    dr = dipoles_re[j]
                    di = dipoles_im[j] if has_dip_im != 0 else 0.0
                    acc_re = acc_re + dr * (-sd_im) - di * sd_re
                    acc_im = acc_im + dr * sd_re + di * (-sd_im)
            out_re[it] = pref * acc_re
            out_im[it] = pref * acc_im


@kernel(non_polyhedral=True)
def ts_auto_zonal_scalar_3d_knl(
    order: Int,
    n_panels: Int,
    n_r: Int,
    n_rr: Int,
    r_max: Real,
    has_chg: Int,
    has_dip: Int,
    use_src_off: Int,
    n_src_shared: Int,
    panel_edges: Arr[Fin[_n_pe], Real],  # pyright: ignore
    coeffs: Arr[Fin[_n_cf], Real],  # pyright: ignore
    dcoeffs_dr: Arr[Fin[_n_dcf], Real],  # pyright: ignore
    centers: Arr[Fin[_nb], Fin[3], Real],  # pyright: ignore
    sources: Arr[Fin[_ns], Fin[3], Real],  # pyright: ignore
    charges: Arr[Fin[_n_chg], Real],  # pyright: ignore
    normals: Arr[Fin[_n_nrm], Fin[3], Real],  # pyright: ignore
    dipoles: Arr[Fin[_n_dip], Real],  # pyright: ignore
    src_offsets: Arr[Fin[_n_soff], np.int32],  # pyright: ignore
    targets: Arr[Fin[_nt], Fin[3], Real],  # pyright: ignore
    tgt_offsets: Arr[Fin[_nb + 1], np.int32],  # pyright: ignore
    out: Arr[Fin[_nt], Real],  # pyright: ignore
) -> None:
    """Target-specific O(p) piecewise-Chebyshev automatic scalar zonal evaluator."""
    n_l = order + 1
    stride_l = n_r * n_rr
    stride_k = n_l * stride_l
    a_stride_k = n_l * n_rr
    a_total = n_panels * a_stride_k
    da_total = a_total if has_dip != 0 else 1
    for b in Fin[_nb]:
        cx = centers[b, 0]
        cy = centers[b, 1]
        cz = centers[b, 2]
        s0 = int(src_offsets[b]) if use_src_off != 0 else 0
        s1 = int(src_offsets[b + 1]) if use_src_off != 0 else n_src_shared
        t0 = int(tgt_offsets[b])
        t1 = int(tgt_offsets[b + 1])
        a_tab = local_scratch((a_total,), Real)
        da_tab = local_scratch((da_total,), Real)
        t_r = local_scratch((n_r,), Real)
        t_rr = local_scratch((n_rr,), Real)
        p_idx = local_scratch((1,), Int)
        for it in range(t0, t1):
            ux = targets[it, 0] - cx
            uy = targets[it, 1] - cy
            uz = targets[it, 2] - cz
            r = sqrt(ux * ux + uy * uy + uz * uz)
            inv_r = (1.0 / r) if (r > 1e-15) else 0.0
            uhx = ux * inv_r
            uhy = uy * inv_r
            uhz = uz * inv_r
            cheb_basis_knl((2.0 * r / r_max) - 1.0, n_r, t_r)
            for k in range(n_panels):
                for ell in range(n_l):
                    c_off = k * stride_k + ell * stride_l
                    a_off = k * a_stride_k + ell * n_rr
                    for bb in range(n_rr):
                        s = 0.0
                        for a in range(n_r):
                            s = s + coeffs[c_off + a * n_rr + bb] * t_r[a]
                        a_tab[a_off + bb] = s
                    if has_dip != 0:
                        for bb in range(n_rr):
                            ds = 0.0
                            for a in range(n_r):
                                ds = ds + dcoeffs_dr[c_off + a * n_rr + bb] * t_r[a]
                            da_tab[a_off + bb] = ds
            acc = 0.0
            for j in range(s0, s1):
                vx = sources[j, 0] - cx
                vy = sources[j, 1] - cy
                vz = sources[j, 2] - cz
                rr = sqrt(vx * vx + vy * vy + vz * vz)
                inv_rr = 1.0 / rr
                vhx = vx * inv_rr
                vhy = vy * inv_rr
                vhz = vz * inv_rr
                t = uhx * vhx + uhy * vhy + uhz * vhz
                cheb_panel_basis_knl(rr, n_panels, n_rr, panel_edges, t_rr, p_idx)
                p_base = p_idx[0] * a_stride_k
                p_m2 = 1.0
                p_m1 = t
                pp_m1 = 0.0
                sum_m = 0.0
                sum_d = 0.0
                nv = 0.0
                nu_perp = 0.0
                if has_dip != 0:
                    nx = normals[j, 0]
                    ny = normals[j, 1]
                    nz = normals[j, 2]
                    nv = nx * vhx + ny * vhy + nz * vhz
                    nu_perp = (nx * uhx + ny * uhy + nz * uhz - t * nv) * inv_rr
                for ell in range(n_l):
                    if ell == 0:
                        pl = 1.0
                    elif ell == 1:
                        pl = t
                    else:
                        pl = (
                            float(2 * ell - 1) * t * p_m1 - float(ell - 1) * p_m2
                        ) / float(ell)
                    row_off = p_base + ell * n_rr
                    gl = 0.0
                    for bb in range(n_rr):
                        gl = gl + a_tab[row_off + bb] * t_rr[bb]
                    sum_m = sum_m + gl * pl
                    if has_dip != 0:
                        if ell == 0:
                            ppl = 0.0
                        elif ell == 1:
                            ppl = 1.0
                        else:
                            ppl = t * pp_m1 + float(ell) * p_m1
                        dgl = 0.0
                        for bb in range(n_rr):
                            dgl = dgl + da_tab[row_off + bb] * t_rr[bb]
                        sum_d = sum_d + dgl * nv * pl + gl * nu_perp * ppl
                        pp_m1 = ppl
                    if ell >= 2:
                        p_m2 = p_m1
                        p_m1 = pl
                acc = (
                    acc
                    + ((charges[j] * sum_m) if has_chg != 0 else 0.0)
                    + ((dipoles[j] * sum_d) if has_dip != 0 else 0.0)
                )
            out[it] = acc


@kernel(non_polyhedral=True)
def ts_auto_zonal_vector_3d_knl(
    order: Int,
    n_panels: Int,
    n_r: Int,
    n_rr: Int,
    r_max: Real,
    use_src_off: Int,
    n_src_shared: Int,
    panel_edges: Arr[Fin[_n_pe], Real],  # pyright: ignore
    coeffs: Arr[Fin[_n_cf], Real],  # pyright: ignore
    centers: Arr[Fin[_nb], Fin[3], Real],  # pyright: ignore
    sources: Arr[Fin[_ns], Fin[3], Real],  # pyright: ignore
    forces: Arr[Fin[_ns], Fin[3], Real],  # pyright: ignore
    src_offsets: Arr[Fin[_n_soff], np.int32],  # pyright: ignore
    targets: Arr[Fin[_nt], Fin[3], Real],  # pyright: ignore
    tgt_offsets: Arr[Fin[_nb + 1], np.int32],  # pyright: ignore
    out: Arr[Fin[_nt], Fin[3], Real],  # pyright: ignore
) -> None:
    """Target-specific O(p) 3x3 5-invariant automatic vector zonal evaluator."""
    n_l = order + 1
    stride_l = n_r * n_rr
    stride_k = n_l * stride_l
    stride_inv = n_panels * stride_k
    a_stride_k = n_l * n_rr
    a_stride_inv = n_panels * a_stride_k
    for b in Fin[_nb]:
        cx = centers[b, 0]
        cy = centers[b, 1]
        cz = centers[b, 2]
        s0 = int(src_offsets[b]) if use_src_off != 0 else 0
        s1 = int(src_offsets[b + 1]) if use_src_off != 0 else n_src_shared
        t0 = int(tgt_offsets[b])
        t1 = int(tgt_offsets[b + 1])
        a_tab = local_scratch((5 * a_stride_inv,), Real)
        t_r = local_scratch((n_r,), Real)
        t_rr = local_scratch((n_rr,), Real)
        al = local_scratch((5,), Real)
        p_idx = local_scratch((1,), Int)
        for it in range(t0, t1):
            ux = targets[it, 0] - cx
            uy = targets[it, 1] - cy
            uz = targets[it, 2] - cz
            r = sqrt(ux * ux + uy * uy + uz * uz)
            inv_r = (1.0 / r) if (r > 1e-15) else 0.0
            uhx = ux * inv_r
            uhy = uy * inv_r
            uhz = uz * inv_r
            cheb_basis_knl((2.0 * r / r_max) - 1.0, n_r, t_r)
            for inv in range(5):
                for k in range(n_panels):
                    for ell in range(n_l):
                        c_off = inv * stride_inv + k * stride_k + ell * stride_l
                        a_off = inv * a_stride_inv + k * a_stride_k + ell * n_rr
                        for bb in range(n_rr):
                            s = 0.0
                            for a in range(n_r):
                                s = s + coeffs[c_off + a * n_rr + bb] * t_r[a]
                            a_tab[a_off + bb] = s
            ox = 0.0
            oy = 0.0
            oz = 0.0
            for j in range(s0, s1):
                vx = sources[j, 0] - cx
                vy = sources[j, 1] - cy
                vz = sources[j, 2] - cz
                fx = forces[j, 0]
                fy = forces[j, 1]
                fz = forces[j, 2]
                rr = sqrt(vx * vx + vy * vy + vz * vz)
                inv_rr = 1.0 / rr
                vhx = vx * inv_rr
                vhy = vy * inv_rr
                vhz = vz * inv_rr
                t = uhx * vhx + uhy * vhy + uhz * vhz
                cheb_panel_basis_knl(rr, n_panels, n_rr, panel_edges, t_rr, p_idx)
                lo = p_idx[0]
                p_m2 = 1.0
                p_m1 = t
                for inv in range(5):
                    al[inv] = 0.0
                for ell in range(n_l):
                    if ell == 0:
                        pl = 1.0
                    elif ell == 1:
                        pl = t
                    else:
                        pl = (
                            float(2 * ell - 1) * t * p_m1 - float(ell - 1) * p_m2
                        ) / float(ell)
                    for inv in range(5):
                        row_off = inv * a_stride_inv + lo * a_stride_k + ell * n_rr
                        gl = 0.0
                        for bb in range(n_rr):
                            gl = gl + a_tab[row_off + bb] * t_rr[bb]
                        al[inv] = al[inv] + gl * pl
                    if ell >= 2:
                        p_m2 = p_m1
                        p_m1 = pl
                uf = uhx * fx + uhy * fy + uhz * fz
                vf = vhx * fx + vhy * fy + vhz * fz
                cu = al[1] * uf + al[3] * vf
                cv = al[4] * uf + al[2] * vf
                ox = ox + al[0] * fx + cu * uhx + cv * vhx
                oy = oy + al[0] * fy + cu * uhy + cv * vhy
                oz = oz + al[0] * fz + cu * uhz + cv * vhz
            out[it, 0] = ox
            out[it, 1] = oy
            out[it, 2] = oz
