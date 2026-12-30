# SPDX-License-Identifier: MIT
"""Checked non-polyhedral Shared-Ball O(p^2) Loopty kernels.

Replaces the 7 raw C99 shared-ball functions (``sb_laplace_3d``,
``sb_yukawa_3d``, ``sb_helmholtz_3d``, ``sb_biharmonic_3d``,
``sb_elasticity_3d``, ``sb_fractional_laplacian_3d``,
``sb_auto_zonal_scalar_3d``) with verified ``@kernel(non_polyhedral=True)``
implementations using ``local_scratch`` (automatically thread-hoisted under
OpenMP), checked solid-harmonic/Hessian and Bessel/Yukawa sub-kernels, and
``while`` binary-search panel lookup.
"""

from __future__ import annotations

import numpy as np
from loopty import Arr, Fin, Int, Real, dims, kernel, local_scratch
from loopty.math import exp, pow, sqrt

from volumential.fmm._universal_ts_kernels._helpers import (
    eval_solid_harmonics_hess_knl,
    eval_solid_harmonics_knl,
    spherical_jn_all_knl,
    spherical_yn_all_knl,
    yukawa_target_ratios_knl,
)


(
    _nb,
    _ns,
    _nt,
    _n_chg,
    _n_nrm,
    _n_dip,
    _n_soff,
    _n_gamma,
    _n_pe,
    _n_rk,
    _n_su,
    _n_sv,
    _n_sdv,
) = dims(
    "nb ns nt n_chg n_nrm n_dip n_soff n_gamma n_pe n_rk n_su n_sv n_sdv"
)


@kernel(non_polyhedral=True)
def sb_laplace_3d_knl(
    order: Int,
    has_chg: Int,
    has_dip: Int,
    use_src_off: Int,
    n_src_shared: Int,
    use_aniso: Int,
    m00: Real,
    m01: Real,
    m02: Real,
    m10: Real,
    m11: Real,
    m12: Real,
    m20: Real,
    m21: Real,
    m22: Real,
    prefactor: Real,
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
    """Shared-ball O(p^2) 3D Laplace and anisotropic-diffusion evaluator."""
    stride = order + 1
    n_modes = stride * stride
    g_sz = n_modes if has_dip != 0 else 1

    for b in Fin[_nb]:
        cx = centers[b, 0]
        cy = centers[b, 1]
        cz = centers[b, 2]
        s0 = int(src_offsets[b]) if use_src_off != 0 else 0
        s1 = int(src_offsets[b + 1]) if use_src_off != 0 else n_src_shared
        t0 = int(tgt_offsets[b])
        t1 = int(tgt_offsets[b + 1])

        loc = local_scratch((n_modes,), Real)
        ar = local_scratch((n_modes,), Real)
        ai = local_scratch((n_modes,), Real)
        phi = local_scratch((n_modes,), Real)
        gx = local_scratch((g_sz,), Real)
        gy = local_scratch((g_sz,), Real)
        gz = local_scratch((g_sz,), Real)

        for idx in range(n_modes):
            loc[idx] = 0.0

        for j in range(s0, s1):
            vx0 = sources[j, 0] - cx
            vy0 = sources[j, 1] - cy
            vz0 = sources[j, 2] - cz
            vx = (m00 * vx0 + m01 * vy0 + m02 * vz0) if use_aniso != 0 else vx0
            vy = (m10 * vx0 + m11 * vy0 + m12 * vz0) if use_aniso != 0 else vy0
            vz = (m20 * vx0 + m21 * vy0 + m22 * vz0) if use_aniso != 0 else vz0
            rr2 = vx * vx + vy * vy + vz * vz
            inv_rr2 = 1.0 / rr2
            inv_rr = sqrt(inv_rr2)
            vhx = vx * inv_rr
            vhy = vy * inv_rr
            vhz = vz * inv_rr
            eval_solid_harmonics_knl(
                vhx, vhy, vhz, order, has_dip, ar, ai, phi, gx, gy, gz
            )

            qj = charges[j] if has_chg != 0 else 0.0
            dj = dipoles[j] if has_dip != 0 else 0.0
            nx = 0.0
            ny = 0.0
            nz = 0.0
            nv_hat = 0.0
            if has_dip != 0:
                nx0 = normals[j, 0]
                ny0 = normals[j, 1]
                nz0 = normals[j, 2]
                nx = (
                    m00 * nx0 + m01 * ny0 + m02 * nz0
                    if use_aniso != 0
                    else nx0
                )
                ny = (
                    m10 * nx0 + m11 * ny0 + m12 * nz0
                    if use_aniso != 0
                    else ny0
                )
                nz = (
                    m20 * nx0 + m21 * ny0 + m22 * nz0
                    if use_aniso != 0
                    else nz0
                )
                nv_hat = nx * vhx + ny * vhy + nz * vhz

            inv_rr_lp1 = inv_rr
            for ell in range(order + 1):
                i0 = ell * ell
                i1 = (ell + 1) * (ell + 1)
                inv_rr_lp2 = inv_rr_lp1 * inv_rr
                for idx in range(i0, i1):
                    contrib = qj * inv_rr_lp1 * phi[idx]
                    if has_dip != 0:
                        n_grad = (
                            nx * gx[idx] + ny * gy[idx] + nz * gz[idx]
                        )
                        d_val = inv_rr_lp2 * (
                            n_grad - float(2 * ell + 1) * nv_hat * phi[idx]
                        )
                        contrib = contrib + dj * d_val
                    loc[idx] = loc[idx] + contrib
                inv_rr_lp1 = inv_rr_lp2

        for it in range(t0, t1):
            ux0 = targets[it, 0] - cx
            uy0 = targets[it, 1] - cy
            uz0 = targets[it, 2] - cz
            ux = (m00 * ux0 + m01 * uy0 + m02 * uz0) if use_aniso != 0 else ux0
            uy = (m10 * ux0 + m11 * uy0 + m12 * uz0) if use_aniso != 0 else uy0
            uz = (m20 * ux0 + m21 * uy0 + m22 * uz0) if use_aniso != 0 else uz0
            eval_solid_harmonics_knl(
                ux, uy, uz, order, 0, ar, ai, phi, gx, gy, gz
            )
            acc = 0.0
            for idx in range(n_modes):
                acc = acc + phi[idx] * loc[idx]
            out[it] = prefactor * acc


@kernel(non_polyhedral=True)
def sb_yukawa_3d_knl(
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
    """Shared-ball O(p^2) 3D Yukawa and advection-diffusion evaluator."""
    inv_4pi = 0.0795774715459476678844418816862571810
    stride = order + 1
    n_modes = stride * stride
    g_sz = n_modes if has_dip != 0 else 1

    for b in Fin[_nb]:
        cx = centers[b, 0]
        cy = centers[b, 1]
        cz = centers[b, 2]
        s0 = int(src_offsets[b]) if use_src_off != 0 else 0
        s1 = int(src_offsets[b + 1]) if use_src_off != 0 else n_src_shared
        t0 = int(tgt_offsets[b])
        t1 = int(tgt_offsets[b + 1])

        r_ref = 0.0
        for it in range(t0, t1):
            ux = targets[it, 0] - cx
            uy = targets[it, 1] - cy
            uz = targets[it, 2] - cz
            r = sqrt(ux * ux + uy * uy + uz * uz)
            r_ref = max(r_ref, r)
        if r_ref < 1e-6:
            r_ref = 0.25

        r_rat_ref = local_scratch((68,), Real)
        r_rat_u = local_scratch((68,), Real)
        i0_arr = local_scratch((1,), Real)
        yukawa_target_ratios_knl(kappa * r_ref, order, r_rat_ref, i0_arr)
        i0_bar_ref = i0_arr[0]

        loc = local_scratch((n_modes,), Real)
        ar = local_scratch((n_modes,), Real)
        ai = local_scratch((n_modes,), Real)
        phi = local_scratch((n_modes,), Real)
        gx = local_scratch((g_sz,), Real)
        gy = local_scratch((g_sz,), Real)
        gz = local_scratch((g_sz,), Real)

        for idx in range(n_modes):
            loc[idx] = 0.0

        for j in range(s0, s1):
            vx = sources[j, 0] - cx
            vy = sources[j, 1] - cy
            vz = sources[j, 2] - cz
            rr = sqrt(vx * vx + vy * vy + vz * vz)
            inv_rr = 1.0 / rr
            vhx = vx * inv_rr
            vhy = vy * inv_rr
            vhz = vz * inv_rr
            eval_solid_harmonics_knl(
                vhx, vhy, vhz, order, has_dip, ar, ai, phi, gx, gy, gz
            )

            gauge_v = (
                exp(-(bx * vx + by * vy + bz * vz)) if has_drift != 0 else 1.0
            )
            qj = charges[j] if has_chg != 0 else 0.0
            dj = dipoles[j] if has_dip != 0 else 0.0
            nx = 0.0
            ny = 0.0
            nz = 0.0
            nv_hat = 0.0
            bn = 0.0
            if has_dip != 0:
                nx = normals[j, 0]
                ny = normals[j, 1]
                nz = normals[j, 2]
                nv_hat = nx * vhx + ny * vhy + nz * vhz
                bn = (bx * nx + by * ny + bz * nz) if has_drift != 0 else 0.0

            zz = kappa * rr
            inv_zz = 1.0 / zz
            w_l = i0_bar_ref * inv_zz * exp(-kappa * (rr - r_ref))
            q_curr = 1.0 + inv_zz

            for ell in range(order + 1):
                if ell > 0:
                    w_l = w_l * r_rat_ref[ell] * q_curr
                    q_curr = float(2 * ell + 1) * inv_zz + 1.0 / q_curr
                c_l = float(2 * ell + 1) * w_l * gauge_v
                i0 = ell * ell
                i1 = (ell + 1) * (ell + 1)
                for idx in range(i0, i1):
                    contrib = qj * c_l * phi[idx]
                    if has_dip != 0:
                        n_grad = (
                            nx * gx[idx] + ny * gy[idx] + nz * gz[idx]
                        )
                        d_val = c_l * (
                            (-kappa * q_curr * nv_hat - bn) * phi[idx]
                            + inv_rr * n_grad
                        )
                        contrib = contrib + dj * d_val
                    loc[idx] = loc[idx] + contrib

        for it in range(t0, t1):
            ux = targets[it, 0] - cx
            uy = targets[it, 1] - cy
            uz = targets[it, 2] - cz
            r = sqrt(ux * ux + uy * uy + uz * uz)
            inv_r = (1.0 / r) if (r > 1e-15) else 0.0
            uhx = ux * inv_r
            uhy = uy * inv_r
            uhz = uz * inv_r
            gauge_u = exp(bx * ux + by * uy + bz * uz) if has_drift != 0 else 1.0
            yukawa_target_ratios_knl(kappa * r, order, r_rat_u, i0_arr)
            i0_bar_u = i0_arr[0]
            if r > 1e-15:
                eval_solid_harmonics_knl(
                    uhx, uhy, uhz, order, 0, ar, ai, phi, gx, gy, gz
                )
            else:
                phi[0] = 1.0
                for idx in range(1, n_modes):
                    phi[idx] = 0.0

            sc = (i0_bar_u / i0_bar_ref) * exp(kappa * (r - r_ref))
            acc = sc * phi[0] * loc[0]
            for ell in range(1, order + 1):
                sc = (
                    sc * (r_rat_u[ell] / r_rat_ref[ell])
                    if r_rat_ref[ell] > 0.0
                    else 0.0
                )
                i0 = ell * ell
                i1 = (ell + 1) * (ell + 1)
                s_l = 0.0
                for idx in range(i0, i1):
                    s_l = s_l + phi[idx] * loc[idx]
                acc = acc + sc * s_l
            out[it] = (kappa * inv_4pi) * gauge_u * acc


@kernel(non_polyhedral=True)
def sb_helmholtz_3d_knl(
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
    """Shared-ball O(p^2) 3D complex Helmholtz evaluator."""
    inv_4pi = 0.0795774715459476678844418816862571810
    stride = order + 1
    n_modes = stride * stride
    g_sz = n_modes if has_dip != 0 else 1
    p_src = (order + 1) if has_dip != 0 else order
    pref = wavenumber * inv_4pi

    for b in Fin[_nb]:
        cx = centers[b, 0]
        cy = centers[b, 1]
        cz = centers[b, 2]
        s0 = int(src_offsets[b]) if use_src_off != 0 else 0
        s1 = int(src_offsets[b + 1]) if use_src_off != 0 else n_src_shared
        t0 = int(tgt_offsets[b])
        t1 = int(tgt_offsets[b + 1])

        r_ref = 0.0
        for it in range(t0, t1):
            ux = targets[it, 0] - cx
            uy = targets[it, 1] - cy
            uz = targets[it, 2] - cz
            r = sqrt(ux * ux + uy * uy + uz * uz)
            r_ref = max(r_ref, r)
        if r_ref < 1e-6:
            r_ref = 0.25

        scale_l = local_scratch((68,), Real)
        scale_l[0] = 1.0
        kr_ref = wavenumber * r_ref
        for ell in range(1, order + 1):
            scale_l[ell] = scale_l[ell - 1] * kr_ref / float(2 * ell + 1)

        loc_re = local_scratch((n_modes,), Real)
        loc_im = local_scratch((n_modes,), Real)
        ar = local_scratch((n_modes,), Real)
        ai = local_scratch((n_modes,), Real)
        phi = local_scratch((n_modes,), Real)
        gx = local_scratch((g_sz,), Real)
        gy = local_scratch((g_sz,), Real)
        gz = local_scratch((g_sz,), Real)
        jl_rr = local_scratch((68,), Real)
        yl_rr = local_scratch((68,), Real)
        jl_r = local_scratch((68,), Real)

        for idx in range(n_modes):
            loc_re[idx] = 0.0
            loc_im[idx] = 0.0

        for j in range(s0, s1):
            vx = sources[j, 0] - cx
            vy = sources[j, 1] - cy
            vz = sources[j, 2] - cz
            rr = sqrt(vx * vx + vy * vy + vz * vz)
            inv_rr = 1.0 / rr
            vhx = vx * inv_rr
            vhy = vy * inv_rr
            vhz = vz * inv_rr
            eval_solid_harmonics_knl(
                vhx, vhy, vhz, order, has_dip, ar, ai, phi, gx, gy, gz
            )

            zz = wavenumber * rr
            spherical_jn_all_knl(zz, p_src, jl_rr)
            spherical_yn_all_knl(zz, p_src, yl_rr)

            qr = charges_re[j] if has_chg != 0 else 0.0
            qi = charges_im[j] if (has_chg != 0 and has_chg_im != 0) else 0.0
            dr = dipoles_re[j] if has_dip != 0 else 0.0
            di = dipoles_im[j] if (has_dip != 0 and has_dip_im != 0) else 0.0
            nx = 0.0
            ny = 0.0
            nz = 0.0
            nv_hat = 0.0
            if has_dip != 0:
                nx = normals[j, 0]
                ny = normals[j, 1]
                nz = normals[j, 2]
                nv_hat = nx * vhx + ny * vhy + nz * vhz

            for ell in range(order + 1):
                fac = float(2 * ell + 1) * scale_l[ell]
                hr = fac * jl_rr[ell]
                hi = fac * yl_rr[ell]
                dhr = (-wavenumber * fac * jl_rr[ell + 1]) if has_dip != 0 else 0.0
                dhi = (-wavenumber * fac * yl_rr[ell + 1]) if has_dip != 0 else 0.0
                i0 = ell * ell
                i1 = (ell + 1) * (ell + 1)
                for idx in range(i0, i1):
                    vr = hr * phi[idx]
                    vi = hi * phi[idx]
                    cr = qr * vr - qi * vi
                    ci = qr * vi + qi * vr
                    if has_dip != 0:
                        n_grad = (
                            nx * gx[idx] + ny * gy[idx] + nz * gz[idx]
                        )
                        dvr = dhr * nv_hat * phi[idx] + hr * inv_rr * n_grad
                        dvi = dhi * nv_hat * phi[idx] + hi * inv_rr * n_grad
                        cr = cr + dr * dvr - di * dvi
                        ci = ci + dr * dvi + di * dvr
                    loc_re[idx] = loc_re[idx] + cr
                    loc_im[idx] = loc_im[idx] + ci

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
            if r > 1e-15:
                eval_solid_harmonics_knl(
                    uhx, uhy, uhz, order, 0, ar, ai, phi, gx, gy, gz
                )
            else:
                phi[0] = 1.0
                for idx in range(1, n_modes):
                    phi[idx] = 0.0
            sm_re = 0.0
            sm_im = 0.0
            for ell in range(order + 1):
                sc = jl_r[ell] / scale_l[ell]
                i0 = ell * ell
                i1 = (ell + 1) * (ell + 1)
                lr = 0.0
                li = 0.0
                for idx in range(i0, i1):
                    lr = lr + phi[idx] * loc_re[idx]
                    li = li + phi[idx] * loc_im[idx]
                sm_re = sm_re + sc * lr
                sm_im = sm_im + sc * li
            out_re[it] = pref * (-sm_im)
            out_im[it] = pref * sm_re


@kernel(non_polyhedral=True)
def sb_biharmonic_3d_knl(
    order: Int,
    has_chg: Int,
    has_dip: Int,
    use_src_off: Int,
    n_src_shared: Int,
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
    """Shared-ball O(p^2) 3D biharmonic 2-mode Almansi evaluator."""
    inv_8pi = 0.0397887357729738339422209408431285905
    stride = order + 1
    n_modes = stride * stride
    g_sz = n_modes if has_dip != 0 else 1

    for b in Fin[_nb]:
        cx = centers[b, 0]
        cy = centers[b, 1]
        cz = centers[b, 2]
        s0 = int(src_offsets[b]) if use_src_off != 0 else 0
        s1 = int(src_offsets[b + 1]) if use_src_off != 0 else n_src_shared
        t0 = int(tgt_offsets[b])
        t1 = int(tgt_offsets[b + 1])

        loc1 = local_scratch((n_modes,), Real)
        loc2 = local_scratch((n_modes,), Real)
        ar = local_scratch((n_modes,), Real)
        ai = local_scratch((n_modes,), Real)
        phi = local_scratch((n_modes,), Real)
        gx = local_scratch((g_sz,), Real)
        gy = local_scratch((g_sz,), Real)
        gz = local_scratch((g_sz,), Real)

        for idx in range(n_modes):
            loc1[idx] = 0.0
            loc2[idx] = 0.0

        for j in range(s0, s1):
            vx = sources[j, 0] - cx
            vy = sources[j, 1] - cy
            vz = sources[j, 2] - cz
            rr = sqrt(vx * vx + vy * vy + vz * vz)
            inv_rr = 1.0 / rr
            vhx = vx * inv_rr
            vhy = vy * inv_rr
            vhz = vz * inv_rr
            eval_solid_harmonics_knl(
                vhx, vhy, vhz, order, has_dip, ar, ai, phi, gx, gy, gz
            )

            qj = charges[j] if has_chg != 0 else 0.0
            dj = dipoles[j] if has_dip != 0 else 0.0
            nx = 0.0
            ny = 0.0
            nz = 0.0
            nv_hat = 0.0
            if has_dip != 0:
                nx = normals[j, 0]
                ny = normals[j, 1]
                nz = normals[j, 2]
                nv_hat = nx * vhx + ny * vhy + nz * vhz

            inv_rr_lp1 = inv_rr
            inv_rr_lm1 = rr
            for ell in range(order + 1):
                c_hi = 1.0 / float(2 * ell + 3)
                c_lo = -1.0 / float(2 * ell - 1)
                i0 = ell * ell
                i1 = (ell + 1) * (ell + 1)
                for idx in range(i0, i1):
                    p_val = phi[idx]
                    v1 = qj * inv_rr_lp1 * p_val
                    v2 = qj * inv_rr_lm1 * p_val
                    if has_dip != 0:
                        n_grad = (
                            nx * gx[idx] + ny * gy[idx] + nz * gz[idx]
                        )
                        v1 = v1 + dj * (inv_rr_lp1 * inv_rr) * (
                            n_grad - float(2 * ell + 1) * nv_hat * p_val
                        )
                        v2 = v2 + dj * (inv_rr_lm1 * inv_rr) * (
                            n_grad - float(2 * ell - 1) * nv_hat * p_val
                        )
                    loc1[idx] = loc1[idx] + c_hi * v1
                    loc2[idx] = loc2[idx] + c_lo * v2
                inv_rr_lm1 = inv_rr_lm1 * inv_rr
                inv_rr_lp1 = inv_rr_lp1 * inv_rr

        for it in range(t0, t1):
            ux = targets[it, 0] - cx
            uy = targets[it, 1] - cy
            uz = targets[it, 2] - cz
            r2 = ux * ux + uy * uy + uz * uz
            eval_solid_harmonics_knl(
                ux, uy, uz, order, 0, ar, ai, phi, gx, gy, gz
            )
            s1_acc = 0.0
            s2_acc = 0.0
            for idx in range(n_modes):
                s1_acc = s1_acc + phi[idx] * loc1[idx]
                s2_acc = s2_acc + phi[idx] * loc2[idx]
            out[it] = -inv_8pi * (r2 * s1_acc + s2_acc)


@kernel(non_polyhedral=True)
def sb_elasticity_3d_knl(
    order: Int,
    c1: Real,
    c2: Real,
    use_src_off: Int,
    n_src_shared: Int,
    centers: Arr[Fin[_nb], Fin[3], Real],  # pyright: ignore
    sources: Arr[Fin[_ns], Fin[3], Real],  # pyright: ignore
    forces: Arr[Fin[_ns], Fin[3], Real],  # pyright: ignore
    src_offsets: Arr[Fin[_n_soff], np.int32],  # pyright: ignore
    targets: Arr[Fin[_nt], Fin[3], Real],  # pyright: ignore
    tgt_offsets: Arr[Fin[_nb + 1], np.int32],  # pyright: ignore
    out: Arr[Fin[_nt], Fin[3], Real],  # pyright: ignore
) -> None:
    """Shared-ball O(p^2) 3D Stokeslet and Navier Kelvinlet evaluator."""
    p2 = order + 2
    n_modes_p = (order + 1) * (order + 1)
    n_modes_p2 = (p2 + 1) * (p2 + 1)
    c12 = c1 + c2

    for b in Fin[_nb]:
        cx = centers[b, 0]
        cy = centers[b, 1]
        cz = centers[b, 2]
        s0 = int(src_offsets[b]) if use_src_off != 0 else 0
        s1 = int(src_offsets[b + 1]) if use_src_off != 0 else n_src_shared
        t0 = int(tgt_offsets[b])
        t1 = int(tgt_offsets[b + 1])

        ma = local_scratch((3 * n_modes_p,), Real)
        ma_sc = local_scratch((3 * n_modes_p,), Real)
        mb_sc = local_scratch((3 * n_modes_p2,), Real)
        ar = local_scratch((n_modes_p2,), Real)
        ai = local_scratch((n_modes_p2,), Real)
        phi = local_scratch((n_modes_p2,), Real)
        gx = local_scratch((n_modes_p2,), Real)
        gy = local_scratch((n_modes_p2,), Real)
        gz = local_scratch((n_modes_p2,), Real)
        hxx = local_scratch((n_modes_p2,), Real)
        hxy = local_scratch((n_modes_p2,), Real)
        hxz = local_scratch((n_modes_p2,), Real)
        hyy = local_scratch((n_modes_p2,), Real)
        hyz = local_scratch((n_modes_p2,), Real)
        hzz = local_scratch((n_modes_p2,), Real)

        for idx in range(3 * n_modes_p):
            ma[idx] = 0.0
            ma_sc[idx] = 0.0
        for idx in range(3 * n_modes_p2):
            mb_sc[idx] = 0.0

        for j in range(s0, s1):
            vx = sources[j, 0] - cx
            vy = sources[j, 1] - cy
            vz = sources[j, 2] - cz
            fx = forces[j, 0]
            fy = forces[j, 1]
            fz = forces[j, 2]
            rr = sqrt(vx * vx + vy * vy + vz * vz)
            inv_rr = 1.0 / rr
            eval_solid_harmonics_knl(
                vx * inv_rr,
                vy * inv_rr,
                vz * inv_rr,
                p2,
                0,
                ar,
                ai,
                phi,
                gx,
                gy,
                gz,
            )

            inv_rr_lp1 = inv_rr
            inv_rr_lm1 = rr
            for ell in range(p2 + 1):
                i0 = ell * ell
                i1 = (ell + 1) * (ell + 1)
                if ell <= order:
                    w_sc = inv_rr_lp1 / float(2 * ell + 3)
                    for idx in range(i0, i1):
                        pval = phi[idx]
                        a_v = inv_rr_lp1 * pval
                        asc = w_sc * pval
                        ma[3 * idx] = ma[3 * idx] + a_v * fx
                        ma[3 * idx + 1] = ma[3 * idx + 1] + a_v * fy
                        ma[3 * idx + 2] = ma[3 * idx + 2] + a_v * fz
                        ma_sc[3 * idx] = ma_sc[3 * idx] + asc * fx
                        ma_sc[3 * idx + 1] = ma_sc[3 * idx + 1] + asc * fy
                        ma_sc[3 * idx + 2] = ma_sc[3 * idx + 2] + asc * fz
                if ell >= 2:
                    w_b = inv_rr_lm1 / float(2 * ell - 1)
                    for idx in range(i0, i1):
                        bval = w_b * phi[idx]
                        mb_sc[3 * idx] = mb_sc[3 * idx] + bval * fx
                        mb_sc[3 * idx + 1] = mb_sc[3 * idx + 1] + bval * fy
                        mb_sc[3 * idx + 2] = mb_sc[3 * idx + 2] + bval * fz
                inv_rr_lm1 = inv_rr_lm1 * inv_rr
                inv_rr_lp1 = inv_rr_lp1 * inv_rr

        for it in range(t0, t1):
            ux = targets[it, 0] - cx
            uy = targets[it, 1] - cy
            uz = targets[it, 2] - cz
            r2 = ux * ux + uy * uy + uz * uz
            eval_solid_harmonics_hess_knl(
                ux,
                uy,
                uz,
                p2,
                ar,
                ai,
                phi,
                gx,
                gy,
                gz,
                hxx,
                hxy,
                hxz,
                hyy,
                hyz,
                hzz,
            )

            fx_a = 0.0
            fy_a = 0.0
            fz_a = 0.0
            psi0 = 0.0
            psi1 = 0.0
            psi2 = 0.0
            gp00 = 0.0
            gp01 = 0.0
            gp02 = 0.0
            gp10 = 0.0
            gp11 = 0.0
            gp12 = 0.0
            gp20 = 0.0
            gp21 = 0.0
            gp22 = 0.0
            hr2_0 = 0.0
            hr2_1 = 0.0
            hr2_2 = 0.0
            hchi_0 = 0.0
            hchi_1 = 0.0
            hchi_2 = 0.0

            for idx in range(n_modes_p):
                pval = phi[idx]
                fx_a = fx_a + pval * ma[3 * idx]
                fy_a = fy_a + pval * ma[3 * idx + 1]
                fz_a = fz_a + pval * ma[3 * idx + 2]

                m0 = ma_sc[3 * idx]
                m1 = ma_sc[3 * idx + 1]
                m2 = ma_sc[3 * idx + 2]
                psi0 = psi0 + pval * m0
                psi1 = psi1 + pval * m1
                psi2 = psi2 + pval * m2

                g0 = gx[idx]
                g1 = gy[idx]
                g2 = gz[idx]
                gp00 = gp00 + g0 * m0
                gp01 = gp01 + g1 * m0
                gp02 = gp02 + g2 * m0
                gp10 = gp10 + g0 * m1
                gp11 = gp11 + g1 * m1
                gp12 = gp12 + g2 * m1
                gp20 = gp20 + g0 * m2
                gp21 = gp21 + g1 * m2
                gp22 = gp22 + g2 * m2

                hr2_0 = hr2_0 + hxx[idx] * m0 + hxy[idx] * m1 + hxz[idx] * m2
                hr2_1 = hr2_1 + hxy[idx] * m0 + hyy[idx] * m1 + hyz[idx] * m2
                hr2_2 = hr2_2 + hxz[idx] * m0 + hyz[idx] * m1 + hzz[idx] * m2

            for idx in range(4, n_modes_p2):
                m0 = mb_sc[3 * idx]
                m1 = mb_sc[3 * idx + 1]
                m2 = mb_sc[3 * idx + 2]
                hchi_0 = hchi_0 + hxx[idx] * m0 + hxy[idx] * m1 + hxz[idx] * m2
                hchi_1 = hchi_1 + hxy[idx] * m0 + hyy[idx] * m1 + hyz[idx] * m2
                hchi_2 = hchi_2 + hxz[idx] * m0 + hyz[idx] * m1 + hzz[idx] * m2

            div_psi = gp00 + gp11 + gp22
            u_dot_ga0 = ux * gp00 + uy * gp10 + uz * gp20
            u_dot_ga1 = ux * gp01 + uy * gp11 + uz * gp21
            u_dot_ga2 = ux * gp02 + uy * gp12 + uz * gp22

            out[it, 0] = c12 * fx_a - c2 * (
                2.0 * psi0
                + 2.0 * ux * div_psi
                + 2.0 * u_dot_ga0
                + r2 * hr2_0
                - hchi_0
            )
            out[it, 1] = c12 * fy_a - c2 * (
                2.0 * psi1
                + 2.0 * uy * div_psi
                + 2.0 * u_dot_ga1
                + r2 * hr2_1
                - hchi_1
            )
            out[it, 2] = c12 * fz_a - c2 * (
                2.0 * psi2
                + 2.0 * uz * div_psi
                + 2.0 * u_dot_ga2
                + r2 * hr2_2
                - hchi_2
            )


@kernel(non_polyhedral=True)
def sb_fractional_laplacian_3d_knl(
    order: Int,
    lam: Real,
    c_s: Real,
    has_chg: Int,
    has_dip: Int,
    use_src_off: Int,
    n_src_shared: Int,
    gamma_mat: Arr[Fin[_n_gamma], Real],  # pyright: ignore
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
    """Shared-ball O(p^3) Gegenbauer-to-Legendre fractional Laplacian evaluator."""
    n_l = order + 1
    n_modes = n_l * n_l
    n_jmax = order // 2 + 1
    g_sz = n_modes if has_dip != 0 else 1

    for b in Fin[_nb]:
        cx = centers[b, 0]
        cy = centers[b, 1]
        cz = centers[b, 2]
        s0 = int(src_offsets[b]) if use_src_off != 0 else 0
        s1 = int(src_offsets[b + 1]) if use_src_off != 0 else n_src_shared
        t0 = int(tgt_offsets[b])
        t1 = int(tgt_offsets[b + 1])

        loc = local_scratch((n_jmax * n_modes,), Real)
        ar = local_scratch((n_modes,), Real)
        ai = local_scratch((n_modes,), Real)
        phi = local_scratch((n_modes,), Real)
        gx = local_scratch((g_sz,), Real)
        gy = local_scratch((g_sz,), Real)
        gz = local_scratch((g_sz,), Real)

        for idx in range(n_jmax * n_modes):
            loc[idx] = 0.0

        for s in range(s0, s1):
            vx = sources[s, 0] - cx
            vy = sources[s, 1] - cy
            vz = sources[s, 2] - cz
            rr2 = vx * vx + vy * vy + vz * vz
            rr = sqrt(rr2)
            inv_rr = 1.0 / rr
            inv_rr2 = inv_rr * inv_rr
            vhx = vx * inv_rr
            vhy = vy * inv_rr
            vhz = vz * inv_rr
            eval_solid_harmonics_knl(
                vhx, vhy, vhz, order, has_dip, ar, ai, phi, gx, gy, gz
            )

            qj = charges[s] if has_chg != 0 else 0.0
            dj = dipoles[s] if has_dip != 0 else 0.0
            nx = 0.0
            ny = 0.0
            nz = 0.0
            nv_hat = 0.0
            if has_dip != 0:
                nx = normals[s, 0]
                ny = normals[s, 1]
                nz = normals[s, 2]
                nv_hat = nx * vhx + ny * vhy + nz * vhz

            r_base = pow(rr2, -lam)
            inv_rr_k = 1.0
            for k in range(order + 1):
                i0 = k * k
                i1 = (k + 1) * (k + 1)
                inv_rr_2j = 1.0
                j = 0
                while k + 2 * j <= order:
                    ell = k + 2 * j
                    gamma_v = gamma_mat[ell * n_l + k]
                    r_fac = gamma_v * r_base * inv_rr_k * inv_rr_2j
                    exp_pow = 2.0 * lam + float(2 * k + 2 * j)
                    l_off = j * n_modes
                    for idx in range(i0, i1):
                        pval = phi[idx]
                        contrib = qj * r_fac * pval
                        if has_dip != 0:
                            n_grad = (
                                nx * gx[idx] + ny * gy[idx] + nz * gz[idx]
                            )
                            contrib = contrib + dj * (r_fac * inv_rr) * (
                                n_grad - exp_pow * nv_hat * pval
                            )
                        loc[l_off + idx] = loc[l_off + idx] + contrib
                    inv_rr_2j = inv_rr_2j * inv_rr2
                    j = j + 1
                inv_rr_k = inv_rr_k * inv_rr

        for it in range(t0, t1):
            ux = targets[it, 0] - cx
            uy = targets[it, 1] - cy
            uz = targets[it, 2] - cz
            r2 = ux * ux + uy * uy + uz * uz
            eval_solid_harmonics_knl(
                ux, uy, uz, order, 0, ar, ai, phi, gx, gy, gz
            )

            acc = 0.0
            r2_pow = 1.0
            for j in range(n_jmax):
                k_max = order - 2 * j
                n_m = (k_max + 1) * (k_max + 1)
                l_off = j * n_modes
                sj = 0.0
                for idx in range(n_m):
                    sj = sj + phi[idx] * loc[l_off + idx]
                acc = acc + r2_pow * sj
                r2_pow = r2_pow * r2
            out[it] = c_s * acc


@kernel(non_polyhedral=True)
def sb_auto_zonal_scalar_3d_knl(
    order: Int,
    n_panels: Int,
    n_r: Int,
    n_rr: Int,
    max_rank: Int,
    r_max: Real,
    has_chg: Int,
    has_dip: Int,
    use_src_off: Int,
    n_src_shared: Int,
    panel_edges: Arr[Fin[_n_pe], Real],  # pyright: ignore
    svd_ranks: Arr[Fin[_n_rk], np.int32],  # pyright: ignore
    svd_u: Arr[Fin[_n_su], Real],  # pyright: ignore
    svd_v: Arr[Fin[_n_sv], Real],  # pyright: ignore
    svd_dv: Arr[Fin[_n_sdv], Real],  # pyright: ignore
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
    """Shared-ball O(p^2 * rank) separable SVD zonal scalar evaluator."""
    n_l = order + 1
    n_modes = n_l * n_l
    g_sz = n_modes if has_dip != 0 else 1

    for b in Fin[_nb]:
        cx = centers[b, 0]
        cy = centers[b, 1]
        cz = centers[b, 2]
        s0 = int(src_offsets[b]) if use_src_off != 0 else 0
        s1 = int(src_offsets[b + 1]) if use_src_off != 0 else n_src_shared
        t0 = int(tgt_offsets[b])
        t1 = int(tgt_offsets[b + 1])

        loc = local_scratch((max_rank * n_modes,), Real)
        ar = local_scratch((n_modes,), Real)
        ai = local_scratch((n_modes,), Real)
        phi = local_scratch((n_modes,), Real)
        gx = local_scratch((g_sz,), Real)
        gy = local_scratch((g_sz,), Real)
        gz = local_scratch((g_sz,), Real)
        t_r = local_scratch((n_r,), Real)
        t_rr = local_scratch((n_rr,), Real)

        for idx in range(max_rank * n_modes):
            loc[idx] = 0.0

        for j in range(s0, s1):
            vx = sources[j, 0] - cx
            vy = sources[j, 1] - cy
            vz = sources[j, 2] - cz
            rr = sqrt(vx * vx + vy * vy + vz * vz)
            inv_rr = 1.0 / rr
            vhx = vx * inv_rr
            vhy = vy * inv_rr
            vhz = vz * inv_rr
            eval_solid_harmonics_knl(
                vhx, vhy, vhz, order, has_dip, ar, ai, phi, gx, gy, gz
            )

            lo = 0
            hi = n_panels - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if rr > panel_edges[2 * mid + 1]:
                    lo = mid + 1
                else:
                    hi = mid
            ra = panel_edges[2 * lo]
            rb = panel_edges[2 * lo + 1]
            xrr = (2.0 * rr - (ra + rb)) / (rb - ra)
            t_rr[0] = 1.0
            if n_rr > 1:
                t_rr[1] = xrr
            for bb in range(2, n_rr):
                t_rr[bb] = 2.0 * xrr * t_rr[bb - 1] - t_rr[bb - 2]

            qj = charges[j] if has_chg != 0 else 0.0
            dj = dipoles[j] if has_dip != 0 else 0.0
            nx = 0.0
            ny = 0.0
            nz = 0.0
            nv_hat = 0.0
            if has_dip != 0:
                nx = normals[j, 0]
                ny = normals[j, 1]
                nz = normals[j, 2]
                nv_hat = nx * vhx + ny * vhy + nz * vhz

            for ell in range(order + 1):
                rk = int(svd_ranks[ell])
                i0 = ell * ell
                i1 = (ell + 1) * (ell + 1)
                for al in range(rk):
                    v_off = ((ell * max_rank + al) * n_panels + lo) * n_rr
                    v_val = 0.0
                    for bb in range(n_rr):
                        v_val = v_val + svd_v[v_off + bb] * t_rr[bb]
                    dv_val = 0.0
                    if has_dip != 0:
                        for bb in range(n_rr):
                            dv_val = dv_val + svd_dv[v_off + bb] * t_rr[bb]
                    l_off = al * n_modes
                    for idx in range(i0, i1):
                        pval = phi[idx]
                        contrib = qj * v_val * pval
                        if has_dip != 0:
                            n_grad = (
                                nx * gx[idx] + ny * gy[idx] + nz * gz[idx]
                            )
                            rad_d = (
                                (dv_val - float(ell) * v_val * inv_rr)
                                * nv_hat
                                * pval
                            )
                            contrib = contrib + dj * (
                                rad_d + (v_val * inv_rr) * n_grad
                            )
                        loc[l_off + idx] = loc[l_off + idx] + contrib

        for it in range(t0, t1):
            ux = targets[it, 0] - cx
            uy = targets[it, 1] - cy
            uz = targets[it, 2] - cz
            r = sqrt(ux * ux + uy * uy + uz * uz)
            inv_r = (1.0 / r) if (r > 1e-15) else 0.0
            if r > 1e-15:
                eval_solid_harmonics_knl(
                    ux * inv_r,
                    uy * inv_r,
                    uz * inv_r,
                    order,
                    0,
                    ar,
                    ai,
                    phi,
                    gx,
                    gy,
                    gz,
                )
            else:
                phi[0] = 1.0
                for idx in range(1, n_modes):
                    phi[idx] = 0.0
            xr = (2.0 * r / r_max) - 1.0
            t_r[0] = 1.0
            if n_r > 1:
                t_r[1] = xr
            for a in range(2, n_r):
                t_r[a] = 2.0 * xr * t_r[a - 1] - t_r[a - 2]

            acc = 0.0
            for ell in range(order + 1):
                rk = int(svd_ranks[ell])
                i0 = ell * ell
                i1 = (ell + 1) * (ell + 1)
                for al in range(rk):
                    u_off = (ell * max_rank + al) * n_r
                    u_val = 0.0
                    for a in range(n_r):
                        u_val = u_val + svd_u[u_off + a] * t_r[a]
                    l_off = al * n_modes
                    s_lm = 0.0
                    for idx in range(i0, i1):
                        s_lm = s_lm + phi[idx] * loc[l_off + idx]
                    acc = acc + u_val * s_lm
            out[it] = acc
