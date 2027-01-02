# SPDX-License-Identifier: MIT
"""Checked non-polyhedral Shared-Ball O(p^2) Loopty kernels."""

from __future__ import annotations

import numpy as np
from loopty import Arr, Const, Fin, Int, Real, dims, kernel, local_scratch
from loopty.math import exp, pow, sqrt

from volumential.fmm._bie_common.special_lir import (
    spherical_jn_sub,
    spherical_yn_sub,
)
from volumential.fmm._universal_ts_kernels._helpers import (
    cheb_panel_basis_knl,
    eval_solid_harmonics_hess_knl,
    eval_solid_harmonics_knl,
    sh_ring_accum_knl,
    yukawa_target_ratios_knl,
)


(
    _nb, _ns, _nt, _n_chg, _n_ci, _n_nrm, _n_dip, _n_di, _n_soff, _n_gamma,
    _n_pe, _n_rk, _n_su, _n_sv, _n_sdv,
) = dims(
    "nb ns nt n_chg n_ci n_nrm n_dip n_di n_soff n_gamma n_pe n_rk n_su n_sv n_sdv"
)

_INV_4PI: float = 0.0795774715459476678844418816862571810
_INV_8PI: float = 0.0397887357729738339422209408431285905


@kernel(non_polyhedral=True)
def sb_scalar_3d_knl(
    order: Int, n_src_shared: Int, p0: Real, p1: Real, n_panels: Int,
    n_r: Int, n_rr: Int, max_rank: Int,
    centers: Arr[Fin[_nb], Fin[3], Real],  # pyright: ignore
    sources: Arr[Fin[_ns], Fin[3], Real],  # pyright: ignore
    targets: Arr[Fin[_nt], Fin[3], Real],  # pyright: ignore
    tgt_offsets: Arr[Fin[_nb + 1], np.int32],  # pyright: ignore
    out: Arr[Fin[_nt], Real],  # pyright: ignore
    aux_vec: Arr[Fin[9], Real] | None = None,  # pyright: ignore
    gamma_mat: Arr[Fin[_n_gamma], Real] | None = None,  # pyright: ignore
    panel_edges: Arr[Fin[_n_pe], Real] | None = None,  # pyright: ignore
    svd_ranks: Arr[Fin[_n_rk], np.int32] | None = None,  # pyright: ignore
    svd_u: Arr[Fin[_n_su], Real] | None = None,  # pyright: ignore
    svd_v: Arr[Fin[_n_sv], Real] | None = None,  # pyright: ignore
    svd_dv: Arr[Fin[_n_sdv], Real] | None = None,  # pyright: ignore
    charges: Arr[Fin[_n_chg], Real] | None = None,  # pyright: ignore
    normals: Arr[Fin[_n_nrm], Fin[3], Real] | None = None,  # pyright: ignore
    dipoles: Arr[Fin[_n_dip], Real] | None = None,  # pyright: ignore
    src_offsets: Arr[Fin[_n_soff], np.int32] | None = None,  # pyright: ignore
    *,
    kind: Const[int] = 0,  # pyright: ignore
) -> None:
    """Unified shared-ball O(p^2) real scalar evaluator (kind 0..4)."""
    n_l = order + 1
    n_modes, n_jmax = n_l * n_l, order // 2 + 1
    has_dip_i = 1 if (normals is not None and dipoles is not None) else 0
    g_sz = n_modes if (normals is not None and dipoles is not None) else 1
    n_loc = (
        n_modes if (kind == 0 or kind == 2)  # noqa: PLR1714
        else (2 * n_modes if kind == 1
              else (n_jmax * n_modes if kind == 3 else max_rank * n_modes))
    )
    for b in Fin[_nb]:
        cx, cy, cz = centers[b, 0], centers[b, 1], centers[b, 2]
        s0 = int(src_offsets[b]) if src_offsets is not None else 0
        s1 = int(src_offsets[b + 1]) if src_offsets is not None else n_src_shared
        t0, t1 = int(tgt_offsets[b]), int(tgt_offsets[b + 1])
        loc = local_scratch((n_loc,), Real)
        ar = local_scratch((n_modes,), Real)
        ai = local_scratch((n_modes,), Real)
        phi = local_scratch((n_modes,), Real)
        gx = local_scratch((g_sz,), Real)
        gy = local_scratch((g_sz,), Real)
        gz = local_scratch((g_sz,), Real)
        r_rat_ref = local_scratch((68 if kind == 2 else 1,), Real)
        r_rat_u = local_scratch((68 if kind == 2 else 1,), Real)
        i0_arr = local_scratch((1,), Real)
        t_r = local_scratch((n_r if kind == 4 else 1,), Real)
        t_rr = local_scratch((n_rr if kind == 4 else 1,), Real)
        p_idx = local_scratch((1,), Int)
        for idx in range(n_loc):
            loc[idx] = 0.0
        r_ref, i0_bar_ref = 0.25, 1.0
        if kind == 2:
            r_ref = 0.0
            for it in range(t0, t1):
                ux = targets[it, 0] - cx
                uy, uz = targets[it, 1] - cy, targets[it, 2] - cz
                r_ref = max(r_ref, sqrt(ux * ux + uy * uy + uz * uz))
            if r_ref < 1e-6:
                r_ref = 0.25
            yukawa_target_ratios_knl(p0 * r_ref, order, r_rat_ref, i0_arr)
            i0_bar_ref = i0_arr[0]
        for j in range(s0, s1):
            vx0 = sources[j, 0] - cx
            vy0, vz0 = sources[j, 1] - cy, sources[j, 2] - cz
            if kind == 0 and aux_vec is not None:
                vx = aux_vec[0] * vx0 + aux_vec[1] * vy0 + aux_vec[2] * vz0
                vy = aux_vec[3] * vx0 + aux_vec[4] * vy0 + aux_vec[5] * vz0
                vz = aux_vec[6] * vx0 + aux_vec[7] * vy0 + aux_vec[8] * vz0
            else:
                vx, vy, vz = vx0, vy0, vz0
            rr2 = vx * vx + vy * vy + vz * vz
            rr = sqrt(rr2)
            inv_rr = 1.0 / rr
            vhx, vhy, vhz = vx * inv_rr, vy * inv_rr, vz * inv_rr
            eval_solid_harmonics_knl(
                vhx, vhy, vhz, order, has_dip_i, 0, ar, ai, phi, gx, gy, gz
            )
            qj = charges[j] if charges is not None else 0.0
            dj = (
                dipoles[j]
                if (normals is not None and dipoles is not None) else 0.0
            )
            nx, ny, nz, nv_hat, bn = 0.0, 0.0, 0.0, 0.0, 0.0
            if normals is not None and dipoles is not None:
                nx0, ny0, nz0 = normals[j, 0], normals[j, 1], normals[j, 2]
                if kind == 0 and aux_vec is not None:
                    nx = aux_vec[0] * nx0 + aux_vec[1] * ny0 + aux_vec[2] * nz0
                    ny = aux_vec[3] * nx0 + aux_vec[4] * ny0 + aux_vec[5] * nz0
                    nz = aux_vec[6] * nx0 + aux_vec[7] * ny0 + aux_vec[8] * nz0
                else:
                    nx, ny, nz = nx0, ny0, nz0
                nv_hat = nx * vhx + ny * vhy + nz * vhz
                if kind == 2 and aux_vec is not None:
                    bn = aux_vec[0] * nx + aux_vec[1] * ny + aux_vec[2] * nz
            if kind == 0:
                inv_rr_lp1 = inv_rr
                for ell in range(n_l):
                    inv_rr_lp2 = inv_rr_lp1 * inv_rr
                    cg = dj * inv_rr_lp2
                    cp = qj * inv_rr_lp1 - cg * float(2 * ell + 1) * nv_hat
                    sh_ring_accum_knl(
                        ell * ell, (ell + 1) * (ell + 1), 0, has_dip_i,
                        cp, cg, nx, ny, nz, phi, gx, gy, gz, loc,
                    )
                    inv_rr_lp1 = inv_rr_lp2
            elif kind == 1:
                inv_rr_lp1, inv_rr_lm1 = inv_rr, rr
                for ell in range(n_l):
                    ch, cl = 1.0 / float(2 * ell + 3), -1.0 / float(2 * ell - 1)
                    i0, i1 = ell * ell, (ell + 1) * (ell + 1)
                    cg1, cg2 = dj * inv_rr_lp1 * inv_rr, dj * inv_rr_lm1 * inv_rr
                    cp1 = qj * inv_rr_lp1 - cg1 * float(2 * ell + 1) * nv_hat
                    cp2 = qj * inv_rr_lm1 - cg2 * float(2 * ell - 1) * nv_hat
                    sh_ring_accum_knl(
                        i0, i1, 0, has_dip_i, ch * cp1, ch * cg1,
                        nx, ny, nz, phi, gx, gy, gz, loc,
                    )
                    sh_ring_accum_knl(
                        i0, i1, n_modes, has_dip_i, cl * cp2, cl * cg2,
                        nx, ny, nz, phi, gx, gy, gz, loc,
                    )
                    inv_rr_lm1, inv_rr_lp1 = inv_rr_lm1 * inv_rr, inv_rr_lp1 * inv_rr
            elif kind == 2:
                gv = (
                    exp(-(aux_vec[0] * vx + aux_vec[1] * vy + aux_vec[2] * vz))
                    if aux_vec is not None else 1.0
                )
                inv_zz = 1.0 / (p0 * rr)
                w_l = i0_bar_ref * inv_zz * exp(-p0 * (rr - r_ref))
                q_curr = 1.0 + inv_zz
                for ell in range(n_l):
                    if ell > 0:
                        w_l = w_l * r_rat_ref[ell] * q_curr
                        q_curr = float(2 * ell + 1) * inv_zz + 1.0 / q_curr
                    c_l = float(2 * ell + 1) * w_l * gv
                    cp = c_l * (qj + dj * (-p0 * q_curr * nv_hat - bn))
                    sh_ring_accum_knl(
                        ell * ell, (ell + 1) * (ell + 1), 0, has_dip_i,
                        cp, dj * c_l * inv_rr, nx, ny, nz, phi, gx, gy, gz, loc,
                    )
            elif kind == 3 and gamma_mat is not None:
                inv_rr2, r_base, inv_rr_k = inv_rr * inv_rr, pow(rr2, -p0), 1.0
                for k in range(n_l):
                    inv_rr_2j, jj = 1.0, 0
                    while k + 2 * jj <= order:
                        ell = k + 2 * jj
                        rf = gamma_mat[ell * n_l + k] * r_base * inv_rr_k * inv_rr_2j
                        ep, cg = 2.0 * p0 + float(2 * k + 2 * jj), dj * rf * inv_rr
                        sh_ring_accum_knl(
                            k * k, (k + 1) * (k + 1), jj * n_modes, has_dip_i,
                            qj * rf - cg * ep * nv_hat, cg,
                            nx, ny, nz, phi, gx, gy, gz, loc,
                        )
                        inv_rr_2j, jj = inv_rr_2j * inv_rr2, jj + 1
                    inv_rr_k = inv_rr_k * inv_rr
            elif (
                kind == 4 and panel_edges is not None
                and svd_ranks is not None and svd_v is not None
            ):
                cheb_panel_basis_knl(
                    rr, n_panels, n_rr, p0, panel_edges, t_rr, p_idx
                )
                lo = p_idx[0]
                for ell in range(n_l):
                    rk = int(svd_ranks[ell])
                    for al in range(rk):
                        vo = ((ell * max_rank + al) * n_panels + lo) * n_rr
                        vv, dvv = 0.0, 0.0
                        for bb in range(n_rr):
                            vv = vv + svd_v[vo + bb] * t_rr[bb]
                            if (
                                svd_dv is not None
                                and normals is not None and dipoles is not None
                            ):
                                dvv = dvv + svd_dv[vo + bb] * t_rr[bb]
                        cp = qj * vv + dj * (dvv - float(ell) * vv * inv_rr) * nv_hat
                        sh_ring_accum_knl(
                            ell * ell, (ell + 1) * (ell + 1), al * n_modes,
                            has_dip_i, cp, dj * vv * inv_rr, nx, ny, nz,
                            phi, gx, gy, gz, loc,
                        )
        for it in range(t0, t1):
            ux0 = targets[it, 0] - cx
            uy0, uz0 = targets[it, 1] - cy, targets[it, 2] - cz
            if kind == 0 and aux_vec is not None:
                ux = aux_vec[0] * ux0 + aux_vec[1] * uy0 + aux_vec[2] * uz0
                uy = aux_vec[3] * ux0 + aux_vec[4] * uy0 + aux_vec[5] * uz0
                uz = aux_vec[6] * ux0 + aux_vec[7] * uy0 + aux_vec[8] * uz0
            else:
                ux, uy, uz = ux0, uy0, uz0
            r2 = ux * ux + uy * uy + uz * uz
            is_unit = 1 if (kind == 2 or kind == 4) else 0  # noqa: PLR1714
            eval_solid_harmonics_knl(
                ux, uy, uz, order, 0, is_unit, ar, ai, phi, gx, gy, gz
            )
            if kind == 0:
                acc = 0.0
                for idx in range(n_modes):
                    acc = acc + phi[idx] * loc[idx]
                out[it] = p0 * acc
            elif kind == 1:
                s1_a, s2_a = 0.0, 0.0
                for idx in range(n_modes):
                    s1_a = s1_a + phi[idx] * loc[idx]
                    s2_a = s2_a + phi[idx] * loc[n_modes + idx]
                out[it] = -_INV_8PI * (r2 * s1_a + s2_a)
            elif kind == 2:
                r = sqrt(r2)
                gu = (
                    exp(aux_vec[0] * ux + aux_vec[1] * uy + aux_vec[2] * uz)
                    if aux_vec is not None else 1.0
                )
                yukawa_target_ratios_knl(p0 * r, order, r_rat_u, i0_arr)
                sc = (i0_arr[0] / i0_bar_ref) * exp(p0 * (r - r_ref))
                acc = sc * phi[0] * loc[0]
                for ell in range(1, n_l):
                    sc = (
                        sc * (r_rat_u[ell] / r_rat_ref[ell])
                        if r_rat_ref[ell] > 0.0 else 0.0
                    )
                    s_l = 0.0
                    for idx in range(ell * ell, (ell + 1) * (ell + 1)):
                        s_l = s_l + phi[idx] * loc[idx]
                    acc = acc + sc * s_l
                out[it] = (p0 * _INV_4PI) * gu * acc
            elif kind == 3:
                acc, r2_pow = 0.0, 1.0
                for jj in range(n_jmax):
                    n_m = (order - 2 * jj + 1) * (order - 2 * jj + 1)
                    l_off, sj = jj * n_modes, 0.0
                    for idx in range(n_m):
                        sj = sj + phi[idx] * loc[l_off + idx]
                    acc, r2_pow = acc + r2_pow * sj, r2_pow * r2
                out[it] = p1 * acc
            elif (
                kind == 4 and panel_edges is not None
                and svd_ranks is not None and svd_u is not None
            ):
                cheb_panel_basis_knl(sqrt(r2), 0, n_r, p0, panel_edges, t_r, p_idx)
                acc = 0.0
                for ell in range(n_l):
                    rk = int(svd_ranks[ell])
                    for al in range(rk):
                        uo, uv = (ell * max_rank + al) * n_r, 0.0
                        for a in range(n_r):
                            uv = uv + svd_u[uo + a] * t_r[a]
                        l_off, s_lm = al * n_modes, 0.0
                        for idx in range(ell * ell, (ell + 1) * (ell + 1)):
                            s_lm = s_lm + phi[idx] * loc[l_off + idx]
                        acc = acc + uv * s_lm
                out[it] = acc


@kernel(non_polyhedral=True)
def sb_helmholtz_3d_knl(
    order: Int, wavenumber: Real, n_src_shared: Int,
    centers: Arr[Fin[_nb], Fin[3], Real],  # pyright: ignore
    sources: Arr[Fin[_ns], Fin[3], Real],  # pyright: ignore
    targets: Arr[Fin[_nt], Fin[3], Real],  # pyright: ignore
    tgt_offsets: Arr[Fin[_nb + 1], np.int32],  # pyright: ignore
    out_re: Arr[Fin[_nt], Real],  # pyright: ignore
    out_im: Arr[Fin[_nt], Real],  # pyright: ignore
    charges_re: Arr[Fin[_n_chg], Real] | None = None,  # pyright: ignore
    charges_im: Arr[Fin[_n_ci], Real] | None = None,  # pyright: ignore
    normals: Arr[Fin[_n_nrm], Fin[3], Real] | None = None,  # pyright: ignore
    dipoles_re: Arr[Fin[_n_dip], Real] | None = None,  # pyright: ignore
    dipoles_im: Arr[Fin[_n_di], Real] | None = None,  # pyright: ignore
    src_offsets: Arr[Fin[_n_soff], np.int32] | None = None,  # pyright: ignore
) -> None:
    """Shared-ball O(p^2) 3D complex Helmholtz evaluator."""
    n_modes = (order + 1) * (order + 1)
    has_dip_i = 1 if (normals is not None and dipoles_re is not None) else 0
    g_sz = n_modes if (normals is not None and dipoles_re is not None) else 1
    p_src = (
        (order + 1) if (normals is not None and dipoles_re is not None) else order
    )
    pref = wavenumber * _INV_4PI
    for b in Fin[_nb]:
        cx, cy, cz = centers[b, 0], centers[b, 1], centers[b, 2]
        s0 = int(src_offsets[b]) if src_offsets is not None else 0
        s1 = int(src_offsets[b + 1]) if src_offsets is not None else n_src_shared
        t0, t1 = int(tgt_offsets[b]), int(tgt_offsets[b + 1])
        r_ref = 0.0
        for it in range(t0, t1):
            ux = targets[it, 0] - cx
            uy, uz = targets[it, 1] - cy, targets[it, 2] - cz
            r_ref = max(r_ref, sqrt(ux * ux + uy * uy + uz * uz))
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
            vy, vz = sources[j, 1] - cy, sources[j, 2] - cz
            rr = sqrt(vx * vx + vy * vy + vz * vz)
            inv_rr = 1.0 / rr
            vhx, vhy, vhz = vx * inv_rr, vy * inv_rr, vz * inv_rr
            eval_solid_harmonics_knl(
                vhx, vhy, vhz, order, has_dip_i, 0, ar, ai, phi, gx, gy, gz
            )
            spherical_jn_sub(p_src, wavenumber * rr, jl_rr)
            spherical_yn_sub(p_src, wavenumber * rr, yl_rr)
            qr = charges_re[j] if charges_re is not None else 0.0
            qi = (
                charges_im[j]
                if (charges_re is not None and charges_im is not None) else 0.0
            )
            dr = (
                dipoles_re[j]
                if (normals is not None and dipoles_re is not None) else 0.0
            )
            di = (
                dipoles_im[j]
                if (
                    normals is not None and dipoles_re is not None
                    and dipoles_im is not None
                )
                else 0.0
            )
            nx, ny, nz, nv_hat = 0.0, 0.0, 0.0, 0.0
            if normals is not None and dipoles_re is not None:
                nx, ny, nz = normals[j, 0], normals[j, 1], normals[j, 2]
                nv_hat = nx * vhx + ny * vhy + nz * vhz
            for ell in range(order + 1):
                fac = float(2 * ell + 1) * scale_l[ell]
                hr, hi = fac * jl_rr[ell], fac * yl_rr[ell]
                dhr = (
                    (-wavenumber * fac * jl_rr[ell + 1])
                    if (normals is not None and dipoles_re is not None) else 0.0
                )
                dhi = (
                    (-wavenumber * fac * yl_rr[ell + 1])
                    if (normals is not None and dipoles_re is not None) else 0.0
                )
                i0, i1 = ell * ell, (ell + 1) * (ell + 1)
                sh_ring_accum_knl(
                    i0, i1, 0, has_dip_i,
                    qr * hr - qi * hi + (dr * dhr - di * dhi) * nv_hat,
                    (dr * hr - di * hi) * inv_rr, nx, ny, nz,
                    phi, gx, gy, gz, loc_re,
                )
                sh_ring_accum_knl(
                    i0, i1, 0, has_dip_i,
                    qr * hi + qi * hr + (dr * dhi + di * dhr) * nv_hat,
                    (dr * hi + di * hr) * inv_rr, nx, ny, nz,
                    phi, gx, gy, gz, loc_im,
                )
        for it in range(t0, t1):
            ux = targets[it, 0] - cx
            uy, uz = targets[it, 1] - cy, targets[it, 2] - cz
            spherical_jn_sub(
                order, wavenumber * sqrt(ux * ux + uy * uy + uz * uz), jl_r
            )
            eval_solid_harmonics_knl(
                ux, uy, uz, order, 0, 1, ar, ai, phi, gx, gy, gz
            )
            sm_re, sm_im = 0.0, 0.0
            for ell in range(order + 1):
                sc, lr, li = jl_r[ell] / scale_l[ell], 0.0, 0.0
                for idx in range(ell * ell, (ell + 1) * (ell + 1)):
                    lr = lr + phi[idx] * loc_re[idx]
                    li = li + phi[idx] * loc_im[idx]
                sm_re, sm_im = sm_re + sc * lr, sm_im + sc * li
            out_re[it] = pref * (-sm_im)
            out_im[it] = pref * sm_re


@kernel(non_polyhedral=True)
def sb_elasticity_3d_knl(
    order: Int, c1: Real, c2: Real, n_src_shared: Int,
    centers: Arr[Fin[_nb], Fin[3], Real],  # pyright: ignore
    sources: Arr[Fin[_ns], Fin[3], Real],  # pyright: ignore
    forces: Arr[Fin[_ns], Fin[3], Real],  # pyright: ignore
    targets: Arr[Fin[_nt], Fin[3], Real],  # pyright: ignore
    tgt_offsets: Arr[Fin[_nb + 1], np.int32],  # pyright: ignore
    out: Arr[Fin[_nt], Fin[3], Real],  # pyright: ignore
    src_offsets: Arr[Fin[_n_soff], np.int32] | None = None,  # pyright: ignore
) -> None:
    """Shared-ball O(p^2) 3D Stokeslet and Navier Kelvinlet evaluator."""
    p2, c12 = order + 2, c1 + c2
    n_mp, n_mp2 = (order + 1) * (order + 1), (p2 + 1) * (p2 + 1)
    for b in Fin[_nb]:
        cx, cy, cz = centers[b, 0], centers[b, 1], centers[b, 2]
        s0 = int(src_offsets[b]) if src_offsets is not None else 0
        s1 = int(src_offsets[b + 1]) if src_offsets is not None else n_src_shared
        t0, t1 = int(tgt_offsets[b]), int(tgt_offsets[b + 1])
        ma = local_scratch((3 * n_mp,), Real)
        ma_sc = local_scratch((3 * n_mp,), Real)
        mb_sc = local_scratch((3 * n_mp2,), Real)
        ar = local_scratch((n_mp2,), Real)
        ai = local_scratch((n_mp2,), Real)
        phi = local_scratch((n_mp2,), Real)
        gx = local_scratch((n_mp2,), Real)
        gy = local_scratch((n_mp2,), Real)
        gz = local_scratch((n_mp2,), Real)
        hxx = local_scratch((n_mp2,), Real)
        hxy = local_scratch((n_mp2,), Real)
        hxz = local_scratch((n_mp2,), Real)
        hyy = local_scratch((n_mp2,), Real)
        hyz = local_scratch((n_mp2,), Real)
        hzz = local_scratch((n_mp2,), Real)
        for idx in range(3 * n_mp):
            ma[idx] = 0.0
            ma_sc[idx] = 0.0
        for idx in range(3 * n_mp2):
            mb_sc[idx] = 0.0
        for j in range(s0, s1):
            vx = sources[j, 0] - cx
            vy, vz = sources[j, 1] - cy, sources[j, 2] - cz
            rr = sqrt(vx * vx + vy * vy + vz * vz)
            inv_rr = 1.0 / rr
            eval_solid_harmonics_knl(
                vx * inv_rr, vy * inv_rr, vz * inv_rr, p2, 0, 0,
                ar, ai, phi, gx, gy, gz,
            )
            inv_rr_lp1, inv_rr_lm1 = inv_rr, rr
            for ell in range(p2 + 1):
                i0, i1 = ell * ell, (ell + 1) * (ell + 1)
                if ell <= order:
                    w_sc = inv_rr_lp1 / float(2 * ell + 3)
                    for idx in range(i0, i1):
                        a_v, asc = inv_rr_lp1 * phi[idx], w_sc * phi[idx]
                        for d in range(3):
                            ma[3 * idx + d] = ma[3 * idx + d] + a_v * forces[j, d]
                            ma_sc[3 * idx + d] = (
                                ma_sc[3 * idx + d] + asc * forces[j, d]
                            )
                if ell >= 2:
                    w_b = inv_rr_lm1 / float(2 * ell - 1)
                    for idx in range(i0, i1):
                        bv = w_b * phi[idx]
                        for d in range(3):
                            mb_sc[3 * idx + d] = (
                                mb_sc[3 * idx + d] + bv * forces[j, d]
                            )
                inv_rr_lm1, inv_rr_lp1 = inv_rr_lm1 * inv_rr, inv_rr_lp1 * inv_rr
        for it in range(t0, t1):
            ux = targets[it, 0] - cx
            uy, uz = targets[it, 1] - cy, targets[it, 2] - cz
            r2 = ux * ux + uy * uy + uz * uz
            eval_solid_harmonics_hess_knl(
                ux, uy, uz, p2, ar, ai, phi, gx, gy, gz,
                hxx, hxy, hxz, hyy, hyz, hzz,
            )
            fx_a, fy_a, fz_a, psi0, psi1, psi2 = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            gp00, gp01, gp02, gp10, gp11 = 0.0, 0.0, 0.0, 0.0, 0.0
            gp12, gp20, gp21, gp22 = 0.0, 0.0, 0.0, 0.0
            hr2_0, hr2_1, hr2_2, hc0, hc1, hc2 = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            for idx in range(n_mp):
                pv, g0, g1, g2 = phi[idx], gx[idx], gy[idx], gz[idx]
                fx_a, fy_a, fz_a = (
                    fx_a + pv * ma[3 * idx], fy_a + pv * ma[3 * idx + 1],
                    fz_a + pv * ma[3 * idx + 2],
                )
                m0, m1, m2 = ma_sc[3 * idx], ma_sc[3 * idx + 1], ma_sc[3 * idx + 2]
                psi0, psi1, psi2 = psi0 + pv * m0, psi1 + pv * m1, psi2 + pv * m2
                gp00, gp01, gp02 = gp00 + g0 * m0, gp01 + g1 * m0, gp02 + g2 * m0
                gp10, gp11, gp12 = gp10 + g0 * m1, gp11 + g1 * m1, gp12 + g2 * m1
                gp20, gp21, gp22 = gp20 + g0 * m2, gp21 + g1 * m2, gp22 + g2 * m2
                hr2_0 = hr2_0 + hxx[idx] * m0 + hxy[idx] * m1 + hxz[idx] * m2
                hr2_1 = hr2_1 + hxy[idx] * m0 + hyy[idx] * m1 + hyz[idx] * m2
                hr2_2 = hr2_2 + hxz[idx] * m0 + hyz[idx] * m1 + hzz[idx] * m2
            for idx in range(4, n_mp2):
                m0, m1, m2 = mb_sc[3 * idx], mb_sc[3 * idx + 1], mb_sc[3 * idx + 2]
                hc0 = hc0 + hxx[idx] * m0 + hxy[idx] * m1 + hxz[idx] * m2
                hc1 = hc1 + hxy[idx] * m0 + hyy[idx] * m1 + hyz[idx] * m2
                hc2 = hc2 + hxz[idx] * m0 + hyz[idx] * m1 + hzz[idx] * m2
            dp = gp00 + gp11 + gp22
            out[it, 0] = c12 * fx_a - c2 * (
                2.0 * (psi0 + ux * dp + ux * gp00 + uy * gp10 + uz * gp20)
                + r2 * hr2_0 - hc0
            )
            out[it, 1] = c12 * fy_a - c2 * (
                2.0 * (psi1 + uy * dp + ux * gp01 + uy * gp11 + uz * gp21)
                + r2 * hr2_1 - hc1
            )
            out[it, 2] = c12 * fz_a - c2 * (
                2.0 * (psi2 + uz * dp + ux * gp02 + uy * gp12 + uz * gp22)
                + r2 * hr2_2 - hc2
            )
