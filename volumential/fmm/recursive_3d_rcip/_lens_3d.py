# SPDX-License-Identifier: MIT
"""Axisymmetric 3D spherical-lens Fourier-mode recursive RCIP solver."""

from __future__ import annotations

import math
import time

import numpy as np

from . import (
    _loopty_bundle as _lb,
    corner_2d as _c2,
    edge_geometry as _eg,
    primitives as _pr,
)


def _dlp_axi_3d(rt, zt, rs, zs, nrs, nzs, dphi, pde: str, param: float):
    sh = np.sin(0.5 * dphi)
    r2 = (rt - rs) ** 2 + 4.0 * rt * rs * sh * sh + (zt - zs) ** 2
    nz = r2 > 0.0
    r2s = np.where(nz, r2, 1.0)
    rs_a = np.sqrt(r2s)
    inv = ((rt - rs - 2.0 * rt * sh * sh) * nrs + (zt - zs) * nzs) / (
        4.0 * np.pi * r2s * rs_a
    )
    kr = param * rs_a
    if pde == "laplace":
        val = inv
    elif pde == "yukawa":
        val = (1.0 + kr) * np.exp(-kr) * inv
    elif pde == "helmholtz":
        val = (1.0 - 1j * kr) * np.exp(1j * kr) * inv
    else:
        raise ValueError(f"Unsupported pde: {pde!r}")
    return np.where(nz, val, 0.0)

def _weighted_axi_dlp(rt, zt, rs, zs, nrs, nzs, js, wu, dphi, wphi, pde, param, sc):
    if (lp := _lb.eval_dlp_axi_3d_loopty(
        rt, zt, rs, zs, nrs, nzs, js, wu, dphi, wphi, pde, param, scale=sc,
    )) is not None:
        return lp
    kv = _dlp_axi_3d(
        rt, zt, rs[None, :], zs[None, :], nrs[None, :], nzs[None, :],
        dphi[:, None], pde, param,
    )
    return sc * kv * js[None, :] * wphi[:, None] * wu[None, :]

def _assemble_axi_panel_modes(
    lens, cap_t: int, u_t_nodes, cap_s: int, ua: float, ub: float, p_u: int,
    modes, pde: str, param: float, same: bool = False, adj: bool = False,
):
    us_n, wus = _pr.gl_panel(p_u, ua, ub)
    k_mat = np.zeros((len(modes), len(u_t_nodes), p_u), dtype=_pr._pde_dtype(pde))
    du, sy = ub - ua, lens.arc_scale
    rt_a, zt_a = lens.eval_meridian(cap_t, u_t_nodes)[:2]
    for ia, uat in enumerate(u_t_nodes):
        rt, zt = float(rt_a[ia]), float(zt_a[ia])
        if same:
            sx = max(rt, 1e-6)
            hp, nt, nr = (
                (math.pi, max(32, 2 * int(modes[-1]) + 6), 14)
                if sx < 0.35 * sy * du
                else (min(0.25 * math.pi, max(2 * du * sy / sx, 1e-7)), 14, 12)
            )
            dpl, usl, wl = _pr.sinh_polar_rect_quad(
                -hp, hp, ua, ub, 0.0, float(uat), sx, sy, n_tau=nt, n_r=nr,
            )
            rs, zs, nrs, nzs, js = lens.eval_meridian(cap_s, usl)
            kv = _dlp_axi_3d(rt, zt, rs, zs, nrs, nzs, dpl, pde, param) * js * wl
            cm = np.cos(modes[:, None] * dpl[None, :]) * kv[None, :]
            k_mat[:, ia, :] += cm @ _pr.barycentric_lagrange_matrix(us_n, usl)
            if hp < math.pi - 1e-12:
                dpo, wpo = _pr.sinh_quad_1d(hp, math.pi, 0.0, hp, 36)
                rs, zs, nrs, nzs, js = lens.eval_meridian(cap_s, us_n)
                w2 = _weighted_axi_dlp(
                    rt, zt, rs, zs, nrs, nzs, js, wus, dpo, wpo, pde, param, 2.0,
                )
                k_mat[:, ia, :] += np.cos(modes[:, None] * dpo[None, :]) @ w2
        else:
            u_cl = float(np.clip(uat, ua, ub))
            rsc, zsc = lens.eval_meridian(cap_s, np.array([u_cl]))[:2]
            md = math.hypot(rt - float(rsc[0]), zt - float(zsc[0]))
            r_eff = max(float(rsc[0]), 0.05 * lens.radius)
            dp, wp = _pr.sinh_quad_1d(
                0.0, math.pi, 0.0, min(0.5 * math.pi, max(md / r_eff, 1e-12)), 56,
            )
            du_t = (
                0.0 if ua <= uat <= ub
                else min(abs(float(uat) - ua), abs(float(uat) - ub))
            )
            if adj or md < 1.5 * sy * du:
                uq, wuq = _pr.sinh_quad_1d(
                    ua, ub, u_cl, max(du_t, md / sy, 1e-12), 28,
                )
                lu = _pr.barycentric_lagrange_matrix(us_n, uq)
            else:
                uq, wuq, lu = us_n, wus, None
            rs, zs, nrs, nzs, js = lens.eval_meridian(cap_s, uq)
            w2 = _weighted_axi_dlp(
                rt, zt, rs, zs, nrs, nzs, js, wuq, dp, wp, pde, param, 2.0,
            )
            c_m = np.cos(modes[:, None] * dp[None, :]) @ w2
            k_mat[:, ia, :] += c_m if lu is None else (c_m @ lu)
    return k_mat

def _schur_step_batch(r_cur, kco, koc, moo, p2, pw2):
    n_m, n_o, n_c = moo.shape[0], moo.shape[1], p2.shape[1]
    ra, rp = r_cur @ kco, r_cur @ p2[None]
    eye_o = np.broadcast_to(np.eye(n_o, dtype=r_cur.dtype), (n_m, n_o, n_o))
    x2 = np.linalg.solve(moo - koc @ ra, np.concatenate([-(koc @ rp), eye_o], 2))
    x2_1, x2_2 = x2[:, :, :n_c], x2[:, :, n_c:]
    top = np.concatenate(
        [pw2[None] @ (rp - ra @ x2_1), pw2[None] @ (-ra @ x2_2)], 2,
    )
    return np.concatenate([top, x2], 1), x2

def _solve_3d_lens_recursive_rcip(
    lens, pde: str, param: float, n_phi: int, p_u: int, n_sub: int,
    u_edge: float, caps_u, near_edge_distance: float, x_src, rtol: float,
    extra_targets=None, *, basis: str = "dyadic_rcip",
    power_band=(0.5, 50.0), power_tol: float = 1e-12, power_outer_shells=None,
) -> _eg.RecursiveRCIP3DEdgeResult:
    if basis not in ("dyadic_rcip", "power_band"):
        raise ValueError(
            f"basis must be 'dyadic_rcip' or 'power_band', got {basis!r}",
        )
    dtype, t0 = _pr._pde_dtype(pde), time.perf_counter()
    n_modes, p2, pw2, n_sh = n_phi // 2 + 1, *_pr._build_2side_step_ops(p_u), 2 * p_u
    modes = np.arange(n_modes, dtype=float)

    def _sh(uat, ubt, uas, ubs, same=False, adj=False):
        ut = _pr.gl_panel(p_u, uat, ubt)[0]
        bpp = _assemble_axi_panel_modes(
            lens, +1, ut, +1, uas, ubs, p_u, modes, pde, param, same, adj,
        )
        bpm = _assemble_axi_panel_modes(
            lens, +1, ut, -1, uas, ubs, p_u, modes, pde, param, adj=(same or adj),
        )
        o = np.empty((n_modes, n_sh, n_sh), dtype=dtype)
        o[:, :p_u, :p_u] = o[:, p_u:, p_u:] = bpp
        o[:, :p_u, p_u:] = o[:, p_u:, :p_u] = bpm
        return o

    eye2, eye1 = np.eye(2 * n_sh, dtype=dtype), np.eye(n_sh, dtype=dtype)
    pb_blk = None
    if basis == "power_band":
        n_steps = (
            min(n_sub - 1, 10) if power_outer_shells is None
            else max(0, int(power_outer_shells))
        )
        h0 = u_edge * (2.0 ** (-(n_steps + 1)))
        pb_blk = _pr._pb_corner_op(2.0 * lens.alpha, p_u, power_band, power_tol, 2)
        m_base = np.broadcast_to(eye2, (n_modes, 2 * n_sh, 2 * n_sh)).copy()
        r_cb = np.broadcast_to(
            pb_blk.compressed_inverse.astype(dtype), (n_modes, 2 * n_sh, 2 * n_sh),
        ).copy()
    else:
        h0, n_steps = u_edge * (2.0 ** (-n_sub)), n_sub - 1
        d00 = np.concatenate(
            [_sh(0, h0, 0, h0, True), _sh(0, h0, h0, 2 * h0, adj=True)], 2,
        )
        d10 = np.concatenate(
            [_sh(h0, 2 * h0, 0, h0, adj=True), _sh(h0, 2 * h0, h0, 2 * h0, True)], 2,
        )
        m_base = eye2[None] - 2.0 * np.concatenate([d00, d10], 1)
        r_cb = np.linalg.inv(m_base)
    recon, rad = [], h0
    for _ in range(n_steps):
        kco = -2.0 * np.concatenate([
            _sh(0, rad, 2 * rad, 4 * rad),
            _sh(rad, 2 * rad, 2 * rad, 4 * rad, adj=True),
        ], 1)
        koc = -2.0 * np.concatenate([
            _sh(2 * rad, 4 * rad, 0, rad),
            _sh(2 * rad, 4 * rad, rad, 2 * rad, adj=True),
        ], 2)
        moo = eye1[None] - 2.0 * _sh(2 * rad, 4 * rad, 2 * rad, 4 * rad, True)
        r_cb, x2m = _schur_step_batch(r_cb, kco, koc, moo, p2, pw2)
        recon.append((x2m, kco, 2 * rad, 4 * rad))
        rad *= 2.0
    n_cap, ncm = len(caps_u), (2 + len(caps_u)) * n_sh
    dec = np.concatenate([
        np.concatenate([
            _sh(0, 0.5 * u_edge, a, b),
            _sh(0.5 * u_edge, u_edge, a, b, adj=(i == 0)),
        ], 1)
        for i, (a, b) in enumerate(caps_u)
    ], 2)
    dce = np.concatenate([
        np.concatenate([
            _sh(a, b, 0, 0.5 * u_edge),
            _sh(a, b, 0.5 * u_edge, u_edge, adj=(i == 0)),
        ], 2)
        for i, (a, b) in enumerate(caps_u)
    ], 1)
    dc = np.concatenate([
        np.concatenate([
            _sh(at, bt, as_, bs_, same=(i == j), adj=(abs(i - j) == 1))
            for j, (as_, bs_) in enumerate(caps_u)
        ], 2)
        for i, (at, bt) in enumerate(caps_u)
    ], 1)
    top_a = np.concatenate([
        np.broadcast_to(eye2, (n_modes, 2 * n_sh, 2 * n_sh)), -2.0 * dec,
    ], 2)
    bot_a = np.concatenate([
        -2.0 * (dce @ r_cb), np.eye(n_cap * n_sh, dtype=dtype)[None] - 2.0 * dc,
    ], 2)
    a_modes = np.concatenate([top_a, bot_a], 1)
    setup_t = time.perf_counter() - t0
    phi_n = 2.0 * np.pi * np.arange(n_phi) / n_phi
    rhs_p = np.zeros((n_phi, ncm), dtype=dtype)
    all_u = [(0.0, 0.5 * u_edge), (0.5 * u_edge, u_edge), *caps_u]
    for iv, (ua, ub) in enumerate(all_u):
        pp, uu = np.meshgrid(phi_n, _pr.gl_panel(p_u, ua, ub)[0], indexing="ij")
        rhs_p[:, iv * n_sh : (iv + 1) * n_sh] = np.hstack([
            -2.0 * _pr.free_space_green_3d(
                lens.eval_surface(c, pp, uu)[0], x_src, pde, param,
            )
            for c in (+1, -1)
        ])
    rhs_h, t1 = np.fft.fft(rhs_p, axis=0), time.perf_counter()
    mi = np.minimum(np.arange(n_phi), (n_phi - np.arange(n_phi)) % n_phi)
    sol_h, max_it = np.zeros_like(rhs_h), 0
    for kf in range(n_phi):
        sol_h[kf], nit = _pr._run_gmres_rhs(
            a_modes[int(mi[kf])], rhs_h[kf], rtol, 60, f"3D lens mode {kf}",
        )
        max_it = max(max_it, nit)
    solve_t = time.perf_counter() - t1

    def _ifft(arr):
        out = np.fft.ifft(arr, axis=0)
        return out.real if dtype is np.float64 else out

    fsh, th = [], sol_h[:, : 2 * n_sh].copy()
    for x2m, kcm, oa, ob in reversed(recon):
        soh = np.einsum("mij,mj->mi", x2m[mi], th)
        th = th[:, :n_sh] @ p2.T - np.einsum("mij,mj->mi", kcm[mi], soh)
        fsh.append((oa, ob, _ifft(soh).reshape(n_phi, 2, p_u)))
    if pb_blk is not None:
        tp = _ifft(th)
        ex_all = [
            _c2._expand_power_band_vec(pb_blk, tp[ip], 2 * h0) for ip in range(n_phi)
        ]
        for idx_p in range(len(ex_all[0]) // 2):
            _, uab, ubb, v0 = ex_all[0][2 * idx_p]
            if ubb <= 1e-16 * (2.0 * h0):
                continue
            sp_arr = np.empty((n_phi, 2, len(v0)), dtype=dtype)
            for ip in range(n_phi):
                sp_arr[ip, 0] = ex_all[ip][2 * idx_p + 1][3]
                sp_arr[ip, 1] = ex_all[ip][2 * idx_p][3][::-1]
            fsh.append((uab, ubb, sp_arr))
    else:
        sbp = _ifft(np.linalg.solve(m_base[mi], th[..., None])[..., 0])
        fsh.extend([
            (h0, 2 * h0, sbp[:, n_sh:].reshape(n_phi, 2, p_u)),
            (0.0, h0, sbp[:, :n_sh].reshape(n_phi, 2, p_u)),
        ])
    sp_tot = _ifft(sol_h)
    fsh.extend(
        (ua, ub, sp_tot[:, (2 + ic) * n_sh : (3 + ic) * n_sh].reshape(n_phi, 2, p_u))
        for ic, (ua, ub) in enumerate(caps_u)
    )

    def _eval_close(xt):
        rt, zt = math.hypot(float(xt[0]), float(xt[1])), float(xt[2])
        pt, rz_t = math.atan2(float(xt[1]), float(xt[0])), np.array([rt, zt])
        val, sy = dtype(0.0), lens.arc_scale
        for ua, ub, sp2 in fsh:
            un, wn = _pr.gl_panel(sp2.shape[2], ua, ub)
            du, uc = ub - ua, np.concatenate([[ua], un, [ub]])
            for ic, cap in enumerate((+1, -1)):
                spu = sp2[:, ic, :]
                rc, zc = lens.eval_meridian(cap, uc)[:2]
                u0 = float(uc[int(np.argmin((rc - rt) ** 2 + (zc - zt) ** 2))])
                ucl = _pr._newton_closest_1d(
                    lambda u, _c=cap: np.array([
                        float(v[0])
                        for v in lens.eval_meridian(_c, np.array([u]))[:2]
                    ]),
                    u0, ua, ub, rz_t,
                )
                rcl, zcl = lens.eval_meridian(cap, np.array([ucl]))[:2]
                md = math.hypot(rt - float(rcl[0]), zt - float(zcl[0]))
                r_eff = max(float(rcl[0]), 0.05 * lens.radius)
                dp_sc = min(0.5 * math.pi, max(md / r_eff, 1e-13))
                dphi, wphi = _pr.sinh_quad_1d(
                    -math.pi, math.pi, 0.0, dp_sc, 96 if dp_sc < 1e-3 else 64,
                )
                lp = _pr.trigonometric_interp_matrix(n_phi, pt + dphi)
                if md < 2.0 * sy * du:
                    uq, wuq = _pr.sinh_quad_1d(
                        ua, ub, ucl, max(md / sy, 1e-13 * du),
                        40 if md < 0.2 * sy * du else 28,
                    )
                    sq = lp @ spu @ _pr.barycentric_lagrange_matrix(un, uq).T
                else:
                    uq, wuq, sq = un, wn, lp @ spu
                rs, zs, nrs, nzs, js = lens.eval_meridian(cap, uq)
                wkv = _weighted_axi_dlp(
                    rt, zt, rs, zs, nrs, nzs, js, wuq, dphi, wphi, pde, param, 1.0,
                )
                val += np.sum(wkv * sq)
        return val

    p0, rn = 0.65, lens.radius - near_edge_distance
    tgts = [
        np.array([0.12, -0.08, 0.03]),
        np.array([rn * math.cos(p0), rn * math.sin(p0), 0.0]),
    ]
    if extra_targets is not None:
        tgts.extend(list(np.atleast_2d(np.asarray(extra_targets, float))))
    errs = [
        float(abs(_eval_close(t) - ex) / abs(ex))
        for t in tgts for ex in (_pr.free_space_green_3d(t, x_src, pde, param),)
    ]
    nc, nf = n_phi * ncm, n_phi * (n_sub + 1 + n_cap) * n_sh
    cr = float(nf) / float(nc)
    return _eg.RecursiveRCIP3DEdgeResult(
        lens.name, pde, float(param), nc, nf, cr, cr * cr, max_it, setup_t, solve_t,
        errs[0], errs[1], float(near_edge_distance), tuple(errs[2:]),
    )
