# SPDX-License-Identifier: MIT
"""Axisymmetric 3D spherical-lens Fourier-mode recursive RCIP solver."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.sparse.linalg import gmres

from volumential.fmm.recursive_3d_rcip.edge_geometry import (
    RecursiveRCIP3DEdgeResult,
    SphericalLens3D,
)
from volumential.fmm.recursive_3d_rcip.primitives import (
    _build_2side_step_ops,
    barycentric_lagrange_matrix,
    free_space_green_3d,
    gl_panel,
    sinh_polar_rect_quad,
    sinh_quad_1d,
    trigonometric_interp_matrix,
)
from volumential.fmm.recursive_3d_rcip.redheffer import schur_rcip_step


def _dlp_axi_3d(
    rt: float | np.ndarray,
    zt: float | np.ndarray,
    rs: np.ndarray,
    zs: np.ndarray,
    nrs: np.ndarray,
    nzs: np.ndarray,
    dphi: np.ndarray,
    pde: str,
    param: float,
) -> np.ndarray:
    """Cancellation-free axisymmetric 3D DLP kernel evaluation."""
    sh = np.sin(0.5 * dphi)
    r2 = (rt - rs) ** 2 + 4.0 * rt * rs * sh * sh + (zt - zs) ** 2
    nz = r2 > 0.0
    r2_safe = np.where(nz, r2, 1.0)
    r_safe = np.sqrt(r2_safe)
    dot = (rt - rs - 2.0 * rt * sh * sh) * nrs + (zt - zs) * nzs
    if pde == "laplace":
        val = dot / (4.0 * np.pi * r2_safe * r_safe)
    elif pde == "yukawa":
        kr = param * r_safe
        val = (1.0 + kr) * np.exp(-kr) * dot / (4.0 * np.pi * r2_safe * r_safe)
    elif pde == "helmholtz":
        kr = param * r_safe
        val = (
            (1.0 - 1j * kr)
            * np.exp(1j * kr)
            * dot
            / (4.0 * np.pi * r2_safe * r_safe)
        )
    else:
        raise ValueError(f"Unsupported pde: {pde!r}")
    return np.where(nz, val, 0.0)


def _assemble_axi_panel_modes(
    lens: SphericalLens3D,
    cap_t: int,
    u_t_nodes: np.ndarray,
    cap_s: int,
    ua: float,
    ub: float,
    p_u: int,
    modes: np.ndarray,
    pde: str,
    param: float,
    same: bool = False,
    adj: bool = False,
) -> np.ndarray:
    """Assemble azimuthal Fourier mode blocks ``(M, len(u_t), p_u)`` for a lens."""
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    n_modes = len(modes)
    n_ut = len(u_t_nodes)
    u_s_nodes, w_u_s = gl_panel(p_u, ua, ub)
    k_mat = np.zeros((n_modes, n_ut, p_u), dtype=dtype)
    du = ub - ua
    sy = lens.arc_scale
    rt_arr, zt_arr, _, _, _ = lens.eval_meridian(cap_t, u_t_nodes)

    for ia, ua_t in enumerate(u_t_nodes):
        rt = float(rt_arr[ia])
        zt = float(zt_arr[ia])
        if same:
            sx = max(rt, 1e-6)
            if sx < 0.35 * sy * du:
                h_phi = math.pi
                n_tau = max(32, 2 * int(modes[-1]) + 6)
                n_r = 14
            else:
                h_phi = min(0.25 * math.pi, max(2.0 * du * sy / sx, 1e-7))
                n_tau = 14
                n_r = 12
            dp_loc, us_loc, w_loc = sinh_polar_rect_quad(
                -h_phi, h_phi, ua, ub, 0.0, float(ua_t), sx, sy, n_tau=n_tau, n_r=n_r
            )
            rs, zs, nrs, nzs, js = lens.eval_meridian(cap_s, us_loc)
            kv = (
                _dlp_axi_3d(rt, zt, rs, zs, nrs, nzs, dp_loc, pde, param)
                * js
                * w_loc
            )
            l_u = barycentric_lagrange_matrix(u_s_nodes, us_loc)
            cos_m = np.cos(modes[:, None] * dp_loc[None, :])
            k_mat[:, ia, :] += (cos_m * kv[None, :]) @ l_u
            if h_phi < math.pi - 1e-12:
                dp_o, wp_o = sinh_quad_1d(h_phi, math.pi, 0.0, h_phi, 36)
                cos_m = np.cos(modes[:, None] * dp_o[None, :])
                rs, zs, nrs, nzs, js = lens.eval_meridian(cap_s, u_s_nodes)
                kv = _dlp_axi_3d(
                    rt,
                    zt,
                    rs[None, :],
                    zs[None, :],
                    nrs[None, :],
                    nzs[None, :],
                    dp_o[:, None],
                    pde,
                    param,
                )
                k_mat[:, ia, :] += cos_m @ (
                    2.0 * kv * js[None, :] * wp_o[:, None] * w_u_s[None, :]
                )
        else:
            u_cl = float(np.clip(ua_t, ua, ub))
            rs_c, zs_c, _, _, _ = lens.eval_meridian(cap_s, np.array([u_cl]))
            min_d = math.hypot(rt - float(rs_c[0]), zt - float(zs_c[0]))
            sx = max(float(rs_c[0]), 0.05 * lens.radius)
            delta_phi = min(0.5 * math.pi, max(min_d / sx, 1e-12))
            dp, wp = sinh_quad_1d(0.0, math.pi, 0.0, delta_phi, 56)
            cos_m = np.cos(modes[:, None] * dp[None, :])
            dist_u = (
                min(abs(float(ua_t) - ua), abs(float(ua_t) - ub))
                if not (ua <= ua_t <= ub)
                else 0.0
            )
            if adj or (min_d < 1.5 * sy * du):
                uq, wuq = sinh_quad_1d(
                    ua, ub, u_cl, max(dist_u, min_d / sy, 1e-12), 28
                )
                l_u = barycentric_lagrange_matrix(u_s_nodes, uq)
                rs, zs, nrs, nzs, js = lens.eval_meridian(cap_s, uq)
                kv = _dlp_axi_3d(
                    rt,
                    zt,
                    rs[None, :],
                    zs[None, :],
                    nrs[None, :],
                    nzs[None, :],
                    dp[:, None],
                    pde,
                    param,
                )
                k_mat[:, ia, :] += (
                    cos_m @ (2.0 * kv * js[None, :] * wp[:, None] * wuq[None, :])
                ) @ l_u
            else:
                rs, zs, nrs, nzs, js = lens.eval_meridian(cap_s, u_s_nodes)
                kv = _dlp_axi_3d(
                    rt,
                    zt,
                    rs[None, :],
                    zs[None, :],
                    nrs[None, :],
                    nzs[None, :],
                    dp[:, None],
                    pde,
                    param,
                )
                k_mat[:, ia, :] += cos_m @ (
                    2.0 * kv * js[None, :] * wp[:, None] * w_u_s[None, :]
                )
    return k_mat


def _solve_3d_lens_recursive_rcip(
    lens: SphericalLens3D,
    pde: str,
    param: float,
    n_phi: int,
    p_u: int,
    n_sub: int,
    u_edge: float,
    caps_u: tuple[tuple[float, float], ...],
    near_edge_distance: float,
    x_src: np.ndarray,
    rtol: float,
    extra_targets: np.ndarray | None = None,
    *,
    basis: str = "dyadic_rcip",
    power_band: tuple[float, float] = (0.5, 50.0),
    power_tol: float = 1e-12,
    power_outer_shells: int | None = None,
) -> RecursiveRCIP3DEdgeResult:
    """Azimuthal Fourier-mode buffered-shell Schur RCIP + Newton close eval."""
    if basis not in ("dyadic_rcip", "power_band"):
        raise ValueError(
            f"basis must be 'dyadic_rcip' or 'power_band', got {basis!r}"
        )
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    t0 = time.perf_counter()
    n_modes = n_phi // 2 + 1
    modes = np.arange(n_modes, dtype=float)
    p2, pw2 = _build_2side_step_ops(p_u)
    n_sh = 2 * p_u

    def _sh(
        ua_t: float,
        ub_t: float,
        ua_s: float,
        ub_s: float,
        same: bool = False,
        adj: bool = False,
    ) -> np.ndarray:
        u_t, _ = gl_panel(p_u, ua_t, ub_t)
        bpp = _assemble_axi_panel_modes(
            lens, +1, u_t, +1, ua_s, ub_s, p_u, modes, pde, param, same=same, adj=adj
        )
        bpm = _assemble_axi_panel_modes(
            lens,
            +1,
            u_t,
            -1,
            ua_s,
            ub_s,
            p_u,
            modes,
            pde,
            param,
            same=False,
            adj=(same or adj),
        )
        out = np.empty((n_modes, n_sh, n_sh), dtype=dtype)
        out[:, :p_u, :p_u] = bpp
        out[:, :p_u, p_u:] = bpm
        out[:, p_u:, :p_u] = bpm
        out[:, p_u:, p_u:] = bpp
        return out

    eye_2s = np.eye(2 * n_sh, dtype=dtype)
    eye_s = np.eye(n_sh, dtype=dtype)
    use_pb_lens = basis == "power_band"
    pb_blk_lens: Any | None = None
    if use_pb_lens:
        from volumential.fmm.corner_power_band import (
            CornerOptions,
            build_power_band_corner_operator,
        )

        n_outer_lens = (
            min(n_sub - 1, 10)
            if power_outer_shells is None
            else max(0, int(power_outer_shells))
        )
        h0 = u_edge * (2.0 ** (-(n_outer_lens + 1)))
        pb_blk_lens = build_power_band_corner_operator(
            2.0 * lens.alpha,
            CornerOptions(
                basis="power_band",
                band=power_band,
                power_tol=power_tol,
                kind="dirichlet",
                n_coarse=p_u,
                outer_shells=2,
            ),
            panel_ordering="rcip_3d",
            aspect_ratio=1.0,
        )
        r_pb_base = pb_blk_lens.compressed_inverse.astype(dtype)
        m_base = np.broadcast_to(eye_2s, (n_modes, 2 * n_sh, 2 * n_sh)).copy()
        r_cb = np.broadcast_to(
            r_pb_base, (n_modes, 2 * n_sh, 2 * n_sh)
        ).copy()
        n_steps_lens = n_outer_lens
    else:
        h0 = u_edge * (2.0 ** (-n_sub))
        d_cc = _sh(0.0, h0, 0.0, h0, same=True)
        d_cb = _sh(0.0, h0, h0, 2.0 * h0, adj=True)
        d_bc = _sh(h0, 2.0 * h0, 0.0, h0, adj=True)
        d_bb = _sh(h0, 2.0 * h0, h0, 2.0 * h0, same=True)

        m_base = np.zeros((n_modes, 2 * n_sh, 2 * n_sh), dtype=dtype)
        r_cb = np.zeros((n_modes, 2 * n_sh, 2 * n_sh), dtype=dtype)
        for m in range(n_modes):
            d_b = np.block([[d_cc[m], d_cb[m]], [d_bc[m], d_bb[m]]])
            m_base[m] = eye_2s - 2.0 * d_b
            r_cb[m] = np.linalg.inv(m_base[m])
        n_steps_lens = n_sub - 1

    recon: list[tuple[np.ndarray, np.ndarray, float, float]] = []
    rad = h0
    for _ in range(n_steps_lens):
        d_c_o = _sh(0.0, rad, 2.0 * rad, 4.0 * rad, adj=False)
        d_b_o = _sh(rad, 2.0 * rad, 2.0 * rad, 4.0 * rad, adj=True)
        d_o_c = _sh(2.0 * rad, 4.0 * rad, 0.0, rad, adj=False)
        d_o_b = _sh(2.0 * rad, 4.0 * rad, rad, 2.0 * rad, adj=True)
        d_o_o = _sh(2.0 * rad, 4.0 * rad, 2.0 * rad, 4.0 * rad, same=True)

        x2_m = np.empty((n_modes, n_sh, 2 * n_sh), dtype=dtype)
        k_cbo_m = np.empty((n_modes, 2 * n_sh, n_sh), dtype=dtype)
        for m in range(n_modes):
            k_cbo = -2.0 * np.vstack([d_c_o[m], d_b_o[m]])
            k_ocb = -2.0 * np.hstack([d_o_c[m], d_o_b[m]])
            m_oo = eye_s - 2.0 * d_o_o[m]
            r_cb[m], x2 = schur_rcip_step(r_cb[m], k_cbo, k_ocb, m_oo, p2, pw2)
            x2_m[m] = x2
            k_cbo_m[m] = k_cbo
        recon.append((x2_m, k_cbo_m, 2.0 * rad, 4.0 * rad))
        rad *= 2.0

    n_cap = len(caps_u)
    n_c_mode = (2 + n_cap) * n_sh
    a_modes = np.zeros((n_modes, n_c_mode, n_c_mode), dtype=dtype)
    d_ec_list = [
        (
            _sh(0.0, 0.5 * u_edge, ua, ub, adj=False),
            _sh(0.5 * u_edge, u_edge, ua, ub, adj=(idx == 0)),
        )
        for idx, (ua, ub) in enumerate(caps_u)
    ]
    d_ce_list = [
        (
            _sh(ua, ub, 0.0, 0.5 * u_edge, adj=False),
            _sh(ua, ub, 0.5 * u_edge, u_edge, adj=(idx == 0)),
        )
        for idx, (ua, ub) in enumerate(caps_u)
    ]
    d_cc_cap = [
        [
            _sh(ua_t, ub_t, ua_s, ub_s, same=(i == j), adj=(abs(i - j) == 1))
            for j, (ua_s, ub_s) in enumerate(caps_u)
        ]
        for i, (ua_t, ub_t) in enumerate(caps_u)
    ]
    for m in range(n_modes):
        d_ec = np.hstack([np.vstack([a[m], b[m]]) for a, b in d_ec_list])
        d_ce = np.vstack([np.hstack([a[m], b[m]]) for a, b in d_ce_list])
        d_cap = np.block(
            [[d_cc_cap[i][j][m] for j in range(n_cap)] for i in range(n_cap)]
        )
        eye_cap = np.eye(n_cap * n_sh, dtype=dtype)
        a_modes[m] = np.block(
            [
                [eye_2s, -2.0 * d_ec],
                [-2.0 * (d_ce @ r_cb[m]), eye_cap - 2.0 * d_cap],
            ]
        )
    setup_time = time.perf_counter() - t0

    # Assemble modal RHS via real/complex FFT along phi
    phi_nodes = 2.0 * np.pi * np.arange(n_phi) / n_phi
    coarse_intervals = [(0.0, 0.5 * u_edge), (0.5 * u_edge, u_edge), *caps_u]
    rhs_phys = np.zeros((n_phi, n_c_mode), dtype=dtype)
    for idx_iv, (ua, ub) in enumerate(coarse_intervals):
        un, _ = gl_panel(p_u, ua, ub)
        pp, uu = np.meshgrid(phi_nodes, un, indexing="ij")
        p_pos, _, _ = lens.eval_surface(+1, pp, uu)
        p_neg, _, _ = lens.eval_surface(-1, pp, uu)
        g_pos = -2.0 * free_space_green_3d(p_pos, x_src, pde, param)
        g_neg = -2.0 * free_space_green_3d(p_neg, x_src, pde, param)
        sl = slice(idx_iv * n_sh, (idx_iv + 1) * n_sh)
        rhs_phys[:, sl] = np.hstack([g_pos, g_neg])

    rhs_hat = np.fft.fft(rhs_phys, axis=0)
    t1 = time.perf_counter()
    sol_hat = np.zeros_like(rhs_hat)
    max_iters = 0
    for k_freq in range(n_phi):
        m_idx = min(k_freq, n_phi - k_freq)
        it_m = [0]

        def _cb(_: float, _it: list[int] = it_m) -> None:
            _it[0] += 1

        sol_k, info = gmres(
            a_modes[m_idx],
            rhs_hat[k_freq],
            rtol=rtol,
            atol=0.0,
            restart=min(60, n_c_mode),
            callback=_cb,
            callback_type="pr_norm",
        )
        if info != 0:
            raise RuntimeError(f"3D lens mode {k_freq} GMRES failed (info={info})")
        sol_hat[k_freq] = sol_k
        max_iters = max(max_iters, it_m[0])
    solve_time = time.perf_counter() - t1

    # Reconstruct fine modal densities and transform back to physical phi nodes
    fine_shells: list[tuple[float, float, np.ndarray]] = []
    tilde_hat = sol_hat[:, : 2 * n_sh].copy()
    for x2_m, k_cbo_m, oa, ob in reversed(recon):
        sig_o_hat = np.zeros((n_phi, n_sh), dtype=np.complex128)
        next_hat = np.zeros((n_phi, 2 * n_sh), dtype=np.complex128)
        for k_freq in range(n_phi):
            m_idx = min(k_freq, n_phi - k_freq)
            sig_o = x2_m[m_idx] @ tilde_hat[k_freq]
            sig_o_hat[k_freq] = sig_o
            next_hat[k_freq] = p2 @ tilde_hat[k_freq, :n_sh] - k_cbo_m[m_idx] @ sig_o
        sig_o_phys = np.fft.ifft(sig_o_hat, axis=0)
        if dtype is np.float64:
            sig_o_phys = sig_o_phys.real
        fine_shells.append((oa, ob, sig_o_phys.reshape(n_phi, 2, p_u)))
        tilde_hat = next_hat

    if pb_blk_lens is not None:
        # Expand terminal power-band modal densities on [0, 2*h0] into fine
        # dyadic panels down to machine scale for exact close-to-edge eval.
        tilde_phys = np.fft.ifft(tilde_hat, axis=0)
        if dtype is np.float64:
            tilde_phys = tilde_phys.real
        pb_exp_all: list[list[tuple[int, float, float, np.ndarray]]] = []
        for ip in range(n_phi):
            if np.iscomplexobj(tilde_phys):
                e_re = pb_blk_lens.expand(
                    tilde_phys[ip].real, corner_radius=2.0 * h0
                )
                e_im = pb_blk_lens.expand(
                    tilde_phys[ip].imag, corner_radius=2.0 * h0
                )
                pb_exp_all.append(
                    [
                        (b0, a0, c0, v0 + 1j * v1)
                        for (b0, a0, c0, v0), (_, _, _, v1) in zip(
                            e_re, e_im, strict=True
                        )
                    ]
                )
            else:
                pb_exp_all.append(
                    pb_blk_lens.expand(tilde_phys[ip], corner_radius=2.0 * h0)
                )
        n_pb_pairs = len(pb_exp_all[0]) // 2
        for idx_p in range(n_pb_pairs):
            _, ua_b, ub_b, v0_s1 = pb_exp_all[0][2 * idx_p]
            if ub_b <= 1e-16 * (2.0 * h0):
                continue
            n_q_p = len(v0_s1)
            sig_pair = np.empty((n_phi, 2, n_q_p), dtype=dtype)
            for ip in range(n_phi):
                # branch 1 = lower cap (-1, reversed from CCW), branch 0 = upper (+1)
                sig_pair[ip, 0] = pb_exp_all[ip][2 * idx_p + 1][3]
                sig_pair[ip, 1] = pb_exp_all[ip][2 * idx_p][3][::-1]
            fine_shells.append((ua_b, ub_b, sig_pair))
    else:
        sig_b_hat = np.zeros((n_phi, 2 * n_sh), dtype=np.complex128)
        for k_freq in range(n_phi):
            m_idx = min(k_freq, n_phi - k_freq)
            sig_b_hat[k_freq] = np.linalg.solve(
                m_base[m_idx], tilde_hat[k_freq]
            )
        sig_b_phys = np.fft.ifft(sig_b_hat, axis=0)
        if dtype is np.float64:
            sig_b_phys = sig_b_phys.real
        fine_shells.append(
            (h0, 2.0 * h0, sig_b_phys[:, n_sh:].reshape(n_phi, 2, p_u))
        )
        fine_shells.append(
            (0.0, h0, sig_b_phys[:, :n_sh].reshape(n_phi, 2, p_u))
        )

    sol_phys = np.fft.ifft(sol_hat, axis=0)
    if dtype is np.float64:
        sol_phys = sol_phys.real
    for idx_c, (ua, ub) in enumerate(caps_u):
        sl = slice((2 + idx_c) * n_sh, (3 + idx_c) * n_sh)
        fine_shells.append((ua, ub, sol_phys[:, sl].reshape(n_phi, 2, p_u)))

    # High-order projected Newton + split-sinh close evaluation
    def _eval_close(x_tgt: np.ndarray) -> complex | float:
        rt = math.hypot(float(x_tgt[0]), float(x_tgt[1]))
        zt = float(x_tgt[2])
        phi_t = math.atan2(float(x_tgt[1]), float(x_tgt[0]))
        val = dtype(0.0)
        sy = lens.arc_scale
        for ua, ub, sig_p2u in fine_shells:
            p_loc = sig_p2u.shape[2]
            un, wn = gl_panel(p_loc, ua, ub)
            du = ub - ua
            for ic, cap in enumerate((+1, -1)):
                sig_pu = sig_p2u[:, ic, :]  # (n_phi, p_u)
                u_cand = np.concatenate([[ua], un, [ub]])
                rc, zc, _, _, _ = lens.eval_meridian(cap, u_cand)
                u_cl = float(u_cand[int(np.argmin((rc - rt) ** 2 + (zc - zt) ** 2))])
                eps_u = 1e-6 * du
                for _ in range(10):
                    r0, z0, _, _, _ = lens.eval_meridian(cap, np.array([u_cl]))
                    u_p = min(ub, u_cl + eps_u)
                    u_m = max(ua, u_cl - eps_u)
                    rp, zp, _, _, _ = lens.eval_meridian(cap, np.array([u_p]))
                    rm, zm, _, _, _ = lens.eval_meridian(cap, np.array([u_m]))
                    dr = float(rp[0] - rm[0]) / max(u_p - u_m, 1e-30)
                    dz = float(zp[0] - zm[0]) / max(u_p - u_m, 1e-30)
                    den = dr * dr + dz * dz
                    if den < 1e-30:
                        break
                    num = (rt - float(r0[0])) * dr + (zt - float(z0[0])) * dz
                    step = num / den
                    u_cl = float(np.clip(u_cl + step, ua, ub))
                    if abs(step) < 1e-13 * du:
                        break
                r_cl, z_cl, _, _, _ = lens.eval_meridian(cap, np.array([u_cl]))
                min_d = math.hypot(rt - float(r_cl[0]), zt - float(z_cl[0]))
                r_eff = max(float(r_cl[0]), 0.05 * lens.radius)
                delta_phi = min(0.5 * math.pi, max(min_d / r_eff, 1e-13))
                nq_phi = 96 if delta_phi < 1e-3 else 64
                dphi, wphi = sinh_quad_1d(-math.pi, math.pi, 0.0, delta_phi, nq_phi)
                phi_q = phi_t + dphi
                l_phi = trigonometric_interp_matrix(n_phi, phi_q)
                if min_d < 2.0 * sy * du:
                    nq_u = 40 if min_d < 0.2 * sy * du else 28
                    uq, wuq = sinh_quad_1d(
                        ua, ub, u_cl, max(min_d / sy, 1e-13 * du), nq_u
                    )
                    l_u = barycentric_lagrange_matrix(un, uq)
                    sig_q = l_phi @ sig_pu @ l_u.T
                else:
                    uq, wuq = un, wn
                    sig_q = l_phi @ sig_pu
                rs, zs, nrs, nzs, js = lens.eval_meridian(cap, uq)
                kv = _dlp_axi_3d(
                    rt,
                    zt,
                    rs[None, :],
                    zs[None, :],
                    nrs[None, :],
                    nzs[None, :],
                    dphi[:, None],
                    pde,
                    param,
                )
                val += np.sum(
                    kv * js[None, :] * sig_q * wphi[:, None] * wuq[None, :]
                )
        return val

    x_int = np.array([0.12, -0.08, 0.03], dtype=float)
    phi0 = 0.65
    x_near = np.array(
        [
            (lens.radius - near_edge_distance) * math.cos(phi0),
            (lens.radius - near_edge_distance) * math.sin(phi0),
            0.0,
        ],
        dtype=float,
    )
    u_int = _eval_close(x_int)
    u_near = _eval_close(x_near)
    ex_int = free_space_green_3d(x_int, x_src, pde=pde, param=param)
    ex_near = free_space_green_3d(x_near, x_src, pde=pde, param=param)
    extra_errs: list[float] = []
    if extra_targets is not None:
        et_arr = np.atleast_2d(np.asarray(extra_targets, dtype=float))
        for xt_e in et_arr:
            ue = _eval_close(xt_e)
            exe = free_space_green_3d(xt_e, x_src, pde=pde, param=param)
            extra_errs.append(float(abs(ue - exe) / abs(exe)))

    n_coarse = n_phi * n_c_mode
    n_fine = n_phi * (n_sub + 1 + n_cap) * n_sh
    comp_ratio = float(n_fine) / float(n_coarse)
    return RecursiveRCIP3DEdgeResult(
        geometry=lens.name,
        pde=pde,
        param=float(param),
        n_coarse=n_coarse,
        n_fine=n_fine,
        compression_ratio=comp_ratio,
        flops_reduction=comp_ratio * comp_ratio,
        gmres_iters=max_iters,
        setup_time_s=setup_time,
        solve_time_s=solve_time,
        err_interior=float(abs(u_int - ex_int) / abs(ex_int)),
        err_near_edge=float(abs(u_near - ex_near) / abs(ex_near)),
        near_edge_distance=float(near_edge_distance),
        extra_target_errors=tuple(extra_errs),
    )
