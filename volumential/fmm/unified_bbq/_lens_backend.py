# SPDX-License-Identifier: MIT
"""Reusable multi-source axisymmetric nested RKE-shell RCIP backend for lenses."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.sparse.linalg import gmres

from volumential.fmm.recursive_3d_rcip import (
    SphericalLens3D,
    _assemble_axi_panel_modes,
    _build_2side_step_ops,
    _dlp_axi_3d,
    barycentric_lagrange_matrix,
    free_space_green_3d,
    gl_panel,
    schur_rcip_step,
    sinh_quad_1d,
    trigonometric_interp_matrix,
)


class _AxisymmetricLensRKERecipBackend:
    """Reusable multi-source nested RKE-shell RCIP solver for SphericalLens3D."""

    def __init__(
        self,
        lens: SphericalLens3D,
        pde: str,
        param: float,
        *,
        n_phi: int = 32,
        p_u: int = 10,
        n_sub: int = 22,
    ) -> None:
        self.lens, self.pde, self.param = lens, pde, float(param)
        self.n_phi, self.p_u, self.n_sub = int(n_phi), int(p_u), int(n_sub)
        self.u_edge = 0.5
        self.caps_u: tuple[tuple[float, float], ...] = ((0.5, 0.75), (0.75, 1.0))
        self.dtype: Any = np.complex128 if pde == "helmholtz" else np.float64

        t0 = time.perf_counter()
        n_modes = self.n_phi // 2 + 1
        modes = np.arange(n_modes, dtype=float)
        p2, pw2 = _build_2side_step_ops(self.p_u)
        self.p2, n_sh = p2, 2 * self.p_u
        self.n_sh = n_sh

        def _sh(
            ua_t: float,
            ub_t: float,
            ua_s: float,
            ub_s: float,
            same: bool = False,
            adj: bool = False,
        ) -> np.ndarray:
            u_t, _ = gl_panel(self.p_u, ua_t, ub_t)
            bpp = _assemble_axi_panel_modes(
                lens,
                +1,
                u_t,
                +1,
                ua_s,
                ub_s,
                self.p_u,
                modes,
                pde,
                self.param,
                same=same,
                adj=adj,
            )
            bpm = _assemble_axi_panel_modes(
                lens,
                +1,
                u_t,
                -1,
                ua_s,
                ub_s,
                self.p_u,
                modes,
                pde,
                self.param,
                same=False,
                adj=(same or adj),
            )
            out = np.empty((n_modes, n_sh, n_sh), dtype=self.dtype)
            out[:, : self.p_u, : self.p_u] = out[:, self.p_u :, self.p_u :] = bpp
            out[:, : self.p_u, self.p_u :] = out[:, self.p_u :, : self.p_u] = bpm
            return out

        h0 = self.u_edge * (2.0 ** (-self.n_sub))
        self.h0 = h0
        d_cc, d_cb = (
            _sh(0.0, h0, 0.0, h0, same=True),
            _sh(0.0, h0, h0, 2.0 * h0, adj=True),
        )
        d_bc, d_bb = (
            _sh(h0, 2.0 * h0, 0.0, h0, adj=True),
            _sh(h0, 2.0 * h0, h0, 2.0 * h0, same=True),
        )

        m_base = np.zeros((n_modes, 2 * n_sh, 2 * n_sh), dtype=self.dtype)
        r_cb = np.zeros((n_modes, 2 * n_sh, 2 * n_sh), dtype=self.dtype)
        eye_2s, eye_s = (
            np.eye(2 * n_sh, dtype=self.dtype),
            np.eye(n_sh, dtype=self.dtype),
        )
        for m in range(n_modes):
            m_base[m] = eye_2s - 2.0 * np.block(
                [[d_cc[m], d_cb[m]], [d_bc[m], d_bb[m]]]
            )
            r_cb[m] = np.linalg.inv(m_base[m])

        recon: list[tuple[np.ndarray, np.ndarray, float, float]] = []
        rad = h0
        for _ in range(self.n_sub - 1):
            d_co = _sh(0.0, rad, 2.0 * rad, 4.0 * rad)
            d_bo = _sh(rad, 2.0 * rad, 2.0 * rad, 4.0 * rad, adj=True)
            d_oc = _sh(2.0 * rad, 4.0 * rad, 0.0, rad)
            d_ob = _sh(2.0 * rad, 4.0 * rad, rad, 2.0 * rad, adj=True)
            d_oo = _sh(2.0 * rad, 4.0 * rad, 2.0 * rad, 4.0 * rad, same=True)
            x2_m = np.empty((n_modes, n_sh, 2 * n_sh), dtype=self.dtype)
            k_cbo_m = np.empty((n_modes, 2 * n_sh, n_sh), dtype=self.dtype)
            for m in range(n_modes):
                k_cbo = -2.0 * np.vstack([d_co[m], d_bo[m]])
                k_ocb = -2.0 * np.hstack([d_oc[m], d_ob[m]])
                r_cb[m], x2_m[m] = schur_rcip_step(
                    r_cb[m], k_cbo, k_ocb, eye_s - 2.0 * d_oo[m], p2, pw2
                )
                k_cbo_m[m] = k_cbo
            recon.append((x2_m, k_cbo_m, 2.0 * rad, 4.0 * rad))
            rad *= 2.0

        n_cap = len(self.caps_u)
        self.n_c_mode = (2 + n_cap) * n_sh
        a_modes = np.zeros((n_modes, self.n_c_mode, self.n_c_mode), dtype=self.dtype)
        d_ec_l = [
            (
                _sh(0.0, 0.5 * self.u_edge, ua, ub),
                _sh(0.5 * self.u_edge, self.u_edge, ua, ub, adj=(i == 0)),
            )
            for i, (ua, ub) in enumerate(self.caps_u)
        ]
        d_ce_l = [
            (
                _sh(ua, ub, 0.0, 0.5 * self.u_edge),
                _sh(ua, ub, 0.5 * self.u_edge, self.u_edge, adj=(i == 0)),
            )
            for i, (ua, ub) in enumerate(self.caps_u)
        ]
        d_cc_cap = [
            [
                _sh(ua_t, ub_t, ua_s, ub_s, same=(i == j), adj=(abs(i - j) == 1))
                for j, (ua_s, ub_s) in enumerate(self.caps_u)
            ]
            for i, (ua_t, ub_t) in enumerate(self.caps_u)
        ]
        eye_cap = np.eye(n_cap * n_sh, dtype=self.dtype)
        for m in range(n_modes):
            d_ec = np.hstack([np.vstack([a[m], b[m]]) for a, b in d_ec_l])
            d_ce = np.vstack([np.hstack([a[m], b[m]]) for a, b in d_ce_l])
            d_cap = np.block(
                [[d_cc_cap[i][j][m] for j in range(n_cap)] for i in range(n_cap)]
            )
            a_modes[m] = np.block(
                [
                    [eye_2s, -2.0 * d_ec],
                    [-2.0 * (d_ce @ r_cb[m]), eye_cap - 2.0 * d_cap],
                ]
            )

        self.m_base, self.r_cb, self.recon, self.a_modes = (
            m_base,
            r_cb,
            recon,
            a_modes,
        )
        self.n_coarse = self.n_phi * self.n_c_mode
        self.n_fine = self.n_phi * (self.n_sub + 1 + n_cap) * n_sh
        self.setup_time_s = time.perf_counter() - t0

    def solve_and_evaluate(
        self,
        source_coords: Sequence[np.ndarray],
        targets: np.ndarray,
        *,
        rtol: float = 1e-13,
    ) -> tuple[np.ndarray, list[int], float, float]:
        """Solve modal GMRES for all sources and evaluate batched close targets."""
        n_src, n_phi, p_u, n_sh, n_c_mode = (
            len(source_coords),
            self.n_phi,
            self.p_u,
            self.n_sh,
            self.n_c_mode,
        )
        phi_nodes = 2.0 * np.pi * np.arange(n_phi) / n_phi
        coarse_ivs = [
            (0.0, 0.5 * self.u_edge),
            (0.5 * self.u_edge, self.u_edge),
            *self.caps_u,
        ]
        iv_pos = []
        for ua, ub in coarse_ivs:
            pp, uu = np.meshgrid(phi_nodes, gl_panel(p_u, ua, ub)[0], indexing="ij")
            iv_pos.append(
                (
                    self.lens.eval_surface(+1, pp, uu)[0],
                    self.lens.eval_surface(-1, pp, uu)[0],
                )
            )

        t_s0 = time.perf_counter()
        sol_hats = np.zeros((n_src, n_phi, n_c_mode), dtype=np.complex128)
        iters_per_src: list[int] = []
        for s_i, x_src in enumerate(source_coords):
            xs = np.asarray(x_src, dtype=np.float64)
            rhs_phys = np.zeros((n_phi, n_c_mode), dtype=self.dtype)
            for idx_iv, (p_pos, p_neg) in enumerate(iv_pos):
                rhs_phys[:, idx_iv * n_sh : (idx_iv + 1) * n_sh] = np.hstack(
                    [
                        -2.0 * free_space_green_3d(p_pos, xs, self.pde, self.param),
                        -2.0 * free_space_green_3d(p_neg, xs, self.pde, self.param),
                    ]
                )
            rhs_hat = np.fft.fft(rhs_phys, axis=0)
            max_it = 0
            for k_freq in range(n_phi):
                m_idx, it_m = min(k_freq, n_phi - k_freq), [0]
                sol_k, info = gmres(
                    self.a_modes[m_idx],
                    rhs_hat[k_freq],
                    rtol=rtol,
                    atol=0.0,
                    restart=min(60, n_c_mode),
                    callback=lambda _r, _it=it_m: _it.__setitem__(0, _it[0] + 1),
                    callback_type="pr_norm",
                )
                if info != 0:
                    raise RuntimeError(
                        f"3D lens mode {k_freq} GMRES failed (info={info})"
                    )
                sol_hats[s_i, k_freq], max_it = sol_k, max(max_it, it_m[0])
            iters_per_src.append(max_it)
        solve_time_s = time.perf_counter() - t_s0

        t_e0 = time.perf_counter()

        def _ifft_phys(arr: np.ndarray) -> np.ndarray:
            v = np.fft.ifft(arr, axis=1)
            return v.real if self.dtype is np.float64 else v

        fine_shells: list[tuple[float, float, np.ndarray]] = []
        tilde_hat = sol_hats[:, :, : 2 * n_sh].copy()
        for x2_m, k_cbo_m, oa, ob in reversed(self.recon):
            sig_o_hat = np.zeros((n_src, n_phi, n_sh), dtype=np.complex128)
            next_hat = np.zeros((n_src, n_phi, 2 * n_sh), dtype=np.complex128)
            for k_freq in range(n_phi):
                m_idx = min(k_freq, n_phi - k_freq)
                sig_o = tilde_hat[:, k_freq, :] @ x2_m[m_idx].T
                sig_o_hat[:, k_freq, :] = sig_o
                next_hat[:, k_freq, :] = (
                    tilde_hat[:, k_freq, :n_sh] @ self.p2.T
                    - sig_o @ k_cbo_m[m_idx].T
                )
            fine_shells.append(
                (oa, ob, _ifft_phys(sig_o_hat).reshape(n_src, n_phi, 2, p_u))
            )
            tilde_hat = next_hat

        sig_b_hat = np.zeros((n_src, n_phi, 2 * n_sh), dtype=np.complex128)
        for k_freq in range(n_phi):
            sig_b_hat[:, k_freq, :] = np.linalg.solve(
                self.m_base[min(k_freq, n_phi - k_freq)], tilde_hat[:, k_freq, :].T
            ).T
        sig_b_phys = _ifft_phys(sig_b_hat)
        fine_shells.append(
            (
                self.h0,
                2.0 * self.h0,
                sig_b_phys[:, :, n_sh:].reshape(n_src, n_phi, 2, p_u),
            )
        )
        fine_shells.append(
            (0.0, self.h0, sig_b_phys[:, :, :n_sh].reshape(n_src, n_phi, 2, p_u))
        )
        sol_phys = _ifft_phys(sol_hats)
        for idx_c, (ua, ub) in enumerate(self.caps_u):
            fine_shells.append(
                (
                    ua,
                    ub,
                    sol_phys[:, :, (2 + idx_c) * n_sh : (3 + idx_c) * n_sh].reshape(
                        n_src, n_phi, 2, p_u
                    ),
                )
            )

        t_arr = np.atleast_2d(np.asarray(targets, dtype=np.float64))
        u_out = np.zeros((n_src, len(t_arr)), dtype=self.dtype)
        sy = self.lens.arc_scale
        panel_gl = [gl_panel(p_u, ua, ub) for ua, ub, _ in fine_shells]
        for ti, xt in enumerate(t_arr):
            rt, zt, phi_t = (
                math.hypot(float(xt[0]), float(xt[1])),
                float(xt[2]),
                math.atan2(float(xt[1]), float(xt[0])),
            )
            acc = np.zeros(n_src, dtype=self.dtype)
            for (ua, ub, sig_sp2u), (un, wn) in zip(
                fine_shells, panel_gl, strict=True
            ):
                du = ub - ua
                for ic, cap in enumerate((+1, -1)):
                    u_cand = np.concatenate([[ua], un, [ub]])
                    rc, zc, _, _, _ = self.lens.eval_meridian(cap, u_cand)
                    u_cl = float(
                        u_cand[int(np.argmin((rc - rt) ** 2 + (zc - zt) ** 2))]
                    )
                    eps_u = 1e-6 * du
                    for _ in range(10):
                        r0, z0, _, _, _ = self.lens.eval_meridian(
                            cap, np.array([u_cl])
                        )
                        u_p, u_m = min(ub, u_cl + eps_u), max(ua, u_cl - eps_u)
                        rp, zp, _, _, _ = self.lens.eval_meridian(
                            cap, np.array([u_p])
                        )
                        rm, zm, _, _, _ = self.lens.eval_meridian(
                            cap, np.array([u_m])
                        )
                        dr, dz = (
                            float(rp[0] - rm[0]) / max(u_p - u_m, 1e-30),
                            float(zp[0] - zm[0]) / max(u_p - u_m, 1e-30),
                        )
                        den = dr * dr + dz * dz
                        if den < 1e-30:
                            break
                        step = (
                            (rt - float(r0[0])) * dr + (zt - float(z0[0])) * dz
                        ) / den
                        u_cl = float(np.clip(u_cl + step, ua, ub))
                        if abs(step) < 1e-13 * du:
                            break
                    r_cl, z_cl, _, _, _ = self.lens.eval_meridian(
                        cap, np.array([u_cl])
                    )
                    min_d = math.hypot(rt - float(r_cl[0]), zt - float(z_cl[0]))
                    d_phi = min(
                        0.5 * math.pi,
                        max(
                            min_d / max(float(r_cl[0]), 0.05 * self.lens.radius),
                            1e-13,
                        ),
                    )
                    dphi, wphi = sinh_quad_1d(
                        -math.pi, math.pi, 0.0, d_phi, 96 if d_phi < 1e-3 else 64
                    )
                    l_phi = trigonometric_interp_matrix(n_phi, phi_t + dphi)
                    if min_d < 2.0 * sy * du:
                        uq, wuq = sinh_quad_1d(
                            ua,
                            ub,
                            u_cl,
                            max(min_d / sy, 1e-13 * du),
                            40 if min_d < 0.2 * sy * du else 28,
                        )
                        rs, zs, nrs, nzs, js = self.lens.eval_meridian(cap, uq)
                        kv = _dlp_axi_3d(
                            rt,
                            zt,
                            rs[None, :],
                            zs[None, :],
                            nrs[None, :],
                            nzs[None, :],
                            dphi[:, None],
                            self.pde,
                            self.param,
                        )
                        k_proj = (
                            l_phi.T
                            @ (kv * js[None, :] * wphi[:, None] * wuq[None, :])
                        ) @ barycentric_lagrange_matrix(un, uq)
                    else:
                        rs, zs, nrs, nzs, js = self.lens.eval_meridian(cap, un)
                        kv = _dlp_axi_3d(
                            rt,
                            zt,
                            rs[None, :],
                            zs[None, :],
                            nrs[None, :],
                            nzs[None, :],
                            dphi[:, None],
                            self.pde,
                            self.param,
                        )
                        k_proj = l_phi.T @ (
                            kv * js[None, :] * wphi[:, None] * wn[None, :]
                        )
                    acc += np.einsum("spu,pu->s", sig_sp2u[:, :, ic, :], k_proj)
            u_out[:, ti] = acc
        return u_out, iters_per_src, solve_time_s, time.perf_counter() - t_e0
