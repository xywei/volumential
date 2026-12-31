# SPDX-License-Identifier: MIT
"""Direct 3D level-by-level recursive RCIP solver for variable-dihedral ridges."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence

import numpy as np

from volumential.fmm.recursive_3d_rcip.edge_geometry import (
    RecursiveRCIP3DEdgeResult,
    VariableDihedralRidge3D,
    compute_ridge_equivalent_fine_matvecs,
)
from volumential.fmm.recursive_3d_rcip.primitives import (
    _run_gmres_rhs,
    barycentric_lagrange_matrix,
    dlp_kernel_3d_split,
    free_space_green_3d,
    gl_panel,
    sinh_polar_rect_quad,
    sinh_quad_1d,
    step_prolongation_1d,
    trigonometric_interp_matrix,
)
from volumential.fmm.recursive_3d_rcip.redheffer import schur_rcip_step


def _assemble_ridge_panel_batched(
    surf: VariableDihedralRidge3D,
    cap_t: int,
    u_t_nodes: np.ndarray,
    cap_s: int,
    ua: float,
    ub: float,
    p_u: int,
    n_phi: int,
    pde: str,
    param: float,
    same: bool = False,
    adj: bool = False,
) -> np.ndarray:
    """Fast BLAS-vectorized assembly of a non-axisymmetric ridge DLP block.

    Evaluates source-panel geometry once across all target ``u_t_nodes`` when
    possible and replaces ``einsum`` with batched BLAS ``matmul``.
    """
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    n_ut = len(u_t_nodes)
    phi_nodes = 2.0 * np.pi * np.arange(n_phi) / n_phi
    u_s_nodes, w_u_s = gl_panel(p_u, ua, ub)
    k_mat = np.zeros((n_phi, n_ut, n_phi, p_u), dtype=dtype)
    idx_i = np.arange(n_phi)[:, None]
    idx_m = np.arange(n_phi)[None, :]
    idx_k = (idx_i + idx_m) % n_phi
    du = ub - ua
    sy = surf.radius * math.hypot(1.0, surf.slope_mean)

    if same:
        h_phi_cap = math.pi / 4.0
        for ia, ua_t in enumerate(u_t_nodes):
            pos_t, _, _ = surf.eval_surface(cap_t, phi_nodes, np.full(n_phi, ua_t))
            r_eff = max(surf.radius * (1.0 - float(ua_t)), 1e-6)
            if r_eff < 0.35 * sy * du:
                h_phi = math.pi
                n_tau = max(32, n_phi + 8)
                n_r = 14
                t_brk: tuple[float, ...] = (-3.0, 0.0, 3.0)
            else:
                h_phi = min(h_phi_cap, max(2.0 * du * sy / r_eff, 1e-7))
                n_tau = 12
                n_r = 14
                t_brk = (-3.0, -1.5, 0.0, 1.5, 3.0)
            dphi_loc, us_loc, w_loc = sinh_polar_rect_quad(
                -h_phi,
                h_phi,
                ua,
                ub,
                0.0,
                float(ua_t),
                r_eff,
                sy,
                n_tau=n_tau,
                n_r=n_r,
                tau_breaks=t_brk,
            )
            phi_q = phi_nodes[:, None] + dphi_loc[None, :]
            us_q = np.broadcast_to(us_loc[None, :], phi_q.shape)
            pos_s, nrm_s, jac_s = surf.eval_surface(cap_s, phi_q, us_q)
            kval = (
                dlp_kernel_3d_split(
                    pos_t[:, None, :], pos_s, nrm_s, 1.0, pde, param, "full"
                )
                * jac_s
                * w_loc[None, :]
            )
            l_u = barycentric_lagrange_matrix(u_s_nodes, us_loc)
            l_phi = trigonometric_interp_matrix(n_phi, dphi_loc)
            basis = (l_phi[:, :, None] * l_u[:, None, :]).reshape(
                len(dphi_loc), n_phi * p_u
            )
            k_mat[idx_i, ia, idx_k, :] += (kval @ basis).reshape(n_phi, n_phi, p_u)

            if h_phi < math.pi - 1e-12:
                nq_out = max(32, 2 * n_phi)
                dp1, wp1 = sinh_quad_1d(h_phi, math.pi, 0.0, h_phi, nq_out)
                dphi_out = np.concatenate([-dp1[::-1], dp1])
                wphi_out = np.concatenate([wp1[::-1], wp1])
                l_phi_o = trigonometric_interp_matrix(n_phi, dphi_out)
                phi_q = phi_nodes[:, None, None] + dphi_out[None, :, None]
                pos_s, nrm_s, jac_s = surf.eval_surface(
                    cap_s, phi_q, u_s_nodes[None, None, :]
                )
                kv = (
                    dlp_kernel_3d_split(
                        pos_t[:, None, None, :],
                        pos_s,
                        nrm_s,
                        1.0,
                        pde,
                        param,
                        "full",
                    )
                    * jac_s
                    * wphi_out[None, :, None]
                    * w_u_s[None, None, :]
                )
                k_mat[idx_i, ia, idx_k, :] += np.swapaxes(
                    np.matmul(np.swapaxes(kv, 1, 2), l_phi_o), 1, 2
                )
        return k_mat.reshape(n_phi * n_ut, n_phi * p_u)

    # Non-same panel: batch source evaluation when well-separated (adj=False)
    pp_t, uu_t = np.meshgrid(phi_nodes, u_t_nodes, indexing="ij")
    pos_t_all, _, _ = surf.eval_surface(cap_t, pp_t, uu_t)  # (n_phi, n_ut, 3)

    if not adj:
        u_cl_arr = np.clip(u_t_nodes, ua, ub)
        pp_c, uu_c = np.meshgrid(phi_nodes, u_cl_arr, indexing="ij")
        pos_near_all, _, _ = surf.eval_surface(cap_s, pp_c, uu_c)
        min_d_global = float(
            np.min(np.linalg.norm(pos_t_all - pos_near_all, axis=-1))
        )
        if min_d_global >= 1.5 * sy * du:
            r_eff = max(
                surf.radius * (1.0 - float(np.mean(u_cl_arr))), 0.05 * surf.radius
            )
            delta_phi = min(0.5 * math.pi, max(min_d_global / r_eff, 1e-11))
            nq_phi = (
                max(64, 3 * n_phi) if delta_phi < 5e-2 else max(52, 2 * n_phi + 12)
            )
            dphi, wphi = sinh_quad_1d(-math.pi, math.pi, 0.0, delta_phi, nq_phi)
            l_phi = trigonometric_interp_matrix(n_phi, dphi)
            phi_q = phi_nodes[:, None, None] + dphi[None, :, None]
            pos_s, nrm_s, jac_s = surf.eval_surface(
                cap_s, phi_q, u_s_nodes[None, None, :]
            )
            wt_s = jac_s * wphi[None, :, None] * w_u_s[None, None, :]
            for ia in range(n_ut):
                kv = (
                    dlp_kernel_3d_split(
                        pos_t_all[:, ia, None, None, :],
                        pos_s,
                        nrm_s,
                        1.0,
                        pde,
                        param,
                        "full",
                    )
                    * wt_s
                )
                k_mat[idx_i, ia, idx_k, :] = np.swapaxes(
                    np.matmul(np.swapaxes(kv, 1, 2), l_phi), 1, 2
                )
            return k_mat.reshape(n_phi * n_ut, n_phi * p_u)

    for ia, ua_t in enumerate(u_t_nodes):
        pos_t = pos_t_all[:, ia, :]
        u_cl = float(np.clip(ua_t, ua, ub))
        pos_near, _, _ = surf.eval_surface(cap_s, phi_nodes, np.full(n_phi, u_cl))
        min_d = float(np.min(np.linalg.norm(pos_t - pos_near, axis=-1)))
        r_eff = max(surf.radius * (1.0 - u_cl), 0.05 * surf.radius)
        delta_phi = min(0.5 * math.pi, max(min_d / r_eff, 1e-12))
        nq_phi = (
            max(72, 3 * n_phi)
            if delta_phi < 5e-3
            else (
                max(60, 2 * n_phi + 20)
                if delta_phi < 5e-2
                else max(52, 2 * n_phi + 12)
            )
        )
        dphi, wphi = sinh_quad_1d(-math.pi, math.pi, 0.0, delta_phi, nq_phi)
        l_phi = trigonometric_interp_matrix(n_phi, dphi)
        dist_u = (
            min(abs(float(ua_t) - ua), abs(float(ua_t) - ub))
            if not (ua <= ua_t <= ub)
            else 0.0
        )
        if adj or (min_d < 1.5 * sy * du):
            uq, wuq = sinh_quad_1d(ua, ub, u_cl, max(dist_u, min_d / sy, 1e-12), 26)
            l_u = barycentric_lagrange_matrix(u_s_nodes, uq)
            phi_q = phi_nodes[:, None, None] + dphi[None, :, None]
            pos_s, nrm_s, jac_s = surf.eval_surface(cap_s, phi_q, uq[None, None, :])
            kv = (
                dlp_kernel_3d_split(
                    pos_t[:, None, None, :], pos_s, nrm_s, 1.0, pde, param, "full"
                )
                * jac_s
                * wphi[None, :, None]
                * wuq[None, None, :]
            )
            kv_b = np.matmul(kv, l_u)
        else:
            phi_q = phi_nodes[:, None, None] + dphi[None, :, None]
            pos_s, nrm_s, jac_s = surf.eval_surface(
                cap_s, phi_q, u_s_nodes[None, None, :]
            )
            kv_b = (
                dlp_kernel_3d_split(
                    pos_t[:, None, None, :], pos_s, nrm_s, 1.0, pde, param, "full"
                )
                * jac_s
                * wphi[None, :, None]
                * w_u_s[None, None, :]
            )
        k_mat[idx_i, ia, idx_k, :] = np.swapaxes(
            np.matmul(np.swapaxes(kv_b, 1, 2), l_phi), 1, 2
        )
    return k_mat.reshape(n_phi * n_ut, n_phi * p_u)


def _assemble_ridge_shell_block_fast(
    surf: VariableDihedralRidge3D,
    ua_t: float,
    ub_t: float,
    ua_s: float,
    ub_s: float,
    p_u: int,
    n_phi: int,
    phi_nodes: np.ndarray,
    pde: str,
    param: float,
    *,
    same: bool = False,
    adj: bool = False,
) -> np.ndarray:
    """Assemble a 2-cap ridge shell block with a fast smooth well-separated path."""
    u_t, _ = gl_panel(p_u, ua_t, ub_t)
    if not same and not adj:
        sy = surf.radius * math.hypot(1.0, surf.slope_mean)
        du_s = ub_s - ua_s
        dist_u = min(abs(ua_t - ub_s), abs(ub_t - ua_s))
        d_phys = dist_u * sy
        dphi_grid = 2.0 * math.pi / n_phi
        r_eff = max(surf.radius * (1.0 - 0.5 * (ua_s + ub_s)), 0.05 * surf.radius)
        if d_phys >= 2.0 * sy * du_s and d_phys >= 3.0 * r_eff * dphi_grid:
            u_s, w_s = gl_panel(p_u, ua_s, ub_s)
            pp_t, uu_t = np.meshgrid(phi_nodes, u_t, indexing="ij")
            pp_s, uu_s = np.meshgrid(phi_nodes, u_s, indexing="ij")
            w_2d = dphi_grid * w_s[None, :]
            pos_t_list = [
                surf.eval_surface(cap, pp_t, uu_t)[0].reshape(-1, 3)
                for cap in (+1, -1)
            ]
            src_list = [surf.eval_surface(cap, pp_s, uu_s) for cap in (+1, -1)]
            return np.block(
                [
                    [
                        dlp_kernel_3d_split(
                            pt[:, None, :],
                            ps.reshape(-1, 3)[None, :, :],
                            ns.reshape(-1, 3)[None, :, :],
                            1.0,
                            pde,
                            param,
                            "full",
                        )
                        * (js_arr * w_2d).reshape(1, -1)
                        for ps, ns, js_arr in src_list
                    ]
                    for pt in pos_t_list
                ]
            )

    caps = (+1, -1)
    return np.block(
        [
            [
                _assemble_ridge_panel_batched(
                    surf,
                    ct,
                    u_t,
                    cs,
                    ua_s,
                    ub_s,
                    p_u,
                    n_phi,
                    pde,
                    param,
                    same=(same and ct == cs),
                    adj=((same or adj) if ct != cs else adj),
                )
                for cs in caps
            ]
            for ct in caps
        ]
    )


def _eval_ridge_shells_close_batch(
    surf: VariableDihedralRidge3D,
    fine_shells_batch: Sequence[tuple[float, float, np.ndarray]],
    n_phi: int,
    p_u: int,
    targets: np.ndarray,
    pde: str,
    param: float,
) -> np.ndarray:
    """Evaluate 3D ridge double-layer potentials for batched densities at once.

    Computes the projected 2D Newton closest-point search, ``sinh`` quadrature,
    and 3D kernel evaluation once per target-shell pair and contracts against
    all ``n_rhs`` density vectors simultaneously.

    Parameters:
        surf: :class:`VariableDihedralRidge3D` surface geometry.
        fine_shells_batch: Sequence of ``(ua, ub, sig_batch)`` where
            ``sig_batch`` has shape ``(n_rhs, 2 * n_phi * p_u)``.
        n_phi: Azimuthal station count.
        p_u: Across-edge Gauss-Legendre order per panel.
        targets: Target coordinates of shape ``(n_targets, 3)``.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: PDE parameter.

    Returns:
        Array of shape ``(n_rhs, n_targets)`` containing evaluated potentials.
    """
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    pts = np.atleast_2d(np.asarray(targets, dtype=float))
    n_rhs = int(fine_shells_batch[0][2].shape[0])
    vals = np.zeros((n_rhs, len(pts)), dtype=dtype)
    phi_nodes = 2.0 * np.pi * np.arange(n_phi) / n_phi
    dphi_grid = 2.0 * math.pi / n_phi
    sy = surf.radius * math.hypot(1.0, surf.slope_mean)
    phi_inits = np.arctan2(pts[:, 1], pts[:, 0])

    for ua, ub, sig_batch in fine_shells_batch:
        sig2 = sig_batch.reshape(n_rhs, 2, n_phi, p_u)
        un, wn = gl_panel(p_u, ua, ub)
        du = ub - ua
        u_cand = np.concatenate([[ua], un, [ub]])
        pp_grid, uu_grid = np.meshgrid(phi_nodes, un, indexing="ij")
        w_grid = dphi_grid * wn[None, :]
        r_eff = max(surf.radius * (1.0 - 0.5 * (ua + ub)), 0.05 * surf.radius)
        far_thresh = max(3.5 * sy * du, 3.0 * r_eff * dphi_grid)

        for ic, cap in enumerate((+1, -1)):
            pos_g, nrm_g, jac_g = surf.eval_surface(cap, pp_grid, uu_grid)
            pos_flat = pos_g.reshape(-1, 3)
            nrm_flat = nrm_g.reshape(-1, 3)
            wj_flat = (jac_g * w_grid).reshape(-1)
            sig_ic = sig2[:, ic, :, :]
            wsig_mat = sig_ic.reshape(n_rhs, -1) * wj_flat[None, :]

            for it, x_tgt in enumerate(pts):
                if (
                    float(np.min(np.linalg.norm(pos_flat - x_tgt[None, :], axis=-1)))
                    > far_thresh
                ):
                    kv = dlp_kernel_3d_split(
                        x_tgt[None, :], pos_flat, nrm_flat, 1.0, pde, param, "full"
                    )
                    vals[:, it] += wsig_mat @ kv
                    continue

                phi_t_init = float(phi_inits[it])
                p_cand, _, _ = surf.eval_surface(
                    cap, np.full_like(u_cand, phi_t_init), u_cand
                )
                cand_dists = np.linalg.norm(p_cand - x_tgt[None, :], axis=-1)
                idx_c = int(np.argmin(cand_dists))
                u_cl = float(u_cand[idx_c])
                min_d = float(cand_dists[idx_c])
                phi_cl = phi_t_init
                eps_p = 1e-6

                if min_d < 2.5 * sy * du:
                    eps_u = 1e-6 * du
                    for _ in range(10):
                        p0, _, _ = surf.eval_surface(
                            cap, np.array([phi_cl]), np.array([u_cl])
                        )
                        pp1, _, _ = surf.eval_surface(
                            cap, np.array([phi_cl + eps_p]), np.array([u_cl])
                        )
                        pp0, _, _ = surf.eval_surface(
                            cap, np.array([phi_cl - eps_p]), np.array([u_cl])
                        )
                        u_p = min(ub, u_cl + eps_u)
                        u_m = max(ua, u_cl - eps_u)
                        pu1, _, _ = surf.eval_surface(
                            cap, np.array([phi_cl]), np.array([u_p])
                        )
                        pu0, _, _ = surf.eval_surface(
                            cap, np.array([phi_cl]), np.array([u_m])
                        )
                        jp = (pp1[0] - pp0[0]) / (2.0 * eps_p)
                        ju = (pu1[0] - pu0[0]) / max(u_p - u_m, 1e-30)
                        rv = x_tgt - p0[0]
                        g11 = float(np.dot(jp, jp)) + 1e-18
                        g12 = float(np.dot(jp, ju))
                        g22 = float(np.dot(ju, ju)) + 1e-18
                        b1 = float(np.dot(jp, rv))
                        b2 = float(np.dot(ju, rv))
                        det = max(g11 * g22 - g12 * g12, 1e-30)
                        dp_s = (g22 * b1 - g12 * b2) / det
                        du_s = (-g12 * b1 + g11 * b2) / det
                        phi_cl += float(np.clip(dp_s, -0.2, 0.2))
                        u_cl = float(np.clip(u_cl + du_s, ua, ub))
                        if abs(dp_s) < 1e-13 and abs(du_s) < 1e-13 * du:
                            break
                    p_cl, _, _ = surf.eval_surface(
                        cap, np.array([phi_cl]), np.array([u_cl])
                    )
                    min_d = float(np.linalg.norm(x_tgt - p_cl[0]))

                sp = max(surf.radius * (1.0 - u_cl), 0.05 * surf.radius)
                delta_phi = min(0.5 * math.pi, max(min_d / sp, 1e-13))
                nq_phi = (
                    max(160, 5 * n_phi)
                    if delta_phi < 1e-6
                    else (
                        max(128, 4 * n_phi)
                        if delta_phi < 1e-4
                        else max(72, 2 * n_phi + 16)
                    )
                )
                dphi, wphi = sinh_quad_1d(-math.pi, math.pi, 0.0, delta_phi, nq_phi)
                phi_q_1d = phi_cl + dphi
                l_phi = trigonometric_interp_matrix(n_phi, phi_q_1d)
                if min_d < 2.0 * sy * du:
                    nq_u = (
                        48
                        if min_d < 1e-3 * sy * du
                        else (40 if min_d < 0.2 * sy * du else 28)
                    )
                    uq, wuq = sinh_quad_1d(
                        ua, ub, u_cl, max(min_d / sy, 1e-13 * du), nq_u
                    )
                    l_u = barycentric_lagrange_matrix(un, uq)
                else:
                    uq, wuq = un, wn
                    l_u = None
                pp, uu = np.meshgrid(phi_q_1d, uq, indexing="ij")
                pos_s, nrm_s, jac_s = surf.eval_surface(cap, pp, uu)
                kv_w = (
                    dlp_kernel_3d_split(
                        x_tgt[None, None, :], pos_s, nrm_s, 1.0, pde, param, "full"
                    )
                    * jac_s
                    * wphi[:, None]
                    * wuq[None, :]
                )
                panel_w = (
                    (l_phi.T @ kv_w @ l_u) if l_u is not None else (l_phi.T @ kv_w)
                )
                vals[:, it] += np.einsum("rjk,jk->r", sig_ic, panel_w)
    return vals


def _solve_3d_ridge_recursive_rcip(
    surf: VariableDihedralRidge3D,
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
) -> RecursiveRCIP3DEdgeResult:
    """Coupled buffered-shell Schur RCIP + 2D Newton close eval on curved ridge."""
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    t0 = time.perf_counter()
    p1, pw1 = step_prolongation_1d(p_u)
    n_sh = 2 * n_phi * p_u
    eye_2np = np.eye(2 * n_phi, dtype=float)
    p_step = np.vstack(
        [np.kron(eye_2np, p1[:p_u, :]), np.kron(eye_2np, p1[p_u:, :])]
    )
    pw_step = np.hstack(
        [np.kron(eye_2np, pw1[:, :p_u]), np.kron(eye_2np, pw1[:, p_u:])]
    )
    phi_nodes = 2.0 * np.pi * np.arange(n_phi) / n_phi

    def _sh(
        ua_t: float,
        ub_t: float,
        ua_s: float,
        ub_s: float,
        same: bool = False,
        adj: bool = False,
    ) -> np.ndarray:
        return _assemble_ridge_shell_block_fast(
            surf,
            ua_t,
            ub_t,
            ua_s,
            ub_s,
            p_u,
            n_phi,
            phi_nodes,
            pde,
            param,
            same=same,
            adj=adj,
        )

    h0 = u_edge * (2.0 ** (-n_sub))
    d_base = np.block(
        [
            [_sh(0.0, h0, 0.0, h0, same=True), _sh(0.0, h0, h0, 2.0 * h0, adj=True)],
            [
                _sh(h0, 2.0 * h0, 0.0, h0, adj=True),
                _sh(h0, 2.0 * h0, h0, 2.0 * h0, same=True),
            ],
        ]
    )
    m_base = np.eye(2 * n_sh, dtype=dtype) - 2.0 * d_base
    r_cb = np.linalg.inv(m_base)

    recon: list[tuple[np.ndarray, np.ndarray, float, float]] = []
    rad = h0
    for _ in range(n_sub - 1):
        k_cb_o = -2.0 * np.vstack(
            [
                _sh(0.0, rad, 2.0 * rad, 4.0 * rad, adj=False),
                _sh(rad, 2.0 * rad, 2.0 * rad, 4.0 * rad, adj=True),
            ]
        )
        k_o_cb = -2.0 * np.hstack(
            [
                _sh(2.0 * rad, 4.0 * rad, 0.0, rad, adj=False),
                _sh(2.0 * rad, 4.0 * rad, rad, 2.0 * rad, adj=True),
            ]
        )
        m_oo = np.eye(n_sh, dtype=dtype) - 2.0 * _sh(
            2.0 * rad, 4.0 * rad, 2.0 * rad, 4.0 * rad, same=True
        )
        r_cb, x2 = schur_rcip_step(r_cb, k_cb_o, k_o_cb, m_oo, p_step, pw_step)
        recon.append((x2, k_cb_o, 2.0 * rad, 4.0 * rad))
        rad *= 2.0

    n_cap = len(caps_u)
    d_ec = np.hstack(
        [
            np.vstack(
                [
                    _sh(0.0, 0.5 * u_edge, ua, ub, adj=False),
                    _sh(0.5 * u_edge, u_edge, ua, ub, adj=(idx == 0)),
                ]
            )
            for idx, (ua, ub) in enumerate(caps_u)
        ]
    )
    d_ce = np.vstack(
        [
            np.hstack(
                [
                    _sh(ua, ub, 0.0, 0.5 * u_edge, adj=False),
                    _sh(ua, ub, 0.5 * u_edge, u_edge, adj=(idx == 0)),
                ]
            )
            for idx, (ua, ub) in enumerate(caps_u)
        ]
    )
    d_cc_cap = np.zeros((n_cap * n_sh, n_cap * n_sh), dtype=dtype)
    for i, (ua_t, ub_t) in enumerate(caps_u):
        for j, (ua_s, ub_s) in enumerate(caps_u):
            d_cc_cap[i * n_sh : (i + 1) * n_sh, j * n_sh : (j + 1) * n_sh] = _sh(
                ua_t, ub_t, ua_s, ub_s, same=(i == j), adj=(abs(i - j) == 1)
            )

    a_comp = np.block(
        [
            [np.eye(2 * n_sh, dtype=dtype), -2.0 * d_ec],
            [
                -2.0 * (d_ce @ r_cb),
                np.eye(n_cap * n_sh, dtype=dtype) - 2.0 * d_cc_cap,
            ],
        ]
    )
    setup_time = time.perf_counter() - t0

    def _shell_coords(ua: float, ub: float) -> np.ndarray:
        un, _ = gl_panel(p_u, ua, ub)
        pp, uu = np.meshgrid(phi_nodes, un, indexing="ij")
        p_pos, _, _ = surf.eval_surface(+1, pp, uu)
        p_neg, _, _ = surf.eval_surface(-1, pp, uu)
        return np.vstack([p_pos.reshape(-1, 3), p_neg.reshape(-1, 3)])

    rhs = -2.0 * np.concatenate(
        [
            free_space_green_3d(_shell_coords(0.0, 0.5 * u_edge), x_src, pde, param),
            free_space_green_3d(
                _shell_coords(0.5 * u_edge, u_edge), x_src, pde, param
            ),
            *[
                free_space_green_3d(_shell_coords(ua, ub), x_src, pde, param)
                for ua, ub in caps_u
            ],
        ]
    )

    t1 = time.perf_counter()
    sol, n_it = _run_gmres_rhs(a_comp, rhs, rtol, 100, "3D curved ridge")
    solve_time = time.perf_counter() - t1

    tilde_cur = sol[: 2 * n_sh].copy()
    fine_shells: list[tuple[float, float, np.ndarray]] = []
    for x2, k_cb_o, oa, ob in reversed(recon):
        sig_o = x2 @ tilde_cur
        fine_shells.append((oa, ob, sig_o[None, :]))
        tilde_cur = p_step @ tilde_cur[:n_sh] - k_cb_o @ sig_o
    sig_base = np.linalg.solve(m_base, tilde_cur)
    fine_shells.append((h0, 2.0 * h0, sig_base[None, n_sh:]))
    fine_shells.append((0.0, h0, sig_base[None, :n_sh]))
    for idx, (ua, ub) in enumerate(caps_u):
        sl = slice((2 + idx) * n_sh, (3 + idx) * n_sh)
        fine_shells.append((ua, ub, sol[None, sl]))

    x_int = np.array([0.10, -0.05, 0.02], dtype=float)
    phi0 = 0.7
    p_edge, _, _ = surf.eval_surface(+1, np.array([phi0]), np.array([0.0]))
    inward = np.array([-math.cos(phi0), -math.sin(phi0), 0.0], dtype=float)
    x_near = p_edge[0] + near_edge_distance * inward
    all_tgts = [x_int, x_near]
    if extra_targets is not None:
        all_tgts.extend(list(np.atleast_2d(np.asarray(extra_targets, dtype=float))))
    tgt_arr = np.vstack(all_tgts)
    u_vals = _eval_ridge_shells_close_batch(
        surf, fine_shells, n_phi, p_u, tgt_arr, pde, param
    )[0]
    u_ex = free_space_green_3d(tgt_arr, x_src, pde=pde, param=param)
    rel_errs = np.abs(u_vals - u_ex) / np.abs(u_ex)

    cost = compute_ridge_equivalent_fine_matvecs(
        mode="exact_coupled",
        n_phi=n_phi,
        p_u=p_u,
        n_sub=n_sub,
        gmres_iters=n_it,
        pde=pde,
        n_cap=n_cap,
    )
    comp_ratio = float(cost["compression_ratio"])
    return RecursiveRCIP3DEdgeResult(
        geometry=surf.name,
        pde=pde,
        param=float(param),
        n_coarse=int(cost["n_coarse"]),
        n_fine=int(cost["n_fine"]),
        compression_ratio=comp_ratio,
        flops_reduction=comp_ratio * comp_ratio,
        gmres_iters=n_it,
        setup_time_s=setup_time,
        solve_time_s=solve_time,
        err_interior=float(rel_errs[0]),
        err_near_edge=float(rel_errs[1]),
        near_edge_distance=float(near_edge_distance),
        extra_target_errors=tuple(float(e) for e in rel_errs[2:]),
        l_top=0,
        chebyshev_nodes=(0, 0),
        setup_equiv_fine_matvecs=float(cost["setup_equiv_fine_matvecs"]),
        solve_equiv_fine_matvecs=float(cost["solve_equiv_fine_matvecs"]),
        total_cost_in_equiv_fine_matvecs=float(
            cost["total_cost_in_equiv_fine_matvecs"]
        ),
    )
