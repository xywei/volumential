# SPDX-License-Identifier: MIT
"""Direct 3D level-by-level recursive RCIP solver for variable-dihedral ridges."""

from __future__ import annotations

import math
import time

import numpy as np

from . import edge_geometry as _eg, primitives as _pr, redheffer as _rh


def _ridge_panel_coords(surf, phi_n, p_u: int, ua: float, ub: float):
    pp, uu = np.meshgrid(phi_n, _pr.gl_panel(p_u, ua, ub)[0], indexing="ij")
    return np.vstack([
        surf.eval_surface(c, pp, uu)[0].reshape(-1, 3) for c in (+1, -1)
    ])

def _ridge_eval_targets(surf, near_edge_distance: float, extra_targets):
    phi0 = 0.7
    pe = surf.eval_surface(+1, np.array([phi0]), np.array([0.0]))[0][0]
    tgts = [
        np.array([0.10, -0.05, 0.02]),
        pe + near_edge_distance * np.array([-math.cos(phi0), -math.sin(phi0), 0.0]),
    ]
    if extra_targets is not None:
        tgts.extend(list(np.atleast_2d(np.asarray(extra_targets, dtype=float))))
    return np.vstack(tgts)

def _pack_ridge_result(
    surf, pde: str, param: float, u_v, tarr, x_src, cost, nit: int,
    setup_t: float, solve_t: float, near_edge_distance: float,
    l_top: int = 0, cheb_nodes: tuple[int, int] = (0, 0),
) -> _eg.RecursiveRCIP3DEdgeResult:
    u_ex = _pr.free_space_green_3d(tarr, x_src, pde=pde, param=param)
    errs = np.abs(u_v - u_ex) / np.abs(u_ex)
    cr = float(cost["compression_ratio"])
    return _eg.RecursiveRCIP3DEdgeResult(
        surf.name, pde, float(param), int(cost["n_coarse"]), int(cost["n_fine"]),
        cr, cr * cr, nit, setup_t, solve_t,
        float(errs[0]), float(errs[1]), float(near_edge_distance),
        tuple(float(e) for e in errs[2:]), l_top, cheb_nodes,
        float(cost["setup_equiv_fine_matvecs"]),
        float(cost["solve_equiv_fine_matvecs"]),
        float(cost["total_cost_in_equiv_fine_matvecs"]),
    )

def _assemble_ridge_panel_batched(
    surf, cap_t: int, u_t_nodes, cap_s: int, ua: float, ub: float,
    p_u: int, n_phi: int, pde: str, param: float,
    same: bool = False, adj: bool = False,
):
    dtype, nut = _pr._pde_dtype(pde), len(u_t_nodes)
    phi_n = 2.0 * np.pi * np.arange(n_phi) / n_phi
    us_n, wus = _pr.gl_panel(p_u, ua, ub)
    k_mat = np.zeros((n_phi, nut, n_phi, p_u), dtype=dtype)
    idx_i = np.arange(n_phi)[:, None]
    idx_k = (idx_i + np.arange(n_phi)[None, :]) % n_phi
    du, sy = ub - ua, surf.radius * math.hypot(1.0, surf.slope_mean)

    def _k3(xt, xs, ns):
        return _pr.dlp_kernel_3d_split(xt, xs, ns, 1.0, pde, param, "full")

    def _contract(kv_b, l_phi):
        return np.swapaxes(np.matmul(np.swapaxes(kv_b, 1, 2), l_phi), 1, 2)

    if same:
        for ia, uat in enumerate(u_t_nodes):
            pt = surf.eval_surface(cap_t, phi_n, np.full(n_phi, uat))[0]
            reff = max(surf.radius * (1.0 - float(uat)), 1e-6)
            if reff < 0.35 * sy * du:
                hp, nt, tbrk = math.pi, max(32, n_phi + 8), (-3.0, 0.0, 3.0)
            else:
                hp = min(0.25 * math.pi, max(2.0 * du * sy / reff, 1e-7))
                nt, tbrk = 12, (-3.0, -1.5, 0.0, 1.5, 3.0)
            dpl, usl, wl = _pr.sinh_polar_rect_quad(
                -hp, hp, ua, ub, 0.0, float(uat), reff, sy,
                n_tau=nt, n_r=14, tau_breaks=tbrk,
            )
            pq = phi_n[:, None] + dpl[None, :]
            ps, ns, js = surf.eval_surface(
                cap_s, pq, np.broadcast_to(usl[None, :], pq.shape),
            )
            kv = _k3(pt[:, None, :], ps, ns) * js * wl[None, :]
            lu = _pr.barycentric_lagrange_matrix(us_n, usl)
            lp = _pr.trigonometric_interp_matrix(n_phi, dpl)
            b2 = (lp[:, :, None] * lu[:, None, :]).reshape(len(dpl), n_phi * p_u)
            k_mat[idx_i, ia, idx_k, :] += (kv @ b2).reshape(n_phi, n_phi, p_u)
            if hp < math.pi - 1e-12:
                dp1, wp1 = _pr.sinh_quad_1d(hp, math.pi, 0.0, hp, max(32, 2 * n_phi))
                dpo = np.concatenate([-dp1[::-1], dp1])
                wpo = np.concatenate([wp1[::-1], wp1])
                pq_o = phi_n[:, None, None] + dpo[None, :, None]
                ps, ns, js = surf.eval_surface(cap_s, pq_o, us_n[None, None, :])
                kv = _k3(pt[:, None, None, :], ps, ns) * js
                kv *= wpo[None, :, None] * wus[None, None, :]
                k_mat[idx_i, ia, idx_k, :] += _contract(
                    kv, _pr.trigonometric_interp_matrix(n_phi, dpo),
                )
        return k_mat.reshape(n_phi * nut, n_phi * p_u)
    ppt, uut = np.meshgrid(phi_n, u_t_nodes, indexing="ij")
    pt_all = surf.eval_surface(cap_t, ppt, uut)[0]
    if not adj:
        ucl_a = np.clip(u_t_nodes, ua, ub)
        ppc, uuc = np.meshgrid(phi_n, ucl_a, indexing="ij")
        p_cl = surf.eval_surface(cap_s, ppc, uuc)[0]
        md_g = float(np.min(np.linalg.norm(pt_all - p_cl, axis=-1)))
        if md_g >= 1.5 * sy * du:
            r_m = max(surf.radius * (1 - float(np.mean(ucl_a))), 0.05 * surf.radius)
            dp_sc = min(0.5 * math.pi, max(md_g / r_m, 1e-11))
            nqp = max(64, 3 * n_phi) if dp_sc < 5e-2 else max(52, 2 * n_phi + 12)
            dphi, wphi = _pr.sinh_quad_1d(-math.pi, math.pi, 0.0, dp_sc, nqp)
            lp = _pr.trigonometric_interp_matrix(n_phi, dphi)
            pq_g = phi_n[:, None, None] + dphi[None, :, None]
            ps, ns, js = surf.eval_surface(cap_s, pq_g, us_n[None, None, :])
            wts = js * wphi[None, :, None] * wus[None, None, :]
            for ia in range(nut):
                kv = _k3(pt_all[:, ia, None, None, :], ps, ns)
                k_mat[idx_i, ia, idx_k, :] = _contract(kv * wts, lp)
            return k_mat.reshape(n_phi * nut, n_phi * p_u)
    for ia, uat in enumerate(u_t_nodes):
        pt, ucl = pt_all[:, ia, :], float(np.clip(uat, ua, ub))
        p_cl = surf.eval_surface(cap_s, phi_n, np.full(n_phi, ucl))[0]
        md = float(np.min(np.linalg.norm(pt - p_cl, axis=-1)))
        reff = max(surf.radius * (1.0 - ucl), 0.05 * surf.radius)
        dp_sc = min(0.5 * math.pi, max(md / reff, 1e-12))
        nqp = (
            max(72, 3 * n_phi) if dp_sc < 5e-3
            else (
                max(60, 2 * n_phi + 20) if dp_sc < 5e-2
                else max(52, 2 * n_phi + 12)
            )
        )
        dphi, wphi = _pr.sinh_quad_1d(-math.pi, math.pi, 0.0, dp_sc, nqp)
        lp = _pr.trigonometric_interp_matrix(n_phi, dphi)
        du_t = (
            min(abs(float(uat) - ua), abs(float(uat) - ub))
            if not (ua <= uat <= ub) else 0.0
        )
        use_s = adj or md < 1.5 * sy * du
        uq, wuq = (
            _pr.sinh_quad_1d(ua, ub, ucl, max(du_t, md / sy, 1e-12), 26)
            if use_s else (us_n, wus)
        )
        ps, ns, js = surf.eval_surface(
            cap_s, phi_n[:, None, None] + dphi[None, :, None], uq[None, None, :],
        )
        kv = _k3(pt[:, None, None, :], ps, ns) * js
        kv *= wphi[None, :, None] * wuq[None, None, :]
        kv_u = (
            np.matmul(kv, _pr.barycentric_lagrange_matrix(us_n, uq)) if use_s else kv
        )
        k_mat[idx_i, ia, idx_k, :] = _contract(kv_u, lp)
    return k_mat.reshape(n_phi * nut, n_phi * p_u)

def _assemble_ridge_shell_block_fast(
    surf, ua_t: float, ub_t: float, ua_s: float, ub_s: float,
    p_u: int, n_phi: int, phi_nodes, pde: str, param: float, *,
    same: bool = False, adj: bool = False,
):
    ut = _pr.gl_panel(p_u, ua_t, ub_t)[0]
    if not same and not adj:
        sy = surf.radius * math.hypot(1.0, surf.slope_mean)
        d_ph = min(abs(ua_t - ub_s), abs(ub_t - ua_s)) * sy
        dpg = 2.0 * math.pi / n_phi
        r_m = max(surf.radius * (1.0 - 0.5 * (ua_s + ub_s)), 0.05 * surf.radius)
        if d_ph >= 2.0 * sy * (ub_s - ua_s) and d_ph >= 3.0 * r_m * dpg:
            us, ws = _pr.gl_panel(p_u, ua_s, ub_s)
            ppt, uut = np.meshgrid(phi_nodes, ut, indexing="ij")
            pps, uus = np.meshgrid(phi_nodes, us, indexing="ij")
            w2d = dpg * ws[None, :]
            pts = [
                surf.eval_surface(c, ppt, uut)[0].reshape(-1, 3) for c in (+1, -1)
            ]
            srcs = [surf.eval_surface(c, pps, uus) for c in (+1, -1)]
            return np.block([
                [
                    _pr.dlp_kernel_3d_split(
                        pt[:, None, :], ps.reshape(-1, 3)[None, :, :],
                        ns.reshape(-1, 3)[None, :, :], 1.0, pde, param, "full",
                    ) * (js * w2d).reshape(1, -1)
                    for ps, ns, js in srcs
                ]
                for pt in pts
            ])
    return np.block([
        [
            _assemble_ridge_panel_batched(
                surf, ct, ut, cs, ua_s, ub_s, p_u, n_phi, pde, param,
                same=(same and ct == cs), adj=((same or adj) if ct != cs else adj),
            )
            for cs in (+1, -1)
        ]
        for ct in (+1, -1)
    ])

def _eval_ridge_shells_close_batch(
    surf, fine_shells_batch, n_phi: int, p_u: int, targets, pde: str, param: float,
):
    pts = np.atleast_2d(np.asarray(targets, dtype=float))
    n_rhs = int(fine_shells_batch[0][2].shape[0])
    vals = np.zeros((n_rhs, len(pts)), dtype=_pr._pde_dtype(pde))
    phi_n, dpg = 2.0 * np.pi * np.arange(n_phi) / n_phi, 2.0 * math.pi / n_phi
    sy = surf.radius * math.hypot(1.0, surf.slope_mean)
    phi_init = np.arctan2(pts[:, 1], pts[:, 0])

    def _k3(xt, xs, ns):
        return _pr.dlp_kernel_3d_split(xt, xs, ns, 1.0, pde, param, "full")

    for ua, ub, sbatch in fine_shells_batch:
        sig2 = sbatch.reshape(n_rhs, 2, n_phi, p_u)
        un, wn = _pr.gl_panel(p_u, ua, ub)
        du, u_cand = ub - ua, np.concatenate([[ua], un, [ub]])
        ppg, uug = np.meshgrid(phi_n, un, indexing="ij")
        wg = dpg * wn[None, :]
        r_m = max(surf.radius * (1.0 - 0.5 * (ua + ub)), 0.05 * surf.radius)
        fth = max(3.5 * sy * du, 3.0 * r_m * dpg)
        for ic, cap in enumerate((+1, -1)):
            pg, ng, jg = surf.eval_surface(cap, ppg, uug)
            pf, nf, sic = pg.reshape(-1, 3), ng.reshape(-1, 3), sig2[:, ic, :, :]
            wsm = sic.reshape(n_rhs, -1) * (jg * wg).reshape(1, -1)

            def _pt(p_, u_, _c=cap):
                return surf.eval_surface(_c, np.array([p_]), np.array([u_]))[0][0]

            for it, xt in enumerate(pts):
                if float(np.min(np.linalg.norm(pf - xt[None, :], axis=-1))) > fth:
                    vals[:, it] += wsm @ _k3(xt[None, :], pf, nf)
                    continue
                pti = float(phi_init[it])
                pc_u = surf.eval_surface(cap, np.full_like(u_cand, pti), u_cand)[0]
                cd = np.linalg.norm(pc_u - xt[None, :], axis=-1)
                idx_c = int(np.argmin(cd))
                ucl, md, pcl = float(u_cand[idx_c]), float(cd[idx_c]), pti
                if md < 2.5 * sy * du:
                    ep, eu = 1e-6, 1e-6 * du
                    for _ in range(10):
                        p0 = _pt(pcl, ucl)
                        jp = (_pt(pcl + ep, ucl) - _pt(pcl - ep, ucl)) / (2.0 * ep)
                        up, um = min(ub, ucl + eu), max(ua, ucl - eu)
                        ju = (_pt(pcl, up) - _pt(pcl, um)) / max(up - um, 1e-30)
                        rv = xt - p0
                        g11, g12 = float(jp @ jp) + 1e-18, float(jp @ ju)
                        g22 = float(ju @ ju) + 1e-18
                        b1, b2 = float(jp @ rv), float(ju @ rv)
                        det = max(g11 * g22 - g12 * g12, 1e-30)
                        dps = (g22 * b1 - g12 * b2) / det
                        dus = (-g12 * b1 + g11 * b2) / det
                        pcl += float(np.clip(dps, -0.2, 0.2))
                        ucl = float(np.clip(ucl + dus, ua, ub))
                        if abs(dps) < 1e-13 and abs(dus) < 1e-13 * du:
                            break
                    md = float(np.linalg.norm(xt - _pt(pcl, ucl)))
                rc = max(surf.radius * (1.0 - ucl), 0.05 * surf.radius)
                dp_sc = min(0.5 * math.pi, max(md / rc, 1e-13))
                nqp = (
                    max(160, 5 * n_phi) if dp_sc < 1e-6
                    else (
                        max(128, 4 * n_phi) if dp_sc < 1e-4
                        else max(72, 2 * n_phi + 16)
                    )
                )
                dphi, wphi = _pr.sinh_quad_1d(-math.pi, math.pi, 0.0, dp_sc, nqp)
                pq1 = pcl + dphi
                lp = _pr.trigonometric_interp_matrix(n_phi, pq1)
                if md < 2.0 * sy * du:
                    nqu = (
                        48 if md < 1e-3 * sy * du
                        else (40 if md < 0.2 * sy * du else 28)
                    )
                    uq, wuq = _pr.sinh_quad_1d(
                        ua, ub, ucl, max(md / sy, 1e-13 * du), nqu,
                    )
                    lu = _pr.barycentric_lagrange_matrix(un, uq)
                else:
                    uq, wuq, lu = un, wn, None
                pp, uu = np.meshgrid(pq1, uq, indexing="ij")
                ps, ns, js = surf.eval_surface(cap, pp, uu)
                kvw = _k3(xt[None, None, :], ps, ns) * js
                kvw *= wphi[:, None] * wuq[None, :]
                ker = (lp.T @ kvw @ lu) if lu is not None else (lp.T @ kvw)
                vals[:, it] += np.einsum("rjk,jk->r", sic, ker)
    return vals

def _solve_3d_ridge_recursive_rcip(
    surf, pde: str, param: float, n_phi: int, p_u: int, n_sub: int,
    u_edge: float, caps_u, near_edge_distance: float, x_src, rtol: float,
    extra_targets=None,
) -> _eg.RecursiveRCIP3DEdgeResult:
    dtype, t0 = _pr._pde_dtype(pde), time.perf_counter()
    p1, pw1 = _pr.step_prolongation_1d(p_u)
    n_sh, e2p = 2 * n_phi * p_u, np.eye(2 * n_phi, dtype=float)
    p_st = np.vstack([np.kron(e2p, p1[:p_u, :]), np.kron(e2p, p1[p_u:, :])])
    pw_st = np.hstack([np.kron(e2p, pw1[:, :p_u]), np.kron(e2p, pw1[:, p_u:])])
    phi_n = 2.0 * np.pi * np.arange(n_phi) / n_phi

    def _sh(uat, ubt, uas, ubs, same=False, adj=False):
        return _assemble_ridge_shell_block_fast(
            surf, uat, ubt, uas, ubs, p_u, n_phi, phi_n, pde, param,
            same=same, adj=adj,
        )

    h0 = u_edge * (2.0 ** (-n_sub))
    m_base = np.eye(2 * n_sh, dtype=dtype) - 2.0 * np.block([
        [_sh(0.0, h0, 0.0, h0, True), _sh(0.0, h0, h0, 2 * h0, adj=True)],
        [_sh(h0, 2 * h0, 0.0, h0, adj=True), _sh(h0, 2 * h0, h0, 2 * h0, True)],
    ])
    r_cb, recon, rad = np.linalg.inv(m_base), [], h0
    for _ in range(n_sub - 1):
        kco = -2.0 * np.vstack([
            _sh(0.0, rad, 2 * rad, 4 * rad),
            _sh(rad, 2 * rad, 2 * rad, 4 * rad, adj=True),
        ])
        koc = -2.0 * np.hstack([
            _sh(2 * rad, 4 * rad, 0.0, rad),
            _sh(2 * rad, 4 * rad, rad, 2 * rad, adj=True),
        ])
        moo = np.eye(n_sh, dtype=dtype) - 2.0 * _sh(
            2 * rad, 4 * rad, 2 * rad, 4 * rad, True,
        )
        r_cb, x2 = _rh.schur_rcip_step(r_cb, kco, koc, moo, p_st, pw_st)
        recon.append((x2, kco, 2 * rad, 4 * rad))
        rad *= 2.0
    n_cap = len(caps_u)
    dec = np.hstack([
        np.vstack([
            _sh(0.0, 0.5 * u_edge, a, b),
            _sh(0.5 * u_edge, u_edge, a, b, adj=(i == 0)),
        ])
        for i, (a, b) in enumerate(caps_u)
    ])
    dce = np.vstack([
        np.hstack([
            _sh(a, b, 0.0, 0.5 * u_edge),
            _sh(a, b, 0.5 * u_edge, u_edge, adj=(i == 0)),
        ])
        for i, (a, b) in enumerate(caps_u)
    ])
    dcc = np.block([
        [
            _sh(at, bt, as_, bs_, same=(i == j), adj=(abs(i - j) == 1))
            for j, (as_, bs_) in enumerate(caps_u)
        ]
        for i, (at, bt) in enumerate(caps_u)
    ])
    a_comp = np.block([
        [np.eye(2 * n_sh, dtype=dtype), -2.0 * dec],
        [-2.0 * (dce @ r_cb), np.eye(n_cap * n_sh, dtype=dtype) - 2.0 * dcc],
    ])
    setup_t = time.perf_counter() - t0
    rhs = -2.0 * np.concatenate([
        _pr.free_space_green_3d(
            _ridge_panel_coords(surf, phi_n, p_u, a, b), x_src, pde, param,
        )
        for a, b in [(0.0, 0.5 * u_edge), (0.5 * u_edge, u_edge), *caps_u]
    ])
    t1 = time.perf_counter()
    sol, nit = _pr._run_gmres_rhs(a_comp, rhs, rtol, 100, "3D curved ridge")
    solve_t = time.perf_counter() - t1
    tc, fsh = sol[: 2 * n_sh].copy(), []
    for x2, kco, oa, ob in reversed(recon):
        so = x2 @ tc
        fsh.append((oa, ob, so[None, :]))
        tc = p_st @ tc[:n_sh] - kco @ so
    sb_v = np.linalg.solve(m_base, tc)
    fsh.extend([(h0, 2 * h0, sb_v[None, n_sh:]), (0.0, h0, sb_v[None, :n_sh])])
    fsh.extend(
        (ua, ub, sol[None, (2 + i) * n_sh : (3 + i) * n_sh])
        for i, (ua, ub) in enumerate(caps_u)
    )
    tarr = _ridge_eval_targets(surf, near_edge_distance, extra_targets)
    u_v = _eval_ridge_shells_close_batch(surf, fsh, n_phi, p_u, tarr, pde, param)[0]
    cost = _eg.compute_ridge_equivalent_fine_matvecs(
        mode="exact_coupled", n_phi=n_phi, p_u=p_u, n_sub=n_sub,
        gmres_iters=nit, pde=pde, n_cap=n_cap,
    )
    return _pack_ridge_result(
        surf, pde, param, u_v, tarr, x_src, cost, nit, setup_t, solve_t,
        near_edge_distance,
    )
