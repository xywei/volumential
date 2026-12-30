# SPDX-License-Identifier: MIT
"""2D corner and 3D curved-edge/vertex RCIP multigrid benchmarks and builders."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise
from typing import (
    Any,
    Literal,
)

import numpy as np
from scipy import linalg as sla

from volumential.fmm.octree_bie_multigrid.kernels import eval_multigrid_dl_kernel
from volumential.fmm.octree_bie_multigrid.multigrid import OctreeBIEMultigrid
from volumential.fmm.octree_bie_multigrid.solvers import solve_bie_gmres_mg
from volumential.fmm.octree_bie_multigrid.types import (
    MultigridKernelSpec,
    OctreeMultigridConfig,
)
from volumential.fmm.recursive_3d_rcip import (
    PolygonCurve2D,
    RecursiveVertexDomain3D,
    SphericalLens3D,
    _build_2side_step_ops,
    _compress_cluster_3d,
    _compress_single_corner_2d_fast,
    _dlp_axi_3d,
    _eval_corner_shell_2d,
    _eval_face_quad_block,
    _eval_face_quad_nodes,
    _solve_3d_lens_recursive_rcip,
    dlp_kernel_2d,
    free_space_green_2d,
    free_space_green_3d,
    gl_panel,
    make_2d_lshape,
    make_2d_sharp_wedge,
    make_recursive_cube_domain,
    schur_rcip_step,
)


@dataclass(frozen=True)
class CornerVCycleComparisonResult:
    """Head-to-head comparison of naive vs. RCIP-coupled octree V-cycle."""

    geometry: str
    pde: str
    param: float
    n_sub: int
    n_fine_dofs: int
    n_rcip_dofs: int
    naive_unprecond_iters: int
    naive_vcycle_iters: int
    naive_vcycle_converged: bool
    rcip_unprecond_iters: int
    rcip_vcycle_iters: int
    rcip_vcycle_converged: bool
    rcip_vcycle_levels: int
    rcip_err_interior: float
    naive_vcycle_setup_ms: float
    rcip_vcycle_setup_ms: float


def build_2d_graded_corner_bie(
    curve: PolygonCurve2D,
    *,
    pde: str = "laplace",
    param: float = 0.0,
    order: int = 8,
    n_sub: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble the uncompressed fine graded-mesh 2D corner DLP system."""
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    edges = [0.0] + [2.0 ** (-k) for k in range(n_sub, -1, -1)]
    shells = [_eval_corner_shell_2d(corner, sa, sb,
        order) for corner in curve.corners for sa, sb in pairwise(edges)]
    nodes, normals = np.vstack([s[0] for s in shells]), np.vstack(
        [s[1] for s in shells])
    weights, curv = np.concatenate([s[2] for s in shells]), np.concatenate(
        [s[3] for s in shells])
    k_mat = dlp_kernel_2d(nodes, nodes, normals, pde=pde, param=param,
        curvature_diag=curv)
    a_fine = np.eye(nodes.shape[0], dtype=dtype) - 2.0 * (k_mat * weights[None, :])
    return a_fine, -2.0 * free_space_green_2d(nodes, curve.exterior_source, pde=pde,
        param=param), nodes, normals, weights


def build_2d_rcip_compressed_bie(
    curve: PolygonCurve2D,
    *,
    pde: str = "laplace",
    param: float = 0.0,
    order: int = 12,
    n_sub: int = 16,
    use_doubling: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
list[tuple[np.ndarray, np.ndarray]]]:
    """Assemble the 2D RCIP-compressed system ``I + K_circ R_RCIP``."""
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    n_corners, n_c_per = len(curve.corners), 4 * order
    comp_list, coarse_pos, coarse_nrm, coarse_wts, r_blocks = [], [], [], [], []
    for cid, corner in enumerate(curve.corners):
        comp = _compress_single_corner_2d_fast(corner, order, n_sub, pde, param,
            use_doubling=use_doubling)
        comp_list.append(comp)
        pc, nc, wc, _ = _eval_corner_shell_2d(corner, 0.0, 0.5, order)
        pb, nb, wb, _ = _eval_corner_shell_2d(corner, 0.5, 1.0, order)
        coarse_pos.append(np.vstack([pc, pb]))
        coarse_nrm.append(np.vstack([nc, nb]))
        coarse_wts.append(np.concatenate([wc, wb]))
        r_blocks.append((np.arange(cid * n_c_per, (cid + 1) * n_c_per,
            dtype=np.int64), comp.r_cb))
    a_comp = np.eye(n_corners * n_c_per, dtype=dtype)
    for j in range(n_corners):
        sj, r_j = slice(j * n_c_per, (j + 1) * n_c_per), comp_list[j].r_cb
        for i in range(n_corners):
            if i != j:
                k_ij = -2.0 * (dlp_kernel_2d(coarse_pos[i], coarse_pos[j],
                    coarse_nrm[j], pde, param) * coarse_wts[j][None, :])
                a_comp[slice(i * n_c_per, (i + 1) * n_c_per), sj] += k_ij @ r_j
    nodes, normals, weights = np.vstack(coarse_pos), np.vstack(
        coarse_nrm), np.concatenate(coarse_wts)
    return a_comp, -2.0 * free_space_green_2d(nodes, curve.exterior_source, pde=pde,
        param=param), nodes, normals, weights, r_blocks


def run_2d_corner_vcycle_comparison(
    geometry: Literal["lshape", "wedge20"] = "lshape",
    *,
    pde: str = "laplace",
    param: float = 0.0,
    order: int = 8,
    n_sub: int = 8,
    tol: float = 1e-10,
    maxiter: int = 200,
) -> CornerVCycleComparisonResult:
    """Compare naive uncompressed vs. RCIP-coupled 2D quadtree V-cycle."""
    curve = make_2d_lshape() if geometry == "lshape" else make_2d_sharp_wedge(20.0)
    spec = MultigridKernelSpec(family=pde, dim=2, param=float(param))  # type: ignore[arg-type]

    a_fine, rhs_fine, pts_f, nrm_f, wts_f = build_2d_graded_corner_bie(curve,
        pde=pde, param=param, order=order, n_sub=n_sub)
    res_naive_unp = solve_bie_gmres_mg(lambda v: a_fine @ v, rhs_fine, tol=tol,
        maxiter=maxiter)
    mg_naive = OctreeBIEMultigrid.from_matrix(
        a_fine, nodes=pts_f, normals=nrm_f, weights=wts_f, spec=spec, alpha=1.0,
        beta=-2.0,
        config=OctreeMultigridConfig(poly_degree=2, max_leaf_nodes=2 * order,
        max_bottom_dofs=64, max_tree_depth=5, min_coarse_levels=2,
        list2_mode="exact_galerkin"),
    )
    res_naive_mg = solve_bie_gmres_mg(lambda v: a_fine @ v, rhs_fine,
        preconditioner=mg_naive, tol=tol, maxiter=maxiter)

    a_comp, rhs_comp, pts_c, nrm_c, wts_c, r_blocks = build_2d_rcip_compressed_bie(
        curve, pde=pde, param=param, order=order, n_sub=n_sub)
    res_rcip_unp = solve_bie_gmres_mg(lambda v: a_comp @ v, rhs_comp, tol=tol,
        maxiter=maxiter)
    mg_rcip = OctreeBIEMultigrid.from_matrix(
        a_comp, nodes=pts_c, normals=nrm_c, weights=wts_c, spec=spec, alpha=1.0,
        beta=-2.0, r_rcip_blocks=r_blocks,
        config=OctreeMultigridConfig(poly_degree=2, max_leaf_nodes=2 * order,
        max_bottom_dofs=64, max_tree_depth=5, min_coarse_levels=2,
        list2_mode="skeleton"),
    )
    res_rcip_mg = solve_bie_gmres_mg(lambda v: a_comp @ v, rhs_comp,
        preconditioner=mg_rcip, tol=tol, maxiter=maxiter)

    sig_eff = np.empty_like(res_rcip_mg.solution)
    for idx_arr, blk_r in r_blocks:
        sig_eff[idx_arr] = blk_r @ res_rcip_mg.solution[idx_arr]
    x_int = curve.interior_target[None, :]
    u_num = float(np.real((dlp_kernel_2d(x_int, pts_c, nrm_c, pde=pde,
        param=param) * wts_c[None, :]) @ sig_eff)[0])
    u_ex = float(np.real(free_space_green_2d(x_int, curve.exterior_source, pde=pde,
        param=param))[0])
    return CornerVCycleComparisonResult(
        geometry=curve.name, pde=pde, param=float(param), n_sub=int(n_sub),
        n_fine_dofs=int(a_fine.shape[0]), n_rcip_dofs=int(a_comp.shape[0]),
        naive_unprecond_iters=int(res_naive_unp.n_iterations),
        naive_vcycle_iters=int(res_naive_mg.n_iterations),
        naive_vcycle_converged=bool(res_naive_mg.converged),
        rcip_unprecond_iters=int(res_rcip_unp.n_iterations),
        rcip_vcycle_iters=int(res_rcip_mg.n_iterations),
        rcip_vcycle_converged=bool(res_rcip_mg.converged),
        rcip_vcycle_levels=int(mg_rcip.stats.n_coarse_levels),
        rcip_err_interior=float(abs(u_num - u_ex) / max(abs(u_ex), 1e-30)),
        naive_vcycle_setup_ms=float(mg_naive.stats.total_setup_ms),
        rcip_vcycle_setup_ms=float(mg_rcip.stats.total_setup_ms),
    )


def _eval_lens_surface_grid(
    lens: SphericalLens3D,
    coarse_ivs: list[tuple[float, float]],
    n_phi: int,
    p_u: int,
    *,
    x_src: np.ndarray | None = None,
    pde: str = "laplace",
    param: float = 0.0,
    dtype: Any = np.float64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Sample coordinates, normals, weights (and optional RHS) on a 3D lens."""
    n_sh, n_c_mode = 2 * p_u, len(coarse_ivs) * 2 * p_u
    phi_nodes, dphi_w = 2.0 * math.pi * np.arange(
        n_phi) / n_phi, 2.0 * math.pi / n_phi
    pts, nrm, wts = np.zeros((n_phi, n_c_mode, 3)), np.zeros((n_phi, n_c_mode,
        3)), np.zeros((n_phi, n_c_mode))
    rhs = np.zeros((n_phi, n_c_mode), dtype=dtype) if x_src is not None else None
    for idx_iv, (ua, ub) in enumerate(coarse_ivs):
        un, wn = gl_panel(p_u, ua, ub)
        pp, uu = np.meshgrid(phi_nodes, un, indexing="ij")
        p_pos, n_pos, j_pos = lens.eval_surface(+1, pp, uu)
        p_neg, n_neg, j_neg = lens.eval_surface(-1, pp, uu)
        sl = slice(idx_iv * n_sh, (idx_iv + 1) * n_sh)
        pts[:, sl, :], nrm[:, sl, :] = np.concatenate([p_pos, p_neg],
            axis=1), np.concatenate([n_pos, n_neg], axis=1)
        wts[:, sl] = np.hstack([j_pos * wn[None, :], j_neg * wn[None, :]]) * dphi_w
        if rhs is not None and x_src is not None:
            rhs[:,
                sl] = -2.0 * np.hstack([free_space_green_3d(p_pos, x_src, pde,
                param), free_space_green_3d(p_neg, x_src, pde, param)])
    return pts, nrm, wts, rhs


def run_3d_lens_rcip_vcycle(
    *,
    dihedral_deg: float = 60.0,
    pde: str = "laplace",
    param: float = 0.0,
    n_phi: int = 16,
    p_u: int = 6,
    n_sub: int = 8,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Run 3D Octree V-cycle on the physical-space RCIP 3D curved lens system."""
    lens = SphericalLens3D(half_angle_deg=0.5 * float(dihedral_deg))
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    u_edge, caps_u = 0.5, ((0.5, 0.75), (0.75, 1.0))
    x_src = np.array([1.25, -0.75, 0.95], dtype=np.float64)
    n_sh, n_modes = 2 * p_u, n_phi // 2 + 1
    p2, pw2 = _build_2side_step_ops(p_u)

    def _axi_modal_block(t_iv: tuple[float, float],
        s_iv: tuple[float, float]) -> np.ndarray:
        ut, _ = gl_panel(p_u, t_iv[0], t_iv[1])
        us, ws = gl_panel(p_u, s_iv[0], s_iv[1])
        n_q_phi = max(2 * n_phi, 48)
        wphi = 2.0 * math.pi / n_q_phi
        dphi = np.arange(n_q_phi) * wphi + (0.5 * wphi
            if (abs(t_iv[0] - s_iv[0]) < 1e-14 and abs(t_iv[1] - s_iv[1]) < 1e-14)
            else 0.0)
        blk_phi = np.zeros((n_q_phi, n_sh, n_sh), dtype=dtype)
        for it_c, c_t in enumerate((+1, -1)):
            rt, zt, _, _, _ = lens.eval_meridian(c_t, ut)
            for is_c, c_s in enumerate((+1, -1)):
                rs, zs, nrs, nzs, js = lens.eval_meridian(c_s, us)
                kv = _dlp_axi_3d(rt[None, :, None], zt[None, :, None],
                    rs[None, None, :], zs[None, None, :], nrs[None, None, :],
                    nzs[None, None, :], dphi[:, None, None], pde, param)
                blk_phi[:, it_c * p_u : (it_c + 1) * p_u,
                    is_c * p_u : (is_c + 1) * p_u] = kv * (js * ws)[None, None,
                    :] * wphi
        modes = np.tensordot(np.exp(-1j * np.arange(n_modes)[:, None] * dphi[None,
            :]), blk_phi, axes=([1], [0]))
        return np.real(modes) if dtype is np.float64 else modes

    h0 = u_edge * (2.0 ** (-n_sub))
    r_cb, k_base = np.zeros((n_modes, 2 * n_sh, 2 * n_sh),
        dtype=dtype), np.zeros((n_modes, 2 * n_sh, 2 * n_sh), dtype=dtype)
    eye_2s, eye_1s = np.eye(2 * n_sh, dtype=dtype), np.eye(n_sh, dtype=dtype)
    for i, iv_t in enumerate(((0.0, h0), (h0, 2.0 * h0))):
        for j, iv_s in enumerate(((0.0, h0), (h0, 2.0 * h0))):
            k_base[:, i * n_sh : (i + 1) * n_sh,
                j * n_sh : (j + 1) * n_sh] = _axi_modal_block(iv_t, iv_s)
    for m in range(n_modes):
        r_cb[m] = sla.inv(eye_2s - 2.0 * k_base[m], check_finite=False)

    rad = h0
    for _ in range(n_sub - 1):
        iv0, iv1, iv2 = (0.0, rad), (rad, 2.0 * rad), (2.0 * rad, 4.0 * rad)
        k_cbo = np.concatenate([-2.0 * _axi_modal_block(iv0, iv2),
            -2.0 * _axi_modal_block(iv1, iv2)], axis=1)
        k_ocb = np.concatenate([-2.0 * _axi_modal_block(iv2, iv0),
            -2.0 * _axi_modal_block(iv2, iv1)], axis=2)
        m_oo = eye_1s[None, :, :] - 2.0 * _axi_modal_block(iv2, iv2)
        for m in range(n_modes):
            r_cb[m] = schur_rcip_step(r_cb[m], k_cbo[m], k_ocb[m], m_oo[m], p2,
                pw2)[0]
        rad *= 2.0

    n_cap, edge_ivs = len(caps_u), [(0.0, 0.5 * u_edge), (0.5 * u_edge, u_edge)]
    n_c_mode = (2 + n_cap) * n_sh
    d_ec = np.zeros((n_modes, 2 * n_sh, n_cap * n_sh), dtype=dtype)
    d_ce = np.zeros((n_modes, n_cap * n_sh, 2 * n_sh), dtype=dtype)
    d_cap = np.zeros((n_modes, n_cap * n_sh, n_cap * n_sh), dtype=dtype)
    for ie, eiv in enumerate(edge_ivs):
        for ic, civ in enumerate(caps_u):
            d_ec[:, ie * n_sh : (ie + 1) * n_sh,
                ic * n_sh : (ic + 1) * n_sh] = _axi_modal_block(eiv, civ)
            d_ce[:, ic * n_sh : (ic + 1) * n_sh,
                ie * n_sh : (ie + 1) * n_sh] = _axi_modal_block(civ, eiv)
    for ia, ca in enumerate(caps_u):
        for ib, cb in enumerate(caps_u):
            d_cap[:, ia * n_sh : (ia + 1) * n_sh,
                ib * n_sh : (ib + 1) * n_sh] = _axi_modal_block(ca, cb)
    eye_cap = np.eye(n_cap * n_sh, dtype=dtype)
    a_modes = np.array([np.block([[eye_2s, -2.0 * d_ec[m]],
        [-2.0 * (d_ce[m] @ r_cb[m]),
        eye_cap - 2.0 * d_cap[m]]]) for m in range(n_modes)], dtype=dtype)

    coarse_ivs, n_phys = [*edge_ivs, *caps_u], n_phi * n_c_mode
    pts_p, nrm_p, wts_p, rhs_p = _eval_lens_surface_grid(lens, coarse_ivs, n_phi,
        p_u, x_src=x_src, pde=pde, param=param, dtype=dtype)
    assert rhs_p is not None
    f_dft = np.fft.fft(np.eye(n_phi), axis=0) / math.sqrt(n_phi)
    a_full = np.array([a_modes[min(k, n_phi - k)] for k in range(n_phi)],
        dtype=np.complex128)
    a_phys_c = np.einsum("ik,kab,kj->iajb", f_dft.conj().T, a_full, f_dft,
        optimize=True).reshape(n_phys, n_phys)
    a_phys, rhs_flat = (a_phys_c.real if dtype is np.float64
        else a_phys_c), rhs_p.reshape(n_phys)

    res_unp = solve_bie_gmres_mg(lambda v: a_phys @ v, rhs_flat, tol=tol,
        maxiter=150)
    mg = OctreeBIEMultigrid.from_matrix(
        a_phys, nodes=pts_p.reshape(n_phys, 3), normals=nrm_p.reshape(n_phys, 3),
        weights=wts_p.reshape(n_phys),
        spec=MultigridKernelSpec(family=pde, dim=3, param=float(param)),  # type: ignore[arg-type]
        alpha=1.0, beta=-2.0,
        config=OctreeMultigridConfig(poly_degree=2, max_leaf_nodes=48,
        max_bottom_dofs=192, max_tree_depth=5, min_coarse_levels=2,
        list2_mode="exact_galerkin"),
    )
    res_mg = solve_bie_gmres_mg(lambda v: a_phys @ v, rhs_flat, preconditioner=mg,
        tol=tol, maxiter=150)

    sol_hat = np.fft.fft(res_mg.solution.reshape(n_phi, n_c_mode), axis=0)
    sig_hat = sol_hat.copy()
    for kf in range(n_phi):
        sig_hat[kf, : 2 * n_sh] = r_cb[min(kf, n_phi - kf)] @ sol_hat[kf, : 2 * n_sh]
    n_phi_ev = max(4 * n_phi, 48)
    pad = np.zeros((n_phi_ev, n_c_mode), dtype=np.complex128)
    hp, hn = (n_phi + 1) // 2, n_phi // 2
    pad[:hp] = sig_hat[:hp]
    if hn > 0:
        pad[-hn:] = sig_hat[-hn:]
    if n_phi % 2 == 0:
        pad[hp] = pad[-hn] = 0.5 * sig_hat[hp]
    sig_ev = np.fft.ifft(pad, axis=0) * (float(n_phi_ev) / float(n_phi))
    if dtype is np.float64:
        sig_ev = np.real(sig_ev)

    pts_ev, nrm_ev, wts_ev, _ = _eval_lens_surface_grid(lens, coarse_ivs, n_phi_ev,
        p_u)
    x_int = np.array([[0.12, -0.08, 0.03]], dtype=np.float64)
    pde_fam: Any = pde
    u_int_mg = (eval_multigrid_dl_kernel(x_int, pts_ev.reshape(-1, 3),
        nrm_ev.reshape(-1, 3),
        MultigridKernelSpec(family=pde_fam, dim=3,
        param=float(param))) @ (sig_ev.reshape(-1)
        * wts_ev.reshape(-1)))[0]
    u_int_ex = free_space_green_3d(x_int, x_src, pde=pde, param=param)[0]
    ref_res = _solve_3d_lens_recursive_rcip(lens, pde=pde, param=param, n_phi=n_phi,
        p_u=p_u, n_sub=n_sub, u_edge=u_edge, caps_u=caps_u, near_edge_distance=1e-4,
        x_src=x_src, rtol=tol)
    return {
        "geometry": f"spherical_lens_{dihedral_deg:g}deg", "pde": pde,
        "param": float(param), "n_sub": int(n_sub),
        "n_phys_dofs": int(n_phys), "n_fine_equiv_dofs": int(ref_res.n_fine),
        "unprecond_iters": int(res_unp.n_iterations),
        "rcip_vcycle_iters": int(res_mg.n_iterations),
        "rcip_vcycle_converged": bool(res_mg.converged),
        "rcip_vcycle_levels": int(mg.stats.n_coarse_levels),
        "rcip_vcycle_setup_ms": float(mg.stats.total_setup_ms),
        "rcip_vcycle_rel_res": float(res_mg.final_rel_residual),
        "err_interior": float(abs(u_int_mg - u_int_ex) / max(abs(u_int_ex), 1e-30)),
        "reference_err_interior": float(ref_res.err_interior),
    }


def run_3d_cube_vertex_rcip_vcycle(
    *,
    domain: RecursiveVertexDomain3D | None = None,
    pde: str = "laplace",
    param: float = 0.0,
    p_shell: int = 4,
    n_sub: int = 8,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Run 3D Octree V-cycle on the RCIP-compressed 3D cube vertex system."""
    dom = make_recursive_cube_domain() if domain is None else domain
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    cache: dict[str, Any] = {}
    comps = []
    for cl in dom.clusters:
        if cl.congruence_key not in cache:
            cache[cl.congruence_key] = _compress_cluster_3d(
                cl, p_shell=p_shell, n_sub=n_sub, edge_cuts=dom.edge_cuts,
                pde=pde, param=param, use_doubling=True,
                p_core=max(p_shell + 2, 6) if cl.kind == "smooth" else p_shell,
            )
        comps.append(cache[cl.congruence_key])

    offsets, pts_l, nrm_l, wts_l, q_offs, q_szs, q_planes, q_cids, cur_off = [], [
        ], [], [], [], [], [], [], 0
    for cid, (cl, comp) in enumerate(zip(dom.clusters, comps, strict=True)):
        offsets.append(cur_off)
        for fi, ua, ub, va, vb, qo in comp.outer_quads:
            pq, nq, wq = _eval_face_quad_nodes(cl.faces[fi], ua, ub, va, vb, qo)
            pts_l.append(pq)
            nrm_l.append(nq)
            wts_l.append(wq)
            q_offs.append(cur_off)
            q_szs.append(qo * qo)
            q_planes.append(cl.faces[fi].plane_id)
            q_cids.append(cid)
            cur_off += qo * qo

    n_outer = cur_off
    all_pts, all_nrm, all_wts = np.vstack(pts_l), np.vstack(nrm_l), np.concatenate(
        wts_l)
    k_circ = np.zeros((n_outer, n_outer), dtype=dtype)
    for cj, (cl_s, comp_s) in enumerate(zip(dom.clusters, comps, strict=True)):
        col_cur = offsets[cj]
        for fs, ua, ub, va, vb, qo_s in comp_s.outer_quads:
            face_s, n_col = cl_s.faces[fs], qo_s * qo_s
            col_sl = slice(col_cur, col_cur + n_col)
            col_cur += n_col
            active_q = [qi for qi in range(len(q_planes)) if q_cids[qi] != cj
                and not (face_s.plane_id >= 0 and q_planes[qi] == face_s.plane_id)]
            if active_q:
                idx_rows = np.concatenate([np.arange(q_offs[qi],
                    q_offs[qi] + q_szs[qi]) for qi in active_q])
                k_circ[idx_rows,
                    col_sl] = -2.0 * _eval_face_quad_block(all_pts[idx_rows], face_s,
                    ua, ub, va, vb, qo_s, pde, param, same_quad=False)

    a_comp = np.eye(n_outer, dtype=dtype)
    for cid, comp in enumerate(comps):
        sl = slice(offsets[cid], offsets[cid] + comp.n_per)
        a_comp[:, sl] += k_circ[:, sl] @ comp.r_loc
    rhs = -2.0 * free_space_green_3d(all_pts, dom.exterior_source, pde=pde,
        param=param)
    res_unp = solve_bie_gmres_mg(lambda v: a_comp @ v, rhs, tol=tol, maxiter=150)
    mg = OctreeBIEMultigrid.from_matrix(
        a_comp, nodes=all_pts, normals=all_nrm, weights=all_wts,
        spec=MultigridKernelSpec(family=pde, dim=3, param=float(param)),  # type: ignore[arg-type]
        alpha=1.0, beta=-2.0,
        config=OctreeMultigridConfig(poly_degree=2, max_leaf_nodes=64,
        max_bottom_dofs=256, max_tree_depth=5, min_coarse_levels=2,
        list2_mode="exact_galerkin"),
    )
    res_mg = solve_bie_gmres_mg(lambda v: a_comp @ v, rhs, preconditioner=mg,
        tol=tol, maxiter=150)

    u_num, tgt = dtype(0.0), dom.interior_target[None, :]
    for cid, (cl, comp) in enumerate(zip(dom.clusters, comps, strict=True)):
        sig_c, off_s = comp.r_loc @ res_mg.solution[offsets[cid] : offsets[cid]
            + comp.n_per], 0
        for fs, ua, ub, va, vb, qo in comp.outer_quads:
            u_num += (_eval_face_quad_block(tgt, cl.faces[fs], ua, ub, va, vb, qo,
                pde, param, nq_hi=16) @ sig_c[off_s : off_s + qo * qo])[0]
            off_s += qo * qo
    u_ex = free_space_green_3d(tgt, dom.exterior_source, pde=pde, param=param)[0]
    return {
        "geometry": dom.name, "pde": pde, "param": float(param), "n_sub": int(n_sub),
        "n_rcip_dofs": int(n_outer),
        "n_fine_equiv_dofs": int(sum(c.n_fine_cluster for c in comps)),
        "unprecond_iters": int(res_unp.n_iterations),
        "rcip_vcycle_iters": int(res_mg.n_iterations),
        "rcip_vcycle_converged": bool(res_mg.converged),
        "rcip_vcycle_levels": int(mg.stats.n_coarse_levels),
        "rcip_vcycle_setup_ms": float(mg.stats.total_setup_ms),
        "rcip_vcycle_rel_res": float(res_mg.final_rel_residual),
        "err_interior": float(abs(u_num - u_ex) / max(abs(u_ex), 1e-30)),
    }
