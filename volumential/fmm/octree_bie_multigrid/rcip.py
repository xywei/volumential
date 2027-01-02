# SPDX-License-Identifier: MIT
"""2D corner and 3D curved-edge/vertex RCIP multigrid benchmarks and builders."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Literal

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


def _solve_rcip_mg_pair(
    mat: np.ndarray, rhs: np.ndarray, pts: np.ndarray, nrm: np.ndarray,
    wts: np.ndarray, spec: MultigridKernelSpec, *, max_leaf: int,
    max_bot: int, list2_mode: Literal["skeleton", "exact_galerkin"],
    tol: float, maxiter: int, r_blks: Any = None,
) -> tuple[Any, Any, OctreeBIEMultigrid]:
    ru = solve_bie_gmres_mg(lambda v: mat @ v, rhs, tol=tol, maxiter=maxiter)
    mg = OctreeBIEMultigrid.from_matrix(
        mat, nodes=pts, normals=nrm, weights=wts, spec=spec, alpha=1.0,
        beta=-2.0, r_rcip_blocks=r_blks,
        config=OctreeMultigridConfig(
            poly_degree=2, max_leaf_nodes=max_leaf, max_bottom_dofs=max_bot,
            max_tree_depth=5, min_coarse_levels=2, list2_mode=list2_mode,
        ),
    )
    rm = solve_bie_gmres_mg(
        lambda v: mat @ v, rhs, preconditioner=mg, tol=tol, maxiter=maxiter,
    )
    return ru, rm, mg


def build_2d_graded_corner_bie(
    curve: PolygonCurve2D, *, pde: str = "laplace", param: float = 0.0,
    order: int = 8, n_sub: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble the uncompressed fine graded-mesh 2D corner DLP system."""
    dt = np.complex128 if pde == "helmholtz" else np.float64
    edges = [0.0] + [2.0 ** (-k) for k in range(n_sub, -1, -1)]
    sh = [
        _eval_corner_shell_2d(c, sa, sb, order)
        for c in curve.corners for sa, sb in pairwise(edges)
    ]
    pts, nrm = np.vstack([s[0] for s in sh]), np.vstack([s[1] for s in sh])
    wts = np.concatenate([s[2] for s in sh])
    crv = np.concatenate([s[3] for s in sh])
    k_m = dlp_kernel_2d(pts, pts, nrm, pde=pde, param=param, curvature_diag=crv)
    a_f = np.eye(pts.shape[0], dtype=dt) - 2.0 * (k_m * wts[None, :])
    rhs = -2.0 * free_space_green_2d(
        pts, curve.exterior_source, pde=pde, param=param,
    )
    return a_f, rhs, pts, nrm, wts


def build_2d_rcip_compressed_bie(
    curve: PolygonCurve2D, *, pde: str = "laplace", param: float = 0.0,
    order: int = 12, n_sub: int = 16, use_doubling: bool = True,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    list[tuple[np.ndarray, np.ndarray]],
]:
    """Assemble the 2D RCIP-compressed system ``I + K_circ R_RCIP``."""
    dt = np.complex128 if pde == "helmholtz" else np.float64
    nc, ncp = len(curve.corners), 4 * order
    comps, cp, cn, cw, r_blks = [], [], [], [], []
    for cid, corner in enumerate(curve.corners):
        comp = _compress_single_corner_2d_fast(
            corner, order, n_sub, pde, param, use_doubling=use_doubling,
        )
        comps.append(comp)
        pc, nc_, wc, _ = _eval_corner_shell_2d(corner, 0.0, 0.5, order)
        pb, nb, wb, _ = _eval_corner_shell_2d(corner, 0.5, 1.0, order)
        cp.append(np.vstack([pc, pb]))
        cn.append(np.vstack([nc_, nb]))
        cw.append(np.concatenate([wc, wb]))
        r_blks.append((
            np.arange(cid * ncp, (cid + 1) * ncp, dtype=np.int64), comp.r_cb,
        ))
    a_c = np.eye(nc * ncp, dtype=dt)
    for j in range(nc):
        sj, rj = slice(j * ncp, (j + 1) * ncp), comps[j].r_cb
        for i in range(nc):
            if i != j:
                k_ij = -2.0 * (
                    dlp_kernel_2d(cp[i], cp[j], cn[j], pde, param) * cw[j][None, :]
                )
                a_c[slice(i * ncp, (i + 1) * ncp), sj] += k_ij @ rj
    pts, nrm, wts = np.vstack(cp), np.vstack(cn), np.concatenate(cw)
    rhs = -2.0 * free_space_green_2d(
        pts, curve.exterior_source, pde=pde, param=param,
    )
    return a_c, rhs, pts, nrm, wts, r_blks


def run_2d_corner_vcycle_comparison(
    geometry: Literal["lshape", "wedge20"] = "lshape", *, pde: str = "laplace",
    param: float = 0.0, order: int = 8, n_sub: int = 8, tol: float = 1e-10,
    maxiter: int = 200,
) -> CornerVCycleComparisonResult:
    """Compare naive uncompressed vs. RCIP-coupled 2D quadtree V-cycle."""
    curve = make_2d_lshape() if geometry == "lshape" else make_2d_sharp_wedge(20.0)
    spec = MultigridKernelSpec(
        family=pde, dim=2, param=float(param),  # type: ignore[arg-type]
    )
    af, rf, pf, nf, wf = build_2d_graded_corner_bie(
        curve, pde=pde, param=param, order=order, n_sub=n_sub,
    )
    r_nu, r_nm, mg_n = _solve_rcip_mg_pair(
        af, rf, pf, nf, wf, spec, max_leaf=2 * order, max_bot=64,
        list2_mode="exact_galerkin", tol=tol, maxiter=maxiter,
    )
    ac, rc, pc, nc_, wc, r_blks = build_2d_rcip_compressed_bie(
        curve, pde=pde, param=param, order=order, n_sub=n_sub,
    )
    r_ru, r_rm, mg_r = _solve_rcip_mg_pair(
        ac, rc, pc, nc_, wc, spec, max_leaf=2 * order, max_bot=64,
        list2_mode="skeleton", tol=tol, maxiter=maxiter, r_blks=r_blks,
    )
    sig = np.empty_like(r_rm.solution)
    for idx_a, br in r_blks:
        sig[idx_a] = br @ r_rm.solution[idx_a]
    xi = curve.interior_target[None, :]
    u_n = float(np.real(
        (dlp_kernel_2d(xi, pc, nc_, pde=pde, param=param) * wc[None, :]) @ sig
    )[0])
    u_e = float(np.real(
        free_space_green_2d(xi, curve.exterior_source, pde=pde, param=param)
    )[0])
    return CornerVCycleComparisonResult(
        geometry=curve.name, pde=pde, param=float(param), n_sub=int(n_sub),
        n_fine_dofs=int(af.shape[0]), n_rcip_dofs=int(ac.shape[0]),
        naive_unprecond_iters=int(r_nu.n_iterations),
        naive_vcycle_iters=int(r_nm.n_iterations),
        naive_vcycle_converged=bool(r_nm.converged),
        rcip_unprecond_iters=int(r_ru.n_iterations),
        rcip_vcycle_iters=int(r_rm.n_iterations),
        rcip_vcycle_converged=bool(r_rm.converged),
        rcip_vcycle_levels=int(mg_r.stats.n_coarse_levels),
        rcip_err_interior=float(abs(u_n - u_e) / max(abs(u_e), 1e-30)),
        naive_vcycle_setup_ms=float(mg_n.stats.total_setup_ms),
        rcip_vcycle_setup_ms=float(mg_r.stats.total_setup_ms),
    )


def _eval_lens_surface_grid(
    lens: SphericalLens3D, coarse_ivs: list[tuple[float, float]], n_phi: int,
    p_u: int, *, x_src: np.ndarray | None = None, pde: str = "laplace",
    param: float = 0.0, dtype: Any = np.float64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    n_sh, ncm = 2 * p_u, len(coarse_ivs) * 2 * p_u
    phi_n, dw = 2.0 * math.pi * np.arange(n_phi) / n_phi, 2.0 * math.pi / n_phi
    pts, nrm = np.zeros((n_phi, ncm, 3)), np.zeros((n_phi, ncm, 3))
    wts = np.zeros((n_phi, ncm))
    rhs = np.zeros((n_phi, ncm), dtype=dtype) if x_src is not None else None
    for i, (ua, ub) in enumerate(coarse_ivs):
        un, wn = gl_panel(p_u, ua, ub)
        pp, uu = np.meshgrid(phi_n, un, indexing="ij")
        p1, n1, j1 = lens.eval_surface(+1, pp, uu)
        p2, n2, j2 = lens.eval_surface(-1, pp, uu)
        sl = slice(i * n_sh, (i + 1) * n_sh)
        pts[:, sl, :] = np.concatenate([p1, p2], axis=1)
        nrm[:, sl, :] = np.concatenate([n1, n2], axis=1)
        wts[:, sl] = np.hstack([j1 * wn[None, :], j2 * wn[None, :]]) * dw
        if rhs is not None and x_src is not None:
            rhs[:, sl] = -2.0 * np.hstack([
                free_space_green_3d(p1, x_src, pde, param),
                free_space_green_3d(p2, x_src, pde, param),
            ])
    return pts, nrm, wts, rhs


def run_3d_lens_rcip_vcycle(
    *, dihedral_deg: float = 60.0, pde: str = "laplace", param: float = 0.0,
    n_phi: int = 16, p_u: int = 6, n_sub: int = 8, tol: float = 1e-10,
) -> dict[str, Any]:
    """Run 3D Octree V-cycle on the physical-space RCIP 3D curved lens system."""
    lens = SphericalLens3D(half_angle_deg=0.5 * float(dihedral_deg))
    dt = np.complex128 if pde == "helmholtz" else np.float64
    u_edge, caps_u = 0.5, ((0.5, 0.75), (0.75, 1.0))
    x_src = np.array([1.25, -0.75, 0.95])
    n_sh, n_m = 2 * p_u, n_phi // 2 + 1
    p2, pw2 = _build_2side_step_ops(p_u)

    def _amb(ti: tuple[float, float], si: tuple[float, float]) -> np.ndarray:
        ut, _ = gl_panel(p_u, ti[0], ti[1])
        us, ws = gl_panel(p_u, si[0], si[1])
        nq = max(2 * n_phi, 48)
        wp = 2.0 * math.pi / nq
        same = abs(ti[0] - si[0]) < 1e-14 and abs(ti[1] - si[1]) < 1e-14
        dp = np.arange(nq) * wp + (0.5 * wp if same else 0.0)
        bp = np.zeros((nq, n_sh, n_sh), dtype=dt)
        for itc, ct in enumerate((+1, -1)):
            rt, zt, _, _, _ = lens.eval_meridian(ct, ut)
            for isc, cs in enumerate((+1, -1)):
                rs, zs, nrs, nzs, js = lens.eval_meridian(cs, us)
                kv = _dlp_axi_3d(
                    rt[None, :, None], zt[None, :, None], rs[None, None, :],
                    zs[None, None, :], nrs[None, None, :], nzs[None, None, :],
                    dp[:, None, None], pde, param,
                )
                bp[:, itc * p_u : (itc + 1) * p_u, isc * p_u : (isc + 1) * p_u] = (
                    kv * (js * ws)[None, None, :] * wp
                )
        md = np.tensordot(
            np.exp(-1j * np.arange(n_m)[:, None] * dp[None, :]), bp, axes=([1], [0]),
        )
        return np.real(md) if dt is np.float64 else md

    def _grid_blk(
        ivs_t: Sequence[tuple[float, float]], ivs_s: Sequence[tuple[float, float]],
    ) -> np.ndarray:
        out = np.zeros((n_m, len(ivs_t) * n_sh, len(ivs_s) * n_sh), dtype=dt)
        for i, it in enumerate(ivs_t):
            for j, js in enumerate(ivs_s):
                out[:, i * n_sh : (i + 1) * n_sh, j * n_sh : (j + 1) * n_sh] = _amb(
                    it, js,
                )
        return out

    h0 = u_edge * (2.0 ** (-n_sub))
    e2, e1 = np.eye(2 * n_sh, dtype=dt), np.eye(n_sh, dtype=dt)
    kb = _grid_blk(((0.0, h0), (h0, 2.0 * h0)), ((0.0, h0), (h0, 2.0 * h0)))
    r_cb = np.array(
        [sla.inv(e2 - 2.0 * kb[m], check_finite=False) for m in range(n_m)], dt,
    )
    rad = h0
    for _ in range(n_sub - 1):
        i0, i1, i2 = (0.0, rad), (rad, 2.0 * rad), (2.0 * rad, 4.0 * rad)
        kcbo = np.concatenate([-2.0 * _amb(i0, i2), -2.0 * _amb(i1, i2)], axis=1)
        kocb = np.concatenate([-2.0 * _amb(i2, i0), -2.0 * _amb(i2, i1)], axis=2)
        moo = e1[None, :, :] - 2.0 * _amb(i2, i2)
        for m in range(n_m):
            r_cb[m] = schur_rcip_step(r_cb[m], kcbo[m], kocb[m], moo[m], p2, pw2)[0]
        rad *= 2.0
    eivs = [(0.0, 0.5 * u_edge), (0.5 * u_edge, u_edge)]
    dec, dce = _grid_blk(eivs, caps_u), _grid_blk(caps_u, eivs)
    dcap = _grid_blk(caps_u, caps_u)
    ecap = np.eye(len(caps_u) * n_sh, dtype=dt)
    am = np.array([
        np.block([
            [e2, -2.0 * dec[m]],
            [-2.0 * (dce[m] @ r_cb[m]), ecap - 2.0 * dcap[m]],
        ])
        for m in range(n_m)
    ], dtype=dt)
    civs, ncm = [*eivs, *caps_u], (2 + len(caps_u)) * n_sh
    n_p = n_phi * ncm
    pp, np_, wp, rp = _eval_lens_surface_grid(
        lens, civs, n_phi, p_u, x_src=x_src, pde=pde, param=param, dtype=dt,
    )
    assert rp is not None
    fd = np.fft.fft(np.eye(n_phi), axis=0) / math.sqrt(n_phi)
    af = np.array([am[min(k, n_phi - k)] for k in range(n_phi)], np.complex128)
    apc = np.einsum("ik,kab,kj->iajb", fd.conj().T, af, fd, optimize=True).reshape(
        n_p, n_p,
    )
    ap = apc.real if dt is np.float64 else apc
    spec = MultigridKernelSpec(
        family=pde, dim=3, param=float(param),  # type: ignore[arg-type]
    )
    ru, rm, mg = _solve_rcip_mg_pair(
        ap, rp.reshape(n_p), pp.reshape(n_p, 3), np_.reshape(n_p, 3),
        wp.reshape(n_p), spec, max_leaf=48, max_bot=192,
        list2_mode="exact_galerkin", tol=tol, maxiter=150,
    )
    sh = np.fft.fft(rm.solution.reshape(n_phi, ncm), axis=0)
    sigh = sh.copy()
    for kf in range(n_phi):
        sigh[kf, : 2 * n_sh] = r_cb[min(kf, n_phi - kf)] @ sh[kf, : 2 * n_sh]
    npe = max(4 * n_phi, 48)
    pad = np.zeros((npe, ncm), np.complex128)
    hp, hn = (n_phi + 1) // 2, n_phi // 2
    pad[:hp] = sigh[:hp]
    if hn > 0:
        pad[-hn:] = sigh[-hn:]
    if n_phi % 2 == 0:
        pad[hp] = pad[-hn] = 0.5 * sigh[hp]
    sev = np.fft.ifft(pad, axis=0) * (float(npe) / float(n_phi))
    sev = np.real(sev) if dt is np.float64 else sev
    pe, ne, we, _ = _eval_lens_surface_grid(lens, civs, npe, p_u)
    xi = np.array([[0.12, -0.08, 0.03]])
    um = (eval_multigrid_dl_kernel(
        xi, pe.reshape(-1, 3), ne.reshape(-1, 3), spec,
    ) @ (sev.reshape(-1) * we.reshape(-1)))[0]
    ue = free_space_green_3d(xi, x_src, pde=pde, param=param)[0]
    ref = _solve_3d_lens_recursive_rcip(
        lens, pde=pde, param=param, n_phi=n_phi, p_u=p_u, n_sub=n_sub,
        u_edge=u_edge, caps_u=caps_u, near_edge_distance=1e-4, x_src=x_src, rtol=tol,
    )
    return {
        "geometry": f"spherical_lens_{dihedral_deg:g}deg", "pde": pde,
        "param": float(param), "n_sub": int(n_sub), "n_phys_dofs": int(n_p),
        "n_fine_equiv_dofs": int(ref.n_fine),
        "unprecond_iters": int(ru.n_iterations),
        "rcip_vcycle_iters": int(rm.n_iterations),
        "rcip_vcycle_converged": bool(rm.converged),
        "rcip_vcycle_levels": int(mg.stats.n_coarse_levels),
        "rcip_vcycle_setup_ms": float(mg.stats.total_setup_ms),
        "rcip_vcycle_rel_res": float(rm.final_rel_residual),
        "err_interior": float(abs(um - ue) / max(abs(ue), 1e-30)),
        "reference_err_interior": float(ref.err_interior),
    }


def run_3d_cube_vertex_rcip_vcycle(
    *, domain: RecursiveVertexDomain3D | None = None, pde: str = "laplace",
    param: float = 0.0, p_shell: int = 4, n_sub: int = 8, tol: float = 1e-10,
) -> dict[str, Any]:
    """Run 3D Octree V-cycle on the RCIP-compressed 3D cube vertex system."""
    dom = make_recursive_cube_domain() if domain is None else domain
    dt = np.complex128 if pde == "helmholtz" else np.float64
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
    offs, pl, nl, wl, q_o, q_s, q_p, q_c, cur = [], [], [], [], [], [], [], [], 0
    for cid, (cl, comp) in enumerate(zip(dom.clusters, comps, strict=True)):
        offs.append(cur)
        for fi, ua, ub, va, vb, qo in comp.outer_quads:
            pq, nq, wq = _eval_face_quad_nodes(cl.faces[fi], ua, ub, va, vb, qo)
            pl.append(pq)
            nl.append(nq)
            wl.append(wq)
            q_o.append(cur)
            q_s.append(qo * qo)
            q_p.append(cl.faces[fi].plane_id)
            q_c.append(cid)
            cur += qo * qo
    pts, nrm, wts = np.vstack(pl), np.vstack(nl), np.concatenate(wl)
    k_c = np.zeros((cur, cur), dtype=dt)
    for cj, (cl_s, cs) in enumerate(zip(dom.clusters, comps, strict=True)):
        col = offs[cj]
        for fs, ua, ub, va, vb, qos in cs.outer_quads:
            face, nc = cl_s.faces[fs], qos * qos
            csl, col = slice(col, col + nc), col + nc
            act = [
                qi for qi in range(len(q_p))
                if q_c[qi] != cj
                and not (face.plane_id >= 0 and q_p[qi] == face.plane_id)
            ]
            if act:
                ir = np.concatenate(
                    [np.arange(q_o[qi], q_o[qi] + q_s[qi]) for qi in act]
                )
                k_c[ir, csl] = -2.0 * _eval_face_quad_block(
                    pts[ir], face, ua, ub, va, vb, qos, pde, param, same_quad=False,
                )
    ac = np.eye(cur, dtype=dt)
    for cid, comp in enumerate(comps):
        sl = slice(offs[cid], offs[cid] + comp.n_per)
        ac[:, sl] += k_c[:, sl] @ comp.r_loc
    rhs = -2.0 * free_space_green_3d(pts, dom.exterior_source, pde=pde, param=param)
    spec = MultigridKernelSpec(
        family=pde, dim=3, param=float(param),  # type: ignore[arg-type]
    )
    ru, rm, mg = _solve_rcip_mg_pair(
        ac, rhs, pts, nrm, wts, spec, max_leaf=64, max_bot=256,
        list2_mode="exact_galerkin", tol=tol, maxiter=150,
    )
    un, tgt = dt(0.0), dom.interior_target[None, :]
    for cid, (cl, comp) in enumerate(zip(dom.clusters, comps, strict=True)):
        sc, os_ = comp.r_loc @ rm.solution[offs[cid] : offs[cid] + comp.n_per], 0
        for fs, ua, ub, va, vb, qo in comp.outer_quads:
            un += (
                _eval_face_quad_block(
                    tgt, cl.faces[fs], ua, ub, va, vb, qo, pde, param, nq_hi=16,
                ) @ sc[os_ : os_ + qo * qo]
            )[0]
            os_ += qo * qo
    ue = free_space_green_3d(tgt, dom.exterior_source, pde=pde, param=param)[0]
    return {
        "geometry": dom.name, "pde": pde, "param": float(param), "n_sub": int(n_sub),
        "n_rcip_dofs": int(cur),
        "n_fine_equiv_dofs": int(sum(c.n_fine_cluster for c in comps)),
        "unprecond_iters": int(ru.n_iterations),
        "rcip_vcycle_iters": int(rm.n_iterations),
        "rcip_vcycle_converged": bool(rm.converged),
        "rcip_vcycle_levels": int(mg.stats.n_coarse_levels),
        "rcip_vcycle_setup_ms": float(mg.stats.total_setup_ms),
        "rcip_vcycle_rel_res": float(rm.final_rel_residual),
        "err_interior": float(abs(un - ue) / max(abs(ue), 1e-30)),
    }
