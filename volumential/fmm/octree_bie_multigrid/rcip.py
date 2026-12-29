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
    """Assemble the uncompressed fine graded-mesh 2D corner DLP system.

    Returns ``(A_fine, rhs, nodes, normals, weights)`` where ``A_fine = I - 2 K``
    on all ``n_sub + 1`` dyadic shells around every corner of *curve*.
    """
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    pts_list: list[np.ndarray] = []
    nrm_list: list[np.ndarray] = []
    wt_list: list[np.ndarray] = []
    curv_list: list[np.ndarray] = []

    edges = [0.0] + [2.0 ** (-k) for k in range(n_sub, -1, -1)]
    for corner in curve.corners:
        for sa, sb in pairwise(edges):
            p_sh, n_sh, w_sh, c_sh = _eval_corner_shell_2d(corner, sa, sb, order)
            pts_list.append(p_sh)
            nrm_list.append(n_sh)
            wt_list.append(w_sh)
            curv_list.append(c_sh)

    nodes = np.vstack(pts_list)
    normals = np.vstack(nrm_list)
    weights = np.concatenate(wt_list)
    curv = np.concatenate(curv_list)
    n_tot = int(nodes.shape[0])

    k_mat = dlp_kernel_2d(
        nodes, nodes, normals, pde=pde, param=param, curvature_diag=curv
    )
    a_fine = np.eye(n_tot, dtype=dtype) - 2.0 * (k_mat * weights[None, :])
    rhs = -2.0 * free_space_green_2d(
        nodes, curve.exterior_source, pde=pde, param=param
    )
    return a_fine, rhs, nodes, normals, weights


def build_2d_rcip_compressed_bie(
    curve: PolygonCurve2D,
    *,
    pde: str = "laplace",
    param: float = 0.0,
    order: int = 12,
    n_sub: int = 16,
    use_doubling: bool = True,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[tuple[np.ndarray, np.ndarray]],
]:
    """Assemble the 2D RCIP-compressed system ``I + K_circ R_RCIP``.

    Returns ``(A_comp, rhs, nodes, normals, weights, r_rcip_blocks)``.
    """
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    n_corners = len(curve.corners)
    n_sh = 2 * order
    n_c_per = 2 * n_sh
    n_coarse = n_corners * n_c_per

    comp_list = []
    coarse_pos: list[np.ndarray] = []
    coarse_nrm: list[np.ndarray] = []
    coarse_wts: list[np.ndarray] = []
    r_blocks: list[tuple[np.ndarray, np.ndarray]] = []

    for cid, corner in enumerate(curve.corners):
        comp = _compress_single_corner_2d_fast(
            corner, order, n_sub, pde, param, use_doubling=use_doubling
        )
        comp_list.append(comp)
        pc, nc, wc, _ = _eval_corner_shell_2d(corner, 0.0, 0.5, order)
        pb, nb, wb, _ = _eval_corner_shell_2d(corner, 0.5, 1.0, order)
        coarse_pos.append(np.vstack([pc, pb]))
        coarse_nrm.append(np.vstack([nc, nb]))
        coarse_wts.append(np.concatenate([wc, wb]))
        sl_idx = np.arange(cid * n_c_per, (cid + 1) * n_c_per, dtype=np.int64)
        r_blocks.append((sl_idx, comp.r_cb))

    k_circ = np.zeros((n_coarse, n_coarse), dtype=dtype)
    for i in range(n_corners):
        sl_i = slice(i * n_c_per, (i + 1) * n_c_per)
        for j in range(n_corners):
            if i == j:
                continue
            sl_j = slice(j * n_c_per, (j + 1) * n_c_per)
            k_circ[sl_i, sl_j] = -2.0 * (
                dlp_kernel_2d(
                    coarse_pos[i], coarse_pos[j], coarse_nrm[j], pde, param
                )
                * coarse_wts[j][None, :]
            )

    a_comp = np.eye(n_coarse, dtype=dtype)
    for j in range(n_corners):
        sl_j = slice(j * n_c_per, (j + 1) * n_c_per)
        a_comp[:, sl_j] += k_circ[:, sl_j] @ comp_list[j].r_cb

    nodes = np.vstack(coarse_pos)
    normals = np.vstack(coarse_nrm)
    weights = np.concatenate(coarse_wts)
    rhs = -2.0 * free_space_green_2d(
        nodes, curve.exterior_source, pde=pde, param=param
    )
    return a_comp, rhs, nodes, normals, weights, r_blocks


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
    """Compare naive uncompressed vs. RCIP-coupled 2D quadtree V-cycle.

    On graded corner meshes, the naive uncompressed V-cycle operates on
    fixed-capacity quadtree leaf boxes (without inverting the entire corner in
    a single smoother block), exposing how non-compact corner spectra cause
    iteration growth with ``n_sub``, whereas RCIP-coupled octree V-cycle
    achieves mesh-independent :math:`O(1)` GMRES iterations.
    """
    curve = make_2d_lshape() if geometry == "lshape" else make_2d_sharp_wedge(20.0)
    spec = MultigridKernelSpec(
        family=pde,  # type: ignore[arg-type]
        dim=2,
        param=float(param),
    )

    # 1. Naive uncompressed graded fine system
    a_fine, rhs_fine, pts_f, nrm_f, wts_f = build_2d_graded_corner_bie(
        curve, pde=pde, param=param, order=order, n_sub=n_sub
    )
    res_naive_unp = solve_bie_gmres_mg(
        lambda v: a_fine @ v, rhs_fine, tol=tol, maxiter=maxiter
    )

    # Naive V-cycle uses bounded leaf boxes (fixed depth cap <= 4 so we do not
    # put a single-box direct solver around all n_sub graded shells, and fixed
    # poly degree p=2)
    cfg_naive = OctreeMultigridConfig(
        poly_degree=2,
        max_leaf_nodes=2 * order,
        max_bottom_dofs=64,
        max_tree_depth=5,
        min_coarse_levels=2,
        list2_mode="exact_galerkin",
    )
    mg_naive = OctreeBIEMultigrid.from_matrix(
        a_fine,
        nodes=pts_f,
        normals=nrm_f,
        weights=wts_f,
        spec=spec,
        alpha=1.0,
        beta=-2.0,
        config=cfg_naive,
    )
    res_naive_mg = solve_bie_gmres_mg(
        lambda v: a_fine @ v,
        rhs_fine,
        preconditioner=mg_naive,
        tol=tol,
        maxiter=maxiter,
    )

    # 2. RCIP-compressed system + Octree V-cycle
    a_comp, rhs_comp, pts_c, nrm_c, wts_c, r_blocks = build_2d_rcip_compressed_bie(
        curve, pde=pde, param=param, order=order, n_sub=n_sub
    )
    res_rcip_unp = solve_bie_gmres_mg(
        lambda v: a_comp @ v, rhs_comp, tol=tol, maxiter=maxiter
    )
    cfg_rcip = OctreeMultigridConfig(
        poly_degree=2,
        max_leaf_nodes=2 * order,
        max_bottom_dofs=64,
        max_tree_depth=5,
        min_coarse_levels=2,
        list2_mode="skeleton",
    )
    mg_rcip = OctreeBIEMultigrid.from_matrix(
        a_comp,
        nodes=pts_c,
        normals=nrm_c,
        weights=wts_c,
        spec=spec,
        alpha=1.0,
        beta=-2.0,
        config=cfg_rcip,
        r_rcip_blocks=r_blocks,
    )
    res_rcip_mg = solve_bie_gmres_mg(
        lambda v: a_comp @ v,
        rhs_comp,
        preconditioner=mg_rcip,
        tol=tol,
        maxiter=maxiter,
    )

    # Evaluate interior potential from RCIP solution to confirm PDE accuracy
    sig_eff = np.empty_like(res_rcip_mg.solution)
    for idx_arr, blk_r in r_blocks:
        sig_eff[idx_arr] = blk_r @ res_rcip_mg.solution[idx_arr]
    x_int = curve.interior_target[None, :]
    u_num = float(
        np.real(
            (
                dlp_kernel_2d(x_int, pts_c, nrm_c, pde=pde, param=param)
                * wts_c[None, :]
            )
            @ sig_eff
        )[0]
    )
    u_ex = float(
        np.real(
            free_space_green_2d(x_int, curve.exterior_source, pde=pde, param=param)
        )[0]
    )
    err_int = abs(u_num - u_ex) / max(abs(u_ex), 1e-30)

    return CornerVCycleComparisonResult(
        geometry=curve.name,
        pde=pde,
        param=float(param),
        n_sub=int(n_sub),
        n_fine_dofs=int(a_fine.shape[0]),
        n_rcip_dofs=int(a_comp.shape[0]),
        naive_unprecond_iters=int(res_naive_unp.n_iterations),
        naive_vcycle_iters=int(res_naive_mg.n_iterations),
        naive_vcycle_converged=bool(res_naive_mg.converged),
        rcip_unprecond_iters=int(res_rcip_unp.n_iterations),
        rcip_vcycle_iters=int(res_rcip_mg.n_iterations),
        rcip_vcycle_converged=bool(res_rcip_mg.converged),
        rcip_vcycle_levels=int(mg_rcip.stats.n_coarse_levels),
        rcip_err_interior=float(err_int),
        naive_vcycle_setup_ms=float(mg_naive.stats.total_setup_ms),
        rcip_vcycle_setup_ms=float(mg_rcip.stats.total_setup_ms),
    )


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
    """Run 3D Octree V-cycle on the physical-space RCIP 3D curved lens system.

    Builds the physical 3D coupled RCIP-compressed system on a ``dihedral_deg``
    :class:`~volumential.fmm.recursive_3d_rcip.SphericalLens3D` and solves it
    with our mesh-generic 3D octree V-cycle (zero awareness of axisymmetry!),
    comparing against unpreconditioned GMRES and verifying interior potential
    accuracy.
    """
    lens = SphericalLens3D(half_angle_deg=0.5 * float(dihedral_deg))
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    u_edge = 0.5
    caps_u = ((0.5, 0.75), (0.75, 1.0))
    x_src = np.array([1.25, -0.75, 0.95], dtype=np.float64)

    n_sh = 2 * p_u
    n_modes = n_phi // 2 + 1
    p2, pw2 = _build_2side_step_ops(p_u)

    def _axi_modal_block(
        t_iv: tuple[float, float], s_iv: tuple[float, float]
    ) -> np.ndarray:
        """Assemble modal blocks ``(n_modes, n_sh, n_sh)`` via azimuthal FFT."""
        ut, _ = gl_panel(p_u, t_iv[0], t_iv[1])
        us, ws = gl_panel(p_u, s_iv[0], s_iv[1])
        n_q_phi = max(2 * n_phi, 48)
        dphi = 2.0 * math.pi * np.arange(n_q_phi) / n_q_phi
        wphi = 2.0 * math.pi / n_q_phi
        # Shift by half-step for self-interval smoothness when t_iv == s_iv
        if abs(t_iv[0] - s_iv[0]) < 1e-14 and abs(t_iv[1] - s_iv[1]) < 1e-14:
            dphi = dphi + 0.5 * wphi
        block_phi = np.zeros((n_q_phi, n_sh, n_sh), dtype=dtype)
        for it_c, c_t in enumerate((+1, -1)):
            rt, zt, _, _, _ = lens.eval_meridian(c_t, ut)
            for is_c, c_s in enumerate((+1, -1)):
                rs, zs, nrs, nzs, js = lens.eval_meridian(c_s, us)
                # (n_q_phi, p_u, p_u)
                kv = _dlp_axi_3d(
                    rt[None, :, None],
                    zt[None, :, None],
                    rs[None, None, :],
                    zs[None, None, :],
                    nrs[None, None, :],
                    nzs[None, None, :],
                    dphi[:, None, None],
                    pde,
                    param,
                )
                sl_t = slice(it_c * p_u, (it_c + 1) * p_u)
                sl_s = slice(is_c * p_u, (is_c + 1) * p_u)
                block_phi[:, sl_t, sl_s] = kv * (js * ws)[None, None, :] * wphi
        # Fourier coefficients for m = 0 .. n_modes - 1
        phase = np.exp(
            -1j * np.arange(n_modes)[:, None] * dphi[None, :]
        )  # (n_modes, n_q_phi)
        modes = np.tensordot(phase, block_phi, axes=([1], [0]))
        if dtype is np.float64:
            return np.real(modes)
        return modes

    # Recursive RCIP per azimuthal mode m = 0 .. n_modes - 1
    h0 = u_edge * (2.0 ** (-n_sub))
    r_cb = np.zeros((n_modes, 2 * n_sh, 2 * n_sh), dtype=dtype)
    eye_2s = np.eye(2 * n_sh, dtype=dtype)
    eye_1s = np.eye(n_sh, dtype=dtype)

    k_base = np.zeros((n_modes, 2 * n_sh, 2 * n_sh), dtype=dtype)
    k_base[:, :n_sh, :n_sh] = _axi_modal_block((0.0, h0), (0.0, h0))
    k_base[:, :n_sh, n_sh:] = _axi_modal_block((0.0, h0), (h0, 2.0 * h0))
    k_base[:, n_sh:, :n_sh] = _axi_modal_block((h0, 2.0 * h0), (0.0, h0))
    k_base[:, n_sh:, n_sh:] = _axi_modal_block((h0, 2.0 * h0), (h0, 2.0 * h0))
    for m in range(n_modes):
        r_cb[m] = sla.inv(eye_2s - 2.0 * k_base[m], check_finite=False)

    rad = h0
    for _ in range(n_sub - 1):
        # 3-shell block: [0, rad], [rad, 2*rad], [2*rad, 4*rad]
        iv0 = (0.0, rad)
        iv1 = (rad, 2.0 * rad)
        iv2 = (2.0 * rad, 4.0 * rad)
        k_cb_o = np.zeros((n_modes, 2 * n_sh, n_sh), dtype=dtype)
        k_o_cb = np.zeros((n_modes, n_sh, 2 * n_sh), dtype=dtype)
        k_cb_o[:, :n_sh, :] = -2.0 * _axi_modal_block(iv0, iv2)
        k_cb_o[:, n_sh:, :] = -2.0 * _axi_modal_block(iv1, iv2)
        k_o_cb[:, :, :n_sh] = -2.0 * _axi_modal_block(iv2, iv0)
        k_o_cb[:, :, n_sh:] = -2.0 * _axi_modal_block(iv2, iv1)
        m_oo = eye_1s[None, :, :] - 2.0 * _axi_modal_block(iv2, iv2)
        for m in range(n_modes):
            r_cb[m] = schur_rcip_step(
                r_cb[m], k_cb_o[m], k_o_cb[m], m_oo[m], p2, pw2
            )[0]
        rad *= 2.0

    # Assemble coupled modal system (edge + caps) and map to 3D physical space
    n_cap = len(caps_u)
    n_c_mode = (2 + n_cap) * n_sh
    a_modes = np.zeros((n_modes, n_c_mode, n_c_mode), dtype=dtype)
    eye_cap = np.eye(n_cap * n_sh, dtype=dtype)
    edge_ivs = [(0.0, 0.5 * u_edge), (0.5 * u_edge, u_edge)]

    d_ec = np.zeros((n_modes, 2 * n_sh, n_cap * n_sh), dtype=dtype)
    d_ce = np.zeros((n_modes, n_cap * n_sh, 2 * n_sh), dtype=dtype)
    d_cap = np.zeros((n_modes, n_cap * n_sh, n_cap * n_sh), dtype=dtype)
    for ie, eiv in enumerate(edge_ivs):
        for ic, civ in enumerate(caps_u):
            d_ec[:, ie * n_sh : (ie + 1) * n_sh, ic * n_sh : (ic + 1) * n_sh] = (
                _axi_modal_block(eiv, civ)
            )
            d_ce[:, ic * n_sh : (ic + 1) * n_sh, ie * n_sh : (ie + 1) * n_sh] = (
                _axi_modal_block(civ, eiv)
            )
    for ia, civ_a in enumerate(caps_u):
        for ib, civ_b in enumerate(caps_u):
            d_cap[:, ia * n_sh : (ia + 1) * n_sh, ib * n_sh : (ib + 1) * n_sh] = (
                _axi_modal_block(civ_a, civ_b)
            )
    for m in range(n_modes):
        a_modes[m] = np.block(
            [
                [eye_2s, -2.0 * d_ec[m]],
                [-2.0 * (d_ce[m] @ r_cb[m]), eye_cap - 2.0 * d_cap[m]],
            ]
        )

    # Map block-circulant modal operator to 3D physical space (N = n_phi * n_c_mode)
    phi_nodes = 2.0 * math.pi * np.arange(n_phi) / n_phi
    coarse_ivs = [*edge_ivs, *caps_u]
    n_phys = n_phi * n_c_mode
    pts_phys = np.zeros((n_phi, n_c_mode, 3), dtype=np.float64)
    nrm_phys = np.zeros((n_phi, n_c_mode, 3), dtype=np.float64)
    wts_phys = np.zeros((n_phi, n_c_mode), dtype=np.float64)
    rhs_phys = np.zeros((n_phi, n_c_mode), dtype=dtype)
    dphi_w = 2.0 * math.pi / n_phi

    for idx_iv, (ua, ub) in enumerate(coarse_ivs):
        un, wn = gl_panel(p_u, ua, ub)
        pp, uu = np.meshgrid(phi_nodes, un, indexing="ij")
        p_pos, n_pos, j_pos = lens.eval_surface(+1, pp, uu)
        p_neg, n_neg, j_neg = lens.eval_surface(-1, pp, uu)
        sl = slice(idx_iv * n_sh, (idx_iv + 1) * n_sh)
        pts_phys[:, sl, :] = np.concatenate([p_pos, p_neg], axis=1)
        nrm_phys[:, sl, :] = np.concatenate([n_pos, n_neg], axis=1)
        wts_phys[:, sl] = (
            np.hstack([j_pos * wn[None, :], j_neg * wn[None, :]]) * dphi_w
        )
        rhs_phys[:, sl] = -2.0 * np.hstack(
            [
                free_space_green_3d(p_pos, x_src, pde, param),
                free_space_green_3d(p_neg, x_src, pde, param),
            ]
        )

    # Physical matrix A_phys via unitary DFT F^* diag(a_modes) F
    f_dft = np.fft.fft(np.eye(n_phi), axis=0) / math.sqrt(n_phi)
    a_full_modes = np.array(
        [a_modes[min(k, n_phi - k)] for k in range(n_phi)], dtype=np.complex128
    )
    a_phys_c = np.einsum(
        "ik,kab,kj->iajb", f_dft.conj().T, a_full_modes, f_dft, optimize=True
    ).reshape(n_phys, n_phys)
    a_phys = a_phys_c.real if dtype is np.float64 else a_phys_c

    pts_flat = pts_phys.reshape(n_phys, 3)
    nrm_flat = nrm_phys.reshape(n_phys, 3)
    wts_flat = wts_phys.reshape(n_phys)
    rhs_flat = rhs_phys.reshape(n_phys)

    res_unp = solve_bie_gmres_mg(
        lambda v: a_phys @ v, rhs_flat, tol=tol, maxiter=150
    )

    cfg = OctreeMultigridConfig(
        poly_degree=2,
        max_leaf_nodes=48,
        max_bottom_dofs=192,
        max_tree_depth=5,
        min_coarse_levels=2,
        list2_mode="exact_galerkin",
    )
    mg = OctreeBIEMultigrid.from_matrix(
        a_phys,
        nodes=pts_flat,
        normals=nrm_flat,
        weights=wts_flat,
        spec=MultigridKernelSpec(family=pde, dim=3, param=float(param)),  # type: ignore[arg-type]
        alpha=1.0,
        beta=-2.0,
        config=cfg,
    )
    res_mg = solve_bie_gmres_mg(
        lambda v: a_phys @ v, rhs_flat, preconditioner=mg, tol=tol, maxiter=150
    )

    # Evaluate interior potential directly from the V-cycle solution res_mg.solution
    # using exact Fourier/trigonometric azimuthal upsampling so close-to-cap targets
    # reflect the true solution accuracy of res_mg.solution rather than coarse n_phi.
    sol_mg_2d = res_mg.solution.reshape(n_phi, n_c_mode)
    sol_hat = np.fft.fft(sol_mg_2d, axis=0)
    sig_hat = sol_hat.copy()
    for k_freq in range(n_phi):
        m_idx = min(k_freq, n_phi - k_freq)
        sig_hat[k_freq, : 2 * n_sh] = r_cb[m_idx] @ sol_hat[k_freq, : 2 * n_sh]
    n_phi_eval = max(4 * n_phi, 48)
    sig_hat_pad = np.zeros((n_phi_eval, n_c_mode), dtype=np.complex128)
    half_pos = (n_phi + 1) // 2
    half_neg = n_phi // 2
    sig_hat_pad[:half_pos] = sig_hat[:half_pos]
    if half_neg > 0:
        sig_hat_pad[-half_neg:] = sig_hat[-half_neg:]
    if n_phi % 2 == 0:
        # Split Nyquist mode symmetrically
        sig_hat_pad[half_pos] = 0.5 * sig_hat[half_pos]
        sig_hat_pad[-half_neg] = 0.5 * sig_hat[half_pos]
    sig_eval_2d = np.fft.ifft(sig_hat_pad, axis=0) * (
        float(n_phi_eval) / float(n_phi)
    )
    if dtype is np.float64:
        sig_eval_2d = np.real(sig_eval_2d)

    phi_eval = 2.0 * math.pi * np.arange(n_phi_eval) / n_phi_eval
    dphi_ev = 2.0 * math.pi / n_phi_eval
    pts_ev = np.zeros((n_phi_eval, n_c_mode, 3), dtype=np.float64)
    nrm_ev = np.zeros((n_phi_eval, n_c_mode, 3), dtype=np.float64)
    wts_ev = np.zeros((n_phi_eval, n_c_mode), dtype=np.float64)
    for idx_iv, (ua, ub) in enumerate(coarse_ivs):
        un, wn = gl_panel(p_u, ua, ub)
        pp, uu = np.meshgrid(phi_eval, un, indexing="ij")
        p_pos, n_pos, j_pos = lens.eval_surface(+1, pp, uu)
        p_neg, n_neg, j_neg = lens.eval_surface(-1, pp, uu)
        sl = slice(idx_iv * n_sh, (idx_iv + 1) * n_sh)
        pts_ev[:, sl, :] = np.concatenate([p_pos, p_neg], axis=1)
        nrm_ev[:, sl, :] = np.concatenate([n_pos, n_neg], axis=1)
        wts_ev[:, sl] = (
            np.hstack([j_pos * wn[None, :], j_neg * wn[None, :]]) * dphi_ev
        )

    x_int = np.array([[0.12, -0.08, 0.03]], dtype=np.float64)
    ks_lens = MultigridKernelSpec(family=pde, dim=3, param=float(param))  # type: ignore[arg-type]
    u_int_mg = (
        eval_multigrid_dl_kernel(
            x_int,
            pts_ev.reshape(-1, 3),
            nrm_ev.reshape(-1, 3),
            ks_lens,
        )
        @ (sig_eval_2d.reshape(-1) * wts_ev.reshape(-1))
    )[0]
    u_int_ex = free_space_green_3d(x_int, x_src, pde=pde, param=param)[0]
    err_int_mg = float(abs(u_int_mg - u_int_ex) / max(abs(u_int_ex), 1e-30))

    # Verify accuracy against reference recursive_3d_rcip solve
    ref_res = _solve_3d_lens_recursive_rcip(
        lens,
        pde=pde,
        param=param,
        n_phi=n_phi,
        p_u=p_u,
        n_sub=n_sub,
        u_edge=u_edge,
        caps_u=caps_u,
        near_edge_distance=1e-4,
        x_src=x_src,
        rtol=tol,
    )

    return {
        "geometry": f"spherical_lens_{dihedral_deg:g}deg",
        "pde": pde,
        "param": float(param),
        "n_sub": int(n_sub),
        "n_phys_dofs": int(n_phys),
        "n_fine_equiv_dofs": int(ref_res.n_fine),
        "unprecond_iters": int(res_unp.n_iterations),
        "rcip_vcycle_iters": int(res_mg.n_iterations),
        "rcip_vcycle_converged": bool(res_mg.converged),
        "rcip_vcycle_levels": int(mg.stats.n_coarse_levels),
        "rcip_vcycle_setup_ms": float(mg.stats.total_setup_ms),
        "rcip_vcycle_rel_res": float(res_mg.final_rel_residual),
        "err_interior": err_int_mg,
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
    """Run 3D Octree V-cycle on the RCIP-compressed 3D cube vertex system.

    Reuses ``_compress_cluster_3d`` from :mod:`volumential.fmm.recursive_3d_rcip`
    to construct the compressed 3D vertex/edge/smooth-face operator
    :math:`I + K_{\\circ} R_{\\mathrm{RCIP}}` and solves it with our
    mesh-generic 3D octree V-cycle.
    """
    dom = make_recursive_cube_domain() if domain is None else domain
    dtype = np.complex128 if pde == "helmholtz" else np.float64

    cache: dict[str, Any] = {}
    comps = []
    for cl in dom.clusters:
        cl_pc = max(p_shell + 2, 6) if cl.kind == "smooth" else p_shell
        if cl.congruence_key in cache:
            comps.append(cache[cl.congruence_key])
        else:
            comp = _compress_cluster_3d(
                cl,
                p_shell=p_shell,
                n_sub=n_sub,
                edge_cuts=dom.edge_cuts,
                pde=pde,
                param=param,
                use_doubling=True,
                p_core=cl_pc,
            )
            comps.append(comp)
            cache[cl.congruence_key] = comp

    offsets: list[int] = []
    pts_list: list[np.ndarray] = []
    nrm_list: list[np.ndarray] = []
    wts_list: list[np.ndarray] = []
    quad_offsets: list[int] = []
    quad_sizes: list[int] = []
    quad_planes: list[int] = []
    quad_cluster_id: list[int] = []
    cur_off = 0

    for cid, (cl, comp) in enumerate(zip(dom.clusters, comps, strict=True)):
        offsets.append(cur_off)
        for fi, ua, ub, va, vb, qo in comp.outer_quads:
            p_q, n_q, w_q = _eval_face_quad_nodes(cl.faces[fi], ua, ub, va, vb, qo)
            pts_list.append(p_q)
            nrm_list.append(n_q)
            wts_list.append(w_q)
            quad_offsets.append(cur_off)
            quad_sizes.append(qo * qo)
            quad_planes.append(cl.faces[fi].plane_id)
            quad_cluster_id.append(cid)
            cur_off += qo * qo

    n_outer = cur_off
    n_fine = int(sum(c.n_fine_cluster for c in comps))
    all_pts = np.vstack(pts_list)
    all_nrm = np.vstack(nrm_list)
    all_wts = np.concatenate(wts_list)

    k_circ = np.zeros((n_outer, n_outer), dtype=dtype)
    n_quads_tot = len(quad_planes)
    for cj, (cl_s, comp_s) in enumerate(zip(dom.clusters, comps, strict=True)):
        col_cur = offsets[cj]
        for fs, ua, ub, va, vb, qo_s in comp_s.outer_quads:
            face_s = cl_s.faces[fs]
            n_col = qo_s * qo_s
            col_sl = slice(col_cur, col_cur + n_col)
            col_cur += n_col
            active_q = [
                qi
                for qi in range(n_quads_tot)
                if quad_cluster_id[qi] != cj
                and not (face_s.plane_id >= 0 and quad_planes[qi] == face_s.plane_id)
            ]
            if not active_q:
                continue
            idx_rows = np.concatenate(
                [
                    np.arange(quad_offsets[qi], quad_offsets[qi] + quad_sizes[qi])
                    for qi in active_q
                ]
            )
            blk = _eval_face_quad_block(
                all_pts[idx_rows],
                face_s,
                ua,
                ub,
                va,
                vb,
                qo_s,
                pde,
                param,
                same_quad=False,
            )
            k_circ[idx_rows, col_sl] = -2.0 * blk

    a_comp = np.eye(n_outer, dtype=dtype)
    for cid, comp in enumerate(comps):
        sl = slice(offsets[cid], offsets[cid] + comp.n_per)
        a_comp[:, sl] += k_circ[:, sl] @ comp.r_loc

    rhs = -2.0 * free_space_green_3d(
        all_pts, dom.exterior_source, pde=pde, param=param
    )

    res_unp = solve_bie_gmres_mg(lambda v: a_comp @ v, rhs, tol=tol, maxiter=150)

    cfg = OctreeMultigridConfig(
        poly_degree=2,
        max_leaf_nodes=64,
        max_bottom_dofs=256,
        max_tree_depth=5,
        min_coarse_levels=2,
        list2_mode="exact_galerkin",
    )
    mg = OctreeBIEMultigrid.from_matrix(
        a_comp,
        nodes=all_pts,
        normals=all_nrm,
        weights=all_wts,
        spec=MultigridKernelSpec(family=pde, dim=3, param=float(param)),  # type: ignore[arg-type]
        alpha=1.0,
        beta=-2.0,
        config=cfg,
    )
    res_mg = solve_bie_gmres_mg(
        lambda v: a_comp @ v, rhs, preconditioner=mg, tol=tol, maxiter=150
    )

    # Verify interior potential accuracy
    u_num = dtype(0.0)
    tgt = dom.interior_target[None, :]
    for cid, (cl, comp) in enumerate(zip(dom.clusters, comps, strict=True)):
        sl = slice(offsets[cid], offsets[cid] + comp.n_per)
        sig_c = comp.r_loc @ res_mg.solution[sl]
        off_s = 0
        for fs, ua, ub, va, vb, qo in comp.outer_quads:
            n_q = qo * qo
            blk = _eval_face_quad_block(
                tgt, cl.faces[fs], ua, ub, va, vb, qo, pde, param, nq_hi=16
            )
            u_num += (blk @ sig_c[off_s : off_s + n_q])[0]
            off_s += n_q
    u_ex = free_space_green_3d(tgt, dom.exterior_source, pde=pde, param=param)[0]
    err_int = float(abs(u_num - u_ex) / max(abs(u_ex), 1e-30))

    return {
        "geometry": dom.name,
        "pde": pde,
        "param": float(param),
        "n_sub": int(n_sub),
        "n_rcip_dofs": int(n_outer),
        "n_fine_equiv_dofs": int(n_fine),
        "unprecond_iters": int(res_unp.n_iterations),
        "rcip_vcycle_iters": int(res_mg.n_iterations),
        "rcip_vcycle_converged": bool(res_mg.converged),
        "rcip_vcycle_levels": int(mg.stats.n_coarse_levels),
        "rcip_vcycle_setup_ms": float(mg.stats.total_setup_ms),
        "rcip_vcycle_rel_res": float(res_mg.final_rel_residual),
        "err_interior": err_int,
    }
