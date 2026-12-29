# SPDX-License-Identifier: MIT
"""3D vector (Stokes / Navier linear elasticity) triangular surface BIE operator."""

from __future__ import annotations

import math

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import sparse as sps

from volumential.fmm._omg_bie_kernels import (
    load_omg_bie_aot_helpers as _get_mg_compiled_lib,
    native_c_omg_bie_kernel as _get_mg_loopty_kernel,
    set_omg_omp_threads as _set_mg_omp_threads,
)
from volumential.fmm.classical_kernels_native import AdaptiveStokes3DFMM
from volumential.fmm.octree_bie_multigrid.kernels import (
    _build_bsr_from_box_pairs,
    eval_multigrid_vec_dl_kernel,
    eval_multigrid_vec_sl_kernel,
)
from volumential.fmm.octree_bie_multigrid.meshes import TriangularSurfaceMesh
from volumential.fmm.octree_bie_multigrid.multigrid import OctreeBIEMultigrid
from volumential.fmm.octree_bie_multigrid.quadrature import (
    _triangle_closest_point_uv,
    _triangle_duffy_self_nodes,
    _triangle_lagrange_eval,
    _triangle_near_singular_sinh_nodes,
)
from volumential.fmm.octree_bie_multigrid.surface_bie import (
    _detect_close_sheet_pairs_and_mismatch,
)
from volumential.fmm.octree_bie_multigrid.types import (
    _VECTOR_MG_FAMILIES,
    MatvecBackendMode,
    MultigridKernelSpec,
    OctreeMultigridConfig,
    _mg_arr_f64,
    _mg_arr_i64,
)


class TriangularVectorSurfaceBIEOperator:
    """High-order 3D vector BIE operator on an unstructured triangular mesh.

    Discretizes coupled 3-component boundary integral equations
    :math:`(\\alpha I + \\beta D + \\gamma S + \\alpha_n N_1)\\boldsymbol{\\sigma} =
    \\mathbf{b}` for 3D Stokes (Stokeslet SLP and Stresslet DLP with optional
    rank-1 normal stabilization/completion :math:`N_1`) and 3D Navier linear
    elasticity (Kelvinlet SLP and Traction DLP), using exact 3-subtriangle
    Duffy singular self-triangle blocks, compiled C99+OpenMP upsampled
    near-triangle blocks, and dense, compiled C99+OpenMP direct, or
    :class:`~volumential.fmm.classical_kernels_native.AdaptiveStokes3DFMM`
    matvecs.
    """

    def __init__(
        self,
        mesh: TriangularSurfaceMesh,
        spec: MultigridKernelSpec,
        *,
        alpha: float = -0.5,
        beta: float = 1.0,
        gamma: float = 0.0,
        rank1_normal_alpha: float = 0.0,
        n_duffy_gl: int = 6,
        near_subdiv_gl: int = 5,
        near_distance_factor: float = 0.0,
        matvec_backend: MatvecBackendMode = "auto",
        fmm_tol: float = 1e-8,
        symmetrize: bool = False,
        use_compiled_c: bool = True,
        n_threads: int = 0,
    ) -> None:
        if not spec.is_vector:
            raise ValueError(
                "TriangularVectorSurfaceBIEOperator requires spec.family in "
                f"{sorted(_VECTOR_MG_FAMILIES)}, got {spec.family!r}"
            )
        self.mesh = mesh
        self.spec = spec
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.rank1_normal_alpha = float(rank1_normal_alpha)
        self.is_complex = False
        self.dtype = np.dtype(np.float64)
        self.n_components = 3
        self.n_nodes = mesh.n_nodes
        self.n_dofs = 3 * mesh.n_nodes
        self.n_triangles = mesh.n_triangles
        self.n_q = mesh.n_q
        self.matvec_backend: MatvecBackendMode = matvec_backend
        self.fmm_tol = float(fmm_tol)
        self.symmetrize = bool(symmetrize)
        self.use_compiled_c = bool(use_compiled_c)
        self.n_threads = int(n_threads)
        self.dof_weights = np.repeat(mesh.quad_weights, 3)

        # Precompute 3-subtriangle Duffy rules and Lagrange eval per local node
        duffy_rules: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for a in range(self.n_q):
            u0, v0 = float(mesh.ref_uv[a, 0]), float(mesh.ref_uv[a, 1])
            uv_d, w_d = _triangle_duffy_self_nodes(u0, v0, n_duffy_gl)
            l_d = _triangle_lagrange_eval(mesh.ref_uv, uv_d)
            duffy_rules.append((uv_d, w_d, l_d))

        # Upsampled rule on reference triangle for touching/close neighbors
        t_gl, w_gl = leggauss(near_subdiv_gl)
        s_gl = 0.5 * (t_gl + 1.0)
        ws_gl = 0.5 * w_gl
        ss, tt = np.meshgrid(s_gl, s_gl, indexing="ij")
        uv_hi = np.column_stack([ss.ravel(), ((1.0 - ss) * tt).ravel()])
        w_hi = ((1.0 - ss) * (ws_gl[:, None] * ws_gl[None, :])).ravel()
        l_hi = np.ascontiguousarray(
            _triangle_lagrange_eval(mesh.ref_uv, uv_hi), dtype=np.float64
        )
        n_hi = int(uv_hi.shape[0])

        hi_xyz = np.empty((self.n_triangles, n_hi, 3), dtype=np.float64)
        hi_nrm = np.empty((self.n_triangles, n_hi, 3), dtype=np.float64)
        hi_wts = np.empty((self.n_triangles, n_hi), dtype=np.float64)
        for t_idx in range(self.n_triangles):
            xh, nh, jh = mesh.eval_curved_tri(t_idx, uv_hi)
            hi_xyz[t_idx] = xh
            hi_nrm[t_idx] = nh
            hi_wts[t_idx] = jh * w_hi

        # Assemble exact Duffy singular self-triangle blocks: (3*n_q, 3*n_q)
        n3 = 3 * self.n_q
        self.self_blocks: list[np.ndarray] = []
        for t_idx in range(self.n_triangles):
            sl = slice(t_idx * self.n_q, (t_idx + 1) * self.n_q)
            xt_nodes = mesh.nodes[sl]
            blk = np.zeros((n3, n3), dtype=np.float64)
            for a in range(self.n_q):
                uv_d, w_d, l_d = duffy_rules[a]
                xs, ns, js = mesh.eval_curved_tri(t_idx, uv_d)
                ws = js * w_d
                xt_a = xt_nodes[a : a + 1]
                k_a = np.zeros((xs.shape[0], 3, 3), dtype=np.float64)
                if abs(self.beta) > 0.0:
                    k_a += self.beta * eval_multigrid_vec_dl_kernel(
                        xt_a, xs, ns, spec
                    )[0]
                if abs(self.gamma) > 0.0:
                    k_a += self.gamma * eval_multigrid_vec_sl_kernel(
                        xt_a, xs, spec
                    )[0]
                # Contract quadrature weights and Lagrange basis l_d (n_d, n_q)
                kw = k_a * ws[:, None, None]
                # (3, n_q, 3) -> reshape to (3, 3*n_q)
                row_3 = np.einsum("hij,hb->ibj", kw, l_d).reshape(3, n3)
                blk[3 * a : 3 * a + 3, :] = row_3
            self.self_blocks.append(blk)

        # Build near-triangle adjacency (touching + close-sheet pairs + check)
        near_adj: list[list[int]] = [
            list(mesh.touching_neighbors[ti]) for ti in range(self.n_triangles)
        ]
        (
            near_adj,
            nearly_singular_pairs,
            tri_radii,
            self.min_close_sheet_gap_ratio,
            self.close_sheet_mesh_mismatch_ratio,
        ) = _detect_close_sheet_pairs_and_mismatch(
            mesh, near_adj, near_distance_factor
        )
        self._near_adj: tuple[tuple[int, ...], ...] = tuple(
            tuple(nb) for nb in near_adj
        )

        # Assemble upsampled near-triangle blocks (compiled C99+OpenMP fast path)
        self.near_blocks: dict[tuple[int, int], np.ndarray] = {}
        vec_fam_code = 0 if spec.family == "stokes" else 1
        mu_val = (
            float(spec.viscosity)
            if spec.family == "stokes"
            else float(spec.shear_modulus)
        )
        nu_val = float(spec.poisson_ratio)
        lib_c = (
            _get_mg_compiled_lib()
            if (use_compiled_c and self.n_triangles > 0)
            else None
        )
        if lib_c is not None:
            pt_list: list[int] = []
            ps_list: list[int] = []
            for ti in range(self.n_triangles):
                for tj in self._near_adj[ti]:
                    pt_list.append(ti)
                    ps_list.append(tj)
            n_np = len(pt_list)
            if n_np > 0:
                pt_arr = np.asarray(pt_list, dtype=np.int64)
                ps_arr = np.asarray(ps_list, dtype=np.int64)
                tgt_xyz = np.ascontiguousarray(mesh.nodes, dtype=np.float64)
                out_near = np.empty((n_np, n3, n3), dtype=np.float64)
                lib_c.mg_eval_vec_tri_near_pairs_f64(
                    int(vec_fam_code),
                    float(mu_val),
                    float(nu_val),
                    float(self.beta),
                    float(self.gamma),
                    int(n_np),
                    int(self.n_q),
                    int(n_hi),
                    _mg_arr_i64(pt_arr),
                    _mg_arr_i64(ps_arr),
                    _mg_arr_f64(tgt_xyz),
                    _mg_arr_f64(hi_xyz),
                    _mg_arr_f64(hi_nrm),
                    _mg_arr_f64(hi_wts),
                    _mg_arr_f64(l_hi),
                    _mg_arr_f64(out_near),
                    int(self.n_threads),
                )
                for p_i in range(n_np):
                    self.near_blocks[(pt_list[p_i], ps_list[p_i])] = out_near[
                        p_i
                    ]
        else:
            for ti in range(self.n_triangles):
                sl_t = slice(ti * self.n_q, (ti + 1) * self.n_q)
                xt = mesh.nodes[sl_t]
                for tj in self._near_adj[ti]:
                    xh, nh, wh = hi_xyz[tj], hi_nrm[tj], hi_wts[tj]
                    k_tot = np.zeros(
                        (self.n_q, n_hi, 3, 3), dtype=np.float64
                    )
                    if abs(self.beta) > 0.0:
                        k_tot += self.beta * eval_multigrid_vec_dl_kernel(
                            xt, xh, nh, spec
                        )
                    if abs(self.gamma) > 0.0:
                        k_tot += self.gamma * eval_multigrid_vec_sl_kernel(
                            xt, xh, spec
                        )
                    kw = k_tot * wh[None, :, None, None]
                    self.near_blocks[(ti, tj)] = np.einsum(
                        "ahij,hb->aibj", kw, l_hi
                    ).reshape(n3, n3)

        # Upgrade nearly-singular non-touching close-sheet rows with
        # closest-point 3-subtriangle sinh-clustered quadrature
        if nearly_singular_pairs:
            tri_v_all = mesh.vertices[mesh.triangles]
            for ti, tj in sorted(nearly_singular_pairs):
                blk_ns = self.near_blocks[(ti, tj)].copy()
                r_j = max(float(tri_radii[tj]), 1e-30)
                v_j0, v_j1, v_j2 = (
                    tri_v_all[tj, 0],
                    tri_v_all[tj, 1],
                    tri_v_all[tj, 2],
                )
                xt_tri = mesh.nodes[ti * self.n_q : (ti + 1) * self.n_q]
                for a in range(self.n_q):
                    u_st, v_st, d_a = _triangle_closest_point_uv(
                        xt_tri[a], v_j0, v_j1, v_j2
                    )
                    if d_a >= 0.45 * r_j:
                        continue
                    eta_a = d_a / r_j
                    n_r_s = 12 if eta_a < 0.05 else 9
                    n_t_s = 12 if eta_a < 0.05 else 8
                    uv_s, w_s = _triangle_near_singular_sinh_nodes(
                        u_st,
                        v_st,
                        d_a,
                        v_j0,
                        v_j1,
                        v_j2,
                        n_r=n_r_s,
                        n_t=n_t_s,
                    )
                    xs, ns, js = mesh.eval_curved_tri(tj, uv_s)
                    ws = js * w_s
                    l_s = _triangle_lagrange_eval(mesh.ref_uv, uv_s)
                    xt_a = xt_tri[a : a + 1]
                    row_k = np.zeros((xs.shape[0], 3, 3), dtype=np.float64)
                    if abs(self.beta) > 0.0:
                        row_k += self.beta * eval_multigrid_vec_dl_kernel(
                            xt_a, xs, ns, spec
                        )[0]
                    if abs(self.gamma) > 0.0:
                        row_k += self.gamma * eval_multigrid_vec_sl_kernel(
                            xt_a, xs, spec
                        )[0]
                    kw_s = row_k * ws[:, None, None]
                    blk_ns[3 * a : 3 * a + 3, :] = np.einsum(
                        "hij,hb->ibj", kw_s, l_s
                    ).reshape(3, n3)
                self.near_blocks[(ti, tj)] = blk_ns

        # Optional W^{1/2}-similarity symmetrization of self and near blocks
        if self.symmetrize:
            sw = np.sqrt(np.maximum(self.dof_weights, 1e-30))
            isw = 1.0 / sw
            for ti in range(self.n_triangles):
                sl_i = slice(ti * n3, (ti + 1) * n3)
                b_s = (sw[sl_i, None] * self.self_blocks[ti]) * isw[None, sl_i]
                b_s = 0.5 * (b_s + b_s.T)
                self.self_blocks[ti] = (isw[sl_i, None] * b_s) * sw[None, sl_i]
            visited_p: set[tuple[int, int]] = set()
            for (ti, tj), blk_ij in list(self.near_blocks.items()):
                if (ti, tj) in visited_p or (tj, ti) not in self.near_blocks:
                    continue
                sl_i = slice(ti * n3, (ti + 1) * n3)
                sl_j = slice(tj * n3, (tj + 1) * n3)
                bij_s = (sw[sl_i, None] * blk_ij) * isw[None, sl_j]
                bji_s = (
                    sw[sl_j, None] * self.near_blocks[(tj, ti)]
                ) * isw[None, sl_i]
                avg_s = 0.5 * (bij_s + bji_s.T)
                self.near_blocks[(ti, tj)] = (
                    isw[sl_i, None] * avg_s
                ) * sw[None, sl_j]
                self.near_blocks[(tj, ti)] = (
                    isw[sl_j, None] * avg_s.T
                ) * sw[None, sl_i]
                visited_p.add((ti, tj))
                visited_p.add((tj, ti))

        self.element_offsets = (
            np.arange(self.n_triangles + 1, dtype=np.int64) * self.n_q
        )
        # Connected surface components for per-component Stokes normal completion
        tri_comp = np.full(self.n_triangles, -1, dtype=np.int64)
        n_mcomp = 0
        for t0 in range(self.n_triangles):
            if tri_comp[t0] != -1:
                continue
            tri_comp[t0] = n_mcomp
            q_c = [t0]
            while q_c:
                tc = q_c.pop()
                for tn in mesh.touching_neighbors[tc]:
                    tni = int(tn)
                    if tri_comp[tni] == -1:
                        tri_comp[tni] = n_mcomp
                        q_c.append(tni)
            n_mcomp += 1
        self.n_surface_components = int(n_mcomp)
        self.node_component_ids = np.repeat(tri_comp, self.n_q)
        self._comp_normal_t = np.zeros(
            (n_mcomp, self.n_dofs), dtype=np.float64
        )
        self._comp_normal_sw = np.zeros(
            (n_mcomp, self.n_dofs), dtype=np.float64
        )
        for cid in range(n_mcomp):
            mask_n = self.node_component_ids == cid
            n_c = np.zeros((self.n_nodes, 3), dtype=np.float64)
            n_c[mask_n] = mesh.normals[mask_n]
            self._comp_normal_t[cid] = n_c.reshape(self.n_dofs)
            self._comp_normal_sw[cid] = (
                n_c * mesh.quad_weights[:, None]
            ).reshape(self.n_dofs)

        self._xyz_c = np.ascontiguousarray(mesh.nodes, dtype=np.float64)
        self._nrm_c = np.ascontiguousarray(mesh.normals, dtype=np.float64)
        self._delta_near_bsr: sps.bsr_matrix = self._build_delta_near_bsr()
        self._dense_mat: np.ndarray | None = None
        self._stokes_fmm: AdaptiveStokes3DFMM | None = None

        # Exact Cauchy principal-value self-diagonal correction for 3D Navier
        # linear elasticity double-layer traction via the Somigliana constant-
        # translation identity: PV int_{Gamma_c} T(x, y) dS_y = -0.5 * I_3
        if (
            spec.family == "navier_elasticity"
            and abs(self.beta) > 0.0
            and abs(self.gamma) == 0.0
        ):
            self._apply_navier_dl_cauchy_pv_correction()

        use_fmm = matvec_backend == "fmm" and spec.family == "stokes"
        if use_fmm:
            self._stokes_fmm = AdaptiveStokes3DFMM(
                mesh.nodes,
                tol=self.fmm_tol,
                viscosity=float(spec.viscosity),
                layout="Nxd",
            )
        elif matvec_backend == "dense" or (
            matvec_backend == "auto" and self.n_dofs <= 2400
        ):
            self._dense_mat = self._assemble_dense_matrix()

    def _apply_navier_dl_cauchy_pv_correction(self) -> None:
        """Apply exact Cauchy PV self-node diagonal correction for Navier DLP.

        Uses the exact Somigliana rigid-translation identity
        :math:`\\operatorname{PV}\\int_{\\Gamma_c} T(\\mathbf{x}, \\mathbf{y})
        \\,dS(\\mathbf{y}) = -\\frac{1}{2} I_3` on each closed surface
        component :math:`\\Gamma_c` to determine the exact :math:`3 \\times 3`
        self-node diagonal block of :math:`D_{\\mathrm{Navier}}` in :math:`O(N)`
        (3 constant-vector matvecs per component) and updates ``self_blocks``
        and ``_delta_near_bsr`` consistently.
        """
        lib_c = _get_mg_compiled_lib() if self.use_compiled_c else None
        nq = self.n_q
        diag_corr = np.zeros((self.n_nodes, 3, 3), dtype=np.float64)
        for cid in range(self.n_surface_components):
            mask_n = self.node_component_ids == cid
            w_c = np.where(mask_n, self.mesh.quad_weights, 0.0)
            for k in range(3):
                e_k = np.zeros((self.n_nodes, 3), dtype=np.float64)
                e_k[mask_n, k] = 1.0
                e_flat = e_k.ravel()
                sw_flat = (e_k * w_c[:, None]).ravel()
                if lib_c is not None:
                    nu_e = float(self.spec.poisson_ratio)
                    om = 1.0 - nu_e
                    om2 = 1.0 - 2.0 * nu_e
                    c_d3 = float(self.beta) * (3.0 / (8.0 * math.pi * om))
                    c_om2 = float(self.beta) * (om2 / (8.0 * math.pi * om))
                    out_far_3 = np.empty((self.n_nodes, 3), dtype=np.float64)
                    _set_mg_omp_threads(int(self.n_threads))
                    k_vf = _get_mg_loopty_kernel(
                        "vec_far_direct",
                        "<f8",
                        parallel=(int(self.n_threads) != 1 and self.n_nodes >= 32),
                    )
                    k_vf(
                        xyz=self._xyz_c,
                        nrm=self._nrm_c,
                        sw_vec=np.ascontiguousarray(
                            sw_flat.reshape(self.n_nodes, 3), dtype=np.float64
                        ),
                        c_sl=0.0,
                        kap=0.0,
                        c_d3=c_d3,
                        c_om2=c_om2,
                        out_vec=out_far_3,
                    )
                    out_far = out_far_3.ravel()
                else:
                    out_far = np.zeros(self.n_dofs, dtype=np.float64)
                    sw_3 = sw_flat.reshape(self.n_nodes, 3)
                    chunk = 256
                    for i0 in range(0, self.n_nodes, chunk):
                        i1 = min(self.n_nodes, i0 + chunk)
                        kd = eval_multigrid_vec_dl_kernel(
                            self.mesh.nodes[i0:i1],
                            self.mesh.nodes,
                            self.mesh.normals,
                            self.spec,
                        )
                        out_far[3 * i0 : 3 * i1] = (
                            self.beta * np.einsum("tsij,sj->ti", kd, sw_3)
                        ).ravel()
                row_sum = (out_far + (self._delta_near_bsr @ e_flat)).reshape(
                    self.n_nodes, 3
                )
                target_k = np.zeros(3, dtype=np.float64)
                target_k[k] = -0.5 * self.beta
                diag_corr[mask_n, :, k] = target_k[None, :] - row_sum[mask_n]

        for ti in range(self.n_triangles):
            blk = self.self_blocks[ti]
            for a in range(nq):
                gn = ti * nq + a
                blk[3 * a : 3 * a + 3, 3 * a : 3 * a + 3] += diag_corr[gn]
        self._delta_near_bsr = self._build_delta_near_bsr()

    def _build_delta_near_bsr(self) -> sps.bsr_matrix:
        """Pack exact ``(singular_near - smooth_near)`` 3n_q x 3n_q blocks."""
        nq = self.n_q
        n3 = 3 * nq
        tgts: list[int] = []
        srcs: list[int] = []
        blks: list[np.ndarray] = []
        for ti in range(self.n_triangles):
            sl_i = slice(ti * nq, (ti + 1) * nq)
            xt = self.mesh.nodes[sl_i]
            k_sm = np.zeros((nq, nq, 3, 3), dtype=np.float64)
            if abs(self.beta) > 0.0:
                k_sm += self.beta * eval_multigrid_vec_dl_kernel(
                    xt, xt, self.mesh.normals[sl_i], self.spec
                )
            if abs(self.gamma) > 0.0:
                k_sm += self.gamma * eval_multigrid_vec_sl_kernel(
                    xt, xt, self.spec
                )
            k_sm_m = (
                (k_sm * self.mesh.quad_weights[None, sl_i, None, None])
                .transpose(0, 2, 1, 3)
                .reshape(n3, n3)
            )
            tgts.append(ti)
            srcs.append(ti)
            blks.append(self.self_blocks[ti] - k_sm_m)
            for tj in self._near_adj[ti]:
                sl_j = slice(tj * nq, (tj + 1) * nq)
                xs = self.mesh.nodes[sl_j]
                ns = self.mesh.normals[sl_j]
                k_sm = np.zeros((nq, nq, 3, 3), dtype=np.float64)
                if abs(self.beta) > 0.0:
                    k_sm += self.beta * eval_multigrid_vec_dl_kernel(
                        xt, xs, ns, self.spec
                    )
                if abs(self.gamma) > 0.0:
                    k_sm += self.gamma * eval_multigrid_vec_sl_kernel(
                        xt, xs, self.spec
                    )
                k_sm_m = (
                    (k_sm * self.mesh.quad_weights[None, sl_j, None, None])
                    .transpose(0, 2, 1, 3)
                    .reshape(n3, n3)
                )
                tgts.append(ti)
                srcs.append(tj)
                blks.append(self.near_blocks[(ti, tj)] - k_sm_m)
        return _build_bsr_from_box_pairs(
            np.asarray(blks, dtype=np.float64),
            np.asarray(tgts, dtype=np.int64),
            np.asarray(srcs, dtype=np.int64),
            self.n_triangles,
            self.n_triangles,
            n3,
            n3,
        )

    def _assemble_dense_matrix(self) -> np.ndarray:
        """Assemble exact dense ``(3N, 3N)`` matrix for fast moderate-N matvecs."""
        n3 = 3 * self.n_q
        k_all = np.zeros(
            (self.n_nodes, self.n_nodes, 3, 3), dtype=np.float64
        )
        if abs(self.beta) > 0.0:
            k_all += self.beta * eval_multigrid_vec_dl_kernel(
                self.mesh.nodes,
                self.mesh.nodes,
                self.mesh.normals,
                self.spec,
            )
        if abs(self.gamma) > 0.0:
            k_all += self.gamma * eval_multigrid_vec_sl_kernel(
                self.mesh.nodes, self.mesh.nodes, self.spec
            )
        mat = (
            (k_all * self.mesh.quad_weights[None, :, None, None])
            .transpose(0, 2, 1, 3)
            .reshape(self.n_dofs, self.n_dofs)
        )
        for ti in range(self.n_triangles):
            sl_i = slice(ti * n3, (ti + 1) * n3)
            mat[sl_i, sl_i] = self.self_blocks[ti]
            for tj in self._near_adj[ti]:
                sl_j = slice(tj * n3, (tj + 1) * n3)
                mat[sl_i, sl_j] = self.near_blocks[(ti, tj)]
        if abs(self.rank1_normal_alpha) > 0.0:
            mat += self.rank1_normal_alpha * (
                self._comp_normal_t.T @ self._comp_normal_sw
            )
        idx = np.arange(self.n_dofs)
        mat[idx, idx] += self.alpha
        return mat

    def matvec(self, x: np.ndarray, *, n_threads: int = 0) -> np.ndarray:
        """Apply ``(alpha I + beta D + gamma S + alpha_n N_1) x``."""
        vec = np.asarray(x, dtype=np.float64).reshape(self.n_dofs)
        if self._dense_mat is not None:
            return self._dense_mat @ vec

        sw_3 = (
            vec.reshape(self.n_nodes, 3) * self.mesh.quad_weights[:, None]
        )
        if self._stokes_fmm is not None:
            forces = (
                np.ascontiguousarray((self.gamma * sw_3).T, dtype=np.float64)
                if abs(self.gamma) > 0.0
                else None
            )
            doublets = (
                np.ascontiguousarray((self.beta * sw_3).T, dtype=np.float64)
                if abs(self.beta) > 0.0
                else None
            )
            nrms_t = (
                np.ascontiguousarray(self.mesh.normals.T, dtype=np.float64)
                if abs(self.beta) > 0.0
                else None
            )
            vel_t = self._stokes_fmm.evaluate(
                forces=forces,
                doublets=doublets,
                normals=nrms_t,
                pg=1,
                include_pressure=False,
            ).vel
            assert vel_t is not None
            out_far = np.ascontiguousarray(vel_t.T, dtype=np.float64).reshape(
                self.n_dofs
            )
        else:
            lib_c = _get_mg_compiled_lib() if self.use_compiled_c else None
            if lib_c is not None:
                if self.spec.family == "stokes":
                    c_sl = float(self.gamma) / (
                        8.0 * math.pi * float(self.spec.viscosity)
                    )
                    kap = 1.0
                    c_d3 = float(self.beta) * (3.0 / (4.0 * math.pi))
                    c_om2 = 0.0
                else:
                    mu_e = float(self.spec.shear_modulus)
                    nu_e = float(self.spec.poisson_ratio)
                    om = 1.0 - nu_e
                    om2 = 1.0 - 2.0 * nu_e
                    c_sl = float(self.gamma) / (16.0 * math.pi * mu_e * om)
                    kap = 3.0 - 4.0 * nu_e
                    c_d3 = float(self.beta) * (3.0 / (8.0 * math.pi * om))
                    c_om2 = float(self.beta) * (om2 / (8.0 * math.pi * om))
                out_far_3 = np.empty((self.n_nodes, 3), dtype=np.float64)
                nt_use = int(n_threads) if n_threads > 0 else self.n_threads
                _set_mg_omp_threads(nt_use)
                k_vf = _get_mg_loopty_kernel(
                    "vec_far_direct",
                    "<f8",
                    parallel=(nt_use != 1 and self.n_nodes >= 32),
                )
                k_vf(
                    xyz=self._xyz_c,
                    nrm=self._nrm_c,
                    sw_vec=np.ascontiguousarray(sw_3, dtype=np.float64),
                    c_sl=c_sl,
                    kap=kap,
                    c_d3=c_d3,
                    c_om2=c_om2,
                    out_vec=out_far_3,
                )
                out_far = out_far_3.ravel()
            else:
                out_far = np.zeros(self.n_dofs, dtype=np.float64)
                chunk = 256
                for i0 in range(0, self.n_nodes, chunk):
                    i1 = min(self.n_nodes, i0 + chunk)
                    xt = self.mesh.nodes[i0:i1]
                    acc = np.zeros((i1 - i0, 3), dtype=np.float64)
                    if abs(self.beta) > 0.0:
                        kd = eval_multigrid_vec_dl_kernel(
                            xt, self.mesh.nodes, self.mesh.normals, self.spec
                        )
                        acc += self.beta * np.einsum("tsij,sj->ti", kd, sw_3)
                    if abs(self.gamma) > 0.0:
                        ks = eval_multigrid_vec_sl_kernel(
                            xt, self.mesh.nodes, self.spec
                        )
                        acc += self.gamma * np.einsum("tsij,sj->ti", ks, sw_3)
                    out_far[3 * i0 : 3 * i1] = acc.ravel()

        out = self.alpha * vec + out_far + (self._delta_near_bsr @ vec)
        if abs(self.rank1_normal_alpha) > 0.0:
            coeffs = self._comp_normal_sw @ vec
            out = out + self.rank1_normal_alpha * (
                self._comp_normal_t.T @ coeffs
            )
        return out

    def build_multigrid(
        self,
        config: OctreeMultigridConfig | None = None,
        *,
        use_mesh_connectivity: bool = True,
        surface_component_ids: np.ndarray | None = None,
    ) -> OctreeBIEMultigrid:
        """Build the 3D vector :class:`OctreeBIEMultigrid` preconditioner."""
        return OctreeBIEMultigrid.from_vector_element_operator(
            nodes=self.mesh.nodes,
            normals=self.mesh.normals,
            weights=self.mesh.quad_weights,
            spec=self.spec,
            alpha=self.alpha,
            beta=self.beta,
            gamma=self.gamma,
            element_offsets=self.element_offsets,
            self_blocks=self.self_blocks,
            near_blocks=self.near_blocks,
            config=config,
            fine_matvec=self.matvec,
            delta_near_bsr=self._delta_near_bsr,
            element_neighbors=(
                self.mesh.touching_neighbors if use_mesh_connectivity else None
            ),
            surface_component_ids=(
                self.node_component_ids
                if surface_component_ids is None and self.n_surface_components > 1
                else surface_component_ids
            ),
            rank1_normal_alpha=self.rank1_normal_alpha,
            rank1_normal_vecs=(
                self._comp_normal_sw
                if abs(self.rank1_normal_alpha) > 0.0
                else None
            ),
        )
