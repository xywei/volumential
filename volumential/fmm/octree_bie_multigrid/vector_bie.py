# SPDX-License-Identifier: MIT
"""3D vector (Stokes / Navier linear elasticity) triangular surface BIE operator."""

from __future__ import annotations

import math

import numpy as np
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
    _triangle_lagrange_eval,
    _triangle_near_singular_sinh_nodes,
)
from volumential.fmm.octree_bie_multigrid.sheets import (
    _connected_components_from_adj,
)
from volumential.fmm.octree_bie_multigrid.surface_bie import (
    _detect_close_sheet_pairs_and_mismatch,
    _prepare_tri_duffy_and_upsampled,
    _symmetrize_tri_operator_blocks,
)
from volumential.fmm.octree_bie_multigrid.types import (
    _VECTOR_MG_FAMILIES,
    MatvecBackendMode,
    MultigridKernelSpec,
    OctreeMultigridConfig,
    _mg_arr_f64,
    _mg_arr_i64,
)


def _vec_far_constants(
    spec: MultigridKernelSpec, beta: float, gamma: float
) -> tuple[float, float, float, float]:
    """Return ``(c_sl, kap, c_d3, c_om2)`` for 3D Stokes/Navier far direct."""
    if spec.family == "stokes":
        return (
            float(gamma) / (8.0 * math.pi * float(spec.viscosity)),
            1.0,
            float(beta) * (3.0 / (4.0 * math.pi)),
            0.0,
        )
    mu_e, nu_e = float(spec.shear_modulus), float(spec.poisson_ratio)
    om, om2 = 1.0 - nu_e, 1.0 - 2.0 * nu_e
    return (
        float(gamma) / (16.0 * math.pi * mu_e * om),
        3.0 - 4.0 * nu_e,
        float(beta) * (3.0 / (8.0 * math.pi * om)),
        float(beta) * (om2 / (8.0 * math.pi * om)),
    )


class TriangularVectorSurfaceBIEOperator:
    """High-order 3D vector BIE operator on an unstructured triangular mesh."""

    def __init__(
        self, mesh: TriangularSurfaceMesh, spec: MultigridKernelSpec, *,
        alpha: float = -0.5, beta: float = 1.0, gamma: float = 0.0,
        rank1_normal_alpha: float = 0.0, n_duffy_gl: int = 6,
        near_subdiv_gl: int = 5, near_distance_factor: float = 0.0,
        matvec_backend: MatvecBackendMode = "auto", fmm_tol: float = 1e-8,
        symmetrize: bool = False, use_compiled_c: bool = True, n_threads: int = 0,
    ) -> None:
        if not spec.is_vector:
            raise ValueError(
                "TriangularVectorSurfaceBIEOperator requires spec.family in "
                f"{sorted(_VECTOR_MG_FAMILIES)}, got {spec.family!r}"
            )
        self.mesh, self.spec = mesh, spec
        self.alpha, self.beta, self.gamma = float(alpha), float(beta), float(gamma)
        self.rank1_normal_alpha = float(rank1_normal_alpha)
        self.is_complex, self.dtype = False, np.dtype(np.float64)
        self.n_components, self.n_nodes = 3, mesh.n_nodes
        self.n_dofs, self.n_triangles = 3 * mesh.n_nodes, mesh.n_triangles
        self.n_q = mesh.n_q
        self.matvec_backend: MatvecBackendMode = matvec_backend
        self.fmm_tol, self.symmetrize = float(fmm_tol), bool(symmetrize)
        self.use_compiled_c, self.n_threads = bool(use_compiled_c), int(n_threads)
        self.dof_weights = np.repeat(mesh.quad_weights, 3)

        duffy_rules, l_hi, hi_xyz, hi_nrm, hi_wts = _prepare_tri_duffy_and_upsampled(
            mesh, n_duffy_gl, near_subdiv_gl
        )
        n_hi, n3 = int(l_hi.shape[0]), 3 * self.n_q

        def _eval_vec_k(
            xt: np.ndarray, xs: np.ndarray, ns: np.ndarray
        ) -> np.ndarray:
            out = np.zeros((xt.shape[0], xs.shape[0], 3, 3), dtype=np.float64)
            if abs(self.beta) > 0.0:
                out += self.beta * eval_multigrid_vec_dl_kernel(xt, xs, ns, spec)
            if abs(self.gamma) > 0.0:
                out += self.gamma * eval_multigrid_vec_sl_kernel(xt, xs, spec)
            return out

        self.self_blocks: list[np.ndarray] = []
        for t_idx in range(self.n_triangles):
            xt_nodes = mesh.nodes[t_idx * self.n_q : (t_idx + 1) * self.n_q]
            blk = np.zeros((n3, n3), dtype=np.float64)
            for a, (uv_d, w_d, l_d) in enumerate(duffy_rules):
                xs, ns, js = mesh.eval_curved_tri(t_idx, uv_d)
                kw = _eval_vec_k(xt_nodes[a : a + 1], xs, ns)[0] * (js * w_d)[
                    :, None, None
                ]
                blk[3 * a : 3 * a + 3, :] = np.einsum(
                    "hij,hb->ibj", kw, l_d
                ).reshape(3, n3)
            self.self_blocks.append(blk)

        nt = self.n_triangles
        (
            near_adj, nearly_singular_pairs, tri_radii,
            self.min_close_sheet_gap_ratio, self.close_sheet_mesh_mismatch_ratio,
        ) = _detect_close_sheet_pairs_and_mismatch(
            mesh, [list(mesh.touching_neighbors[ti]) for ti in range(nt)],
            near_distance_factor,
        )
        self._near_adj = tuple(tuple(nb) for nb in near_adj)

        self.near_blocks: dict[tuple[int, int], np.ndarray] = {}
        lib_c = _get_mg_compiled_lib() if (use_compiled_c and nt > 0) else None
        if lib_c is not None:
            pt_list = [ti for ti in range(nt) for _ in self._near_adj[ti]]
            ps_list = [tj for ti in range(nt) for tj in self._near_adj[ti]]
            n_np = len(pt_list)
            if n_np > 0:
                out_near = np.empty((n_np, n3, n3), dtype=np.float64)
                is_st = spec.family == "stokes"
                mu_v = spec.viscosity if is_st else spec.shear_modulus
                lib_c.mg_eval_vec_tri_near_pairs_f64(
                    0 if spec.family == "stokes" else 1, float(mu_v),
                    float(spec.poisson_ratio), float(self.beta), float(self.gamma),
                    n_np, int(self.n_q), n_hi,
                    _mg_arr_i64(np.asarray(pt_list, dtype=np.int64)),
                    _mg_arr_i64(np.asarray(ps_list, dtype=np.int64)),
                    _mg_arr_f64(mesh.nodes), _mg_arr_f64(hi_xyz),
                    _mg_arr_f64(hi_nrm), _mg_arr_f64(hi_wts),
                    _mg_arr_f64(l_hi), _mg_arr_f64(out_near), int(self.n_threads),
                )
                for p_i in range(n_np):
                    self.near_blocks[(pt_list[p_i], ps_list[p_i])] = out_near[p_i]
        else:
            for ti in range(self.n_triangles):
                xt = mesh.nodes[ti * self.n_q : (ti + 1) * self.n_q]
                for tj in self._near_adj[ti]:
                    kw = (
                        _eval_vec_k(xt, hi_xyz[tj], hi_nrm[tj])
                        * hi_wts[tj][None, :, None, None]
                    )
                    self.near_blocks[(ti, tj)] = np.einsum(
                        "ahij,hb->aibj", kw, l_hi
                    ).reshape(n3, n3)

        if nearly_singular_pairs:
            tri_v_all = mesh.vertices[mesh.triangles]
            for ti, tj in sorted(nearly_singular_pairs):
                blk_ns = self.near_blocks[(ti, tj)].copy()
                r_j = max(float(tri_radii[tj]), 1e-30)
                v_j0, v_j1, v_j2 = tri_v_all[tj]
                xt_tri = mesh.nodes[ti * self.n_q : (ti + 1) * self.n_q]
                for a in range(self.n_q):
                    u_st, v_st, d_a = _triangle_closest_point_uv(
                        xt_tri[a], v_j0, v_j1, v_j2
                    )
                    if d_a >= 0.45 * r_j:
                        continue
                    tight = (d_a / r_j) < 0.05
                    uv_s, w_s = _triangle_near_singular_sinh_nodes(
                        u_st, v_st, d_a, v_j0, v_j1, v_j2,
                        n_r=12 if tight else 9, n_t=12 if tight else 8,
                    )
                    xs, ns, js = mesh.eval_curved_tri(tj, uv_s)
                    l_s = _triangle_lagrange_eval(mesh.ref_uv, uv_s)
                    kw_s = _eval_vec_k(xt_tri[a : a + 1], xs, ns)[0] * (js * w_s)[
                        :, None, None
                    ]
                    blk_ns[3 * a : 3 * a + 3, :] = np.einsum(
                        "hij,hb->ibj", kw_s, l_s
                    ).reshape(3, n3)
                self.near_blocks[(ti, tj)] = blk_ns

        if self.symmetrize:
            _symmetrize_tri_operator_blocks(
                self.self_blocks, self.near_blocks, self.dof_weights, n3
            )

        self.element_offsets = (
            np.arange(self.n_triangles + 1, dtype=np.int64) * self.n_q
        )
        comps = _connected_components_from_adj(
            self.n_triangles, mesh.touching_neighbors
        )
        tri_comp = np.empty(self.n_triangles, dtype=np.int64)
        for cid, comp in enumerate(comps):
            tri_comp[comp] = cid
        n_mcomp = len(comps)
        self.n_surface_components = int(n_mcomp)
        self.node_component_ids = np.repeat(tri_comp, self.n_q)
        self._comp_normal_t = np.zeros((n_mcomp, self.n_dofs), dtype=np.float64)
        self._comp_normal_sw = np.zeros((n_mcomp, self.n_dofs), dtype=np.float64)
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
        self._delta_near_bsr = self._build_delta_near_bsr()
        self._dense_mat: np.ndarray | None = None
        self._stokes_fmm: AdaptiveStokes3DFMM | None = None

        if (
            spec.family == "navier_elasticity"
            and abs(self.beta) > 0.0
            and abs(self.gamma) == 0.0
        ):
            self._apply_navier_dl_cauchy_pv_correction()

        if matvec_backend == "fmm" and spec.family == "stokes":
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

    def _eval_far_direct(
        self, sw_3: np.ndarray, *, beta: float, gamma: float, n_threads: int
    ) -> np.ndarray:
        """Evaluate smooth far-field ``(beta D + gamma S) sw_3``."""
        if self.use_compiled_c and _get_mg_compiled_lib() is not None:
            c_sl, kap, c_d3, c_om2 = _vec_far_constants(self.spec, beta, gamma)
            out_3 = np.empty((self.n_nodes, 3), dtype=np.float64)
            _set_mg_omp_threads(n_threads)
            _get_mg_loopty_kernel(
                "vec_far_direct", "<f8",
                parallel=(n_threads != 1 and self.n_nodes >= 32),
            )(
                xyz=self._xyz_c, nrm=self._nrm_c,
                sw_vec=np.ascontiguousarray(sw_3, dtype=np.float64),
                c_sl=c_sl, kap=kap, c_d3=c_d3, c_om2=c_om2, out_vec=out_3,
            )
            return out_3.ravel()
        out_far = np.zeros(self.n_dofs, dtype=np.float64)
        for i0 in range(0, self.n_nodes, 256):
            i1 = min(self.n_nodes, i0 + 256)
            xt = self.mesh.nodes[i0:i1]
            acc = np.zeros((i1 - i0, 3), dtype=np.float64)
            if abs(beta) > 0.0:
                acc += beta * np.einsum(
                    "tsij,sj->ti",
                    eval_multigrid_vec_dl_kernel(
                        xt, self.mesh.nodes, self.mesh.normals, self.spec
                    ),
                    sw_3,
                )
            if abs(gamma) > 0.0:
                acc += gamma * np.einsum(
                    "tsij,sj->ti",
                    eval_multigrid_vec_sl_kernel(xt, self.mesh.nodes, self.spec),
                    sw_3,
                )
            out_far[3 * i0 : 3 * i1] = acc.ravel()
        return out_far

    def _apply_navier_dl_cauchy_pv_correction(self) -> None:
        """Apply exact Cauchy PV self-node diagonal correction for Navier DLP."""
        diag_corr = np.zeros((self.n_nodes, 3, 3), dtype=np.float64)
        for cid in range(self.n_surface_components):
            mask_n = self.node_component_ids == cid
            w_c = np.where(mask_n, self.mesh.quad_weights, 0.0)
            for k in range(3):
                e_k = np.zeros((self.n_nodes, 3), dtype=np.float64)
                e_k[mask_n, k] = 1.0
                out_far = self._eval_far_direct(
                    e_k * w_c[:, None],
                    beta=self.beta,
                    gamma=0.0,
                    n_threads=self.n_threads,
                )
                row_sum = (out_far + (self._delta_near_bsr @ e_k.ravel())).reshape(
                    self.n_nodes, 3
                )
                target_k = np.zeros(3, dtype=np.float64)
                target_k[k] = -0.5 * self.beta
                diag_corr[mask_n, :, k] = target_k[None, :] - row_sum[mask_n]
        for ti, blk in enumerate(self.self_blocks):
            for a in range(self.n_q):
                blk[3 * a : 3 * a + 3, 3 * a : 3 * a + 3] += diag_corr[
                    ti * self.n_q + a
                ]
        self._delta_near_bsr = self._build_delta_near_bsr()

    def _smooth_block(self, ti: int, tj: int) -> np.ndarray:
        """Evaluate smooth Nystrom ``3n_q x 3n_q`` block for ``(ti, tj)``."""
        nq, n3 = self.n_q, 3 * self.n_q
        si, sj = slice(ti * nq, (ti + 1) * nq), slice(tj * nq, (tj + 1) * nq)
        xt, xs = self.mesh.nodes[si], self.mesh.nodes[sj]
        k_sm = np.zeros((nq, nq, 3, 3), dtype=np.float64)
        if abs(self.beta) > 0.0:
            k_sm += self.beta * eval_multigrid_vec_dl_kernel(
                xt, xs, self.mesh.normals[sj], self.spec
            )
        if abs(self.gamma) > 0.0:
            k_sm += self.gamma * eval_multigrid_vec_sl_kernel(xt, xs, self.spec)
        return (
            (k_sm * self.mesh.quad_weights[None, sj, None, None])
            .transpose(0, 2, 1, 3)
            .reshape(n3, n3)
        )

    def _build_delta_near_bsr(self) -> sps.bsr_matrix:
        """Pack exact ``(singular_near - smooth_near)`` 3n_q x 3n_q blocks."""
        n3 = 3 * self.n_q
        tgts: list[int] = []
        srcs: list[int] = []
        blks: list[np.ndarray] = []
        for ti in range(self.n_triangles):
            tgts.append(ti)
            srcs.append(ti)
            blks.append(self.self_blocks[ti] - self._smooth_block(ti, ti))
            for tj in self._near_adj[ti]:
                tgts.append(ti)
                srcs.append(tj)
                blks.append(self.near_blocks[(ti, tj)] - self._smooth_block(ti, tj))
        return _build_bsr_from_box_pairs(
            np.asarray(blks, dtype=np.float64), np.asarray(tgts, dtype=np.int64),
            np.asarray(srcs, dtype=np.int64), self.n_triangles, self.n_triangles,
            n3, n3,
        )

    def _assemble_dense_matrix(self) -> np.ndarray:
        """Assemble exact dense ``(3N, 3N)`` matrix for fast moderate-N matvecs."""
        n3 = 3 * self.n_q
        k_all = np.zeros((self.n_nodes, self.n_nodes, 3, 3), dtype=np.float64)
        if abs(self.beta) > 0.0:
            k_all += self.beta * eval_multigrid_vec_dl_kernel(
                self.mesh.nodes, self.mesh.nodes, self.mesh.normals, self.spec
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
            si = slice(ti * n3, (ti + 1) * n3)
            mat[si, si] = self.self_blocks[ti]
            for tj in self._near_adj[ti]:
                mat[si, slice(tj * n3, (tj + 1) * n3)] = self.near_blocks[(ti, tj)]
        if abs(self.rank1_normal_alpha) > 0.0:
            mat += self.rank1_normal_alpha * (
                self._comp_normal_t.T @ self._comp_normal_sw
            )
        np.fill_diagonal(mat, mat.diagonal() + self.alpha)
        return mat

    def matvec(self, x: np.ndarray, *, n_threads: int = 0) -> np.ndarray:
        """Apply ``(alpha I + beta D + gamma S + alpha_n N_1) x``."""
        vec = np.asarray(x, dtype=np.float64).reshape(self.n_dofs)
        if self._dense_mat is not None:
            return self._dense_mat @ vec
        sw_3 = vec.reshape(self.n_nodes, 3) * self.mesh.quad_weights[:, None]
        if self._stokes_fmm is not None:
            vel_t = self._stokes_fmm.evaluate(
                forces=(
                    np.ascontiguousarray((self.gamma * sw_3).T)
                    if abs(self.gamma) > 0.0
                    else None
                ),
                doublets=(
                    np.ascontiguousarray((self.beta * sw_3).T)
                    if abs(self.beta) > 0.0
                    else None
                ),
                normals=(
                    np.ascontiguousarray(self.mesh.normals.T)
                    if abs(self.beta) > 0.0
                    else None
                ),
                pg=1,
                include_pressure=False,
            ).vel
            assert vel_t is not None
            out_far = np.ascontiguousarray(vel_t.T).reshape(self.n_dofs)
        else:
            out_far = self._eval_far_direct(
                sw_3,
                beta=self.beta,
                gamma=self.gamma,
                n_threads=int(n_threads) if n_threads > 0 else self.n_threads,
            )
        out = self.alpha * vec + out_far + (self._delta_near_bsr @ vec)
        if abs(self.rank1_normal_alpha) > 0.0:
            out = out + self.rank1_normal_alpha * (
                self._comp_normal_t.T @ (self._comp_normal_sw @ vec)
            )
        return out

    def build_multigrid(
        self, config: OctreeMultigridConfig | None = None, *,
        use_mesh_connectivity: bool = True,
        surface_component_ids: np.ndarray | None = None,
    ) -> OctreeBIEMultigrid:
        """Build the 3D vector :class:`OctreeBIEMultigrid` preconditioner."""
        return OctreeBIEMultigrid.from_vector_element_operator(
            nodes=self.mesh.nodes, normals=self.mesh.normals,
            weights=self.mesh.quad_weights, spec=self.spec, alpha=self.alpha,
            beta=self.beta, gamma=self.gamma, element_offsets=self.element_offsets,
            self_blocks=self.self_blocks, near_blocks=self.near_blocks,
            config=config, fine_matvec=self.matvec,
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
                self._comp_normal_sw if abs(self.rank1_normal_alpha) > 0.0 else None
            ),
        )
