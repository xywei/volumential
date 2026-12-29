# SPDX-License-Identifier: MIT
"""Triangular C^0 finite-element hypersingular BIE operator (Maue form)."""

from __future__ import annotations

from typing import (
    Any,
    Literal,
)

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import sparse as sps
from scipy.spatial import KDTree

from volumential.fmm._omg_bie_kernels import (
    load_omg_bie_aot_helpers as _get_mg_compiled_lib,
)
from volumential.fmm.adaptive_native_fmm import AdaptiveNativeFMM
from volumential.fmm.octree_bie_multigrid._hypersingular_mg import (
    build_hypersingular_multigrid,
)
from volumential.fmm.octree_bie_multigrid.kernels import eval_multigrid_sl_kernel
from volumential.fmm.octree_bie_multigrid.meshes import (
    TriangularSurfaceMesh,
    _eval_curved_tri_with_tangents,
)
from volumential.fmm.octree_bie_multigrid.multigrid import OctreeBIEMultigrid
from volumential.fmm.octree_bie_multigrid.quadrature import (
    _fe_triangle_basis_and_grad,
    _triangle_duffy_self_nodes,
    _triangle_dunavant_rule,
)
from volumential.fmm.octree_bie_multigrid.types import (
    MatvecBackendMode,
    MultigridKernelSpec,
    OctreeMultigridConfig,
    _mg_arr_f64,
    _mg_arr_i64,
)


class TriangularHypersingularBIEOperator:
    """Strictly SPD Maue--Galerkin 3D Laplace hypersingular operator :math:`N`.

    Discretizes the first-kind hypersingular boundary integral operator

    .. math::

        \\langle N u, v \\rangle = \\int_\\Gamma \\int_\\Gamma
        G(\\mathbf{x}-\\mathbf{y})
        \\,(\\operatorname{curl}_\\Gamma u(\\mathbf{x}) \\cdot
        \\operatorname{curl}_\\Gamma v(\\mathbf{y}))\\,dS_y\\,dS_x
        + \\alpha_{\\mathrm{stab}}
        \\Big(\\int_\\Gamma u\\,dS\\Big)\\Big(\\int_\\Gamma v\\,dS\\Big)

    using conforming curved :math:`P_1` or :math:`P_2` nodal finite elements on
    any :class:`TriangularSurfaceMesh`, exact 3-subtriangle Duffy singular
    self-triangle quadrature, upsampled touching-triangle quadrature, and a
    true :math:`O(N)` 3-density
    :class:`~volumential.fmm.adaptive_native_fmm.AdaptiveNativeFMM`
    far-field matvec.
    """


    _is_hypersingular_bie_operator: bool = True

    def __init__(
        self,
        mesh: TriangularSurfaceMesh,
        *,
        fe_order: Literal[1, 2] = 2,
        stab_alpha: float = 1.0,
        n_duffy_gl: int = 5,
        near_subdiv_gl: int = 4,
        near_distance_factor: float = 0.0,
        matvec_backend: MatvecBackendMode = "auto",
        fmm_tol: float = 1e-8,
        use_compiled_c: bool = True,
        n_threads: int = 0,
    ) -> None:
        if fe_order not in (1, 2):
            raise ValueError(f"fe_order must be 1 or 2, got {fe_order!r}")
        self.mesh = mesh
        self.fe_order: Literal[1, 2] = fe_order
        self.stab_alpha = float(stab_alpha)
        self.is_complex = False
        self.dtype = np.dtype(np.float64)
        self.spec = MultigridKernelSpec(family="laplace", dim=3, param=0.0)
        self.n_triangles = mesh.n_triangles
        self.n_loc = 3 if fe_order == 1 else 6
        self.n_threads = int(n_threads)

        # Build conforming P1/P2 global DOF table, physical DOF coords, and normals
        n_verts = int(mesh.vertices.shape[0])
        dof_coords_l: list[np.ndarray] = [
            mesh.vertices[i].copy() for i in range(n_verts)
        ]
        dof_nrm_acc = np.zeros((n_verts, 3), dtype=np.float64)
        elem_dofs = np.empty((self.n_triangles, self.n_loc), dtype=np.int64)
        edge_mid_map: dict[tuple[int, int], int] = {}

        ref_corner_uv = np.array(
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64
        )
        ref_edge_uv = np.array(
            [[0.5, 0.0], [0.5, 0.5], [0.0, 0.5]], dtype=np.float64
        )
        for ti in range(self.n_triangles):
            v0, v1, v2 = (int(v) for v in mesh.triangles[ti])
            elem_dofs[ti, 0] = v0
            elem_dofs[ti, 1] = v1
            elem_dofs[ti, 2] = v2
            _, nc, _ = mesh.eval_curved_tri(ti, ref_corner_uv)
            dof_nrm_acc[v0] += nc[0]
            dof_nrm_acc[v1] += nc[1]
            dof_nrm_acc[v2] += nc[2]
            if fe_order == 2:
                xe, ne, _ = mesh.eval_curved_tri(ti, ref_edge_uv)
                edges = ((v0, v1), (v1, v2), (v2, v0))
                for e_k, (va, vb) in enumerate(edges):
                    key = (va, vb) if va < vb else (vb, va)
                    mid_id = edge_mid_map.get(key)
                    if mid_id is None:
                        mid_id = len(dof_coords_l)
                        edge_mid_map[key] = mid_id
                        dof_coords_l.append(xe[e_k].copy())
                    elem_dofs[ti, 3 + e_k] = mid_id

        self.elem_dofs = elem_dofs
        self.n_dofs = len(dof_coords_l)
        self.dof_nodes = np.asarray(dof_coords_l, dtype=np.float64)

        # Accumulate smooth unit normals for all DOFs (vertices + edge midpoints)
        nrm_all = np.zeros((self.n_dofs, 3), dtype=np.float64)
        nrm_all[:n_verts] = dof_nrm_acc
        if fe_order == 2:
            for ti in range(self.n_triangles):
                _, ne, _ = mesh.eval_curved_tri(ti, ref_edge_uv)
                for e_k in range(3):
                    nrm_all[int(elem_dofs[ti, 3 + e_k])] += ne[e_k]
        nrm_len = np.maximum(np.linalg.norm(nrm_all, axis=1, keepdims=True), 1e-30)
        self.dof_normals = nrm_all / nrm_len

        # Quadrature rule for far-field curl evaluation (Dunavant order 4: 6 pts/tri)
        q_uv, q_w = _triangle_dunavant_rule(4)
        self.n_qt = int(q_uv.shape[0])
        self.n_quad = self.n_triangles * self.n_qt
        phi_q, dphi_u_q, dphi_v_q = _fe_triangle_basis_and_grad(q_uv, fe_order)

        # Build sparse curl matrices C_0, C_1, C_2 (N_quad x N_dofs), mass vec m,
        # and consistent mass matrix M_gal (for evaluating L2 projections / RHS)
        quad_xyz = np.empty((self.n_triangles, self.n_qt, 3), dtype=np.float64)
        quad_curl = np.empty(
            (self.n_triangles, self.n_qt, self.n_loc, 3), dtype=np.float64
        )
        m_vec = np.zeros(self.n_dofs, dtype=np.float64)
        m_rows: list[np.ndarray] = []
        m_cols: list[np.ndarray] = []
        m_vals: list[np.ndarray] = []

        c_rows: list[np.ndarray] = []
        c_cols: list[np.ndarray] = []
        c_vals_0: list[np.ndarray] = []
        c_vals_1: list[np.ndarray] = []
        c_vals_2: list[np.ndarray] = []

        for ti in range(self.n_triangles):
            xq, _, jq, dx_du, dx_dv = _eval_curved_tri_with_tangents(mesh, ti, q_uv)
            quad_xyz[ti] = xq
            dofs_t = elem_dofs[ti]
            # curl_Gamma phi_a * dS = (phi_u * x_v - phi_v * x_u) * q_w
            cw = (
                dphi_u_q[:, :, None] * dx_dv[:, None, :]
                - dphi_v_q[:, :, None] * dx_du[:, None, :]
            ) * q_w[:, None, None]
            quad_curl[ti] = cw

            wq_area = jq * q_w
            m_loc = phi_q.T @ (wq_area[:, None] * phi_q)
            m_vec[dofs_t] += phi_q.T @ wq_area
            rr, cc = np.meshgrid(dofs_t, dofs_t, indexing="ij")
            m_rows.append(rr.ravel())
            m_cols.append(cc.ravel())
            m_vals.append(m_loc.ravel())

            q_ids = np.arange(
                ti * self.n_qt, (ti + 1) * self.n_qt, dtype=np.int64
            )
            rq, cq = np.meshgrid(q_ids, dofs_t, indexing="ij")
            c_rows.append(rq.ravel())
            c_cols.append(cq.ravel())
            c_vals_0.append(cw[:, :, 0].ravel())
            c_vals_1.append(cw[:, :, 1].ravel())
            c_vals_2.append(cw[:, :, 2].ravel())

        self.quad_nodes = quad_xyz.reshape(self.n_quad, 3)
        self.mass_vec = m_vec
        self.mass_matrix = sps.coo_matrix(
            (
                np.concatenate(m_vals),
                (np.concatenate(m_rows), np.concatenate(m_cols)),
            ),
            shape=(self.n_dofs, self.n_dofs),
            dtype=np.float64,
        ).tocsr()
        n_comp, comp_labels = sps.csgraph.connected_components(
            self.mass_matrix, directed=False
        )
        self.n_components: int = int(n_comp)
        self.component_labels: np.ndarray = np.asarray(
            comp_labels, dtype=np.int64
        )
        self.stab_vecs: np.ndarray = np.zeros(
            (self.n_components, self.n_dofs), dtype=np.float64
        )
        for c_id in range(self.n_components):
            mask_c = self.component_labels == c_id
            self.stab_vecs[c_id, mask_c] = self.mass_vec[mask_c]

        cr_all = np.concatenate(c_rows)
        cc_all = np.concatenate(c_cols)
        self.curl_mats: tuple[Any, Any, Any] = (
            sps.coo_matrix(
                (np.concatenate(c_vals_0), (cr_all, cc_all)),
                shape=(self.n_quad, self.n_dofs),
                dtype=np.float64,
            ).tocsr(),
            sps.coo_matrix(
                (np.concatenate(c_vals_1), (cr_all, cc_all)),
                shape=(self.n_quad, self.n_dofs),
                dtype=np.float64,
            ).tocsr(),
            sps.coo_matrix(
                (np.concatenate(c_vals_2), (cr_all, cc_all)),
                shape=(self.n_quad, self.n_dofs),
                dtype=np.float64,
            ).tocsr(),
        )
        self._curl_csc = tuple(m.tocsc() for m in self.curl_mats)

        # Exact Duffy singular self-triangle + upsampled touching blocks
        duffy_self: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for a in range(self.n_qt):
            u0, v0 = float(q_uv[a, 0]), float(q_uv[a, 1])
            uv_d, w_d = _triangle_duffy_self_nodes(u0, v0, n_duffy_gl)
            _, dpu_d, dpv_d = _fe_triangle_basis_and_grad(uv_d, fe_order)
            duffy_self.append((uv_d, w_d, dpu_d, dpv_d))

        self_maue = np.zeros(
            (self.n_triangles, self.n_loc, self.n_loc), dtype=np.float64
        )
        for ti in range(self.n_triangles):
            blk = np.zeros((self.n_loc, self.n_loc), dtype=np.float64)
            for a in range(self.n_qt):
                uv_d, w_d, dpu_d, dpv_d = duffy_self[a]
                xs, _, _, dxs_u, dxs_v = _eval_curved_tri_with_tangents(
                    mesh, ti, uv_d
                )
                cs_d = (
                    dpu_d[:, :, None] * dxs_v[:, None, :]
                    - dpv_d[:, :, None] * dxs_u[:, None, :]
                ) * w_d[:, None, None]  # (n_d, n_loc, 3)
                g_row = eval_multigrid_sl_kernel(
                    quad_xyz[ti, a : a + 1], xs, self.spec
                )[0]  # (n_d,)
                ct_a = quad_curl[ti, a]  # (n_loc, 3)
                weighted_cs = np.tensordot(g_row, cs_d, axes=([0], [0]))
                blk += ct_a @ weighted_cs.T
            self_maue[ti] = 0.5 * (blk + blk.T)

        # Upsampled touching-triangle blocks
        t_gl, w_gl = leggauss(near_subdiv_gl)
        s_gl = 0.5 * (t_gl + 1.0)
        ws_gl = 0.5 * w_gl
        ss, tt = np.meshgrid(s_gl, s_gl, indexing="ij")
        uv_hi = np.column_stack([ss.ravel(), ((1.0 - ss) * tt).ravel()])
        w_hi = ((1.0 - ss) * (ws_gl[:, None] * ws_gl[None, :])).ravel()
        n_hi = int(uv_hi.shape[0])
        _, dpu_hi, dpv_hi = _fe_triangle_basis_and_grad(uv_hi, fe_order)

        hi_xyz = np.empty((self.n_triangles, n_hi, 3), dtype=np.float64)
        hi_curl = np.empty((self.n_triangles, n_hi, self.n_loc, 3), dtype=np.float64)
        for ti in range(self.n_triangles):
            xh, _, _, dxh_u, dxh_v = _eval_curved_tri_with_tangents(mesh, ti, uv_hi)
            hi_xyz[ti] = xh
            hi_curl[ti] = (
                dpu_hi[:, :, None] * dxh_v[:, None, :]
                - dpv_hi[:, :, None] * dxh_u[:, None, :]
            ) * w_hi[:, None, None]

        near_adj_h: list[list[int]] = [
            list(mesh.touching_neighbors[ti]) for ti in range(self.n_triangles)
        ]
        if near_distance_factor > 0.0 and self.n_triangles > 1:
            tri_v = mesh.vertices[mesh.triangles]
            centroids = np.mean(tri_v, axis=1)
            radii = np.max(
                np.linalg.norm(tri_v - centroids[:, None, :], axis=2), axis=1
            )
            max_r = float(np.max(radii))
            kd = KDTree(centroids)
            cand_pairs = kd.query_pairs(
                r=float(near_distance_factor) * 2.0 * max_r,
                output_type="ndarray",
            )
            if cand_pairs.size > 0:
                ci = cand_pairs[:, 0]
                cj = cand_pairs[:, 1]
                dists = np.linalg.norm(centroids[ci] - centroids[cj], axis=1)
                keep = dists < float(near_distance_factor) * (
                    radii[ci] + radii[cj]
                )
                adj_sets = [set(nb) for nb in near_adj_h]
                for ti_k, tj_k in zip(ci[keep], cj[keep], strict=True):
                    ti_i, tj_i = int(ti_k), int(tj_k)
                    if tj_i not in adj_sets[ti_i]:
                        adj_sets[ti_i].add(tj_i)
                        adj_sets[tj_i].add(ti_i)
                near_adj_h = [sorted(s) for s in adj_sets]

        pt_l: list[int] = []
        ps_l: list[int] = []
        close_pt_l: list[int] = []
        close_ps_l: list[int] = []
        touch_sets = [
            set(mesh.touching_neighbors[ti]) for ti in range(self.n_triangles)
        ]
        for ti in range(self.n_triangles):
            for tj in near_adj_h[ti]:
                if tj in touch_sets[ti]:
                    pt_l.append(ti)
                    ps_l.append(tj)
                else:
                    close_pt_l.append(ti)
                    close_ps_l.append(tj)

        # Higher-order quadrature for close non-touching opposite-wall pairs
        # (e.g. close 2-sphere gaps or thin plates) to preserve strict SPD!
        close_n_gl = max(int(near_subdiv_gl), 12)
        if close_pt_l and close_n_gl > near_subdiv_gl:
            tc_gl, wc_gl = leggauss(close_n_gl)
            sc_gl = 0.5 * (tc_gl + 1.0)
            wsc_gl = 0.5 * wc_gl
            ssc, ttc = np.meshgrid(sc_gl, sc_gl, indexing="ij")
            uv_cl = np.column_stack([ssc.ravel(), ((1.0 - ssc) * ttc).ravel()])
            w_cl = ((1.0 - ssc) * (wsc_gl[:, None] * wsc_gl[None, :])).ravel()
            n_cl = int(uv_cl.shape[0])
            _, dpu_cl, dpv_cl = _fe_triangle_basis_and_grad(uv_cl, fe_order)
            cl_tris = sorted(set(close_pt_l) | set(close_ps_l))
            cl_map = {t_i: idx for idx, t_i in enumerate(cl_tris)}
            cl_xyz = np.empty((len(cl_tris), n_cl, 3), dtype=np.float64)
            cl_curl = np.empty(
                (len(cl_tris), n_cl, self.n_loc, 3), dtype=np.float64
            )
            for idx_c, t_i in enumerate(cl_tris):
                xc, _, _, dxc_u, dxc_v = _eval_curved_tri_with_tangents(
                    mesh, t_i, uv_cl
                )
                cl_xyz[idx_c] = xc
                cl_curl[idx_c] = (
                    dpu_cl[:, :, None] * dxc_v[:, None, :]
                    - dpv_cl[:, :, None] * dxc_u[:, None, :]
                ) * w_cl[:, None, None]
            cl_pt_loc = np.asarray(
                [cl_map[t_i] for t_i in close_pt_l], dtype=np.int64
            )
            cl_ps_loc = np.asarray(
                [cl_map[t_j] for t_j in close_ps_l], dtype=np.int64
            )
            n_cl_pairs = len(close_pt_l)
            cl_exact = np.empty(
                (n_cl_pairs, self.n_loc, self.n_loc), dtype=np.float64
            )
            cl_smooth = np.empty(
                (n_cl_pairs, self.n_loc, self.n_loc), dtype=np.float64
            )
            cl_pt_glob = np.asarray(close_pt_l, dtype=np.int64)
            cl_ps_glob = np.asarray(close_ps_l, dtype=np.int64)
            lib_c_cl = _get_mg_compiled_lib() if use_compiled_c else None
            if lib_c_cl is not None:
                lib_c_cl.mg_eval_maue_pairs_f64(
                    int(n_cl_pairs),
                    int(self.n_loc),
                    int(n_cl),
                    int(n_cl),
                    _mg_arr_i64(cl_pt_loc),
                    _mg_arr_i64(cl_ps_loc),
                    _mg_arr_f64(cl_xyz),
                    _mg_arr_f64(cl_curl),
                    _mg_arr_f64(cl_xyz),
                    _mg_arr_f64(cl_curl),
                    _mg_arr_f64(cl_exact),
                    int(self.n_threads),
                )
                lib_c_cl.mg_eval_maue_pairs_f64(
                    int(n_cl_pairs),
                    int(self.n_loc),
                    int(self.n_qt),
                    int(self.n_qt),
                    _mg_arr_i64(cl_pt_glob),
                    _mg_arr_i64(cl_ps_glob),
                    _mg_arr_f64(quad_xyz),
                    _mg_arr_f64(quad_curl),
                    _mg_arr_f64(quad_xyz),
                    _mg_arr_f64(quad_curl),
                    _mg_arr_f64(cl_smooth),
                    int(self.n_threads),
                )
            else:
                for p_i in range(n_cl_pairs):
                    li, lj = int(cl_pt_loc[p_i]), int(cl_ps_loc[p_i])
                    gi, gj = close_pt_l[p_i], close_ps_l[p_i]
                    g_cl = eval_multigrid_sl_kernel(
                        cl_xyz[li], cl_xyz[lj], self.spec
                    )
                    cl_exact[p_i] = np.einsum(
                        "iad,ij,jbd->ab",
                        cl_curl[li],
                        g_cl,
                        cl_curl[lj],
                        optimize=True,
                    )
                    g_sm = eval_multigrid_sl_kernel(
                        quad_xyz[gi], quad_xyz[gj], self.spec
                    )
                    cl_smooth[p_i] = np.einsum(
                        "iad,ij,jbd->ab",
                        quad_curl[gi],
                        g_sm,
                        quad_curl[gj],
                        optimize=True,
                    )
        else:
            pt_l.extend(close_pt_l)
            ps_l.extend(close_ps_l)
            close_pt_l = []
            close_ps_l = []
            cl_exact = np.zeros((0, self.n_loc, self.n_loc), dtype=np.float64)
            cl_smooth = np.zeros((0, self.n_loc, self.n_loc), dtype=np.float64)

        n_np = len(pt_l)
        pt_arr = np.asarray(pt_l, dtype=np.int64)
        ps_arr = np.asarray(ps_l, dtype=np.int64)

        lib_c = _get_mg_compiled_lib() if use_compiled_c else None
        if n_np > 0 and lib_c is not None:
            near_exact = np.empty((n_np, self.n_loc, self.n_loc), dtype=np.float64)
            near_smooth = np.empty((n_np, self.n_loc, self.n_loc), dtype=np.float64)
            self_smooth = np.empty(
                (self.n_triangles, self.n_loc, self.n_loc), dtype=np.float64
            )
            self_ids = np.arange(self.n_triangles, dtype=np.int64)
            lib_c.mg_eval_maue_pairs_f64(
                int(n_np),
                int(self.n_loc),
                int(n_hi),
                int(n_hi),
                _mg_arr_i64(pt_arr),
                _mg_arr_i64(ps_arr),
                _mg_arr_f64(hi_xyz),
                _mg_arr_f64(hi_curl),
                _mg_arr_f64(hi_xyz),
                _mg_arr_f64(hi_curl),
                _mg_arr_f64(near_exact),
                int(self.n_threads),
            )
            lib_c.mg_eval_maue_pairs_f64(
                int(n_np),
                int(self.n_loc),
                int(self.n_qt),
                int(self.n_qt),
                _mg_arr_i64(pt_arr),
                _mg_arr_i64(ps_arr),
                _mg_arr_f64(quad_xyz),
                _mg_arr_f64(quad_curl),
                _mg_arr_f64(quad_xyz),
                _mg_arr_f64(quad_curl),
                _mg_arr_f64(near_smooth),
                int(self.n_threads),
            )
            lib_c.mg_eval_maue_pairs_f64(
                int(self.n_triangles),
                int(self.n_loc),
                int(self.n_qt),
                int(self.n_qt),
                _mg_arr_i64(self_ids),
                _mg_arr_i64(self_ids),
                _mg_arr_f64(quad_xyz),
                _mg_arr_f64(quad_curl),
                _mg_arr_f64(quad_xyz),
                _mg_arr_f64(quad_curl),
                _mg_arr_f64(self_smooth),
                int(self.n_threads),
            )
        else:
            near_exact = np.zeros((n_np, self.n_loc, self.n_loc), dtype=np.float64)
            near_smooth = np.zeros((n_np, self.n_loc, self.n_loc), dtype=np.float64)
            self_smooth = np.zeros(
                (self.n_triangles, self.n_loc, self.n_loc), dtype=np.float64
            )
            for ti in range(self.n_triangles):
                g_ii = eval_multigrid_sl_kernel(
                    quad_xyz[ti], quad_xyz[ti], self.spec
                )
                for a in range(3):
                    ca = quad_curl[ti, :, :, a]
                    self_smooth[ti] += ca.T @ g_ii @ ca
            for p_i in range(n_np):
                ti, tj = pt_l[p_i], ps_l[p_i]
                g_hi = eval_multigrid_sl_kernel(hi_xyz[ti], hi_xyz[tj], self.spec)
                g_sm = eval_multigrid_sl_kernel(
                    quad_xyz[ti], quad_xyz[tj], self.spec
                )
                for a in range(3):
                    near_exact[p_i] += (
                        hi_curl[ti, :, :, a].T @ g_hi @ hi_curl[tj, :, :, a]
                    )
                    near_smooth[p_i] += (
                        quad_curl[ti, :, :, a].T @ g_sm @ quad_curl[tj, :, :, a]
                    )

        # Assemble global sparse symmetric delta_near_csr = exact_near - smooth_near
        # AND sparse touching-element stiffness near_exact_csr for zero-Schwarz SymGS
        d_rows: list[np.ndarray] = []
        d_cols: list[np.ndarray] = []
        d_vals: list[np.ndarray] = []
        e_vals: list[np.ndarray] = []
        for ti in range(self.n_triangles):
            d_blk = self_maue[ti] - self_smooth[ti]
            dt_ids = elem_dofs[ti]
            rr, cc = np.meshgrid(dt_ids, dt_ids, indexing="ij")
            d_rows.append(rr.ravel())
            d_cols.append(cc.ravel())
            d_vals.append(d_blk.ravel())
            e_vals.append(self_maue[ti].ravel())
        for p_i in range(n_np):
            ti, tj = pt_l[p_i], ps_l[p_i]
            d_blk = near_exact[p_i] - near_smooth[p_i]
            rr, cc = np.meshgrid(elem_dofs[ti], elem_dofs[tj], indexing="ij")
            d_rows.append(rr.ravel())
            d_cols.append(cc.ravel())
            d_vals.append(d_blk.ravel())
            e_vals.append(near_exact[p_i].ravel())
        for p_i in range(len(close_pt_l)):
            ti, tj = close_pt_l[p_i], close_ps_l[p_i]
            d_blk = cl_exact[p_i] - cl_smooth[p_i]
            rr, cc = np.meshgrid(elem_dofs[ti], elem_dofs[tj], indexing="ij")
            d_rows.append(rr.ravel())
            d_cols.append(cc.ravel())
            d_vals.append(d_blk.ravel())
            e_vals.append(cl_exact[p_i].ravel())

        rows_cat = np.concatenate(d_rows)
        cols_cat = np.concatenate(d_cols)
        delta_csr = sps.coo_matrix(
            (np.concatenate(d_vals), (rows_cat, cols_cat)),
            shape=(self.n_dofs, self.n_dofs),
            dtype=np.float64,
        ).tocsr()
        self.delta_near_csr: sps.csr_matrix = (
            0.5 * (delta_csr + delta_csr.T)
        ).tocsr()
        near_ex_csr = sps.coo_matrix(
            (np.concatenate(e_vals), (rows_cat, cols_cat)),
            shape=(self.n_dofs, self.n_dofs),
            dtype=np.float64,
        ).tocsr()
        if self.stab_alpha != 0.0:
            stab_diag = self.stab_alpha * np.sum(
                self.stab_vecs * self.stab_vecs, axis=0
            )
            near_ex_csr = (near_ex_csr + sps.diags(stab_diag, format="csr")).tocsr()
        self.near_exact_csr: sps.csr_matrix = (
            0.5 * (near_ex_csr + near_ex_csr.T)
        ).tocsr()

        self._fmm: AdaptiveNativeFMM | None = None
        self._dense_mat: np.ndarray | None = None
        if matvec_backend == "fmm" or (
            matvec_backend == "auto" and self.n_dofs > 1024
        ):
            self._fmm = AdaptiveNativeFMM(
                self.quad_nodes,
                kernel="laplace",
                tol=float(fmm_tol),
                normalization="green",
                layout="Nxd",
            )
        else:
            # Explicit dense Galerkin matrix for small tests
            g_all = eval_multigrid_sl_kernel(
                self.quad_nodes, self.quad_nodes, self.spec
            )
            mat = self.delta_near_csr.toarray()
            for a in range(3):
                ca_d = self.curl_mats[a].toarray()
                mat += ca_d.T @ g_all @ ca_d
            if self.stab_alpha != 0.0:
                mat += self.stab_alpha * (self.stab_vecs.T @ self.stab_vecs)
            self._dense_mat = 0.5 * (mat + mat.T)

    def matvec(self, u: np.ndarray) -> np.ndarray:
        """Apply the strictly SPD stabilized hypersingular operator :math:`N u`."""
        vec = np.ascontiguousarray(
            np.asarray(u, dtype=np.float64).reshape(self.n_dofs)
        )
        if self._dense_mat is not None:
            return self._dense_mat @ vec
        assert self._fmm is not None
        q3 = np.vstack(
            [
                self.curl_mats[0] @ vec,
                self.curl_mats[1] @ vec,
                self.curl_mats[2] @ vec,
            ]
        )
        pot3 = self._fmm.evaluate(charges=q3, pg=1).pot
        out = (
            self.curl_mats[0].T @ pot3[0]
            + self.curl_mats[1].T @ pot3[1]
            + self.curl_mats[2].T @ pot3[2]
            + self.delta_near_csr @ vec
        )
        if self.stab_alpha != 0.0:
            s_vals = self.stab_alpha * (self.stab_vecs @ vec)
            out = out + (self.stab_vecs.T @ s_vals)
        return out

    def rhs_from_nodal_function(self, f_nodal: np.ndarray) -> np.ndarray:
        """Return Galerkin load vector ``M_gal @ f_nodal`` for nodal data."""
        f_arr = np.asarray(f_nodal, dtype=np.float64).reshape(self.n_dofs)
        return np.asarray(self.mass_matrix @ f_arr, dtype=np.float64)

    def build_multigrid(
        self, config: OctreeMultigridConfig | None = None
    ) -> OctreeBIEMultigrid:
        """Build an :class:`OctreeBIEMultigrid` preconditioner for :math:`N`."""
        return build_hypersingular_multigrid(self, config)
