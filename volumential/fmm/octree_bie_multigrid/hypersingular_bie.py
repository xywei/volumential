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


def _tri_tensor_gl_rule(n_gl: int) -> tuple[np.ndarray, np.ndarray]:
    """Return Duffy ``n_gl x n_gl`` Gauss--Legendre rule on the reference tri."""
    t_gl, w_gl = leggauss(n_gl)
    s_gl, ws_gl = 0.5 * (t_gl + 1.0), 0.5 * w_gl
    ss, tt = np.meshgrid(s_gl, s_gl, indexing="ij")
    uv = np.column_stack([ss.ravel(), ((1.0 - ss) * tt).ravel()])
    w = ((1.0 - ss) * (ws_gl[:, None] * ws_gl[None, :])).ravel()
    return uv, w


def _eval_tri_surface_curl(
    mesh: TriangularSurfaceMesh,
    tri_ids: list[int] | range,
    uv: np.ndarray,
    w: np.ndarray,
    fe_order: Literal[1, 2],
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate quadrature coordinates and weighted surface curls on *tri_ids*."""
    _, dpu, dpv = _fe_triangle_basis_and_grad(uv, fe_order)
    n_t, n_q, n_loc = len(tri_ids), int(uv.shape[0]), 3 if fe_order == 1 else 6
    xyz = np.empty((n_t, n_q, 3), dtype=np.float64)
    curl = np.empty((n_t, n_q, n_loc, 3), dtype=np.float64)
    for idx, ti in enumerate(tri_ids):
        x, _, _, dxu, dxv = _eval_curved_tri_with_tangents(mesh, ti, uv)
        xyz[idx] = x
        curl[idx] = (
            dpu[:, :, None] * dxv[:, None, :] - dpv[:, :, None] * dxu[:, None, :]
        ) * w[:, None, None]
    return xyz, curl


def _eval_maue_pair_batch(
    pt: np.ndarray, ps: np.ndarray, xyz: np.ndarray, curl: np.ndarray,
    spec: MultigridKernelSpec, lib_c: Any | None, n_threads: int,
) -> np.ndarray:
    """Evaluate Maue pair blocks ``C_t^T G C_s`` via Loopty LIR or NumPy."""
    n_p, n_q, n_loc = int(pt.size), int(xyz.shape[1]), int(curl.shape[2])
    out = np.zeros((n_p, n_loc, n_loc), dtype=np.float64)
    if n_p == 0:
        return out
    if lib_c is not None:
        lib_c.mg_eval_maue_pairs_f64(
            n_p, n_loc, n_q, n_q, _mg_arr_i64(pt), _mg_arr_i64(ps),
            _mg_arr_f64(xyz), _mg_arr_f64(curl), _mg_arr_f64(xyz),
            _mg_arr_f64(curl), _mg_arr_f64(out), int(n_threads),
        )
        return out
    for p_i in range(n_p):
        ti, tj = int(pt[p_i]), int(ps[p_i])
        g = eval_multigrid_sl_kernel(xyz[ti], xyz[tj], spec)
        out[p_i] = np.einsum("iad,ij,jbd->ab", curl[ti], g, curl[tj], optimize=True)
    return out


class TriangularHypersingularBIEOperator:
    """Strictly SPD Maue--Galerkin 3D Laplace hypersingular operator :math:`N`."""

    _is_hypersingular_bie_operator: bool = True

    def __init__(
        self, mesh: TriangularSurfaceMesh, *, fe_order: Literal[1, 2] = 2,
        stab_alpha: float = 1.0, n_duffy_gl: int = 5, near_subdiv_gl: int = 4,
        near_distance_factor: float = 0.0,
        matvec_backend: MatvecBackendMode = "auto", fmm_tol: float = 1e-8,
        use_compiled_c: bool = True, n_threads: int = 0,
    ) -> None:
        if fe_order not in (1, 2):
            raise ValueError(f"fe_order must be 1 or 2, got {fe_order!r}")
        self.mesh, self.fe_order = mesh, fe_order
        self.stab_alpha, self.is_complex = float(stab_alpha), False
        self.dtype = np.dtype(np.float64)
        self.spec = MultigridKernelSpec(family="laplace", dim=3, param=0.0)
        self.n_triangles, self.n_loc = mesh.n_triangles, 3 if fe_order == 1 else 6
        self.n_threads = int(n_threads)

        # Conforming P1/P2 global DOF table, physical DOF coords, and unit normals
        n_verts = int(mesh.vertices.shape[0])
        dof_coords_l = [mesh.vertices[i].copy() for i in range(n_verts)]
        dof_nrm_acc = np.zeros((n_verts, 3), dtype=np.float64)
        elem_dofs = np.empty((self.n_triangles, self.n_loc), dtype=np.int64)
        edge_mid_map: dict[tuple[int, int], int] = {}
        ref_c = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        ref_e = np.array([[0.5, 0.0], [0.5, 0.5], [0.0, 0.5]], dtype=np.float64)
        for ti in range(self.n_triangles):
            v0, v1, v2 = (int(v) for v in mesh.triangles[ti])
            elem_dofs[ti, :3] = (v0, v1, v2)
            _, nc, _ = mesh.eval_curved_tri(ti, ref_c)
            dof_nrm_acc[v0] += nc[0]
            dof_nrm_acc[v1] += nc[1]
            dof_nrm_acc[v2] += nc[2]
            if fe_order == 2:
                xe, _, _ = mesh.eval_curved_tri(ti, ref_e)
                for e_k, (va, vb) in enumerate(((v0, v1), (v1, v2), (v2, v0))):
                    key = (va, vb) if va < vb else (vb, va)
                    mid = edge_mid_map.get(key)
                    if mid is None:
                        mid = len(dof_coords_l)
                        edge_mid_map[key] = mid
                        dof_coords_l.append(xe[e_k].copy())
                    elem_dofs[ti, 3 + e_k] = mid

        self.elem_dofs = elem_dofs
        self.n_dofs = len(dof_coords_l)
        self.dof_nodes = np.asarray(dof_coords_l, dtype=np.float64)
        nrm_all = np.zeros((self.n_dofs, 3), dtype=np.float64)
        nrm_all[:n_verts] = dof_nrm_acc
        if fe_order == 2:
            for ti in range(self.n_triangles):
                _, ne, _ = mesh.eval_curved_tri(ti, ref_e)
                for e_k in range(3):
                    nrm_all[int(elem_dofs[ti, 3 + e_k])] += ne[e_k]
        self.dof_normals = nrm_all / np.maximum(
            np.linalg.norm(nrm_all, axis=1, keepdims=True), 1e-30
        )

        # Far-field curl matrices C_0, C_1, C_2 and consistent mass matrix
        q_uv, q_w = _triangle_dunavant_rule(4)
        self.n_qt = int(q_uv.shape[0])
        self.n_quad = self.n_triangles * self.n_qt
        phi_q, dphi_u_q, dphi_v_q = _fe_triangle_basis_and_grad(q_uv, fe_order)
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
        c_vals: tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]] = (
            [],
            [],
            [],
        )
        for ti in range(self.n_triangles):
            xq, _, jq, dxu, dxv = _eval_curved_tri_with_tangents(mesh, ti, q_uv)
            quad_xyz[ti] = xq
            dofs_t = elem_dofs[ti]
            cw = (
                dphi_u_q[:, :, None] * dxv[:, None, :]
                - dphi_v_q[:, :, None] * dxu[:, None, :]
            ) * q_w[:, None, None]
            quad_curl[ti] = cw
            wq = jq * q_w
            m_vec[dofs_t] += phi_q.T @ wq
            rr, cc = np.meshgrid(dofs_t, dofs_t, indexing="ij")
            m_rows.append(rr.ravel())
            m_cols.append(cc.ravel())
            m_vals.append((phi_q.T @ (wq[:, None] * phi_q)).ravel())
            rq, cq = np.meshgrid(
                np.arange(ti * self.n_qt, (ti + 1) * self.n_qt, dtype=np.int64),
                dofs_t,
                indexing="ij",
            )
            c_rows.append(rq.ravel())
            c_cols.append(cq.ravel())
            for a in range(3):
                c_vals[a].append(cw[:, :, a].ravel())

        self.quad_nodes = quad_xyz.reshape(self.n_quad, 3)
        self.mass_vec = m_vec
        self.mass_matrix = sps.coo_matrix(
            (np.concatenate(m_vals),
            (np.concatenate(m_rows), np.concatenate(m_cols))),
            shape=(self.n_dofs, self.n_dofs),
            dtype=np.float64,
        ).tocsr()
        n_comp, comp_labels = sps.csgraph.connected_components(
            self.mass_matrix, directed=False
        )
        self.n_components = int(n_comp)
        self.component_labels = np.asarray(comp_labels, dtype=np.int64)
        self.stab_vecs = np.zeros((self.n_components, self.n_dofs), dtype=np.float64)
        for cid in range(self.n_components):
            mask_c = self.component_labels == cid
            self.stab_vecs[cid, mask_c] = self.mass_vec[mask_c]

        cr_all, cc_all = np.concatenate(c_rows), np.concatenate(c_cols)
        self.curl_mats: tuple[Any, Any, Any] = tuple(
            sps.coo_matrix(
                (np.concatenate(c_vals[a]), (cr_all, cc_all)),
                shape=(self.n_quad, self.n_dofs),
                dtype=np.float64,
            ).tocsr()
            for a in range(3)
        )  # type: ignore[assignment]
        self._curl_csc = tuple(m.tocsc() for m in self.curl_mats)

        # Duffy singular self-triangle blocks
        duffy_self = []
        for a in range(self.n_qt):
            uv_d, w_d = _triangle_duffy_self_nodes(
                float(q_uv[a, 0]), float(q_uv[a, 1]), n_duffy_gl
            )
            _, dpu_d, dpv_d = _fe_triangle_basis_and_grad(uv_d, fe_order)
            duffy_self.append((uv_d, w_d, dpu_d, dpv_d))
        self_maue = np.zeros(
            (self.n_triangles, self.n_loc, self.n_loc), dtype=np.float64
        )
        for ti in range(self.n_triangles):
            blk = np.zeros((self.n_loc, self.n_loc), dtype=np.float64)
            for a, (uv_d, w_d, dpu_d, dpv_d) in enumerate(duffy_self):
                xs, _, _, dxsu, dxsv = _eval_curved_tri_with_tangents(mesh, ti, uv_d)
                cs_d = (
                    dpu_d[:, :, None] * dxsv[:, None, :]
                    - dpv_d[:, :, None] * dxsu[:, None, :]
                ) * w_d[:, None, None]
                g_row = eval_multigrid_sl_kernel(
                    quad_xyz[ti, a : a + 1], xs, self.spec
                )[0]
                blk += quad_curl[ti, a] @ np.tensordot(g_row, cs_d,
                    axes=([0], [0])).T
            self_maue[ti] = 0.5 * (blk + blk.T)

        # Touching + optional close-non-touching near pairs
        uv_hi, w_hi = _tri_tensor_gl_rule(near_subdiv_gl)
        hi_xyz, hi_curl = _eval_tri_surface_curl(
            mesh, range(self.n_triangles), uv_hi, w_hi, fe_order
        )
        adj_sets = [
            set(mesh.touching_neighbors[ti]) for ti in range(self.n_triangles)]
        touch_sets = [set(s) for s in adj_sets]
        if near_distance_factor > 0.0 and self.n_triangles > 1:
            tri_v = mesh.vertices[mesh.triangles]
            centroids = np.mean(tri_v, axis=1)
            radii = np.max(
                np.linalg.norm(tri_v - centroids[:, None, :], axis=2), axis=1
            )
            cand = KDTree(centroids).query_pairs(
                r=float(near_distance_factor) * 2.0 * float(np.max(radii)),
                output_type="ndarray",
            )
            if cand.size > 0:
                ci, cj = cand[:, 0], cand[:, 1]
                keep = np.linalg.norm(centroids[ci] - centroids[cj], axis=1) < float(
                    near_distance_factor
                ) * (radii[ci] + radii[cj])
                for ti_k, tj_k in zip(ci[keep], cj[keep], strict=True):
                    adj_sets[int(ti_k)].add(int(tj_k))
                    adj_sets[int(tj_k)].add(int(ti_k))

        pt_l: list[int] = []
        ps_l: list[int] = []
        close_pt_l: list[int] = []
        close_ps_l: list[int] = []
        for ti in range(self.n_triangles):
            for tj in sorted(adj_sets[ti]):
                if tj in touch_sets[ti]:
                    pt_l.append(ti)
                    ps_l.append(tj)
                else:
                    close_pt_l.append(ti)
                    close_ps_l.append(tj)

        lib_c = _get_mg_compiled_lib() if use_compiled_c else None
        close_n_gl = max(int(near_subdiv_gl), 12)
        if close_pt_l and close_n_gl > near_subdiv_gl:
            uv_cl, w_cl = _tri_tensor_gl_rule(close_n_gl)
            cl_tris = sorted(set(close_pt_l) | set(close_ps_l))
            cl_map = {ti: idx for idx, ti in enumerate(cl_tris)}
            cl_xyz, cl_curl = _eval_tri_surface_curl(
                mesh, cl_tris, uv_cl, w_cl, fe_order
            )
            cl_exact = _eval_maue_pair_batch(
                np.asarray([cl_map[t] for t in close_pt_l], dtype=np.int64),
                np.asarray([cl_map[t] for t in close_ps_l], dtype=np.int64),
                cl_xyz, cl_curl, self.spec, lib_c, self.n_threads,
            )
            cl_smooth = _eval_maue_pair_batch(
                np.asarray(close_pt_l, dtype=np.int64),
                np.asarray(close_ps_l, dtype=np.int64),
                quad_xyz, quad_curl, self.spec, lib_c, self.n_threads,
            )
        else:
            pt_l.extend(close_pt_l)
            ps_l.extend(close_ps_l)
            close_pt_l, close_ps_l = [], []
            cl_exact = cl_smooth = np.zeros(
                (0, self.n_loc, self.n_loc), dtype=np.float64
            )

        pt_arr = np.asarray(pt_l, dtype=np.int64)
        ps_arr = np.asarray(ps_l, dtype=np.int64)
        self_ids = np.arange(self.n_triangles, dtype=np.int64)
        near_exact = _eval_maue_pair_batch(
            pt_arr, ps_arr, hi_xyz, hi_curl, self.spec, lib_c, self.n_threads
        )
        near_smooth = _eval_maue_pair_batch(
            pt_arr, ps_arr, quad_xyz, quad_curl, self.spec, lib_c, self.n_threads
        )
        self_smooth = _eval_maue_pair_batch(
            self_ids, self_ids, quad_xyz, quad_curl, self.spec, lib_c, self.n_threads
        )

        # Assemble global sparse symmetric delta_near_csr and near_exact_csr
        d_rows: list[np.ndarray] = []
        d_cols: list[np.ndarray] = []
        d_vals: list[np.ndarray] = []
        e_vals: list[np.ndarray] = []

        def _push(ti: int, tj: int, exact_b: np.ndarray,
            smooth_b: np.ndarray) -> None:
            rr, cc = np.meshgrid(elem_dofs[ti], elem_dofs[tj], indexing="ij")
            d_rows.append(rr.ravel())
            d_cols.append(cc.ravel())
            d_vals.append((exact_b - smooth_b).ravel())
            e_vals.append(exact_b.ravel())

        for ti in range(self.n_triangles):
            _push(ti, ti, self_maue[ti], self_smooth[ti])
        for p_i in range(len(pt_l)):
            _push(pt_l[p_i], ps_l[p_i], near_exact[p_i], near_smooth[p_i])
        for p_i in range(len(close_pt_l)):
            _push(close_pt_l[p_i], close_ps_l[p_i], cl_exact[p_i], cl_smooth[p_i])

        rows_cat, cols_cat = np.concatenate(d_rows), np.concatenate(d_cols)
        delta_csr = sps.coo_matrix(
            (np.concatenate(d_vals), (rows_cat, cols_cat)),
            shape=(self.n_dofs, self.n_dofs),
            dtype=np.float64,
        ).tocsr()
        self.delta_near_csr: sps.csr_matrix = (
            0.5 * (delta_csr + delta_csr.T)
        ).tocsr()
        near_ex = sps.coo_matrix(
            (np.concatenate(e_vals), (rows_cat, cols_cat)),
            shape=(self.n_dofs, self.n_dofs),
            dtype=np.float64,
        ).tocsr()
        if self.stab_alpha != 0.0:
            near_ex = (
                near_ex
                + sps.diags(
                    self.stab_alpha * np.sum(self.stab_vecs * self.stab_vecs,
                    axis=0),
                    format="csr",
                )
            ).tocsr()
        self.near_exact_csr: sps.csr_matrix = (0.5 * (near_ex + near_ex.T)).tocsr()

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
        q3 = np.vstack([self.curl_mats[a] @ vec for a in range(3)])
        pot3 = self._fmm.evaluate(charges=q3, pg=1).pot
        out = sum(self.curl_mats[a].T @ pot3[a] for a in range(3)) + (
            self.delta_near_csr @ vec
        )
        if self.stab_alpha != 0.0:
            out = out + self.stab_vecs.T @ (self.stab_alpha * (self.stab_vecs @ vec))
        return np.asarray(out, dtype=np.float64)

    def rhs_from_nodal_function(self, f_nodal: np.ndarray) -> np.ndarray:
        """Return Galerkin load vector ``M_gal @ f_nodal`` for nodal data."""
        return np.asarray(
            self.mass_matrix @ np.asarray(f_nodal,
            dtype=np.float64).reshape(self.n_dofs),
            dtype=np.float64,
        )

    def build_multigrid(
        self, config: OctreeMultigridConfig | None = None
    ) -> OctreeBIEMultigrid:
        """Build an :class:`OctreeBIEMultigrid` preconditioner for :math:`N`."""
        return build_hypersingular_multigrid(self, config)
