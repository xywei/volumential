# SPDX-License-Identifier: MIT
"""Scalar triangular and anisotropic patch surface BIE operators."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import sparse as sps
from scipy.spatial import KDTree

from volumential.fmm._omg_bie_kernels import (
    load_omg_bie_aot_helpers as _get_mg_compiled_lib,
    rows_view as _mg_rows_view,
    set_omg_omp_threads as _set_mg_omp_threads,
)
from volumential.fmm._surface_bie_kernels import (
    native_c_surface_bie_kernel as _surface_bie_loopty_kernel,
)
from volumential.fmm.adaptive_native_fmm import AdaptiveNativeFMM
from volumential.fmm.compressed_bbq import (
    IntrinsicPatchSurface,
    build_polar_sinh_rule,
    eval_intrinsic_patch_chart_batched,
    lagrange_1d_val_deriv,
)
from volumential.fmm.fast_surface_bie import _FAMILY_TO_CODE as _FAST_FAMILY_TO_CODE
from volumential.fmm.nonclassical_pde_fmm import (
    NonClassicalPDESpec,
    make_anisotropic_diffusion_pde,
)
from volumential.fmm.octree_bie_multigrid.kernels import (
    _aniso_inv_and_pref,
    _build_bsr_from_box_pairs,
    eval_multigrid_dl_kernel,
    eval_multigrid_sl_kernel,
)
from volumential.fmm.octree_bie_multigrid.meshes import TriangularSurfaceMesh
from volumential.fmm.octree_bie_multigrid.multigrid import OctreeBIEMultigrid
from volumential.fmm.octree_bie_multigrid.quadrature import (
    _triangle_closest_point_uv,
    _triangle_duffy_self_nodes,
    _triangle_lagrange_eval,
    _triangle_near_singular_sinh_nodes,
)
from volumential.fmm.octree_bie_multigrid.types import (
    MatvecBackendMode,
    MultigridKernelSpec,
    OctreeMultigridConfig,
    _mg_arr_f64,
    _mg_arr_i64,
    _mg_arr_val,
)


_SCALAR_TRI_FAM_CODE: dict[str, int] = {
    "laplace": 0, "yukawa": 1, "helmholtz": 2, "anisotropic_diffusion": 3,
}


def _prepare_tri_duffy_and_upsampled(
    mesh: TriangularSurfaceMesh, n_duffy_gl: int, near_subdiv_gl: int
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], np.ndarray, np.ndarray,
np.ndarray, np.ndarray]:
    """Precompute 3-subtriangle Duffy rules and upsampled triangle geometry."""
    duffy_rules = [
        (uv_d, w_d, _triangle_lagrange_eval(mesh.ref_uv, uv_d))
        for a in range(mesh.n_q)
        for uv_d,
        w_d in [_triangle_duffy_self_nodes(float(mesh.ref_uv[a, 0]),
        float(mesh.ref_uv[a, 1]), n_duffy_gl)]
    ]
    t_gl, w_gl = leggauss(near_subdiv_gl)
    s_gl, ws_gl = 0.5 * (t_gl + 1.0), 0.5 * w_gl
    ss, tt = np.meshgrid(s_gl, s_gl, indexing="ij")
    uv_hi = np.column_stack([ss.ravel(), ((1.0 - ss) * tt).ravel()])
    w_hi = ((1.0 - ss) * (ws_gl[:, None] * ws_gl[None, :])).ravel()
    l_hi = np.ascontiguousarray(_triangle_lagrange_eval(mesh.ref_uv, uv_hi),
        dtype=np.float64)
    n_hi = int(uv_hi.shape[0])
    hi_xyz, hi_nrm, hi_wts = np.empty((mesh.n_triangles, n_hi,
        3)), np.empty((mesh.n_triangles, n_hi, 3)), np.empty((mesh.n_triangles,
        n_hi))
    for t_idx in range(mesh.n_triangles):
        xh, nh, jh = mesh.eval_curved_tri(t_idx, uv_hi)
        hi_xyz[t_idx], hi_nrm[t_idx], hi_wts[t_idx] = xh, nh, jh * w_hi
    return duffy_rules, l_hi, hi_xyz, hi_nrm, hi_wts


def _symmetrize_tri_operator_blocks(
    self_blocks: list[np.ndarray],
    near_blocks: dict[tuple[int, int], np.ndarray],
    dof_weights: np.ndarray,
    blk_sz: int,
) -> None:
    """Apply ``W^{1/2}``-similarity symmetrization to triangle self/near blocks."""
    sw = np.sqrt(np.maximum(dof_weights, 1e-30))
    isw = 1.0 / sw
    for ti, blk in enumerate(self_blocks):
        sl = slice(ti * blk_sz, (ti + 1) * blk_sz)
        bs = (sw[sl, None] * blk) * isw[None, sl]
        self_blocks[ti] = (isw[sl, None] * (0.5 * (bs + bs.T))) * sw[None, sl]
    visited: set[tuple[int, int]] = set()
    for (ti, tj), blk_ij in list(near_blocks.items()):
        if (ti, tj) in visited or (tj, ti) not in near_blocks:
            continue
        si, sj = slice(ti * blk_sz, (ti + 1) * blk_sz), slice(tj * blk_sz,
            (tj + 1) * blk_sz)
        avg = 0.5 * ((sw[si, None] * blk_ij) * isw[None,
            sj] + ((sw[sj, None] * near_blocks[(tj, ti)]) * isw[None, si]).T)
        near_blocks[(ti, tj)] = (isw[si, None] * avg) * sw[None, sj]
        near_blocks[(tj, ti)] = (isw[sj, None] * avg.T) * sw[None, si]
        visited.update(((ti, tj), (tj, ti)))


def _detect_close_sheet_pairs_and_mismatch(
    mesh: TriangularSurfaceMesh, near_adj: list[list[int]],
    near_distance_factor: float
) -> tuple[list[list[int]], set[tuple[int, int]], np.ndarray, float, float]:
    """Detect close non-touching triangle pairs and opposing-mesh alignment."""
    tri_v = mesh.vertices[mesh.triangles]
    centroids = np.mean(tri_v, axis=1)
    radii = np.max(np.linalg.norm(tri_v - centroids[:, None, :], axis=2), axis=1)
    if mesh.n_triangles <= 1:
        return near_adj, set(), radii, float("inf"), 0.0

    nrm_raw = np.cross(tri_v[:, 1] - tri_v[:, 0], tri_v[:, 2] - tri_v[:, 0])
    tri_nrm = nrm_raw / np.maximum(np.linalg.norm(nrm_raw, axis=1, keepdims=True),
        1e-30)
    adj_sets = [set(nb) for nb in near_adj]
    touch_sets = [set(nb) for nb in mesh.touching_neighbors]
    search_fac = max(float(near_distance_factor), 1.35)
    cand_pairs = KDTree(centroids).query_pairs(r=search_fac * 2.0
        * float(np.max(radii)), output_type="ndarray")
    nearly_singular_pairs: set[tuple[int, int]] = set()
    min_gap_ratio, opp_tangential, n_q = float("inf"), {}, int(mesh.ref_uv.shape[0])

    if cand_pairs.size > 0:
        ci, cj = cand_pairs[:, 0], cand_pairs[:, 1]
        c_dists = np.linalg.norm(centroids[ci] - centroids[cj], axis=1)
        keep = c_dists < search_fac * (radii[ci] + radii[cj])
        for ti_k, tj_k, cd_k in zip(ci[keep], cj[keep], c_dists[keep], strict=True):
            ti_i, tj_i = int(ti_k), int(tj_k)
            if tj_i in touch_sets[ti_i]:
                continue
            r_i, r_j = max(float(radii[ti_i]), 1e-30), max(float(radii[tj_i]), 1e-30)
            if near_distance_factor > 0.0 and cd_k < float(near_distance_factor) * (
                r_i + r_j):
                adj_sets[ti_i].add(tj_i)
                adj_sets[tj_i].add(ti_i)
            if cd_k > 1.35 * (r_i + r_j):
                continue
            vi, vj = tri_v[ti_i], tri_v[tj_i]
            d_ci_j = _triangle_closest_point_uv(centroids[ti_i], vj[0], vj[1],
                vj[2])[2]
            d_cj_i = _triangle_closest_point_uv(centroids[tj_i], vi[0], vi[1],
                vi[2])[2]
            for src_t, dst_t, d_c, r_dst, v_dst in ((ti_i, tj_i, d_ci_j, r_j, vj),
                (tj_i, ti_i, d_cj_i, r_i, vi)):
                d_min = d_c
                if d_c < 1.1 * r_dst:
                    d_min = min(d_min, *(
                        _triangle_closest_point_uv(pt, v_dst[0], v_dst[1],
                        v_dst[2])[2]
                        for pt in mesh.nodes[src_t * n_q : (src_t + 1) * n_q]
                    ))
                if d_min < 0.45 * r_dst:
                    adj_sets[src_t].add(dst_t)
                    nearly_singular_pairs.add((src_t, dst_t))
            if float(np.dot(tri_nrm[ti_i], tri_nrm[tj_i])) < -0.5:
                r_loc, d_gap = min(r_i, r_j), min(d_ci_j, d_cj_i)
                if d_gap < 0.1 * r_loc:
                    min_gap_ratio = min(min_gap_ratio, d_gap / r_loc)
                    dc = centroids[ti_i] - centroids[tj_i]
                    for t_id, n_other, r_cur in ((ti_i, tri_nrm[tj_i], r_i),
                        (tj_i, tri_nrm[ti_i], r_j)):
                        off = float(np.linalg.norm(dc - float(np.dot(dc,
                            n_other)) * n_other)) / r_cur
                        opp_tangential[t_id] = min(opp_tangential.get(t_id,
                            float("inf")), off)

    mismatch_ratio = float(
        np.median(list(opp_tangential.values()))) if opp_tangential else 0.0
    if min_gap_ratio < 0.05 and mismatch_ratio > 0.15:
        warnings.warn(
            f"Mismatched opposing meshes across a thin gap detected "
            f"(min gap/radius={min_gap_ratio:.3e}, median tangential "
            f"centroid offset/radius={mismatch_ratio:.2f}). "
            "Align opposing surface meshes or refine the mesh near the gap.",
            UserWarning, stacklevel=3,
        )
    return (
        [sorted(s) for s in adj_sets], nearly_singular_pairs, radii, min_gap_ratio,
        mismatch_ratio
    )


class TriangularSurfaceBIEOperator:
    """High-order scalar BIE operator on an unstructured triangular mesh."""

    def __init__(
        self,
        mesh: TriangularSurfaceMesh,
        spec: MultigridKernelSpec,
        *,
        alpha: complex | float = -0.5,
        beta: complex | float = 1.0,
        gamma: complex | float = 0.0,
        n_duffy_gl: int = 8,
        near_subdiv_gl: int = 6,
        near_distance_factor: float = 0.0,
        matvec_backend: MatvecBackendMode = "auto",
        fmm_tol: float = 1e-8,
        symmetrize: bool = False,
        use_compiled_c: bool = True,
        n_threads: int = 0,
    ) -> None:
        self.mesh, self.spec = mesh, spec
        self.alpha, self.beta, self.gamma = complex(alpha), complex(beta), complex(
            gamma)
        self.is_complex = bool(spec.is_complex or self.alpha.imag or self.beta.imag
            or self.gamma.imag)
        self.dtype = np.dtype(np.complex128 if self.is_complex else np.float64)
        self.n_nodes, self.n_triangles, self.n_q = (
            mesh.n_nodes, mesh.n_triangles, mesh.n_q
        )
        self.matvec_backend: MatvecBackendMode = matvec_backend
        self.fmm_tol = float(fmm_tol)
        self.symmetrize = bool(symmetrize and not self.is_complex)
        self.n_threads = int(n_threads)

        b_val: Any = self.beta if self.is_complex else float(self.beta.real)
        g_val: Any = self.gamma if self.is_complex else float(self.gamma.real)
        duffy_rules, l_hi, hi_xyz, hi_nrm, hi_wts = (
            _prepare_tri_duffy_and_upsampled(mesh, n_duffy_gl, near_subdiv_gl)
        )
        n_hi = int(l_hi.shape[0])

        def _eval_k(xt: np.ndarray, xs: np.ndarray, ns: np.ndarray) -> np.ndarray:
            out = np.zeros((xt.shape[0], xs.shape[0]), dtype=self.dtype)
            if abs(self.beta) > 0.0:
                out += b_val * eval_multigrid_dl_kernel(xt, xs, ns, spec)
            if abs(self.gamma) > 0.0:
                out += g_val * eval_multigrid_sl_kernel(xt, xs, spec)
            return out

        self.self_blocks: list[np.ndarray] = []
        for t_idx in range(self.n_triangles):
            xt_nodes = mesh.nodes[t_idx * self.n_q : (t_idx + 1) * self.n_q]
            blk = np.zeros((self.n_q, self.n_q), dtype=self.dtype)
            for a, (uv_d, w_d, l_d) in enumerate(duffy_rules):
                xs, ns, js = mesh.eval_curved_tri(t_idx, uv_d)
                blk[a,
                    :] = (_eval_k(xt_nodes[a : a + 1], xs, ns)[0] * (js * w_d)) @ l_d
            self.self_blocks.append(blk)

        (
            near_adj, nearly_singular_pairs, tri_radii,
            self.min_close_sheet_gap_ratio,
            self.close_sheet_mesh_mismatch_ratio,
        ) = (
            _detect_close_sheet_pairs_and_mismatch(
                mesh,
                [list(mesh.touching_neighbors[ti]) for ti in range(
                    self.n_triangles)], near_distance_factor
            )
        )
        self._near_adj = tuple(tuple(nb) for nb in near_adj)

        self.near_blocks: dict[tuple[int, int], np.ndarray] = {}
        lib_c = _get_mg_compiled_lib() if (use_compiled_c
            and spec.family in _SCALAR_TRI_FAM_CODE
            and self.n_triangles > 0) else None
        if lib_c is not None:
            pt_list = [
                ti for ti in range(self.n_triangles) for _ in self._near_adj[ti]]
            ps_list = [
                tj for ti in range(self.n_triangles) for tj in self._near_adj[ti]]
            n_np = len(pt_list)
            if n_np > 0:
                a_inv, aniso_pref = _aniso_inv_and_pref(
                    spec) if spec.family == "anisotropic_diffusion" else (None, 0.0)
                out_near = np.empty((n_np, self.n_q, self.n_q), dtype=self.dtype)
                lib_c.mg_eval_tri_near_pairs_f64(
                    int(_SCALAR_TRI_FAM_CODE[spec.family]), float(spec.param), b_val,
                    g_val,
                    n_np, int(self.n_q), n_hi,
                    _mg_arr_i64(np.asarray(pt_list, dtype=np.int64)),
                    _mg_arr_i64(np.asarray(ps_list, dtype=np.int64)),
                    _mg_arr_f64(mesh.nodes), _mg_arr_f64(hi_xyz),
                    _mg_arr_f64(hi_nrm),
                    _mg_arr_f64(hi_wts), _mg_arr_f64(l_hi),
                    _mg_arr_val(out_near, self.is_complex),
                    int(self.n_threads), a_inv=a_inv, aniso_pref=aniso_pref,
                )
                for p_i in range(n_np):
                    self.near_blocks[(pt_list[p_i], ps_list[p_i])] = out_near[p_i]
        else:
            for ti in range(self.n_triangles):
                xt = mesh.nodes[ti * self.n_q : (ti + 1) * self.n_q]
                for tj in self._near_adj[ti]:
                    self.near_blocks[(ti, tj)] = (_eval_k(xt, hi_xyz[tj],
                        hi_nrm[tj]) * hi_wts[tj][None, :]) @ l_hi

        if nearly_singular_pairs:
            tri_v_all = mesh.vertices[mesh.triangles]
            for ti, tj in sorted(nearly_singular_pairs):
                blk_ns = self.near_blocks[(ti, tj)].copy()
                r_j, (v_j0, v_j1, v_j2) = max(float(tri_radii[tj]),
                    1e-30), tri_v_all[tj]
                xt_tri = mesh.nodes[ti * self.n_q : (ti + 1) * self.n_q]
                for a in range(self.n_q):
                    u_st, v_st, d_a = _triangle_closest_point_uv(xt_tri[a], v_j0,
                        v_j1, v_j2)
                    if d_a >= 0.45 * r_j:
                        continue
                    tight = (d_a / r_j) < 0.05
                    uv_s, w_s = _triangle_near_singular_sinh_nodes(
                        u_st, v_st, d_a, v_j0, v_j1, v_j2, n_r=12 if tight else 9,
                        n_t=12 if tight else 8
                    )
                    xs, ns, js = mesh.eval_curved_tri(tj, uv_s)
                    blk_ns[a,
                        :] = (_eval_k(xt_tri[a : a + 1], xs,
                        ns)[0] * (js * w_s)) @ _triangle_lagrange_eval(mesh.ref_uv,
                        uv_s)
                self.near_blocks[(ti, tj)] = blk_ns

        if self.symmetrize:
            _symmetrize_tri_operator_blocks(self.self_blocks, self.near_blocks,
                mesh.quad_weights, self.n_q)

        self.element_offsets = np.arange(self.n_triangles + 1,
            dtype=np.int64) * self.n_q
        self._dense_mat: np.ndarray | None = None
        self._delta_near_bsr: sps.bsr_matrix | None = None
        self._fmm: AdaptiveNativeFMM | None = None
        self._x_c = np.ascontiguousarray(mesh.nodes[:, 0], dtype=np.float64)
        self._y_c = np.ascontiguousarray(mesh.nodes[:, 1], dtype=np.float64)
        self._z_c = np.ascontiguousarray(mesh.nodes[:, 2], dtype=np.float64)
        self._nx_c = np.ascontiguousarray(mesh.normals[:, 0], dtype=np.float64)
        self._ny_c = np.ascontiguousarray(mesh.normals[:, 1], dtype=np.float64)
        self._nz_c = np.ascontiguousarray(mesh.normals[:, 2], dtype=np.float64)

        n_p_fd = self.n_triangles
        if n_p_fd > 256:
            n_p_fd = next((n_p_fd // d for d in range(max(2, n_p_fd // 256),
                n_p_fd + 1) if n_p_fd % d == 0 and (n_p_fd // d) <= 256), 1)
        self._fd_n_p, self._fd_n_b = int(n_p_fd), int(self.n_nodes // n_p_fd)
        self._fd_far_src = _mg_rows_view(
            np.tile(np.arange(self._fd_n_p, dtype=np.int32), self._fd_n_p),
            offsets=np.arange(self._fd_n_p + 1, dtype=np.int32) * self._fd_n_p,
        )

        if matvec_backend == "fmm" and not self.is_complex and spec.family in (
            "laplace", "yukawa"):
            self._delta_near_bsr = self._build_delta_near_bsr()
            self._fmm = AdaptiveNativeFMM(
                mesh.nodes,
                kernel="laplace" if spec.family == "laplace" else "yukawa",
                tol=self.fmm_tol, kappa=float(spec.param), normalization="green",
                layout="Nxd",
            )
        elif matvec_backend == "dense" or (matvec_backend == "auto"
            and self.n_nodes <= 4096):
            self._dense_mat = self._assemble_dense_matrix()
        else:
            self._delta_near_bsr = self._build_delta_near_bsr()

    def _smooth_block(self, ti: int, tj: int) -> np.ndarray:
        """Evaluate smooth Nystrom ``(beta D + gamma S) W`` for ``(ti, tj)``."""
        nq = self.n_q
        si, sj = slice(ti * nq, (ti + 1) * nq), slice(tj * nq, (tj + 1) * nq)
        xt, xs = self.mesh.nodes[si], self.mesh.nodes[sj]
        k_sm = np.zeros((nq, nq), dtype=self.dtype)
        if abs(self.beta) > 0.0:
            k_sm += (self.beta if self.is_complex
                else float(self.beta.real)) * eval_multigrid_dl_kernel(xt, xs,
                self.mesh.normals[sj], self.spec)
        if abs(self.gamma) > 0.0:
            k_sm += (self.gamma if self.is_complex
                else float(self.gamma.real)) * eval_multigrid_sl_kernel(xt, xs,
                self.spec)
        return k_sm * self.mesh.quad_weights[sj][None, :]

    def _build_delta_near_bsr(self) -> sps.bsr_matrix:
        """Pack exact ``(singular_near - smooth_near)`` blocks into BSR."""
        tgts, srcs, blks = [], [], []
        for ti in range(self.n_triangles):
            tgts.append(ti)
            srcs.append(ti)
            blks.append(self.self_blocks[ti] - self._smooth_block(ti, ti))
            for tj in self._near_adj[ti]:
                tgts.append(ti)
                srcs.append(tj)
                blks.append(self.near_blocks[(ti, tj)] - self._smooth_block(ti, tj))
        return _build_bsr_from_box_pairs(
            np.asarray(blks, dtype=self.dtype), np.asarray(tgts, dtype=np.int64),
            np.asarray(srcs, dtype=np.int64), self.n_triangles, self.n_triangles,
            self.n_q, self.n_q,
        )

    def _assemble_dense_matrix(self) -> np.ndarray:
        """Assemble exact dense operator matrix for fast matvecs at moderate N."""
        mat = np.zeros((self.n_nodes, self.n_nodes), dtype=self.dtype)
        if abs(self.beta) > 0.0:
            mat += (self.beta if self.is_complex
                else float(self.beta.real)) * eval_multigrid_dl_kernel(
                    self.mesh.nodes, self.mesh.nodes, self.mesh.normals,
                    self.spec) * self.mesh.quad_weights[None, :]
        if abs(self.gamma) > 0.0:
            mat += (self.gamma if self.is_complex
                else float(self.gamma.real)) * eval_multigrid_sl_kernel(
                    self.mesh.nodes, self.mesh.nodes,
                    self.spec) * self.mesh.quad_weights[None, :]
        for ti in range(self.n_triangles):
            si = slice(ti * self.n_q, (ti + 1) * self.n_q)
            mat[si, si] = self.self_blocks[ti]
            for tj in self._near_adj[ti]:
                mat[si,
                    slice(tj * self.n_q,
                    (tj + 1) * self.n_q)] = self.near_blocks[(ti, tj)]
        np.fill_diagonal(mat,
            mat.diagonal()
            + (self.alpha if self.is_complex else float(self.alpha.real)))
        return mat

    def matvec(self, x: np.ndarray, *, n_threads: int = 0) -> np.ndarray:
        """Apply ``(alpha I + beta D + gamma S) x`` on the triangular mesh."""
        arr = np.asarray(x).reshape(self.n_nodes)
        if np.iscomplexobj(arr) and not self.is_complex:
            return self.matvec(np.real(arr),
                n_threads=n_threads) + 1j * self.matvec(np.imag(arr),
                n_threads=n_threads)
        vec = arr.astype(self.dtype, copy=False)
        if self._dense_mat is not None:
            return self._dense_mat @ vec

        a_val: Any = self.alpha if self.is_complex else float(self.alpha.real)
        b_val: Any = self.beta if self.is_complex else float(self.beta.real)
        g_val: Any = self.gamma if self.is_complex else float(self.gamma.real)
        sw = vec * self.mesh.quad_weights

        if self._fmm is not None:
            sw_f64 = np.ascontiguousarray(sw, dtype=np.float64)
            chg = np.ascontiguousarray(float(self.gamma.real)
                * sw_f64) if abs(self.gamma) > 0.0 else None
            dip = np.ascontiguousarray((float(self.beta.real) * sw_f64[:,
                None] * self.mesh.normals).T) if abs(self.beta) > 0.0 else None
            assert self._delta_near_bsr is not None
            return a_val * vec + self._fmm.evaluate(charges=chg, dipoles=dip,
                pg=1).pot + (self._delta_near_bsr @ vec)

        can_fd = self.spec.family in _FAST_FAMILY_TO_CODE
        n_p, n_b = self._fd_n_p, self._fd_n_b
        geom = {
            "far_src": self._fd_far_src, "px": self._x_c.reshape(n_p, n_b),
            "py": self._y_c.reshape(n_p, n_b), "pz": self._z_c.reshape(n_p, n_b),
            "nx": self._nx_c.reshape(n_p, n_b), "ny": self._ny_c.reshape(n_p, n_b),
            "nz": self._nz_c.reshape(n_p, n_b), "param": float(self.spec.param),
        }
        if can_fd and not self.is_complex:
            out_2d = np.empty((n_p, n_b), dtype=np.float64)
            _set_mg_omp_threads(int(n_threads))
            _surface_bie_loopty_kernel(
                "far_direct_apply_real", "<f8",
                parallel=(int(n_threads) != 1 and n_p >= 16),
                is_yukawa=(self.spec.family == "yukawa"),
            )(sw=np.ascontiguousarray(sw, dtype=np.float64).reshape(n_p, n_b),
            beta_dl=float(self.beta.real), gamma_sl=float(self.gamma.real),
            out=out_2d, **geom)
            out = a_val * vec + out_2d.ravel()
        elif can_fd and self.spec.family == "helmholtz":
            out_re, out_im = np.empty((n_p, n_b)), np.empty((n_p, n_b))
            _set_mg_omp_threads(int(n_threads))
            _surface_bie_loopty_kernel("far_direct_apply_helmholtz", "<f8",
                parallel=(int(n_threads) != 1 and n_p >= 16))(
                sw_re=np.ascontiguousarray(sw.real, dtype=np.float64).reshape(n_p,
                n_b),
                sw_im=np.ascontiguousarray(sw.imag, dtype=np.float64).reshape(n_p,
                n_b),
                beta_re=float(self.beta.real), beta_im=float(self.beta.imag),
                gamma_re=float(self.gamma.real), gamma_im=float(self.gamma.imag),
                out_re=out_re, out_im=out_im, **geom,
            )
            out = a_val * vec + (out_re.ravel() + 1j * out_im.ravel())
        else:
            out = a_val * vec
            for i0 in range(0, self.n_nodes, 512):
                xt = self.mesh.nodes[i0 : i0 + 512]
                if abs(self.beta) > 0.0:
                    out[i0 : i0 + 512] += b_val * (eval_multigrid_dl_kernel(xt,
                        self.mesh.nodes, self.mesh.normals, self.spec) @ sw)
                if abs(self.gamma) > 0.0:
                    out[i0 : i0 + 512] += g_val * (eval_multigrid_sl_kernel(xt,
                        self.mesh.nodes, self.spec) @ sw)
        assert self._delta_near_bsr is not None
        return out + self._delta_near_bsr @ vec

    def build_multigrid(
        self,
        config: OctreeMultigridConfig | None = None,
        *,
        use_mesh_connectivity: bool = True,
        surface_component_ids: np.ndarray | None = None,
    ) -> OctreeBIEMultigrid:
        """Build the mesh-generic :class:`OctreeBIEMultigrid` preconditioner."""
        return OctreeBIEMultigrid.from_element_operator(
            nodes=self.mesh.nodes, normals=self.mesh.normals,
            weights=self.mesh.quad_weights,
            spec=self.spec, alpha=self.alpha, beta=self.beta, gamma=self.gamma,
            element_offsets=self.element_offsets, self_blocks=self.self_blocks,
            near_blocks=self.near_blocks,
            config=config, fine_matvec=self.matvec,
            delta_near_bsr=self._delta_near_bsr,
            element_neighbors=self.mesh.touching_neighbors if use_mesh_connectivity
            else None,
            surface_component_ids=surface_component_ids,
        )


class AnisotropicPatchBIEOperator:
    """High-order 2nd-kind conormal DLP BIE operator for 3D anisotropic diffusion."""

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        *,
        aniso_pde: NonClassicalPDESpec | None = None,
        alpha: float = -0.5,
        beta: float = 1.0,
        n_polar_r: int = 12,
        n_polar_theta: int = 12,
        q_near_upsample: int | None = None,
    ) -> None:
        self.surface = surface
        self.aniso_pde = make_anisotropic_diffusion_pde(
            ) if aniso_pde is None else aniso_pde
        self.spec = MultigridKernelSpec(family="anisotropic_diffusion", dim=3,
            param=0.0, aniso_pde=self.aniso_pde)
        self.alpha, self.beta, self.is_complex = float(alpha), float(beta), False
        self.n_nodes, self.n_panels, self.n_b = (
            surface.n_nodes, surface.n_panels, surface.n_b
        )
        q = surface.quad_order
        q_up = max(q + 4, 10) if q_near_upsample is None else int(q_near_upsample)
        p_grid = surface.panel_nodes.reshape(self.n_panels, q, q, 3)

        gu, gv = np.meshgrid(surface.gl_x, surface.gl_x, indexing="ij")
        u_nodes, v_nodes = gu.ravel(), gv.ravel()
        self.self_blocks = [np.zeros((self.n_b,
            self.n_b)) for _ in range(self.n_panels)]
        for a in range(self.n_b):
            u_q, v_q, w_q = build_polar_sinh_rule(float(u_nodes[a]),
                float(v_nodes[a]), 0.0, n_rad=n_polar_r, n_ang=n_polar_theta)
            lu, du = lagrange_1d_val_deriv(surface.gl_x, u_q)
            lv, dv = lagrange_1d_val_deriv(surface.gl_x, v_q)
            coords_q, nrms_q, jac_q = eval_intrinsic_patch_chart_batched(p_grid, lu,
                du, lv, dv)
            l_2d = (lu[:, :, None] * lv[:, None, :]).reshape(u_q.size, self.n_b)
            for p_idx in range(self.n_panels):
                k_row = eval_multigrid_dl_kernel(surface.panel_nodes[p_idx,
                    a : a + 1, :], coords_q[p_idx], nrms_q[p_idx], self.spec)[0]
                self.self_blocks[p_idx][a,
                    :] = self.beta * ((k_row * (jac_q[p_idx] * w_q)) @ l_2d)

        xu, wu = leggauss(q_up)
        gu_u, gv_u = np.meshgrid(xu, xu, indexing="ij")
        lu_h, du_h = lagrange_1d_val_deriv(surface.gl_x, gu_u.ravel())
        lv_h, dv_h = lagrange_1d_val_deriv(surface.gl_x, gv_u.ravel())
        coords_h, nrms_h, jac_h = eval_intrinsic_patch_chart_batched(p_grid, lu_h,
            du_h, lv_h, dv_h)
        l2_hi = (lu_h[:, :, None] * lv_h[:, None, :]).reshape(gu_u.size, self.n_b)
        wts_h = jac_h * (wu[:, None] * wu[None, :]).ravel()[None, :]

        self.near_blocks = {
            (pi, pj): self.beta * ((eval_multigrid_dl_kernel(surface.panel_nodes[pi],
            coords_h[pj], nrms_h[pj], self.spec) * wts_h[pj][None, :]) @ l2_hi)
            for pi in range(self.n_panels)
            for pj in surface.touching_neighbors[pi]
        }
        self.element_offsets = np.arange(self.n_panels + 1,
            dtype=np.int64) * self.n_b
        self._dense_mat: np.ndarray | None = None
        if self.n_nodes <= 4096:
            mat = self.beta * eval_multigrid_dl_kernel(surface.nodes, surface.nodes,
                surface.normals, self.spec) * surface.quad_weights[None, :]
            for pi in range(self.n_panels):
                si = slice(pi * self.n_b, (pi + 1) * self.n_b)
                mat[si, si] = self.self_blocks[pi]
                for pj in surface.touching_neighbors[pi]:
                    mat[si,
                        slice(pj * self.n_b,
                        (pj + 1) * self.n_b)] = self.near_blocks[(pi, pj)]
            np.fill_diagonal(mat, mat.diagonal() + self.alpha)
            self._dense_mat = mat

    def matvec(self, x: np.ndarray) -> np.ndarray:
        """Apply ``(alpha I + beta K_A^DL) x``."""
        arr = np.asarray(x).reshape(self.n_nodes)
        if np.iscomplexobj(arr):
            return self.matvec(np.real(arr)) + 1j * self.matvec(np.imag(arr))
        vec = arr.astype(np.float64, copy=False)
        if self._dense_mat is not None:
            return self._dense_mat @ vec
        out, sw = self.alpha * vec, vec * self.surface.quad_weights
        for i0 in range(0, self.n_nodes, 512):
            out[i0 : i0
                + 512] += self.beta * (
                    eval_multigrid_dl_kernel(self.surface.nodes[i0 : i0 + 512],
                    self.surface.nodes, self.surface.normals, self.spec) @ sw)
        nb = self.n_b
        for pi in range(self.n_panels):
            si = slice(pi * nb, (pi + 1) * nb)
            xt = self.surface.nodes[si]
            out[si] += self.self_blocks[pi] @ vec[
                si] - self.beta * eval_multigrid_dl_kernel(xt, xt,
                self.surface.normals[si], self.spec) @ sw[si]
            for pj in self.surface.touching_neighbors[pi]:
                sj = slice(pj * nb, (pj + 1) * nb)
                out[si] += self.near_blocks[(pi,
                    pj)] @ vec[sj] - self.beta * eval_multigrid_dl_kernel(xt,
                    self.surface.nodes[sj], self.surface.normals[sj],
                    self.spec) @ sw[sj]
        return out

    def build_multigrid(self,
        config: OctreeMultigridConfig | None = None) -> OctreeBIEMultigrid:
        """Build the mesh-generic :class:`OctreeBIEMultigrid` preconditioner."""
        return OctreeBIEMultigrid.from_element_operator(
            nodes=self.surface.nodes, normals=self.surface.normals,
            weights=self.surface.quad_weights,
            spec=self.spec, alpha=self.alpha, beta=self.beta, gamma=0.0,
            element_offsets=self.element_offsets, self_blocks=self.self_blocks,
            near_blocks=self.near_blocks,
            config=config, fine_matvec=self.matvec,
            element_neighbors=self.surface.touching_neighbors,
        )
