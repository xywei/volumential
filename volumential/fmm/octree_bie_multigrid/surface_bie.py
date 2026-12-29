# SPDX-License-Identifier: MIT
"""Scalar triangular and anisotropic patch surface BIE operators."""

from __future__ import annotations

import warnings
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
)


def _detect_close_sheet_pairs_and_mismatch(
    mesh: TriangularSurfaceMesh,
    near_adj: list[list[int]],
    near_distance_factor: float,
) -> tuple[list[list[int]], set[tuple[int, int]], np.ndarray, float, float]:
    """Detect close non-touching triangle pairs and opposing-mesh alignment.

    Returns ``(updated_near_adj, nearly_singular_pairs, tri_radii,
    min_gap_ratio, mismatch_ratio)``. Automatically includes very close
    non-touching opposite-sheet pairs (``d_min < 0.45 * r_j``) even when
    ``near_distance_factor == 0`` so thin-gap near quadrature stays accurate,
    and emits a :class:`UserWarning` when opposing thin-gap meshes are
    tangentially misaligned.
    """
    n_tri = mesh.n_triangles
    tri_v = mesh.vertices[mesh.triangles]
    centroids = np.mean(tri_v, axis=1)
    radii = np.max(
        np.linalg.norm(tri_v - centroids[:, None, :], axis=2), axis=1
    )
    if n_tri <= 1:
        return near_adj, set(), radii, float("inf"), 0.0

    # Outward unit triangle normals for opposing-sheet alignment check
    e1 = tri_v[:, 1] - tri_v[:, 0]
    e2 = tri_v[:, 2] - tri_v[:, 0]
    nrm_raw = np.cross(e1, e2)
    tri_nrm = nrm_raw / np.maximum(
        np.linalg.norm(nrm_raw, axis=1, keepdims=True), 1e-30
    )

    adj_sets = [set(nb) for nb in near_adj]
    touch_sets = [set(nb) for nb in mesh.touching_neighbors]
    search_fac = max(float(near_distance_factor), 1.35)
    max_r = float(np.max(radii))
    kd = KDTree(centroids)
    cand_pairs = kd.query_pairs(r=search_fac * 2.0 * max_r, output_type="ndarray")

    nearly_singular_pairs: set[tuple[int, int]] = set()
    min_gap_ratio = float("inf")
    opp_tangential: dict[int, float] = {}
    n_q = int(mesh.ref_uv.shape[0])

    if cand_pairs.size > 0:
        ci = cand_pairs[:, 0]
        cj = cand_pairs[:, 1]
        c_dists = np.linalg.norm(centroids[ci] - centroids[cj], axis=1)
        r_sum = radii[ci] + radii[cj]
        keep = c_dists < search_fac * r_sum
        for ti_k, tj_k, cd_k in zip(
            ci[keep], cj[keep], c_dists[keep], strict=True
        ):
            ti_i, tj_i = int(ti_k), int(tj_k)
            if tj_i in touch_sets[ti_i]:
                continue
            r_i = max(float(radii[ti_i]), 1e-30)
            r_j = max(float(radii[tj_i]), 1e-30)
            if near_distance_factor > 0.0 and cd_k < float(
                near_distance_factor
            ) * (r_i + r_j):
                adj_sets[ti_i].add(tj_i)
                adj_sets[tj_i].add(ti_i)

            # Fast lower bound on point-to-triangle distance before exact check
            if cd_k > 1.35 * (r_i + r_j):
                continue
            v_j0, v_j1, v_j2 = tri_v[tj_i, 0], tri_v[tj_i, 1], tri_v[tj_i, 2]
            v_i0, v_i1, v_i2 = tri_v[ti_i, 0], tri_v[ti_i, 1], tri_v[ti_i, 2]
            _, _, d_ci_j = _triangle_closest_point_uv(
                centroids[ti_i], v_j0, v_j1, v_j2
            )
            _, _, d_cj_i = _triangle_closest_point_uv(
                centroids[tj_i], v_i0, v_i1, v_i2
            )
            # Also check actual quadrature nodes when centroids are within r_sum
            d_min_ij = d_ci_j
            if d_ci_j < 1.1 * r_j:
                nodes_i = mesh.nodes[ti_i * n_q : (ti_i + 1) * n_q]
                for a_n in range(n_q):
                    _, _, da = _triangle_closest_point_uv(
                        nodes_i[a_n], v_j0, v_j1, v_j2
                    )
                    d_min_ij = min(d_min_ij, da)
            d_min_ji = d_cj_i
            if d_cj_i < 1.1 * r_i:
                nodes_j = mesh.nodes[tj_i * n_q : (tj_i + 1) * n_q]
                for a_n in range(n_q):
                    _, _, da = _triangle_closest_point_uv(
                        nodes_j[a_n], v_i0, v_i1, v_i2
                    )
                    d_min_ji = min(d_min_ji, da)

            if d_min_ij < 0.45 * r_j:
                adj_sets[ti_i].add(tj_i)
                nearly_singular_pairs.add((ti_i, tj_i))
            if d_min_ji < 0.45 * r_i:
                adj_sets[tj_i].add(ti_i)
                nearly_singular_pairs.add((tj_i, ti_i))

            # Thin-gap opposing-sheet mesh alignment diagnostic
            if float(np.dot(tri_nrm[ti_i], tri_nrm[tj_i])) < -0.5:
                r_loc = min(r_i, r_j)
                d_gap = min(d_ci_j, d_cj_i)
                if d_gap < 0.1 * r_loc:
                    min_gap_ratio = min(min_gap_ratio, d_gap / r_loc)
                    dc = centroids[ti_i] - centroids[tj_i]
                    dc_par_j = dc - float(np.dot(dc, tri_nrm[tj_i])) * tri_nrm[tj_i]
                    dc_par_i = dc - float(np.dot(dc, tri_nrm[ti_i])) * tri_nrm[ti_i]
                    off_i = float(np.linalg.norm(dc_par_j)) / r_i
                    off_j = float(np.linalg.norm(dc_par_i)) / r_j
                    if ti_i not in opp_tangential or off_i < opp_tangential[ti_i]:
                        opp_tangential[ti_i] = off_i
                    if tj_i not in opp_tangential or off_j < opp_tangential[tj_i]:
                        opp_tangential[tj_i] = off_j

    mismatch_ratio = (
        float(np.median(list(opp_tangential.values())))
        if opp_tangential
        else 0.0
    )
    if min_gap_ratio < 0.05 and mismatch_ratio > 0.15:
        warnings.warn(
            "Mismatched opposing meshes across a thin gap detected "
            f"(min gap/radius={min_gap_ratio:.3e}, median tangential "
            f"centroid offset/radius={mismatch_ratio:.2f}). Misaligned "
            "opposing panels across thin gaps can make the discrete BIE "
            "nearly singular and slow iterative convergence; align opposing "
            "surface meshes or refine the mesh near the gap.",
            UserWarning,
            stacklevel=3,
        )
    return (
        [sorted(s) for s in adj_sets],
        nearly_singular_pairs,
        radii,
        min_gap_ratio,
        mismatch_ratio,
    )


class TriangularSurfaceBIEOperator:
    """High-order BIE operator on an unstructured triangular mesh.

    Assembles exact 3-subtriangle Duffy singular self-triangle blocks and
    upsampled touching-triangle blocks, and evaluates smooth far interactions
    across Laplace, Yukawa, Helmholtz CFIE, and 3D rotated anisotropic
    diffusion using dense, compiled direct, or true :math:`O(N)` adaptive
    native FMM (:class:`~volumential.fmm.adaptive_native_fmm.AdaptiveNativeFMM`)
    matvecs.
    """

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
        self.mesh = mesh
        self.spec = spec
        self.alpha = complex(alpha)
        self.beta = complex(beta)
        self.gamma = complex(gamma)
        self.is_complex = bool(
            spec.is_complex
            or self.alpha.imag != 0.0
            or self.beta.imag != 0.0
            or self.gamma.imag != 0.0
        )
        self.dtype = np.dtype(np.complex128 if self.is_complex else np.float64)
        self.n_nodes = mesh.n_nodes
        self.n_triangles = mesh.n_triangles
        self.n_q = mesh.n_q
        self.matvec_backend: MatvecBackendMode = matvec_backend
        self.fmm_tol = float(fmm_tol)
        self.symmetrize = bool(symmetrize and not self.is_complex)
        self.n_threads = int(n_threads)

        b_val: Any = self.beta if self.is_complex else float(self.beta.real)
        g_val: Any = self.gamma if self.is_complex else float(self.gamma.real)

        # Precompute 3-subtriangle Duffy rules and Lagrange eval per local node
        duffy_rules: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for a in range(self.n_q):
            u0, v0 = float(mesh.ref_uv[a, 0]), float(mesh.ref_uv[a, 1])
            uv_d, w_d = _triangle_duffy_self_nodes(u0, v0, n_duffy_gl)
            l_d = _triangle_lagrange_eval(mesh.ref_uv, uv_d)
            duffy_rules.append((uv_d, w_d, l_d))

        # Upsampled Duffy rule on the reference triangle for touching neighbors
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

        # Pre-evaluate upsampled source geometry on each triangle
        hi_xyz = np.empty((self.n_triangles, n_hi, 3), dtype=np.float64)
        hi_nrm = np.empty((self.n_triangles, n_hi, 3), dtype=np.float64)
        hi_wts = np.empty((self.n_triangles, n_hi), dtype=np.float64)
        for t_idx in range(self.n_triangles):
            xh, nh, jh = mesh.eval_curved_tri(t_idx, uv_hi)
            hi_xyz[t_idx] = xh
            hi_nrm[t_idx] = nh
            hi_wts[t_idx] = jh * w_hi

        # Assemble exact self-triangle singular blocks
        self.self_blocks: list[np.ndarray] = []
        for t_idx in range(self.n_triangles):
            sl = slice(t_idx * self.n_q, (t_idx + 1) * self.n_q)
            xt_nodes = mesh.nodes[sl]
            blk = np.zeros((self.n_q, self.n_q), dtype=self.dtype)
            for a in range(self.n_q):
                uv_d, w_d, l_d = duffy_rules[a]
                xs, ns, js = mesh.eval_curved_tri(t_idx, uv_d)
                ws = js * w_d
                xt_a = xt_nodes[a : a + 1]
                row_k = np.zeros(xs.shape[0], dtype=self.dtype)
                if abs(self.beta) > 0.0:
                    row_k += b_val * eval_multigrid_dl_kernel(xt_a, xs, ns, spec)[0]
                if abs(self.gamma) > 0.0:
                    row_k += g_val * eval_multigrid_sl_kernel(xt_a, xs, spec)[0]
                blk[a, :] = (row_k * ws) @ l_d
            self.self_blocks.append(blk)

        # Build near-triangle adjacency: touching neighbors + automatic
        # close-sheet non-touching opposite-wall pairs + alignment diagnostic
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

        # Assemble upsampled near-triangle blocks (C99+OpenMP fast path)
        self.near_blocks: dict[tuple[int, int], np.ndarray] = {}
        c_fam_tri = {"laplace": 0, "yukawa": 1}
        lib_c = (
            _get_mg_compiled_lib()
            if (
                use_compiled_c
                and not self.is_complex
                and spec.family in c_fam_tri
                and self.n_triangles > 0
            )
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
                out_near = np.empty((n_np, self.n_q, self.n_q), dtype=np.float64)
                lib_c.mg_eval_tri_near_pairs_f64(
                    int(c_fam_tri[spec.family]),
                    float(spec.param),
                    float(self.beta.real),
                    float(self.gamma.real),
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
                    self.near_blocks[(pt_list[p_i], ps_list[p_i])] = out_near[p_i]
        else:
            for ti in range(self.n_triangles):
                sl_t = slice(ti * self.n_q, (ti + 1) * self.n_q)
                xt = mesh.nodes[sl_t]
                for tj in self._near_adj[ti]:
                    xh, nh, wh = hi_xyz[tj], hi_nrm[tj], hi_wts[tj]
                    k_tot = np.zeros((self.n_q, xh.shape[0]), dtype=self.dtype)
                    if abs(self.beta) > 0.0:
                        k_tot += b_val * eval_multigrid_dl_kernel(xt, xh, nh, spec)
                    if abs(self.gamma) > 0.0:
                        k_tot += g_val * eval_multigrid_sl_kernel(xt, xh, spec)
                    self.near_blocks[(ti, tj)] = (k_tot * wh[None, :]) @ l_hi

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
                    row_k = np.zeros(xs.shape[0], dtype=self.dtype)
                    if abs(self.beta) > 0.0:
                        row_k += (
                            b_val * eval_multigrid_dl_kernel(xt_a, xs, ns, spec)[0]
                        )
                    if abs(self.gamma) > 0.0:
                        row_k += g_val * eval_multigrid_sl_kernel(xt_a, xs, spec)[0]
                    blk_ns[a, :] = (row_k * ws) @ l_s
                self.near_blocks[(ti, tj)] = blk_ns

        # Optional W^{1/2}-similarity symmetrization of self and touching blocks
        if self.symmetrize:
            sw = np.sqrt(np.maximum(mesh.quad_weights, 1e-30))
            isw = 1.0 / sw
            for ti in range(self.n_triangles):
                sl_i = slice(ti * self.n_q, (ti + 1) * self.n_q)
                b_s = (sw[sl_i, None] * self.self_blocks[ti]) * isw[None, sl_i]
                b_s = 0.5 * (b_s + b_s.T)
                self.self_blocks[ti] = (isw[sl_i, None] * b_s) * sw[None, sl_i]
            visited_p: set[tuple[int, int]] = set()
            for (ti, tj), blk_ij in list(self.near_blocks.items()):
                if (ti, tj) in visited_p or (tj, ti) not in self.near_blocks:
                    continue
                sl_i = slice(ti * self.n_q, (ti + 1) * self.n_q)
                sl_j = slice(tj * self.n_q, (tj + 1) * self.n_q)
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
        self._dense_mat: np.ndarray | None = None
        self._delta_near_bsr: sps.bsr_matrix | None = None
        self._fmm: AdaptiveNativeFMM | None = None
        self._x_c = np.ascontiguousarray(mesh.nodes[:, 0], dtype=np.float64)
        self._y_c = np.ascontiguousarray(mesh.nodes[:, 1], dtype=np.float64)
        self._z_c = np.ascontiguousarray(mesh.nodes[:, 2], dtype=np.float64)
        self._nx_c = np.ascontiguousarray(mesh.normals[:, 0], dtype=np.float64)
        self._ny_c = np.ascontiguousarray(mesh.normals[:, 1], dtype=np.float64)
        self._nz_c = np.ascontiguousarray(mesh.normals[:, 2], dtype=np.float64)
        # Pack nodes into (n_p, n_b) panels for Loopty far-direct kernels
        n_p_fd = self.n_triangles
        if n_p_fd > 256:
            for d_cand in range(max(2, n_p_fd // 256), n_p_fd + 1):
                if n_p_fd % d_cand == 0 and (n_p_fd // d_cand) <= 256:
                    n_p_fd = n_p_fd // d_cand
                    break
            else:
                n_p_fd = 1
        self._fd_n_p = int(n_p_fd)
        self._fd_n_b = int(self.n_nodes // n_p_fd)
        self._fd_far_src = _mg_rows_view(
            np.tile(np.arange(self._fd_n_p, dtype=np.int32), self._fd_n_p),
            offsets=np.arange(self._fd_n_p + 1, dtype=np.int32) * self._fd_n_p,
        )

        use_fmm = (
            matvec_backend == "fmm"
            and not self.is_complex
            and spec.family in ("laplace", "yukawa")
        )
        if use_fmm:
            self._delta_near_bsr = self._build_delta_near_bsr()
            fmm_kern: Literal["laplace", "yukawa"] = (
                "laplace" if spec.family == "laplace" else "yukawa"
            )
            self._fmm = AdaptiveNativeFMM(
                mesh.nodes,
                kernel=fmm_kern,
                tol=self.fmm_tol,
                kappa=float(spec.param),
                normalization="green",
                layout="Nxd",
            )
        elif matvec_backend == "dense" or (
            matvec_backend == "auto" and self.n_nodes <= 4096
        ):
            self._dense_mat = self._assemble_dense_matrix()
        else:
            self._delta_near_bsr = self._build_delta_near_bsr()

    def _build_delta_near_bsr(self) -> sps.bsr_matrix:
        """Pack exact ``(singular_near - smooth_near)`` blocks into BSR."""
        b_val: Any = self.beta if self.is_complex else float(self.beta.real)
        g_val: Any = self.gamma if self.is_complex else float(self.gamma.real)
        nq = self.n_q
        tgts: list[int] = []
        srcs: list[int] = []
        blks: list[np.ndarray] = []
        for ti in range(self.n_triangles):
            sl_i = slice(ti * nq, (ti + 1) * nq)
            xt = self.mesh.nodes[sl_i]
            # Self correction
            k_sm = np.zeros((nq, nq), dtype=self.dtype)
            if abs(self.beta) > 0.0:
                k_sm += b_val * eval_multigrid_dl_kernel(
                    xt, xt, self.mesh.normals[sl_i], self.spec
                )
            if abs(self.gamma) > 0.0:
                k_sm += g_val * eval_multigrid_sl_kernel(xt, xt, self.spec)
            tgts.append(ti)
            srcs.append(ti)
            blks.append(
                self.self_blocks[ti] - k_sm * self.mesh.quad_weights[sl_i][None, :]
            )
            for tj in self._near_adj[ti]:
                sl_j = slice(tj * nq, (tj + 1) * nq)
                xs = self.mesh.nodes[sl_j]
                ns = self.mesh.normals[sl_j]
                k_sm = np.zeros((nq, nq), dtype=self.dtype)
                if abs(self.beta) > 0.0:
                    k_sm += b_val * eval_multigrid_dl_kernel(xt, xs, ns, self.spec)
                if abs(self.gamma) > 0.0:
                    k_sm += g_val * eval_multigrid_sl_kernel(xt, xs, self.spec)
                tgts.append(ti)
                srcs.append(tj)
                blks.append(
                    self.near_blocks[(ti, tj)]
                    - k_sm * self.mesh.quad_weights[sl_j][None, :]
                )
        return _build_bsr_from_box_pairs(
            np.asarray(blks, dtype=self.dtype),
            np.asarray(tgts, dtype=np.int64),
            np.asarray(srcs, dtype=np.int64),
            self.n_triangles,
            self.n_triangles,
            nq,
            nq,
        )

    def _assemble_dense_matrix(self) -> np.ndarray:
        """Assemble exact dense operator matrix for fast matvecs at moderate N."""
        b_val: Any = self.beta if self.is_complex else float(self.beta.real)
        g_val: Any = self.gamma if self.is_complex else float(self.gamma.real)
        a_val: Any = self.alpha if self.is_complex else float(self.alpha.real)
        mat = np.zeros((self.n_nodes, self.n_nodes), dtype=self.dtype)
        if abs(self.beta) > 0.0:
            mat += b_val * (
                eval_multigrid_dl_kernel(
                    self.mesh.nodes, self.mesh.nodes, self.mesh.normals, self.spec
                )
                * self.mesh.quad_weights[None, :]
            )
        if abs(self.gamma) > 0.0:
            mat += g_val * (
                eval_multigrid_sl_kernel(self.mesh.nodes, self.mesh.nodes, self.spec)
                * self.mesh.quad_weights[None, :]
            )
        nq = self.n_q
        for ti in range(self.n_triangles):
            sl_i = slice(ti * nq, (ti + 1) * nq)
            mat[sl_i, sl_i] = self.self_blocks[ti]
            for tj in self._near_adj[ti]:
                sl_j = slice(tj * nq, (tj + 1) * nq)
                mat[sl_i, sl_j] = self.near_blocks[(ti, tj)]
        idx = np.arange(self.n_nodes)
        mat[idx, idx] += a_val
        return mat

    def matvec(self, x: np.ndarray, *, n_threads: int = 0) -> np.ndarray:
        """Apply ``(alpha I + beta D + gamma S) x`` on the triangular mesh."""
        arr = np.asarray(x).reshape(self.n_nodes)
        if np.iscomplexobj(arr) and not self.is_complex:
            return self.matvec(np.real(arr), n_threads=n_threads) + 1j * self.matvec(
                np.imag(arr), n_threads=n_threads
            )
        vec = arr.astype(self.dtype, copy=False)
        if self._dense_mat is not None:
            return self._dense_mat @ vec

        a_val: Any = self.alpha if self.is_complex else float(self.alpha.real)
        b_val: Any = self.beta if self.is_complex else float(self.beta.real)
        g_val: Any = self.gamma if self.is_complex else float(self.gamma.real)
        sw = vec * self.mesh.quad_weights

        if self._fmm is not None:
            sw_f64 = np.ascontiguousarray(sw, dtype=np.float64)
            chg = (
                np.ascontiguousarray(
                    float(self.gamma.real) * sw_f64, dtype=np.float64
                )
                if abs(self.gamma) > 0.0
                else None
            )
            dip = (
                np.ascontiguousarray(
                    (float(self.beta.real) * sw_f64[:, None] * self.mesh.normals).T,
                    dtype=np.float64,
                )
                if abs(self.beta) > 0.0
                else None
            )
            out_far = self._fmm.evaluate(charges=chg, dipoles=dip, pg=1).pot
            assert self._delta_near_bsr is not None
            return a_val * vec + out_far + (self._delta_near_bsr @ vec)

        can_loopty_fd = self.spec.family in _FAST_FAMILY_TO_CODE
        if can_loopty_fd and not self.is_complex:
            n_p, n_b = self._fd_n_p, self._fd_n_b
            sw_2d = np.ascontiguousarray(sw, dtype=np.float64).reshape(n_p, n_b)
            out_2d = np.empty((n_p, n_b), dtype=np.float64)
            _set_mg_omp_threads(int(n_threads))
            par_fd = int(n_threads) != 1 and n_p >= 16
            k_fd = _surface_bie_loopty_kernel(
                "far_direct_apply_real",
                "<f8",
                parallel=par_fd,
                is_yukawa=(self.spec.family == "yukawa"),
            )
            k_fd(
                far_src=self._fd_far_src,
                px=self._x_c.reshape(n_p, n_b),
                py=self._y_c.reshape(n_p, n_b),
                pz=self._z_c.reshape(n_p, n_b),
                nx=self._nx_c.reshape(n_p, n_b),
                ny=self._ny_c.reshape(n_p, n_b),
                nz=self._nz_c.reshape(n_p, n_b),
                sw=sw_2d,
                param=float(self.spec.param),
                beta_dl=float(self.beta.real),
                gamma_sl=float(self.gamma.real),
                out=out_2d,
            )
            out = a_val * vec + out_2d.ravel()
        elif can_loopty_fd and self.spec.family == "helmholtz":
            n_p, n_b = self._fd_n_p, self._fd_n_b
            sw_re = np.ascontiguousarray(sw.real, dtype=np.float64).reshape(
                n_p, n_b
            )
            sw_im = np.ascontiguousarray(sw.imag, dtype=np.float64).reshape(
                n_p, n_b
            )
            out_re = np.empty((n_p, n_b), dtype=np.float64)
            out_im = np.empty((n_p, n_b), dtype=np.float64)
            _set_mg_omp_threads(int(n_threads))
            par_fd = int(n_threads) != 1 and n_p >= 16
            k_fd_h = _surface_bie_loopty_kernel(
                "far_direct_apply_helmholtz",
                "<f8",
                parallel=par_fd,
            )
            k_fd_h(
                far_src=self._fd_far_src,
                px=self._x_c.reshape(n_p, n_b),
                py=self._y_c.reshape(n_p, n_b),
                pz=self._z_c.reshape(n_p, n_b),
                nx=self._nx_c.reshape(n_p, n_b),
                ny=self._ny_c.reshape(n_p, n_b),
                nz=self._nz_c.reshape(n_p, n_b),
                sw_re=sw_re,
                sw_im=sw_im,
                param=float(self.spec.param),
                beta_re=float(self.beta.real),
                beta_im=float(self.beta.imag),
                gamma_re=float(self.gamma.real),
                gamma_im=float(self.gamma.imag),
                out_re=out_re,
                out_im=out_im,
            )
            out = a_val * vec + (out_re.ravel() + 1j * out_im.ravel())
        else:
            out = a_val * vec
            chunk = 512
            for i0 in range(0, self.n_nodes, chunk):
                i1 = min(self.n_nodes, i0 + chunk)
                xt = self.mesh.nodes[i0:i1]
                if abs(self.beta) > 0.0:
                    out[i0:i1] += b_val * (
                        eval_multigrid_dl_kernel(
                            xt, self.mesh.nodes, self.mesh.normals, self.spec
                        )
                        @ sw
                    )
                if abs(self.gamma) > 0.0:
                    out[i0:i1] += g_val * (
                        eval_multigrid_sl_kernel(xt, self.mesh.nodes, self.spec) @ sw
                    )
        # Add exact (Duffy/upsampled - smooth) near correction via compiled BSR
        assert self._delta_near_bsr is not None
        out = out + self._delta_near_bsr @ vec
        return out

    def build_multigrid(
        self,
        config: OctreeMultigridConfig | None = None,
        *,
        use_mesh_connectivity: bool = True,
        surface_component_ids: np.ndarray | None = None,
    ) -> OctreeBIEMultigrid:
        """Build the mesh-generic :class:`OctreeBIEMultigrid` preconditioner."""
        return OctreeBIEMultigrid.from_element_operator(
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
            surface_component_ids=surface_component_ids,
        )


class AnisotropicPatchBIEOperator:
    """High-order 2nd-kind conormal DLP BIE operator for 3D anisotropic diffusion.

    Solves :math:`-\\nabla \\cdot (A \\nabla u) = 0` inside any smooth
    :class:`~volumential.fmm.compressed_bbq.IntrinsicPatchSurface` using exact
    polar-sinh Duffy self-patch integration, upsampled touching-patch
    quadrature, and rotated metric admissibility from
    :func:`~volumential.fmm.nonclassical_pde_fmm.make_anisotropic_diffusion_pde`.
    """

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
        self.aniso_pde = (
            make_anisotropic_diffusion_pde() if aniso_pde is None else aniso_pde
        )
        self.spec = MultigridKernelSpec(
            family="anisotropic_diffusion",
            dim=3,
            param=0.0,
            aniso_pde=self.aniso_pde,
        )
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.is_complex = False
        self.n_nodes = surface.n_nodes
        self.n_panels = surface.n_panels
        self.n_b = surface.n_b
        q = surface.quad_order
        q_up = max(q + 4, 10) if q_near_upsample is None else int(q_near_upsample)

        p_grid = surface.panel_nodes.reshape(self.n_panels, q, q, 3)

        # Precompute polar-sinh Duffy self-quadrature on each reference node
        gu, gv = np.meshgrid(surface.gl_x, surface.gl_x, indexing="ij")
        u_nodes = gu.ravel()
        v_nodes = gv.ravel()

        self.self_blocks: list[np.ndarray] = [
            np.zeros((self.n_b, self.n_b), dtype=np.float64)
            for _ in range(self.n_panels)
        ]
        for a in range(self.n_b):
            u_q, v_q, w_q = build_polar_sinh_rule(
                float(u_nodes[a]),
                float(v_nodes[a]),
                0.0,
                n_rad=n_polar_r,
                n_ang=n_polar_theta,
            )
            lu, du = lagrange_1d_val_deriv(surface.gl_x, u_q)
            lv, dv = lagrange_1d_val_deriv(surface.gl_x, v_q)
            coords_q, nrms_q, jac_q = eval_intrinsic_patch_chart_batched(
                p_grid, lu, du, lv, dv
            )
            # Basis evaluation at (u_q, v_q): shape (n_q_pts, n_b)
            l_2d = (lu[:, :, None] * lv[:, None, :]).reshape(u_q.size, self.n_b)
            for p_idx in range(self.n_panels):
                xt = surface.panel_nodes[p_idx, a : a + 1, :]
                xs = coords_q[p_idx]
                ns = nrms_q[p_idx]
                ws = jac_q[p_idx] * w_q
                k_row = eval_multigrid_dl_kernel(xt, xs, ns, self.spec)[0]
                self.self_blocks[p_idx][a, :] = self.beta * ((k_row * ws) @ l_2d)

        # Upsampled touching-patch quadrature
        xu, wu = leggauss(q_up)
        gu_u, gv_u = np.meshgrid(xu, xu, indexing="ij")
        u_hi = gu_u.ravel()
        v_hi = gv_u.ravel()
        w2_hi = (wu[:, None] * wu[None, :]).ravel()
        lu_h, du_h = lagrange_1d_val_deriv(surface.gl_x, u_hi)
        lv_h, dv_h = lagrange_1d_val_deriv(surface.gl_x, v_hi)
        coords_h, nrms_h, jac_h = eval_intrinsic_patch_chart_batched(
            p_grid, lu_h, du_h, lv_h, dv_h
        )
        l2_hi = (lu_h[:, :, None] * lv_h[:, None, :]).reshape(u_hi.size, self.n_b)
        wts_h = jac_h * w2_hi[None, :]

        self.near_blocks: dict[tuple[int, int], np.ndarray] = {}
        for pi in range(self.n_panels):
            xt = surface.panel_nodes[pi]
            for pj in surface.touching_neighbors[pi]:
                k_ij = eval_multigrid_dl_kernel(
                    xt, coords_h[pj], nrms_h[pj], self.spec
                )
                self.near_blocks[(pi, pj)] = self.beta * (
                    (k_ij * wts_h[pj][None, :]) @ l2_hi
                )

        self.element_offsets = (
            np.arange(self.n_panels + 1, dtype=np.int64) * self.n_b
        )
        self._dense_mat: np.ndarray | None = None
        if self.n_nodes <= 4096:
            mat = self.beta * (
                eval_multigrid_dl_kernel(
                    surface.nodes, surface.nodes, surface.normals, self.spec
                )
                * surface.quad_weights[None, :]
            )
            for pi in range(self.n_panels):
                sl_i = slice(pi * self.n_b, (pi + 1) * self.n_b)
                mat[sl_i, sl_i] = self.self_blocks[pi]
                for pj in surface.touching_neighbors[pi]:
                    sl_j = slice(pj * self.n_b, (pj + 1) * self.n_b)
                    mat[sl_i, sl_j] = self.near_blocks[(pi, pj)]
            idx = np.arange(self.n_nodes)
            mat[idx, idx] += self.alpha
            self._dense_mat = mat

    def matvec(self, x: np.ndarray) -> np.ndarray:
        """Apply ``(alpha I + beta K_A^DL) x``."""
        arr = np.asarray(x).reshape(self.n_nodes)
        if np.iscomplexobj(arr):
            return self.matvec(np.real(arr)) + 1j * self.matvec(np.imag(arr))
        vec = arr.astype(np.float64, copy=False)
        if self._dense_mat is not None:
            return self._dense_mat @ vec
        out = self.alpha * vec
        sw = vec * self.surface.quad_weights
        chunk = 512
        for i0 in range(0, self.n_nodes, chunk):
            i1 = min(self.n_nodes, i0 + chunk)
            out[i0:i1] += self.beta * (
                eval_multigrid_dl_kernel(
                    self.surface.nodes[i0:i1],
                    self.surface.nodes,
                    self.surface.normals,
                    self.spec,
                )
                @ sw
            )
        nb = self.n_b
        for pi in range(self.n_panels):
            sl_i = slice(pi * nb, (pi + 1) * nb)
            xt = self.surface.nodes[sl_i]
            k_sm = self.beta * eval_multigrid_dl_kernel(
                xt, xt, self.surface.normals[sl_i], self.spec
            )
            out[sl_i] += self.self_blocks[pi] @ vec[sl_i] - k_sm @ sw[sl_i]
            for pj in self.surface.touching_neighbors[pi]:
                sl_j = slice(pj * nb, (pj + 1) * nb)
                k_sm = self.beta * eval_multigrid_dl_kernel(
                    xt,
                    self.surface.nodes[sl_j],
                    self.surface.normals[sl_j],
                    self.spec,
                )
                out[sl_i] += self.near_blocks[(pi, pj)] @ vec[sl_j] - k_sm @ sw[sl_j]
        return out

    def build_multigrid(
        self, config: OctreeMultigridConfig | None = None
    ) -> OctreeBIEMultigrid:
        """Build the mesh-generic :class:`OctreeBIEMultigrid` preconditioner."""
        return OctreeBIEMultigrid.from_element_operator(
            nodes=self.surface.nodes,
            normals=self.surface.normals,
            weights=self.surface.quad_weights,
            spec=self.spec,
            alpha=self.alpha,
            beta=self.beta,
            gamma=0.0,
            element_offsets=self.element_offsets,
            self_blocks=self.self_blocks,
            near_blocks=self.near_blocks,
            config=config,
            fine_matvec=self.matvec,
            element_neighbors=self.surface.touching_neighbors,
        )
