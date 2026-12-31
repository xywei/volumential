# SPDX-License-Identifier: MIT
"""Core OctreeBIEMultigrid preconditioner class and public API."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import (
    Any,
    Literal,
)

import numpy as np
from scipy import sparse as sps

from volumential.fmm._omg_bie_kernels import (
    load_omg_bie_aot_helpers as _get_mg_compiled_lib,
    rows_view as _mg_rows_view,
)
from volumential.fmm.octree_bie_multigrid._apply import (
    apply_hat_level_operator,
    apply_level_operator,
    apply_rank1_far_add,
    apply_skel_far_curl_c,
    apply_vec_list2_matrix_free,
)
from volumential.fmm.octree_bie_multigrid._assembly_bottom import (
    assemble_from_leaf_near_blocks,
)
from volumential.fmm.octree_bie_multigrid._cycle import (
    apply_bpx_scaled_perm,
    apply_coarse_sym_unit,
    apply_energy_parent_detail,
    apply_hat_scaled_perm,
    apply_scaled_perm,
    hat_symmetric_cycle_coarse,
    hat_vcycle_coarse,
    symmetric_vcycle_coarse,
    vcycle_coarse,
    verify_energy_orthonormality,
    verify_galerkin_nesting,
    verify_orthonormality,
    verify_symmetry,
)
from volumential.fmm.octree_bie_multigrid._factories_scalar import (
    build_from_compressed_bbq,
    build_from_element_operator,
    build_from_matrix,
)
from volumential.fmm.octree_bie_multigrid._factories_vector import (
    build_from_vector_element_operator,
)
from volumential.fmm.octree_bie_multigrid._smoothers import (
    apply_coarse_gs_backward,
    apply_coarse_gs_forward,
    apply_coarse_smoother,
    apply_hat_fine_smoother,
    apply_hat_smoother,
    apply_leaf_gs_backward,
    apply_leaf_gs_forward,
    apply_leaf_smoother,
    solve_bottom,
    solve_hat_bottom,
)
from volumential.fmm.octree_bie_multigrid.types import (
    MultigridKernelSpec,
    OctreeMultigridConfig,
    OctreeMultigridStats,
    OperatorOrder,
    OrthonormalBoxLevel,
    TrilinearHatLevel,
    auto_multigrid_config,
)
from volumential.tree.occupied import OccupiedBoxTree


class OctreeBIEMultigrid:
    """Mesh-generic, PDE-generic, RCIP-compatible 2D/3D octree BIE preconditioner.

    Constructs an :math:`O(N)` multilevel hierarchy over an occupied 2D quadtree
    or 3D octree using :math:`L^2`- or :math:`S_{BB}`-energy-orthonormal box
    polynomial bases :math:`Q_B` (or :math:`I_d \\otimes Q_B` for 2D/3D vector
    PDEs) or :math:`C^0` sheet-split trilinear octree hats, exact Galerkin
    List-1 near blocks, skeleton List-2 far blocks, local block/Schwarz/SGS
    smoothers, V/W/SymV/SymW/BPX cycles, and a small bottom dense solve.
    """

    def __init__(
        self,
        *,
        nodes: np.ndarray,
        normals: np.ndarray | None,
        weights: np.ndarray,
        spec: MultigridKernelSpec,
        alpha: complex | float,
        beta: complex | float,
        gamma: complex | float,
        config: OctreeMultigridConfig,
        tree: OccupiedBoxTree,
        leaf_q_list: list[np.ndarray],
        leaf_d0_inv: list[np.ndarray],
        levels: list[OrthonormalBoxLevel],
        bottom_lu: tuple[np.ndarray, np.ndarray],
        bottom_active_map: tuple[np.ndarray, np.ndarray],
        stats: OctreeMultigridStats,
        is_complex: bool,
        fine_matvec: Callable[[np.ndarray], np.ndarray] | None = None,
        leaf_d0_blocks: list[np.ndarray] | None = None,
        leaf_diag_scalar_inv: np.ndarray | None = None,
        leaf_gs_lower: tuple[tuple[tuple[int, np.ndarray], ...], ...] = (),
        leaf_gs_upper: tuple[tuple[tuple[int, np.ndarray], ...], ...] = (),
        leaf_schwarz_mode: Literal["as", "ras"] = "ras",
        leaf_schwarz_patches: tuple[np.ndarray, ...] = (),
        leaf_schwarz_inv_blocks: tuple[np.ndarray, ...] = (),
        leaf_schwarz_ov_scale: np.ndarray | None = None,
        leaf_coupled_mask: np.ndarray | None = None,
        hat_levels: tuple[TrilinearHatLevel, ...] = (),
        hat_p_fine_0: sps.csr_matrix | None = None,
        hat_r_0_fine: sps.csr_matrix | None = None,
        hat_bottom_pinv: np.ndarray | None = None,
        hat_fine_near_csr: sps.csr_matrix | None = None,
        bottom_pinv: np.ndarray | None = None,
        n_pruned_coarse_modes: int = 0,
        bottom_rank_deficiency: int = 0,
        energy_orthonormal: bool = False,
        energy_leaf_coupled: bool = False,
        energy_parent_detail: tuple[
            tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...], ...
        ] = (),
        energy_cross_detail: tuple[
            tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...], ...
        ] = (),
        detail_project_coarse_sym: bool = False,
        rank1_stab_alpha: float = 0.0,
        use_skel_far: bool = False,
        n_components: int = 1,
    ) -> None:
        self.nodes, self.normals, self.weights = nodes, normals, weights
        self.spec, self.config, self.tree = spec, config, tree
        self.alpha, self.beta, self.gamma = (
            complex(alpha),
            complex(beta),
            complex(gamma),
        )
        self.n_components = int(n_components)
        self.n_fine_dofs = int(nodes.shape[0]) * self.n_components
        self.is_complex = bool(is_complex)
        self.dtype = np.dtype(np.complex128 if self.is_complex else np.float64)
        self._leaf_q_list = leaf_q_list
        self._leaf_d0_inv = leaf_d0_inv
        self._leaf_d0_blocks = leaf_d0_blocks
        self._leaf_diag_scalar_inv = leaf_diag_scalar_inv
        self._leaf_gs_lower = leaf_gs_lower
        self._leaf_gs_upper = leaf_gs_upper
        self._leaf_schwarz_mode = leaf_schwarz_mode
        self._leaf_schwarz_patches = leaf_schwarz_patches
        self._leaf_schwarz_inv_blocks = leaf_schwarz_inv_blocks
        self._leaf_schwarz_ov_scale = leaf_schwarz_ov_scale
        self._leaf_coupled_mask = leaf_coupled_mask
        self.hat_levels = tuple(hat_levels)
        self._hat_p_fine_0, self._hat_r_0_fine = hat_p_fine_0, hat_r_0_fine
        self._hat_bottom_pinv = hat_bottom_pinv
        self._hat_fine_near_csr = hat_fine_near_csr
        self._hat_fine_near_indptr: np.ndarray | None = None
        self._hat_fine_near_indices: np.ndarray | None = None
        self._hat_fine_near_data: np.ndarray | None = None
        self._hat_fine_diag_vals: np.ndarray | None = None
        self._hat_fine_diag_inv: np.ndarray | None = None
        if hat_fine_near_csr is not None:
            csr_f = hat_fine_near_csr.tocsr()
            csr_f.sort_indices()
            self._hat_fine_near_csr = csr_f
            self._hat_fine_near_indptr = np.ascontiguousarray(csr_f.indptr,
                dtype=np.int32)
            self._hat_fine_near_indices = np.ascontiguousarray(csr_f.indices,
                dtype=np.int32)
            self._hat_fine_near_data = np.ascontiguousarray(csr_f.data,
                dtype=self.dtype)
            dg_f = np.asarray(csr_f.diagonal(), dtype=self.dtype)
            tol_dg = 1e-14 * max(float(np.max(np.abs(dg_f))) if dg_f.size else 1.0,
                1.0)
            self._hat_fine_diag_vals = dg_f
            self._hat_fine_diag_inv = np.where(
                np.abs(dg_f) > tol_dg,
                1.0 / np.where(np.abs(dg_f) > tol_dg, dg_f, 1.0),
                0.0,
            )

        self._energy_orthonormal = bool(energy_orthonormal)
        self._energy_leaf_coupled = bool(energy_leaf_coupled)
        self._energy_parent_detail = energy_parent_detail
        self._energy_cross_detail = energy_cross_detail
        self._detail_project_coarse_sym = bool(detail_project_coarse_sym)
        self._rank1_stab_alpha = float(rank1_stab_alpha)
        self._use_skel_far = bool(use_skel_far)
        self.levels = tuple(levels)
        self._bottom_lu, self._bottom_pinv = bottom_lu, bottom_pinv
        self.n_pruned_coarse_modes = int(n_pruned_coarse_modes)
        self.bottom_rank_deficiency = int(bottom_rank_deficiency)
        self._bottom_box_idx, self._bottom_mode_idx = bottom_active_map
        self.stats, self._fine_matvec = stats, fine_matvec

        if self.n_components == 1:
            self._dof_perm, self._dof_inv_perm = tree.perm, tree.inv_perm
            self._dof_leaf_starts, self._dof_leaf_ends = (
                tree.leaf_starts, tree.leaf_ends
            )
        else:
            c_rng = np.arange(self.n_components, dtype=np.int64)
            self._dof_perm = np.ascontiguousarray(
                (self.n_components * tree.perm[:, None] + c_rng[None, :]).ravel()
            )
            self._dof_inv_perm = np.ascontiguousarray(
                (self.n_components * tree.inv_perm[:, None] + c_rng[None, :]).ravel()
            )
            self._dof_leaf_starts = np.ascontiguousarray(
                self.n_components * tree.leaf_starts
            )
            self._dof_leaf_ends = np.ascontiguousarray(self.n_components
                * tree.leaf_ends)

        if config.use_weight_scaling:
            sw_n = np.sqrt(np.maximum(np.asarray(weights, dtype=np.float64), 1e-30))
            self._sqrt_w = sw_n if self.n_components == 1 else np.repeat(sw_n,
                self.n_components)
            self._inv_sqrt_w = 1.0 / self._sqrt_w
        else:
            self._sqrt_w = np.ones(self.n_fine_dofs, dtype=np.float64)
            self._inv_sqrt_w = np.ones(self.n_fine_dofs, dtype=np.float64)
        self._sqrt_w_perm = self._sqrt_w[self._dof_perm]
        self._leaf_sym_omega: float = float(config.omega)
        self._coarse_sym_omegas: list[float] = [
            float(config.omega) for _ in self.levels]

        has_far = [False] * len(self.levels)
        seen_l2 = False
        for k in range(len(self.levels) - 1, -1, -1):
            has_far[k] = seen_l2
            if int(self.levels[k].list2_tgt.size) > 0:
                seen_l2 = True
        self._has_far_list2: tuple[bool, ...] = tuple(has_far)

        # Cache contiguous BSR views & flat leaf buffers for real+complex Loopty
        # apply
        dt_c = self.dtype
        self._c_lib: Any | None = (
            _get_mg_compiled_lib() if config.use_compiled_c else None
        )
        self._leaf_d0_inv_offsets: np.ndarray | None = None
        self._leaf_d0_inv_flat: np.ndarray | None = None
        self._leaf_ras_coupled_i32: np.ndarray | None = None
        self._leaf_ras_idx_offsets: np.ndarray | None = None
        self._leaf_ras_idx_flat: np.ndarray | None = None
        self._leaf_ras_inv_offsets: np.ndarray | None = None
        self._leaf_ras_inv_flat: np.ndarray | None = None
        self._level_bsr_c: list[tuple[Any, Any, np.ndarray, Any | None, Any | None,
            np.ndarray | None]] = []
        self._level_skel_c: list[tuple[tuple[np.ndarray, ...] | None, Any, Any,
            Any]] = []
        self._hat_loopty: list[tuple[np.ndarray, np.ndarray, Any]] = []
        self._vec_mf_l2_rows: dict[int, Any] = {}
        if self._c_lib is not None:
            self._pack_compiled_buffers(dt_c)
        self.total_apply_ms: float = 0.0
        self.n_applies: int = 0

    def _pack_compiled_buffers(self, dt_c: np.dtype[Any]) -> None:
        """Pack flat leaf-smoother, BSR, skeleton, and hat buffers for apply."""
        if self._leaf_d0_inv:
            n_lf = len(self._leaf_d0_inv)
            lf_ns = self._dof_leaf_ends - self._dof_leaf_starts
            d0_offs = np.zeros(n_lf, dtype=np.int64)
            if n_lf > 1:
                np.cumsum(lf_ns[:-1] * lf_ns[:-1], out=d0_offs[1:])
            d0_flat = np.empty(max(1, int(np.sum(lf_ns * lf_ns))), dtype=dt_c)
            d0_views: list[np.ndarray] = []
            for b, inv_b in enumerate(self._leaf_d0_inv):
                nb = int(lf_ns[b])
                if nb > 0 and inv_b.shape == (nb, nb):
                    o0 = int(d0_offs[b])
                    vb = d0_flat[o0 : o0 + nb * nb].reshape(nb, nb)
                    vb[...] = np.ascontiguousarray(inv_b, dtype=dt_c)
                    d0_views.append(vb)
                else:
                    d0_views.append(inv_b)
            self._leaf_d0_inv, self._leaf_d0_inv_offsets, self._leaf_d0_inv_flat = (
                d0_views, d0_offs, d0_flat,
            )
            if (
                self.config.smoother == "list1_strong_coupling"
                and self._leaf_schwarz_mode == "ras"
                and self._leaf_coupled_mask is not None
                and len(self._leaf_schwarz_patches) == n_lf
            ):
                coup = np.ascontiguousarray(self._leaf_coupled_mask.astype(np.int32))
                p_lens = np.array(
                    [int(self._leaf_schwarz_patches[b].size) if coup[b]
                    else 0 for b in range(n_lf)],
                    dtype=np.int64,
                )
                p_io = np.zeros(n_lf + 1, dtype=np.int64)
                np.cumsum(p_lens, out=p_io[1:])
                p_inv_sz = lf_ns * p_lens
                p_vo = np.zeros(n_lf, dtype=np.int64)
                if n_lf > 1:
                    np.cumsum(p_inv_sz[:-1], out=p_vo[1:])
                p_idx_f = np.empty(max(1, int(p_io[-1])), dtype=np.int64)
                p_inv_f = np.empty(max(1, int(np.sum(p_inv_sz))), dtype=dt_c)
                ras_views: list[np.ndarray] = []
                for b in range(n_lf):
                    if coup[b]:
                        p_idx_f[int(p_io[b]) : int(p_io[b
                            + 1])] = self._leaf_schwarz_patches[b]
                        io0, isz = int(p_vo[b]), int(p_inv_sz[b])
                        vi = p_inv_f[io0 : io0 + isz].reshape(int(lf_ns[b]),
                            int(p_lens[b]))
                        vi[...] = np.ascontiguousarray(
                            self._leaf_schwarz_inv_blocks[b], dtype=dt_c)
                        ras_views.append(vi)
                    else:
                        ras_views.append(self._leaf_schwarz_inv_blocks[b])
                self._leaf_schwarz_inv_blocks = tuple(ras_views)
                self._leaf_ras_coupled_i32 = coup
                self._leaf_ras_idx_offsets, self._leaf_ras_idx_flat = p_io, p_idx_f
                self._leaf_ras_inv_offsets, self._leaf_ras_inv_flat = p_vo, p_inv_f

        def _pack_bsr(
            bsr: sps.bsr_matrix | None, *, require_nnz: bool = False
        ) -> tuple[Any, Any, np.ndarray] | None:
            if bsr is None or (require_nnz and bsr.nnz <= 0):
                return None
            ip = np.ascontiguousarray(bsr.indptr, dtype=np.int32)
            ix = np.ascontiguousarray(bsr.indices, dtype=np.int32)
            return (
                _mg_rows_view(ix, offsets=ip),
                _mg_rows_view(np.arange(ix.size, dtype=np.int32), offsets=ip),
                np.ascontiguousarray(bsr.data, dtype=dt_c),
            )

        for lev_i, lv in enumerate(self.levels):
            l1_p = _pack_bsr(lv.list1_bsr)
            assert l1_p is not None
            l2_p = _pack_bsr(lv.list2_bsr, require_nnz=True)
            l2_t = l2_p if l2_p is not None else (None, None, None)
            self._level_bsr_c.append(
                (l1_p[0], l1_p[1], l1_p[2], l2_t[0], l2_t[1], l2_t[2])
            )
            cm_c = (
                tuple(
                    np.ascontiguousarray(lv.curl_m[:, a, :, :], dtype=dt_c)
                    for a in range(self.spec.dim)
                )
                if lv.curl_m is not None
                else None
            )
            self._level_skel_c.append(
                (
                    cm_c,
                    _pack_bsr(lv.skel_restrict_bsr),
                    _pack_bsr(lv.skel_prolong_bsr),
                    _pack_bsr(lv.list2_skel_sl_bsr, require_nnz=True),
                )
            )
            if lv.matrix_free_vec_l2 and lv.list2_tgt.size > 0:
                ord_l2 = np.lexsort((lv.list2_src, lv.list2_tgt))
                ip_l2 = np.zeros(lv.n_boxes + 1, dtype=np.int32)
                np.cumsum(
                    np.bincount(lv.list2_tgt[ord_l2], minlength=lv.n_boxes),
                    out=ip_l2[1:],
                )
                self._vec_mf_l2_rows[lev_i] = _mg_rows_view(
                    np.ascontiguousarray(lv.list2_src[ord_l2], dtype=np.int32),
                    offsets=ip_l2,
                )

        for hl in self.hat_levels:
            bvid = np.asarray(hl.box_vert_ids, dtype=np.int64)
            flat_bvid = bvid.ravel()
            valid_pos = np.nonzero(flat_bvid >= 0)[0]
            v_ids = flat_bvid[valid_pos]
            ord_v = np.argsort(v_ids, kind="mergesort")
            v_ip = np.zeros(hl.n_verts + 1, dtype=np.int32)
            np.cumsum(np.bincount(v_ids[ord_v], minlength=hl.n_verts), out=v_ip[1:])
            self._hat_loopty.append(
                (
                    np.ascontiguousarray(np.where(bvid >= 0, bvid, 0),
                    dtype=np.int32),
                    np.ascontiguousarray((bvid >= 0).astype(dt_c)),
                    _mg_rows_view(
                        np.ascontiguousarray(valid_pos[ord_v], dtype=np.int32),
                        offsets=v_ip,
                    ),
                )
            )

    def reset_timers(self) -> None:
        """Reset accumulated preconditioner apply time and call counter."""
        self.total_apply_ms, self.n_applies = 0.0, 0

    def _restrict_fine_to_level0(self, v_tilde_perm: np.ndarray) -> np.ndarray:
        """Restrict fine permuted vector ``v_tilde_perm`` to coarse level 0."""
        lev0 = self.levels[0]
        out = np.zeros((lev0.n_boxes, lev0.r_pad), dtype=v_tilde_perm.dtype)
        for b in range(lev0.n_boxes):
            qb = self._leaf_q_list[b]
            if qb.shape[1] > 0:
                out[b, : qb.shape[1]] = qb.T @ v_tilde_perm[
                    self._dof_leaf_starts[b] : self._dof_leaf_ends[b]
                ]
        return out

    def _prolongate_level0_to_fine(self, u0: np.ndarray) -> np.ndarray:
        """Prolongate coarse level-0 modal vector ``u0`` to fine permuted nodes."""
        out = np.zeros(self.n_fine_dofs, dtype=u0.dtype)
        for b in range(self.levels[0].n_boxes):
            qb = self._leaf_q_list[b]
            if qb.shape[1] > 0:
                out[self._dof_leaf_starts[b] : self._dof_leaf_ends[b]] = (
                    qb @ u0[b, : qb.shape[1]]
                )
        return out

    def _restrict_coarse(self, lev: int, u_child: np.ndarray) -> np.ndarray:
        """Restrict modal vector from coarse level ``lev`` to ``lev + 1``."""
        pl = self.levels[lev + 1]
        assert pl.restrict_bsr is not None
        return (pl.restrict_bsr @ u_child.ravel()).reshape(pl.n_boxes, pl.r_pad)

    def _prolongate_coarse(self, lev: int, u_parent: np.ndarray) -> np.ndarray:
        """Prolongate modal vector from coarse level ``lev + 1`` to ``lev``."""
        pl, cl = self.levels[lev + 1], self.levels[lev]
        assert pl.prolong_bsr is not None
        return (pl.prolong_bsr @ u_parent.ravel()).reshape(cl.n_boxes, cl.r_pad)

    def _apply_timed(
        self, r: np.ndarray, pre: np.ndarray | None, post: np.ndarray | None
    ) -> np.ndarray:
        """Timed preconditioner apply with optional pre/post diagonal scaling."""
        t0 = time.perf_counter()
        vec = np.asarray(r).reshape(self.n_fine_dofs)
        dt = np.complex128 if (self.is_complex
            or np.iscomplexobj(vec)) else np.float64
        v_in = vec.astype(dt, copy=False)
        r_p = (pre
            * v_in)[self._dof_perm] if pre is not None else v_in[self._dof_perm]
        out = self._apply_scaled_perm(r_p)[self._dof_inv_perm]
        if post is not None:
            out = post * out
        self.total_apply_ms += (time.perf_counter() - t0) * 1e3
        self.n_applies += 1
        return out

    def apply_scaled(self, r_tilde: np.ndarray) -> np.ndarray:
        """Apply scaled preconditioner :math:`\\tilde{M}^{-1} \\tilde{r}`."""
        return self._apply_timed(r_tilde, None, None)

    def apply_galerkin(self, r_gal: np.ndarray) -> np.ndarray:
        """Apply SPD Galerkin preconditioner :math:`W^{-1/2} M^{-1} W^{-1/2} r`."""
        return self._apply_timed(r_gal, self._inv_sqrt_w, self._inv_sqrt_w)

    def apply(self, r: np.ndarray) -> np.ndarray:
        """Apply the octree BIE multigrid preconditioner :math:`M^{-1} r`."""
        return self._apply_timed(r, self._sqrt_w, self._inv_sqrt_w)

    # Bound operator, smoother, cycle, diagnostic, and factory methods
    _apply_skel_far_curl_c = apply_skel_far_curl_c
    _apply_rank1_far_add = apply_rank1_far_add
    _apply_vec_list2_matrix_free = apply_vec_list2_matrix_free
    apply_level_operator = apply_level_operator
    apply_hat_level_operator = apply_hat_level_operator
    _solve_hat_bottom = solve_hat_bottom
    _apply_hat_smoother = apply_hat_smoother
    _apply_hat_fine_smoother = apply_hat_fine_smoother
    _solve_bottom = solve_bottom
    _apply_coarse_gs_forward = apply_coarse_gs_forward
    _apply_coarse_gs_backward = apply_coarse_gs_backward
    _apply_coarse_smoother = apply_coarse_smoother
    _apply_leaf_gs_forward = apply_leaf_gs_forward
    _apply_leaf_gs_backward = apply_leaf_gs_backward
    _apply_leaf_smoother = apply_leaf_smoother
    _apply_energy_parent_detail = apply_energy_parent_detail
    _apply_coarse_sym_unit = apply_coarse_sym_unit
    _vcycle_coarse = vcycle_coarse
    _symmetric_vcycle_coarse = symmetric_vcycle_coarse
    _apply_bpx_scaled_perm = apply_bpx_scaled_perm
    _hat_vcycle_coarse = hat_vcycle_coarse
    _hat_symmetric_cycle_coarse = hat_symmetric_cycle_coarse
    _apply_hat_scaled_perm = apply_hat_scaled_perm
    _apply_scaled_perm = apply_scaled_perm
    verify_symmetry = verify_symmetry
    verify_energy_orthonormality = verify_energy_orthonormality
    verify_orthonormality = verify_orthonormality
    verify_galerkin_nesting = verify_galerkin_nesting
    _assemble_from_leaf_near_blocks = classmethod(assemble_from_leaf_near_blocks)
    from_compressed_bbq = classmethod(build_from_compressed_bbq)
    from_element_operator = classmethod(build_from_element_operator)
    from_matrix = classmethod(build_from_matrix)
    from_vector_element_operator = classmethod(build_from_vector_element_operator)

    @classmethod
    def auto(
        cls,
        op: Any,
        *,
        operator_order: OperatorOrder | None = None,
        n_threads: int = 0,
        use_compiled_c: bool = True,
        poly_degree: int = 2,
        max_leaf_nodes: int = 64,
        max_bottom_dofs: int = 512,
        min_coarse_levels: int = 2,
    ) -> OctreeBIEMultigrid:
        """Build :class:`OctreeBIEMultigrid` using ONE fixed zero-knob rule."""
        if operator_order is None:
            if bool(getattr(op, "_is_hypersingular_bie_operator", False)):
                order: OperatorOrder = 1
            elif (
                hasattr(op, "alpha")
                and hasattr(op, "beta")
                and hasattr(op, "gamma")
                and abs(complex(op.alpha)) == 0.0
                and abs(complex(op.beta)) == 0.0
                and abs(complex(op.gamma)) > 0.0
            ):
                order = -1
            else:
                order = 0
        else:
            order = operator_order

        n_nodes_op = int(getattr(op, "n_nodes", getattr(op, "n_dofs", 1024)))
        n_comp_op = int(getattr(getattr(op, "spec", None), "n_components", 1))
        est_ratio = (
            max(1, n_nodes_op // max(max_leaf_nodes, 2)) * 6 * n_comp_op
        ) / max(float(max_bottom_dofs), 1.0)
        est_levs = max(
            int(min_coarse_levels),
            1 + max(0, math.ceil(math.log(max(1.0, est_ratio)) / math.log(4.0))),
        )
        fam_op = getattr(getattr(op, "spec", None), "family", "")
        cfg = auto_multigrid_config(
            order,
            n_levels_est=est_levs,
            is_non_normal=bool(
                getattr(op, "is_complex", False)
                or fam_op in ("helmholtz", "stokes", "navier_elasticity")
            ),
            poly_degree=poly_degree,
            max_leaf_nodes=max_leaf_nodes,
            max_bottom_dofs=max_bottom_dofs,
            min_coarse_levels=min_coarse_levels,
            use_compiled_c=use_compiled_c,
            n_threads=n_threads,
        )
        if hasattr(op, "build_multigrid"):
            return op.build_multigrid(cfg)
        if hasattr(op, "op_dl") or hasattr(op, "op_sl"):
            return cls.from_compressed_bbq(
                alpha=getattr(op, "alpha", -0.5),
                op_dl=getattr(op, "op_dl", None),
                op_sl=getattr(op, "op_sl", None),
                beta=getattr(op, "beta", 1.0),
                gamma=getattr(op, "gamma", 0.0),
                config=cfg,
                fine_matvec=getattr(op, "matvec", None),
            )
        raise TypeError(
            f"Unsupported operator type for OctreeBIEMultigrid.auto: {type(op)!r}"
        )
