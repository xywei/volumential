# SPDX-License-Identifier: MIT
"""Core OctreeBIEMultigrid preconditioner class and public API."""

from __future__ import annotations

import math
import time
from collections.abc import (
    Callable,
    Sequence,
)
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
from volumential.fmm.compressed_bbq import CompressedBBQOperator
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
    """Mesh-generic, PDE-generic, RCIP-compatible octree BIE preconditioner.

    Constructs an :math:`O(N)` multilevel hierarchy over an occupied 2D quadtree
    or 3D octree using :math:`L^2`-orthonormal or :math:`S_{BB}`-energy-
    orthonormal per-box polynomial bases :math:`Q_B` (or :math:`I_3 \\otimes
    Q_B` for 3D vector PDEs) or :math:`C^0`-conforming sheet-split trilinear
    octree hats, topology-general local-sheet splitting for slender bodies,
    close-to-touching surfaces, and perforated plates, exact Galerkin List-1
    near blocks, dipole/curl-separated skeleton List-2 far blocks, local
    block-Jacobi / coupled vertex-sheet-block / selective List-1 strong-
    coupling / overlapping 1-ring Schwarz / symmetric Gauss--Seidel smoothers,
    V/W-cycle, Lanczos-damped symmetric V/W-cycle, and additive BPX cycles,
    plus a small bottom-level dense LU or SPD pseudoinverse.

    Builds on Steinbach (2003) and Of (2006/2007 *Bericht 0807*/2008) for
    coarse-mesh-free FMM-box single-layer multigrid, Hackbusch, L\\"ohndorf &
    Sauter (2005/2006) for coarse-mesh-free hypersingular multigrid, Chuang et
    al. (2009) & Chuang & Kazhdan (2015) for restricted 3D octree hat bases
    with local surface-sheet splitting, Sushnikova, Turkiyyah, Chow & Keyes
    (2026, ``arXiv:2501.17656``) for :math:`\\mathcal{H}^2`-MG, and
    Ambikasaran & Darve (2014, ``arXiv:1407.1572``) / Coulier, Pouransari &
    Darve (2017, ``arXiv:1508.01835``) for inverse FMM preconditioning.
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
            tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...],
            ...,
        ] = (),
        energy_cross_detail: tuple[
            tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...],
            ...,
        ] = (),
        detail_project_coarse_sym: bool = False,
        rank1_stab_alpha: float = 0.0,
        use_skel_far: bool = False,
        n_components: int = 1,
    ) -> None:
        self.nodes = nodes
        self.normals = normals
        self.weights = weights
        self.spec = spec
        self.alpha = complex(alpha)
        self.beta = complex(beta)
        self.gamma = complex(gamma)
        self.config = config
        self.tree = tree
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
        self._hat_p_fine_0 = hat_p_fine_0
        self._hat_r_0_fine = hat_r_0_fine
        self._hat_bottom_pinv = hat_bottom_pinv
        self._hat_fine_near_csr = hat_fine_near_csr
        if hat_fine_near_csr is not None:
            csr_f = hat_fine_near_csr.tocsr()
            csr_f.sort_indices()
            self._hat_fine_near_csr = csr_f
            self._hat_fine_near_indptr: np.ndarray | None = np.ascontiguousarray(
                csr_f.indptr, dtype=np.int32
            )
            self._hat_fine_near_indices: np.ndarray | None = np.ascontiguousarray(
                csr_f.indices, dtype=np.int32
            )
            self._hat_fine_near_data: np.ndarray | None = np.ascontiguousarray(
                csr_f.data, dtype=np.float64
            )
            dg_f = np.asarray(csr_f.diagonal(), dtype=np.float64)
            max_dg = float(np.max(np.abs(dg_f))) if dg_f.size > 0 else 1.0
            self._hat_fine_diag_vals: np.ndarray | None = dg_f
            self._hat_fine_diag_inv: np.ndarray | None = np.where(
                np.abs(dg_f) > 1e-14 * max(max_dg, 1.0),
                1.0 / np.where(np.abs(dg_f) > 1e-14 * max(max_dg, 1.0), dg_f, 1.0),
                0.0,
            )
        else:
            self._hat_fine_near_indptr = None
            self._hat_fine_near_indices = None
            self._hat_fine_near_data = None
            self._hat_fine_diag_vals = None
            self._hat_fine_diag_inv = None
        self._energy_orthonormal = bool(energy_orthonormal)
        self._energy_leaf_coupled = bool(energy_leaf_coupled)
        self._energy_parent_detail = energy_parent_detail
        self._energy_cross_detail = energy_cross_detail
        self._detail_project_coarse_sym = bool(detail_project_coarse_sym)
        self._rank1_stab_alpha = float(rank1_stab_alpha)
        self._use_skel_far = bool(use_skel_far)
        self.levels = tuple(levels)
        self._bottom_lu = bottom_lu
        self._bottom_pinv = bottom_pinv
        self.n_pruned_coarse_modes = int(n_pruned_coarse_modes)
        self.bottom_rank_deficiency = int(bottom_rank_deficiency)
        self._bottom_box_idx, self._bottom_mode_idx = bottom_active_map
        self.stats = stats
        self._fine_matvec = fine_matvec

        if self.n_components == 1:
            self._dof_perm = self.tree.perm
            self._dof_inv_perm = self.tree.inv_perm
            self._dof_leaf_starts = self.tree.leaf_starts
            self._dof_leaf_ends = self.tree.leaf_ends
        else:
            c_rng = np.arange(self.n_components, dtype=np.int64)
            self._dof_perm = np.ascontiguousarray(
                (
                    self.n_components * self.tree.perm[:, None]
                    + c_rng[None, :]
                ).ravel(),
                dtype=np.int64,
            )
            self._dof_inv_perm = np.ascontiguousarray(
                (
                    self.n_components * self.tree.inv_perm[:, None]
                    + c_rng[None, :]
                ).ravel(),
                dtype=np.int64,
            )
            self._dof_leaf_starts = np.ascontiguousarray(
                self.n_components * self.tree.leaf_starts, dtype=np.int64
            )
            self._dof_leaf_ends = np.ascontiguousarray(
                self.n_components * self.tree.leaf_ends, dtype=np.int64
            )

        if config.use_weight_scaling:
            w_safe = np.maximum(np.asarray(weights, dtype=np.float64), 1e-30)
            sw_node = np.sqrt(w_safe)
            self._sqrt_w = (
                sw_node
                if self.n_components == 1
                else np.repeat(sw_node, self.n_components)
            )
            self._inv_sqrt_w = 1.0 / self._sqrt_w
        else:
            self._sqrt_w = np.ones(self.n_fine_dofs, dtype=np.float64)
            self._inv_sqrt_w = np.ones(self.n_fine_dofs, dtype=np.float64)
        self._sqrt_w_perm = self._sqrt_w[self._dof_perm]
        self._leaf_sym_omega: float = float(config.omega)
        self._coarse_sym_omegas: list[float] = [
            float(config.omega) for _ in self.levels
        ]

        # Precompute whether any strictly coarser level k > lev has List-2 pairs
        n_levs_tot = len(self.levels)
        has_far = [False] * n_levs_tot
        seen_l2 = False
        for k in range(n_levs_tot - 1, -1, -1):
            has_far[k] = seen_l2
            if int(self.levels[k].list2_tgt.size) > 0:
                seen_l2 = True
        self._has_far_list2: tuple[bool, ...] = tuple(has_far)

        # Cache contiguous BSR views & flat leaf smoother buffers for C99 apply
        self._c_lib: Any | None = (
            _get_mg_compiled_lib()
            if (config.use_compiled_c and not self.is_complex)
            else None
        )
        self._leaf_d0_inv_offsets: np.ndarray | None = None
        self._leaf_d0_inv_flat: np.ndarray | None = None
        self._leaf_ras_coupled_i32: np.ndarray | None = None
        self._leaf_ras_idx_offsets: np.ndarray | None = None
        self._leaf_ras_idx_flat: np.ndarray | None = None
        self._leaf_ras_inv_offsets: np.ndarray | None = None
        self._leaf_ras_inv_flat: np.ndarray | None = None
        if self._c_lib is not None and self._leaf_d0_inv:
            n_lf = len(self._leaf_d0_inv)
            lf_ns = self._dof_leaf_ends - self._dof_leaf_starts
            d0_offs = np.zeros(n_lf, dtype=np.int64)
            if n_lf > 1:
                np.cumsum(lf_ns[:-1] * lf_ns[:-1], out=d0_offs[1:])
            tot_d0 = int(np.sum(lf_ns * lf_ns))
            d0_flat = np.empty(max(1, tot_d0), dtype=np.float64)
            d0_views: list[np.ndarray] = []
            for b, inv_b in enumerate(self._leaf_d0_inv):
                nb = int(lf_ns[b])
                if nb > 0 and inv_b.shape == (nb, nb):
                    o0 = int(d0_offs[b])
                    view_b = d0_flat[o0 : o0 + nb * nb].reshape(nb, nb)
                    view_b[...] = np.ascontiguousarray(inv_b, dtype=np.float64)
                    d0_views.append(view_b)
                else:
                    d0_views.append(inv_b)
            self._leaf_d0_inv = d0_views
            self._leaf_d0_inv_offsets = d0_offs
            self._leaf_d0_inv_flat = d0_flat

            if (
                config.smoother == "list1_strong_coupling"
                and self._leaf_schwarz_mode == "ras"
                and self._leaf_coupled_mask is not None
                and len(self._leaf_schwarz_patches) == n_lf
            ):
                coup_i32 = np.ascontiguousarray(
                    self._leaf_coupled_mask.astype(np.int32)
                )
                p_lens = np.array(
                    [
                        int(self._leaf_schwarz_patches[b].size)
                        if coup_i32[b]
                        else 0
                        for b in range(n_lf)
                    ],
                    dtype=np.int64,
                )
                p_idx_offs = np.zeros(n_lf + 1, dtype=np.int64)
                np.cumsum(p_lens, out=p_idx_offs[1:])
                p_inv_sizes = lf_ns * p_lens
                p_inv_offs = np.zeros(n_lf, dtype=np.int64)
                if n_lf > 1:
                    np.cumsum(p_inv_sizes[:-1], out=p_inv_offs[1:])
                p_idx_flat = np.empty(max(1, int(p_idx_offs[-1])), dtype=np.int64)
                p_inv_flat = np.empty(
                    max(1, int(np.sum(p_inv_sizes))), dtype=np.float64
                )
                ras_views: list[np.ndarray] = []
                for b in range(n_lf):
                    if coup_i32[b]:
                        p0, p1 = int(p_idx_offs[b]), int(p_idx_offs[b + 1])
                        p_idx_flat[p0:p1] = self._leaf_schwarz_patches[b]
                        io0 = int(p_inv_offs[b])
                        isz = int(p_inv_sizes[b])
                        nb_b = int(lf_ns[b])
                        pl_b = int(p_lens[b])
                        v_inv = p_inv_flat[io0 : io0 + isz].reshape(nb_b, pl_b)
                        v_inv[...] = np.ascontiguousarray(
                            self._leaf_schwarz_inv_blocks[b], dtype=np.float64
                        )
                        ras_views.append(v_inv)
                    else:
                        ras_views.append(self._leaf_schwarz_inv_blocks[b])
                self._leaf_schwarz_inv_blocks = tuple(ras_views)
                self._leaf_ras_coupled_i32 = coup_i32
                self._leaf_ras_idx_offsets = p_idx_offs
                self._leaf_ras_idx_flat = p_idx_flat
                self._leaf_ras_inv_offsets = p_inv_offs
                self._leaf_ras_inv_flat = p_inv_flat

        # Precompute Loopty Rows wrappers & cached views for compiled apply
        self._level_bsr_c: list[
            tuple[
                Any,
                Any,
                np.ndarray,
                Any | None,
                Any | None,
                np.ndarray | None,
            ]
        ] = []
        self._level_skel_c: list[
            tuple[
                tuple[np.ndarray, ...] | None,
                tuple[Any, Any, np.ndarray] | None,
                tuple[Any, Any, np.ndarray] | None,
                tuple[Any, Any, np.ndarray] | None,
            ]
        ] = []
        self._hat_loopty: list[
            tuple[np.ndarray, np.ndarray, Any]
        ] = []
        self._vec_mf_l2_rows: dict[int, Any] = {}
        if self._c_lib is not None:
            for lev_i, lv in enumerate(self.levels):
                l1_ip = np.ascontiguousarray(lv.list1_bsr.indptr, dtype=np.int32)
                l1_ix = np.ascontiguousarray(lv.list1_bsr.indices, dtype=np.int32)
                l1_dt = np.ascontiguousarray(lv.list1_bsr.data, dtype=np.float64)
                l1_blk_ids = np.arange(l1_ix.size, dtype=np.int32)
                l1_col_r = _mg_rows_view(l1_ix, offsets=l1_ip)
                l1_blk_r = _mg_rows_view(l1_blk_ids, offsets=l1_ip)
                if lv.list2_bsr.nnz > 0:
                    l2_ip = np.ascontiguousarray(
                        lv.list2_bsr.indptr, dtype=np.int32
                    )
                    l2_ix = np.ascontiguousarray(
                        lv.list2_bsr.indices, dtype=np.int32
                    )
                    l2_dt: np.ndarray | None = np.ascontiguousarray(
                        lv.list2_bsr.data, dtype=np.float64
                    )
                    l2_blk_ids = np.arange(l2_ix.size, dtype=np.int32)
                    l2_col_r: Any | None = _mg_rows_view(l2_ix, offsets=l2_ip)
                    l2_blk_r: Any | None = _mg_rows_view(
                        l2_blk_ids, offsets=l2_ip
                    )
                else:
                    l2_col_r, l2_blk_r, l2_dt = None, None, None
                self._level_bsr_c.append(
                    (l1_col_r, l1_blk_r, l1_dt, l2_col_r, l2_blk_r, l2_dt)
                )
                cm_c: tuple[np.ndarray, ...] | None = (
                    tuple(
                        np.ascontiguousarray(
                            lv.curl_m[:, a, :, :], dtype=np.float64
                        )
                        for a in range(self.spec.dim)
                    )
                    if lv.curl_m is not None
                    else None
                )
                sr_c: tuple[Any, Any, np.ndarray] | None = None
                if lv.skel_restrict_bsr is not None:
                    sr_ip = np.ascontiguousarray(
                        lv.skel_restrict_bsr.indptr, dtype=np.int32
                    )
                    sr_ix = np.ascontiguousarray(
                        lv.skel_restrict_bsr.indices, dtype=np.int32
                    )
                    sr_dt = np.ascontiguousarray(
                        lv.skel_restrict_bsr.data, dtype=np.float64
                    )
                    sr_c = (
                        _mg_rows_view(sr_ix, offsets=sr_ip),
                        _mg_rows_view(
                            np.arange(sr_ix.size, dtype=np.int32), offsets=sr_ip
                        ),
                        sr_dt,
                    )
                sp_c: tuple[Any, Any, np.ndarray] | None = None
                if lv.skel_prolong_bsr is not None:
                    sp_ip = np.ascontiguousarray(
                        lv.skel_prolong_bsr.indptr, dtype=np.int32
                    )
                    sp_ix = np.ascontiguousarray(
                        lv.skel_prolong_bsr.indices, dtype=np.int32
                    )
                    sp_dt = np.ascontiguousarray(
                        lv.skel_prolong_bsr.data, dtype=np.float64
                    )
                    sp_c = (
                        _mg_rows_view(sp_ix, offsets=sp_ip),
                        _mg_rows_view(
                            np.arange(sp_ix.size, dtype=np.int32), offsets=sp_ip
                        ),
                        sp_dt,
                    )
                sl_c: tuple[Any, Any, np.ndarray] | None = None
                if (
                    lv.list2_skel_sl_bsr is not None
                    and lv.list2_skel_sl_bsr.nnz > 0
                ):
                    sl_ip = np.ascontiguousarray(
                        lv.list2_skel_sl_bsr.indptr, dtype=np.int32
                    )
                    sl_ix = np.ascontiguousarray(
                        lv.list2_skel_sl_bsr.indices, dtype=np.int32
                    )
                    sl_dt = np.ascontiguousarray(
                        lv.list2_skel_sl_bsr.data, dtype=np.float64
                    )
                    sl_c = (
                        _mg_rows_view(sl_ix, offsets=sl_ip),
                        _mg_rows_view(
                            np.arange(sl_ix.size, dtype=np.int32), offsets=sl_ip
                        ),
                        sl_dt,
                    )
                self._level_skel_c.append((cm_c, sr_c, sp_c, sl_c))

                if lv.matrix_free_vec_l2 and lv.list2_tgt.size > 0:
                    ord_l2 = np.lexsort((lv.list2_src, lv.list2_tgt))
                    t_s = lv.list2_tgt[ord_l2]
                    s_s = np.ascontiguousarray(
                        lv.list2_src[ord_l2], dtype=np.int32
                    )
                    cnts = np.bincount(t_s, minlength=lv.n_boxes)
                    ip_l2 = np.zeros(lv.n_boxes + 1, dtype=np.int32)
                    np.cumsum(cnts, out=ip_l2[1:])
                    self._vec_mf_l2_rows[lev_i] = _mg_rows_view(
                        s_s, offsets=ip_l2
                    )

            for hl in self.hat_levels:
                bvid = np.asarray(hl.box_vert_ids, dtype=np.int64)
                safe_vid = np.ascontiguousarray(
                    np.where(bvid >= 0, bvid, 0), dtype=np.int32
                )
                valid_mask = np.ascontiguousarray(
                    (bvid >= 0).astype(np.float64)
                )
                flat_bvid = bvid.ravel()
                valid_pos = np.nonzero(flat_bvid >= 0)[0]
                v_ids = flat_bvid[valid_pos]
                ord_v = np.argsort(v_ids, kind="mergesort")
                v_sorted = v_ids[ord_v]
                bm_sorted = np.ascontiguousarray(
                    valid_pos[ord_v], dtype=np.int32
                )
                v_cnts = np.bincount(v_sorted, minlength=hl.n_verts)
                v_ip = np.zeros(hl.n_verts + 1, dtype=np.int32)
                np.cumsum(v_cnts, out=v_ip[1:])
                self._hat_loopty.append(
                    (safe_vid, valid_mask, _mg_rows_view(bm_sorted, offsets=v_ip))
                )

        self.total_apply_ms: float = 0.0
        self.n_applies: int = 0

    def reset_timers(self) -> None:
        """Reset accumulated preconditioner apply time and call counter."""
        self.total_apply_ms = 0.0
        self.n_applies = 0

    def _restrict_fine_to_level0(self, v_tilde_perm: np.ndarray) -> np.ndarray:
        """Restrict fine permuted vector ``v_tilde_perm`` to coarse level 0."""
        lev0 = self.levels[0]
        dt = v_tilde_perm.dtype
        out = np.zeros((lev0.n_boxes, lev0.r_pad), dtype=dt)
        starts = self._dof_leaf_starts
        ends = self._dof_leaf_ends
        for b in range(lev0.n_boxes):
            q_b = self._leaf_q_list[b]
            r_b = q_b.shape[1]
            if r_b > 0:
                out[b, :r_b] = q_b.T @ v_tilde_perm[starts[b] : ends[b]]
        return out

    def _prolongate_level0_to_fine(self, u0: np.ndarray) -> np.ndarray:
        """Prolongate coarse level-0 modal vector ``u0`` to fine permuted nodes."""
        lev0 = self.levels[0]
        dt = u0.dtype
        out = np.zeros(self.n_fine_dofs, dtype=dt)
        starts = self._dof_leaf_starts
        ends = self._dof_leaf_ends
        for b in range(lev0.n_boxes):
            q_b = self._leaf_q_list[b]
            r_b = q_b.shape[1]
            if r_b > 0:
                out[starts[b] : ends[b]] = q_b @ u0[b, :r_b]
        return out

    def _restrict_coarse(self, lev: int, u_child: np.ndarray) -> np.ndarray:
        """Restrict modal vector from coarse level ``lev`` to ``lev + 1``."""
        parent_lev = self.levels[lev + 1]
        r_bsr = parent_lev.restrict_bsr
        assert r_bsr is not None
        out_flat = r_bsr @ u_child.ravel()
        return out_flat.reshape(parent_lev.n_boxes, parent_lev.r_pad)

    def _prolongate_coarse(self, lev: int, u_parent: np.ndarray) -> np.ndarray:
        """Prolongate modal vector from coarse level ``lev + 1`` to ``lev``."""
        parent_lev = self.levels[lev + 1]
        child_lev = self.levels[lev]
        p_bsr = parent_lev.prolong_bsr
        assert p_bsr is not None
        out_flat = p_bsr @ u_parent.ravel()
        return out_flat.reshape(child_lev.n_boxes, child_lev.r_pad)

    def _apply_skel_far_curl_c(
        self, lev: int, u_box_c: np.ndarray, y_box_c: np.ndarray
    ) -> None:
        """Accumulate multi-level hypersingular curl far-field via Loopty kernels.

        Batches all ``dim`` curl channels together in
        :func:`~volumential.fmm._omg_bie_kernels.mg_apply_bsr_matvec_k_kernel`
        so every List-2 skeleton block is read from DRAM once instead of ``dim``
        times.
        """
        return apply_skel_far_curl_c(self, lev, u_box_c, y_box_c)

    def _apply_rank1_far_add(
        self, lev: int, u_lev: np.ndarray, y_box: np.ndarray
    ) -> np.ndarray:
        """Add coarser-level rank-1 stabilization far-field term to ``y_box``."""
        return apply_rank1_far_add(self, lev, u_lev, y_box)

    def _apply_vec_list2_matrix_free(
        self, lv: OrthonormalBoxLevel, u_lev: np.ndarray
    ) -> np.ndarray:
        """Apply 3D vector List-2 interaction matrix-free via box skeletons.

        Avoids materializing dense ``(n_list2_pairs, r_pad, r_pad)`` blocks on
        multi-sheet 3D vector levels while remaining algebraically identical to
        the skeleton List-2 operator to machine precision.
        """
        return apply_vec_list2_matrix_free(self, lv, u_lev)

    def apply_level_operator(self, lev: int, u_lev: np.ndarray) -> np.ndarray:
        """Apply the exact hierarchical :math:`O(N_\\ell)` operator :math:`A_\\ell`.

        Parameters
        ----------
        lev:
            Coarse level index in ``0 .. n_coarse_levels - 1``.
        u_lev:
            Modal array of shape ``(n_boxes_lev, r_pad_lev)``.

        Returns
        -------
        np.ndarray
            Result of shape ``(n_boxes_lev, r_pad_lev)``.
        """
        return apply_level_operator(self, lev, u_lev)

    def apply_hat_level_operator(self, lev: int, u_vert: np.ndarray) -> np.ndarray:
        """Apply the exact :math:`O(N_\\ell)` conforming trilinear-hat operator.

        Evaluates ``E_l^T A_l^{box} E_l u`` satisfying exact Galerkin nesting
        ``A_{l+1}^{hat} = P_l^T A_l^{hat} P_l`` for both unsplit and
        sheet-split trilinear-hat hierarchies.
        """
        return apply_hat_level_operator(self, lev, u_vert)

    def _solve_hat_bottom(self, f_bot: np.ndarray) -> np.ndarray:
        """Solve the coarsest trilinear-hat system via SPD pseudoinverse."""
        return solve_hat_bottom(self, f_bot)

    def _apply_hat_smoother(
        self,
        lev: int,
        r_vert: np.ndarray,
        *,
        direction: Literal["forward", "backward", "sym"] = "sym",
        omega: float | None = None,
    ) -> np.ndarray:
        """Apply Jacobi, coupled vertex-sheet-block, or point SymGS smoother."""
        return apply_hat_smoother(
            self, lev, r_vert, direction=direction, omega=omega
        )

    def _apply_hat_fine_smoother(
        self,
        r_tilde_perm: np.ndarray,
        *,
        direction: Literal["forward", "backward", "sym"] = "sym",
        omega: float | None = None,
    ) -> np.ndarray:
        """Apply cheap fine-level Jacobi or sparse point SymGS (zero Schwarz)."""
        return apply_hat_fine_smoother(
            self,
            r_tilde_perm,
            direction=direction,
            omega=omega,
        )

    def _solve_bottom(self, f_bot: np.ndarray) -> np.ndarray:
        """Solve the coarsest bottom-level system via LU or rank-pruned pinv."""
        return solve_bottom(self, f_bot)

    def _apply_coarse_gs_forward(
        self, lev: int, r_lev: np.ndarray, omega: float
    ) -> np.ndarray:
        """Apply forward block Gauss--Seidel ``(D/omega + L)^{-1} r``."""
        return apply_coarse_gs_forward(self, lev, r_lev, omega)

    def _apply_coarse_gs_backward(
        self, lev: int, r_lev: np.ndarray, omega: float
    ) -> np.ndarray:
        """Apply backward block Gauss--Seidel ``(D/omega + U)^{-1} r``."""
        return apply_coarse_gs_backward(self, lev, r_lev, omega)

    def _apply_coarse_smoother(
        self,
        lev: int,
        r_lev: np.ndarray,
        *,
        direction: Literal["forward", "backward", "sym"] = "sym",
        omega: float | None = None,
    ) -> np.ndarray:
        """Apply configured smoother at coarse level ``lev``."""
        return apply_coarse_smoother(
            self,
            lev,
            r_lev,
            direction=direction,
            omega=omega,
        )

    def _apply_leaf_gs_forward(
        self, r_tilde_perm: np.ndarray, omega: float
    ) -> np.ndarray:
        """Apply forward leaf-box block Gauss--Seidel in permuted variables."""
        return apply_leaf_gs_forward(self, r_tilde_perm, omega)

    def _apply_leaf_gs_backward(
        self, r_tilde_perm: np.ndarray, omega: float
    ) -> np.ndarray:
        """Apply backward leaf-box block Gauss--Seidel in permuted variables."""
        return apply_leaf_gs_backward(self, r_tilde_perm, omega)

    def _apply_leaf_smoother(
        self,
        r_tilde_perm: np.ndarray,
        *,
        direction: Literal["forward", "backward", "sym"] = "sym",
        omega: float | None = None,
    ) -> np.ndarray:
        """Apply configured fine-level leaf smoother in scaled permuted variables."""
        return apply_leaf_smoother(
            self,
            r_tilde_perm,
            direction=direction,
            omega=omega,
        )

    def _apply_energy_parent_detail(
        self, lev: int, r_lev: np.ndarray
    ) -> np.ndarray:
        """Apply exact parent-block energy-orthogonal detail smoother
        :math:`A_{\\mathrm{ch}(P)}^{-1} - P_P P_P^T` plus optional cross-parent
        close-gap SPD patches.
        """
        return apply_energy_parent_detail(self, lev, r_lev)

    def _apply_coarse_sym_unit(
        self, lev: int, r_lev: np.ndarray
    ) -> np.ndarray:
        """Apply unit-scaled symmetric coarse smoother for SPD V/W-cycles."""
        return apply_coarse_sym_unit(self, lev, r_lev)

    def _vcycle_coarse(
        self, lev: int, f_lev: np.ndarray, *, n_coarse_calls: int = 1
    ) -> np.ndarray:
        """Recursive V-cycle (``gamma=1``) or W-cycle (``gamma=2``) coarse solve."""
        return vcycle_coarse(self, lev, f_lev, n_coarse_calls=n_coarse_calls)

    def _symmetric_vcycle_coarse(
        self, lev: int, f_lev: np.ndarray, *, n_coarse_calls: int = 1
    ) -> np.ndarray:
        """Strictly SPD multiplicative V-cycle (``gamma=1``) or W-cycle."""
        return symmetric_vcycle_coarse(
            self, lev, f_lev, n_coarse_calls=n_coarse_calls
        )

    def _apply_bpx_scaled_perm(self, r_tilde_perm: np.ndarray) -> np.ndarray:
        """Apply strictly SPD additive BPX in permuted space.

        Supports both :math:`L^2`-orthonormal detail-projected BPX and
        :math:`S_{BB}`-energy-orthonormal BPX (zero overlapping Schwarz).
        """
        return apply_bpx_scaled_perm(self, r_tilde_perm)

    def _hat_vcycle_coarse(
        self, lev: int, f_v: np.ndarray, *, n_coarse_calls: int = 1
    ) -> np.ndarray:
        """Recursive V/W-cycle on conforming trilinear-hat vertex levels."""
        return hat_vcycle_coarse(self, lev, f_v, n_coarse_calls=n_coarse_calls)

    def _hat_symmetric_cycle_coarse(
        self, lev: int, f_v: np.ndarray, *, n_coarse_calls: int = 1
    ) -> np.ndarray:
        """Strictly SPD Lanczos-damped SymV (``gamma=1``) or SymW (``gamma=2``)
        on conforming :math:`H^{+1/2}` trilinear-hat vertex levels.
        """
        return hat_symmetric_cycle_coarse(
            self,
            lev,
            f_v,
            n_coarse_calls=n_coarse_calls,
        )

    def _apply_hat_scaled_perm(self, r_tilde_perm: np.ndarray) -> np.ndarray:
        """Apply :math:`H^{+1/2}`-conforming trilinear-hat preconditioner."""
        return apply_hat_scaled_perm(self, r_tilde_perm)

    def _apply_scaled_perm(self, r_tilde_perm: np.ndarray) -> np.ndarray:
        """Apply preconditioner in scaled leaf-permuted coordinates."""
        return apply_scaled_perm(self, r_tilde_perm)

    def apply_scaled(self, r_tilde: np.ndarray) -> np.ndarray:
        """Apply scaled preconditioner :math:`\\tilde{M}^{-1} \\tilde{r}`.

        Acts directly in the :math:`W^{1/2}`-similarity-scaled space
        :math:`\\tilde{A} = W^{1/2} A W^{-1/2}` so that ``apply_scaled`` is
        strictly Euclidean SPD whenever ``cycle in ("bpx", "symmetric_vcycle")``
        and :math:`\\tilde{A}` is SPD.
        """
        t0 = time.perf_counter()
        vec = np.asarray(r_tilde).reshape(self.n_fine_dofs)
        is_cplx = self.is_complex or bool(np.iscomplexobj(vec))
        dt = np.complex128 if is_cplx else np.float64
        v_in = vec.astype(dt, copy=False)
        z_tilde_perm = self._apply_scaled_perm(v_in[self._dof_perm])
        out = z_tilde_perm[self._dof_inv_perm]
        self.total_apply_ms += (time.perf_counter() - t0) * 1e3
        self.n_applies += 1
        return out

    def apply_galerkin(self, r_gal: np.ndarray) -> np.ndarray:
        """Apply Euclidean-SPD Galerkin preconditioner
        :math:`W^{-1/2} \\tilde{M}^{-1} W^{-1/2} r`.
        """
        t0 = time.perf_counter()
        vec = np.asarray(r_gal).reshape(self.n_fine_dofs)
        is_cplx = self.is_complex or bool(np.iscomplexobj(vec))
        dt = np.complex128 if is_cplx else np.float64
        v_in = vec.astype(dt, copy=False)
        r_tilde_perm = (self._inv_sqrt_w * v_in)[self._dof_perm]
        z_tilde_perm = self._apply_scaled_perm(r_tilde_perm)
        out = self._inv_sqrt_w * z_tilde_perm[self._dof_inv_perm]
        self.total_apply_ms += (time.perf_counter() - t0) * 1e3
        self.n_applies += 1
        return out

    def apply(self, r: np.ndarray) -> np.ndarray:
        """Apply the octree BIE multigrid preconditioner :math:`M^{-1} r`.

        Parameters
        ----------
        r:
            Residual vector of length ``n_fine_dofs``.

        Returns
        -------
        np.ndarray
            Preconditioned vector :math:`M^{-1} r` of length ``n_fine_dofs``.
        """
        t0 = time.perf_counter()
        vec = np.asarray(r).reshape(self.n_fine_dofs)
        is_cplx = self.is_complex or bool(np.iscomplexobj(vec))
        dt = np.complex128 if is_cplx else np.float64
        v_in = vec.astype(dt, copy=False)

        r_tilde_perm = (self._sqrt_w * v_in)[self._dof_perm]
        z_tilde_perm = self._apply_scaled_perm(r_tilde_perm)
        out = self._inv_sqrt_w * z_tilde_perm[self._dof_inv_perm]
        self.total_apply_ms += (time.perf_counter() - t0) * 1e3
        self.n_applies += 1
        return out

    def verify_symmetry(self, n_probes: int = 8, seed: int = 0) -> float:
        """Estimate relative symmetry error of :math:`\\tilde{M}^{-1}`.

        Evaluates exact Frobenius norm when ``n_fine_dofs <= 256`` and
        randomized bilinear form checks ``|x^T M^{-1} y - y^T M^{-1} x|``
        otherwise.
        """
        return verify_symmetry(self, n_probes, seed)

    def verify_energy_orthonormality(self) -> float:
        """Return max ``||Q_B^T S_{BB} Q_B - I||_inf`` across all leaf boxes."""
        return verify_energy_orthonormality(self)

    def verify_orthonormality(self) -> float:
        """Return basis-condition error across all transfer levels.

        Checks ``||R_l P_l - I||_inf`` for :math:`L^2`-orthonormal box bases,
        ``||Q_B^T S_{BB} Q_B - I||_inf`` for ``energy_orthonormal=True``, and
        exact two-scale partition of unity ``||P_l 1 - 1||_inf`` for
        ``basis="trilinear_hat"``.
        """
        return verify_orthonormality(self)

    def verify_galerkin_nesting(self, seed: int = 0) -> float:
        """Verify ``A_{l+1} u == R_l A_l P_l u`` across all coarse levels."""
        return verify_galerkin_nesting(self, seed)

    @classmethod
    def _assemble_from_leaf_near_blocks(
        cls,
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
        t_tree_ms: float,
        leaf_near_builder: Callable[
            [
                OccupiedBoxTree,
                list[np.ndarray],
                np.ndarray,
                np.ndarray,
                int,
                np.dtype[Any],
            ],
            tuple[
                np.ndarray,
                list[np.ndarray],
                dict[tuple[int, int], np.ndarray] | None,
                bool,
            ],
        ],
        is_complex: bool,
        r_rcip_leaf_blocks: list[np.ndarray] | None = None,
        exact_galerkin_matrix: np.ndarray | None = None,
        fine_matvec: Callable[[np.ndarray], np.ndarray] | None = None,
        leaf_hypersingular_curl_builder: Callable[
            [
                OccupiedBoxTree,
                list[np.ndarray],
                tuple[tuple[int, ...], ...],
                int,
                float,
            ],
            tuple[np.ndarray, list[np.ndarray], float],
        ]
        | None = None,
        rank1_stab_vec: np.ndarray | None = None,
        rank1_stab_alpha: float = 0.0,
        leaf_far_pair_eval: Callable[[int, int], np.ndarray] | None = None,
        leaf_pair_norms_getter: Callable[[], np.ndarray | None] | None = None,
        eff_max_bottom_dofs: int | None = None,
        fine_near_csr: sps.csr_matrix | None = None,
        node_elem: np.ndarray | None = None,
        element_neighbors: Sequence[Sequence[int]] | None = None,
        node_neighbors: Sequence[Sequence[int]] | None = None,
        surface_component_ids: np.ndarray | None = None,
    ) -> OctreeBIEMultigrid:
        """Build the complete multilevel orthonormal or trilinear-hat hierarchy."""
        return assemble_from_leaf_near_blocks(
            cls,
            nodes=nodes,
            normals=normals,
            weights=weights,
            spec=spec,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            config=config,
            tree=tree,
            t_tree_ms=t_tree_ms,
            leaf_near_builder=leaf_near_builder,
            is_complex=is_complex,
            r_rcip_leaf_blocks=r_rcip_leaf_blocks,
            exact_galerkin_matrix=exact_galerkin_matrix,
            fine_matvec=fine_matvec,
            leaf_hypersingular_curl_builder=leaf_hypersingular_curl_builder,
            rank1_stab_vec=rank1_stab_vec,
            rank1_stab_alpha=rank1_stab_alpha,
            leaf_far_pair_eval=leaf_far_pair_eval,
            leaf_pair_norms_getter=leaf_pair_norms_getter,
            eff_max_bottom_dofs=eff_max_bottom_dofs,
            fine_near_csr=fine_near_csr,
            node_elem=node_elem,
            element_neighbors=element_neighbors,
            node_neighbors=node_neighbors,
            surface_component_ids=surface_component_ids,
        )

    @classmethod
    def from_compressed_bbq(
        cls,
        *,
        alpha: complex | float = -0.5,
        op_dl: CompressedBBQOperator | None = None,
        beta: complex | float = 1.0,
        op_sl: CompressedBBQOperator | None = None,
        gamma: complex | float = 0.0,
        config: OctreeMultigridConfig | None = None,
        fine_matvec: Callable[[np.ndarray], np.ndarray] | None = None,
        surface_component_ids: np.ndarray | None = None,
    ) -> OctreeBIEMultigrid:
        """Build :class:`OctreeBIEMultigrid` from a compressed BBQ operator.

        Requires zero coarse surface remeshing: operates solely on the fine
        quadrature nodes, normals, weights, and local near-field blocks of
        :class:`~volumential.fmm.compressed_bbq.CompressedBBQOperator`.
        """
        return build_from_compressed_bbq(
            cls,
            alpha=alpha,
            op_dl=op_dl,
            beta=beta,
            op_sl=op_sl,
            gamma=gamma,
            config=config,
            fine_matvec=fine_matvec,
            surface_component_ids=surface_component_ids,
        )

    @classmethod
    def from_element_operator(
        cls,
        *,
        nodes: np.ndarray,
        normals: np.ndarray,
        weights: np.ndarray,
        spec: MultigridKernelSpec,
        alpha: complex | float,
        beta: complex | float,
        gamma: complex | float,
        element_offsets: np.ndarray,
        self_blocks: Sequence[np.ndarray],
        near_blocks: dict[tuple[int, int], np.ndarray],
        config: OctreeMultigridConfig | None = None,
        fine_matvec: Callable[[np.ndarray], np.ndarray] | None = None,
        delta_near_bsr: sps.bsr_matrix | None = None,
        element_neighbors: Sequence[Sequence[int]] | None = None,
        surface_component_ids: np.ndarray | None = None,
    ) -> OctreeBIEMultigrid:
        """Build :class:`OctreeBIEMultigrid` from any element-based BIE operator.

        Works identically for unstructured triangular meshes, anisotropic
        quad-patch operators, or arbitrary element discretizations without any
        surface remeshing.
        """
        return build_from_element_operator(
            cls,
            nodes=nodes,
            normals=normals,
            weights=weights,
            spec=spec,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            element_offsets=element_offsets,
            self_blocks=self_blocks,
            near_blocks=near_blocks,
            config=config,
            fine_matvec=fine_matvec,
            delta_near_bsr=delta_near_bsr,
            element_neighbors=element_neighbors,
            surface_component_ids=surface_component_ids,
        )

    @classmethod
    def from_matrix(
        cls,
        matrix: np.ndarray,
        *,
        nodes: np.ndarray,
        normals: np.ndarray | None = None,
        weights: np.ndarray | None = None,
        spec: MultigridKernelSpec | None = None,
        alpha: complex | float = 1.0,
        beta: complex | float = 1.0,
        gamma: complex | float = 0.0,
        config: OctreeMultigridConfig | None = None,
        r_rcip_blocks: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
        element_offsets: np.ndarray | None = None,
        element_neighbors: Sequence[Sequence[int]] | None = None,
        node_neighbors: Sequence[Sequence[int]] | None = None,
        surface_component_ids: np.ndarray | None = None,
    ) -> OctreeBIEMultigrid:
        """Build :class:`OctreeBIEMultigrid` from an explicit BIE matrix.

        Supports both uncompressed graded BIE matrices and RCIP-compressed
        operators :math:`I + K_{\\circ} R_{\\mathrm{RCIP}}` in 2D and 3D.
        """
        return build_from_matrix(
            cls,
            matrix,
            nodes=nodes,
            normals=normals,
            weights=weights,
            spec=spec,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            config=config,
            r_rcip_blocks=r_rcip_blocks,
            element_offsets=element_offsets,
            element_neighbors=element_neighbors,
            node_neighbors=node_neighbors,
            surface_component_ids=surface_component_ids,
        )

    @classmethod
    def from_vector_element_operator(
        cls,
        *,
        nodes: np.ndarray,
        normals: np.ndarray,
        weights: np.ndarray,
        spec: MultigridKernelSpec,
        alpha: float,
        beta: float,
        gamma: float,
        element_offsets: np.ndarray,
        self_blocks: Sequence[np.ndarray],
        near_blocks: dict[tuple[int, int], np.ndarray],
        config: OctreeMultigridConfig | None = None,
        fine_matvec: Callable[[np.ndarray], np.ndarray] | None = None,
        delta_near_bsr: sps.bsr_matrix | None = None,
        element_neighbors: Sequence[Sequence[int]] | None = None,
        surface_component_ids: np.ndarray | None = None,
        rank1_normal_alpha: float = 0.0,
        rank1_normal_vecs: np.ndarray | None = None,
    ) -> OctreeBIEMultigrid:
        """Build :class:`OctreeBIEMultigrid` for a 3D coupled vector PDE system.

        Supports 3D Stokes (Stokeslet SLP and Stresslet DLP with optional
        rank-1 normal stabilization/completion) and 3D Navier linear elasticity
        (Kelvinlet SLP and Traction DLP) using block-``3x3`` coupled DOFs per
        node and component-replicated orthonormal bases :math:`I_3 \\otimes Q_B`
        (or coupled :math:`S_{BB}`-Cholesky energy-orthonormal bases when
        ``energy_orthonormal=True``).
        """
        return build_from_vector_element_operator(
            cls,
            nodes=nodes,
            normals=normals,
            weights=weights,
            spec=spec,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            element_offsets=element_offsets,
            self_blocks=self_blocks,
            near_blocks=near_blocks,
            config=config,
            fine_matvec=fine_matvec,
            delta_near_bsr=delta_near_bsr,
            element_neighbors=element_neighbors,
            surface_component_ids=surface_component_ids,
            rank1_normal_alpha=rank1_normal_alpha,
            rank1_normal_vecs=rank1_normal_vecs,
        )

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
        """Build :class:`OctreeBIEMultigrid` using ONE fixed zero-knob rule.

        Automatically detects the pseudodifferential operator order
        :math:`2s \\in \\{-1, 0, +1\\}` from ``op`` (unless explicitly given in
        ``operator_order``), selects the deterministic configuration from
        :func:`auto_multigrid_config`, and constructs the multilevel
        preconditioner without any per-geometry or per-PDE hand tuning.

        Parameters
        ----------
        op:
            Any supported BIE operator (:class:`TriangularSurfaceBIEOperator`,
            :class:`TriangularHypersingularBIEOperator`,
            :class:`TriangularVectorSurfaceBIEOperator`,
            :class:`AnisotropicPatchBIEOperator`, or
            :class:`~volumential.fmm.fast_surface_bie.CompiledSurfaceBIEOperator`).
        operator_order:
            Optional explicit operator order override in ``{-1, 0, +1}``.
        n_threads:
            OpenMP thread count (``0`` uses runtime default).
        use_compiled_c:
            Enable compiled C99+OpenMP leaf setup kernels when available.
        poly_degree:
            Polynomial basis degree for ``box_legendre`` orders (default ``2``).
        max_leaf_nodes:
            Target fine nodes per occupied leaf box (default ``64``).
        max_bottom_dofs:
            Bottom dense LU/pinv DOF cap (default ``512``).
        min_coarse_levels:
            Minimum coarse box levels (default ``2``).
        """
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

        n_nodes_op = int(
            getattr(op, "n_nodes", getattr(op, "n_dofs", 1024))
        )
        n_comp_op = int(
            getattr(getattr(op, "spec", None), "n_components", 1)
        )
        est_leaf_boxes = max(1, n_nodes_op // max(max_leaf_nodes, 2))
        est_r_box = 6 * n_comp_op
        est_levs = max(
            int(min_coarse_levels),
            1
            + max(
                0,
                math.ceil(
                    math.log(
                        max(
                            1.0,
                            (est_leaf_boxes * est_r_box)
                            / max(float(max_bottom_dofs), 1.0),
                        )
                    )
                    / math.log(4.0)
                ),
            ),
        )
        spec_op = getattr(op, "spec", None)
        fam_op = getattr(spec_op, "family", "")
        is_non_normal = bool(
            getattr(op, "is_complex", False)
            or fam_op in ("helmholtz", "stokes", "navier_elasticity")
        )
        cfg = auto_multigrid_config(
            order,
            n_levels_est=est_levs,
            is_non_normal=is_non_normal,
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
