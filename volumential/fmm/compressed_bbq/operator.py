# SPDX-License-Identifier: MIT
"""Compressed BBQ 3D surface layer-potential operator."""

from __future__ import annotations

import math
import time
from typing import Literal

import numpy as np

from volumential.fmm.compressed_bbq._off_surface import (
    _build_local_ball_impl,
    _evaluate_off_surface_impl,
    _safe_ball_radius_impl,
)
from volumential.fmm.compressed_bbq._touching_full import (
    _build_touching_block_full_dense_svd_impl,
    _build_touching_block_proxy_row_id_full_impl,
)
from volumential.fmm.compressed_bbq._touching_windowed import (
    _build_touching_block_proxy_row_id_impl,
    _recompress_stokeslet_factored_impl,
)
from volumential.fmm.compressed_bbq.compression import (
    CompressedBlock,
    _build_self_patch_blocks,
    _compute_panel_corners,
    _quadrature_orders_for_tol,
    classify_panel_pair,
)
from volumential.fmm.compressed_bbq.config import (
    ApplyExecutionCounters,
    BBQCostMetrics,
    CompressedBBQConfig,
    PairClassStats,
    _build_upsampling_table,
    estimate_smooth_far_field_fmm_cost,
)
from volumential.fmm.compressed_bbq.expansions import LocalBallExpansion
from volumential.fmm.compressed_bbq.geometry import IntrinsicPatchSurface
from volumential.fmm.compressed_bbq.kernels import (
    PairKind,
    eval_windowed_kernel,
)


class CompressedBBQOperator:
    """Compressed Local-Ball Expansion (BBQ) 3D surface layer-potential solver.

    Combines intrinsic :math:`(u, v)` patch charts, direct full-kernel or
    Windowed-DMK Proxy-Ring Row-ID touching compression (with exact dense
    break-even fallback and full four-component cost accounting), and analytic
    local-ball PDE expansions for :math:`O(1)` close off-surface evaluation
    across Laplace, Yukawa, Helmholtz, and 3D Stokeslet kernels.
    """

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        config: CompressedBBQConfig | None = None,
    ) -> None:
        self.surface = surface
        self.config = CompressedBBQConfig() if config is None else config
        self.spec = self.config.kernel
        self._bbq_order = (
            int(self.config.bbq_order)
            if self.config.bbq_order is not None
            else (14 if self.config.tol <= 5e-8 else 12)
        )

        t0 = time.perf_counter()
        n_rad_s, n_ang_s, n_sinh_n, sinh_pw, bw_mult = (
            _quadrature_orders_for_tol(self.config.tol)
        )
        n_rad_s = max(n_rad_s, surface.quad_order + 1)
        aniso = surface.metric_anisotropy
        psi_pw = min(2.4, max(1.0, 2.6 / max(aniso, 1.0)))
        if aniso > 1.7:
            n_ang_s = max(n_ang_s, 13)
        self._n_rad_s = n_rad_s
        self._n_ang_s = n_ang_s
        self._n_sinh_n = max(n_sinh_n, surface.quad_order)
        self._sinh_pw = min(sinh_pw, 2.0 if aniso > 1.5 else sinh_pw)

        # Anisotropy-safe sigma so r_supp never leaks past small 1-ring patches
        h_eff = min(surface.mean_panel_h, 1.35 * surface.min_panel_h)
        self.sigma: float | None = (
            float(self.config.sigma_ratio * h_eff)
            if self.config.windowed_dmk
            else None
        )
        beta_cut = math.sqrt(-math.log(max(0.05 * self.config.tol, 1e-16))) + 0.35
        self._r_supp = (
            beta_cut * self.sigma if self.sigma is not None else float("inf")
        )

        c_dist = np.linalg.norm(
            surface.panel_centers[:, None, :]
            - surface.panel_centers[None, :, :],
            axis=-1,
        )
        self._panel_corners = _compute_panel_corners(surface)
        mid_factor = 0.85

        # Build near, mid, and far panel lists
        near_lists: list[tuple[int, ...]] = []
        mid_lists: list[tuple[int, ...]] = []
        far_lists: list[tuple[int, ...]] = []
        for i in range(surface.n_panels):
            cur = set(surface.touching_neighbors[i])
            if self.config.windowed_dmk:
                cand = np.flatnonzero(
                    c_dist[i]
                    <= surface.panel_radii[i]
                    + surface.panel_radii
                    + self._r_supp
                    + 0.05 * surface.max_panel_h
                )
                for j_np in cand:
                    j = int(j_np)
                    if j == i or j in cur:
                        continue
                    d_min = float(
                        np.min(
                            np.linalg.norm(
                                surface.panel_nodes[i][:, None, :]
                                - surface.panel_nodes[j][None, :, :],
                                axis=-1,
                            )
                        )
                    )
                    if d_min <= self._r_supp + 0.05 * surface.max_panel_h:
                        cur.add(j)
                near_set_i = {i, *cur}
                far_mask = np.ones(surface.n_panels, dtype=bool)
                far_mask[list(near_set_i)] = False
                mid_mask = far_mask & (
                    c_dist[i]
                    <= mid_factor
                    * (surface.panel_radii[i] + surface.panel_radii)
                )
                near_lists.append(tuple(sorted(cur)))
                mid_lists.append(tuple(int(k) for k in np.flatnonzero(mid_mask)))
                far_lists.append(
                    tuple(int(k) for k in np.flatnonzero(far_mask & ~mid_mask))
                )
            else:
                # Direct G_full mode: fold close non-touching panels
                # (d <= 0.85*(R_i + R_j)) directly into compressed near_blocks
                # so apply_far() has ZERO upsampling and matches List-2+ FMM!
                close_non_touch = np.flatnonzero(
                    c_dist[i]
                    <= mid_factor
                    * (surface.panel_radii[i] + surface.panel_radii)
                )
                for j_np in close_non_touch:
                    j = int(j_np)
                    if j != i:
                        cur.add(j)
                near_set_i = {i, *cur}
                far_mask = np.ones(surface.n_panels, dtype=bool)
                far_mask[list(near_set_i)] = False
                near_lists.append(tuple(sorted(cur)))
                mid_lists.append(())
                far_lists.append(
                    tuple(int(k) for k in np.flatnonzero(far_mask))
                )

        self._near_neighbors: tuple[tuple[int, ...], ...] = tuple(near_lists)
        self._mid_neighbors: tuple[tuple[int, ...], ...] = tuple(mid_lists)
        self._far_neighbors: tuple[tuple[int, ...], ...] = tuple(far_lists)
        n_mid_pairs = sum(len(m) for m in self._mid_neighbors)

        # Upsampling tables: build ONLY what apply_far() / setup actually uses
        upsample_setup_flops = 0
        upsample_storage_scalars = 0
        self._q_up = 0
        self._up_1d: np.ndarray | None = None
        self._up_nodes: np.ndarray | None = None
        self._up_normals: np.ndarray | None = None
        self._up_weights: np.ndarray | None = None
        self._up_l2d: np.ndarray | None = None

        self._q_mid = 0
        self._mid_1d: np.ndarray | None = None
        self._mid_nodes: np.ndarray | None = None
        self._mid_normals: np.ndarray | None = None
        self._mid_weights: np.ndarray | None = None

        if self.config.windowed_dmk:
            assert self.sigma is not None
            max_span = surface.max_panel_h
            q_bw = math.ceil(bw_mult * max_span / self.sigma)
            q_up_raw = max(q_bw, surface.quad_order + 8)
            self._q_up = q_up_raw + (q_up_raw % 2)
            retain_l2d = self.config.setup_mode == "full_dense_svd"
            (
                self._up_1d,
                self._up_nodes,
                self._up_normals,
                self._up_weights,
                self._up_l2d,
                up_set_fl,
                up_stor,
            ) = _build_upsampling_table(
                surface, self._q_up, retain_l2d=retain_l2d
            )
            upsample_setup_flops += up_set_fl
            upsample_storage_scalars += up_stor

            if n_mid_pairs > 0:
                q_mid_raw = surface.quad_order + (
                    6 if self.config.tol <= 5e-8 else 4
                )
                self._q_mid = q_mid_raw + (q_mid_raw % 2)
                (
                    self._mid_1d,
                    self._mid_nodes,
                    self._mid_normals,
                    self._mid_weights,
                    _,
                    mid_set_fl,
                    mid_stor,
                ) = _build_upsampling_table(
                    surface, self._q_mid, retain_l2d=False
                )
                upsample_setup_flops += mid_set_fl
                upsample_storage_scalars += mid_stor

        near_part: Literal["full", "short"] = (
            "short" if self.config.windowed_dmk else "full"
        )
        self._near_part = near_part

        # 1. Dense self-patch blocks
        if self.config.windowed_dmk:
            assert self._up_nodes is not None
            assert self._up_normals is not None
            assert self._up_weights is not None
            assert self._up_1d is not None
            up_self_arg: tuple[
                np.ndarray, np.ndarray, np.ndarray, np.ndarray
            ] | None = (
                self._up_nodes,
                self._up_normals,
                self._up_weights,
                self._up_1d,
            )
        else:
            up_self_arg = None

        self.self_blocks, self_quad_evals, self_setup_flops = (
            _build_self_patch_blocks(
                surface,
                self.spec,
                part=near_part,
                sigma=self.sigma,
                n_rad=self._n_rad_s,
                n_ang=self._n_ang_s,
                psi_panel_width=psi_pw,
                up_self=up_self_arg,
            )
        )
        self._avg_self_quad_per_node = float(self_quad_evals) / max(
            surface.n_nodes, 1
        )

        # Reference norm per patch for relative truncation
        op_scale_floor = (
            0.5 if self.spec.is_double else 0.25 * surface.mean_panel_h
        )
        if self.spec.is_stokeslet:
            patch_norms = np.array(
                [
                    max(
                        float(np.linalg.norm(self.self_blocks[i, 0], 2)),
                        op_scale_floor,
                    )
                    for i in range(surface.n_panels)
                ],
                dtype=np.float64,
            )
        else:
            patch_norms = np.array(
                [
                    max(
                        float(np.linalg.norm(self.self_blocks[i], 2)),
                        op_scale_floor,
                    )
                    for i in range(surface.n_panels)
                ],
                dtype=np.float64,
            )

        # 2. Compressed touching / near-neighbor blocks + per-class diagnostics
        blocks: list[CompressedBlock] = []
        nbr_setup_flops = 0
        skel_rows_counts: list[int] = []
        n_near_pairs = 0
        gu_q, gv_q = np.meshgrid(surface.gl_x, surface.gl_x, indexing="ij")
        u_nod = gu_q.ravel()
        v_nod = gv_q.ravel()

        pair_records: list[
            tuple[PairKind, list[CompressedBlock], int]
        ] = []

        for i in range(surface.n_panels):
            pts_i = surface.panel_nodes[i]
            ref_nrm = max(float(patch_norms[i]), 1e-15)
            for j in self._near_neighbors[i]:
                n_near_pairs += 1
                p_kind = classify_panel_pair(
                    surface, i, j, panel_corners=self._panel_corners
                )
                if self.config.setup_mode == "proxy_row_id":
                    if self.config.windowed_dmk:
                        blk, p_flops, n_sk_eval = (
                            self._build_touching_block_proxy_row_id(
                                i,
                                j,
                                pts_i,
                                ref_nrm,
                                u_nod,
                                v_nod,
                                pair_kind=p_kind,
                            )
                        )
                        pair_blks = [blk] if blk.rank > 0 else []
                    else:
                        pair_blks, p_flops, n_sk_eval = (
                            self._build_touching_block_proxy_row_id_full(
                                i,
                                j,
                                pts_i,
                                ref_nrm,
                                pair_kind=p_kind,
                            )
                        )
                else:
                    blk, p_flops, n_sk_eval = (
                        self._build_touching_block_full_dense_svd(
                            i, j, pts_i, ref_nrm, pair_kind=p_kind
                        )
                    )
                    pair_blks = [blk] if blk.rank > 0 else []
                nbr_setup_flops += p_flops
                skel_rows_counts.append(n_sk_eval)
                blocks.extend(pair_blks)
                pair_records.append((p_kind, pair_blks, p_flops))

        self.near_blocks: tuple[CompressedBlock, ...] = tuple(blocks)

        # 3. Smooth far-field FMM cost (List 2+, honestly counted in total)
        self.far_fmm_cost = estimate_smooth_far_field_fmm_cost(
            surface, self.spec, self.config.tol
        )

        # 4. Exact 4-component storage and FLOP accounting
        n_b = surface.n_b
        n_p = surface.n_panels
        vec_is_cplx = self.spec.is_complex
        mat_near_cplx = self.spec.is_complex and (near_part == "full")
        c_mult_stor = 2 if mat_near_cplx else 1
        stokes_stor = 6 if self.spec.is_stokeslet else 1
        self_stor = n_p * stokes_stor * c_mult_stor * n_b * n_b
        nbr_stor = sum(b.storage_scalars for b in self.near_blocks)
        near_stor = self_stor + nbr_stor + upsample_storage_scalars
        tot_stor = near_stor + self.far_fmm_cost.storage_scalars

        # Component 1: near_short_apply (actual apply_near() matvec FLOPs)
        c_self_mv = (
            4 if mat_near_cplx else (2 if vec_is_cplx else 1)
        )
        stokes_flop = 18 if self.spec.is_stokeslet else 2
        self_apply_flops = n_p * stokes_flop * c_self_mv * n_b * n_b
        nbr_apply_flops = sum(
            b.apply_flops_for_vector(vector_is_complex=vec_is_cplx)
            for b in self.near_blocks
        )
        near_short_apply_flops = int(self_apply_flops + nbr_apply_flops)

        # Component 2: near_long_upsampled_apply (G_long on near_set in apply_far)
        c_ker_long = (
            28
            if self.spec.is_stokeslet
            else (24 if self.spec.is_complex else 18)
        )
        c_ker_full = c_ker_long
        c_vec_up = 3 if self.spec.is_stokeslet else (2 if vec_is_cplx else 1)
        mv_mult_far = (
            18
            if self.spec.is_stokeslet
            else (8 if self.spec.is_complex else 2)
        )
        upsample_long_flops = 0
        near_long_kernel_evals = 0
        near_long_matvec_flops = 0
        near_long_upsampled_apply_flops = 0
        if self.config.windowed_dmk:
            q = surface.quad_order
            m_up = self._q_up * self._q_up
            upsample_long_flops = int(
                n_p * 2 * q * self._q_up * (q + self._q_up) * c_vec_up
            )
            near_long_kernel_evals = int((n_p + n_near_pairs) * n_b * m_up)
            near_long_matvec_flops = int(near_long_kernel_evals * mv_mult_far)
            near_long_upsampled_apply_flops = int(
                upsample_long_flops
                + near_long_kernel_evals * c_ker_long
                + near_long_matvec_flops
            )

        # Component 3: mid_upsampled_apply (mid_idx panels in apply_far)
        upsample_mid_flops = 0
        mid_upsampled_kernel_evals = 0
        mid_upsampled_matvec_flops = 0
        mid_upsampled_apply_flops = 0
        if n_mid_pairs > 0:
            q = surface.quad_order
            m_mid = self._q_mid * self._q_mid
            upsample_mid_flops = int(
                n_p * 2 * q * self._q_mid * (q + self._q_mid) * c_vec_up
            )
            mid_upsampled_kernel_evals = int(n_mid_pairs * n_b * m_mid)
            mid_upsampled_matvec_flops = int(
                mid_upsampled_kernel_evals * mv_mult_far
            )
            mid_upsampled_apply_flops = int(
                upsample_mid_flops
                + mid_upsampled_kernel_evals * c_ker_full
                + mid_upsampled_matvec_flops
            )

        upsample_density_apply_flops = int(
            upsample_long_flops + upsample_mid_flops
        )

        # Component 4: far_list2_fmm_apply (shared List-2+ FMM)
        far_list2_fmm_apply_flops = int(self.far_fmm_cost.apply_flops)

        near_apply = int(
            near_short_apply_flops + near_long_upsampled_apply_flops
        )
        far_apply = int(
            mid_upsampled_apply_flops + far_list2_fmm_apply_flops
        )
        tot_apply = int(near_apply + far_apply)

        tot_setup = int(
            self_setup_flops
            + nbr_setup_flops
            + upsample_setup_flops
            + self.far_fmm_cost.setup_flops
        )

        # Per-pair-class breakdown (edge_sharing, vertex_sharing, near_non_touching)
        dense_pair_stor = stokes_stor * c_mult_stor * n_b * n_b
        class_stats_list: list[PairClassStats] = []
        for pk in ("edge_sharing", "vertex_sharing", "near_non_touching"):
            recs = [r for r in pair_records if r[0] == pk]
            if not recs:
                continue
            n_cls = len(recs)
            cls_ranks: list[int] = []
            n_comp = 0
            n_dense_fb = 0
            cls_stor = 0
            cls_apply = 0
            cls_setup = 0
            for _, p_blks, p_fl in recs:
                cls_setup += p_fl
                if not p_blks:
                    cls_ranks.append(0)
                    n_comp += 1
                    continue
                b_stor = sum(b.storage_scalars for b in p_blks)
                b_apply = sum(
                    b.apply_flops_for_vector(vector_is_complex=vec_is_cplx)
                    for b in p_blks
                )
                cls_stor += b_stor
                cls_apply += b_apply
                cls_ranks.append(sum(b.rank for b in p_blks))
                if len(p_blks) == 1 and p_blks[0].is_dense_active:
                    n_dense_fb += 1
                else:
                    n_comp += 1
            dense_eq = n_cls * dense_pair_stor
            class_stats_list.append(
                PairClassStats(
                    pair_kind=pk,
                    n_pairs=n_cls,
                    n_compressed_pairs=n_comp,
                    n_dense_fallback_pairs=n_dense_fb,
                    mean_rank=float(np.mean(cls_ranks)),
                    median_rank=float(np.median(cls_ranks)),
                    max_rank=int(np.max(cls_ranks)),
                    storage_scalars=int(cls_stor),
                    dense_equivalent_scalars=int(dense_eq),
                    compression_ratio=float(cls_stor) / max(dense_eq, 1),
                    apply_flops=int(cls_apply),
                    setup_flops=int(cls_setup),
                )
            )

        setup_ms = (time.perf_counter() - t0) * 1e3

        pair_ranks = [
            sum(b.rank for b in p_blks) for _, p_blks, _ in pair_records if p_blks
        ]
        mean_r = float(np.mean(pair_ranks)) if pair_ranks else 0.0
        max_r = int(np.max(pair_ranks)) if pair_ranks else 0
        mean_sk = (
            float(np.mean(skel_rows_counts)) if skel_rows_counts else 0.0
        )

        self.cost_metrics = BBQCostMetrics(
            n_panels=n_p,
            quad_order=surface.quad_order,
            n_b=n_b,
            n_near_pairs=n_near_pairs,
            mean_rank=mean_r,
            max_rank=max_r,
            mean_skel_rows_evaluated=mean_sk,
            self_storage_scalars=self_stor,
            nbr_storage_scalars=nbr_stor,
            near_storage_scalars=near_stor,
            far_storage_scalars=self.far_fmm_cost.storage_scalars,
            total_storage_scalars=tot_stor,
            near_apply_flops=near_apply,
            far_apply_flops=far_apply,
            total_apply_flops=tot_apply,
            self_setup_flops=self_setup_flops,
            nbr_setup_flops=nbr_setup_flops,
            far_setup_flops=self.far_fmm_cost.setup_flops,
            total_setup_flops=tot_setup,
            setup_ms=setup_ms,
            windowed_dmk=self.config.windowed_dmk,
            q_up_long=self._q_up,
            q_mid=self._q_mid,
            n_mid_pairs=n_mid_pairs,
            near_short_apply_flops=near_short_apply_flops,
            near_long_upsampled_apply_flops=near_long_upsampled_apply_flops,
            near_long_kernel_evals=near_long_kernel_evals,
            near_long_matvec_flops=near_long_matvec_flops,
            mid_upsampled_apply_flops=mid_upsampled_apply_flops,
            mid_upsampled_kernel_evals=mid_upsampled_kernel_evals,
            mid_upsampled_matvec_flops=mid_upsampled_matvec_flops,
            upsample_density_apply_flops=upsample_density_apply_flops,
            far_list2_fmm_apply_flops=far_list2_fmm_apply_flops,
            upsample_storage_scalars=upsample_storage_scalars,
            upsample_setup_flops=upsample_setup_flops,
            pair_class_stats=tuple(class_stats_list),
        )

        # Runtime execution counters & wall-time diagnostics updated per apply
        self.last_near_counters = ApplyExecutionCounters()
        self.last_far_counters = ApplyExecutionCounters()
        self.last_apply_counters = ApplyExecutionCounters()
        self.last_near_apply_ms: float = 0.0
        self.last_far_apply_ms: float = 0.0
        self.last_near_long_apply_ms: float = 0.0
        self.last_mid_apply_ms: float = 0.0
        self.last_far_direct_apply_ms: float = 0.0

        # Lazily allocated off-surface BBQ upsampling table accounting
        # (kept separate from on-surface GMRES cost_metrics unless built)
        self._bbq_q_up: int = self._q_up
        self._bbq_up_1d: np.ndarray | None = self._up_1d
        self._bbq_up_nodes: np.ndarray | None = self._up_nodes
        self._bbq_up_normals: np.ndarray | None = self._up_normals
        self._bbq_up_weights: np.ndarray | None = self._up_weights
        self.off_surface_upsample_setup_flops: int = 0
        self.off_surface_upsample_storage_scalars: int = 0

    def _ensure_off_surface_upsampling(self) -> None:
        """Lazily build moderate panel upsampling for off-surface BBQ balls.

        Reuses the on-surface ``windowed_dmk`` table when present; otherwise
        builds once on demand and records its setup FLOPs and retained storage
        in ``off_surface_upsample_setup_flops`` and
        ``off_surface_upsample_storage_scalars`` without double-counting.
        """
        if self._bbq_up_nodes is not None:
            return
        q_raw = self.surface.quad_order + 8
        q_out = q_raw + (q_raw % 2)
        self._bbq_q_up = q_out
        (
            self._bbq_up_1d,
            self._bbq_up_nodes,
            self._bbq_up_normals,
            self._bbq_up_weights,
            _,
            set_fl,
            stor_sc,
        ) = _build_upsampling_table(self.surface, q_out, retain_l2d=False)
        self.off_surface_upsample_setup_flops = set_fl
        self.off_surface_upsample_storage_scalars = stor_sc

    def _build_touching_block_proxy_row_id(
        self,
        i: int,
        j: int,
        pts_i: np.ndarray,
        ref_nrm: float,
        u_nod: np.ndarray,
        v_nod: np.ndarray,
        *,
        pair_kind: PairKind = "edge_sharing",
    ) -> tuple[CompressedBlock, int, int]:
        """Build compressed touching block via Active-Strip Proxy-Ring Row-ID."""
        return _build_touching_block_proxy_row_id_impl(
            self, i, j, pts_i, ref_nrm, u_nod, v_nod, pair_kind=pair_kind
        )

    def _recompress_stokeslet_factored(
        self,
        p_node: np.ndarray,
        w_6: np.ndarray,
        act_r: np.ndarray,
        act_c: np.ndarray,
        *,
        target_patch: int,
        source_patch: int,
        ref_nrm: float,
        pair_kind: PairKind,
    ) -> tuple[CompressedBlock, int]:
        """Recompress 6-channel Stokeslet factored block with dense break-even."""
        return _recompress_stokeslet_factored_impl(
            self,
            p_node,
            w_6,
            act_r,
            act_c,
            target_patch=target_patch,
            source_patch=source_patch,
            ref_nrm=ref_nrm,
            pair_kind=pair_kind,
        )

    def _build_touching_block_proxy_row_id_full(
        self,
        i: int,
        j: int,
        pts_i: np.ndarray,
        ref_nrm: float,
        *,
        pair_kind: PairKind = "edge_sharing",
    ) -> tuple[list[CompressedBlock], int, int]:
        """Build compressed full-kernel ``G_full`` near-patch block(s)."""
        return _build_touching_block_proxy_row_id_full_impl(
            self, i, j, pts_i, ref_nrm, pair_kind=pair_kind
        )

    def _build_touching_block_full_dense_svd(
        self,
        i: int,
        j: int,
        pts_i: np.ndarray,
        ref_nrm: float,
        *,
        pair_kind: PairKind = "edge_sharing",
    ) -> tuple[CompressedBlock, int, int]:
        """Baseline assembling all active rows before full dense SVD."""
        return _build_touching_block_full_dense_svd_impl(
            self, i, j, pts_i, ref_nrm, pair_kind=pair_kind
        )

    def apply_near(self, density: np.ndarray) -> np.ndarray:
        """Apply only the compressed near-patch operator (self + touching)."""
        t0 = time.perf_counter()
        n_p = self.surface.n_panels
        n_b = self.surface.n_b
        dens = np.asarray(density)
        near_mv_flops = 0

        if self.spec.is_stokeslet:
            f_pan = dens.reshape(n_p, n_b, 3).astype(np.float64, copy=False)
            out = np.zeros((n_p, n_b, 3), dtype=np.float64)
            sb = self.self_blocks
            fx, fy, fz = f_pan[:, :, 0], f_pan[:, :, 1], f_pan[:, :, 2]
            out[:, :, 0] = (
                np.einsum("pab,pb->pa", sb[:, 0], fx)
                + np.einsum("pab,pb->pa", sb[:, 1], fy)
                + np.einsum("pab,pb->pa", sb[:, 2], fz)
            )
            out[:, :, 1] = (
                np.einsum("pab,pb->pa", sb[:, 1], fx)
                + np.einsum("pab,pb->pa", sb[:, 3], fy)
                + np.einsum("pab,pb->pa", sb[:, 4], fz)
            )
            out[:, :, 2] = (
                np.einsum("pab,pb->pa", sb[:, 2], fx)
                + np.einsum("pab,pb->pa", sb[:, 4], fy)
                + np.einsum("pab,pb->pa", sb[:, 5], fz)
            )
            near_mv_flops += n_p * 18 * n_b * n_b
            for blk in self.near_blocks:
                i, j = blk.target_patch, blk.source_patch
                fj = f_pan[j, blk.col_idx]
                m_r = len(blk.row_idx)
                if blk.is_dense_active or blk.v_factor is None:
                    mb = blk.u_factor
                    out[i, blk.row_idx, 0] += (
                        mb[0] @ fj[:, 0] + mb[1] @ fj[:, 1] + mb[2] @ fj[:, 2]
                    )
                    out[i, blk.row_idx, 1] += (
                        mb[1] @ fj[:, 0] + mb[3] @ fj[:, 1] + mb[4] @ fj[:, 2]
                    )
                    out[i, blk.row_idx, 2] += (
                        mb[2] @ fj[:, 0] + mb[4] @ fj[:, 1] + mb[5] @ fj[:, 2]
                    )
                    near_mv_flops += 3 * int(mb.size)
                else:
                    vec = np.concatenate([fj[:, 0], fj[:, 1], fj[:, 2]])
                    z_sk = blk.v_factor @ vec
                    near_mv_flops += 2 * int(blk.v_factor.size)
                    if blk.skel_rows is not None and blk.rest_rows is not None:
                        res = np.empty(3 * m_r, dtype=np.float64)
                        res[blk.skel_rows] = z_sk
                        if len(blk.rest_rows) > 0:
                            res[blk.rest_rows] = blk.u_factor @ z_sk
                            near_mv_flops += 2 * int(blk.u_factor.size)
                    else:
                        res = blk.u_factor @ z_sk
                        near_mv_flops += 2 * int(blk.u_factor.size)
                    out[i, blk.row_idx, 0] += res[0:m_r]
                    out[i, blk.row_idx, 1] += res[m_r : 2 * m_r]
                    out[i, blk.row_idx, 2] += res[2 * m_r : 3 * m_r]
            self.last_near_counters = ApplyExecutionCounters(
                near_short_matvec_flops=near_mv_flops
            )
            self.last_near_apply_ms = (time.perf_counter() - t0) * 1e3
            return out.reshape(n_p * n_b, 3)

        vec_cplx = bool(np.iscomplexobj(dens))
        self_cplx = bool(np.iscomplexobj(self.self_blocks))
        is_cplx = vec_cplx or self_cplx
        dt = np.complex128 if is_cplx else np.float64
        s_pan = dens.reshape(n_p, n_b).astype(dt, copy=False)

        if self.config.use_native_c and (not is_cplx):
            from volumential._runtime.native_c_backend import (
                native_c_available,
            )

            if native_c_available():
                from volumential.fmm.unified_boxcode.kernels import (
                    compile_dense_gemm_c,
                )

                gemm_c = compile_dense_gemm_c("float64")
                out_s = np.empty((n_p, n_b), dtype=np.float64)
                for p in range(n_p):
                    y_col = np.empty((n_b, 1), dtype=np.float64)
                    gemm_c(
                        self.self_blocks[p],
                        np.ascontiguousarray(s_pan[p, :, None]),
                        y_col,
                    )
                    out_s[p] = y_col[:, 0]
            else:
                out_s = np.einsum("pab,pb->pa", self.self_blocks, s_pan).astype(
                    dt, copy=False
                )
        else:
            out_s = np.einsum("pab,pb->pa", self.self_blocks, s_pan).astype(
                dt, copy=False
            )
        c_self_mv = 4 if self_cplx else (2 if vec_cplx else 1)
        near_mv_flops += n_p * 2 * c_self_mv * n_b * n_b

        for blk in self.near_blocks:
            i, j = blk.target_patch, blk.source_patch
            sj = s_pan[j, blk.col_idx]
            arr_b = blk.v_factor if blk.v_factor is not None else blk.u_factor
            c_blk_mv = (
                4
                if np.iscomplexobj(arr_b)
                else (2 if vec_cplx else 1)
            )
            if blk.is_dense_active or blk.v_factor is None:
                out_s[i, blk.row_idx] += blk.u_factor @ sj
                near_mv_flops += 2 * c_blk_mv * int(blk.u_factor.size)
            elif blk.skel_rows is not None and blk.rest_rows is not None:
                z_sk = blk.v_factor @ sj
                near_mv_flops += 2 * c_blk_mv * int(blk.v_factor.size)
                out_s[i, blk.skel_rows] += z_sk
                if len(blk.rest_rows) > 0:
                    out_s[i, blk.rest_rows] += blk.u_factor @ z_sk
                    near_mv_flops += 2 * c_blk_mv * int(blk.u_factor.size)
            else:
                out_s[i, blk.row_idx] += blk.u_factor @ (blk.v_factor @ sj)
                near_mv_flops += 2 * c_blk_mv * (
                    int(blk.v_factor.size) + int(blk.u_factor.size)
                )
        self.last_near_counters = ApplyExecutionCounters(
            near_short_matvec_flops=near_mv_flops
        )
        self.last_near_apply_ms = (time.perf_counter() - t0) * 1e3
        return out_s.reshape(n_p * n_b)

    def _upsample_density_with_table(
        self, density: np.ndarray, l1: np.ndarray, q_out: int
    ) -> tuple[np.ndarray, int]:
        """Separably upsample patch density using ``l1`` and return exact FLOPs."""
        n_p = self.surface.n_panels
        q = self.surface.quad_order
        if self.spec.is_stokeslet:
            f_grid = density.reshape(n_p, q, q, 3)
            tmp = np.einsum("ia,pabd->pibd", l1, f_grid)
            out = np.einsum("jb,pibd->pijd", l1, tmp).reshape(
                n_p, q_out * q_out, 3
            )
            flops = n_p * 2 * q * q_out * (q + q_out) * 3
            return out, int(flops)
        c_vec = 2 if np.iscomplexobj(density) else 1
        s_grid = density.reshape(n_p, q, q)
        tmp = np.einsum("ia,pab->pib", l1, s_grid)
        out = np.einsum("jb,pib->pij", l1, tmp).reshape(n_p, q_out * q_out)
        flops = n_p * 2 * q * q_out * (q + q_out) * c_vec
        return out, int(flops)

    def _upsample_density(self, density: np.ndarray) -> np.ndarray:
        """Separably upsample patch density for off-surface BBQ balls."""
        self._ensure_off_surface_upsampling()
        assert self._bbq_up_1d is not None
        out, _ = self._upsample_density_with_table(
            density, self._bbq_up_1d, self._bbq_q_up
        )
        return out

    def apply_far(self, density: np.ndarray) -> np.ndarray:
        """Evaluate the smooth far/long-range part of the layer potential.

        Records exact runtime counters (``last_far_counters``) and split wall
        times (``last_near_long_apply_ms``, ``last_mid_apply_ms``,
        ``last_far_direct_apply_ms``) for every executed kernel evaluation and
        matrix-vector product.
        """
        t_all0 = time.perf_counter()
        n_p = self.surface.n_panels
        n_b = self.surface.n_b
        dens = np.asarray(density)
        is_cplx = self.spec.is_complex or bool(np.iscomplexobj(dens))
        dt = np.complex128 if is_cplx else np.float64

        up_flops = 0
        near_long_kevals = 0
        near_long_mv = 0
        mid_kevals = 0
        mid_mv = 0
        far_kevals = 0
        far_mv = 0
        t_near_long = 0.0
        t_mid = 0.0
        t_far_direct = 0.0

        if self.spec.is_stokeslet:
            f_pan = dens.reshape(n_p, n_b, 3).astype(np.float64, copy=False)
            fw = f_pan * self.surface.panel_weights[:, :, None]
            out = np.zeros((n_p, n_b, 3), dtype=np.float64)
            f_up: np.ndarray | None = None
            if self.config.windowed_dmk:
                t_u0 = time.perf_counter()
                assert self._up_1d is not None
                assert self._up_weights is not None
                f_up_raw, u_fl = self._upsample_density_with_table(
                    f_pan, self._up_1d, self._q_up
                )
                up_flops += u_fl
                f_up = f_up_raw * self._up_weights[:, :, None]
                t_near_long += time.perf_counter() - t_u0

            f_mid: np.ndarray | None = None
            if self.cost_metrics.n_mid_pairs > 0:
                t_m0 = time.perf_counter()
                assert self._mid_1d is not None
                assert self._mid_weights is not None
                f_mid_raw, m_fl = self._upsample_density_with_table(
                    f_pan, self._mid_1d, self._q_mid
                )
                up_flops += m_fl
                f_mid = f_mid_raw * self._mid_weights[:, :, None]
                t_mid += time.perf_counter() - t_m0

            for i in range(n_p):
                ti = self.surface.panel_nodes[i]
                far_idx = self._far_neighbors[i]
                mid_idx = self._mid_neighbors[i]
                if far_idx:
                    t_f0 = time.perf_counter()
                    f_arr = np.array(far_idx, dtype=np.int32)
                    s_pts = self.surface.panel_nodes[f_arr].reshape(-1, 3)
                    s_fw = fw[f_arr].reshape(-1, 3)
                    k6 = eval_windowed_kernel(
                        ti[:, None, :] - s_pts[None, :, :],
                        None,
                        self.spec,
                        part="full",
                    )
                    out[i, :, 0] += (
                        k6[0] @ s_fw[:, 0]
                        + k6[1] @ s_fw[:, 1]
                        + k6[2] @ s_fw[:, 2]
                    )
                    out[i, :, 1] += (
                        k6[1] @ s_fw[:, 0]
                        + k6[3] @ s_fw[:, 1]
                        + k6[4] @ s_fw[:, 2]
                    )
                    out[i, :, 2] += (
                        k6[2] @ s_fw[:, 0]
                        + k6[4] @ s_fw[:, 1]
                        + k6[5] @ s_fw[:, 2]
                    )
                    n_ke = n_b * len(s_pts)
                    far_kevals += n_ke
                    far_mv += 18 * n_ke
                    t_far_direct += time.perf_counter() - t_f0
                if mid_idx:
                    t_m0 = time.perf_counter()
                    assert f_mid is not None
                    assert self._mid_nodes is not None
                    m_arr = np.array(mid_idx, dtype=np.int32)
                    s_pts_m = self._mid_nodes[m_arr].reshape(-1, 3)
                    s_fw_m = f_mid[m_arr].reshape(-1, 3)
                    k6_m = eval_windowed_kernel(
                        ti[:, None, :] - s_pts_m[None, :, :],
                        None,
                        self.spec,
                        part="full",
                    )
                    out[i, :, 0] += (
                        k6_m[0] @ s_fw_m[:, 0]
                        + k6_m[1] @ s_fw_m[:, 1]
                        + k6_m[2] @ s_fw_m[:, 2]
                    )
                    out[i, :, 1] += (
                        k6_m[1] @ s_fw_m[:, 0]
                        + k6_m[3] @ s_fw_m[:, 1]
                        + k6_m[4] @ s_fw_m[:, 2]
                    )
                    out[i, :, 2] += (
                        k6_m[2] @ s_fw_m[:, 0]
                        + k6_m[4] @ s_fw_m[:, 1]
                        + k6_m[5] @ s_fw_m[:, 2]
                    )
                    n_ke = n_b * len(s_pts_m)
                    mid_kevals += n_ke
                    mid_mv += 18 * n_ke
                    t_mid += time.perf_counter() - t_m0
                if self.config.windowed_dmk:
                    t_l0 = time.perf_counter()
                    assert f_up is not None
                    assert self._up_nodes is not None
                    n_arr = np.array(
                        sorted({i, *self._near_neighbors[i]}), dtype=np.int32
                    )
                    s_pts_u = self._up_nodes[n_arr].reshape(-1, 3)
                    s_fw_u = f_up[n_arr].reshape(-1, 3)
                    k6_u = eval_windowed_kernel(
                        ti[:, None, :] - s_pts_u[None, :, :],
                        None,
                        self.spec,
                        part="long",
                        sigma=self.sigma,
                    )
                    out[i, :, 0] += (
                        k6_u[0] @ s_fw_u[:, 0]
                        + k6_u[1] @ s_fw_u[:, 1]
                        + k6_u[2] @ s_fw_u[:, 2]
                    )
                    out[i, :, 1] += (
                        k6_u[1] @ s_fw_u[:, 0]
                        + k6_u[3] @ s_fw_u[:, 1]
                        + k6_u[4] @ s_fw_u[:, 2]
                    )
                    out[i, :, 2] += (
                        k6_u[2] @ s_fw_u[:, 0]
                        + k6_u[4] @ s_fw_u[:, 1]
                        + k6_u[5] @ s_fw_u[:, 2]
                    )
                    n_ke = n_b * len(s_pts_u)
                    near_long_kevals += n_ke
                    near_long_mv += 18 * n_ke
                    t_near_long += time.perf_counter() - t_l0

            self.last_far_counters = ApplyExecutionCounters(
                upsample_density_flops=up_flops,
                near_long_kernel_evals=near_long_kevals,
                near_long_matvec_flops=near_long_mv,
                mid_upsampled_kernel_evals=mid_kevals,
                mid_upsampled_matvec_flops=mid_mv,
                far_direct_kernel_evals=far_kevals,
                far_direct_matvec_flops=far_mv,
            )
            self.last_far_apply_ms = (time.perf_counter() - t_all0) * 1e3
            self.last_near_long_apply_ms = t_near_long * 1e3
            self.last_mid_apply_ms = t_mid * 1e3
            self.last_far_direct_apply_ms = t_far_direct * 1e3
            return out.reshape(n_p * n_b, 3)

        s_pan = dens.reshape(n_p, n_b).astype(dt, copy=False)
        sw = s_pan * self.surface.panel_weights
        out_s = np.zeros((n_p, n_b), dtype=dt)
        ker_cplx = self.spec.is_complex
        vec_cplx = bool(np.iscomplexobj(dens))
        # 8 FLOPs/entry (cplx ker x cplx vec), 4 (real ker x cplx vec), 2 (real)
        mv_mult = 8 if ker_cplx else (4 if vec_cplx else 2)

        s_up: np.ndarray | None = None
        if self.config.windowed_dmk:
            t_u0 = time.perf_counter()
            assert self._up_1d is not None
            assert self._up_weights is not None
            s_up_raw, u_fl = self._upsample_density_with_table(
                s_pan, self._up_1d, self._q_up
            )
            up_flops += u_fl
            s_up = s_up_raw * self._up_weights
            t_near_long += time.perf_counter() - t_u0

        s_mid: np.ndarray | None = None
        if self.cost_metrics.n_mid_pairs > 0:
            t_m0 = time.perf_counter()
            assert self._mid_1d is not None
            assert self._mid_weights is not None
            s_mid_raw, m_fl = self._upsample_density_with_table(
                s_pan, self._mid_1d, self._q_mid
            )
            up_flops += m_fl
            s_mid = s_mid_raw * self._mid_weights
            t_mid += time.perf_counter() - t_m0

        for i in range(n_p):
            ti = self.surface.panel_nodes[i]
            far_idx = self._far_neighbors[i]
            mid_idx = self._mid_neighbors[i]
            if far_idx:
                t_f0 = time.perf_counter()
                f_arr = np.array(far_idx, dtype=np.int32)
                s_pts = self.surface.panel_nodes[f_arr].reshape(-1, 3)
                s_nrm = (
                    self.surface.panel_normals[f_arr].reshape(-1, 3)[
                        None, :, :
                    ]
                    if self.spec.is_double
                    else None
                )
                s_w = sw[f_arr].reshape(-1)
                k_far = eval_windowed_kernel(
                    ti[:, None, :] - s_pts[None, :, :],
                    s_nrm,
                    self.spec,
                    part="full",
                )
                out_s[i] += k_far @ s_w
                n_ke = n_b * len(s_pts)
                far_kevals += n_ke
                far_mv += mv_mult * n_ke
                t_far_direct += time.perf_counter() - t_f0
            if mid_idx:
                t_m0 = time.perf_counter()
                assert s_mid is not None
                assert self._mid_nodes is not None
                assert self._mid_normals is not None
                m_arr = np.array(mid_idx, dtype=np.int32)
                s_pts_m = self._mid_nodes[m_arr].reshape(-1, 3)
                s_nrm_m = (
                    self._mid_normals[m_arr].reshape(-1, 3)[None, :, :]
                    if self.spec.is_double
                    else None
                )
                s_w_m = s_mid[m_arr].reshape(-1)
                k_mid = eval_windowed_kernel(
                    ti[:, None, :] - s_pts_m[None, :, :],
                    s_nrm_m,
                    self.spec,
                    part="full",
                )
                out_s[i] += k_mid @ s_w_m
                n_ke = n_b * len(s_pts_m)
                mid_kevals += n_ke
                mid_mv += mv_mult * n_ke
                t_mid += time.perf_counter() - t_m0
            if self.config.windowed_dmk:
                t_l0 = time.perf_counter()
                assert s_up is not None
                assert self._up_nodes is not None
                assert self._up_normals is not None
                n_arr = np.array(
                    sorted({i, *self._near_neighbors[i]}), dtype=np.int32
                )
                s_pts_u = self._up_nodes[n_arr].reshape(-1, 3)
                s_nrm_u = (
                    self._up_normals[n_arr].reshape(-1, 3)[None, :, :]
                    if self.spec.is_double
                    else None
                )
                s_w_u = s_up[n_arr].reshape(-1)
                k_long = eval_windowed_kernel(
                    ti[:, None, :] - s_pts_u[None, :, :],
                    s_nrm_u,
                    self.spec,
                    part="long",
                    sigma=self.sigma,
                )
                out_s[i] += k_long @ s_w_u
                n_ke = n_b * len(s_pts_u)
                near_long_kevals += n_ke
                near_long_mv += mv_mult * n_ke
                t_near_long += time.perf_counter() - t_l0

        self.last_far_counters = ApplyExecutionCounters(
            upsample_density_flops=up_flops,
            near_long_kernel_evals=near_long_kevals,
            near_long_matvec_flops=near_long_mv,
            mid_upsampled_kernel_evals=mid_kevals,
            mid_upsampled_matvec_flops=mid_mv,
            far_direct_kernel_evals=far_kevals,
            far_direct_matvec_flops=far_mv,
        )
        self.last_far_apply_ms = (time.perf_counter() - t_all0) * 1e3
        self.last_near_long_apply_ms = t_near_long * 1e3
        self.last_mid_apply_ms = t_mid * 1e3
        self.last_far_direct_apply_ms = t_far_direct * 1e3
        return out_s.reshape(n_p * n_b)

    def evaluate(self, density: np.ndarray) -> np.ndarray:
        """Evaluate the full on-surface layer potential (near + far)."""
        res = self.apply_near(density) + self.apply_far(density)
        self.last_apply_counters = ApplyExecutionCounters(
            near_short_matvec_flops=self.last_near_counters.near_short_matvec_flops,
            upsample_density_flops=self.last_far_counters.upsample_density_flops,
            near_long_kernel_evals=self.last_far_counters.near_long_kernel_evals,
            near_long_matvec_flops=self.last_far_counters.near_long_matvec_flops,
            mid_upsampled_kernel_evals=(
                self.last_far_counters.mid_upsampled_kernel_evals
            ),
            mid_upsampled_matvec_flops=(
                self.last_far_counters.mid_upsampled_matvec_flops
            ),
            far_direct_kernel_evals=(
                self.last_far_counters.far_direct_kernel_evals
            ),
            far_direct_matvec_flops=(
                self.last_far_counters.far_direct_matvec_flops
            ),
        )
        return res

    def build_local_ball(
        self,
        center: np.ndarray,
        radius: float,
        density: np.ndarray,
        *,
        order: int | None = None,
    ) -> LocalBallExpansion:
        """Build an analytic
        :class:`~volumential.fmm.compressed_bbq.LocalBallExpansion` around
        ``center``.

        Uses upsampled intrinsic patch quadrature on patches within
        ``2.2 * panel_width`` of ``center`` and nodal quadrature on far
        patches, forming all ``(p + 1)^2`` local-ball modes in one vectorized
        pass.
        """
        return _build_local_ball_impl(self, center, radius, density, order=order)

    def _safe_ball_radius(
        self, x_star: np.ndarray, normal: np.ndarray, side: float, h_local: float
    ) -> float:
        """Choose maximum safe ball radius ``R`` strictly non-crossing ``Gamma``."""
        return _safe_ball_radius_impl(self, x_star, normal, side, h_local)

    def evaluate_off_surface(
        self,
        targets: np.ndarray,
        density: np.ndarray,
        *,
        order: int | None = None,
        return_ball_count: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, int]:
        """Evaluate layer potential at arbitrary off-surface points using BBQ.

        Groups close targets (within ``0.75 * h`` of the surface) into tangent
        analytic local balls :math:`B(c_m, R_m)`, evaluating every target
        inside each ball in :math:`O((p+1)^2) = O(1)` time without per-target
        adaptive quadrature.  Far targets are evaluated directly via smooth
        nodal quadrature.
        """
        return _evaluate_off_surface_impl(
            self,
            targets,
            density,
            order=order,
            return_ball_count=return_ball_count,
        )
