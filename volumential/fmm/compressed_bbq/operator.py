# SPDX-License-Identifier: MIT
"""Compressed BBQ 3D surface layer-potential operator."""

from __future__ import annotations

import math
import time
from typing import Literal

import numpy as np

from volumential.fmm.compressed_bbq._off_surface import (
    _apply_sym6_vec,
    _build_local_ball_impl,
    _evaluate_off_surface_impl,
    _safe_ball_radius_impl,
)
from volumential.fmm.compressed_bbq._touching import (
    _build_touching_block_full_dense_svd_impl,
    _build_touching_block_proxy_row_id_full_impl,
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
from volumential.fmm.compressed_bbq.kernels import PairKind, eval_windowed_kernel


class CompressedBBQOperator:
    """Compressed Local-Ball Expansion (BBQ) 3D surface layer-potential solver."""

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
        n_rad_s, n_ang_s, n_sinh_n, sinh_pw, bw_mult = _quadrature_orders_for_tol(
            self.config.tol
        )
        aniso = surface.metric_anisotropy
        psi_pw = min(2.4, max(1.0, 2.6 / max(aniso, 1.0)))
        self._n_rad_s = max(n_rad_s, surface.quad_order + 1)
        self._n_ang_s = max(n_ang_s, 13) if aniso > 1.7 else n_ang_s
        self._n_sinh_n = max(n_sinh_n, surface.quad_order)
        self._sinh_pw = min(sinh_pw, 2.0 if aniso > 1.5 else sinh_pw)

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
            surface.panel_centers[:, None, :] - surface.panel_centers[None, :, :],
            axis=-1,
        )
        self._panel_corners = _compute_panel_corners(surface)
        self._build_panel_lists(c_dist)
        up_set_fl, up_stor = self._build_on_surface_upsampling(bw_mult)

        near_part: Literal["full", "short"] = (
            "short" if self.config.windowed_dmk else "full"
        )
        self._near_part = near_part
        up_self_arg = (
            (self._up_nodes, self._up_normals, self._up_weights, self._up_1d)
            if self.config.windowed_dmk
            else None
        )
        self.self_blocks, self_quad_evals, self_setup_flops = (
            _build_self_patch_blocks(
                surface,
                self.spec,
                part=near_part,
                sigma=self.sigma,
                n_rad=self._n_rad_s,
                n_ang=self._n_ang_s,
                psi_panel_width=psi_pw,
                up_self=up_self_arg,  # type: ignore[arg-type]
            )
        )
        self._avg_self_quad_per_node = float(self_quad_evals) / max(
            surface.n_nodes, 1
        )

        op_floor = 0.5 if self.spec.is_double else 0.25 * surface.mean_panel_h
        patch_norms = np.array(
            [
                max(
                    float(
                        np.linalg.norm(
                            self.self_blocks[i, 0]
                            if self.spec.is_stokeslet
                            else self.self_blocks[i],
                            2,
                        )
                    ),
                    op_floor,
                )
                for i in range(surface.n_panels)
            ],
            dtype=np.float64,
        )

        blocks: list[CompressedBlock] = []
        nbr_setup_flops, n_near_pairs = 0, 0
        skel_rows_counts: list[int] = []
        pair_records: list[tuple[PairKind, list[CompressedBlock], int]] = []
        gu_q, gv_q = np.meshgrid(surface.gl_x, surface.gl_x, indexing="ij")
        u_nod, v_nod = gu_q.ravel(), gv_q.ravel()

        for i in range(surface.n_panels):
            pts_i, ref_nrm = (
                surface.panel_nodes[i],
                max(float(patch_norms[i]), 1e-15),
            )
            for j in self._near_neighbors[i]:
                n_near_pairs += 1
                p_kind = classify_panel_pair(
                    surface, i, j, panel_corners=self._panel_corners
                )
                if self.config.setup_mode == "proxy_row_id":
                    if self.config.windowed_dmk:
                        blk, p_fl, n_sk = self._build_touching_block_proxy_row_id(
                            i, j, pts_i, ref_nrm, u_nod, v_nod, pair_kind=p_kind
                        )
                        pair_blks = [blk] if blk.rank > 0 else []
                    else:
                        pair_blks, p_fl, n_sk = (
                            self._build_touching_block_proxy_row_id_full(
                                i, j, pts_i, ref_nrm, pair_kind=p_kind
                            )
                        )
                else:
                    blk, p_fl, n_sk = self._build_touching_block_full_dense_svd(
                        i, j, pts_i, ref_nrm, pair_kind=p_kind
                    )
                    pair_blks = [blk] if blk.rank > 0 else []
                nbr_setup_flops += p_fl
                skel_rows_counts.append(n_sk)
                blocks.extend(pair_blks)
                pair_records.append((p_kind, pair_blks, p_fl))

        self.near_blocks: tuple[CompressedBlock, ...] = tuple(blocks)
        self.far_fmm_cost = estimate_smooth_far_field_fmm_cost(
            surface, self.spec, self.config.tol
        )
        self.cost_metrics = self._compute_cost_metrics(
            n_near_pairs,
            self_setup_flops,
            nbr_setup_flops,
            up_set_fl,
            up_stor,
            skel_rows_counts,
            pair_records,
            (time.perf_counter() - t0) * 1e3,
        )
        self.last_near_counters = ApplyExecutionCounters()
        self.last_far_counters = ApplyExecutionCounters()
        self.last_apply_counters = ApplyExecutionCounters()
        self.last_near_apply_ms = self.last_far_apply_ms = 0.0
        self.last_near_long_apply_ms = self.last_mid_apply_ms = (
            self.last_far_direct_apply_ms
        ) = 0.0
        self._bbq_q_up, self._bbq_up_1d = self._q_up, self._up_1d
        self._bbq_up_nodes, self._bbq_up_normals, self._bbq_up_weights = (
            self._up_nodes,
            self._up_normals,
            self._up_weights,
        )
        self.off_surface_upsample_setup_flops = (
            self.off_surface_upsample_storage_scalars
        ) = 0

    def _build_panel_lists(self, c_dist: np.ndarray) -> None:
        """Partition panel pairs into near, mid, and far interaction lists."""
        surf, mid_factor = self.surface, 0.85
        near_l: list[tuple[int, ...]] = []
        mid_l: list[tuple[int, ...]] = []
        far_l: list[tuple[int, ...]] = []
        for i in range(surf.n_panels):
            cur = set(surf.touching_neighbors[i])
            if self.config.windowed_dmk:
                cand = np.flatnonzero(
                    c_dist[i]
                    <= surf.panel_radii[i]
                    + surf.panel_radii
                    + self._r_supp
                    + 0.05 * surf.max_panel_h
                )
                for j in map(int, cand):
                    if j != i and j not in cur:
                        d_min = float(
                            np.min(
                                np.linalg.norm(
                                    surf.panel_nodes[i][:, None, :]
                                    - surf.panel_nodes[j][None, :, :],
                                    axis=-1,
                                )
                            )
                        )
                        if d_min <= self._r_supp + 0.05 * surf.max_panel_h:
                            cur.add(j)
                far_m = np.ones(surf.n_panels, dtype=bool)
                far_m[[i, *cur]] = False
                mid_m = far_m & (
                    c_dist[i]
                    <= mid_factor * (surf.panel_radii[i] + surf.panel_radii)
                )
                near_l.append(tuple(sorted(cur)))
                mid_l.append(tuple(int(k) for k in np.flatnonzero(mid_m)))
                far_l.append(tuple(int(k) for k in np.flatnonzero(far_m & ~mid_m)))
            else:
                for j in map(
                    int,
                    np.flatnonzero(
                        c_dist[i]
                        <= mid_factor * (surf.panel_radii[i] + surf.panel_radii)
                    ),
                ):
                    if j != i:
                        cur.add(j)
                far_m = np.ones(surf.n_panels, dtype=bool)
                far_m[[i, *cur]] = False
                near_l.append(tuple(sorted(cur)))
                mid_l.append(())
                far_l.append(tuple(int(k) for k in np.flatnonzero(far_m)))
        self._near_neighbors, self._mid_neighbors, self._far_neighbors = (
            tuple(near_l),
            tuple(mid_l),
            tuple(far_l),
        )

    def _build_on_surface_upsampling(self, bw_mult: float) -> tuple[int, int]:
        """Build on-surface upsampling tables when ``windowed_dmk`` needs them."""
        surf = self.surface
        self._q_up = self._q_mid = 0
        self._up_1d = self._up_nodes = self._up_normals = self._up_weights = (
            self._up_l2d
        ) = None
        self._mid_1d = self._mid_nodes = self._mid_normals = self._mid_weights = None
        up_fl = up_stor = 0
        if self.config.windowed_dmk:
            assert self.sigma is not None
            q_raw = max(
                math.ceil(bw_mult * surf.max_panel_h / self.sigma),
                surf.quad_order + 8,
            )
            self._q_up = q_raw + (q_raw % 2)
            (
                self._up_1d,
                self._up_nodes,
                self._up_normals,
                self._up_weights,
                self._up_l2d,
                f1,
                s1,
            ) = _build_upsampling_table(
                surf,
                self._q_up,
                retain_l2d=(self.config.setup_mode == "full_dense_svd"),
            )
            up_fl += f1
            up_stor += s1
            if sum(len(m) for m in self._mid_neighbors) > 0:
                q_mr = surf.quad_order + (6 if self.config.tol <= 5e-8 else 4)
                self._q_mid = q_mr + (q_mr % 2)
                (
                    self._mid_1d,
                    self._mid_nodes,
                    self._mid_normals,
                    self._mid_weights,
                    _,
                    f2,
                    s2,
                ) = _build_upsampling_table(surf, self._q_mid, retain_l2d=False)
                up_fl += f2
                up_stor += s2
        return up_fl, up_stor

    def _compute_cost_metrics(
        self,
        n_near_pairs: int,
        self_setup_flops: int,
        nbr_setup_flops: int,
        up_set_fl: int,
        up_stor: int,
        skel_rows_counts: list[int],
        pair_records: list[tuple[PairKind, list[CompressedBlock], int]],
        setup_ms: float,
    ) -> BBQCostMetrics:
        """Assemble exact 4-component storage, FLOP, and per-class cost metrics."""
        n_p, n_b, q = (
            self.surface.n_panels,
            self.surface.n_b,
            self.surface.quad_order,
        )
        n_mid_pairs = sum(len(m) for m in self._mid_neighbors)
        vec_cplx = self.spec.is_complex
        mat_near_cplx = self.spec.is_complex and (self._near_part == "full")
        c_stor = 2 if mat_near_cplx else 1
        stokes_stor, stokes_fl = (6, 18) if self.spec.is_stokeslet else (1, 2)
        self_stor = n_p * stokes_stor * c_stor * n_b * n_b
        nbr_stor = sum(b.storage_scalars for b in self.near_blocks)
        near_stor = self_stor + nbr_stor + up_stor
        c_self_mv = 4 if mat_near_cplx else (2 if vec_cplx else 1)
        near_short_apply = int(
            n_p * stokes_fl * c_self_mv * n_b * n_b
            + sum(
                b.apply_flops_for_vector(vector_is_complex=vec_cplx)
                for b in self.near_blocks
            )
        )
        c_ker = (
            28 if self.spec.is_stokeslet else (24 if self.spec.is_complex else 18)
        )
        c_vec_up = 3 if self.spec.is_stokeslet else (2 if vec_cplx else 1)
        mv_far = 18 if self.spec.is_stokeslet else (8 if self.spec.is_complex else 2)

        up_long_fl = nl_ke = nl_mv = nl_apply = 0
        if self.config.windowed_dmk:
            up_long_fl = int(n_p * 2 * q * self._q_up * (q + self._q_up) * c_vec_up)
            nl_ke = int((n_p + n_near_pairs) * n_b * self._q_up * self._q_up)
            nl_mv = int(nl_ke * mv_far)
            nl_apply = int(up_long_fl + nl_ke * c_ker + nl_mv)

        up_mid_fl = mid_ke = mid_mv = mid_apply = 0
        if n_mid_pairs > 0:
            up_mid_fl = int(n_p * 2 * q * self._q_mid * (q + self._q_mid) * c_vec_up)
            mid_ke = int(n_mid_pairs * n_b * self._q_mid * self._q_mid)
            mid_mv = int(mid_ke * mv_far)
            mid_apply = int(up_mid_fl + mid_ke * c_ker + mid_mv)

        far_fmm_apply = int(self.far_fmm_cost.apply_flops)
        near_apply, far_apply = (
            near_short_apply + nl_apply,
            mid_apply + far_fmm_apply,
        )
        dense_pair_stor = stokes_stor * c_stor * n_b * n_b
        class_stats: list[PairClassStats] = []
        for pk in ("edge_sharing", "vertex_sharing", "near_non_touching"):
            recs = [r for r in pair_records if r[0] == pk]
            if not recs:
                continue
            ranks = [sum(b.rank for b in blks) for _, blks, _ in recs]
            n_df = sum(
                1
                for _, blks, _ in recs
                if len(blks) == 1 and blks[0].is_dense_active
            )
            c_st = sum(sum(b.storage_scalars for b in blks) for _, blks, _ in recs)
            c_ap = sum(
                sum(
                    b.apply_flops_for_vector(vector_is_complex=vec_cplx)
                    for b in blks
                )
                for _, blks, _ in recs
            )
            deq = len(recs) * dense_pair_stor
            class_stats.append(
                PairClassStats(
                    pair_kind=pk,
                    n_pairs=len(recs),
                    n_compressed_pairs=len(recs) - n_df,
                    n_dense_fallback_pairs=n_df,
                    mean_rank=float(np.mean(ranks)),
                    median_rank=float(np.median(ranks)),
                    max_rank=int(np.max(ranks)),
                    storage_scalars=int(c_st),
                    dense_equivalent_scalars=int(deq),
                    compression_ratio=float(c_st) / max(deq, 1),
                    apply_flops=int(c_ap),
                    setup_flops=int(sum(fl for _, _, fl in recs)),
                )
            )
        pair_ranks = [
            sum(b.rank for b in blks) for _, blks, _ in pair_records if blks
        ]
        return BBQCostMetrics(
            n_panels=n_p,
            quad_order=q,
            n_b=n_b,
            n_near_pairs=n_near_pairs,
            mean_rank=float(np.mean(pair_ranks)) if pair_ranks else 0.0,
            max_rank=int(np.max(pair_ranks)) if pair_ranks else 0,
            mean_skel_rows_evaluated=float(np.mean(skel_rows_counts))
            if skel_rows_counts
            else 0.0,
            self_storage_scalars=self_stor,
            nbr_storage_scalars=nbr_stor,
            near_storage_scalars=near_stor,
            far_storage_scalars=self.far_fmm_cost.storage_scalars,
            total_storage_scalars=near_stor + self.far_fmm_cost.storage_scalars,
            near_apply_flops=near_apply,
            far_apply_flops=far_apply,
            total_apply_flops=near_apply + far_apply,
            self_setup_flops=self_setup_flops,
            nbr_setup_flops=nbr_setup_flops,
            far_setup_flops=self.far_fmm_cost.setup_flops,
            total_setup_flops=self_setup_flops
            + nbr_setup_flops
            + up_set_fl
            + self.far_fmm_cost.setup_flops,
            setup_ms=setup_ms,
            windowed_dmk=self.config.windowed_dmk,
            q_up_long=self._q_up,
            q_mid=self._q_mid,
            n_mid_pairs=n_mid_pairs,
            near_short_apply_flops=near_short_apply,
            near_long_upsampled_apply_flops=nl_apply,
            near_long_kernel_evals=nl_ke,
            near_long_matvec_flops=nl_mv,
            mid_upsampled_apply_flops=mid_apply,
            mid_upsampled_kernel_evals=mid_ke,
            mid_upsampled_matvec_flops=mid_mv,
            upsample_density_apply_flops=up_long_fl + up_mid_fl,
            far_list2_fmm_apply_flops=far_fmm_apply,
            upsample_storage_scalars=up_stor,
            upsample_setup_flops=up_set_fl,
            pair_class_stats=tuple(class_stats),
        )

    def _ensure_off_surface_upsampling(self) -> None:
        """Lazily build moderate panel upsampling for off-surface BBQ balls."""
        if self._bbq_up_nodes is not None:
            return
        q_raw = self.surface.quad_order + 8
        self._bbq_q_up = q_raw + (q_raw % 2)
        (
            self._bbq_up_1d,
            self._bbq_up_nodes,
            self._bbq_up_normals,
            self._bbq_up_weights,
            _,
            set_fl,
            stor_sc,
        ) = _build_upsampling_table(self.surface, self._bbq_q_up, retain_l2d=False)
        (
            self.off_surface_upsample_setup_flops,
            self.off_surface_upsample_storage_scalars,
        ) = set_fl, stor_sc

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
        n_p, n_b, dens, near_mv = (
            self.surface.n_panels,
            self.surface.n_b,
            np.asarray(density),
            0,
        )

        if self.spec.is_stokeslet:
            f_pan = dens.reshape(n_p, n_b, 3).astype(np.float64, copy=False)
            sb = self.self_blocks
            fx, fy, fz = f_pan[:, :, 0], f_pan[:, :, 1], f_pan[:, :, 2]
            out = np.stack(
                [
                    np.einsum("pab,pb->pa", sb[:, 0], fx)
                    + np.einsum("pab,pb->pa", sb[:, 1], fy)
                    + np.einsum("pab,pb->pa", sb[:, 2], fz),
                    np.einsum("pab,pb->pa", sb[:, 1], fx)
                    + np.einsum("pab,pb->pa", sb[:, 3], fy)
                    + np.einsum("pab,pb->pa", sb[:, 4], fz),
                    np.einsum("pab,pb->pa", sb[:, 2], fx)
                    + np.einsum("pab,pb->pa", sb[:, 4], fy)
                    + np.einsum("pab,pb->pa", sb[:, 5], fz),
                ],
                axis=-1,
            )
            near_mv += n_p * 18 * n_b * n_b
            for blk in self.near_blocks:
                i, fj, m_r = (
                    blk.target_patch,
                    f_pan[blk.source_patch, blk.col_idx],
                    len(blk.row_idx),
                )
                if blk.is_dense_active or blk.v_factor is None:
                    out[i, blk.row_idx] += _apply_sym6_vec(blk.u_factor, fj)
                    near_mv += 3 * int(blk.u_factor.size)
                else:
                    z_sk = blk.v_factor @ np.concatenate(
                        [fj[:, 0], fj[:, 1], fj[:, 2]]
                    )
                    near_mv += 2 * int(blk.v_factor.size)
                    if blk.skel_rows is not None and blk.rest_rows is not None:
                        res = np.empty(3 * m_r, dtype=np.float64)
                        res[blk.skel_rows] = z_sk
                        if len(blk.rest_rows) > 0:
                            res[blk.rest_rows] = blk.u_factor @ z_sk
                            near_mv += 2 * int(blk.u_factor.size)
                    else:
                        res = blk.u_factor @ z_sk
                        near_mv += 2 * int(blk.u_factor.size)
                    out[i, blk.row_idx] += res.reshape(3, m_r).T
            self.last_near_counters = ApplyExecutionCounters(
                near_short_matvec_flops=near_mv
            )
            self.last_near_apply_ms = (time.perf_counter() - t0) * 1e3
            return out.reshape(n_p * n_b, 3)

        vec_cplx, self_cplx = (
            bool(np.iscomplexobj(dens)),
            bool(np.iscomplexobj(self.self_blocks)),
        )
        dt = np.complex128 if (vec_cplx or self_cplx) else np.float64
        s_pan = dens.reshape(n_p, n_b).astype(dt, copy=False)
        out_s = np.einsum("pab,pb->pa", self.self_blocks, s_pan).astype(
            dt, copy=False
        )
        near_mv += n_p * 2 * (4 if self_cplx else (2 if vec_cplx else 1)) * n_b * n_b

        for blk in self.near_blocks:
            i, sj = blk.target_patch, s_pan[blk.source_patch, blk.col_idx]
            arr_b = blk.v_factor if blk.v_factor is not None else blk.u_factor
            c_mv = 4 if np.iscomplexobj(arr_b) else (2 if vec_cplx else 1)
            if blk.is_dense_active or blk.v_factor is None:
                out_s[i, blk.row_idx] += blk.u_factor @ sj
                near_mv += 2 * c_mv * int(blk.u_factor.size)
            elif blk.skel_rows is not None and blk.rest_rows is not None:
                z_sk = blk.v_factor @ sj
                near_mv += 2 * c_mv * int(blk.v_factor.size)
                out_s[i, blk.skel_rows] += z_sk
                if len(blk.rest_rows) > 0:
                    out_s[i, blk.rest_rows] += blk.u_factor @ z_sk
                    near_mv += 2 * c_mv * int(blk.u_factor.size)
            else:
                out_s[i, blk.row_idx] += blk.u_factor @ (blk.v_factor @ sj)
                near_mv += (
                    2 * c_mv * (int(blk.v_factor.size) + int(blk.u_factor.size))
                )
        self.last_near_counters = ApplyExecutionCounters(
            near_short_matvec_flops=near_mv
        )
        self.last_near_apply_ms = (time.perf_counter() - t0) * 1e3
        return out_s.reshape(n_p * n_b)

    def _upsample_density_with_table(
        self, density: np.ndarray, l1: np.ndarray, q_out: int
    ) -> tuple[np.ndarray, int]:
        """Separably upsample patch density using ``l1`` and return exact FLOPs."""
        n_p, q = self.surface.n_panels, self.surface.quad_order
        if self.spec.is_stokeslet:
            tmp = np.einsum("ia,pabd->pibd", l1, density.reshape(n_p, q, q, 3))
            return np.einsum("jb,pibd->pijd", l1, tmp).reshape(
                n_p, q_out * q_out, 3
            ), int(n_p * 6 * q * q_out * (q + q_out))
        tmp = np.einsum("ia,pab->pib", l1, density.reshape(n_p, q, q))
        c_vec = 2 if np.iscomplexobj(density) else 1
        return np.einsum("jb,pib->pij", l1, tmp).reshape(n_p, q_out * q_out), int(
            n_p * 2 * q * q_out * (q + q_out) * c_vec
        )

    def _upsample_density(self, density: np.ndarray) -> np.ndarray:
        """Separably upsample patch density for off-surface BBQ balls."""
        self._ensure_off_surface_upsampling()
        assert self._bbq_up_1d is not None
        return self._upsample_density_with_table(
            density, self._bbq_up_1d, self._bbq_q_up
        )[0]

    def _eval_far_contrib(
        self,
        ti: np.ndarray,
        src_nodes: np.ndarray,
        src_nrms: np.ndarray | None,
        src_sw: np.ndarray,
        part: Literal["full", "long"],
    ) -> tuple[np.ndarray, int]:
        """Evaluate one panel's far/mid/long contribution for scalar or Stokeslet."""
        s_pts = src_nodes.reshape(-1, 3)
        k_val = eval_windowed_kernel(
            ti[:, None, :] - s_pts[None, :, :],
            src_nrms.reshape(-1, 3)[None, :, :]
            if (self.spec.is_double and src_nrms is not None)
            else None,
            self.spec,
            part=part,
            sigma=self.sigma if part == "long" else None,
        )
        n_ke = len(ti) * len(s_pts)
        if self.spec.is_stokeslet:
            return _apply_sym6_vec(k_val, src_sw.reshape(-1, 3)), n_ke
        return k_val @ src_sw.reshape(-1), n_ke

    def apply_far(self, density: np.ndarray) -> np.ndarray:
        """Evaluate the smooth far/long-range part of the layer potential."""
        t_all0 = time.perf_counter()
        n_p, n_b, dens = self.surface.n_panels, self.surface.n_b, np.asarray(density)
        is_stokes = self.spec.is_stokeslet
        dt = (
            np.float64
            if is_stokes
            else (
                np.complex128
                if (self.spec.is_complex or bool(np.iscomplexobj(dens)))
                else np.float64
            )
        )
        pan_shape = (n_p, n_b, 3) if is_stokes else (n_p, n_b)
        d_pan = dens.reshape(pan_shape).astype(dt, copy=False)
        sw = d_pan * (
            self.surface.panel_weights[:, :, None]
            if is_stokes
            else self.surface.panel_weights
        )
        out = np.zeros(pan_shape, dtype=dt)
        mv_mult = (
            18
            if is_stokes
            else (8 if self.spec.is_complex else (4 if np.iscomplexobj(dens) else 2))
        )

        up_flops = nl_ke = nl_mv = mid_ke = mid_mv = far_ke = far_mv = 0
        t_nl = t_mid = t_far = 0.0
        s_up: np.ndarray | None = None
        if self.config.windowed_dmk:
            t_u0 = time.perf_counter()
            assert self._up_1d is not None and self._up_weights is not None
            raw_u, u_fl = self._upsample_density_with_table(
                d_pan, self._up_1d, self._q_up
            )
            up_flops += u_fl
            s_up = raw_u * (
                self._up_weights[:, :, None] if is_stokes else self._up_weights
            )
            t_nl += time.perf_counter() - t_u0
        s_mid: np.ndarray | None = None
        if self.cost_metrics.n_mid_pairs > 0:
            t_m0 = time.perf_counter()
            assert self._mid_1d is not None and self._mid_weights is not None
            raw_m, m_fl = self._upsample_density_with_table(
                d_pan, self._mid_1d, self._q_mid
            )
            up_flops += m_fl
            s_mid = raw_m * (
                self._mid_weights[:, :, None] if is_stokes else self._mid_weights
            )
            t_mid += time.perf_counter() - t_m0

        for i in range(n_p):
            ti = self.surface.panel_nodes[i]
            if self._far_neighbors[i]:
                t0 = time.perf_counter()
                fa = np.array(self._far_neighbors[i], dtype=np.int32)
                c_out, n_ke = self._eval_far_contrib(
                    ti,
                    self.surface.panel_nodes[fa],
                    self.surface.panel_normals[fa],
                    sw[fa],
                    "full",
                )
                out[i] += c_out
                far_ke += n_ke
                far_mv += mv_mult * n_ke
                t_far += time.perf_counter() - t0
            if self._mid_neighbors[i]:
                t0 = time.perf_counter()
                assert (
                    s_mid is not None
                    and self._mid_nodes is not None
                    and self._mid_normals is not None
                )
                ma = np.array(self._mid_neighbors[i], dtype=np.int32)
                c_out, n_ke = self._eval_far_contrib(
                    ti, self._mid_nodes[ma], self._mid_normals[ma], s_mid[ma], "full"
                )
                out[i] += c_out
                mid_ke += n_ke
                mid_mv += mv_mult * n_ke
                t_mid += time.perf_counter() - t0
            if self.config.windowed_dmk:
                t0 = time.perf_counter()
                assert (
                    s_up is not None
                    and self._up_nodes is not None
                    and self._up_normals is not None
                )
                na = np.array(sorted({i, *self._near_neighbors[i]}), dtype=np.int32)
                c_out, n_ke = self._eval_far_contrib(
                    ti, self._up_nodes[na], self._up_normals[na], s_up[na], "long"
                )
                out[i] += c_out
                nl_ke += n_ke
                nl_mv += mv_mult * n_ke
                t_nl += time.perf_counter() - t0

        self.last_far_counters = ApplyExecutionCounters(
            upsample_density_flops=up_flops,
            near_long_kernel_evals=nl_ke,
            near_long_matvec_flops=nl_mv,
            mid_upsampled_kernel_evals=mid_ke,
            mid_upsampled_matvec_flops=mid_mv,
            far_direct_kernel_evals=far_ke,
            far_direct_matvec_flops=far_mv,
        )
        self.last_far_apply_ms = (time.perf_counter() - t_all0) * 1e3
        (
            self.last_near_long_apply_ms,
            self.last_mid_apply_ms,
            self.last_far_direct_apply_ms,
        ) = t_nl * 1e3, t_mid * 1e3, t_far * 1e3
        return out.reshape((n_p * n_b, 3) if is_stokes else (n_p * n_b,))

    def evaluate(self, density: np.ndarray) -> np.ndarray:
        """Evaluate the full on-surface layer potential (near + far)."""
        res = self.apply_near(density) + self.apply_far(density)
        fc = self.last_far_counters
        self.last_apply_counters = ApplyExecutionCounters(
            near_short_matvec_flops=self.last_near_counters.near_short_matvec_flops,
            upsample_density_flops=fc.upsample_density_flops,
            near_long_kernel_evals=fc.near_long_kernel_evals,
            near_long_matvec_flops=fc.near_long_matvec_flops,
            mid_upsampled_kernel_evals=fc.mid_upsampled_kernel_evals,
            mid_upsampled_matvec_flops=fc.mid_upsampled_matvec_flops,
            far_direct_kernel_evals=fc.far_direct_kernel_evals,
            far_direct_matvec_flops=fc.far_direct_matvec_flops,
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
        """Build an analytic :class:`LocalBallExpansion` around ``center``."""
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
        """Evaluate layer potential at arbitrary off-surface points using BBQ."""
        return _evaluate_off_surface_impl(
            self, targets, density, order=order, return_ball_count=return_ball_count
        )
