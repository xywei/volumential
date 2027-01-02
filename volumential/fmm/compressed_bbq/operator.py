# SPDX-License-Identifier: MIT
"""Compressed BBQ 3D surface operator, cost metrics, and benchmark harness."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal

import numpy as np

from volumential.fmm._bie_common.quadrature import (
    build_polar_sinh_rule,
    cached_leggauss,
    eval_intrinsic_patch_chart_batched,
    lagrange_1d_val_deriv,
)
from volumential.fmm.compressed_bbq._off_surface import (
    LocalBallExpansion,
    _apply_sym6_vec,
    _build_local_ball_impl,
    _evaluate_off_surface_impl,
    _safe_ball_radius_impl,
)
from volumential.fmm.compressed_bbq.compression import (
    CompressedBlock,
    _build_self_patch_blocks,
    _build_touching_block_full_dense_svd_impl,
    _build_touching_block_proxy_row_id_full_impl,
    _build_touching_block_proxy_row_id_impl,
    _compute_panel_corners,
    _quadrature_orders_for_tol,
    classify_panel_pair,
)
from volumential.fmm.compressed_bbq.geometry import (
    IntrinsicPatchSurface,
    build_intrinsic_patch_surface,
    closest_point_on_patch_batch,
    make_ellipsoid_patch_surface,
    make_sphere_patch_surface,
    make_wavy_torus_patch_surface,
)
from volumential.fmm.compressed_bbq.kernels import (
    VALID_SETUP_MODES,
    BBQKernelSpec,
    KernelFamily,
    PairKind,
    eval_windowed_kernel,
    greens_boundary_data_3d,
)


@dataclass(frozen=True)
class FarFieldFMMCost:
    """Honest counted FLOPs and storage for smooth far-field FMM (List 2+)."""

    expansion_order: int
    n_leaf_boxes: int
    setup_flops: int
    apply_flops: int
    storage_scalars: int


def estimate_smooth_far_field_fmm_cost(
    surface: IntrinsicPatchSurface, spec: BBQKernelSpec, tol: float
) -> FarFieldFMMCost:
    """Count exact panel-based separable FMM FLOPs and storage for List 2+."""
    n_p, q = surface.n_panels, surface.quad_order
    pf = 11 if tol <= 5e-10 else (9 if tol <= 5e-8 else 7)
    p1, npw = min(q, max(6, pf - 2)), (pf + 1) * (pf + 2)
    nch = 4 if spec.is_stokeslet else 1
    cf, cv = (4, 2) if spec.is_complex else (1, 1)
    p2m = n_p * 2 * (2 * q * p1 * (q + p1)) * nch * cv
    m2l = n_p * min(max(n_p - 9, 0), 27) * 2 * npw * nch * cf
    return FarFieldFMMCost(
        pf, n_p,
        int(n_p * 4 * q * p1 * p1 + 189 * npw * 20 * cf),
        int(p2m + m2l + round(0.15 * p2m)),
        int((n_p * 2 * npw + 189 * npw) * nch * cv),
    )


@dataclass(frozen=True)
class CompressedBBQConfig:
    """Configuration for :class:`CompressedBBQOperator`."""

    kernel: BBQKernelSpec = BBQKernelSpec()  # noqa: RUF009
    tol: float = 1e-10
    windowed_dmk: bool = False
    sigma_ratio: float = 0.058
    setup_mode: Literal["proxy_row_id", "full_dense_svd"] = "proxy_row_id"
    seam_strip_split: bool = False
    bbq_order: int | None = None
    use_native_c: bool = False

    def __post_init__(self) -> None:
        if not (0.0 < self.tol <= 0.1):
            raise ValueError(f"tol must lie in (0, 0.1], got {self.tol!r}")
        if not (0.04 <= self.sigma_ratio <= 0.5):
            raise ValueError(
                f"sigma_ratio must lie in [0.04, 0.5], got {self.sigma_ratio!r}"
            )
        if self.setup_mode not in VALID_SETUP_MODES:
            raise ValueError(f"Unsupported setup_mode: {self.setup_mode!r}")


@dataclass(frozen=True)
class PairClassStats:
    """Rank, compression, storage, and FLOP statistics for one pair class."""

    pair_kind: Literal["edge_sharing", "vertex_sharing", "near_non_touching"]
    n_pairs: int
    n_compressed_pairs: int
    n_dense_fallback_pairs: int
    mean_rank: float
    median_rank: float
    max_rank: int
    storage_scalars: int
    dense_equivalent_scalars: int
    compression_ratio: float
    apply_flops: int
    setup_flops: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize pair-class statistics to a JSON-friendly dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ApplyExecutionCounters:
    """Runtime execution counters recorded directly inside apply routines."""

    near_short_matvec_flops: int = 0
    upsample_density_flops: int = 0
    near_long_kernel_evals: int = 0
    near_long_matvec_flops: int = 0
    mid_upsampled_kernel_evals: int = 0
    mid_upsampled_matvec_flops: int = 0
    far_direct_kernel_evals: int = 0
    far_direct_matvec_flops: int = 0


@dataclass(frozen=True)
class BBQCostMetrics:
    """Exact four-component counted work, storage, and rank diagnostics."""

    n_panels: int
    quad_order: int
    n_b: int
    n_near_pairs: int
    mean_rank: float
    max_rank: int
    mean_skel_rows_evaluated: float
    self_storage_scalars: int
    nbr_storage_scalars: int
    near_storage_scalars: int
    far_storage_scalars: int
    total_storage_scalars: int
    near_apply_flops: int
    far_apply_flops: int
    total_apply_flops: int
    self_setup_flops: int
    nbr_setup_flops: int
    far_setup_flops: int
    total_setup_flops: int
    setup_ms: float
    windowed_dmk: bool = False
    q_up_long: int = 0
    q_mid: int = 0
    n_mid_pairs: int = 0
    near_short_apply_flops: int = 0
    near_long_upsampled_apply_flops: int = 0
    near_long_kernel_evals: int = 0
    near_long_matvec_flops: int = 0
    mid_upsampled_apply_flops: int = 0
    mid_upsampled_kernel_evals: int = 0
    mid_upsampled_matvec_flops: int = 0
    upsample_density_apply_flops: int = 0
    far_list2_fmm_apply_flops: int = 0
    upsample_storage_scalars: int = 0
    upsample_setup_flops: int = 0
    pair_class_stats: tuple[PairClassStats, ...] = ()


def _build_upsampling_table(
    surface: IntrinsicPatchSurface, q_out: int, *, retain_l2d: bool = False
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, int, int
]:
    """Build panel-local upsampled chart nodes, normals, weights, and basis."""
    n_p, q, mo = surface.n_panels, surface.quad_order, q_out * q_out
    gx, gw = cached_leggauss(q_out)
    u1, _ = lagrange_1d_val_deriv(surface.gl_x, gx)
    gu, gv = np.meshgrid(gx, gx, indexing="ij")
    lu, du = lagrange_1d_val_deriv(surface.gl_x, gu.ravel())
    lv, dv = lagrange_1d_val_deriv(surface.gl_x, gv.ravel())
    pts, nrm, jac = eval_intrinsic_patch_chart_batched(
        surface.panel_nodes.reshape(n_p, q, q, 3), lu, du, lv, dv
    )
    un = np.ascontiguousarray(pts, np.float64)
    unrm = np.ascontiguousarray(nrm, np.float64)
    uw = np.ascontiguousarray(
        jac * (gw[:, None] * gw[None]).ravel()[None], np.float64
    )
    l2d = (
        np.ascontiguousarray(
            (lu[:, :, None] * lv[:, None]).reshape(mo, surface.n_b), np.float64
        )
        if retain_l2d else None
    )
    sfl = int(18 * n_p * mo * surface.n_b + n_p * mo * 16)
    lsz = 0 if l2d is None else l2d.size
    st = int(un.size + unrm.size + uw.size + u1.size + lsz)
    return np.ascontiguousarray(u1, np.float64), un, unrm, uw, l2d, sfl, st


class CompressedBBQOperator:
    """Compressed Local-Ball Expansion (BBQ) 3D surface layer-potential solver."""

    _build_touching_block_proxy_row_id = _build_touching_block_proxy_row_id_impl
    _build_touching_block_proxy_row_id_full = (
        _build_touching_block_proxy_row_id_full_impl
    )
    _build_touching_block_full_dense_svd = _build_touching_block_full_dense_svd_impl
    _safe_ball_radius = _safe_ball_radius_impl

    def __init__(
        self, surface: IntrinsicPatchSurface,
        config: CompressedBBQConfig | None = None,
    ) -> None:
        self.surface = surface
        self.config = CompressedBBQConfig() if config is None else config
        self.spec = self.config.kernel
        bo = self.config.bbq_order
        self._bbq_order = (
            int(bo) if bo is not None else (14 if self.config.tol <= 5e-8 else 12)
        )
        t0 = time.perf_counter()
        nrs, nas, nsn, spw, bw = _quadrature_orders_for_tol(self.config.tol)
        an = surface.metric_anisotropy
        ppw = min(2.4, max(1.0, 2.6 / max(an, 1.0)))
        self._n_rad_s = max(nrs, surface.quad_order + 1)
        self._n_ang_s = max(nas, 13) if an > 1.7 else nas
        self._n_sinh_n = max(nsn, surface.quad_order)
        self._sinh_pw = min(spw, 2.0 if an > 1.5 else spw)
        heff = min(surface.mean_panel_h, 1.35 * surface.min_panel_h)
        wd = self.config.windowed_dmk
        self.sigma: float | None = (
            float(self.config.sigma_ratio * heff) if wd else None
        )
        beta = math.sqrt(-math.log(max(0.05 * self.config.tol, 1e-16))) + 0.35
        self._r_supp = beta * self.sigma if self.sigma is not None else float("inf")
        cd = np.linalg.norm(
            surface.panel_centers[:, None] - surface.panel_centers[None], axis=-1
        )
        self._panel_corners = _compute_panel_corners(surface)
        self._build_panel_lists(cd)
        up_fl, up_st = self._build_on_surface_upsampling(bw)
        self._near_part: Literal["full", "short"] = "short" if wd else "full"
        up_arg = (
            (self._up_nodes, self._up_normals, self._up_weights, self._up_1d)
            if wd else None
        )
        self.self_blocks, sqev, sfl = _build_self_patch_blocks(
            surface, self.spec, part=self._near_part, sigma=self.sigma,
            n_rad=self._n_rad_s, n_ang=self._n_ang_s, psi_panel_width=ppw,
            up_self=up_arg,  # type: ignore[arg-type]
        )
        self._avg_self_quad_per_node = float(sqev) / max(surface.n_nodes, 1)
        opfl = 0.5 if self.spec.is_double else 0.25 * surface.mean_panel_h
        sbr = self.self_blocks[:, 0] if self.spec.is_stokeslet else self.self_blocks
        pnrm = [
            max(float(np.linalg.norm(sbr[i], 2)), opfl, 1e-15)
            for i in range(surface.n_panels)
        ]
        blks, nbr_fl, nnp, skc, precs = [], 0, 0, [], []
        un, vn = (
            a.ravel() for a in np.meshgrid(surface.gl_x, surface.gl_x, indexing="ij")
        )
        for i in range(surface.n_panels):
            pi, rn = surface.panel_nodes[i], pnrm[i]
            for j in self._near_neighbors[i]:
                nnp += 1
                pk = classify_panel_pair(
                    surface, i, j, panel_corners=self._panel_corners
                )
                if self.config.setup_mode != "proxy_row_id":
                    b, fl, nsk = self._build_touching_block_full_dense_svd(
                        i, j, pi, rn, pair_kind=pk
                    )
                    pbl = [b] if b.rank > 0 else []
                elif wd:
                    b, fl, nsk = self._build_touching_block_proxy_row_id(
                        i, j, pi, rn, un, vn, pair_kind=pk
                    )
                    pbl = [b] if b.rank > 0 else []
                else:
                    pbl, fl, nsk = self._build_touching_block_proxy_row_id_full(
                        i, j, pi, rn, pair_kind=pk
                    )
                nbr_fl += fl
                skc.append(nsk)
                blks.extend(pbl)
                precs.append((pk, pbl, fl))
        self.near_blocks: tuple[CompressedBlock, ...] = tuple(blks)
        self.far_fmm_cost = estimate_smooth_far_field_fmm_cost(
            surface, self.spec, self.config.tol
        )
        self.cost_metrics = self._compute_cost_metrics(
            nnp, sfl, nbr_fl, up_fl, up_st, skc, precs,
            (time.perf_counter() - t0) * 1e3,
        )
        self.last_near_counters = ApplyExecutionCounters()
        self.last_far_counters = ApplyExecutionCounters()
        self.last_apply_counters = ApplyExecutionCounters()
        self.last_near_apply_ms = self.last_far_apply_ms = 0.0
        self.last_near_long_apply_ms = self.last_mid_apply_ms = 0.0
        self.last_far_direct_apply_ms = 0.0
        self._bbq_q_up, self._bbq_up_1d = self._q_up, self._up_1d
        self._bbq_up_nodes, self._bbq_up_normals, self._bbq_up_weights = (
            self._up_nodes, self._up_normals, self._up_weights,
        )
        self.off_surface_upsample_setup_flops = 0
        self.off_surface_upsample_storage_scalars = 0

    def _build_panel_lists(self, cd: np.ndarray) -> None:
        """Partition panel pairs into near, mid, and far interaction lists."""
        s, nl, ml, fl = self.surface, [], [], []
        for i in range(s.n_panels):
            cur = set(s.touching_neighbors[i])
            rsum = s.panel_radii[i] + s.panel_radii
            if self.config.windowed_dmk:
                lim = self._r_supp + 0.05 * s.max_panel_h
                for j in map(int, np.flatnonzero(cd[i] <= rsum + lim)):
                    if j != i and j not in cur and float(
                        np.min(np.linalg.norm(
                            s.panel_nodes[i][:, None] - s.panel_nodes[j][None],
                            axis=-1,
                        ))
                    ) <= lim:
                        cur.add(j)
            else:
                cur.update(
                    int(j) for j in np.flatnonzero(cd[i] <= 0.85 * rsum)
                    if int(j) != i
                )
            fm = np.ones(s.n_panels, bool)
            fm[[i, *cur]] = False
            mm = (
                fm & (cd[i] <= 0.85 * rsum)
                if self.config.windowed_dmk else np.zeros(s.n_panels, bool)
            )
            nl.append(tuple(sorted(cur)))
            ml.append(tuple(int(k) for k in np.flatnonzero(mm)))
            fl.append(tuple(int(k) for k in np.flatnonzero(fm & ~mm)))
        self._near_neighbors, self._mid_neighbors, self._far_neighbors = (
            tuple(nl), tuple(ml), tuple(fl),
        )

    def _build_on_surface_upsampling(self, bw: float) -> tuple[int, int]:
        """Build on-surface upsampling tables when ``windowed_dmk`` needs them."""
        s = self.surface
        self._q_up = self._q_mid = 0
        self._up_1d = self._up_nodes = self._up_normals = self._up_weights = None
        self._up_l2d = self._mid_1d = self._mid_nodes = self._mid_normals = None
        self._mid_weights = None
        ufl = ust = 0
        if self.config.windowed_dmk:
            assert self.sigma is not None
            qr = max(math.ceil(bw * s.max_panel_h / self.sigma), s.quad_order + 8)
            self._q_up = qr + (qr % 2)
            (
                self._up_1d, self._up_nodes, self._up_normals, self._up_weights,
                self._up_l2d, ufl, ust,
            ) = _build_upsampling_table(
                s, self._q_up,
                retain_l2d=(self.config.setup_mode == "full_dense_svd"),
            )
            if sum(len(m) for m in self._mid_neighbors) > 0:
                qmr = s.quad_order + (6 if self.config.tol <= 5e-8 else 4)
                self._q_mid = qmr + (qmr % 2)
                (
                    self._mid_1d, self._mid_nodes, self._mid_normals,
                    self._mid_weights, _, f2, s2,
                ) = _build_upsampling_table(s, self._q_mid, retain_l2d=False)
                ufl, ust = ufl + f2, ust + s2
        return ufl, ust

    def _compute_cost_metrics(
        self, n_near: int, sfl: int, nfl: int, ufl: int, ust: int, skc: list[int],
        precs: list[tuple[PairKind, list[CompressedBlock], int]], setup_ms: float,
    ) -> BBQCostMetrics:
        """Assemble exact 4-component storage, FLOP, and per-class cost metrics."""
        np_, nb, q = self.surface.n_panels, self.surface.n_b, self.surface.quad_order
        nmid, vc = sum(len(m) for m in self._mid_neighbors), self.spec.is_complex
        mnc = vc and (self._near_part == "full")
        cs = 2 if mnc else 1
        sts, stf = (6, 18) if self.spec.is_stokeslet else (1, 2)
        sst = np_ * sts * cs * nb * nb
        nst = sum(b.storage_scalars for b in self.near_blocks)
        near_st = sst + nst + ust
        cmv = 4 if mnc else (2 if vc else 1)
        nsa = int(
            np_ * stf * cmv * nb * nb
            + sum(b.apply_flops_for_vector(vc) for b in self.near_blocks)
        )
        cker = 28 if self.spec.is_stokeslet else (24 if vc else 18)
        cvu = 3 if self.spec.is_stokeslet else (2 if vc else 1)
        mvf = 18 if self.spec.is_stokeslet else (8 if vc else 2)

        def _uc(n_p: int, qo: int) -> tuple[int, int, int, int]:
            if qo <= 0:
                return 0, 0, 0, 0
            uf, ke = int(np_ * 2 * q * qo * (q + qo) * cvu), int(n_p * nb * qo * qo)
            return uf, ke, int(ke * mvf), int(uf + ke * (cker + mvf))

        qu = self._q_up if self.config.windowed_dmk else 0
        ulf, nlk, nlm, nla = _uc(np_ + n_near, qu)
        umf, mdk, mdm, mda = _uc(nmid, self._q_mid if nmid > 0 else 0)
        ffa = int(self.far_fmm_cost.apply_flops)
        na, fa, deq1, cstats = nsa + nla, mda + ffa, sts * cs * nb * nb, []
        for pk in ("edge_sharing", "vertex_sharing", "near_non_touching"):
            rs = [r for r in precs if r[0] == pk]
            if not rs:
                continue
            rks = [sum(b.rank for b in bl) for _, bl, _ in rs]
            ndf = sum(1 for _, bl, _ in rs if len(bl) == 1 and bl[0].is_dense_active)
            cst = sum(sum(b.storage_scalars for b in bl) for _, bl, _ in rs)
            cap = sum(
                sum(b.apply_flops_for_vector(vc) for b in bl) for _, bl, _ in rs
            )
            deq = len(rs) * deq1
            cstats.append(PairClassStats(
                pk, len(rs), len(rs) - ndf, ndf, float(np.mean(rks)),
                float(np.median(rks)), int(np.max(rks)), int(cst), int(deq),
                float(cst) / max(deq, 1), int(cap), int(sum(fl for _, _, fl in rs)),
            ))
        prks = [sum(b.rank for b in bl) for _, bl, _ in precs if bl]
        return BBQCostMetrics(
            np_, q, nb, n_near, float(np.mean(prks)) if prks else 0.0,
            int(np.max(prks)) if prks else 0, float(np.mean(skc)) if skc else 0.0,
            sst, nst, near_st, self.far_fmm_cost.storage_scalars,
            near_st + self.far_fmm_cost.storage_scalars, na, fa, na + fa, sfl, nfl,
            self.far_fmm_cost.setup_flops,
            sfl + nfl + ufl + self.far_fmm_cost.setup_flops,
            setup_ms, self.config.windowed_dmk, self._q_up, self._q_mid, nmid, nsa,
            nla, nlk, nlm, mda, mdk, mdm, ulf + umf, ffa, ust, ufl, tuple(cstats),
        )

    def _ensure_off_surface_upsampling(self) -> None:
        """Lazily build moderate panel upsampling for off-surface BBQ balls."""
        if self._bbq_up_nodes is not None:
            return
        qr = self.surface.quad_order + 8
        self._bbq_q_up = qr + (qr % 2)
        (
            self._bbq_up_1d, self._bbq_up_nodes, self._bbq_up_normals,
            self._bbq_up_weights, _, sfl, sst,
        ) = _build_upsampling_table(self.surface, self._bbq_q_up, retain_l2d=False)
        self.off_surface_upsample_setup_flops = sfl
        self.off_surface_upsample_storage_scalars = sst

    def apply_near(self, density: np.ndarray) -> np.ndarray:
        """Apply only the compressed near-patch operator (self + touching)."""
        t0 = time.perf_counter()
        np_, nb, dens = self.surface.n_panels, self.surface.n_b, np.asarray(density)
        is_st, vc = self.spec.is_stokeslet, bool(np.iscomplexobj(dens))
        sc = bool(np.iscomplexobj(self.self_blocks))
        dt = np.float64 if is_st else (np.complex128 if (vc or sc) else np.float64)
        if is_st:
            sp = dens.reshape(np_, nb, 3).astype(np.float64, copy=False)
            sb, fx, fy, fz = self.self_blocks, sp[:, :, 0], sp[:, :, 1], sp[:, :, 2]
            out = np.stack([
                np.einsum("pab,pb->pa", sb[:, a], fx)
                + np.einsum("pab,pb->pa", sb[:, b], fy)
                + np.einsum("pab,pb->pa", sb[:, c], fz)
                for a, b, c in ((0, 1, 2), (1, 3, 4), (2, 4, 5))
            ], axis=-1)
            nmv = np_ * 18 * nb * nb
        else:
            sp = dens.reshape(np_, nb).astype(dt, copy=False)
            out = np.einsum("pab,pb->pa", self.self_blocks, sp).astype(
                dt, copy=False
            )
            nmv = np_ * 2 * (4 if sc else (2 if vc else 1)) * nb * nb
        for blk in self.near_blocks:
            i, sj = blk.target_patch, sp[blk.source_patch, blk.col_idx]
            ab = blk.v_factor if blk.v_factor is not None else blk.u_factor
            cmv = 1 if is_st else (4 if np.iscomplexobj(ab) else (2 if vc else 1))
            if blk.is_dense_active or blk.v_factor is None:
                val = (
                    _apply_sym6_vec(blk.u_factor, sj) if is_st else blk.u_factor @ sj
                )
                out[i, blk.row_idx] += val
                nmv += (3 if is_st else 2 * cmv) * int(blk.u_factor.size)
            else:
                v_in = (
                    np.concatenate([sj[:, 0], sj[:, 1], sj[:, 2]]) if is_st else sj
                )
                z = blk.v_factor @ v_in
                nmv += 2 * cmv * int(blk.v_factor.size)
                if blk.skel_rows is not None and blk.rest_rows is not None:
                    if is_st:
                        mr = len(blk.row_idx)
                        res = np.empty(3 * mr)
                        res[blk.skel_rows] = z
                        if len(blk.rest_rows) > 0:
                            res[blk.rest_rows] = blk.u_factor @ z
                            nmv += 2 * int(blk.u_factor.size)
                        out[i, blk.row_idx] += res.reshape(3, mr).T
                    else:
                        out[i, blk.skel_rows] += z
                        if len(blk.rest_rows) > 0:
                            out[i, blk.rest_rows] += blk.u_factor @ z
                            nmv += 2 * cmv * int(blk.u_factor.size)
                else:
                    res = blk.u_factor @ z
                    nmv += 2 * cmv * int(blk.u_factor.size)
                    out[i, blk.row_idx] += (
                        res.reshape(3, len(blk.row_idx)).T if is_st else res
                    )
        self.last_near_counters = ApplyExecutionCounters(near_short_matvec_flops=nmv)
        self.last_near_apply_ms = (time.perf_counter() - t0) * 1e3
        return out.reshape((np_ * nb, 3) if is_st else (np_ * nb,))

    def _upsample_density_with_table(
        self, density: np.ndarray, l1: np.ndarray, q_out: int
    ) -> tuple[np.ndarray, int]:
        """Separably upsample patch density using ``l1`` and return exact FLOPs."""
        np_, q = self.surface.n_panels, self.surface.quad_order
        if self.spec.is_stokeslet:
            t = np.einsum("ia,pabd->pibd", l1, density.reshape(np_, q, q, 3))
            out = np.einsum("jb,pibd->pijd", l1, t).reshape(np_, q_out * q_out, 3)
            return out, int(np_ * 6 * q * q_out * (q + q_out))
        t = np.einsum("ia,pab->pib", l1, density.reshape(np_, q, q))
        cv = 2 if np.iscomplexobj(density) else 1
        out = np.einsum("jb,pib->pij", l1, t).reshape(np_, q_out * q_out)
        return out, int(np_ * 2 * q * q_out * (q + q_out) * cv)

    def _upsample_density(self, density: np.ndarray) -> np.ndarray:
        """Separably upsample patch density for off-surface BBQ balls."""
        self._ensure_off_surface_upsampling()
        assert self._bbq_up_1d is not None
        return self._upsample_density_with_table(
            density, self._bbq_up_1d, self._bbq_q_up
        )[0]

    def apply_far(self, density: np.ndarray) -> np.ndarray:
        """Evaluate the smooth far/long-range part of the layer potential."""
        tall = time.perf_counter()
        np_, nb, dens = self.surface.n_panels, self.surface.n_b, np.asarray(density)
        is_st = self.spec.is_stokeslet
        is_c = (not is_st) and (self.spec.is_complex or bool(np.iscomplexobj(dens)))
        dt = np.complex128 if is_c else np.float64
        psh = (np_, nb, 3) if is_st else (np_, nb)
        dp = dens.reshape(psh).astype(dt, copy=False)
        pw = self.surface.panel_weights
        sw, out = dp * (pw[:, :, None] if is_st else pw), np.zeros(psh, dt)
        mvm = (
            18 if is_st
            else (8 if self.spec.is_complex else (4 if np.iscomplexobj(dens) else 2))
        )
        up_fl, tms, kes = 0, [0.0, 0.0, 0.0], [0, 0, 0]

        def _prep(
            l1: np.ndarray | None, w: np.ndarray | None, qo: int, slot: int
        ) -> np.ndarray | None:
            nonlocal up_fl
            if qo <= 0 or l1 is None or w is None:
                return None
            t0 = time.perf_counter()
            ru, ufl = self._upsample_density_with_table(dp, l1, qo)
            up_fl += ufl
            tms[slot] += time.perf_counter() - t0
            return ru * (w[:, :, None] if is_st else w)

        s_up = _prep(
            self._up_1d, self._up_weights,
            self._q_up if self.config.windowed_dmk else 0, 0,
        )
        s_md = _prep(
            self._mid_1d, self._mid_weights,
            self._q_mid if self.cost_metrics.n_mid_pairs > 0 else 0, 1,
        )

        def _acc(
            i: int, ids: list[int] | tuple[int, ...], sn: np.ndarray | None,
            snrm: np.ndarray | None, ssw: np.ndarray | None,
            part: Literal["full", "long"], slot: int,
        ) -> None:
            if not ids or sn is None or ssw is None:
                return
            t0, ia = time.perf_counter(), np.array(ids, np.int32)
            ti, sp = self.surface.panel_nodes[i], sn[ia].reshape(-1, 3)
            n_arg = (
                snrm[ia].reshape(-1, 3)[None]
                if (self.spec.is_double and snrm is not None) else None
            )
            kv = eval_windowed_kernel(
                ti[:, None] - sp[None], n_arg, self.spec,
                part=part, sigma=self.sigma if part == "long" else None,
            )
            out[i] += (
                _apply_sym6_vec(kv, ssw[ia].reshape(-1, 3))
                if is_st else (kv @ ssw[ia].reshape(-1))
            )
            kes[slot] += len(ti) * len(sp)
            tms[slot] += time.perf_counter() - t0

        for i in range(np_):
            _acc(
                i, self._far_neighbors[i], self.surface.panel_nodes,
                self.surface.panel_normals, sw, "full", 2,
            )
            _acc(
                i, self._mid_neighbors[i], self._mid_nodes,
                self._mid_normals, s_md, "full", 1,
            )
            if self.config.windowed_dmk:
                _acc(
                    i, sorted({i, *self._near_neighbors[i]}), self._up_nodes,
                    self._up_normals, s_up, "long", 0,
                )
        self.last_far_counters = ApplyExecutionCounters(
            0, up_fl, kes[0], mvm * kes[0],
            kes[1], mvm * kes[1], kes[2], mvm * kes[2],
        )
        self.last_far_apply_ms = (time.perf_counter() - tall) * 1e3
        self.last_near_long_apply_ms = tms[0] * 1e3
        self.last_mid_apply_ms, self.last_far_direct_apply_ms = (
            tms[1] * 1e3, tms[2] * 1e3,
        )
        return out.reshape((np_ * nb, 3) if is_st else (np_ * nb,))

    def evaluate(self, density: np.ndarray) -> np.ndarray:
        """Evaluate the full on-surface layer potential (near + far)."""
        res = self.apply_near(density) + self.apply_far(density)
        self.last_apply_counters = replace(
            self.last_far_counters,
            near_short_matvec_flops=self.last_near_counters.near_short_matvec_flops,
        )
        return res

    def build_local_ball(
        self, center: np.ndarray, radius: float, density: np.ndarray,
        *, order: int | None = None,
    ) -> LocalBallExpansion:
        """Build an analytic :class:`LocalBallExpansion` around ``center``."""
        return _build_local_ball_impl(self, center, radius, density, order=order)

    def evaluate_off_surface(
        self, targets: np.ndarray, density: np.ndarray,
        *, order: int | None = None, return_ball_count: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, int]:
        """Evaluate layer potential at arbitrary off-surface points using BBQ."""
        return _evaluate_off_surface_impl(
            self, targets, density, order=order, return_ball_count=return_ball_count
        )


@dataclass(frozen=True)
class ReferenceCostReport:
    """Counted FLOPs, storage, and accuracy for one method in the benchmark."""

    method: str
    near_storage_scalars: int
    far_storage_scalars: int
    total_storage_scalars: int
    near_apply_flops: int
    far_apply_flops: int
    total_apply_flops: int
    near_setup_flops: int
    far_setup_flops: int
    total_setup_flops: int
    solve_flops: int
    rel_l2_error: float | None = None


class PolarDuffyQuadratureReference:
    """Internal uncompressed polar/sinh-radial Duffy quadrature reference."""

    def __init__(
        self, surface: IntrinsicPatchSurface, spec: BBQKernelSpec,
        tol: float = 1e-10, *, sample_panels: int | None = None,
    ) -> None:
        self.surface, self.spec, self.tol = surface, spec, float(tol)
        nrs, nas, _, _, _ = _quadrature_orders_for_tol(tol)
        an = surface.metric_anisotropy
        nrs = max(nrs, surface.quad_order + 1)
        ppw = min(2.4, max(1.0, 2.6 / max(an, 1.0)))
        nas = max(nas, 13) if an > 1.7 else nas
        nrn = surface.quad_order + (1 if tol <= 5e-8 else 0)
        nan, ppwn = (12 if tol <= 5e-8 else 10), min(2.0, ppw)
        tpw = 2.0 if tol <= 5e-8 else 2.4
        np_, nb, glx = surface.n_panels, surface.n_b, surface.gl_x
        ur, vr = (a.ravel() for a in np.meshgrid(glx, glx, indexing="ij"))
        mself = sum(
            len(build_polar_sinh_rule(
                float(ur[a]), float(vr[a]), 0.0,
                n_rad=nrs, n_ang=nas, psi_panel_width=ppw,
            )[0])
            for a in range(nb)
        )
        self.avg_self_quad_per_target = mself / max(nb, 1)
        pids = (
            list(range(np_)) if (sample_panels is None or sample_panels >= np_)
            else list(range(0, np_, max(1, np_ // sample_panels)))[:sample_panels]
        )
        s0 = build_intrinsic_patch_surface(
            surface.panel_nodes[:1], surface.quad_order, name="_p0"
        )
        self._sample_self_block: np.ndarray | None = _build_self_patch_blocks(
            s0, spec, part="full", n_rad=nrs, n_ang=nas, psi_panel_width=ppw
        )[0][0]
        self._sample_nbr_blocks: dict[int, np.ndarray] = {}
        live = [
            sum(
                len(build_polar_sinh_rule(
                    float(us[a]), float(vs[a]), max(float(ds[a]), 1e-6),
                    n_rad=nrn, n_ang=nan, psi_panel_width=ppwn, tau_panel_width=tpw,
                )[0])
                for a in range(nb)
            )
            for i in pids for j in surface.touching_neighbors[i]
            for us, vs, _, ds in [
                closest_point_on_patch_batch(
                    surface.panel_nodes[i], surface.panel_nodes[j], glx
                )
            ]
        ]
        anq = float(np.mean(live)) if live else float(nb * 6 * nrn * nan)
        self.avg_nbr_quad_per_target = anq / max(nb, 1)
        self.n_near_pairs = int(sum(len(x) for x in surface.touching_neighbors))
        cker = 28 if spec.is_stokeslet else (24 if spec.is_complex else 18)
        cs, cf, cc = (2, 4, 2) if spec.is_complex else (1, 1, 1)
        nch, stf = (6, 18) if spec.is_stokeslet else (1, 2)
        self.far_fmm_cost = estimate_smooth_far_field_fmm_cost(surface, spec, tol)
        ntot_p = np_ + self.n_near_pairs
        self.near_storage_scalars = int(ntot_p * nch * cs * nb * nb)
        self.near_apply_flops = int(ntot_p * stf * cf * nb * nb)
        pq = cker + 2 * cc * nch * nb
        self.near_setup_flops = int(
            np_ * mself * pq + round(self.n_near_pairs * anq * pq)
        )

    def measure_near_apply_ms(self, n_applies: int = 20) -> float:
        """Measure actual wall time (ms) for ``n_applies`` dense near applies."""
        nb, ntot = self.surface.n_b, self.surface.n_panels + self.n_near_pairs
        rng, is_st = np.random.default_rng(0), self.spec.is_stokeslet
        pool = min(ntot, 64 if is_st else 256)
        if is_st:
            blks = rng.standard_normal((pool, 6, nb, nb))
            vec = rng.standard_normal((pool, nb, 3))
            _ = np.einsum("pab,pb->pa", blks[:, 0], vec[:, :, 0])
        else:
            ic = self.spec.is_complex
            blks = rng.standard_normal((pool, nb, nb)) + (
                1j * rng.standard_normal((pool, nb, nb)) if ic else 0.0
            )
            vec = rng.standard_normal((pool, nb)) + (
                1j * rng.standard_normal((pool, nb)) if ic else 0.0
            )
            _ = np.einsum("pab,pb->pa", blks[: min(pool, 4)], vec[: min(pool, 4)])
        t0 = time.perf_counter()
        for _ in range(n_applies):
            for s0 in range(0, ntot, pool):
                k = min(ntot - s0, pool)
                if is_st:
                    b = blks[:k]
                    fx, fy, fz = vec[:k, :, 0], vec[:k, :, 1], vec[:k, :, 2]
                    for r0, r1, r2 in ((0, 1, 2), (1, 3, 4), (2, 4, 5)):
                        _ = (
                            np.einsum("pab,pb->pa", b[:, r0], fx)
                            + np.einsum("pab,pb->pa", b[:, r1], fy)
                            + np.einsum("pab,pb->pa", b[:, r2], fz)
                        )
                else:
                    _ = np.einsum("pab,pb->pa", blks[:k], vec[:k])
        return (time.perf_counter() - t0) * 1e3

    def to_report(self, n_gmres: int = 20) -> ReferenceCostReport:
        """Build a :class:`ReferenceCostReport` at ``n_gmres`` iterations."""
        ta = self.near_apply_flops + self.far_fmm_cost.apply_flops
        ts = self.near_setup_flops + self.far_fmm_cost.setup_flops
        return ReferenceCostReport(
            "uncompressed_polar_duffy_reference", self.near_storage_scalars,
            self.far_fmm_cost.storage_scalars,
            self.near_storage_scalars + self.far_fmm_cost.storage_scalars,
            self.near_apply_flops, self.far_fmm_cost.apply_flops, ta,
            self.near_setup_flops, self.far_fmm_cost.setup_flops, ts,
            ts + n_gmres * ta,
        )


def _rel_l2(actual: np.ndarray, ref: np.ndarray) -> float:
    """Return relative :math:`L^2` error ``||actual - ref||_2 / ||ref||_2``."""
    return float(
        np.linalg.norm(actual - ref) / max(float(np.linalg.norm(ref)), 1e-30)
    )


@dataclass(frozen=True)
class BBQBenchmarkResult:
    """Head-to-head benchmark record for one ``(geometry, PDE, q, tol)`` case."""

    geometry: str
    kernel_family: str
    layer_kind: str
    param: float
    quad_order: int
    n_panels: int
    n_nodes: int
    tol: float
    n_gmres: int
    windowed_dmk: bool
    seam_strip_split: bool
    greens_identity_err: float
    pde_solution_err: float
    off_surface_max_err: float | None
    off_surface_bbq_balls: int
    mean_rank: float
    max_rank: int
    mean_skel_rows_evaluated: float
    r_set_vs_polar_duffy: float
    r_it_vs_polar_duffy: float
    r_stor_vs_polar_duffy: float
    r_sol_vs_polar_duffy: float
    r_set_vs_full_svd: float
    r_sol_vs_full_svd: float
    compressed_report: ReferenceCostReport
    full_svd_report: ReferenceCostReport
    polar_duffy_report: ReferenceCostReport
    cost_metrics: BBQCostMetrics
    setup_ms: float = 0.0
    apply_near_ms_20: float = 0.0
    apply_near_long_ms_20: float = 0.0
    apply_mid_ms_20: float = 0.0
    apply_far_direct_ms_20: float = 0.0
    polar_duffy_near_apply_ms_20: float = 0.0
    comparison_label: str = "Compressed vs Uncompressed Polar-Duffy Reference"

    def to_dict(self) -> dict[str, Any]:
        """Serialize benchmark result to a JSON-friendly dictionary."""
        cm, skip = self.cost_metrics, {"method", "rel_l2_error"}
        d = asdict(self)
        wt_keys = (
            "setup_ms", "apply_near_ms_20", "apply_near_long_ms_20",
            "apply_mid_ms_20", "apply_far_direct_ms_20",
            "polar_duffy_near_apply_ms_20",
        )
        for k in (
            "compressed_report", "full_svd_report", "polar_duffy_report",
            "cost_metrics", *wt_keys,
        ):
            d.pop(k)
        for rk in (
            "r_set_vs_polar_duffy", "r_it_vs_polar_duffy", "r_stor_vs_polar_duffy",
            "r_sol_vs_polar_duffy", "r_set_vs_full_svd", "r_sol_vs_full_svd",
        ):
            d["R" + rk[1:]] = d.pop(rk)
        comp_d = {
            k: v for k, v in asdict(self.compressed_report).items() if k not in skip
        }
        for k in (
            "self_storage_scalars", "nbr_storage_scalars",
            "upsample_storage_scalars", "upsample_setup_flops",
        ):
            comp_d[k] = getattr(cm, k)
        d["pair_class_stats"] = {
            st.pair_kind: st.to_dict() for st in cm.pair_class_stats
        }
        d["apply_4_component_breakdown"] = {
            k: getattr(cm, k) for k in (
                "q_up_long", "q_mid", "n_mid_pairs", "near_short_apply_flops",
                "near_long_upsampled_apply_flops", "near_long_kernel_evals",
                "near_long_matvec_flops", "mid_upsampled_apply_flops",
                "mid_upsampled_kernel_evals", "mid_upsampled_matvec_flops",
                "upsample_density_apply_flops", "far_list2_fmm_apply_flops",
                "total_apply_flops",
            )
        }
        d["wall_times_ms"] = {
            **{k: getattr(self, k) for k in wt_keys},
            "near_plus_near_long_solve_ms_20": (
                self.setup_ms + self.apply_near_ms_20
                + self.apply_near_long_ms_20 + self.apply_mid_ms_20
            ),
        }
        d["compressed_bbq"] = comp_d
        d["full_dense_svd"] = {
            k: getattr(self.full_svd_report, k) for k in (
                "total_storage_scalars", "total_apply_flops",
                "total_setup_flops", "solve_flops",
            )
        }
        d["uncompressed_polar_duffy_reference"] = {
            k: v for k, v in asdict(self.polar_duffy_report).items() if k not in skip
        }
        return d


def _estimate_full_dense_svd_baseline(
    op: CompressedBBQOperator, polar_ref: PolarDuffyQuadratureReference,
    *, n_gmres: int = 20,
) -> ReferenceCostReport:
    """Compute full dense ``q^2 x q^2`` assembly + ``O(q^6)`` SVD baseline."""
    cm, nb = op.cost_metrics, op.surface.n_b
    mf = (3 * nb) if op.spec.is_stokeslet else nb
    cs = 4 if (op.spec.is_complex and not op.config.windowed_dmk) else 1
    ns = (
        polar_ref.near_setup_flops + int(cm.n_near_pairs * 4 * cs * mf**3)
        + cm.upsample_setup_flops
    )
    ts = ns + cm.far_setup_flops
    return ReferenceCostReport(
        "full_dense_svd", cm.near_storage_scalars, cm.far_storage_scalars,
        cm.total_storage_scalars, cm.near_apply_flops, cm.far_apply_flops,
        cm.total_apply_flops, ns, cm.far_setup_flops, ts,
        ts + n_gmres * cm.total_apply_flops,
    )


def benchmark_compressed_bbq_case(
    surface: IntrinsicPatchSurface, *, kernel_family: KernelFamily = "laplace",
    param: float = 0.0, tol: float = 1e-10, n_gmres: int = 20,
    windowed_dmk: bool = False, seam_strip_split: bool = False,
    sigma_ratio: float = 0.058, exterior_source: np.ndarray | None = None,
    test_off_surface: bool = True, reference_sample_panels: int = 8,
    measure_wall_applies: int = 20,
) -> BBQBenchmarkResult:
    """Run an end-to-end accuracy and honest-cost benchmark on ``surface``."""
    cfg: dict[str, Any] = {
        "tol": tol, "windowed_dmk": windowed_dmk,
        "seam_strip_split": seam_strip_split, "sigma_ratio": sigma_ratio,
    }
    toff = np.stack([
        surface.panel_nodes[0, ab]
        - f * surface.min_panel_h * surface.panel_normals[0, ab]
        for ab in (0, surface.n_b // 2) for f in (1e-3, 1e-2, 1e-1)
    ], axis=0)
    off_err, nb = None, 0
    if kernel_family == "stokeslet":
        spec = BBQKernelSpec("stokeslet", "stokeslet", 0.0)
        op = CompressedBBQOperator(surface, CompressedBBQConfig(kernel=spec, **cfg))
        bv = surface.normals
        perr = gerr = float(
            np.linalg.norm(op.evaluate(bv)) / max(float(np.linalg.norm(bv)), 1e-30)
        )
        if test_off_surface:
            uo, nb = op.evaluate_off_surface(toff, bv, return_ball_count=True)
            off_err = float(np.max(np.linalg.norm(uo, axis=-1)))
    else:
        ssl, spec = (
            BBQKernelSpec(kernel_family, "single", param),
            BBQKernelSpec(kernel_family, "double", param),
        )
        op_sl = CompressedBBQOperator(
            surface, CompressedBBQConfig(kernel=ssl, **cfg)
        )
        op = CompressedBBQOperator(surface, CompressedBBQConfig(kernel=spec, **cfg))
        mr = float(np.max(np.linalg.norm(surface.nodes, axis=-1)))
        x0 = (
            np.array([1.8 * mr, -1.3 * mr, 1.5 * mr])
            if exterior_source is None else np.asarray(exterior_source, float)
        )
        ub, dub = greens_boundary_data_3d(surface.nodes, surface.normals, ssl, x0)
        perr = _rel_l2(op_sl.evaluate(dub) - op.evaluate(ub), 0.5 * ub)
        gerr = (
            _rel_l2(
                op.evaluate(np.ones(surface.n_nodes)), np.full(surface.n_nodes, -0.5)
            )
            if kernel_family == "laplace" else perr
        )
        if test_off_surface:
            uex = greens_boundary_data_3d(toff, np.zeros_like(toff), ssl, x0)[0]
            usl, nb1 = op_sl.evaluate_off_surface(toff, dub, return_ball_count=True)
            udl, nb2 = op.evaluate_off_surface(toff, ub, return_ball_count=True)
            nb, off_err = max(nb1, nb2), _rel_l2(usl - udl, uex)
        bv = ub
    nt, t0 = max(1, int(measure_wall_applies)), time.perf_counter()
    for _ in range(nt):
        _ = op.apply_near(bv)
    nms = (time.perf_counter() - t0) * 1e3 * (float(n_gmres) / float(nt))
    _ = op.apply_far(bv)
    cm = op.cost_metrics
    pref = PolarDuffyQuadratureReference(
        surface, spec, tol, sample_panels=reference_sample_panels
    )
    pms = pref.measure_near_apply_ms(n_applies=nt) * (float(n_gmres) / float(nt))
    prep = pref.to_report(n_gmres=n_gmres)
    srep = _estimate_full_dense_svd_baseline(op, pref, n_gmres=n_gmres)
    meth = (
        "compressed_bbq_windowed_dmk" if windowed_dmk
        else "compressed_bbq_direct_full"
    )
    crep = ReferenceCostReport(
        meth, cm.near_storage_scalars, cm.far_storage_scalars,
        cm.total_storage_scalars, cm.near_apply_flops, cm.far_apply_flops,
        cm.total_apply_flops,
        cm.self_setup_flops + cm.nbr_setup_flops + cm.upsample_setup_flops,
        cm.far_setup_flops, cm.total_setup_flops,
        cm.total_setup_flops + n_gmres * cm.total_apply_flops, perr,
    )
    return BBQBenchmarkResult(
        surface.name, kernel_family, spec.layer_kind, float(param),
        surface.quad_order, surface.n_panels, surface.n_nodes, float(tol),
        int(n_gmres), windowed_dmk, seam_strip_split, gerr, perr, off_err, nb,
        cm.mean_rank, cm.max_rank, cm.mean_skel_rows_evaluated,
        crep.total_setup_flops / max(prep.total_setup_flops, 1),
        crep.total_apply_flops / max(prep.total_apply_flops, 1),
        crep.total_storage_scalars / max(prep.total_storage_scalars, 1),
        crep.solve_flops / max(prep.solve_flops, 1),
        crep.total_setup_flops / max(srep.total_setup_flops, 1),
        crep.solve_flops / max(srep.solve_flops, 1),
        crep, srep, prep, cm, cm.setup_ms, nms,
        op.last_near_long_apply_ms * float(n_gmres),
        op.last_mid_apply_ms * float(n_gmres),
        op.last_far_direct_apply_ms * float(n_gmres), pms,
    )


def run_compressed_bbq_benchmark_suite(
    *, n_gmres: int = 20, tol: float = 1e-10,
    windowed_dmk: bool = False, seam_strip_split: bool = False,
) -> list[BBQBenchmarkResult]:
    """Run the full multi-geometry, multi-PDE Compressed BBQ benchmark suite."""
    cmn: dict[str, Any] = {
        "tol": tol, "n_gmres": n_gmres, "windowed_dmk": windowed_dmk,
        "seam_strip_split": seam_strip_split, "test_off_surface": True,
    }
    s13 = make_sphere_patch_surface(panels_per_face_side=2, quad_order=13)
    h = s13.mean_panel_h
    cases: list[tuple[IntrinsicPatchSurface, KernelFamily, float]] = [
        (make_ellipsoid_patch_surface(4, 10, axes=(1.0, 1.5, 2.5)), "laplace", 0.0),
        (make_wavy_torus_patch_surface(20, 14, 12, wave_amp=0.06), "laplace", 0.0),
        (s13, "laplace", 0.0), (s13, "yukawa", 2.0 / h),
        (s13, "helmholtz", 2.0 / h), (s13, "stokeslet", 0.0),
        (make_sphere_patch_surface(4, 10), "laplace", 0.0),
    ]
    return [
        benchmark_compressed_bbq_case(s, kernel_family=f, param=p, **cmn)
        for s, f, p in cases
    ]
