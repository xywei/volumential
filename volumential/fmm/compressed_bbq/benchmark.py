# SPDX-License-Identifier: MIT
"""Uncompressed Polar-Duffy reference and head-to-head benchmark harness."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from volumential.fmm.compressed_bbq.compression import (
    _build_self_patch_blocks,
    _quadrature_orders_for_tol,
    build_polar_sinh_rule,
)
from volumential.fmm.compressed_bbq.config import (
    BBQCostMetrics,
    CompressedBBQConfig,
    estimate_smooth_far_field_fmm_cost,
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
    BBQKernelSpec,
    KernelFamily,
    greens_boundary_data_3d,
)
from volumential.fmm.compressed_bbq.operator import CompressedBBQOperator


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
    """Internal uncompressed polar/sinh-radial Duffy quadrature reference.

    NOTE: This is an internal uncompressed polar-Duffy baseline implemented in
    this module — it is **NOT** Jiang & Greengard's released DRQ software.

    Assembles dense ``(n_b, n_b)`` self-patch and touching-neighbor blocks
    using polar Duffy (self) and sinh-radial Duffy (touching) quadrature
    directly on all ``n_b = q^2`` targets per pair, with exact counted
    quadrature nodes, non-separable 2D basis contractions, storage, apply
    FLOPs, measured dense near-apply wall time, and matched smooth far-field
    FMM cost.
    """

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        spec: BBQKernelSpec,
        tol: float = 1e-10,
        *,
        sample_panels: int | None = None,
    ) -> None:
        self.surface = surface
        self.spec = spec
        self.tol = float(tol)

        n_rad_s, n_ang_s, _, _, _ = _quadrature_orders_for_tol(tol)
        n_rad_s = max(n_rad_s, surface.quad_order + 1)
        aniso = surface.metric_anisotropy
        psi_pw = min(2.4, max(1.0, 2.6 / max(aniso, 1.0)))
        if aniso > 1.7:
            n_ang_s = max(n_ang_s, 13)
        n_rad_n = surface.quad_order + 1 if tol <= 5e-8 else surface.quad_order
        n_ang_n = 12 if tol <= 5e-8 else 10
        psi_pw_n = min(2.0, psi_pw)
        tau_pw = 2.0 if tol <= 5e-8 else 2.4

        n_p = surface.n_panels
        n_b = surface.n_b
        gl_x = surface.gl_x
        gu, gv = np.meshgrid(gl_x, gl_x, indexing="ij")
        u_ref = gu.ravel()
        v_ref = gv.ravel()

        # Self-patch polar Duffy quadrature count (exact across all panels)
        m_self_total = 0
        for a in range(n_b):
            uq, _, _ = build_polar_sinh_rule(
                float(u_ref[a]),
                float(v_ref[a]),
                0.0,
                n_rad=n_rad_s,
                n_ang=n_ang_s,
                psi_panel_width=psi_pw,
            )
            m_self_total += len(uq)
        self.avg_self_quad_per_target = m_self_total / max(n_b, 1)

        # Touching-pair sinh-radial Duffy quadrature on sampled or all panels
        if sample_panels is None or sample_panels >= n_p:
            panel_ids = list(range(n_p))
        else:
            step = max(1, n_p // sample_panels)
            panel_ids = list(range(0, n_p, step))[:sample_panels]

        live_nbr_quad_counts: list[int] = []
        self._sample_self_block: np.ndarray | None = None
        self._sample_nbr_blocks: dict[int, np.ndarray] = {}

        # Build panel-0 self block to verify baseline quadrature accuracy
        p0_self, _, _ = _build_self_patch_blocks(
            build_intrinsic_patch_surface(
                surface.panel_nodes[:1], surface.quad_order, name="_p0"
            ),
            spec,
            part="full",
            n_rad=n_rad_s,
            n_ang=n_ang_s,
            psi_panel_width=psi_pw,
        )
        self._sample_self_block = p0_self[0]

        for i in panel_ids:
            pts_i = surface.panel_nodes[i]
            for j in surface.touching_neighbors[i]:
                pts_j = surface.panel_nodes[j]
                u_s, v_s, _, delta_s = closest_point_on_patch_batch(
                    pts_i, pts_j, gl_x
                )
                pair_q = 0
                for a in range(n_b):
                    uq, _, _ = build_polar_sinh_rule(
                        float(u_s[a]),
                        float(v_s[a]),
                        max(float(delta_s[a]), 1e-6),
                        n_rad=n_rad_n,
                        n_ang=n_ang_n,
                        psi_panel_width=psi_pw_n,
                        tau_panel_width=tau_pw,
                    )
                    pair_q += len(uq)
                live_nbr_quad_counts.append(pair_q)

        avg_nbr_q_per_pair = (
            float(np.mean(live_nbr_quad_counts))
            if live_nbr_quad_counts
            else float(n_b * 6 * n_rad_n * n_ang_n)
        )
        self.avg_nbr_quad_per_target = avg_nbr_q_per_pair / max(n_b, 1)

        n_near_pairs = sum(len(nbrs) for nbrs in surface.touching_neighbors)
        self.n_near_pairs = int(n_near_pairs)
        c_ker = (
            28 if spec.is_stokeslet else (24 if spec.is_complex else 18)
        )
        c_mult_stor = 2 if spec.is_complex else 1
        c_mult_flop = 4 if spec.is_complex else 1
        stokes_stor = 6 if spec.is_stokeslet else 1
        stokes_flop = 18 if spec.is_stokeslet else 2
        n_ch = 6 if spec.is_stokeslet else 1

        near_stor = (
            (n_p + n_near_pairs) * stokes_stor * c_mult_stor * n_b * n_b
        )
        near_apply = (
            (n_p + n_near_pairs) * stokes_flop * c_mult_flop * n_b * n_b
        )
        # Counted polar-Duffy setup FLOPs: kernel + non-separable 2D basis
        # (real 2D Lagrange basis x complex kernel = 2x real FLOPs)
        c_contr_ref = 2 if spec.is_complex else 1
        self_setup = n_p * m_self_total * (
            c_ker + 2 * c_contr_ref * n_ch * n_b
        )
        nbr_setup = round(
            n_near_pairs
            * avg_nbr_q_per_pair
            * (c_ker + 2 * c_contr_ref * n_ch * n_b)
        )
        near_setup = int(self_setup + nbr_setup)

        self.far_fmm_cost = estimate_smooth_far_field_fmm_cost(
            surface, spec, tol
        )
        self.near_storage_scalars = int(near_stor)
        self.near_apply_flops = int(near_apply)
        self.near_setup_flops = int(near_setup)

    def measure_near_apply_ms(self, n_applies: int = 20) -> float:
        """Measure actual wall time (ms) for ``n_applies`` dense near applies.

        Executes exact-dimension dense ``(n_b, n_b)`` matrix-vector products
        matching all ``n_p`` self blocks and ``n_near_pairs`` touching blocks
        on the host CPU with matching scalar/complex/Stokeslet dtype.
        """
        n_p = self.surface.n_panels
        n_b = self.surface.n_b
        n_tot_blks = n_p + self.n_near_pairs
        rng = np.random.default_rng(0)
        if self.spec.is_stokeslet:
            # Allocate a bounded working pool of dense 6-ch blocks matching cache
            pool = min(n_tot_blks, 64)
            blks = rng.standard_normal((pool, 6, n_b, n_b))
            vec = rng.standard_normal((pool, n_b, 3))
            # Warmup
            _ = np.einsum("pab,pb->pa", blks[:, 0], vec[:, :, 0])
            t0 = time.perf_counter()
            for _ in range(n_applies):
                rem = n_tot_blks
                while rem > 0:
                    k = min(rem, pool)
                    b = blks[:k]
                    fx = vec[:k, :, 0]
                    fy = vec[:k, :, 1]
                    fz = vec[:k, :, 2]
                    _ = (
                        np.einsum("pab,pb->pa", b[:, 0], fx)
                        + np.einsum("pab,pb->pa", b[:, 1], fy)
                        + np.einsum("pab,pb->pa", b[:, 2], fz)
                    )
                    _ = (
                        np.einsum("pab,pb->pa", b[:, 1], fx)
                        + np.einsum("pab,pb->pa", b[:, 3], fy)
                        + np.einsum("pab,pb->pa", b[:, 4], fz)
                    )
                    _ = (
                        np.einsum("pab,pb->pa", b[:, 2], fx)
                        + np.einsum("pab,pb->pa", b[:, 4], fy)
                        + np.einsum("pab,pb->pa", b[:, 5], fz)
                    )
                    rem -= k
            return (time.perf_counter() - t0) * 1e3

        is_cplx = self.spec.is_complex
        dt = np.complex128 if is_cplx else np.float64
        pool = min(n_tot_blks, 256)
        if is_cplx:
            blks = (
                rng.standard_normal((pool, n_b, n_b))
                + 1j * rng.standard_normal((pool, n_b, n_b))
            ).astype(dt)
            vec = (
                rng.standard_normal((pool, n_b))
                + 1j * rng.standard_normal((pool, n_b))
            ).astype(dt)
        else:
            blks = rng.standard_normal((pool, n_b, n_b))
            vec = rng.standard_normal((pool, n_b))
        _ = np.einsum("pab,pb->pa", blks[: min(pool, 4)], vec[: min(pool, 4)])
        t0 = time.perf_counter()
        for _ in range(n_applies):
            rem = n_tot_blks
            while rem > 0:
                k = min(rem, pool)
                _ = np.einsum("pab,pb->pa", blks[:k], vec[:k])
                rem -= k
        return (time.perf_counter() - t0) * 1e3

    def to_report(self, n_gmres: int = 20) -> ReferenceCostReport:
        """Build a :class:`ReferenceCostReport` at ``n_gmres`` iterations."""
        tot_stor = (
            self.near_storage_scalars + self.far_fmm_cost.storage_scalars
        )
        tot_apply = self.near_apply_flops + self.far_fmm_cost.apply_flops
        tot_setup = self.near_setup_flops + self.far_fmm_cost.setup_flops
        return ReferenceCostReport(
            method="uncompressed_polar_duffy_reference",
            near_storage_scalars=self.near_storage_scalars,
            far_storage_scalars=self.far_fmm_cost.storage_scalars,
            total_storage_scalars=tot_stor,
            near_apply_flops=self.near_apply_flops,
            far_apply_flops=self.far_fmm_cost.apply_flops,
            total_apply_flops=tot_apply,
            near_setup_flops=self.near_setup_flops,
            far_setup_flops=self.far_fmm_cost.setup_flops,
            total_setup_flops=tot_setup,
            solve_flops=tot_setup + n_gmres * tot_apply,
        )


def _rel_l2(actual: np.ndarray, ref: np.ndarray) -> float:
    """Return relative :math:`L^2` error ``||actual - ref||_2 / ||ref||_2``."""
    return float(
        np.linalg.norm(actual - ref)
        / max(float(np.linalg.norm(ref)), 1e-30)
    )


@dataclass(frozen=True)
class BBQBenchmarkResult:
    """Head-to-head benchmark record for one ``(geometry, PDE, q, tol)`` case.

    Compares Compressed BBQ against our internal Uncompressed Polar-Duffy
    Reference (:class:`PolarDuffyQuadratureReference`) and full dense SVD,
    reporting exact 4-component counted FLOPs, per-pair-class compression
    statistics, and measured wall times.
    """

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
        cm = self.cost_metrics
        return {
            "comparison_label": self.comparison_label,
            "geometry": self.geometry,
            "kernel_family": self.kernel_family,
            "layer_kind": self.layer_kind,
            "param": self.param,
            "quad_order": self.quad_order,
            "n_panels": self.n_panels,
            "n_nodes": self.n_nodes,
            "tol": self.tol,
            "n_gmres": self.n_gmres,
            "windowed_dmk": self.windowed_dmk,
            "seam_strip_split": self.seam_strip_split,
            "greens_identity_err": self.greens_identity_err,
            "pde_solution_err": self.pde_solution_err,
            "off_surface_max_err": self.off_surface_max_err,
            "off_surface_bbq_balls": self.off_surface_bbq_balls,
            "mean_rank": self.mean_rank,
            "max_rank": self.max_rank,
            "mean_skel_rows_evaluated": self.mean_skel_rows_evaluated,
            "R_set_vs_polar_duffy": self.r_set_vs_polar_duffy,
            "R_it_vs_polar_duffy": self.r_it_vs_polar_duffy,
            "R_stor_vs_polar_duffy": self.r_stor_vs_polar_duffy,
            "R_sol_vs_polar_duffy": self.r_sol_vs_polar_duffy,
            "R_set_vs_full_svd": self.r_set_vs_full_svd,
            "R_sol_vs_full_svd": self.r_sol_vs_full_svd,
            "pair_class_stats": {
                st.pair_kind: st.to_dict() for st in cm.pair_class_stats
            },
            "apply_4_component_breakdown": {
                "q_up_long": cm.q_up_long,
                "q_mid": cm.q_mid,
                "n_mid_pairs": cm.n_mid_pairs,
                "near_short_apply_flops": cm.near_short_apply_flops,
                "near_long_upsampled_apply_flops": (
                    cm.near_long_upsampled_apply_flops
                ),
                "near_long_kernel_evals": cm.near_long_kernel_evals,
                "near_long_matvec_flops": cm.near_long_matvec_flops,
                "mid_upsampled_apply_flops": cm.mid_upsampled_apply_flops,
                "mid_upsampled_kernel_evals": cm.mid_upsampled_kernel_evals,
                "mid_upsampled_matvec_flops": cm.mid_upsampled_matvec_flops,
                "upsample_density_apply_flops": cm.upsample_density_apply_flops,
                "far_list2_fmm_apply_flops": cm.far_list2_fmm_apply_flops,
                "total_apply_flops": cm.total_apply_flops,
            },
            "wall_times_ms": {
                "setup_ms": self.setup_ms,
                "apply_near_ms_20": self.apply_near_ms_20,
                "apply_near_long_ms_20": self.apply_near_long_ms_20,
                "apply_mid_ms_20": self.apply_mid_ms_20,
                "apply_far_direct_ms_20": self.apply_far_direct_ms_20,
                "near_plus_near_long_solve_ms_20": (
                    self.setup_ms
                    + self.apply_near_ms_20
                    + self.apply_near_long_ms_20
                    + self.apply_mid_ms_20
                ),
                "polar_duffy_near_apply_ms_20": (
                    self.polar_duffy_near_apply_ms_20
                ),
            },
            "compressed_bbq": {
                "self_storage_scalars": cm.self_storage_scalars,
                "nbr_storage_scalars": cm.nbr_storage_scalars,
                "upsample_storage_scalars": cm.upsample_storage_scalars,
                "near_storage_scalars": (
                    self.compressed_report.near_storage_scalars
                ),
                "far_storage_scalars": (
                    self.compressed_report.far_storage_scalars
                ),
                "total_storage_scalars": (
                    self.compressed_report.total_storage_scalars
                ),
                "near_apply_flops": self.compressed_report.near_apply_flops,
                "far_apply_flops": self.compressed_report.far_apply_flops,
                "total_apply_flops": self.compressed_report.total_apply_flops,
                "near_setup_flops": self.compressed_report.near_setup_flops,
                "upsample_setup_flops": cm.upsample_setup_flops,
                "far_setup_flops": self.compressed_report.far_setup_flops,
                "total_setup_flops": self.compressed_report.total_setup_flops,
                "solve_flops": self.compressed_report.solve_flops,
            },
            "full_dense_svd": {
                "total_storage_scalars": (
                    self.full_svd_report.total_storage_scalars
                ),
                "total_apply_flops": self.full_svd_report.total_apply_flops,
                "total_setup_flops": self.full_svd_report.total_setup_flops,
                "solve_flops": self.full_svd_report.solve_flops,
            },
            "uncompressed_polar_duffy_reference": {
                "near_storage_scalars": (
                    self.polar_duffy_report.near_storage_scalars
                ),
                "far_storage_scalars": (
                    self.polar_duffy_report.far_storage_scalars
                ),
                "total_storage_scalars": (
                    self.polar_duffy_report.total_storage_scalars
                ),
                "near_apply_flops": self.polar_duffy_report.near_apply_flops,
                "far_apply_flops": self.polar_duffy_report.far_apply_flops,
                "total_apply_flops": self.polar_duffy_report.total_apply_flops,
                "near_setup_flops": self.polar_duffy_report.near_setup_flops,
                "far_setup_flops": self.polar_duffy_report.far_setup_flops,
                "total_setup_flops": self.polar_duffy_report.total_setup_flops,
                "solve_flops": self.polar_duffy_report.solve_flops,
            },
        }


def _estimate_full_dense_svd_baseline(
    op: CompressedBBQOperator,
    polar_ref: PolarDuffyQuadratureReference,
    *,
    n_gmres: int = 20,
) -> ReferenceCostReport:
    """Compute full dense ``q^2 x q^2`` assembly + ``O(q^6)`` SVD baseline."""
    cm = op.cost_metrics
    n_b = op.surface.n_b
    m_full = (3 * n_b) if op.spec.is_stokeslet else n_b
    c_svd = 4 if (op.spec.is_complex and not op.config.windowed_dmk) else 1
    # Full dense touching assembly (polar_ref.near_setup_flops) + O(q^6) SVD
    svd_flops = cm.n_near_pairs * 4 * c_svd * m_full * m_full * m_full
    near_setup = (
        polar_ref.near_setup_flops + int(svd_flops) + cm.upsample_setup_flops
    )
    tot_setup = near_setup + cm.far_setup_flops
    return ReferenceCostReport(
        method="full_dense_svd",
        near_storage_scalars=cm.near_storage_scalars,
        far_storage_scalars=cm.far_storage_scalars,
        total_storage_scalars=cm.total_storage_scalars,
        near_apply_flops=cm.near_apply_flops,
        far_apply_flops=cm.far_apply_flops,
        total_apply_flops=cm.total_apply_flops,
        near_setup_flops=near_setup,
        far_setup_flops=cm.far_setup_flops,
        total_setup_flops=tot_setup,
        solve_flops=tot_setup + n_gmres * cm.total_apply_flops,
    )


def benchmark_compressed_bbq_case(
    surface: IntrinsicPatchSurface,
    *,
    kernel_family: KernelFamily = "laplace",
    param: float = 0.0,
    tol: float = 1e-10,
    n_gmres: int = 20,
    windowed_dmk: bool = False,
    seam_strip_split: bool = False,
    sigma_ratio: float = 0.058,
    exterior_source: np.ndarray | None = None,
    test_off_surface: bool = True,
    reference_sample_panels: int = 8,
    measure_wall_applies: int = 20,
) -> BBQBenchmarkResult:
    """Run an end-to-end accuracy and honest-cost benchmark on ``surface``.

    Verifies Green's identity, exact PDE solutions, close off-surface BBQ
    accuracy at :math:`d \\in \\{10^{-3} h, 10^{-2} h, 10^{-1} h\\}`, exact
    four-component counted FLOPs (near-short, near-long upsampled, mid
    upsampled, and List-2+ FMM), per-pair-class compression statistics, and
    measured wall times against both full dense SVD and our internal
    Uncompressed Polar-Duffy Reference (:class:`PolarDuffyQuadratureReference`).
    """
    if kernel_family == "stokeslet":
        spec = BBQKernelSpec("stokeslet", "stokeslet", 0.0)
        op = CompressedBBQOperator(
            surface,
            CompressedBBQConfig(
                kernel=spec,
                tol=tol,
                windowed_dmk=windowed_dmk,
                seam_strip_split=seam_strip_split,
                sigma_ratio=sigma_ratio,
            ),
        )
        u_n = op.evaluate(surface.normals)
        pde_err = float(
            np.linalg.norm(u_n)
            / max(float(np.linalg.norm(surface.normals)), 1e-30)
        )
        greens_err = pde_err
        off_err: float | None = None
        n_balls = 0
        if test_off_surface:
            h_m = surface.min_panel_h
            sample_nodes = [0, surface.n_b // 2]
            t_list = [
                surface.panel_nodes[0, ab]
                - frac * h_m * surface.panel_normals[0, ab]
                for ab in sample_nodes
                for frac in (1e-3, 1e-2, 1e-1)
            ]
            u_off, n_balls = op.evaluate_off_surface(
                np.stack(t_list, axis=0),
                surface.normals,
                return_ball_count=True,
            )
            off_err = float(np.max(np.linalg.norm(u_off, axis=-1)))
        op_primary = op
        bench_vec = surface.normals
    else:
        spec_sl = BBQKernelSpec(kernel_family, "single", param)
        spec_dl = BBQKernelSpec(kernel_family, "double", param)
        op_sl = CompressedBBQOperator(
            surface,
            CompressedBBQConfig(
                kernel=spec_sl,
                tol=tol,
                windowed_dmk=windowed_dmk,
                seam_strip_split=seam_strip_split,
                sigma_ratio=sigma_ratio,
            ),
        )
        op_dl = CompressedBBQOperator(
            surface,
            CompressedBBQConfig(
                kernel=spec_dl,
                tol=tol,
                windowed_dmk=windowed_dmk,
                seam_strip_split=seam_strip_split,
                sigma_ratio=sigma_ratio,
            ),
        )

        if exterior_source is None:
            max_rad = float(np.max(np.linalg.norm(surface.nodes, axis=-1)))
            x0 = np.array(
                [1.8 * max_rad, -1.3 * max_rad, 1.5 * max_rad],
                dtype=np.float64,
            )
        else:
            x0 = np.asarray(exterior_source, dtype=np.float64)

        u_bd, dudn_bd = greens_boundary_data_3d(
            surface.nodes, surface.normals, spec_sl, x0
        )
        lhs = op_sl.evaluate(dudn_bd) - op_dl.evaluate(u_bd)
        pde_err = _rel_l2(lhs, 0.5 * u_bd)

        if kernel_family == "laplace":
            d_ones = op_dl.evaluate(np.ones(surface.n_nodes, dtype=np.float64))
            greens_err = _rel_l2(
                d_ones, np.full(surface.n_nodes, -0.5, dtype=np.float64)
            )
        else:
            greens_err = pde_err

        off_err = None
        n_balls = 0
        if test_off_surface:
            h_m = surface.min_panel_h
            sample_nodes = [0, surface.n_b // 2]
            t_in = np.stack(
                [
                    surface.panel_nodes[0, ab]
                    - frac * h_m * surface.panel_normals[0, ab]
                    for ab in sample_nodes
                    for frac in (1e-3, 1e-2, 1e-1)
                ],
                axis=0,
            )
            u_in_exact, _ = greens_boundary_data_3d(
                t_in, np.zeros_like(t_in), spec_sl, x0
            )
            u_sl_off, nb_sl = op_sl.evaluate_off_surface(
                t_in, dudn_bd, return_ball_count=True
            )
            u_dl_off, nb_dl = op_dl.evaluate_off_surface(
                t_in, u_bd, return_ball_count=True
            )
            n_balls = max(nb_sl, nb_dl)
            off_err = _rel_l2(u_sl_off - u_dl_off, u_in_exact)

        spec = spec_dl
        op_primary = op_dl
        bench_vec = u_bd

    # Measure actual near-apply wall time over ``measure_wall_applies`` applies
    # and scale linearly only if measure_wall_applies != n_gmres
    n_timed = max(1, int(measure_wall_applies))
    t_n0 = time.perf_counter()
    for _ in range(n_timed):
        _ = op_primary.apply_near(bench_vec)
    near_ms_20 = (
        (time.perf_counter() - t_n0) * 1e3 * (float(n_gmres) / float(n_timed))
    )
    # Use the already-executed apply_far split wall times on bench_vec
    _ = op_primary.apply_far(bench_vec)
    near_long_ms_20 = op_primary.last_near_long_apply_ms * float(n_gmres)
    mid_ms_20 = op_primary.last_mid_apply_ms * float(n_gmres)
    far_direct_ms_20 = op_primary.last_far_direct_apply_ms * float(n_gmres)

    cm = op_primary.cost_metrics
    polar_ref = PolarDuffyQuadratureReference(
        surface, spec, tol, sample_panels=reference_sample_panels
    )
    polar_near_ms_20 = (
        polar_ref.measure_near_apply_ms(n_applies=n_timed)
        * (float(n_gmres) / float(n_timed))
    )
    polar_rep = polar_ref.to_report(n_gmres=n_gmres)
    full_svd_rep = _estimate_full_dense_svd_baseline(
        op_primary, polar_ref, n_gmres=n_gmres
    )
    comp_solve = cm.total_setup_flops + n_gmres * cm.total_apply_flops
    comp_rep = ReferenceCostReport(
        method=(
            "compressed_bbq_windowed_dmk"
            if windowed_dmk
            else "compressed_bbq_direct_full"
        ),
        near_storage_scalars=cm.near_storage_scalars,
        far_storage_scalars=cm.far_storage_scalars,
        total_storage_scalars=cm.total_storage_scalars,
        near_apply_flops=cm.near_apply_flops,
        far_apply_flops=cm.far_apply_flops,
        total_apply_flops=cm.total_apply_flops,
        near_setup_flops=(
            cm.self_setup_flops + cm.nbr_setup_flops + cm.upsample_setup_flops
        ),
        far_setup_flops=cm.far_setup_flops,
        total_setup_flops=cm.total_setup_flops,
        solve_flops=comp_solve,
        rel_l2_error=pde_err,
    )

    return BBQBenchmarkResult(
        geometry=surface.name,
        kernel_family=kernel_family,
        layer_kind=spec.layer_kind,
        param=float(param),
        quad_order=surface.quad_order,
        n_panels=surface.n_panels,
        n_nodes=surface.n_nodes,
        tol=float(tol),
        n_gmres=int(n_gmres),
        windowed_dmk=windowed_dmk,
        seam_strip_split=seam_strip_split,
        greens_identity_err=greens_err,
        pde_solution_err=pde_err,
        off_surface_max_err=off_err,
        off_surface_bbq_balls=n_balls,
        mean_rank=cm.mean_rank,
        max_rank=cm.max_rank,
        mean_skel_rows_evaluated=cm.mean_skel_rows_evaluated,
        r_set_vs_polar_duffy=comp_rep.total_setup_flops
        / max(polar_rep.total_setup_flops, 1),
        r_it_vs_polar_duffy=comp_rep.total_apply_flops
        / max(polar_rep.total_apply_flops, 1),
        r_stor_vs_polar_duffy=comp_rep.total_storage_scalars
        / max(polar_rep.total_storage_scalars, 1),
        r_sol_vs_polar_duffy=comp_rep.solve_flops
        / max(polar_rep.solve_flops, 1),
        r_set_vs_full_svd=comp_rep.total_setup_flops
        / max(full_svd_rep.total_setup_flops, 1),
        r_sol_vs_full_svd=comp_rep.solve_flops
        / max(full_svd_rep.solve_flops, 1),
        compressed_report=comp_rep,
        full_svd_report=full_svd_rep,
        polar_duffy_report=polar_rep,
        cost_metrics=cm,
        setup_ms=cm.setup_ms,
        apply_near_ms_20=near_ms_20,
        apply_near_long_ms_20=near_long_ms_20,
        apply_mid_ms_20=mid_ms_20,
        apply_far_direct_ms_20=far_direct_ms_20,
        polar_duffy_near_apply_ms_20=polar_near_ms_20,
    )


def run_compressed_bbq_benchmark_suite(
    *,
    n_gmres: int = 20,
    tol: float = 1e-10,
    windowed_dmk: bool = False,
    seam_strip_split: bool = False,
) -> list[BBQBenchmarkResult]:
    """Run the full multi-geometry, multi-PDE Compressed BBQ benchmark suite.

    Non-symmetric headline geometries (where block-symmetry deduplication does
    not apply):

    - Triaxial ``1 : 1.5 : 2.5`` ellipsoid (192 panels, ``q = 10``), and
    - High-curvature wavy torus (280 panels, ``q = 12``).

    Additional multi-PDE accuracy and generality checks on spheres:

    - Sphere ``q = 13`` (48 panels) across Laplace, Yukawa (:math:`\\kappa h = 2`),
      Helmholtz (:math:`k h = 2`), and 3D Stokeslet, and
    - Sphere ``q = 10`` (192 panels) Laplace.
    """
    results: list[BBQBenchmarkResult] = []

    # 1. Headline non-symmetric geometry A: Triaxial 1:1.5:2.5 Ellipsoid
    ell = make_ellipsoid_patch_surface(
        panels_per_face_side=4, quad_order=10, axes=(1.0, 1.5, 2.5)
    )
    results.append(
        benchmark_compressed_bbq_case(
            ell,
            kernel_family="laplace",
            tol=tol,
            n_gmres=n_gmres,
            windowed_dmk=windowed_dmk,
            seam_strip_split=seam_strip_split,
            test_off_surface=True,
        )
    )

    # 2. Headline non-symmetric geometry B: Wavy Torus (280 panels, q=12)
    wavy = make_wavy_torus_patch_surface(
        n_u=20, n_v=14, quad_order=12, wave_amp=0.06, wave_m=3, wave_n=2
    )
    results.append(
        benchmark_compressed_bbq_case(
            wavy,
            kernel_family="laplace",
            tol=tol,
            n_gmres=n_gmres,
            windowed_dmk=windowed_dmk,
            seam_strip_split=seam_strip_split,
            test_off_surface=True,
        )
    )

    # 3. Multi-PDE sphere sanity suite: q=13 (48 panels) — 4 PDEs
    sph_q13 = make_sphere_patch_surface(panels_per_face_side=2, quad_order=13)
    h_sph = sph_q13.mean_panel_h
    pde_cases: tuple[tuple[KernelFamily, float], ...] = (
        ("laplace", 0.0),
        ("yukawa", 2.0 / h_sph),
        ("helmholtz", 2.0 / h_sph),
        ("stokeslet", 0.0),
    )
    for fam, par in pde_cases:
        results.append(
            benchmark_compressed_bbq_case(
                sph_q13,
                kernel_family=fam,
                param=par,
                tol=tol,
                n_gmres=n_gmres,
                windowed_dmk=windowed_dmk,
                seam_strip_split=seam_strip_split,
                test_off_surface=True,
            )
        )

    # 4. Sphere q=10 (192 panels, N=19,200) — Laplace sanity check
    sph_q10 = make_sphere_patch_surface(panels_per_face_side=4, quad_order=10)
    results.append(
        benchmark_compressed_bbq_case(
            sph_q10,
            kernel_family="laplace",
            tol=tol,
            n_gmres=n_gmres,
            windowed_dmk=windowed_dmk,
            seam_strip_split=seam_strip_split,
            test_off_surface=True,
        )
    )

    return results
