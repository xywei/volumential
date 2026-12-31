# SPDX-License-Identifier: MIT
"""Uncompressed Polar-Duffy reference and head-to-head benchmark harness."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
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
    """Internal uncompressed polar/sinh-radial Duffy quadrature reference."""

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        spec: BBQKernelSpec,
        tol: float = 1e-10,
        *,
        sample_panels: int | None = None,
    ) -> None:
        self.surface, self.spec, self.tol = surface, spec, float(tol)
        n_rad_s, n_ang_s, _, _, _ = _quadrature_orders_for_tol(tol)
        n_rad_s = max(n_rad_s, surface.quad_order + 1)
        aniso = surface.metric_anisotropy
        psi_pw = min(2.4, max(1.0, 2.6 / max(aniso, 1.0)))
        if aniso > 1.7:
            n_ang_s = max(n_ang_s, 13)
        n_rad_n = surface.quad_order + (1 if tol <= 5e-8 else 0)
        n_ang_n, psi_pw_n, tau_pw = (
            (12 if tol <= 5e-8 else 10),
            min(2.0, psi_pw),
            (2.0 if tol <= 5e-8 else 2.4),
        )

        n_p, n_b, gl_x = surface.n_panels, surface.n_b, surface.gl_x
        gu, gv = np.meshgrid(gl_x, gl_x, indexing="ij")
        u_ref, v_ref = gu.ravel(), gv.ravel()
        m_self_total = sum(
            len(
                build_polar_sinh_rule(
                    float(u_ref[a]),
                    float(v_ref[a]),
                    0.0,
                    n_rad=n_rad_s,
                    n_ang=n_ang_s,
                    psi_panel_width=psi_pw,
                )[0]
            )
            for a in range(n_b)
        )
        self.avg_self_quad_per_target = m_self_total / max(n_b, 1)

        panel_ids = (
            list(range(n_p))
            if (sample_panels is None or sample_panels >= n_p)
            else list(range(0, n_p, max(1, n_p // sample_panels)))[:sample_panels]
        )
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
        self._sample_self_block: np.ndarray | None = p0_self[0]
        self._sample_nbr_blocks: dict[int, np.ndarray] = {}

        live_nbr_counts: list[int] = []
        for i in panel_ids:
            for j in surface.touching_neighbors[i]:
                u_s, v_s, _, delta_s = closest_point_on_patch_batch(
                    surface.panel_nodes[i], surface.panel_nodes[j], gl_x
                )
                live_nbr_counts.append(
                    sum(
                        len(
                            build_polar_sinh_rule(
                                float(u_s[a]),
                                float(v_s[a]),
                                max(float(delta_s[a]), 1e-6),
                                n_rad=n_rad_n,
                                n_ang=n_ang_n,
                                psi_panel_width=psi_pw_n,
                                tau_panel_width=tau_pw,
                            )[0]
                        )
                        for a in range(n_b)
                    )
                )
        avg_nbr_q = (
            float(np.mean(live_nbr_counts))
            if live_nbr_counts
            else float(n_b * 6 * n_rad_n * n_ang_n)
        )
        self.avg_nbr_quad_per_target = avg_nbr_q / max(n_b, 1)
        self.n_near_pairs = int(
            sum(len(nbrs) for nbrs in surface.touching_neighbors)
        )

        c_ker = 28 if spec.is_stokeslet else (24 if spec.is_complex else 18)
        c_stor, c_flop, c_contr = (2, 4, 2) if spec.is_complex else (1, 1, 1)
        n_ch, st_fl = (6, 18) if spec.is_stokeslet else (1, 2)
        self.far_fmm_cost = estimate_smooth_far_field_fmm_cost(surface, spec, tol)
        self.near_storage_scalars = int(
            (n_p + self.n_near_pairs) * n_ch * c_stor * n_b * n_b
        )
        self.near_apply_flops = int(
            (n_p + self.n_near_pairs) * st_fl * c_flop * n_b * n_b
        )
        per_q = c_ker + 2 * c_contr * n_ch * n_b
        self.near_setup_flops = int(
            n_p * m_self_total * per_q + round(self.n_near_pairs * avg_nbr_q * per_q)
        )

    def measure_near_apply_ms(self, n_applies: int = 20) -> float:
        """Measure actual wall time (ms) for ``n_applies`` dense near applies."""
        n_b, n_tot = self.surface.n_b, self.surface.n_panels + self.n_near_pairs
        rng = np.random.default_rng(0)
        if self.spec.is_stokeslet:
            pool = min(n_tot, 64)
            blks, vec = (
                rng.standard_normal((pool, 6, n_b, n_b)),
                rng.standard_normal((pool, n_b, 3)),
            )
            _ = np.einsum("pab,pb->pa", blks[:, 0], vec[:, :, 0])
            t0 = time.perf_counter()
            for _ in range(n_applies):
                rem = n_tot
                while rem > 0:
                    k = min(rem, pool)
                    b, fx, fy, fz = (
                        blks[:k],
                        vec[:k, :, 0],
                        vec[:k, :, 1],
                        vec[:k, :, 2],
                    )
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

        pool = min(n_tot, 256)
        blks = rng.standard_normal((pool, n_b, n_b)) + (
            1j * rng.standard_normal((pool, n_b, n_b))
            if self.spec.is_complex
            else 0.0
        )
        vec = rng.standard_normal((pool, n_b)) + (
            1j * rng.standard_normal((pool, n_b)) if self.spec.is_complex else 0.0
        )
        _ = np.einsum("pab,pb->pa", blks[: min(pool, 4)], vec[: min(pool, 4)])
        t0 = time.perf_counter()
        for _ in range(n_applies):
            rem = n_tot
            while rem > 0:
                k = min(rem, pool)
                _ = np.einsum("pab,pb->pa", blks[:k], vec[:k])
                rem -= k
        return (time.perf_counter() - t0) * 1e3

    def to_report(self, n_gmres: int = 20) -> ReferenceCostReport:
        """Build a :class:`ReferenceCostReport` at ``n_gmres`` iterations."""
        tot_ap = self.near_apply_flops + self.far_fmm_cost.apply_flops
        tot_st = self.near_setup_flops + self.far_fmm_cost.setup_flops
        return ReferenceCostReport(
            method="uncompressed_polar_duffy_reference",
            near_storage_scalars=self.near_storage_scalars,
            far_storage_scalars=self.far_fmm_cost.storage_scalars,
            total_storage_scalars=self.near_storage_scalars
            + self.far_fmm_cost.storage_scalars,
            near_apply_flops=self.near_apply_flops,
            far_apply_flops=self.far_fmm_cost.apply_flops,
            total_apply_flops=tot_ap,
            near_setup_flops=self.near_setup_flops,
            far_setup_flops=self.far_fmm_cost.setup_flops,
            total_setup_flops=tot_st,
            solve_flops=tot_st + n_gmres * tot_ap,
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
        cm = self.cost_metrics
        comp_d = {
            k: v
            for k, v in asdict(self.compressed_report).items()
            if k not in ("method", "rel_l2_error")
        }
        comp_d.update(
            {
                "self_storage_scalars": cm.self_storage_scalars,
                "nbr_storage_scalars": cm.nbr_storage_scalars,
                "upsample_storage_scalars": cm.upsample_storage_scalars,
                "upsample_setup_flops": cm.upsample_setup_flops,
            }
        )
        pd_d = {
            k: v
            for k, v in asdict(self.polar_duffy_report).items()
            if k not in ("method", "rel_l2_error")
        }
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
                k: getattr(cm, k)
                for k in (
                    "q_up_long",
                    "q_mid",
                    "n_mid_pairs",
                    "near_short_apply_flops",
                    "near_long_upsampled_apply_flops",
                    "near_long_kernel_evals",
                    "near_long_matvec_flops",
                    "mid_upsampled_apply_flops",
                    "mid_upsampled_kernel_evals",
                    "mid_upsampled_matvec_flops",
                    "upsample_density_apply_flops",
                    "far_list2_fmm_apply_flops",
                    "total_apply_flops",
                )
            },
            "wall_times_ms": {
                "setup_ms": self.setup_ms,
                "apply_near_ms_20": self.apply_near_ms_20,
                "apply_near_long_ms_20": self.apply_near_long_ms_20,
                "apply_mid_ms_20": self.apply_mid_ms_20,
                "apply_far_direct_ms_20": self.apply_far_direct_ms_20,
                "near_plus_near_long_solve_ms_20": self.setup_ms
                + self.apply_near_ms_20
                + self.apply_near_long_ms_20
                + self.apply_mid_ms_20,
                "polar_duffy_near_apply_ms_20": self.polar_duffy_near_apply_ms_20,
            },
            "compressed_bbq": comp_d,
            "full_dense_svd": {
                "total_storage_scalars": self.full_svd_report.total_storage_scalars,
                "total_apply_flops": self.full_svd_report.total_apply_flops,
                "total_setup_flops": self.full_svd_report.total_setup_flops,
                "solve_flops": self.full_svd_report.solve_flops,
            },
            "uncompressed_polar_duffy_reference": pd_d,
        }


def _estimate_full_dense_svd_baseline(
    op: CompressedBBQOperator,
    polar_ref: PolarDuffyQuadratureReference,
    *,
    n_gmres: int = 20,
) -> ReferenceCostReport:
    """Compute full dense ``q^2 x q^2`` assembly + ``O(q^6)`` SVD baseline."""
    cm, n_b = op.cost_metrics, op.surface.n_b
    m_full = (3 * n_b) if op.spec.is_stokeslet else n_b
    c_svd = 4 if (op.spec.is_complex and not op.config.windowed_dmk) else 1
    near_setup = (
        polar_ref.near_setup_flops
        + int(cm.n_near_pairs * 4 * c_svd * m_full**3)
        + cm.upsample_setup_flops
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
    """Run an end-to-end accuracy and honest-cost benchmark on ``surface``."""
    cfg_kw: dict[str, Any] = {
        "tol": tol,
        "windowed_dmk": windowed_dmk,
        "seam_strip_split": seam_strip_split,
        "sigma_ratio": sigma_ratio,
    }
    t_off = np.stack(
        [
            surface.panel_nodes[0, ab]
            - frac * surface.min_panel_h * surface.panel_normals[0, ab]
            for ab in (0, surface.n_b // 2)
            for frac in (1e-3, 1e-2, 1e-1)
        ],
        axis=0,
    )

    off_err: float | None = None
    n_balls = 0
    if kernel_family == "stokeslet":
        spec = BBQKernelSpec("stokeslet", "stokeslet", 0.0)
        op_primary = CompressedBBQOperator(
            surface, CompressedBBQConfig(kernel=spec, **cfg_kw)
        )
        bench_vec = surface.normals
        pde_err = greens_err = float(
            np.linalg.norm(op_primary.evaluate(bench_vec))
            / max(float(np.linalg.norm(bench_vec)), 1e-30)
        )
        if test_off_surface:
            u_off, n_balls = op_primary.evaluate_off_surface(
                t_off, bench_vec, return_ball_count=True
            )
            off_err = float(np.max(np.linalg.norm(u_off, axis=-1)))
    else:
        spec_sl, spec = (
            BBQKernelSpec(kernel_family, "single", param),
            BBQKernelSpec(kernel_family, "double", param),
        )
        op_sl = CompressedBBQOperator(
            surface, CompressedBBQConfig(kernel=spec_sl, **cfg_kw)
        )
        op_primary = CompressedBBQOperator(
            surface, CompressedBBQConfig(kernel=spec, **cfg_kw)
        )
        max_rad = float(np.max(np.linalg.norm(surface.nodes, axis=-1)))
        x0 = (
            np.array([1.8 * max_rad, -1.3 * max_rad, 1.5 * max_rad])
            if exterior_source is None
            else np.asarray(exterior_source, dtype=np.float64)
        )
        u_bd, dudn_bd = greens_boundary_data_3d(
            surface.nodes, surface.normals, spec_sl, x0
        )
        pde_err = _rel_l2(
            op_sl.evaluate(dudn_bd) - op_primary.evaluate(u_bd), 0.5 * u_bd
        )
        greens_err = (
            _rel_l2(
                op_primary.evaluate(np.ones(surface.n_nodes)),
                np.full(surface.n_nodes, -0.5),
            )
            if kernel_family == "laplace"
            else pde_err
        )
        if test_off_surface:
            u_ex, _ = greens_boundary_data_3d(
                t_off, np.zeros_like(t_off), spec_sl, x0
            )
            u_sl, nb1 = op_sl.evaluate_off_surface(
                t_off, dudn_bd, return_ball_count=True
            )
            u_dl, nb2 = op_primary.evaluate_off_surface(
                t_off, u_bd, return_ball_count=True
            )
            n_balls, off_err = max(nb1, nb2), _rel_l2(u_sl - u_dl, u_ex)
        bench_vec = u_bd

    n_timed = max(1, int(measure_wall_applies))
    t0 = time.perf_counter()
    for _ in range(n_timed):
        _ = op_primary.apply_near(bench_vec)
    near_ms = (time.perf_counter() - t0) * 1e3 * (float(n_gmres) / float(n_timed))
    _ = op_primary.apply_far(bench_vec)

    cm = op_primary.cost_metrics
    polar_ref = PolarDuffyQuadratureReference(
        surface, spec, tol, sample_panels=reference_sample_panels
    )
    polar_near_ms = polar_ref.measure_near_apply_ms(n_applies=n_timed) * (
        float(n_gmres) / float(n_timed)
    )
    polar_rep = polar_ref.to_report(n_gmres=n_gmres)
    svd_rep = _estimate_full_dense_svd_baseline(
        op_primary, polar_ref, n_gmres=n_gmres
    )
    comp_rep = ReferenceCostReport(
        method="compressed_bbq_windowed_dmk"
        if windowed_dmk
        else "compressed_bbq_direct_full",
        near_storage_scalars=cm.near_storage_scalars,
        far_storage_scalars=cm.far_storage_scalars,
        total_storage_scalars=cm.total_storage_scalars,
        near_apply_flops=cm.near_apply_flops,
        far_apply_flops=cm.far_apply_flops,
        total_apply_flops=cm.total_apply_flops,
        near_setup_flops=cm.self_setup_flops
        + cm.nbr_setup_flops
        + cm.upsample_setup_flops,
        far_setup_flops=cm.far_setup_flops,
        total_setup_flops=cm.total_setup_flops,
        solve_flops=cm.total_setup_flops + n_gmres * cm.total_apply_flops,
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
        r_sol_vs_polar_duffy=comp_rep.solve_flops / max(polar_rep.solve_flops, 1),
        r_set_vs_full_svd=comp_rep.total_setup_flops
        / max(svd_rep.total_setup_flops, 1),
        r_sol_vs_full_svd=comp_rep.solve_flops / max(svd_rep.solve_flops, 1),
        compressed_report=comp_rep,
        full_svd_report=svd_rep,
        polar_duffy_report=polar_rep,
        cost_metrics=cm,
        setup_ms=cm.setup_ms,
        apply_near_ms_20=near_ms,
        apply_near_long_ms_20=op_primary.last_near_long_apply_ms * float(n_gmres),
        apply_mid_ms_20=op_primary.last_mid_apply_ms * float(n_gmres),
        apply_far_direct_ms_20=op_primary.last_far_direct_apply_ms * float(n_gmres),
        polar_duffy_near_apply_ms_20=polar_near_ms,
    )


def run_compressed_bbq_benchmark_suite(
    *,
    n_gmres: int = 20,
    tol: float = 1e-10,
    windowed_dmk: bool = False,
    seam_strip_split: bool = False,
) -> list[BBQBenchmarkResult]:
    """Run the full multi-geometry, multi-PDE Compressed BBQ benchmark suite."""
    common: dict[str, Any] = {
        "tol": tol,
        "n_gmres": n_gmres,
        "windowed_dmk": windowed_dmk,
        "seam_strip_split": seam_strip_split,
        "test_off_surface": True,
    }
    sph_q13 = make_sphere_patch_surface(panels_per_face_side=2, quad_order=13)
    h_sph = sph_q13.mean_panel_h
    cases: list[tuple[IntrinsicPatchSurface, KernelFamily, float]] = [
        (make_ellipsoid_patch_surface(4, 10, axes=(1.0, 1.5, 2.5)), "laplace", 0.0),
        (
            make_wavy_torus_patch_surface(
                20, 14, 12, wave_amp=0.06, wave_m=3, wave_n=2
            ),
            "laplace",
            0.0,
        ),
        (sph_q13, "laplace", 0.0),
        (sph_q13, "yukawa", 2.0 / h_sph),
        (sph_q13, "helmholtz", 2.0 / h_sph),
        (sph_q13, "stokeslet", 0.0),
        (make_sphere_patch_surface(4, 10), "laplace", 0.0),
    ]
    return [
        benchmark_compressed_bbq_case(s, kernel_family=fam, param=par, **common)
        for s, fam, par in cases
    ]
