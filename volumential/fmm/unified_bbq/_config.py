# SPDX-License-Identifier: MIT
"""Configuration, result dataclasses, and distance-band error summarization."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from volumential.fmm.compressed_bbq import BBQKernelSpec
from volumential.fmm.unified_bbq._classification import BBQFeatureClassification
from volumential.fmm.vertex_rcip_hardening import TARGET_DISTANCE_BANDS


@dataclass(frozen=True)
class UnifiedBBQConfig:
    """Configuration for :class:`UnifiedBBQSurfaceSolver`."""

    kernel: BBQKernelSpec = field(
        default_factory=lambda: BBQKernelSpec(
            family="laplace", layer_kind="double", param=0.0
        )
    )
    bvp_kind: str = "dirichlet"
    tol: float = 1e-10
    use_preconditioner: bool = True
    q_coarse: int = 4
    bbq_order: int | None = None
    ball_radius_scale: float = 0.24
    use_compiled: bool = True
    n_threads: int = 0
    n_phi: int = 32
    p_u: int = 10
    n_sub: int = 22
    l_top: int = 6
    m_theta: int = 12
    m_gamma: int | None = None
    p_shell: int = 5
    p_core: int | None = None
    use_doubling: bool = True
    reuse_congruent_clusters: bool = True
    gmres_tol: float = 1e-12
    gmres_restart: int = 60
    gmres_maxiter: int = 200
    allow_unrefined_bbq: bool = False

    def __post_init__(self) -> None:
        if not (0.0 < self.tol <= 0.1):
            raise ValueError(f"tol must lie in (0, 0.1], got {self.tol!r}")
        if not (0.05 <= self.ball_radius_scale <= 0.45):
            raise ValueError(
                "ball_radius_scale must lie in [0.05, 0.45], "
                f"got {self.ball_radius_scale!r}"
            )
        if self.bvp_kind not in ("dirichlet", "neumann"):
            raise ValueError(
                f"bvp_kind must be 'dirichlet' or 'neumann', got {self.bvp_kind!r}"
            )


@dataclass(frozen=True)
class UnifiedBBQResult:
    """Unified accuracy, iteration, timing, and cost summary for all geometries."""

    geometry_name: str
    classification: BBQFeatureClassification
    kernel: BBQKernelSpec
    n_coarse_dofs: int
    n_fine_equivalent_dofs: int
    compression_ratio: float
    gmres_iters: int
    gmres_iters_per_source: tuple[int, ...]
    setup_time_s: float
    solve_time_s: float
    eval_time_s: float
    potentials: np.ndarray
    rel_errors: np.ndarray | None
    err_interior: float | None
    err_near_feature: float | None
    overall_median_err: float | None
    overall_p95_err: float | None
    overall_max_err: float | None
    near_0_5h_source_median_err: float | None
    near_0_5h_source_max_err: float | None
    distance_band_summary: dict[str, dict[str, float]]
    n_local_balls: int
    cost_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize scalar metrics and cost diagnostics to a JSON-friendly dict."""
        return {
            "geometry_name": self.geometry_name,
            "classification": self.classification.to_dict(),
            "kernel": {
                "family": self.kernel.family,
                "layer_kind": self.kernel.layer_kind,
                "param": float(self.kernel.param),
            },
            "n_coarse_dofs": self.n_coarse_dofs,
            "n_fine_equivalent_dofs": self.n_fine_equivalent_dofs,
            "compression_ratio": self.compression_ratio,
            "gmres_iters": self.gmres_iters,
            "gmres_iters_per_source": list(self.gmres_iters_per_source),
            "setup_time_s": self.setup_time_s,
            "solve_time_s": self.solve_time_s,
            "eval_time_s": self.eval_time_s,
            "err_interior": self.err_interior,
            "err_near_feature": self.err_near_feature,
            "overall_median_err": self.overall_median_err,
            "overall_p95_err": self.overall_p95_err,
            "overall_max_err": self.overall_max_err,
            "near_0_5h_source_median_err": self.near_0_5h_source_median_err,
            "near_0_5h_source_max_err": self.near_0_5h_source_max_err,
            "distance_band_summary": self.distance_band_summary,
            "n_local_balls": self.n_local_balls,
            "cost_summary": self.cost_summary,
        }


def _summarize_band_errors(
    err_2d: np.ndarray, band_labels: Sequence[str] | None
) -> dict[str, dict[str, float]]:
    """Compute per-distance-band count/median/p95/max error statistics."""
    if not band_labels:
        return {}
    band_arr = np.asarray(band_labels)
    out: dict[str, dict[str, float]] = {}
    for b_name, _, _ in TARGET_DISTANCE_BANDS:
        mask = band_arr == b_name
        if np.any(mask):
            vals = err_2d[:, mask].ravel()
            out[b_name] = {
                "count": float(len(vals)),
                "median": float(np.median(vals)),
                "p95": float(np.percentile(vals, 95.0)),
                "max": float(np.max(vals)),
            }
    return out
