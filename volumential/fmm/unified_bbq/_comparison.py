# SPDX-License-Identifier: MIT
"""Side-by-side 60-degree lens ablation: unrefined BBQ vs Unified RKE-RCIP."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from volumential.fmm.compressed_bbq import BBQKernelSpec
from volumential.fmm.recursive_3d_rcip import SphericalLens3D
from volumential.fmm.unified_bbq._classification import (
    BBQFeatureClassification,
)
from volumential.fmm.unified_bbq._config import (
    UnifiedBBQConfig,
    UnifiedBBQResult,
)
from volumential.fmm.unified_bbq._patches import make_lens_patch_surface
from volumential.fmm.unified_bbq._sampling import (
    make_five_exterior_sources_for_geometry,
    sample_stratified_targets_for_geometry,
)
from volumential.fmm.unified_bbq._solver import UnifiedBBQSurfaceSolver


# ---------------------------------------------------------------------------
# 6. 60-Degree Lens Side-by-Side Comparison (Unrefined vs Unified RKE-RCIP)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LensComparisonResult:
    """Side-by-side unrefined BBQ vs. Unified RKE-RCIP BBQ on the 60-deg lens."""

    pde: str
    param: float
    classification: BBQFeatureClassification
    unrefined_n_dofs: int
    unified_n_coarse_dofs: int
    unified_n_fine_equivalent_dofs: int
    unrefined_gmres_iters: int
    unified_gmres_iters: int
    unrefined_err_interior: float
    unrefined_err_near_edge: float
    unrefined_median_err: float
    unrefined_max_err: float
    unified_err_interior: float
    unified_err_near_edge: float
    unified_median_err: float
    unified_max_err: float
    interior_improvement_factor: float
    near_edge_improvement_factor: float
    unrefined_result: UnifiedBBQResult
    unified_result: UnifiedBBQResult

    def to_dict(self) -> dict[str, Any]:
        """Serialize the head-to-head 60-degree lens ablation to a dict."""
        return {
            "pde": self.pde,
            "param": self.param,
            "classification": self.classification.to_dict(),
            "unrefined_n_dofs": self.unrefined_n_dofs,
            "unified_n_coarse_dofs": self.unified_n_coarse_dofs,
            "unified_n_fine_equivalent_dofs": self.unified_n_fine_equivalent_dofs,
            "unrefined_gmres_iters": self.unrefined_gmres_iters,
            "unified_gmres_iters": self.unified_gmres_iters,
            "unrefined_err_interior": self.unrefined_err_interior,
            "unrefined_err_near_edge": self.unrefined_err_near_edge,
            "unrefined_median_err": self.unrefined_median_err,
            "unrefined_max_err": self.unrefined_max_err,
            "unified_err_interior": self.unified_err_interior,
            "unified_err_near_edge": self.unified_err_near_edge,
            "unified_median_err": self.unified_median_err,
            "unified_max_err": self.unified_max_err,
            "interior_improvement_factor": self.interior_improvement_factor,
            "near_edge_improvement_factor": self.near_edge_improvement_factor,
        }


def compare_lens_unrefined_vs_unified_bbq(
    *,
    pde: Literal["laplace", "yukawa", "helmholtz"] = "laplace",
    param: float = 0.0,
    subdivisions: int = 2,
    quad_order: int = 8,
    n_phi: int = 32,
    p_u: int = 10,
    n_sub: int = 22,
    sources: Sequence[dict[str, Any] | np.ndarray] | None = None,
    n_targets_per_band: int = 30,
    seed: int = 20261226,
    tol: float = 1e-10,
) -> LensComparisonResult:
    """Compare unrefined BBQ vs. Unified RKE-RCIP BBQ on the 60-degree lens.

    Both solvers receive the exact same patched 60-degree lens surface, the
    exact same exterior source(s), and the exact same interior & near-edge
    target points at matched coarse DOF count (default ``2560`` vs ``2560``).
    Unrefined BBQ saturates around ``~5e-4`` due to the unresolved corner
    density singularity, whereas Unified RKE-RCIP BBQ achieves ``< 1e-10``
    interior and ``< 1e-9`` close to the curved crease.
    """
    lens = SphericalLens3D(radius=0.5, half_angle_deg=30.0)
    lens_surf = make_lens_patch_surface(
        lens, subdivisions=subdivisions, quad_order=quad_order
    )
    spec = BBQKernelSpec(family=pde, layer_kind="double", param=param)

    src_list = (
        make_five_exterior_sources_for_geometry(lens)
        if sources is None
        else list(sources)
    )
    tgts, _dists, band_labels, c_int, c_near = (
        sample_stratified_targets_for_geometry(
            lens, n_per_band=n_targets_per_band, seed=seed
        )
    )

    # 1. Unrefined single-level BBQ on the patched 60-degree lens
    cfg_unref = UnifiedBBQConfig(
        kernel=spec,
        tol=min(tol, 1e-8),
        use_preconditioner=True,
        q_coarse=min(4, max(2, quad_order // 2)),
        gmres_tol=1e-10,
        allow_unrefined_bbq=True,
    )
    solver_unref = UnifiedBBQSurfaceSolver(lens_surf, cfg_unref)
    res_unref = solver_unref.solve_dirichlet_for_sources(
        src_list,
        tgts,
        canonical_interior=c_int,
        canonical_near_feature=c_near,
        band_labels=band_labels,
    )

    # 2. Unified RKE-RCIP BBQ on the exact same patched 60-degree lens
    cfg_uni = UnifiedBBQConfig(
        kernel=spec,
        tol=tol,
        n_phi=n_phi,
        p_u=p_u,
        n_sub=n_sub,
        gmres_tol=1e-13,
        allow_unrefined_bbq=False,
    )
    solver_uni = UnifiedBBQSurfaceSolver(lens_surf, cfg_uni)
    res_uni = solver_uni.solve_dirichlet_for_sources(
        src_list,
        tgts,
        canonical_interior=c_int,
        canonical_near_feature=c_near,
        band_labels=band_labels,
    )

    u_int = float(res_unref.err_interior or 0.0)
    u_near = float(res_unref.err_near_feature or 0.0)
    r_int = float(res_uni.err_interior or 0.0)
    r_near = float(res_uni.err_near_feature or 0.0)
    return LensComparisonResult(
        pde=pde,
        param=float(param),
        classification=solver_uni.classification,
        unrefined_n_dofs=res_unref.n_coarse_dofs,
        unified_n_coarse_dofs=res_uni.n_coarse_dofs,
        unified_n_fine_equivalent_dofs=res_uni.n_fine_equivalent_dofs,
        unrefined_gmres_iters=res_unref.gmres_iters,
        unified_gmres_iters=res_uni.gmres_iters,
        unrefined_err_interior=u_int,
        unrefined_err_near_edge=u_near,
        unrefined_median_err=float(res_unref.overall_median_err or 0.0),
        unrefined_max_err=float(res_unref.overall_max_err or 0.0),
        unified_err_interior=r_int,
        unified_err_near_edge=r_near,
        unified_median_err=float(res_uni.overall_median_err or 0.0),
        unified_max_err=float(res_uni.overall_max_err or 0.0),
        interior_improvement_factor=u_int / max(r_int, 1e-16),
        near_edge_improvement_factor=u_near / max(r_near, 1e-16),
        unrefined_result=res_unref,
        unified_result=res_uni,
    )

