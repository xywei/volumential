# SPDX-License-Identifier: MIT
"""Adaptive depth heuristics, equivalent-fine-matvec cost model, and solve result."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


def compute_adaptive_vertex_depth(
    min_dihedral_rad: float,
    base_n_sub: int = 22,
    base_n_edge: int = 20,
    max_extra_levels: int = 12,
) -> tuple[int, int]:
    """Choose adaptive vertex and across-edge dyadic depth from sharpest dihedral.

    Computes the effective acute wedge angle
    ``theta_eff = min(theta, 2*pi - theta, pi/2)`` and adds
    ``ceil(2 * log2(1 / sin(theta_eff)))`` levels (clamped to
    ``max_extra_levels``) so sharper unseen skewed or re-entrant polyhedral
    vertices never stall in accuracy down to :math:`10^{-6} h`.

    Parameters:
        min_dihedral_rad: Sharpest incident dihedral angle in radians (in
            ``(0, 2*pi)``).
        base_n_sub: Baseline vertex dyadic refinement depth.
        base_n_edge: Baseline across-edge dyadic refinement depth inside every
            L-shell and edge strip.
        max_extra_levels: Upper bound on extra levels added to prevent float64
            coordinate underflow on extreme slivers.

    Returns:
        Tuple ``(n_sub_eff, n_edge_eff)`` of adaptive integer depths.
    """
    if not (0.0 < min_dihedral_rad < 2.0 * math.pi):
        raise ValueError(
            f"min_dihedral_rad must lie in (0, 2*pi), got {min_dihedral_rad}"
        )
    if base_n_sub < 2 or base_n_edge < 2:
        raise ValueError("base_n_sub and base_n_edge must be >= 2")
    theta_eff = min(
        min_dihedral_rad, 2.0 * math.pi - min_dihedral_rad, 0.5 * math.pi
    )
    sin_eff = max(math.sin(theta_eff), 0.12)
    extra = min(max_extra_levels, max(0, math.ceil(2.0 * math.log2(1.0 / sin_eff))))
    return int(base_n_sub + extra), int(base_n_edge + extra)


@dataclass(frozen=True)
class EquivalentFineMatvecCost:
    """Explicit FLOP breakdown in equivalent uncompressed fine-mesh matvecs.

    Parameters:
        pde: PDE identifier (``"laplace"``, ``"yukawa"``, or ``"helmholtz"``).
        flops_per_fma: Scalar arithmetic cost per multiply-add (``2.0`` for
            real double precision, ``8.0`` for complex double precision).
        fine_matvec_unit: Human-readable description of the normalizing unit
            (``"dense_n_fine_squared"``).
        n_fine: Uncompressed dyadically graded fine boundary DOF count.
        n_outer_shell: Compressed outer buffered-shell DOF count solved by
            GMRES.
        n_coarse_smooth: Smooth-patch coarse DOF count for reference.
        n_unique_clusters_compressed: Distinct congruence classes compressed.
        n_rhs: Number of right-hand sides solved sharing the setup.
        gmres_iters_total: Sum of GMRES iterations across all ``n_rhs`` solves.
        gmres_iters_mean: Mean GMRES iterations per RHS.
        local_setup_flops: Exact counted algebraic FLOPs for local recursive
            RCIP compression (base inverses, Schur steps, Redheffer doubling,
            and edge seam couplings) across all unique clusters.
        compressed_solve_flops_per_rhs: Exact counted FLOPs for one compressed
            GMRES solve (off-cluster ``K_circ`` dense matvec plus block-diagonal
            ``R_loc`` apply times mean GMRES iterations).
        compressed_solve_flops_total: Total compressed GMRES solve FLOPs across
            all ``n_rhs`` solves.
        total_flops_single_rhs:
            ``local_setup_flops + compressed_solve_flops_per_rhs``.
        total_flops_multi_rhs:
            ``local_setup_flops + compressed_solve_flops_total``.
        fine_dense_matvec_flops: Exact FLOPs of one uncompressed fine-mesh
            dense matvec, ``flops_per_fma * n_fine**2``.
        equiv_fine_matvecs_setup_only:
            ``local_setup_flops / fine_dense_matvec_flops``.
        equiv_fine_matvecs_solve_per_rhs:
            ``compressed_solve_flops_per_rhs / fine_dense_matvec_flops``.
        equiv_fine_matvecs_single_rhs:
            ``total_flops_single_rhs / fine_dense_matvec_flops``.
        equiv_fine_matvecs_amortized_per_rhs:
            ``(total_flops_multi_rhs / n_rhs) / fine_dense_matvec_flops``.
        uncompressed_fine_solve_equiv_matvecs: Conservative baseline equal to
            ``gmres_iters_mean`` fine matvecs (assumes an uncompressed fine
            solve needs at least as many GMRES iterations as the preconditioned
            RCIP solve).
    """

    pde: str
    flops_per_fma: float
    fine_matvec_unit: str
    n_fine: int
    n_outer_shell: int
    n_coarse_smooth: int
    n_unique_clusters_compressed: int
    n_rhs: int
    gmres_iters_total: int
    gmres_iters_mean: float
    local_setup_flops: float
    compressed_solve_flops_per_rhs: float
    compressed_solve_flops_total: float
    total_flops_single_rhs: float
    total_flops_multi_rhs: float
    fine_dense_matvec_flops: float
    equiv_fine_matvecs_setup_only: float
    equiv_fine_matvecs_solve_per_rhs: float
    equiv_fine_matvecs_single_rhs: float
    equiv_fine_matvecs_amortized_per_rhs: float
    uncompressed_fine_solve_equiv_matvecs: float


def compute_equivalent_fine_matvecs(
    pde: str,
    n_fine: int,
    n_outer_shell: int,
    n_coarse_smooth: int,
    unique_cluster_work: Sequence[dict[str, int]],
    all_cluster_n_per: Sequence[int],
    gmres_iters_per_rhs: Sequence[int],
) -> EquivalentFineMatvecCost:
    """Compute exact local-setup and GMRES-solve FLOPs in fine-matvec units.

    Every arithmetic count follows standard LAPACK dense linear algebra FLOP
    totals with ``c_fma = 2.0`` for real PDEs (Laplace, Yukawa) and
    ``c_fma = 8.0`` for complex PDEs (Helmholtz):

    - Dense ``m x k`` by ``k x n`` product: ``c_fma * m * k * n``.
    - Dense ``n x n`` inversion: ``c_fma * n**3``.
    - One explicit buffered-shell Schur step ``(n_c, n_s)`` with
      ``n_per = n_c + n_s``:
      ``c_fma * (n_s**3/3 + 2*n_s**2*n_per + n_s*n_per*n_c
      + 2*n_per**2*(n_s + n_c))``.
    - One Redheffer star product of size ``n_per``:
      ``c_fma * (28 / 3) * n_per**3``, plus ``build_rcip_redheffer_step`` and
      ``redheffer_apply`` (``c_fma * (10 / 3) * n_per**3``).
    - Compressed GMRES matvec: ``c_fma * (n_outer_shell**2 + sum(n_per_c**2))``.
    - Normalizing unit: one uncompressed fine-mesh dense matvec of size
      ``n_fine``, costing ``c_fma * n_fine**2`` FLOPs.

    Parameters:
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        n_fine: Total uncompressed dyadically graded fine boundary DOFs.
        n_outer_shell: Total compressed outer buffered-shell DOFs.
        n_coarse_smooth: Smooth-patch coarse DOF reference count.
        unique_cluster_work: Sequence of work-record dicts for each uniquely
            compressed cluster containing integer keys ``n_c``, ``n_s``,
            ``n_schur_steps``, ``n_redheffer_stars``, ``used_redheffer``,
            and optional ``n_seam_outer``.
        all_cluster_n_per: Compressed block size ``n_per`` of every cluster in
            the assembled domain (used for block-diagonal ``R_loc`` apply).
        gmres_iters_per_rhs: Sequence of GMRES iteration counts, one per RHS.

    Returns:
        :class:`EquivalentFineMatvecCost` with exact FLOP counts and ratios.
    """
    if n_fine <= 0 or n_outer_shell <= 0:
        raise ValueError("n_fine and n_outer_shell must be positive")
    if not gmres_iters_per_rhs:
        raise ValueError("gmres_iters_per_rhs must be non-empty")

    c_fma = 8.0 if pde == "helmholtz" else 2.0
    local_setup_flops = 0.0
    for rec in unique_cluster_work:
        nc = int(rec["n_c"])
        ns = int(rec["n_s"])
        n_per = nc + ns
        n_schur = int(rec.get("n_schur_steps", 0))
        n_stars = int(rec.get("n_redheffer_stars", 0))
        used_red = int(rec.get("used_redheffer", 0))
        n_seam_o = int(rec.get("n_seam_outer", 0))
        if ns == 0:
            continue
        # Base inversion M_base^{-1} of size n_per x n_per
        local_setup_flops += c_fma * float(n_per**3)
        if n_schur > 0:
            schur_one = c_fma * (
                (ns**3) / 3.0
                + 2.0 * (ns**2) * n_per
                + ns * n_per * nc
                + 2.0 * (n_per**2) * (ns + nc)
            )
            local_setup_flops += n_schur * schur_one
        if used_red:
            # build_rcip_redheffer_step + n_stars star products + redheffer_apply
            build_flops = c_fma * (
                (ns**3) / 3.0
                + (ns**2) * (ns + n_per)
                + n_per * (ns**2)
                + (n_per**2) * ns
            )
            star_flops = c_fma * (28.0 / 3.0) * float(n_per**3)
            apply_flops = c_fma * (10.0 / 3.0) * float(n_per**3)
            local_setup_flops += build_flops + n_stars * star_flops + apply_flops
        if n_seam_o > 0:
            # Edge seam compression pw_step @ r_cur @ p_step + outer Schur block inv
            seam_proj = c_fma * (nc * n_per * n_per + nc * n_per * nc)
            seam_schur = c_fma * (
                (n_seam_o**3) / 3.0
                + 2.0 * (n_seam_o**2) * nc
                + 2.0 * (nc**2) * n_seam_o
                + (n_seam_o**2) * (nc + n_seam_o)
            )
            local_setup_flops += seam_proj + seam_schur
        n_wedges = int(rec.get("n_2d_wedges", 0))
        if n_wedges > 0:
            # 2D normal-plane wedge RCIP compression (size 4*p_w x 4*p_w)
            p_w = int(rec.get("n_2d_wedge_p", 6))
            steps_w = int(rec.get("n_2d_wedge_steps", 20))
            nw_per = 4 * p_w
            nw_c = 2 * p_w
            # Base inv + steps_w Schur steps + r_cb^{-1} (always real Laplace 2D)
            schur_w = (
                (nw_c**3) / 3.0
                + 2.0 * (nw_c**2) * nw_per
                + nw_c * nw_per * nw_c
                + 2.0 * (nw_per**2) * (nw_c + nw_c)
            )
            local_setup_flops += (
                2.0 * float(n_wedges) * (2.0 * float(nw_per**3) + steps_w * schur_w)
            )

    r_loc_apply_flops = c_fma * float(
        sum(int(m) * int(m) for m in all_cluster_n_per)
    )
    k_circ_apply_flops = c_fma * float(n_outer_shell) * float(n_outer_shell)
    one_compressed_matvec = k_circ_apply_flops + r_loc_apply_flops

    n_rhs = len(gmres_iters_per_rhs)
    iters_total = int(sum(int(it) for it in gmres_iters_per_rhs))
    iters_mean = float(iters_total) / float(n_rhs)
    solve_flops_per_rhs = iters_mean * one_compressed_matvec
    solve_flops_total = float(iters_total) * one_compressed_matvec

    fine_dense_matvec = c_fma * float(n_fine) * float(n_fine)
    total_single = local_setup_flops + solve_flops_per_rhs
    total_multi = local_setup_flops + solve_flops_total

    return EquivalentFineMatvecCost(
        pde=pde,
        flops_per_fma=c_fma,
        fine_matvec_unit="dense_n_fine_squared",
        n_fine=int(n_fine),
        n_outer_shell=int(n_outer_shell),
        n_coarse_smooth=int(n_coarse_smooth),
        n_unique_clusters_compressed=len(unique_cluster_work),
        n_rhs=n_rhs,
        gmres_iters_total=iters_total,
        gmres_iters_mean=iters_mean,
        local_setup_flops=local_setup_flops,
        compressed_solve_flops_per_rhs=solve_flops_per_rhs,
        compressed_solve_flops_total=solve_flops_total,
        total_flops_single_rhs=total_single,
        total_flops_multi_rhs=total_multi,
        fine_dense_matvec_flops=fine_dense_matvec,
        equiv_fine_matvecs_setup_only=local_setup_flops / fine_dense_matvec,
        equiv_fine_matvecs_solve_per_rhs=solve_flops_per_rhs / fine_dense_matvec,
        equiv_fine_matvecs_single_rhs=total_single / fine_dense_matvec,
        equiv_fine_matvecs_amortized_per_rhs=(
            (total_multi / float(n_rhs)) / fine_dense_matvec
        ),
        uncompressed_fine_solve_equiv_matvecs=iters_mean,
    )


@dataclass(frozen=True)
class HardenedVertexSolveResult:
    """Comprehensive hardened 3D vertex RCIP solve summary.

    Parameters:
        geometry: Domain name.
        pde: PDE name.
        param: PDE parameter.
        p_shell: Shell Gauss-Legendre order.
        p_core: Core Gauss-Legendre order.
        n_sub: Dyadic refinement depth.
        n_sources: Number of exterior sources evaluated.
        n_random_targets: Number of stratified random interior targets.
        err_interior_mean: Mean relative error at the canonical interior target
            across all sources.
        err_near_vertex_mean: Mean relative error at the canonical near-vertex
            target across all sources.
        err_near_vertex_max: Worst-case relative error at the canonical
            near-vertex target across all sources.
        overall_median_err: Median relative error over all
            ``n_sources * n_random_targets`` evaluations.
        overall_p95_err: 95th percentile relative error over all evaluations.
        overall_max_err: Worst-case (maximum) relative error over all
            ``n_sources * n_random_targets`` evaluations.
        near_0_5h_source_median_err: Median error specifically for the ``0.5 h``
            near-boundary source (Source 0).
        near_0_5h_source_max_err: Worst-case error specifically for the
            ``0.5 h`` near-boundary source (Source 0).
        per_source_summary: Tuple of per-source accuracy and GMRES dicts.
        distance_band_summary: Per-band ``count / median / p95 / max`` across
            all sources combined.
        near_0_5h_band_summary: Per-band ``count / median / p95 / max`` for the
            ``0.5 h`` source alone.
        cost: Explicit :class:`EquivalentFineMatvecCost` breakdown.
        local_setup_time_s: Wall-clock local compression time in seconds.
        total_setup_time_s: Total wall-clock setup time (including ``K_circ``).
        total_solve_time_s: Total GMRES solve wall-clock time across sources.
        eval_time_s: Total close-evaluation wall-clock time across all targets.
        n_doubled_levels: Maximum Redheffer-doubled levels on any cluster.
        metadata: Domain metadata dictionary.
    """

    geometry: str
    pde: str
    param: float
    p_shell: int
    p_core: int
    n_sub: int
    n_sources: int
    n_random_targets: int
    err_interior_mean: float
    err_near_vertex_mean: float
    err_near_vertex_max: float
    overall_median_err: float
    overall_p95_err: float
    overall_max_err: float
    near_0_5h_source_median_err: float
    near_0_5h_source_max_err: float
    per_source_summary: tuple[dict[str, Any], ...]
    distance_band_summary: dict[str, dict[str, float]]
    near_0_5h_band_summary: dict[str, dict[str, float]]
    cost: EquivalentFineMatvecCost
    local_setup_time_s: float
    total_setup_time_s: float
    total_solve_time_s: float
    eval_time_s: float
    n_doubled_levels: int
    metadata: dict[str, Any]
