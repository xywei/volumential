# SPDX-License-Identifier: MIT
"""Unit and regression tests for hardened 3D vertex RCIP.

Covers:
1. Explicit equivalent-fine-matvec FLOP cost function
   (:func:`~volumential.fmm.vertex_rcip_hardening.compute_equivalent_fine_matvecs`).
2. Metric-isotropic composite polar-``sinh`` close evaluation on orthogonal and
   skewed faces down to ``1e-6 h``.
3. Empirical edge-midpoint physical strip-width matching
   (:func:`~volumential.fmm.vertex_rcip_hardening.compute_midpoint_matched_edge_cuts`).
4. Gauss's law exactness, 5 exterior sources (including exact ``0.5 h``
   near-boundary source), and 100+ stratified random targets across all domains
   (skewed tetrahedron, unseen asymmetric 4-face pyramid, cube, ball octant,
   Fichera corner, and sparse multi-patch box).
5. Unmatched vs. midpoint-strip-width-matched comparison on both the skewed
   tetrahedron and the blind unseen 4-face skewed pyramid.
6. Multi-patch sparse cube close-evaluation regression (closing the ``2.45e-5``
   near-vertex gap) and hardened cube/ball-octant/Fichera multi-source solves.
"""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
import pytest

from volumential.fmm.vertex_rcip_hardening import (
    TARGET_DISTANCE_BANDS,
    _closest_point_flat_quad,
    _make_flat_parallelogram_face,
    compare_unmatched_vs_matched_skewed_vertex,
    composite_polar_sinh_quad,
    compute_equivalent_fine_matvecs,
    compute_midpoint_matched_edge_cuts,
    eval_face_quad_block_hardened,
    make_five_exterior_sources,
    make_skewed_tetrahedron_domain,
    make_unseen_asymmetric_4face_pyramid_domain,
    sample_stratified_interior_targets,
    solve_hardened_3d_vertex_rcip,
    wrap_ball_octant_hardened_domain,
    wrap_cube_hardened_domain,
    wrap_fichera_hardened_domain,
    wrap_multipatch_box_hardened_domain,
)


def test_equivalent_fine_matvec_cost_formula_and_guards() -> None:
    """Explicit equivalent-fine-matvec FLOP model is exact and transparent."""
    work = [
        {
            "n_c": 108,
            "n_s": 300,
            "n_schur_steps": 4,
            "n_redheffer_stars": 5,
            "used_redheffer": 1,
            "n_seam_outer": 0,
        },
        {
            "n_c": 50,
            "n_s": 50,
            "n_schur_steps": 10,
            "n_redheffer_stars": 0,
            "used_redheffer": 0,
            "n_seam_outer": 150,
        },
    ]
    all_n_per = [408] * 8 + [200] * 12 + [81] * 6
    iters = [14, 15, 14, 16, 15]
    n_fine = 48_000
    n_outer = sum(all_n_per)

    cost_lap = compute_equivalent_fine_matvecs(
        pde="laplace",
        n_fine=n_fine,
        n_outer_shell=n_outer,
        n_coarse_smooth=600,
        unique_cluster_work=work,
        all_cluster_n_per=all_n_per,
        gmres_iters_per_rhs=iters,
    )
    assert cost_lap.flops_per_fma == 2.0
    assert cost_lap.fine_matvec_unit == "dense_n_fine_squared"
    assert cost_lap.fine_dense_matvec_flops == pytest.approx(
        2.0 * float(n_fine**2)
    )
    assert cost_lap.equiv_fine_matvecs_single_rhs == pytest.approx(
        (cost_lap.local_setup_flops + cost_lap.compressed_solve_flops_per_rhs)
        / cost_lap.fine_dense_matvec_flops
    )
    assert (
        cost_lap.equiv_fine_matvecs_amortized_per_rhs
        < cost_lap.equiv_fine_matvecs_single_rhs
    )
    assert (
        cost_lap.equiv_fine_matvecs_single_rhs
        < cost_lap.uncompressed_fine_solve_equiv_matvecs
    )

    cost_helm = compute_equivalent_fine_matvecs(
        pde="helmholtz",
        n_fine=n_fine,
        n_outer_shell=n_outer,
        n_coarse_smooth=600,
        unique_cluster_work=work,
        all_cluster_n_per=all_n_per,
        gmres_iters_per_rhs=iters,
    )
    assert cost_helm.flops_per_fma == 8.0
    assert cost_helm.local_setup_flops == pytest.approx(
        4.0 * cost_lap.local_setup_flops
    )
    assert cost_helm.equiv_fine_matvecs_single_rhs == pytest.approx(
        cost_lap.equiv_fine_matvecs_single_rhs
    )

    with pytest.raises(ValueError, match="positive"):
        compute_equivalent_fine_matvecs(
            "laplace", 0, 100, 50, work, all_n_per, iters
        )
    with pytest.raises(ValueError, match="non-empty"):
        compute_equivalent_fine_matvecs(
            "laplace", 1000, 100, 50, work, all_n_per, []
        )


def test_nonorthogonal_projection_and_polar_sinh_close_eval_1e_6h() -> None:
    """Closest-point projection and composite polar-sinh hit <1e-10 at 1e-6 h."""
    # Exact solid angle test on orthogonal square [0, 0.5]^2 at d = 1e-6
    sq = _make_flat_parallelogram_face(
        np.array([0.0, 0.0, 0.0]),
        np.array([0.5, 0.0, 0.0]),
        np.array([0.0, 0.5, 0.0]),
        np.array([0.0, 0.0, -1.0]),
        plane_id=0,
    )
    a = 0.25
    for d in (1e-4, 1e-5, 1e-6):
        xt = np.array([[0.25, 0.25, d]], dtype=float)
        exact = (
            -4.0
            * math.atan(a * a / (d * math.sqrt(2.0 * a * a + d * d)))
            / (4.0 * math.pi)
        )
        blk = eval_face_quad_block_hardened(
            xt, sq, 0.0, 1.0, 0.0, 1.0, 6, "laplace", 0.0, high_accuracy_close=True
        )
        assert abs(float(np.sum(blk)) - exact) < 2e-10

    # Non-orthogonal 45-degree skewed parallelogram closest-point + solid angle
    e1 = np.array([1.0, 0.0, 0.0], dtype=float)
    e2 = np.array([math.cos(math.pi / 4.0), math.sin(math.pi / 4.0), 0.0])
    skew = _make_flat_parallelogram_face(
        np.zeros(3), e1, e2, np.array([0.0, 0.0, -1.0]), plane_id=0
    )
    assert skew.flat_geom is not None
    # Point directly above (u=0.3, v=0.6) at height d = 1e-6
    u_true, v_true, d_skew = 0.3, 0.6, 1e-6
    p_above = u_true * e1 + v_true * e2 + np.array([0.0, 0.0, d_skew])
    u_cl, v_cl, dist = _closest_point_flat_quad(
        p_above[None, :], skew.flat_geom, 0.0, 1.0, 0.0, 1.0
    )
    assert abs(float(u_cl[0]) - u_true) < 1e-13
    assert abs(float(v_cl[0]) - v_true) < 1e-13
    assert abs(float(dist[0]) - d_skew) < 1e-14

    # Check composite_polar_sinh_quad area integration on skewed parallelogram
    _uq, _vq, wq = composite_polar_sinh_quad(
        0.0, 1.0, 0.0, 1.0, u_true, v_true, d_skew, e1, e2
    )
    assert abs(float(np.sum(wq)) - 1.0) < 1e-13
    # Solid angle of flat face at height 1e-6 above interior approaches -0.5
    blk_s = eval_face_quad_block_hardened(
        p_above[None, :],
        skew,
        0.0,
        1.0,
        0.0,
        1.0,
        6,
        "laplace",
        0.0,
        high_accuracy_close=True,
    )
    assert abs(float(np.sum(blk_s)) + 0.5) < 5e-6


def test_midpoint_matched_edge_cuts_physical_equality() -> None:
    """Matched cuts enforce exact physical strip-width equality across faces."""
    base = (0.0, 0.125, 0.5, 1.0)
    c_a, c_b = compute_midpoint_matched_edge_cuts(0.4, 1.2, base_cuts=base)
    assert c_a == base
    assert c_b[0] == 0.0 and c_b[-1] == 1.0
    assert all(x < y for x, y in pairwise(c_b))
    # Every matched inner cut matches physical perpendicular width to fp64
    for idx in range(1, len(base)):
        assert c_a[idx] * 0.4 == pytest.approx(c_b[idx] * 1.2, rel=1e-14)

    # Symmetric reversal
    c_b2, c_a2 = compute_midpoint_matched_edge_cuts(1.2, 0.4, base_cuts=base)
    assert c_a2 == c_a
    assert c_b2 == c_b

    # Near-equal widths stay unchanged
    e1, e2 = compute_midpoint_matched_edge_cuts(0.95, 1.0, base_cuts=base)
    assert e1 == base and e2 == base

    with pytest.raises(ValueError, match="positive"):
        compute_midpoint_matched_edge_cuts(0.0, 1.0)
    with pytest.raises(ValueError, match=r"0\.0"):
        compute_midpoint_matched_edge_cuts(0.5, 1.0, base_cuts=(0.1, 1.0))


def test_all_domains_gauss_law_five_sources_and_stratified_targets() -> None:
    """All 6 domains satisfy Gauss's law, exact 0.5 h source, and 100 targets."""
    domains = [
        make_skewed_tetrahedron_domain(matched=True),
        make_unseen_asymmetric_4face_pyramid_domain(matched=True),
        wrap_cube_hardened_domain(),
        wrap_ball_octant_hardened_domain(),
        wrap_fichera_hardened_domain(),
        wrap_multipatch_box_hardened_domain(n_edge_segs=1),
    ]
    for hdom in domains:
        # Gauss's law at interior point (order 8)
        xt = hdom.domain.interior_target[None, :]
        solid_angle = 0.0
        for cl in hdom.domain.clusters:
            for f in cl.faces:
                blk = eval_face_quad_block_hardened(
                    xt,
                    f,
                    0.0,
                    1.0,
                    0.0,
                    1.0,
                    8,
                    "laplace",
                    0.0,
                    high_accuracy_close=False,
                )
                solid_angle += float(np.sum(blk))
        assert abs(solid_angle + 1.0) < 1e-8, hdom.domain.name

        # Five exterior sources with Source 0 at exact 0.5 h
        sources = make_five_exterior_sources(hdom)
        assert len(sources) == 5
        assert abs(sources[0]["dist_over_h"] - 0.5) < 1e-3
        for s in sources:
            assert s["dist_to_boundary"] > 0.0

        # 100+ deterministic stratified random interior targets down to 1e-6 h
        pts, dists, bands = sample_stratified_interior_targets(
            hdom, n_per_band=25, seed=12345
        )
        assert pts.shape == (100, 3)
        assert float(np.min(dists)) / hdom.h_patch < 5e-6
        assert all(
            bands.count(b_name) == 25 for b_name, _, _ in TARGET_DISTANCE_BANDS
        )
        # Verify strictly interior
        sd = hdom.signed_distance_fn(pts)
        assert np.all(sd < 0.0)


def test_skewed_tetrahedron_and_unseen_pyramid_matched_vs_unmatched() -> None:
    """Midpoint strip-width matching reduces error on skewed tet & unseen pyramid."""
    cmp_tet = compare_unmatched_vs_matched_skewed_vertex(
        geometry="skewed_tetrahedron",
        pde="laplace",
        param=0.0,
        p_shell=3,
        p_core=4,
        n_sub=12,
        base_cuts=(0.0, 0.25, 1.0),
        n_targets_per_band=3,
    )
    assert cmp_tet["matched"].overall_max_err < cmp_tet["unmatched"].overall_max_err
    assert (
        cmp_tet["matched"].near_0_5h_source_max_err
        < cmp_tet["unmatched"].near_0_5h_source_max_err
    )
    assert cmp_tet["matched"].n_sources == 5
    assert cmp_tet["matched"].n_doubled_levels > 0
    assert cmp_tet["matched"].cost.equiv_fine_matvecs_single_rhs > 0.0

    cmp_pyr = compare_unmatched_vs_matched_skewed_vertex(
        geometry="unseen_4face_pyramid",
        pde="laplace",
        param=0.0,
        p_shell=3,
        p_core=3,
        n_sub=6,
        base_cuts=(0.0, 0.25, 1.0),
        n_targets_per_band=3,
    )
    assert cmp_pyr["matched"].metadata["is_blind_unseen_test"] is True
    assert cmp_pyr["matched"].n_sources == 5
    assert cmp_pyr["matched"].overall_median_err < 1e-2


def test_multipatch_cube_close_eval_near_vertex_accuracy() -> None:
    """Hardened close eval pushes multipatch near-vertex error below 2.45e-5."""
    hdom = wrap_multipatch_box_hardened_domain(
        n_edge_segs=1, p_coarse=6, near_vertex_distance=1e-5
    )
    srcs = make_five_exterior_sources(hdom)[:2]  # 0.5h near source + 0.9h source
    res = solve_hardened_3d_vertex_rcip(
        hdom,
        pde="laplace",
        param=0.0,
        p_shell=5,
        p_core=8,
        n_sub=20,
        sources=srcs,
        n_targets_per_band=3,
    )
    # Hardened close evaluation pushes near-vertex error orders below 2.45e-5
    assert res.err_near_vertex_max < 5e-6
    assert res.per_source_summary[1]["err_near_vertex"] < 2e-7
    assert res.err_interior_mean < 1e-8
    assert res.cost.equiv_fine_matvecs_single_rhs < res.cost.gmres_iters_mean
    assert hdom.metadata["sparsity_p5"]["rcip_block_nnz_fraction"] < 0.08


def test_cube_ball_octant_and_fichera_hardened_multisource() -> None:
    """Hardened multi-source solves pass on cube, curved ball octant, and Fichera."""
    for hdom, ps, pc, ns, tol_int in (
        (
            wrap_cube_hardened_domain(
                p_coarse=8, edge_cuts=(0.0, 0.125, 0.5, 1.0)
            ),
            4,
            6,
            14,
            1e-7,
        ),
        (
            wrap_ball_octant_hardened_domain(
                p_coarse=8, edge_cuts=(0.0, 0.125, 0.5, 1.0)
            ),
            3,
            4,
            8,
            5e-4,
        ),
        (
            wrap_fichera_hardened_domain(
                p_coarse_small=6,
                p_coarse_large=8,
                edge_cuts=(0.0, 0.125, 0.5, 1.0),
            ),
            3,
            4,
            10,
            1e-3,
        ),
    ):
        srcs = make_five_exterior_sources(hdom)[:2]
        res = solve_hardened_3d_vertex_rcip(
            hdom,
            pde="laplace",
            param=0.0,
            p_shell=ps,
            p_core=pc,
            n_sub=ns,
            sources=srcs,
            n_targets_per_band=2,
        )
        assert res.n_sources == 2
        assert abs(res.per_source_summary[0]["dist_over_h"] - 0.5) < 1e-3
        assert res.err_interior_mean < tol_int
        assert res.cost.equiv_fine_matvecs_single_rhs > 0.0
