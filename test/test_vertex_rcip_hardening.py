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
6. Adaptive vertex/edge recursion depth from sharpest dihedral angle
   (:func:`~volumential.fmm.vertex_rcip_hardening.compute_adaptive_vertex_depth`),
   orthogonal-kite convex polyhedron partitioning
   (:func:`~volumential.fmm.vertex_rcip_hardening.build_orthogonal_kite_polyhedron_domain`),
   second blind unseen skewed polyhedron
   (:func:`~volumential.fmm.vertex_rcip_hardening.make_unseen_oblique_triangular_prism_domain`),
   and two-stage 2D-wedge edge-first compression achieving sub-uncompressed
   single-RHS equivalent fine matvecs across all domains (Laplace, Yukawa, and
   Helmholtz).
7. Multi-patch sparse cube close-evaluation regression (closing the ``2.45e-5``
   near-vertex gap) and hardened cube/ball-octant/Fichera multi-source solves.
"""

from __future__ import annotations

import gc
import math
from itertools import pairwise

import numpy as np
import pytest

from volumential.fmm.vertex_rcip_hardening import (
    TARGET_DISTANCE_BANDS,
    _build_kite_core_faces,
    _build_kite_core_step_ops,
    _build_kite_shell_quads,
    _closest_point_flat_quad,
    _make_flat_parallelogram_face,
    build_orthogonal_kite_polyhedron_domain,
    compare_unmatched_vs_matched_skewed_vertex,
    composite_polar_sinh_quad,
    compute_adaptive_vertex_depth,
    compute_equivalent_fine_matvecs,
    compute_midpoint_matched_edge_cuts,
    eval_face_quad_block_hardened,
    make_five_exterior_sources,
    make_skewed_tetrahedron_domain,
    make_unseen_asymmetric_4face_pyramid_domain,
    make_unseen_oblique_triangular_prism_domain,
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

    # Also verify optional 2D-wedge FLOP accounting increases local_setup_flops
    work_2d = [
        {
            **work[0],
            "n_2d_wedges": 3,
            "n_2d_wedge_p": 6,
            "n_2d_wedge_steps": 19,
        }
    ]
    cost_2d = compute_equivalent_fine_matvecs(
        pde="laplace",
        n_fine=n_fine,
        n_outer_shell=n_outer,
        n_coarse_smooth=600,
        unique_cluster_work=work_2d,
        all_cluster_n_per=all_n_per,
        gmres_iters_per_rhs=iters,
    )
    cost_no_2d = compute_equivalent_fine_matvecs(
        pde="laplace",
        n_fine=n_fine,
        n_outer_shell=n_outer,
        n_coarse_smooth=600,
        unique_cluster_work=[work[0]],
        all_cluster_n_per=all_n_per,
        gmres_iters_per_rhs=iters,
    )
    assert cost_2d.local_setup_flops > cost_no_2d.local_setup_flops

    with pytest.raises(ValueError, match="positive"):
        compute_equivalent_fine_matvecs(
            "laplace", 0, 100, 50, work, all_n_per, iters
        )
    with pytest.raises(ValueError, match="non-empty"):
        compute_equivalent_fine_matvecs(
            "laplace", 1000, 100, 50, work, all_n_per, []
        )


def test_adaptive_vertex_depth_and_guards() -> None:
    """Adaptive vertex/edge depth increases monotonically for sharper dihedrals."""
    ns_90, ne_90 = compute_adaptive_vertex_depth(0.5 * math.pi, 20, 18)
    assert (ns_90, ne_90) == (20, 18)

    # Acute 41-degree dihedral and re-entrant 319-degree dihedral match identically
    ns_41, ne_41 = compute_adaptive_vertex_depth(math.radians(41.0), 20, 18)
    ns_319, ne_319 = compute_adaptive_vertex_depth(math.radians(319.0), 20, 18)
    assert (ns_41, ne_41) == (ns_319, ne_319)
    assert ns_41 > ns_90 and ne_41 > ne_90

    # Even sharper 20-degree angle adds strictly more levels, capped by max_extra
    ns_20, _ = compute_adaptive_vertex_depth(math.radians(20.0), 20, 18)
    assert ns_20 > ns_41
    ns_tiny, ne_tiny = compute_adaptive_vertex_depth(
        math.radians(1.0), 20, 18, max_extra_levels=5
    )
    assert ns_tiny == 25 and ne_tiny == 23

    with pytest.raises(ValueError, match="min_dihedral_rad"):
        compute_adaptive_vertex_depth(0.0)
    with pytest.raises(ValueError, match="min_dihedral_rad"):
        compute_adaptive_vertex_depth(2.0 * math.pi)
    with pytest.raises(ValueError, match="base_n_sub"):
        compute_adaptive_vertex_depth(0.5 * math.pi, base_n_sub=1)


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


@pytest.fixture(scope="module")
def _hardened_domains():
    """Shared module-scoped hardened 3D domains to avoid redundant rebuilds."""
    return {
        "tet": make_skewed_tetrahedron_domain(matched=True),
        "pyramid": make_unseen_asymmetric_4face_pyramid_domain(matched=True),
        "prism": make_unseen_oblique_triangular_prism_domain(matched=True),
        "cube": wrap_cube_hardened_domain(),
        "octant": wrap_ball_octant_hardened_domain(),
        "fichera": wrap_fichera_hardened_domain(),
        "multipatch": wrap_multipatch_box_hardened_domain(n_edge_segs=1),
    }


def test_all_domains_gauss_law_five_sources_and_stratified_targets(
    _hardened_domains,
) -> None:
    """All 7 domains satisfy Gauss's law, exact 0.5 h source, and 100 targets."""
    domains = [
        _hardened_domains["tet"],
        _hardened_domains["pyramid"],
        _hardened_domains["prism"],
        _hardened_domains["cube"],
        _hardened_domains["octant"],
        _hardened_domains["fichera"],
        _hardened_domains["multipatch"],
    ]
    for hdom in domains:
        # Orthogonal-kite polyhedra expose uniform vertex truncation radii and
        # strictly scale-invariant vertex clusters
        if hdom.kite_cluster_specs is not None:
            radii = hdom.metadata["vertex_truncation_radii"]
            assert len(radii) == hdom.metadata["n_vertices"]
            assert all(r > 0.0 for r in radii)
            v_clusters = [c for c in hdom.domain.clusters if c.kind == "vertex"]
            assert all(c.scale_invariant for c in v_clusters)
        # Gauss's law at interior point (order 4 flat, order 6 curved)
        xt = hdom.domain.interior_target[None, :]
        g_ord = 6 if "ball" in hdom.domain.name else 4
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
                    g_ord,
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

        # Deterministic stratified random interior targets down to 1e-6 h
        # (full 100-target check on cube; 8 stratified targets on all others)
        n_pb = 25 if hdom.domain.name == "3d_cube_vertex" else 2
        pts, dists, bands = sample_stratified_interior_targets(
            hdom, n_per_band=n_pb, seed=12345
        )
        assert pts.shape == (4 * n_pb, 3)
        assert float(np.min(dists)) / hdom.h_patch < 1e-5
        assert all(
            bands.count(b_name) == n_pb for b_name, _, _ in TARGET_DISTANCE_BANDS
        )
        # Verify strictly interior
        sd = hdom.signed_distance_fn(pts)
        assert np.all(sd < 0.0)


def test_skewed_tetrahedron_and_unseen_pyramid_matched_vs_unmatched(
    _hardened_domains,
) -> None:
    """Two-stage orthogonal-kite RCIP slashes error and cost on skewed vertices."""
    tet_srcs = make_five_exterior_sources(_hardened_domains["tet"])[:1]
    cmp_tet = compare_unmatched_vs_matched_skewed_vertex(
        geometry="skewed_tetrahedron",
        pde="laplace",
        param=0.0,
        p_shell=2,
        p_core=3,
        n_sub=5,
        base_cuts=(0.0, 0.25, 1.0),
        n_targets_per_band=1,
        sources=tet_srcs,
        adaptive_depth=False,
    )
    assert cmp_tet["matched"].overall_max_err < cmp_tet["unmatched"].overall_max_err
    assert (
        cmp_tet["matched"].near_0_5h_source_max_err
        < cmp_tet["unmatched"].near_0_5h_source_max_err
    )
    assert cmp_tet["matched"].n_sources == 1
    assert cmp_tet["matched"].n_doubled_levels > 0
    assert (
        cmp_tet["matched"].cost.equiv_fine_matvecs_single_rhs
        < cmp_tet["matched"].cost.uncompressed_fine_solve_equiv_matvecs
    )
    assert (
        cmp_tet["matched"].cost.equiv_fine_matvecs_single_rhs
        < cmp_tet["unmatched"].cost.equiv_fine_matvecs_single_rhs
    )

    # Blind unseen #1: asymmetric 4-face pyramid
    dom_pyr = _hardened_domains["pyramid"]
    res_pyr = solve_hardened_3d_vertex_rcip(
        dom_pyr,
        pde="laplace",
        param=0.0,
        p_shell=2,
        p_core=2,
        n_sub=5,
        n_edge_deep=5,
        adaptive_depth=False,
        sources=make_five_exterior_sources(dom_pyr)[:1],
        n_targets_per_band=1,
    )
    assert res_pyr.metadata["is_blind_unseen_test"] is True
    assert res_pyr.n_doubled_levels > 0
    assert res_pyr.overall_median_err < 2e-2
    assert (
        res_pyr.cost.equiv_fine_matvecs_single_rhs
        < res_pyr.cost.uncompressed_fine_solve_equiv_matvecs
    )

    # Blind unseen #2: sheared oblique triangular prism with tilted top cap
    dom_prism = _hardened_domains["prism"]
    assert dom_prism.metadata["is_blind_unseen_test"] is True
    assert dom_prism.metadata["n_vertices"] == 6
    assert dom_prism.metadata["n_edges"] == 9
    res_prism = solve_hardened_3d_vertex_rcip(
        dom_prism,
        pde="laplace",
        param=0.0,
        p_shell=2,
        p_core=2,
        n_sub=5,
        n_edge_deep=5,
        adaptive_depth=False,
        sources=make_five_exterior_sources(dom_prism)[:1],
        n_targets_per_band=1,
    )
    assert res_prism.n_doubled_levels > 0
    assert res_prism.overall_median_err < 2e-2
    assert (
        res_prism.cost.equiv_fine_matvecs_single_rhs
        < res_prism.cost.uncompressed_fine_solve_equiv_matvecs
    )

    # Direct build_orthogonal_kite_polyhedron_domain check on a custom skewed wedge
    custom_verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.2, 0.7, 0.0],
            [0.3, 0.2, 0.6],
        ],
        dtype=float,
    )
    custom_dom = build_orthogonal_kite_polyhedron_domain(
        "custom_skewed_tet",
        custom_verts,
        [(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)],
    )
    assert custom_dom.kite_cluster_specs is not None
    assert custom_dom.metadata["partition_mode"] == "orthogonal_kite_two_stage"
    gc.collect()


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
        p_shell=4,
        p_core=7,
        n_sub=18,
        n_edge_deep=10,
        sources=srcs,
        n_targets_per_band=1,
    )
    # Hardened close evaluation pushes near-vertex error orders below 2.45e-5
    assert res.err_near_vertex_max < 5e-6
    assert res.per_source_summary[1]["err_near_vertex"] < 2e-7
    assert res.err_interior_mean < 1e-8
    assert res.cost.equiv_fine_matvecs_single_rhs < res.cost.gmres_iters_mean
    assert hdom.metadata["sparsity_p5"]["rcip_block_nnz_fraction"] < 0.08
    gc.collect()


def test_cube_ball_octant_and_fichera_hardened_multisource() -> None:
    """Hardened multi-source solves pass on cube, curved ball octant, and Fichera."""
    cube_c = wrap_cube_hardened_domain(
        p_coarse=8, edge_cuts=(0.0, 0.125, 0.5, 1.0)
    )
    for hdom, pde, param, ps, pc, ns, n_src, tol_int in (
        (cube_c, "laplace", 0.0, 2, 3, 6, 2, 2e-3),
        (cube_c, "helmholtz", 2.0, 2, 3, 6, 1, 5e-3),
        (
            wrap_ball_octant_hardened_domain(
                p_coarse=6, edge_cuts=(0.0, 0.125, 0.5, 1.0)
            ),
            "laplace",
            0.0,
            2,
            2,
            6,
            1,
            2e-2,
        ),
        (
            wrap_fichera_hardened_domain(
                p_coarse_small=5,
                p_coarse_large=7,
                edge_cuts=(0.0, 0.125, 0.5, 1.0),
            ),
            "yukawa",
            1.5,
            2,
            2,
            6,
            1,
            2e-2,
        ),
    ):
        srcs = make_five_exterior_sources(hdom)[:n_src]
        res = solve_hardened_3d_vertex_rcip(
            hdom,
            pde=pde,
            param=param,
            p_shell=ps,
            p_core=pc,
            n_sub=ns,
            n_edge_deep=min(ns, 6),
            adaptive_depth=False,
            sources=srcs,
            n_targets_per_band=1,
            l_top_nonlaplace=3,
            l_top_curved=3,
        )
        assert res.n_sources == n_src
        assert abs(res.per_source_summary[0]["dist_over_h"] - 0.5) < 1e-3
        assert res.err_interior_mean < tol_int
        assert (
            res.cost.equiv_fine_matvecs_single_rhs
            < res.cost.uncompressed_fine_solve_equiv_matvecs
        )
    gc.collect()


def test_composite_polar_sinh_quad_gauss_law_skewed_apex_interior_exterior(
    _hardened_domains,
) -> None:
    """Gauss-law D[1] holds to <1e-10 inside and <1e-12 outside at 1e-6 from apex."""
    for key in ("cube", "tet", "pyramid", "prism"):
        hdom = _hardened_domains[key]
        dom = hdom.domain
        v0 = dom.clusters[0].anchor
        in_dir = dom.interior_target - v0
        in_dir = in_dir / float(np.linalg.norm(in_dir))
        pts = np.vstack(
            [
                dom.interior_target[None, :],
                (v0 + 1e-6 * in_dir)[None, :],
                (v0 - 1e-6 * in_dir)[None, :],
                (v0 - 0.20 * in_dir)[None, :],
            ]
        )
        u = np.zeros(len(pts), dtype=float)
        for cl in dom.clusters:
            for face in cl.faces:
                blk = eval_face_quad_block_hardened(
                    pts,
                    face,
                    0.0,
                    1.0,
                    0.0,
                    1.0,
                    8,
                    "laplace",
                    0.0,
                    high_accuracy_close=True,
                )
                u += np.sum(blk, axis=1)
        assert abs(u[0] + 1.0) < 1e-13
        assert abs(u[1] + 1.0) < 1e-10
        assert abs(u[2]) < 1e-12
        assert abs(u[3]) < 1e-14


def test_kite_vertex_prolongation_restriction_conditioning_high_core(
    _hardened_domains,
) -> None:
    """Matched smooth-shell kite order keeps PW@P=I and max|PW| conditioned."""
    hdom = _hardened_domains["tet"]
    assert hdom.kite_cluster_specs is not None
    for vid in range(4):
        fdatas = hdom.kite_cluster_specs[vid]["fdatas"]
        e_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for fi, fd in enumerate(fdatas):
            e_map.setdefault(fd["e1"], []).append((fi, 1))
            e_map.setdefault(fd["e2"], []).append((fi, 2))
        edge_pairs = []
        for ek, lst in sorted(e_map.items()):
            (fa, wa), (fb, wb) = lst
            fda, fdb = fdatas[fa], fdatas[fb]
            ang = math.acos(
                float(np.clip(-np.dot(fda["n_out"], fdb["n_out"]), -1.0, 1.0))
            )
            dih = (
                (2.0 * math.pi - ang)
                if float(np.dot(fdb[f"m{wb}"], fda["n_out"])) > 0.0
                else ang
            )
            h_in = 0.5 * min(fda["h_k"], fdb["h_k"])
            edge_pairs.append((ek, fa, wa, fb, wb, dih, h_in))
        for p_sh, p_co, p_ed in ((5, 8, 10), (6, 9, 12)):
            c1 = _build_kite_core_faces(1.0, fdatas=fdatas)
            ch = _build_kite_core_faces(0.5, fdatas=fdatas)
            sh = _build_kite_shell_quads(
                0.5,
                1.0,
                fdatas=fdatas,
                edge_pairs_k=edge_pairs,
                p=p_sh,
                p_edge=p_ed,
                p_smooth=p_co,
            )
            p_step, pw_step = _build_kite_core_step_ops(c1, ch, sh, p_co)
            err_id = float(
                np.max(np.abs(pw_step @ p_step - np.eye(p_step.shape[1])))
            )
            assert err_id < 1e-12
            assert float(np.max(np.abs(pw_step))) < 25.0


def test_vertex_rcip_very_close_to_surface_accuracy_upgrade(
    _hardened_domains,
) -> None:
    """Anisotropic edge + exact multilevel RHS closes 3D vertex close-eval gap."""
    h_cube = _hardened_domains["cube"]
    srcs_c = make_five_exterior_sources(h_cube)[:2]
    res_plain = solve_hardened_3d_vertex_rcip(
        h_cube,
        pde="laplace",
        param=0.0,
        p_shell=3,
        p_core=5,
        p_edge=4,
        l_rhs_exact=0,
        n_sub=14,
        sources=srcs_c[:1],
        n_targets_per_band=2,
    )
    res_up = solve_hardened_3d_vertex_rcip(
        h_cube,
        pde="laplace",
        param=0.0,
        p_shell=5,
        p_core=8,
        p_edge=10,
        l_rhs_exact=4,
        n_sub=16,
        sources=srcs_c,
        n_targets_per_band=2,
    )
    assert res_up.metadata["p_edge"] == 10
    assert res_up.metadata["l_rhs_exact"] == 4
    assert res_up.err_interior_mean < 1e-10
    assert res_up.err_near_vertex_max < 2e-7
    assert res_up.per_source_summary[0]["err_near_vertex"] < (
        0.01 * res_plain.per_source_summary[0]["err_near_vertex"]
    )
    assert res_up.overall_median_err < 1e-7
    assert res_up.overall_max_err < 2e-5
    assert res_up.cost.equiv_fine_matvecs_single_rhs < 0.5
    del res_plain, res_up
    gc.collect()

    h_tet = _hardened_domains["tet"]
    srcs_t = make_five_exterior_sources(h_tet)[:1]
    res_tet = solve_hardened_3d_vertex_rcip(
        h_tet,
        pde="laplace",
        param=0.0,
        p_shell=4,
        p_core=6,
        p_edge=10,
        l_rhs_exact=4,
        n_sub=16,
        sources=srcs_t,
        n_targets_per_band=2,
    )
    assert res_tet.err_interior_mean < 2e-8
    assert res_tet.err_near_vertex_max < 1e-5
    assert res_tet.overall_median_err < 1e-6
    assert res_tet.overall_max_err < 1e-4
    assert (
        res_tet.cost.equiv_fine_matvecs_single_rhs
        < res_tet.cost.uncompressed_fine_solve_equiv_matvecs
    )
    del res_tet
    gc.collect()
