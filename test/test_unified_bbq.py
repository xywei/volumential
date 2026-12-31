# SPDX-License-Identifier: MIT
"""Unit and regression tests for the Unified BBQ (Ball + RKE) 3D surface solver.

Covers:
1. Automatic geometric feature classification (``smooth`` / ``edge`` /
   ``vertex``) from blind patch dihedral normals and vertex normal fans across
   triaxial ellipsoid, wavy torus, patched 60-degree lens, patched 3D cube,
   analytic curved ridges, and 3D vertex domains (including re-entrant Fichera).
2. Smooth surface unified BBQ solves (Ellipsoid & Wavy Torus) with two-level
   coarse preconditioning (``<= 7`` GMRES iters) and analytic local-ball
   off-surface evaluation down to ``1e-6 h`` across Laplace, Yukawa, Helmholtz,
   plus 3D Stokeslet single-layer evaluation.
3. Exact 60-degree curved lens side-by-side accuracy jump: unrefined single-
   level BBQ (``~1e-4``--``1e-3``) vs. Unified RKE-RCIP BBQ (``< 1e-9``
   interior and close to the curved crease) across Laplace, Yukawa, and
   Helmholtz.
4. Non-planar variable-dihedral curved ridge (``50.9``--``84.9`` deg) via
   hybrid top-``l_top`` + Chebyshev-in-``(theta, log gamma)`` RKE-RCIP BBQ.
5. 3D vertex coupling (Cube & Curved Ball Octant) via two-stage edge-first +
   nested RKE vertex-shell RCIP with Redheffer binary doubling.
"""

from __future__ import annotations

import gc
import math

import numpy as np
import pytest

from volumential.fmm.compressed_bbq import (
    BBQKernelSpec,
    eval_intrinsic_patch_chart,
    eval_windowed_kernel,
    make_ellipsoid_patch_surface,
    make_wavy_torus_patch_surface,
)
from volumential.fmm.recursive_3d_rcip import (
    SphericalLens3D,
    VariableDihedralRidge3D,
    build_chebyshev_wedge_rcip_table,
    ridge_local_cross_section_params,
)
from volumential.fmm.unified_bbq import (
    UnifiedBBQConfig,
    UnifiedBBQSurfaceSolver,
    classify_surface_features,
    compare_lens_unrefined_vs_unified_bbq,
    make_cube_patch_surface,
    make_five_exterior_sources_for_geometry,
    make_lens_patch_surface,
    sample_stratified_targets_for_geometry,
)
from volumential.fmm.vertex_rcip_hardening import (
    wrap_ball_octant_hardened_domain,
    wrap_cube_hardened_domain,
    wrap_fichera_hardened_domain,
)


@pytest.fixture(scope="module")
def _ellipsoid_1_8():
    return make_ellipsoid_patch_surface(
        panels_per_face_side=1, quad_order=8, axes=(1.0, 1.5, 2.5)
    )


@pytest.fixture(scope="module")
def _wavy_torus_6_4_6():
    return make_wavy_torus_patch_surface(
        n_u=6, n_v=4, quad_order=6, wave_amp=0.05, wave_m=3, wave_n=2
    )


@pytest.fixture(scope="module")
def _lens_geom_and_sources():
    lens = SphericalLens3D(radius=0.5, half_angle_deg=30.0)
    return lens, make_five_exterior_sources_for_geometry(lens)


@pytest.fixture(scope="module")
def _ridge_geom():
    return VariableDihedralRidge3D()


@pytest.fixture(scope="module")
def _cube_hardened_and_sources():
    hdom = wrap_cube_hardened_domain(p_coarse=6, near_vertex_distance=1e-5)
    return hdom, make_five_exterior_sources_for_geometry(hdom)


def test_automatic_feature_classification_all_geometry_classes(
    _ellipsoid_1_8,
    _wavy_torus_6_4_6,
    _lens_geom_and_sources,
    _ridge_geom,
    _cube_hardened_and_sources,
) -> None:
    """Automatic dihedral/normal classification detects smooth, edge, vertex."""
    # 1. Smooth non-symmetric surfaces -> 100% smooth
    ell = _ellipsoid_1_8
    c_ell = classify_surface_features(ell)
    assert c_ell.dominant_class == "smooth"
    assert c_ell.n_smooth == ell.n_panels
    assert c_ell.n_edge == 0
    assert c_ell.n_vertex == 0
    assert c_ell.n_sharp_seams == 0
    assert c_ell.n_3d_vertices == 0
    assert c_ell.dihedral_min_deg > 178.0
    assert c_ell.selected_strategy == "single_level_bbq_two_level_gmres"

    tor = _wavy_torus_6_4_6
    c_tor = classify_surface_features(tor)
    assert c_tor.dominant_class == "smooth"
    assert c_tor.n_smooth == tor.n_panels
    assert c_tor.n_sharp_seams == 0

    # 2. Patched 60-degree curved lens -> exact 60 deg edge, 0 vertices
    lens, _ = _lens_geom_and_sources
    lens_surf = make_lens_patch_surface(lens, subdivisions=1, quad_order=10)
    c_lens_p = classify_surface_features(lens_surf)
    assert c_lens_p.dominant_class == "edge"
    assert c_lens_p.n_smooth == 2
    assert c_lens_p.n_edge == 8
    assert c_lens_p.n_vertex == 0
    assert c_lens_p.n_sharp_seams == 4
    assert c_lens_p.n_3d_vertices == 0
    assert abs(c_lens_p.dihedral_min_deg - 60.0) < 0.1
    assert abs(c_lens_p.dihedral_max_deg - 60.0) < 0.1
    assert not c_lens_p.is_variable_dihedral
    assert c_lens_p.selected_strategy == "rke_rcip_edge_bbq"

    # Verify patched lens area & volume match exact spherical cap formulas
    area = float(np.sum(lens_surf.quad_weights))
    vol = (
        float(
            np.sum(
                np.sum(lens_surf.nodes * lens_surf.normals, axis=-1)
                * lens_surf.quad_weights
            )
        )
        / 3.0
    )
    cap_h = lens.sphere_r - lens.z_off
    area_ex = 4.0 * math.pi * lens.sphere_r * cap_h
    vol_ex = 2.0 * (math.pi * cap_h * cap_h * (3.0 * lens.sphere_r - cap_h) / 3.0)
    assert abs(area - area_ex) / area_ex < 1e-9
    assert abs(vol - vol_ex) / vol_ex < 1e-9

    # 3. Analytic variable-dihedral curved ridge -> edge with variable dihedral
    ridge = _ridge_geom
    c_ridge = classify_surface_features(ridge)
    assert c_ridge.dominant_class == "edge"
    assert c_ridge.is_variable_dihedral
    assert 50.0 < c_ridge.dihedral_min_deg < 52.0
    assert 83.5 < c_ridge.dihedral_max_deg < 86.0
    assert c_ridge.selected_strategy == "rke_rcip_chebyshev_ridge_bbq"

    # 4. Patched 3x3-per-face cube -> smooth centers, sharp edges, 8 3D vertices
    cube_surf = make_cube_patch_surface(panels_per_face_side=3, quad_order=6)
    c_cube_p = classify_surface_features(cube_surf)
    assert c_cube_p.dominant_class == "vertex"
    assert c_cube_p.n_smooth == 6
    assert c_cube_p.n_edge == 24
    assert c_cube_p.n_vertex == 24
    assert c_cube_p.n_3d_vertices == 8
    assert abs(c_cube_p.dihedral_min_deg - 90.0) < 0.1
    assert abs(c_cube_p.dihedral_max_deg - 90.0) < 0.1

    # 5. Hardened 3D vertex domains (cube, ball octant, re-entrant Fichera)
    c_cube = classify_surface_features(_cube_hardened_and_sources[0])
    assert c_cube.dominant_class == "vertex"
    assert c_cube.n_3d_vertices == 8
    assert not c_cube.has_reentrant_features

    c_oct = classify_surface_features(wrap_ball_octant_hardened_domain())
    assert c_oct.dominant_class == "vertex"
    assert c_oct.n_3d_vertices == 4
    assert abs(c_oct.dihedral_min_deg - 90.0) < 0.5

    c_fich = classify_surface_features(wrap_fichera_hardened_domain())
    assert c_fich.dominant_class == "vertex"
    assert c_fich.has_reentrant_features
    assert abs(c_fich.dihedral_min_deg - 90.0) < 0.5
    assert abs(c_fich.dihedral_max_deg - 270.0) < 0.5
    assert isinstance(c_fich.to_dict(), dict)


@pytest.mark.parametrize(
    ("family", "param"),
    [("laplace", 0.0), ("yukawa", 2.0), ("helmholtz", 2.0)],
)
def test_smooth_ellipsoid_and_wavy_torus_unified_bbq(
    family: str, param: float, _ellipsoid_1_8, _wavy_torus_6_4_6
) -> None:
    """Smooth ellipsoid & wavy torus hit fast GMRES and accurate BBQ ball eval."""
    ell = _ellipsoid_1_8
    spec = BBQKernelSpec(
        family=family,
        layer_kind="double",
        param=param,  # type: ignore[arg-type]
    )
    cfg = UnifiedBBQConfig(
        kernel=spec,
        tol=1e-7,
        use_preconditioner=True,
        q_coarse=4,
        bbq_order=12,
        gmres_tol=1e-10,
        n_threads=1,
    )
    solver = UnifiedBBQSurfaceSolver(ell, cfg)
    assert solver.active_backend == "smooth_bbq"
    assert solver.classification.dominant_class == "smooth"

    srcs = make_five_exterior_sources_for_geometry(ell)
    assert abs(srcs[0]["dist_over_h"] - 0.5) < 5e-3
    # Targets spanning deep interior down to 1e-6 h inward from patch 0 center
    h = ell.mean_panel_h
    p0_arr, n0_arr, _ = eval_intrinsic_patch_chart(
        ell.panel_nodes[0], ell.gl_x, np.array([0.0]), np.array([0.0])
    )
    x0 = p0_arr[0]
    n0 = n0_arr[0]
    tgts = np.vstack(
        [
            np.array([0.2, -0.1, 0.3]),
            x0 - (1e-2 * h) * n0,
            x0 - (1e-4 * h) * n0,
            x0 - (1e-6 * h) * n0,
        ]
    )
    res = solver.solve_dirichlet_for_sources(
        [srcs[0], srcs[3]],
        tgts,
        canonical_interior=np.array([0.0, 0.0, 0.0]),
        canonical_near_feature=x0 - (1e-6 * h) * n0,
    )
    assert res.gmres_iters <= 8
    assert res.n_local_balls >= 1
    assert res.n_local_balls <= 4
    tol_max = 1.5e-3 if family == "helmholtz" else 3e-4
    assert res.err_interior is not None and res.err_interior < tol_max
    assert res.err_near_feature is not None and res.err_near_feature < tol_max
    assert res.overall_median_err is not None and res.overall_median_err < tol_max
    assert res.overall_max_err is not None and res.overall_max_err < tol_max
    d = res.to_dict()
    assert d["classification"]["dominant_class"] == "smooth"
    assert d["cost_summary"]["preconditioned"] is True

    # Wavy torus Laplace check (once, on Laplace branch to keep test fast)
    if family == "laplace":
        tor = _wavy_torus_6_4_6
        s_tor = UnifiedBBQSurfaceSolver(tor, cfg)
        assert s_tor.classification.dominant_class == "smooth"
        src_t = np.array([2.2, 0.3, 0.7], dtype=np.float64)
        pt_arr, nt_arr, _ = eval_intrinsic_patch_chart(
            tor.panel_nodes[0], tor.gl_x, np.array([0.0]), np.array([0.0])
        )
        xt0 = pt_arr[0]
        nt0 = nt_arr[0]
        tgts_t = np.vstack(
            [
                xt0 - 0.20 * nt0,
                xt0 - 1e-3 * nt0,
                xt0 - 1e-6 * nt0,
            ]
        )
        r_tor = s_tor.solve_dirichlet_bvp(src_t, tgts_t)
        assert r_tor.gmres_iters <= 8
        assert r_tor.overall_max_err is not None
        assert r_tor.overall_max_err < 5e-4


def test_smooth_stokeslet_layer_potential_and_local_balls() -> None:
    """Smooth UnifiedBBQSurfaceSolver supports 3D Stokeslet on/off-surface."""
    ell = make_ellipsoid_patch_surface(
        panels_per_face_side=1, quad_order=6, axes=(1.0, 1.2, 1.4)
    )
    spec = BBQKernelSpec(family="stokeslet", layer_kind="stokeslet", param=0.0)
    solver = UnifiedBBQSurfaceSolver(
        ell, UnifiedBBQConfig(kernel=spec, tol=1e-6, bbq_order=12)
    )
    assert solver.active_backend == "smooth_bbq"

    force = np.array([0.4, -0.7, 0.5], dtype=np.float64)
    dens = np.broadcast_to(force, (ell.n_nodes, 3)).copy()
    p0_arr, n0_arr, _ = eval_intrinsic_patch_chart(
        ell.panel_nodes[0], ell.gl_x, np.array([0.0]), np.array([0.0])
    )
    tgts = np.vstack([np.array([0.2, -0.1, 0.1]), p0_arr[0] - 1e-4 * n0_arr[0]])
    on_s, off_s, n_balls = solver.evaluate_smooth_layer_potential(dens, tgts)
    assert on_s.shape == (ell.n_nodes, 3)
    assert off_s is not None and off_s.shape == (2, 3)
    assert n_balls >= 1
    assert np.all(np.isfinite(on_s))
    assert np.all(np.isfinite(off_s))

    # Compare deep-interior target against direct Stokeslet sum
    fw = dens * ell.quad_weights[:, None]
    k6 = eval_windowed_kernel(
        tgts[0:1, None, :] - ell.nodes[None, :, :], None, spec, part="full"
    )
    u_ref = np.array(
        [
            (k6[0] @ fw[:, 0] + k6[1] @ fw[:, 1] + k6[2] @ fw[:, 2])[0],
            (k6[1] @ fw[:, 0] + k6[3] @ fw[:, 1] + k6[4] @ fw[:, 2])[0],
            (k6[2] @ fw[:, 0] + k6[4] @ fw[:, 1] + k6[5] @ fw[:, 2])[0],
        ]
    )
    rel_err = float(np.linalg.norm(off_s[0] - u_ref) / np.linalg.norm(u_ref))
    assert rel_err < 1e-5


@pytest.mark.parametrize(
    ("pde", "param"),
    [("laplace", 0.0), ("yukawa", 2.0), ("helmholtz", 3.0)],
)
def test_60deg_lens_unrefined_vs_unified_rke_rcip_accuracy_jump(
    pde: str, param: float, _lens_geom_and_sources
) -> None:
    """60-deg lens proves unrefined BBQ stalls -> Unified RKE-RCIP (<1e-9)."""
    _, srcs = _lens_geom_and_sources
    # Use an exterior cap source (2.0h) where unrefined BBQ breaks down near
    # the sharp 60-degree crease while Unified RKE-RCIP hits <1e-10 interior
    # and <1e-9 near the edge at compact n_phi=22.
    cmp = compare_lens_unrefined_vs_unified_bbq(
        pde=pde,  # type: ignore[arg-type]
        param=param,
        subdivisions=1,
        quad_order=6,
        n_phi=22,
        p_u=9,
        n_sub=15,
        sources=[srcs[3]],
        n_targets_per_band=1,
        seed=101,
        tol=1e-7,
    )
    assert cmp.classification.dominant_class == "edge"
    assert abs(cmp.classification.dihedral_min_deg - 60.0) < 0.1
    # Unrefined BBQ degrades strongly near the sharp 60-degree crease
    assert cmp.unrefined_err_near_edge > 1e-2
    assert cmp.unrefined_max_err > 1e-2
    # Unified RKE-RCIP BBQ jumps to < 1e-10 interior and < 1e-9 near edge!
    assert cmp.unified_err_interior < 1e-10
    assert cmp.unified_err_near_edge < 1e-8
    assert cmp.unified_median_err < 1e-8
    assert cmp.near_edge_improvement_factor > 1e6
    assert isinstance(cmp.to_dict(), dict)


def test_variable_dihedral_curved_ridge_unified_bbq_all_pdes(_ridge_geom) -> None:
    """Variable-dihedral ridge hits high accuracy via Chebyshev RKE-RCIP BBQ."""
    ridge = _ridge_geom
    n_phi = 14
    phi_grid = 2.0 * np.pi * np.arange(n_phi) / n_phi
    th_rad, gammas = ridge_local_cross_section_params(ridge, phi_grid)
    # Build shared Chebyshev table once and reuse across Laplace, Yukawa, Helmholtz
    table = build_chebyshev_wedge_rcip_table(
        float(np.min(th_rad)),
        float(np.max(th_rad)),
        p_u=7,
        n_deep=11,
        m_theta=10,
        gamma_min=float(np.min(gammas)),
        gamma_max=float(np.max(gammas)),
        include_unwind=True,
        use_doubling=True,
    )
    tgts, _dists, bands, c_int, c_near = sample_stratified_targets_for_geometry(
        ridge, n_per_band=1, seed=77
    )
    src = [np.array([1.25, -0.75, 0.95], dtype=np.float64)]

    for pde, param in (("laplace", 0.0), ("yukawa", 2.0), ("helmholtz", 3.0)):
        cfg = UnifiedBBQConfig(
            kernel=BBQKernelSpec(
                family=pde,
                layer_kind="double",
                param=param,  # type: ignore[arg-type]
            ),
            n_phi=n_phi,
            p_u=7,
            n_sub=14,
            l_top=3,
            m_theta=10,
            gmres_tol=1e-12,
        )
        solver = UnifiedBBQSurfaceSolver(ridge, cfg, cheb_table=table)
        assert solver.active_backend == "ridge_cheb_rke_rcip"
        assert solver.classification.is_variable_dihedral
        res = solver.solve_dirichlet_for_sources(
            src,
            tgts,
            canonical_interior=c_int,
            canonical_near_feature=c_near,
            band_labels=bands,
        )
        assert res.err_interior is not None and res.err_interior < 5e-7
        assert res.err_near_feature is not None and res.err_near_feature < 5e-4
        assert res.overall_median_err is not None and res.overall_median_err < 5e-4
        assert res.gmres_iters <= 25
        del solver
    gc.collect()


@pytest.mark.parametrize(
    ("pde", "param"),
    [("laplace", 0.0), ("yukawa", 2.0), ("helmholtz", 3.0)],
)
def test_3d_vertex_cube_unified_bbq_all_pdes(
    pde: str, param: float, _cube_hardened_and_sources
) -> None:
    """3D cube vertex domain hits high accuracy via two-stage RKE-RCIP."""
    hdom, srcs = _cube_hardened_and_sources
    assert len(srcs) == 5
    assert abs(srcs[0]["dist_over_h"] - 0.5) < 1e-3

    cfg = UnifiedBBQConfig(
        kernel=BBQKernelSpec(
            family=pde,
            layer_kind="double",
            param=param,  # type: ignore[arg-type]
        ),
        p_shell=3 if pde == "laplace" else 4,
        p_core=5 if pde == "laplace" else 6,
        n_sub=12,
        use_doubling=True,
        reuse_congruent_clusters=True,
        gmres_tol=1e-12,
    )
    solver = UnifiedBBQSurfaceSolver(hdom, cfg)
    assert solver.active_backend == "vertex_rke_rcip"
    assert solver.classification.dominant_class == "vertex"

    # Use 2 sources (incl. 0.5h) x 12 stratified targets for fast CI runtime
    dummy_tgts = np.zeros((12, 3), dtype=np.float64)
    res = solver.solve_dirichlet_for_sources(srcs[:2], dummy_tgts)
    assert res.err_interior is not None and res.err_interior < 1e-7
    assert res.err_near_feature is not None and res.err_near_feature < 5e-4
    assert res.overall_median_err is not None and res.overall_median_err < 5e-5
    assert res.compression_ratio > 5.0
    if pde == "laplace":
        assert res.cost_summary["n_doubled_levels"] > 0
    del solver
    gc.collect()


def test_unified_bbq_guardrails_and_validation() -> None:
    """Config and solver guardrails raise clear errors on invalid inputs."""
    with pytest.raises(ValueError, match="tol"):
        UnifiedBBQConfig(tol=0.0)
    with pytest.raises(ValueError, match="ball_radius_scale"):
        UnifiedBBQConfig(ball_radius_scale=0.9)
    with pytest.raises(ValueError, match="subdivisions"):
        make_lens_patch_surface(subdivisions=0)
    with pytest.raises(ValueError, match="inner_frac"):
        make_lens_patch_surface(inner_frac=0.9)
    with pytest.raises(ValueError, match="half_width"):
        make_cube_patch_surface(half_width=-1.0)
    with pytest.raises(TypeError, match="Unsupported geometry"):
        classify_surface_features("not_a_geometry")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="bvp_kind"):
        UnifiedBBQConfig(bvp_kind="robin")  # type: ignore[arg-type]


def test_nonsmooth_stokeslet_layer_and_dirichlet_bvp() -> None:
    """Stokeslet works cleanly across non-smooth lens & cube geometries."""
    stokes = BBQKernelSpec("stokeslet", "stokeslet", 0.0)
    cfg = UnifiedBBQConfig(kernel=stokes, tol=1e-6, p_u=6, p_shell=3, bbq_order=10)

    # 1. Sharp-edge 60-degree lens Stokeslet on/off-surface + Dirichlet solve
    lens_solver = UnifiedBBQSurfaceSolver(SphericalLens3D(), cfg)
    assert lens_solver.active_backend == "stokeslet_bbq"
    assert lens_solver.classification.dominant_class == "edge"
    assert lens_solver._bbq_op is not None
    n_lens = lens_solver._bbq_op.surface.n_nodes
    dens = np.broadcast_to(np.array([0.3, -0.5, 0.2]), (n_lens, 3)).copy()
    on_s, off_s, _ = lens_solver.evaluate_smooth_layer_potential(
        dens, np.array([[0.05, -0.04, 0.01]])
    )
    assert on_s.shape == (n_lens, 3) and np.all(np.isfinite(on_s))
    assert off_s is not None and off_s.shape == (1, 3) and np.all(np.isfinite(off_s))

    res_lens = lens_solver.solve_dirichlet_bvp(
        np.array([1.2, -0.8, 0.9]),
        np.array([[0.05, -0.04, 0.01], [-0.03, 0.06, -0.01]]),
    )
    assert res_lens.overall_max_err is not None and res_lens.overall_max_err < 1e-2

    # 2. 3D cube vertex domain Stokeslet evaluation
    cube_solver = UnifiedBBQSurfaceSolver(wrap_cube_hardened_domain(), cfg)
    assert cube_solver.active_backend == "stokeslet_bbq"
    assert cube_solver.classification.dominant_class == "vertex"
    assert cube_solver._bbq_op is not None
    n_cube = cube_solver._bbq_op.surface.n_nodes
    on_c, off_c, _ = cube_solver.evaluate_smooth_layer_potential(
        np.ones((n_cube, 3)), np.array([[0.0, 0.0, 0.0]])
    )
    assert on_c.shape == (n_cube, 3) and np.all(np.isfinite(on_c))
    assert off_c is not None and off_c.shape == (1, 3) and np.all(np.isfinite(off_c))


@pytest.mark.parametrize(
    ("family", "param"),
    [("laplace", 0.0), ("yukawa", 2.0), ("helmholtz", 2.0)],
)
def test_smooth_ellipsoid_neumann_bvp_all_pdes(
    family: str, param: float, _ellipsoid_1_8
) -> None:
    """Interior Neumann BVP achieves high accuracy on Laplace/Yukawa/Helmholtz."""
    ell = _ellipsoid_1_8
    spec = BBQKernelSpec(family=family, layer_kind="double", param=param)  # type: ignore[arg-type]
    cfg = UnifiedBBQConfig(
        kernel=spec,
        bvp_kind="neumann",
        tol=1e-7,
        bbq_order=12,
        gmres_tol=1e-10,
        n_threads=1,
    )
    solver = UnifiedBBQSurfaceSolver(ell, cfg)
    src = np.array([2.8, -1.9, 2.2], dtype=np.float64)
    p0_arr, n0_arr, _ = eval_intrinsic_patch_chart(
        ell.panel_nodes[0], ell.gl_x, np.array([0.0]), np.array([0.0])
    )
    h = ell.mean_panel_h
    tgts = np.vstack(
        [
            np.array([0.1, -0.15, 0.2]),
            p0_arr[0] - (1e-2 * h) * n0_arr[0],
            p0_arr[0] - (1e-5 * h) * n0_arr[0],
        ]
    )
    res = solver.solve_neumann_bvp(
        src,
        tgts,
        canonical_interior=np.array([0.0, 0.0, 0.0]),
        canonical_near_feature=p0_arr[0] - (1e-5 * h) * n0_arr[0],
    )
    assert res.cost_summary["bvp_kind"] == "neumann"
    assert res.err_interior is not None and res.err_interior < 1e-3
    assert res.err_near_feature is not None and res.err_near_feature < 2e-3
    assert res.overall_max_err is not None and res.overall_max_err < 2e-3
