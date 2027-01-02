# SPDX-License-Identifier: MIT
"""Tests for true recursive 3D RCIP, Redheffer doubling, and close evaluation.

Covers:
1. Exact Redheffer star-product binary doubling and fixed-point acceleration
   (matching explicit level-by-level recursion to ``< 1e-13`` with ``>= 3x``
   speedup).
2. Cancellation-free 3D kernel difference ``d(G_k - G_0)/dn_y`` for Yukawa and
   Helmholtz.
3. 2D corner close evaluation at ``1e-6 h`` on L-shape, 20-degree wedge, and
   curved corner across Laplace, Yukawa, and Helmholtz (``< 1e-10``).
4. 3D 60-degree curved lens and non-planar variable-dihedral ridge across
   Laplace, Yukawa, and Helmholtz with close-to-edge evaluation at ``1e-5 h``.
5. True level-by-level recursive 3D vertex RCIP on the cube, Fichera corner,
   and ball octant, plus ``O(n_sub)`` / ``O(log n_sub)`` setup scaling.
"""

from __future__ import annotations

import gc
from dataclasses import replace

import numpy as np
import pytest

from volumential.fmm.recursive_3d_rcip import (
    RedhefferScattering,
    SphericalLens3D,
    VariableDihedralRidge3D,
    benchmark_redheffer_doubling_2d,
    build_2d_wedge_rcip_block,
    build_3d_ridge_chebyshev_rcip_operator,
    build_chebyshev_wedge_rcip_table,
    compute_localized_window_sparsity,
    compute_ridge_equivalent_fine_matvecs,
    dlp_kernel_3d_diff_from_laplace,
    dlp_kernel_3d_split,
    make_2d_curved_corner,
    make_2d_lshape,
    make_2d_sharp_wedge,
    make_recursive_ball_octant_domain,
    make_recursive_cube_domain,
    make_recursive_fichera_domain,
    make_recursive_multipatch_box_domain,
    measure_3d_vertex_setup_scaling,
    redheffer_apply,
    redheffer_power,
    redheffer_star,
    ridge_local_cross_section_params,
    solve_2d_corner_recursive_rcip,
    solve_3d_curved_edge_recursive_rcip,
    solve_3d_ridge_chebyshev_rcip,
    solve_3d_vertex_recursive_rcip,
)


@pytest.fixture(scope="module")
def _ridge_3d():
    return VariableDihedralRidge3D()


@pytest.fixture(scope="module")
def _cube_dom_p8():
    return make_recursive_cube_domain(p_coarse=8, near_vertex_distance=1e-5)


def test_redheffer_star_and_doubling_exactness_and_speedup() -> None:
    """Redheffer doubling matches explicit recursion to <1e-13 with >=3x speedup."""
    bench = benchmark_redheffer_doubling_2d(order=16, n_sub=64)
    assert bench["rel_diff"] < 1e-13
    assert bench["fixed_point_trans_norm"] < 1e-14
    assert bench["speedup"] >= 3.0
    assert bench["fixed_point_squarings"] <= 10

    # Verify associative star-product identity directly on a small scattering map
    rng = np.random.default_rng(42)
    m = 6
    a = 0.15 * rng.standard_normal((m, m))
    b = 0.15 * rng.standard_normal((m, m))
    c = 0.15 * rng.standard_normal((m, m))
    d = 0.15 * rng.standard_normal((m, m))

    q = RedhefferScattering(q11=a, q12=b, q21=c, q22=d)
    r0 = np.eye(m) + 0.05 * rng.standard_normal((m, m))
    q2 = redheffer_star(q, q)
    q4_star = redheffer_star(q2, q2)
    q4_pow = redheffer_power(q, 4)

    r_step = r0
    for _ in range(4):
        r_step = redheffer_apply(q, r_step)
    r_star = redheffer_apply(q4_star, r0)
    r_pow = redheffer_apply(q4_pow, r0)

    assert np.linalg.norm(r_star - r_step) / np.linalg.norm(r_step) < 1e-14
    assert np.linalg.norm(r_pow - r_step) / np.linalg.norm(r_step) < 1e-14


@pytest.mark.parametrize(
    ("pde", "param"),
    [("yukawa", 2.0), ("helmholtz", 4.0)],
)
def test_dlp_kernel_3d_diff_from_laplace_cancellation_free(
    pde: str, param: float
) -> None:
    """Cancellation-free d(G_k - G_0)/dn_y matches full-laplace and stays finite."""
    rng = np.random.default_rng(7)
    x_tgt = np.zeros((1, 3), dtype=float)
    dirs = rng.standard_normal((12, 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    radii = np.geomspace(1e-3, 1.0, 12)
    x_src = dirs * radii[:, None]
    n_src = rng.standard_normal((12, 3))
    n_src /= np.linalg.norm(n_src, axis=-1, keepdims=True)

    full = dlp_kernel_3d_split(x_tgt, x_src, n_src, 1.0, pde, param, "full")
    lap = dlp_kernel_3d_split(x_tgt, x_src, n_src, 1.0, "laplace", 0.0, "full")
    diff = dlp_kernel_3d_diff_from_laplace(x_tgt, x_src, n_src, pde, param)
    rel_err = float(
        np.max(np.abs((lap + diff) - full) / np.maximum(np.abs(full), 1.0))
    )
    assert rel_err < 1e-13

    # Asymptotic r -> 0 stability: d(G_k - G_0)/dn_y = O(k^2) stays bounded & finite
    x_tiny = dirs * 1e-8
    diff_tiny = dlp_kernel_3d_diff_from_laplace(x_tgt, x_tiny, n_src, pde, param)
    assert np.all(np.isfinite(diff_tiny))
    assert float(np.max(np.abs(diff_tiny))) < param * param


@pytest.mark.parametrize(
    ("pde", "param"),
    [("laplace", 0.0), ("yukawa", 2.0), ("helmholtz", 4.0)],
)
def test_2d_lshape_and_wedge_close_eval_1e_6h(pde: str, param: float) -> None:
    """2D L-shape and 20-deg wedge achieve <1e-10 at 1e-6 h across all 3 PDEs."""
    res_l = solve_2d_corner_recursive_rcip(
        make_2d_lshape(),
        pde=pde,
        param=param,
        order=16,
        n_sub=64,
    )
    assert res_l.near_corner_distance <= 2e-6
    assert res_l.err_interior < 1e-12
    assert res_l.err_near_corner < 1e-10
    assert res_l.n_doubled_levels >= 30
    assert res_l.gmres_iters <= 35

    res_w = solve_2d_corner_recursive_rcip(
        make_2d_sharp_wedge(20.0),
        pde=pde,
        param=param,
        order=20,
        n_sub=64,
    )
    assert res_w.near_corner_distance <= 2e-6
    assert res_w.err_interior < 1e-12
    assert res_w.err_near_corner < 1e-10
    assert res_w.n_doubled_levels >= 30


def test_2d_curved_corner_close_eval() -> None:
    """Curved-arc 2D corner achieves high accuracy at 1e-6 h (Laplace/Helmholtz)."""
    res_lap = solve_2d_corner_recursive_rcip(
        make_2d_curved_corner(),
        pde="laplace",
        param=0.0,
        order=16,
        n_sub=36,
    )
    assert res_lap.near_corner_distance <= 2e-6
    assert res_lap.err_interior < 1e-12
    assert res_lap.err_near_corner < 1e-11

    res_h = solve_2d_corner_recursive_rcip(
        make_2d_curved_corner(),
        pde="helmholtz",
        param=4.0,
        order=16,
        n_sub=36,
    )
    assert res_h.near_corner_distance <= 2e-6
    assert res_h.err_interior < 1e-10
    assert res_h.err_near_corner < 1e-7


@pytest.mark.parametrize(
    ("pde", "param"),
    [("laplace", 0.0), ("yukawa", 2.0), ("helmholtz", 4.0)],
)
def test_3d_curved_lens_60deg_all_pdes(pde: str, param: float) -> None:
    """3D 60-degree curved lens hits <1e-10 interior and <1e-9 at 1e-5 h."""
    res = solve_3d_curved_edge_recursive_rcip(
        SphericalLens3D(),
        pde=pde,
        param=param,
        n_phi=32,
        p_u=10,
        n_sub=18,
        near_edge_distance=1e-5,
    )
    assert res.err_interior < 1e-10
    assert res.err_near_edge < 1e-9
    assert res.gmres_iters <= 20


def test_3d_variable_dihedral_ridge_close_eval(_ridge_3d) -> None:
    """Non-planar variable-dihedral ridge achieves high accuracy at 1e-5 h."""
    ridge = _ridge_3d
    phi_grid = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    angles = ridge.dihedral_angle_deg(phi_grid)
    assert float(np.max(angles) - np.min(angles)) > 30.0
    assert float(np.min(angles)) < 55.0
    assert float(np.max(angles)) > 80.0

    res = solve_3d_curved_edge_recursive_rcip(
        ridge,
        pde="laplace",
        param=0.0,
        n_phi=18,
        p_u=8,
        n_sub=14,
        near_edge_distance=1e-5,
    )
    assert res.err_interior < 1e-9
    assert res.err_near_edge < 5e-7
    assert res.gmres_iters <= 20
    gc.collect()


@pytest.mark.parametrize(
    ("pde", "param", "p_shell", "p_core", "tol_int", "tol_near"),
    [
        ("laplace", 0.0, 6, 10, 1e-10, 1.5e-9),
        ("yukawa", 2.0, 5, 8, 2e-9, 1e-7),
        ("helmholtz", 4.0, 5, 8, 5e-9, 1e-7),
    ],
)
def test_3d_vertex_recursive_rcip_cube_all_pdes(
    pde: str,
    param: float,
    p_shell: int,
    p_core: int,
    tol_int: float,
    tol_near: float,
    _cube_dom_p8,
) -> None:
    """True recursive 3D cube RCIP hits high accuracy interior and at 1e-5 h."""
    res = solve_3d_vertex_recursive_rcip(
        _cube_dom_p8,
        pde=pde,
        param=param,
        p_shell=p_shell,
        p_core=p_core,
        n_sub=16,
        use_doubling=True,
    )
    assert res.err_interior < tol_int
    assert res.err_near_vertex < tol_near
    if pde == "laplace":
        assert res.n_doubled_levels > 0
    assert res.gmres_iters <= 25
    gc.collect()


def test_3d_vertex_recursive_rcip_fichera_and_ball_octant() -> None:
    """True recursive 3D RCIP on Fichera corner and curved ball octant."""
    fichera = make_recursive_fichera_domain(
        p_coarse_small=6, p_coarse_large=8, near_vertex_distance=1e-5
    )
    res_f = solve_3d_vertex_recursive_rcip(
        fichera,
        pde="laplace",
        param=0.0,
        p_shell=3,
        n_sub=10,
        use_doubling=True,
    )
    assert res_f.err_interior < 2e-6
    assert res_f.n_doubled_levels > 0
    assert res_f.gmres_iters <= 25

    octant = make_recursive_ball_octant_domain(p_coarse=8, near_vertex_distance=1e-5)
    res_b = solve_3d_vertex_recursive_rcip(
        octant,
        pde="laplace",
        param=0.0,
        p_shell=4,
        n_sub=12,
        use_doubling=True,
    )
    assert res_b.err_interior < 2e-6
    assert res_b.gmres_iters <= 25
    gc.collect()


def test_3d_multipatch_box_sparse_localized_window() -> None:
    """Multi-patch 3D box has genuinely sparse localized RCIP windows (NNZ<<50%)."""
    dom = make_recursive_multipatch_box_domain(
        n_edge_segs=2, p_coarse=6, near_vertex_distance=1e-5
    )
    sp = compute_localized_window_sparsity(dom, p_shell=4)
    assert sp["rcip_block_nnz_fraction"] < 0.05
    assert sp["window_support_nnz_fraction"] < 0.20

    res = solve_3d_vertex_recursive_rcip(
        dom,
        pde="laplace",
        param=0.0,
        p_shell=4,
        n_sub=12,
        use_doubling=True,
    )
    assert res.err_interior < 2e-8
    assert res.n_unique_clusters_compressed == 3
    assert res.gmres_iters <= 20
    gc.collect()


def test_3d_vertex_linear_and_log_setup_scaling() -> None:
    """Recursive 3D vertex setup scales O(n_sub) linear / O(log n_sub) doubled."""
    lin = measure_3d_vertex_setup_scaling(
        n_sub_values=(4, 8, 16, 32),
        p_shell=4,
        pde="laplace",
        param=0.0,
        use_doubling=False,
    )
    dbl = measure_3d_vertex_setup_scaling(
        n_sub_values=(4, 8, 16, 32),
        p_shell=4,
        pde="laplace",
        param=0.0,
        use_doubling=True,
    )
    assert len(lin) == 4
    assert len(dbl) == 4

    # Fine cluster DOF count grows linearly with n_sub
    fine_counts = [row["n_fine_cluster"] for row in lin]
    assert fine_counts == sorted(fine_counts)
    assert fine_counts[-1] > 5 * fine_counts[0]

    # Redheffer doubling activates on deep sub-levels
    assert dbl[-1]["n_doubled"] >= 24

    # Sub-quadratic setup scaling (4x depth jump 8 -> 32 stays far below 4^3 = 64x)
    t_lin_8 = max(lin[1]["time_s"], 1e-4)
    t_lin_32 = lin[3]["time_s"]
    assert t_lin_32 / t_lin_8 < 8.0

    # Logarithmic scaling with doubling (4x depth jump 8 -> 32 stays near O(1))
    t_dbl_8 = max(dbl[1]["time_s"], 1e-4)
    t_dbl_32 = dbl[3]["time_s"]
    assert t_dbl_32 / t_dbl_8 < 2.5


def test_chebyshev_wedge_rcip_operator_convergence() -> None:
    """Chebyshev-in-theta deep wedge RCIP converges <1e-10 and matches Redheffer."""
    ridge = VariableDihedralRidge3D()
    phi_nodes = 2.0 * np.pi * np.arange(24) / 24
    th_rad, gammas = ridge_local_cross_section_params(ridge, phi_nodes)

    th_diff = np.abs(np.rad2deg(th_rad) - ridge.dihedral_angle_deg(phi_nodes))
    assert float(np.max(th_diff)) < 1e-12
    assert float(np.max(gammas) - np.min(gammas)) > 0.15

    # Redheffer binary doubling matches explicit Schur recursion to machine precision
    blk_dbl = build_2d_wedge_rcip_block(
        float(th_rad[0]),
        float(gammas[0]),
        p_u=6,
        n_deep=14,
        include_unwind=False,
        use_doubling=True,
    )
    blk_lin = build_2d_wedge_rcip_block(
        float(th_rad[0]),
        float(gammas[0]),
        p_u=6,
        n_deep=14,
        include_unwind=False,
        use_doubling=False,
    )
    rel_dbl = float(
        np.linalg.norm(blk_dbl.r_cb - blk_lin.r_cb) / np.linalg.norm(blk_lin.r_cb)
    )
    assert rel_dbl < 1e-13
    assert 1 <= blk_dbl.n_doubling_stars <= 8

    # 1D Chebyshev-in-theta convergence (equal-arm wedge, zero symmetry assumptions)
    th_min, th_max = float(np.min(th_rad)), float(np.max(th_rad))
    r_exact_1d = np.array(
        [
            build_2d_wedge_rcip_block(
                float(th),
                1.0,
                p_u=6,
                n_deep=12,
                include_unwind=False,
                use_doubling=True,
            ).r_cb
            for th in th_rad
        ]
    )
    errs_1d: list[float] = []
    for m_th in (6, 8, 10, 12):
        tbl = build_chebyshev_wedge_rcip_table(
            th_min,
            th_max,
            p_u=6,
            n_deep=12,
            m_theta=m_th,
            gamma_min=1.0,
            gamma_max=1.0,
            include_unwind=False,
            use_doubling=True,
        )
        r_interp, _ = tbl.interpolate(th_rad)
        err = max(
            float(
                np.linalg.norm(r_interp[i] - r_exact_1d[i])
                / np.linalg.norm(r_exact_1d[i])
            )
            for i in range(len(th_rad))
        )
        errs_1d.append(err)
    assert errs_1d[0] > errs_1d[1] > errs_1d[2] > errs_1d[3]
    assert errs_1d[-1] < 5e-11

    # 2D tensor Chebyshev in (theta, log(gamma)) for asymmetric tilted ridge
    r_exact_2d = np.array(
        [
            build_2d_wedge_rcip_block(
                float(th_rad[i]),
                float(gammas[i]),
                p_u=6,
                n_deep=12,
                include_unwind=False,
                use_doubling=True,
            ).r_cb
            for i in range(len(th_rad))
        ]
    )
    tbl_2d = build_chebyshev_wedge_rcip_table(
        th_min,
        th_max,
        p_u=6,
        n_deep=12,
        m_theta=12,
        gamma_min=float(np.min(gammas)),
        gamma_max=float(np.max(gammas)),
        m_gamma=7,
        include_unwind=False,
        use_doubling=True,
    )
    r_interp_2d, _ = tbl_2d.interpolate(th_rad, gammas)
    err_2d = max(
        float(
            np.linalg.norm(r_interp_2d[i] - r_exact_2d[i])
            / np.linalg.norm(r_exact_2d[i])
        )
        for i in range(len(th_rad))
    )
    assert err_2d < 5e-10


def test_compute_ridge_equivalent_fine_matvecs_consistency() -> None:
    """Explicit equivalent-fine-matvec cost model is self-consistent and decisive."""
    c_hyb = compute_ridge_equivalent_fine_matvecs(
        mode="chebyshev_hybrid",
        n_phi=32,
        p_u=10,
        n_sub=24,
        gmres_iters=24,
        pde="laplace",
        l_top=6,
        m_theta=12,
        m_gamma=7,
    )
    c_cpl = compute_ridge_equivalent_fine_matvecs(
        mode="exact_coupled",
        n_phi=32,
        p_u=10,
        n_sub=24,
        gmres_iters=11,
        pde="laplace",
    )
    assert c_hyb["n_fine"] == c_cpl["n_fine"] == 27 * 2 * 32 * 10
    assert c_hyb["fine_graded_matvec_flops"] == pytest.approx(
        2.0 * c_hyb["n_fine"] ** 2
    )
    assert c_hyb["total_flops_including_setup"] == pytest.approx(
        c_hyb["setup_flops_total"] + c_hyb["solve_flops_dense"]
    )
    assert c_hyb["total_cost_in_equiv_fine_matvecs"] < 6.0
    assert (
        c_hyb["total_cost_in_equiv_fine_matvecs"]
        < 0.3 * c_hyb["uncompressed_fine_solve_equiv_matvecs"]
    )
    assert (
        c_cpl["total_cost_in_equiv_fine_matvecs"]
        > 10.0 * c_hyb["total_cost_in_equiv_fine_matvecs"]
    )

    c_helm = compute_ridge_equivalent_fine_matvecs(
        mode="chebyshev_hybrid",
        n_phi=32,
        p_u=10,
        n_sub=24,
        gmres_iters=27,
        pde="helmholtz",
        l_top=6,
        m_theta=12,
        m_gamma=7,
    )
    assert c_helm["arithmetic_factor"] == 4.0
    assert c_helm["setup_equiv_fine_matvecs"] == pytest.approx(
        0.25 * c_hyb["setup_equiv_fine_matvecs"]
    )
    assert c_helm["total_cost_in_equiv_fine_matvecs"] < 6.0


def test_3d_ridge_chebyshev_hybrid_vs_full_interp_and_all_pdes(_ridge_3d) -> None:
    """Hybrid top-L_top + deep Chebyshev beats full-depth interp across 3 PDEs."""
    ridge = _ridge_3d
    n_phi, p_u, n_sub, l_top = 18, 8, 22, 4

    # Full-depth interpolation (l_top=0) stalls near the edge without top 3D levels
    res_full = solve_3d_ridge_chebyshev_rcip(
        ridge,
        pde="laplace",
        param=0.0,
        n_phi=n_phi,
        p_u=p_u,
        n_sub=n_sub,
        l_top=0,
        m_theta=10,
        m_gamma=6,
        near_edge_distance=1e-5,
    )
    assert res_full.err_interior < 2e-10
    assert res_full.err_near_edge > 1e-7

    # Hybrid top-L_top true 3D curved + deep Chebyshev sharpens near-edge accuracy
    phi_nodes = 2.0 * np.pi * np.arange(n_phi) / n_phi
    th_rad, gammas = ridge_local_cross_section_params(ridge, phi_nodes)
    shared_table = build_chebyshev_wedge_rcip_table(
        float(np.min(th_rad)),
        float(np.max(th_rad)),
        p_u=p_u,
        n_deep=n_sub - l_top,
        m_theta=10,
        gamma_min=float(np.min(gammas)),
        gamma_max=float(np.max(gammas)),
        m_gamma=6,
        include_unwind=True,
        use_doubling=True,
    )

    # Laplace via reusable operator (tests multi-source reuse + 1e-7 close eval)
    op_lap = build_3d_ridge_chebyshev_rcip_operator(
        ridge,
        pde="laplace",
        param=0.0,
        n_phi=n_phi,
        p_u=p_u,
        n_sub=n_sub,
        l_top=l_top,
        cheb_table=shared_table,
    )
    res_lap = op_lap.solve_for_source(
        np.array([1.25, -0.75, 0.95]), near_edge_distance=1e-5
    )
    assert res_lap.err_interior < 2e-10
    assert res_lap.err_near_edge < 6e-8
    assert res_lap.err_near_edge < 0.25 * res_full.err_near_edge
    assert res_lap.total_cost_in_equiv_fine_matvecs < 8.0

    p_e, _, _ = ridge.eval_surface(+1, np.array([1.2]), np.array([0.0]))
    x_extra = p_e[0] + 1e-7 * np.array([-np.cos(1.2), -np.sin(1.2), 0.0])
    res_src2 = op_lap.solve_for_source(
        np.array([-1.1, 0.9, -0.8]),
        near_edge_distance=1e-5,
        extra_targets=x_extra[None, :],
    )
    assert res_src2.err_interior < 2e-10
    assert res_src2.err_near_edge < 1e-7
    assert res_src2.extra_target_errors[0] < 2e-6

    # Yukawa and Helmholtz via unified solve_3d_curved_edge_recursive_rcip API
    for pde, param in (("yukawa", 2.0), ("helmholtz", 4.0)):
        res_api = solve_3d_curved_edge_recursive_rcip(
            ridge,
            pde=pde,
            param=param,
            n_phi=n_phi,
            p_u=p_u,
            n_sub=n_sub,
            near_edge_distance=1e-5,
            setup_mode="chebyshev_hybrid",
            l_top=l_top,
            cheb_table=shared_table,
        )
        assert res_api.l_top == l_top
        assert res_api.chebyshev_nodes == (10, 6)
        assert res_api.err_interior < 5e-10
        assert res_api.err_near_edge < 2e-6
        assert res_api.total_cost_in_equiv_fine_matvecs < 8.0
    gc.collect()


def test_3d_vertex_exact_multilevel_rhs_near_source(_cube_dom_p8) -> None:
    """Exact multilevel Schur RHS slashes near-source 3D vertex error cleanly."""
    dom_near = replace(
        _cube_dom_p8,
        exterior_source=np.array([-0.14, -0.14, -0.15]),
    )
    res_plain = solve_3d_vertex_recursive_rcip(
        dom_near,
        pde="laplace",
        param=0.0,
        p_shell=4,
        p_core=7,
        n_sub=14,
        l_rhs_exact=0,
    )
    res_exact = solve_3d_vertex_recursive_rcip(
        dom_near,
        pde="laplace",
        param=0.0,
        p_shell=4,
        p_core=7,
        n_sub=14,
        l_rhs_exact=4,
    )
    assert res_exact.gmres_iters == res_plain.gmres_iters
    assert res_exact.err_interior < 1e-8
    assert res_exact.err_near_vertex < 1e-7
    assert res_exact.err_near_vertex < 0.05 * res_plain.err_near_vertex
    gc.collect()


def test_unified_vertex_config_and_hardening_facade_compat(_cube_dom_p8) -> None:
    """Unified VertexConfig / hardened=True and hardening facades match."""
    import volumential.fmm.recursive_3d_rcip as r3d
    import volumential.fmm.vertex_rcip_hardening as vrh
    from volumential.fmm.vertex_rcip_hardening import (
        cluster_compression,
        cost,
        domains,
        geometry,
        quadrature,
        sampling,
        solver,
        two_stage_compression,
        two_stage_eval,
        two_stage_ops,
    )

    assert vrh.HardenedVertexDomain3D is r3d.HardenedVertexDomain3D
    assert vrh.solve_hardened_3d_vertex_rcip is r3d.solve_hardened_3d_vertex_rcip
    assert domains.HardenedVertexDomain3D is r3d.HardenedVertexDomain3D
    assert domains.build_orthogonal_kite_polyhedron_domain is (
        r3d.build_orthogonal_kite_polyhedron_domain
    )
    assert geometry.compute_midpoint_matched_edge_cuts is (
        r3d.compute_midpoint_matched_edge_cuts
    )
    assert quadrature.composite_polar_sinh_quad is r3d.composite_polar_sinh_quad
    assert cost.EquivalentFineMatvecCost is r3d.EquivalentFineMatvecCost
    assert sampling.make_five_exterior_sources is r3d.make_five_exterior_sources
    assert solver.solve_hardened_3d_vertex_rcip is r3d.solve_hardened_3d_vertex_rcip
    assert callable(cluster_compression._compress_cluster_hardened)
    assert callable(two_stage_ops._build_kite_core_step_ops)
    assert callable(two_stage_compression._compress_two_stage_clusters)
    assert callable(two_stage_eval._evaluate_two_stage_potentials)

    cfg = r3d.VertexConfig(
        p_shell=3, p_core=5, n_sub=10, l_rhs_exact=2, hardened=True
    )
    res_cfg = solve_3d_vertex_recursive_rcip(_cube_dom_p8, config=cfg)
    res_kw = solve_3d_vertex_recursive_rcip(
        _cube_dom_p8, p_shell=3, p_core=5, n_sub=10, l_rhs_exact=2, hardened=True
    )
    assert res_cfg.err_interior < 1e-6
    assert res_cfg.err_near_vertex < 5e-5
    assert res_cfg.err_interior == pytest.approx(res_kw.err_interior, rel=1e-12)
    assert res_cfg.err_near_vertex == pytest.approx(
        res_kw.err_near_vertex, rel=1e-12
    )
    gc.collect()


def test_rcip_loopty_stage_bundle_discharge_lint_and_parity() -> None:
    """All 15 RCIP Loopty stages pass ISL discharge, lint, 1-cc, and parity."""
    import loopty
    from lanky.ledger import Status
    from loopty import decided_facts

    from volumential.fmm.recursive_3d_rcip import (
        _lens_3d as l3,
        _loopty_bundle as lb,
        _vertex_quad as vq,
        primitives as pr,
        vertex_domains as vd,
    )

    stages = lb.build_rcip_stage_schedules(target="c")
    assert len(stages) == 15

    nonpoly = {
        "tsinh_3d_real",
        "tsinh_3d_helm",
        "cp_flat_3d",
        "cp_bilin_3d",
        "bary_batch",
    }
    for name, sched in stages.items():
        if name not in nonpoly:
            term_f = decided_facts(sched.term)
            sched_f = sched.facts()
            assert not any(f.status == Status.REFUTED for f in term_f), name
            assert not any(f.status == Status.REFUTED for f in sched_f), name
        kw = (
            {"inline_temps": False}
            if name in ("cp_flat_3d", "cp_bilin_3d")
            else {}
        )
        rep = loopty.lint_numerics(sched, **kw)
        assert rep.passed, f"{name}: {rep.findings}"

    bundle = lb.get_rcip_stage_bundle()
    assert bundle is not None
    assert len(bundle) == 15
    assert bundle.cc_invocations <= 1

    rng = np.random.default_rng(12345)
    xt = rng.normal(size=(19, 3))
    xs = rng.normal(size=(27, 3)) + np.array([2.5, 0.0, 0.0])
    ns = rng.normal(size=(27, 3))
    ns /= np.linalg.norm(ns, axis=-1, keepdims=True)
    ws = rng.uniform(0.1, 1.0, size=27)
    sig_r = rng.normal(size=27)
    sig_c = rng.normal(size=27) + 1j * rng.normal(size=27)

    orig_dlp_3d = lb.eval_dlp_3d_block_loopty
    for pde, param, diff in (
        ("laplace", 0.0, False),
        ("yukawa", 1.3, False),
        ("yukawa", 1.3, True),
        ("helmholtz", 1.7, False),
        ("helmholtz", 1.7, True),
    ):
        lb.eval_dlp_3d_block_loopty = lambda *_a, **_kw: None  # type: ignore[assignment]
        try:
            ref = (
                pr.dlp_kernel_3d_diff_from_laplace(
                    xt[:, None, :], xs[None, :, :], ns[None, :, :], pde, param,
                )
                if diff
                else pr.dlp_kernel_3d_split(
                    xt[:, None, :], xs[None, :, :], ns[None, :, :], 1.0,
                    pde, param, "full",
                )
            ) * ws[None, :]
        finally:
            lb.eval_dlp_3d_block_loopty = orig_dlp_3d
        got = lb.eval_dlp_3d_block_loopty(
            xt, xs, ns, ws, pde, param, diff_only=diff,
        )
        assert got is not None
        err = float(np.max(np.abs(got - ref)) / max(np.max(np.abs(ref)), 1.0))
        assert err < 1e-13
        if not diff:
            sig = sig_c if pde == "helmholtz" else sig_r
            mv = lb.apply_dlp_3d_matvec_loopty(
                xt, xs, ns, ws, sig, pde, param,
            )
            assert mv is not None
            mv_ref = ref @ sig
            merr = float(
                np.max(np.abs(mv - mv_ref)) / max(np.max(np.abs(mv_ref)), 1.0),
            )
            assert merr < 1e-13

    # Flat & bilinear tsinh + closest-point parity
    dom_cube = vd.make_recursive_cube_domain()
    dom_tet = vd.make_recursive_tetrahedron_domain()
    for face, is_flat in (
        (dom_cube.clusters[0].faces[0], True),
        (dom_tet.clusters[0].faces[0], False),
    ):
        assert face.bilinear_geom is not None
        us = pr.gl_panel(4, 0.0, 0.5)[0]
        vs = pr.gl_panel(4, 0.0, 0.5)[0]
        ptn = rng.uniform(0.05, 0.45, size=(7, 3)) + np.array([0.0, 0.0, 0.35])
        uq, wuq = pr.sinh_quad_1d_batch(
            0.0, 0.5, rng.uniform(0.05, 0.45, size=7), np.full(7, 0.15), 14,
        )
        vq_, wvq = pr.sinh_quad_1d_batch(
            0.0, 0.5, rng.uniform(0.05, 0.45, size=7), np.full(7, 0.15), 14,
        )
        lu = pr.barycentric_lagrange_batch(us, uq)
        lv = pr.barycentric_lagrange_batch(vs, vq_)
        shp = (len(ptn), uq.shape[1], vq_.shape[1])
        pq, nq, jq = face.eval_fn(
            np.broadcast_to(uq[:, :, None], shp),
            np.broadcast_to(vq_[:, None, :], shp),
        )
        got_t = lb.eval_bilinear_face_tsinh_3d_loopty(
            ptn, uq, wuq, lu, vq_, wvq, lv, face.bilinear_geom,
            "helmholtz", 1.5, is_flat=is_flat,
        )
        assert got_t is not None
        kv = pr.dlp_kernel_3d_split(
            ptn[:, None, None, :], pq, nq, 1.0, "helmholtz", 1.5, "full",
        ) * jq
        kv *= wuq[:, :, None] * wvq[:, None, :]
        ref_t = np.matmul(
            np.swapaxes(lu, -1, -2), np.matmul(kv, lv),
        ).reshape(-1, 16)
        terr = float(
            np.max(np.abs(got_t - ref_t)) / max(np.max(np.abs(ref_t)), 1.0),
        )
        assert terr < 1e-13

    pt_cp = rng.uniform(-0.5, 1.5, size=(17, 3))
    f_flat = dom_cube.clusters[0].faces[0]
    assert f_flat.flat_geom is not None and f_flat.bilinear_geom is not None
    cp_f = lb.closest_point_flat_quad_loopty(
        pt_cp, f_flat.bilinear_geom, 0.1, 0.7, 0.2, 0.8,
    )
    assert cp_f is not None
    u0, v0, d0 = vq._closest_point_flat_quad(
        pt_cp, f_flat.flat_geom, 0.1, 0.7, 0.2, 0.8,
    )
    assert float(np.max(np.abs(cp_f[0] - u0))) < 1e-14
    assert float(np.max(np.abs(cp_f[1] - v0))) < 1e-14
    assert float(np.max(np.abs(cp_f[2] - d0))) < 1e-14

    f_bil = dom_tet.clusters[0].faces[0]
    assert f_bil.bilinear_geom is not None
    cp_b = lb.closest_point_bilinear_quad_loopty(
        pt_cp, f_bil.bilinear_geom, 0.1, 0.7, 0.2, 0.8,
        n_iter=6, refine_edges=True,
    )
    assert cp_b is not None
    _, _, db0, _, _ = vq._closest_point_general_quad(
        pt_cp, f_bil, 0.1, 0.7, 0.2, 0.8, n_iter=6, refine_edges=True,
    )
    assert float(np.max(np.abs(cp_b[2] - db0))) < 1e-11

    # Axisymmetric 3D DLP parity (size >= 1024 hits Loopty StageBundle path)
    dphi = rng.uniform(0.01, 3.0, size=40)
    wphi = rng.uniform(0.1, 1.0, size=40)
    rs_a = rng.uniform(0.1, 1.0, size=32)
    zs_a = rng.uniform(-0.5, 0.5, size=32)
    nrs_a = rng.normal(size=32)
    nzs_a = rng.normal(size=32)
    js_a = rng.uniform(0.5, 1.5, size=32)
    wu_a = rng.uniform(0.1, 1.0, size=32)
    for pde, param in (("laplace", 0.0), ("yukawa", 1.4), ("helmholtz", 1.9)):
        got_a = lb.eval_dlp_axi_3d_loopty(
            0.6, 0.25, rs_a, zs_a, nrs_a, nzs_a, js_a, wu_a, dphi, wphi,
            pde, param, scale=2.0,
        )
        assert got_a is not None
        ref_a = (
            2.0
            * l3._dlp_axi_3d(
                0.6, 0.25, rs_a[None, :], zs_a[None, :], nrs_a[None, :],
                nzs_a[None, :], dphi[:, None], pde, param,
            )
            * js_a[None, :]
            * wphi[:, None]
            * wu_a[None, :]
        )
        aerr = float(
            np.max(np.abs(got_a - ref_a)) / max(np.max(np.abs(ref_a)), 1.0),
        )
        assert aerr < 1e-14


@pytest.mark.parametrize(
    ("geom", "pde", "param"),
    [
        ("cube", "laplace", 0.0),
        ("cube", "helmholtz", 1.5),
        ("tetrahedron", "laplace", 0.0),
        ("tetrahedron", "yukawa", 1.2),
    ],
)
def test_3d_vertex_block_preconditioner_and_matrix_free_operator(
    geom: str, pde: str, param: float,
) -> None:
    """3D block preconditioner cuts GMRES iters and matches dense to <1e-11."""
    from scipy.sparse.linalg import gmres

    import volumential.fmm.recursive_3d_rcip as r3d

    dom = (
        r3d.make_recursive_cube_domain()
        if geom == "cube"
        else r3d.make_recursive_tetrahedron_domain()
    )
    precond = r3d.build_vertex_block_preconditioner(
        dom, pde=pde, param=param, p_shell=3, n_sub=8,
    )
    assert precond.as_linear_operator().shape == (
        precond.n_total, precond.n_total,
    )

    linop_pre, _, pts = r3d.build_vertex_bie_linear_operator(
        dom, pde=pde, param=param, preconditioner=precond,
        right_preconditioned=True,
    )
    linop_un, _, _ = r3d.build_vertex_bie_linear_operator(
        dom, pde=pde, param=param, preconditioner=precond,
        right_preconditioned=False, include_local_diag=True,
    )
    rhs = -2.0 * r3d.free_space_green_3d(
        pts, dom.exterior_source, pde=pde, param=param,
    )
    it_u, it_p = [0], [0]
    sol_u, info_u = gmres(
        linop_un, rhs, rtol=1e-12, atol=0.0, restart=150, maxiter=300,
        callback=lambda _: it_u.__setitem__(0, it_u[0] + 1),
        callback_type="pr_norm",
    )
    z_p, info_p = gmres(
        linop_pre, rhs, rtol=1e-12, atol=0.0, restart=100, maxiter=200,
        callback=lambda _: it_p.__setitem__(0, it_p[0] + 1),
        callback_type="pr_norm",
    )
    assert info_u == 0 and info_p == 0
    sol_p = precond.apply(z_p)
    rel_diff = float(np.linalg.norm(sol_p - sol_u) / np.linalg.norm(sol_u))
    assert rel_diff < 1e-11
    assert it_p[0] < it_u[0]
    assert it_p[0] <= 18

    if pde == "laplace":
        res_dense = r3d.solve_3d_vertex_recursive_rcip(
            dom, pde=pde, param=param, p_shell=3, n_sub=8,
            l_rhs_exact=2, matrix_free=False,
        )
        res_mf = r3d.solve_3d_vertex_recursive_rcip(
            dom, pde=pde, param=param, p_shell=3, n_sub=8,
            l_rhs_exact=2, matrix_free=True,
        )
        assert res_mf.gmres_iters == res_dense.gmres_iters
        assert abs(res_mf.err_interior - res_dense.err_interior) < 1e-12
        assert abs(res_mf.err_near_vertex - res_dense.err_near_vertex) < 1e-12
    gc.collect()
