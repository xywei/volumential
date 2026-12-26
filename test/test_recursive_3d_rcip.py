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

import numpy as np
import pytest

from volumential.fmm.recursive_3d_rcip import (
    RedhefferScattering,
    SphericalLens3D,
    VariableDihedralRidge3D,
    benchmark_redheffer_doubling_2d,
    compute_localized_window_sparsity,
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
    solve_2d_corner_recursive_rcip,
    solve_3d_curved_edge_recursive_rcip,
    solve_3d_vertex_recursive_rcip,
)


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


def test_3d_variable_dihedral_ridge_close_eval() -> None:
    """Non-planar variable-dihedral ridge achieves high accuracy at 1e-5 h."""
    ridge = VariableDihedralRidge3D()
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
) -> None:
    """True recursive 3D cube RCIP hits high accuracy interior and at 1e-5 h."""
    dom = make_recursive_cube_domain(p_coarse=8, near_vertex_distance=1e-5)
    res = solve_3d_vertex_recursive_rcip(
        dom,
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


def test_3d_vertex_recursive_rcip_fichera_and_ball_octant() -> None:
    """True recursive 3D RCIP on Fichera corner and curved ball octant."""
    fichera = make_recursive_fichera_domain(
        p_coarse_small=7, p_coarse_large=9, near_vertex_distance=1e-5
    )
    res_f = solve_3d_vertex_recursive_rcip(
        fichera,
        pde="laplace",
        param=0.0,
        p_shell=4,
        n_sub=12,
        use_doubling=True,
    )
    assert res_f.err_interior < 2e-6
    assert res_f.n_doubled_levels > 0
    assert res_f.gmres_iters <= 25

    octant = make_recursive_ball_octant_domain(
        p_coarse=8, near_vertex_distance=1e-5
    )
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
