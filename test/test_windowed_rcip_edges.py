# SPDX-License-Identifier: MIT
"""Deterministic test suite for strictly local windowed-RCIP and block Schur
compression across 2D corners, 3D curved edges, and 3D vertices.
"""

from __future__ import annotations

import numpy as np
import pytest

from volumential.fmm.windowed_rcip_edges import (
    SphericalLens3D,
    VariableDihedralRidge3D,
    dlp_kernel_3d_split,
    make_2d_curved_corner,
    make_2d_lshape,
    make_2d_sharp_wedge,
    make_3d_ball_octant_domain,
    make_3d_cube_domain,
    make_3d_fichera_domain,
    solve_2d_corner_full_fine,
    solve_2d_corner_rcip,
    solve_3d_curved_edge_rcip,
    solve_3d_vertex_windowed_rcip,
    step_prolongation_1d,
)


def test_prolongation_weighted_adjoint_identity() -> None:
    """Verify ``P_W @ P == I`` to machine precision for 1D Gauss-Legendre panels."""
    for order in (6, 10, 16):
        prolong, restrict = step_prolongation_1d(order)
        err = float(np.max(np.abs(restrict @ prolong - np.eye(order))))
        assert err < 5e-14


@pytest.mark.parametrize(
    ("pde", "param"),
    [
        ("laplace", 0.0),
        ("yukawa", 2.0),
        ("helmholtz", 4.0),
    ],
)
def test_windowed_kernel_splitting_exactness(pde: str, param: float) -> None:
    """Verify exact ``G_short + G_long == G_full``, decay, and smooth r=0 limit."""
    rho = 0.5
    rng = np.random.default_rng(123)
    xt = rng.uniform(-1.0, 1.0, size=(12, 3))
    xs = rng.uniform(-1.0, 1.0, size=(12, 3)) + np.array([0.4, 0.3, 0.2])
    ns = rng.normal(size=(12, 3))
    ns /= np.linalg.norm(ns, axis=-1, keepdims=True)

    full = dlp_kernel_3d_split(xt, xs, ns, rho, pde, param, "full")
    short = dlp_kernel_3d_split(xt, xs, ns, rho, pde, param, "short")
    long_part = dlp_kernel_3d_split(xt, xs, ns, rho, pde, param, "long")
    rel_err = float(np.linalg.norm(short + long_part - full) / np.linalg.norm(full))
    assert rel_err < 1e-14

    # Gaussian localization of G_short at r = 6 * rho
    xt_far = np.array([[0.0, 0.0, 6.0 * rho]])
    xs_0 = np.array([[0.0, 0.0, 0.0]])
    ns_z = np.array([[0.0, 0.0, 1.0]])
    short_far = dlp_kernel_3d_split(xt_far, xs_0, ns_z, rho, pde, param, "short")[0]
    assert abs(short_far) < 1e-14

    # Smooth C^infty limit of G_long as r -> 0 (G_long(r) / dot -> finite constant)
    r_a = 1e-3
    r_b = 1e-5
    val_a = (
        dlp_kernel_3d_split(
            np.array([[0.0, 0.0, r_a]]), xs_0, ns_z, rho, pde, param, "long"
        )[0]
        / r_a
    )
    val_b = (
        dlp_kernel_3d_split(
            np.array([[0.0, 0.0, r_b]]), xs_0, ns_z, rho, pde, param, "long"
        )[0]
        / r_b
    )
    assert np.isfinite(val_a) and np.isfinite(val_b)
    assert abs(val_a - val_b) / max(abs(val_b), 1.0) < 1e-3

    # Continuity across the small-r branch switch (no step discontinuity)
    r_sw = (2e-2 if pde != "yukawa" else 5e-2) * min(rho, 1.0 / max(param, 1e-12))
    v_lo = (
        dlp_kernel_3d_split(
            np.array([[0.0, 0.0, r_sw * 0.999]]), xs_0, ns_z, rho, pde, param, "long"
        )[0]
        / (r_sw * 0.999)
    )
    v_hi = (
        dlp_kernel_3d_split(
            np.array([[0.0, 0.0, r_sw * 1.001]]), xs_0, ns_z, rho, pde, param, "long"
        )[0]
        / (r_sw * 1.001)
    )
    assert abs(v_hi - v_lo) / max(abs(v_lo), 1.0) < 1e-4


@pytest.mark.parametrize(
    ("curve_factory", "order"),
    [
        (make_2d_lshape, 16),
        (lambda: make_2d_sharp_wedge(20.0), 24),
    ],
)
def test_2d_rcip_algebraic_equivalence_and_constant_iterations(
    curve_factory,
    order: int,
) -> None:
    """Verify <1e-12 equivalence vs full graded solve and constant GMRES iters."""
    curve = curve_factory()
    n_sub = 10
    res_rcip = solve_2d_corner_rcip(curve, pde="laplace", order=order, n_sub=n_sub)
    sig_fine_ref, _, _ = solve_2d_corner_full_fine(
        curve, pde="laplace", order=order, n_sub=n_sub
    )

    rel_sig_err = float(
        np.linalg.norm(res_rcip.sigma_fine - sig_fine_ref)
        / np.linalg.norm(sig_fine_ref)
    )
    assert rel_sig_err < 1e-12
    assert res_rcip.compression_ratio >= 5.0

    # GMRES iteration count must stay constant across refinement depths n_sub
    iters_by_depth = [
        solve_2d_corner_rcip(curve, pde="laplace", order=order, n_sub=ns).gmres_iters
        for ns in (4, 10, 20, 30)
    ]
    assert max(iters_by_depth) - min(iters_by_depth) <= 1


@pytest.mark.parametrize(
    ("pde", "param"),
    [
        ("laplace", 0.0),
        ("yukawa", 2.0),
        ("helmholtz", 4.0),
    ],
)
def test_2d_curved_corner_all_pdes(pde: str, param: float) -> None:
    """Verify buffered-shell RCIP on a curved 2D corner across all 3 PDEs."""
    curve = make_2d_curved_corner()
    res = solve_2d_corner_rcip(curve, pde=pde, param=param, order=16, n_sub=20)
    assert res.compression_ratio >= 10.0
    assert res.gmres_iters <= 15
    assert res.err_interior < 1e-11
    assert res.err_near_corner < 1e-8


@pytest.mark.parametrize(
    ("pde", "param"),
    [
        ("laplace", 0.0),
        ("yukawa", 2.0),
        ("helmholtz", 4.0),
    ],
)
def test_3d_curved_edge_lens_all_pdes(pde: str, param: float) -> None:
    """Verify 3D 60-degree curved lens RCIP hits <1e-9 accuracy & >=10x FLOP drop."""
    lens = SphericalLens3D(radius=0.5, half_angle_deg=30.0)
    res = solve_3d_curved_edge_rcip(
        lens,
        pde=pde,
        param=param,
        n_phi=28,
        p_u=10,
        n_sub=14,
        near_edge_distance=1e-5,
    )
    assert res.compression_ratio >= 3.5
    assert res.flops_reduction >= 10.0
    assert res.gmres_iters <= 15
    assert res.err_interior < 1e-9
    assert res.err_near_edge < 1e-8


@pytest.mark.parametrize(
    ("pde", "param"),
    [
        ("laplace", 0.0),
        ("yukawa", 2.0),
    ],
)
def test_3d_variable_dihedral_curved_ridge(pde: str, param: float) -> None:
    """Verify non-planar 3D variable-dihedral ridge with zero exponent input."""
    ridge = VariableDihedralRidge3D(
        radius=0.5, saddle_amp=0.10, slope_mean=0.70, slope_var=0.22
    )
    angles = ridge.dihedral_angle_deg(np.linspace(0.0, 2.0 * np.pi, 32))
    assert float(np.max(angles) - np.min(angles)) > 30.0

    res = solve_3d_curved_edge_rcip(
        ridge,
        pde=pde,
        param=param,
        n_phi=18,
        p_u=8,
        n_sub=10,
        near_edge_distance=1e-3,
    )
    assert res.compression_ratio >= 3.0
    assert res.flops_reduction >= 9.0
    assert res.gmres_iters <= 16
    assert res.err_interior < 1e-9
    assert res.err_near_edge < 1e-5


@pytest.mark.parametrize(
    ("domain_factory", "pde", "param", "tol"),
    [
        (
            lambda: make_3d_cube_domain(p_coarse=10, p_fine=5),
            "laplace",
            0.0,
            5e-9,
        ),
        (
            lambda: make_3d_cube_domain(p_coarse=10, p_fine=6),
            "helmholtz",
            4.0,
            5e-9,
        ),
        (
            lambda: make_3d_fichera_domain(
                p_coarse_small=7,
                p_coarse_large=9,
                p_fine_small=4,
                p_fine_large=5,
            ),
            "laplace",
            0.0,
            5e-7,
        ),
        (
            lambda: make_3d_fichera_domain(
                p_coarse_small=7,
                p_coarse_large=9,
                p_fine_small=4,
                p_fine_large=5,
            ),
            "helmholtz",
            4.0,
            2e-6,
        ),
        (
            lambda: make_3d_ball_octant_domain(p_coarse=8, p_fine=5),
            "laplace",
            0.0,
            5e-9,
        ),
        (
            lambda: make_3d_ball_octant_domain(p_coarse=10, p_fine=5),
            "helmholtz",
            4.0,
            2e-8,
        ),
    ],
)
def test_3d_vertex_windowed_rcip(
    domain_factory,
    pde: str,
    param: float,
    tol: float,
) -> None:
    """Verify 3D vertex windowed-RCIP on cube, Fichera corner, and ball octant."""
    dom = domain_factory()
    res = solve_3d_vertex_windowed_rcip(dom, pde=pde, param=param)
    assert res.compression_ratio >= 3.0
    assert res.flops_reduction >= 9.0
    assert res.gmres_iters <= 20
    assert res.err_interior < tol
