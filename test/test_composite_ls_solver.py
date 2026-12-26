# SPDX-License-Identifier: MIT
"""Deterministic test suite for closed-loop composite LS solver & collar collapse.

Covers all three numerical pillars with zero volume mesh grading:

1. Closed-loop 2D 270-degree L-shape variable-coefficient Lippmann-Schwinger
   GMRES solver (``BoxField + SingularField`` with RCIP boundary compression
   and live Almansi iterated-Green lifting) vs. naive unfitted boxcode GMRES.
2. Closed-loop 3D variable-coefficient Laplace and Helmholtz GMRES solvers
   using iterated 3D kernels ``H(r) = -r / (8 pi)`` and
   ``H_k(r) = -i exp(i k r) / (8 pi k)`` plus 3D cube 6-face Green lifting.
3. Variable-curvature 2D and 3D Normal-Collar Scale Collapse with exact
   Weingarten principal-curvature Jacobians (2D ellipse, 2D starfish,
   3D ellipsoid ``1:1.5:2.5``, 3D wavy torus), safety bound checks, and a full
   ``d^(-1/2)`` singular-RHS Poisson BVP on curved domains to ``< 1e-10``.
"""

from __future__ import annotations

import numpy as np
import pytest

from volumential.fmm.composite_ls_solver import (
    ExactLShapeSingularSolution,
    QuadraticCoeff,
    _ball_3d_polar_lift_counts,
    _eval_3d_almansi_green_lift,
    _get_gl,
    _real_spherical_harmonics_basis,
    build_lshape_rcip_boundary,
    compare_lshape_naive_vs_composite,
    evaluate_collar_potential_2d,
    evaluate_collar_potential_2d_on_boundary,
    evaluate_collar_potential_3d,
    helmholtz_3d_iterated_kernel,
    laplace_2d_iterated_kernel,
    laplace_3d_iterated_kernel,
    make_3d_ball_manufactured_problem,
    make_ellipse_2d,
    make_ellipsoid_3d,
    make_starfish_2d,
    make_wavy_torus_3d,
    solve_ball_3d_composite_ls,
    solve_lshape_composite_ls,
    solve_singular_rhs_poisson_bvp_2d,
    verify_cube_3d_almansi_green_lift,
    verify_iterated_kernel_identities,
)


def test_iterated_kernel_identities_2d_3d_laplace_and_helmholtz() -> None:
    """Verify exact PDE identities for 2D/3D Laplace and 3D Helmholtz kernels."""
    res = verify_iterated_kernel_identities(wavenumber=2.0)
    for m in (1, 2, 3):
        assert res["laplace_2d"][f"order_{m}"] < 1e-7
        assert res["laplace_3d"][f"order_{m}"] < 1e-8
        assert res["helmholtz_3d"][f"order_{m}"] < 1e-8

    # Check explicit closed-form leading formulas
    r = np.array([0.5, 1.25])
    np.testing.assert_allclose(
        laplace_3d_iterated_kernel(r, order=1), -r / (8.0 * np.pi), rtol=1e-15
    )
    k = 2.5
    np.testing.assert_allclose(
        helmholtz_3d_iterated_kernel(r, k, order=1),
        -1j * np.exp(1j * k * r) / (8.0 * np.pi * k),
        rtol=1e-15,
    )
    np.testing.assert_allclose(
        laplace_2d_iterated_kernel(r, order=1),
        -(r * r / (8.0 * np.pi)) * (np.log(r) - 1.0),
        rtol=1e-15,
    )


def test_lshape_closed_gmres_vs_naive_zero_volume_grading() -> None:
    """Verify 2D L-shape closed GMRES beats naive O(h^(5/3)) and hits < 1e-10."""
    coeff = QuadraticCoeff(c0=1.5, c1=(0.4, -0.3), c2=0.6)
    comp = compare_lshape_naive_vs_composite(
        coeff, n_per_unit_list=(2, 4), box_order=8
    )

    assert comp["zero_volume_grading"] is True
    # Naive density stalls right at theoretical O(h^(5/3)) = 1.667
    assert 1.55 < comp["naive_empirical_density_rate"] < 1.80

    # Composite closed-loop GMRES achieves < 1e-10 with constant GMRES iters
    lifted_n2 = comp["composite_lifted"][0]
    lifted_n4 = comp["composite_lifted"][1]
    naive_n4 = comp["naive_lift0"][1]

    assert lifted_n4["rel_err_interior"] < 1e-10
    assert lifted_n4["max_err_interior"] < 1e-10
    assert lifted_n4["gmres_residual"] < 1e-11
    assert lifted_n2["gmres_iters"] == lifted_n4["gmres_iters"]
    assert lifted_n4["gmres_iters"] <= 20
    assert comp["error_reduction_factor"] > 100.0
    assert comp["density_error_reduction_factor"] > 100.0
    assert len(comp["per_level_summary"]) == 2
    for row in comp["per_level_summary"]:
        assert row["pot_error_reduction"] > 50.0
        assert row["density_error_reduction"] > 50.0
    assert naive_n4["rel_err_interior"] > 1e-9


def test_lshape_composite_ls_zero_singularity_and_input_validation() -> None:
    """Verify smooth-solution consistency and invalid lift_depth rejection."""
    coeff = QuadraticCoeff(c0=1.0, c1=(0.2, -0.1), c2=0.3)
    exact = ExactLShapeSingularSolution(coeff, sing_amp=0.0, cascade_depth=2)
    bdy = build_lshape_rcip_boundary(n_gl=16, n_sub_reentrant=28, n_sub_convex=16)

    res = solve_lshape_composite_ls(
        coeff,
        exact.eval_rhs,
        exact.eval_u,
        n_per_unit=2,
        box_order=10,
        lift_depth=1,
        exact_fn=exact.eval_u,
        bdy=bdy,
    )
    assert res.zero_volume_grading is True
    assert res.rel_err_interior < 1e-10
    assert res.gmres_residual < 1e-11

    with pytest.raises(ValueError, match="lift_depth"):
        solve_lshape_composite_ls(
            coeff, exact.eval_rhs, exact.eval_u, lift_depth=3, bdy=bdy
        )


def test_3d_closed_gmres_laplace_and_helmholtz_and_cube_lifting() -> None:
    """Verify 3D Ball Laplace & Helmholtz GMRES and 3D Cube lift hit < 1e-10."""
    coeff = QuadraticCoeff(c0=1.2, c1=(0.3, -0.25, 0.2), c2=0.45)

    # 3D Ball variable-coefficient Laplace via H(r) = -r / (8 pi)
    ex_l, rhs_l, bc_l = make_3d_ball_manufactured_problem(coeff, wavenumber=0.0)
    res_l = solve_ball_3d_composite_ls(
        coeff,
        rhs_l,
        bc_l,
        wavenumber=0.0,
        n_radial=10,
        l_max=8,
        n_theta_bdy=22,
        lift_enabled=True,
        exact_fn=ex_l,
    )
    assert res_l.pde == "laplace_3d"
    assert res_l.rel_err_interior < 1e-10
    assert res_l.max_err_interior < 1e-10
    assert res_l.gmres_residual < 1e-11
    assert res_l.gmres_iters <= 25

    # 3D Ball variable-coefficient Helmholtz k = 2 via H_k(r) = -i e^{ikr}/(8 pi k)
    ex_h, rhs_h, bc_h = make_3d_ball_manufactured_problem(coeff, wavenumber=2.0)
    res_h = solve_ball_3d_composite_ls(
        coeff,
        rhs_h,
        bc_h,
        wavenumber=2.0,
        n_radial=10,
        l_max=8,
        n_theta_bdy=22,
        lift_enabled=True,
        exact_fn=ex_h,
    )
    assert res_h.pde == "helmholtz_3d"
    assert res_h.rel_err_interior < 1e-10
    assert res_h.max_err_interior < 1e-10
    assert res_h.gmres_residual < 1e-11
    assert res_h.gmres_iters <= 30

    # Higher-order l_bdy=12 and l_bdy=20 regression check for scaled polar
    # gamma quadrature against a 160-node reference at |x| = 0.9 and |x| = 1.0
    for l_hi in (12, 20):
        n_gamma_near, n_gamma_bdy, n_alpha_hi = _ball_3d_polar_lift_counts(l_hi)

        def _eval_polar_lift_single(
            xt: np.ndarray,
            n_g: int,
            *,
            l_deg: int = l_hi,
            n_a: int = n_alpha_hi,
        ) -> np.ndarray:
            xi_u, wi_u = _get_gl(n_g)
            u_q = 0.5 * (xi_u + 1.0)
            t_q = u_q * u_q
            w_t = 2.0 * u_q * (0.5 * wi_u)
            cos_g = 1.0 - 2.0 * (t_q * t_q)
            sin_g = 2.0 * t_q * np.sqrt(np.maximum(1.0 - t_q * t_q, 0.0))
            alpha = np.linspace(0.0, 2.0 * np.pi, n_a, endpoint=False)
            w_pol = np.outer(
                4.0 * t_q * w_t, np.full(n_a, 2.0 * np.pi / n_a)
            ).ravel()
            cg_g, al_g = np.meshgrid(cos_g, alpha, indexing="ij")
            sg_g, _ = np.meshgrid(sin_g, alpha, indexing="ij")
            e3 = xt / float(np.linalg.norm(xt))
            ref_v = np.array([1.0, 0.0, 0.0])
            e1 = np.cross(e3, ref_v)
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(e3, e1)
            y_pts = (
                cg_g.ravel()[:, None] * e3[None, :]
                + (sg_g.ravel() * np.cos(al_g.ravel()))[:, None] * e1[None, :]
                + (sg_g.ravel() * np.sin(al_g.ravel()))[:, None] * e2[None, :]
            )
            th_y = np.arccos(np.clip(y_pts[:, 2], -1.0, 1.0))
            ph_y = np.mod(np.arctan2(y_pts[:, 1], y_pts[:, 0]), 2.0 * np.pi)
            y_b, ell_b = _real_spherical_harmonics_basis(th_y, ph_y, l_deg)
            return _eval_3d_almansi_green_lift(
                xt[None, :],
                y_pts,
                y_pts,
                w_pol,
                y_b,
                y_b * ell_b[None, :],
                coeff,
                wavenumber=0.0,
            )[0]

        base_dir = np.array([0.5, -0.4, 0.77])
        base_dir /= np.linalg.norm(base_dir)
        for r_val, n_g in ((0.9, n_gamma_near), (1.0, n_gamma_bdy)):
            xt_r = r_val * base_dir
            got = _eval_polar_lift_single(xt_r, n_g)
            ref = _eval_polar_lift_single(xt_r, 160)
            assert float(np.linalg.norm(got - ref) / np.linalg.norm(ref)) < 1e-10

    # 3D Cube 6-face Almansi Green lifting with zero volume boxes
    cube_res = verify_cube_3d_almansi_green_lift(
        coeff, n_face_gl=20, box_order_ref=12
    )
    assert cube_res["n_volume_boxes"] == 0
    assert cube_res["rel_err_vs_3d_box_ref"] < 1e-10


def test_variable_curvature_collar_collapse_2d_and_3d_and_safety_checks() -> None:
    """Verify exact Weingarten collar collapse on 2D/3D shapes & safety guards."""
    # 2D Ellipse & Starfish safety check + interior/boundary collar convergence
    ell2 = make_ellipse_2d(1.5, 0.8)
    star2 = make_starfish_2d(0.2, 3)

    with pytest.raises(ValueError, match="safety bound"):
        ell2.check_collar_thickness(0.5 / ell2.max_abs_curvature + 0.01)
    with pytest.raises(ValueError, match="safety bound"):
        star2.check_collar_thickness(0.5 / star2.max_abs_curvature + 0.01)

    def g2(t: np.ndarray) -> np.ndarray:
        return 1.0 + 0.35 * np.cos(2.0 * t) - 0.25 * np.sin(t)

    tx = np.array([0.1, -0.15])
    ty = np.array([-0.12, 0.18])
    v16_s = evaluate_collar_potential_2d(
        star2, tx, ty, g2, delta=0.12, alpha=-0.5, n_normal=16, n_surface=160
    )
    v32_s = evaluate_collar_potential_2d(
        star2, tx, ty, g2, delta=0.12, alpha=-0.5, n_normal=32, n_surface=256
    )
    assert np.linalg.norm(v16_s - v32_s) / np.linalg.norm(v32_s) < 1e-12

    tb = np.array([0.4, 2.1])
    vb16 = evaluate_collar_potential_2d_on_boundary(
        star2, tb, g2, delta=0.12, alpha=-0.5, n_normal=16
    )
    vb28 = evaluate_collar_potential_2d_on_boundary(
        star2,
        tb,
        g2,
        delta=0.12,
        alpha=-0.5,
        n_normal=28,
        n_near=40,
        n_far_panels=12,
        n_far_gl=20,
    )
    assert np.linalg.norm(vb16 - vb28) / np.linalg.norm(vb28) < 1e-12

    # 3D Ellipsoid 1:1.5:2.5 (exact Weingarten principal curvatures)
    ell3 = make_ellipsoid_3d((1.0, 1.5, 2.5), n_theta=28, n_phi=56)
    with pytest.raises(ValueError, match="safety bound"):
        ell3.check_collar_thickness(0.5 / ell3.max_abs_curvature + 0.05)

    # Verify exact Weingarten curvatures via Gauss-Bonnet:
    # int_S K dS = 4 pi for any genus-0 closed surface!
    gb_ell = float(np.sum(ell3.area_weights * ell3.kappa1 * ell3.kappa2))
    assert abs(gb_ell - 4.0 * np.pi) / (4.0 * np.pi) < 1e-11

    g_ell3 = 1.0 + 0.3 * ell3.points[:, 0] - 0.2 * (ell3.points[:, 2] ** 2)
    t_ell3 = np.array([[0.15, -0.20, 0.30], [-0.25, 0.35, -0.40]])
    v_e16 = evaluate_collar_potential_3d(
        ell3, t_ell3, g_ell3, delta=0.12, alpha=-0.5, n_normal=16
    )
    v_e32 = evaluate_collar_potential_3d(
        ell3, t_ell3, g_ell3, delta=0.12, alpha=-0.5, n_normal=32
    )
    assert np.linalg.norm(v_e16 - v_e32) / np.linalg.norm(v_e32) < 1e-12

    # 3D Wavy Torus (genus-1 surface: Gauss-Bonnet int_S K dS == 0!)
    tor3 = make_wavy_torus_3d(2.0, 0.65, 0.08, n_theta=40, n_phi=80)
    with pytest.raises(ValueError, match="safety bound"):
        tor3.check_collar_thickness(0.5 / tor3.max_abs_curvature + 0.05)

    k_gauss_tor = tor3.kappa1 * tor3.kappa2
    assert float(np.min(k_gauss_tor)) < -0.5
    assert float(np.max(k_gauss_tor)) > 0.5
    gb_tor = float(np.sum(tor3.area_weights * k_gauss_tor))
    assert abs(gb_tor) < 1e-11

    g_tor3 = 1.0 + 0.25 * np.cos(tor3.points[:, 0]) + 0.2 * tor3.points[:, 2]
    t_tor3 = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.05], [-1.95, 0.2, -0.05]])
    v_t16 = evaluate_collar_potential_3d(
        tor3, t_tor3, g_tor3, delta=0.10, alpha=-0.5, n_normal=16
    )
    v_t32 = evaluate_collar_potential_3d(
        tor3, t_tor3, g_tor3, delta=0.10, alpha=-0.5, n_normal=32
    )
    assert np.linalg.norm(v_t16 - v_t32) / np.linalg.norm(v_t32) < 1e-12


@pytest.mark.parametrize(
    "curve",
    [make_ellipse_2d(1.5, 0.8), make_starfish_2d(0.2, 3)],
    ids=["ellipse_2d", "starfish_2d"],
)
def test_singular_rhs_d_minus_half_poisson_bvp_curved_domains(curve) -> None:
    """Solve full d^(-1/2) singular-RHS Poisson BVP on curved domains to < 1e-10."""
    res = solve_singular_rhs_poisson_bvp_2d(
        curve,
        delta=0.12,
        alpha=-0.5,
        n_normal=16,
        n_bdy=160,
        box_n=4,
        box_order=10,
    )
    assert res.zero_volume_grading is True
    assert res.n_normal_nodes == 16
    assert res.bdy_residual_max < 1e-13
    assert res.rel_err_interior < 1e-10
    assert res.max_err_interior < 1e-10
