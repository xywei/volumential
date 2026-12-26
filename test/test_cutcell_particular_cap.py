# SPDX-License-Identifier: MIT
"""Tests for 3D cut-cell volume potentials via particular-solution Green caps."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from scipy.special import erfc

from volumential.fmm.cutcell_particular_cap import (
    SmoothDomain3D,
    _classify_grid_boxes,
    _cut_cell_volume_quadrature,
    _eval_green_and_normal_deriv,
    _eval_monomial_3d,
    _evaluate_ball_bie_homogeneous,
    build_cutcell_boundary_quadrature,
    cut_cell_volume_potential_dual_switch,
    estimate_cutcell_work_overhead,
    exterior_cap_green_correction,
    fit_naive_sliver_extension,
    fit_regularized_cell_extension,
    make_ball_domain,
    make_halfspace_domain,
    make_torus_domain,
    make_wavy_torus_domain,
    polynomial_particular_solution,
    solve_cutcell_bvp_3d,
    solve_cutcell_volume_potential_3d,
)


# {{{ Test smooth manufactured solutions


def _make_ball_manufactured(
    radius: float = 1.0,
    kernel: str = "laplace",
    k_or_kappa: float = 0.0,
):
    """Exact compact-boundary volume potential u = (r^2 - R^2)^2 w(x) on a ball.

    Satisfies u = 0 and grad(u) = 0 on |x| = R while f = L u is O(1) nonzero
    on the boundary, giving an exact analytic reference for the cut-cell volume
    potential everywhere in the ball (including 1e-6*h from the wall).
    """
    a1 = np.array([0.45, -0.35, 0.40], dtype=np.float64)
    a2 = np.array([0.35, 0.50, -0.30], dtype=np.float64)
    r2_0 = radius * radius

    def u_fn(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(pts)
        psi = np.sum(p * p, axis=1) - r2_0
        w = np.cos(p @ a1) + 0.4 * np.sin(p @ a2)
        return (psi * psi) * w

    def f_fn(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(pts)
        r2 = np.sum(p * p, axis=1)
        psi = r2 - r2_0
        p1 = p @ a1
        p2 = p @ a2
        w = np.cos(p1) + 0.4 * np.sin(p2)
        gw = (-np.sin(p1))[:, None] * a1[None, :] + (0.4 * np.cos(p2))[:, None] * a2[
            None, :
        ]
        lap_w = -(float(np.dot(a1, a1))) * np.cos(p1) - 0.4 * (
            float(np.dot(a2, a2))
        ) * np.sin(p2)
        lap_u = (
            (8.0 * r2 + 12.0 * psi) * w
            + 8.0 * psi * np.sum(p * gw, axis=1)
            + (psi * psi) * lap_w
        )
        if kernel == "laplace":
            return lap_u
        if kernel == "yukawa":
            return lap_u - (k_or_kappa * k_or_kappa) * (psi * psi) * w
        return lap_u + (k_or_kappa * k_or_kappa) * (psi * psi) * w

    return u_fn, f_fn


def _exact_toroidal_surface_reference(
    dom,
    major_radius: float,
    tgts: np.ndarray,
    a1: np.ndarray,
    a2: np.ndarray,
    *,
    n_u: int = 56,
    n_v: int = 40,
) -> np.ndarray:
    """Compute exact Laplace volume potential on toroidal domains by Green's ID."""

    def u_base(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(pts)
        return np.cos(p @ a1) + 0.3 * np.sin(p @ a2)

    def grad_base(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(pts)
        return (-np.sin(p @ a1))[:, None] * a1[None, :] + (0.3 * np.cos(p @ a2))[
            :, None
        ] * a2[None, :]

    out = np.zeros(len(tgts), dtype=np.float64)
    u_uni = np.linspace(0.0, 1.0, n_u, endpoint=False)
    v_uni = np.linspace(0.0, 1.0, n_v, endpoint=False)
    uu, vv = np.meshgrid(u_uni, v_uni, indexing="ij")
    s_pts, s_nrm, s_jac = dom.surface_parametrization(uu.ravel(), vv.ravel())
    s_w = s_jac / float(n_u * n_v)
    u_s = u_base(s_pts)
    du_s = np.sum(grad_base(s_pts) * s_nrm, axis=1)

    for i, x in enumerate(tgts):
        d_min = float(np.min(np.linalg.norm(s_pts - x[None, :], axis=1)))
        ux = float(u_base(x[None, :])[0])
        if d_min > 0.06:
            g_val, _, dg_lap, _ = _eval_green_and_normal_deriv(
                x, s_pts, s_nrm, "laplace", 0.0
            )
            out[i] = float(np.sum(s_w * (g_val * du_s - dg_lap * (u_s - ux))))
        else:
            rho = math.hypot(x[0], x[1])
            u0 = (math.atan2(x[1], x[0]) / (2.0 * math.pi)) % 1.0
            v0 = (math.atan2(x[2], rho - major_radius) / (2.0 * math.pi)) % 1.0
            edges = [
                -0.5,
                -0.25,
                -0.1,
                -0.02,
                -0.004,
                -5e-4,
                -5e-5,
                -5e-6,
                -5e-7,
                0.0,
                5e-7,
                5e-6,
                5e-5,
                5e-4,
                0.004,
                0.02,
                0.1,
                0.25,
                0.5,
            ]
            t1, w1 = leggauss(10)
            nodes_1d, wts_1d = [], []
            for a_e, b_e in itertools.pairwise(edges):
                nodes_1d.append(0.5 * (b_e - a_e) * t1 + 0.5 * (a_e + b_e))
                wts_1d.append(0.5 * (b_e - a_e) * w1)
            dn = np.concatenate(nodes_1d)
            dw = np.concatenate(wts_1d)
            u_c = (u0 + dn) % 1.0
            v_c = (v0 + dn) % 1.0
            uu_c, vv_c = np.meshgrid(u_c, v_c, indexing="ij")
            ww_c = np.outer(dw, dw).ravel()
            cp, cn, cj = dom.surface_parametrization(uu_c.ravel(), vv_c.ravel())
            cw = ww_c * cj
            u_c_val = u_base(cp)
            du_c_val = np.sum(grad_base(cp) * cn, axis=1)
            g_val, _, dg_lap, _ = _eval_green_and_normal_deriv(
                x, cp, cn, "laplace", 0.0
            )
            out[i] = float(np.sum(cw * (g_val * du_c_val - dg_lap * (u_c_val - ux))))
    return out


# }}}


# {{{ Step 2 tests: Exact closed-form particular solutions up to q = 10


@pytest.mark.parametrize("degree", [4, 6, 8, 10])
@pytest.mark.parametrize(
    ("kernel", "kh"),
    [
        ("laplace", 0.0),
        ("yukawa", 0.05),
        ("yukawa", 4.0),
        ("yukawa", 25.0),
        ("helmholtz", 0.05),
        ("helmholtz", 3.0),
        ("helmholtz", 25.0),
    ],
)
def test_polynomial_particular_solution_exact_pde_residual(
    degree: int, kernel: str, kh: float
) -> None:
    """Verify ||L u_p - f_tilde||_inf < 1e-13 across Laplace/Yukawa/Helmholtz."""
    rng = np.random.default_rng(100 + degree)
    coeffs = np.zeros((degree + 1, degree + 1, degree + 1), dtype=np.float64)
    grid = np.indices((degree + 1, degree + 1, degree + 1)).sum(axis=0)
    coeffs[grid <= degree] = rng.standard_normal(int(np.sum(grid <= degree)))

    h = 0.4
    center = np.array([0.2, -0.3, 0.1], dtype=np.float64)
    param = kh / h
    psol = polynomial_particular_solution(
        coeffs, kernel, param, box_width=h, center=center
    )

    pts = center[None, :] + (0.5 * h) * rng.uniform(-1.0, 1.0, size=(200, 3))
    f_true = _eval_monomial_3d(coeffs, (pts - center[None, :]) / (0.5 * h))
    lhs = psol.eval_pde_operator(pts)
    rel_res = float(np.max(np.abs(lhs - f_true)) / np.max(np.abs(f_true)))
    assert rel_res < 1e-13, (
        f"kernel={kernel} kh={kh} q={degree} regime={psol.regime}: res={rel_res:.2e}"
    )

    # Also verify analytic gradient against central finite differences
    u0, g0 = psol.eval_value_and_grad(pts[:8])
    assert u0.shape == (8,)
    eps = 1e-6 * h
    g_fd = np.zeros_like(g0)
    for axis in range(3):
        shift = np.zeros(3, dtype=np.float64)
        shift[axis] = eps
        up, _ = psol.eval_value_and_grad(pts[:8] + shift[None, :])
        um, _ = psol.eval_value_and_grad(pts[:8] - shift[None, :])
        g_fd[:, axis] = (up - um) / (2.0 * eps)
    grad_err = float(
        np.max(np.abs(g0 - g_fd)) / max(float(np.max(np.abs(g0))), 1e-15)
    )
    assert grad_err < 1e-7


def test_normal_aligned_cauchy_particular_solution() -> None:
    """Verify normal-aligned Cauchy-zero particular solution vanishes on s_0 = 0."""
    rng = np.random.default_rng(77)
    degree = 6
    coeffs = np.zeros((degree + 1,) * 3, dtype=np.float64)
    grid = np.indices((degree + 1,) * 3).sum(axis=0)
    coeffs[grid <= degree] = rng.standard_normal(int(np.sum(grid <= degree)))
    h = 0.5
    for kernel, param in [("laplace", 0.0), ("yukawa", 1.5), ("helmholtz", 1.5)]:
        psol = polynomial_particular_solution(
            coeffs, kernel, param, box_width=h, mode="normal_aligned"
        )
        # On the midplane s_0 = 0, both u_p and d u_p / d x_0 vanish identically
        plane_pts = np.zeros((20, 3), dtype=np.float64)
        plane_pts[:, 1:] = rng.uniform(-0.25, 0.25, size=(20, 2))
        u_pl, g_pl = psol.eval_value_and_grad(plane_pts)
        assert np.max(np.abs(u_pl)) < 1e-15
        assert np.max(np.abs(g_pl[:, 0])) < 1e-15
        # PDE residual in volume
        vol_pts = rng.uniform(-0.25, 0.25, size=(100, 3))
        f_true = _eval_monomial_3d(coeffs, vol_pts / (0.5 * h))
        res = float(
            np.max(np.abs(psol.eval_pde_operator(vol_pts) - f_true))
            / np.max(np.abs(f_true))
        )
        assert res < 1e-13


# }}}


# {{{ Step 1 tests: Condition-number-safe neighborhood-regularized extension


def test_sliver_extension_condition_number_vs_naive() -> None:
    """Neighborhood-regularized fit stays well-conditioned down to theta=1e-6."""
    rng = np.random.default_rng(19)
    h_box = 0.5
    eval_pts = rng.uniform(-0.25, 0.25, size=(200, 3))

    def f_smooth(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(pts)
        return np.cos(1.1 * p[:, 0] - 0.7 * p[:, 1] + 0.8 * p[:, 2]) + 0.3 * np.exp(
            0.4 * p[:, 0] + 0.2 * p[:, 1] - 0.3 * p[:, 2]
        )

    f_ref = f_smooth(eval_pts)
    denom = float(np.max(np.abs(f_ref)))

    for theta in (0.5, 1e-2, 1e-4, 1e-6):
        x_cut = 0.25 - theta * h_box
        dom = make_halfspace_domain(normal=(-1.0, 0.0, 0.0), offset=-x_cut)
        fit_reg = fit_regularized_cell_extension(
            (0.0, 0.0, 0.0), h_box, dom, f_smooth, degree=6
        )
        fit_naive = fit_naive_sliver_extension(
            (0.0, 0.0, 0.0), h_box, dom, f_smooth, degree=6
        )
        err_reg = float(
            np.max(np.abs(fit_reg.eval_points(eval_pts) - f_ref)) / denom
        )
        err_naive = float(
            np.max(np.abs(fit_naive.eval_points(eval_pts) - f_ref)) / denom
        )
        assert fit_reg.condition_number < 1e3, (
            f"theta={theta}: cond={fit_reg.condition_number}"
        )
        assert err_reg < 5e-4, f"theta={theta}: reg err={err_reg}"
        # Naive single-cell sliver fit explodes or becomes rank-deficient
        assert not math.isfinite(fit_naive.condition_number) or (
            fit_naive.condition_number > 1e12
        )
        assert err_naive > 0.5


# }}}


# {{{ Step 3 tests: Green's identity, Route 1 vs Route 2 vs Dual Switch, DMK


def test_single_cutcell_route1_vs_route2_vs_dual_switch() -> None:
    """Compare Route 1, Route 2, and Adaptive Dual Switch from theta=0.9 to 1e-6."""
    h_box = 0.5
    x_tgt = np.array([[0.85, 0.1, -0.15]], dtype=np.float64)

    def f_smooth(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(pts)
        return np.cos(1.1 * p[:, 0] - 0.7 * p[:, 1] + 0.8 * p[:, 2]) + 0.3 * np.exp(
            0.4 * p[:, 0] + 0.2 * p[:, 1] - 0.3 * p[:, 2]
        )

    r1_errs = {}
    r2_errs = {}
    for theta in (0.9, 0.5, 1e-2, 1e-4, 1e-6):
        x_cut = 0.25 - theta * h_box
        dom = make_halfspace_domain(normal=(-1.0, 0.0, 0.0), offset=-x_cut)
        fit = fit_regularized_cell_extension(
            (0.0, 0.0, 0.0), h_box, dom, f_smooth, degree=6
        )
        v_pts, v_wts = _cut_cell_volume_quadrature(
            np.array([-0.25, -0.25, -0.25]),
            np.array([0.25, 0.25, 0.25]),
            dom,
            region_sign=-1.0,
            ng=10,
        )
        r = np.linalg.norm(x_tgt - v_pts, axis=1)
        ref = float(
            np.sum(v_wts * (-1.0 / (4.0 * math.pi * r)) * fit.eval_points(v_pts))
        )

        p1, _, th_meas = cut_cell_volume_potential_dual_switch(
            x_tgt,
            (0.0, 0.0, 0.0),
            h_box,
            dom,
            fit.monomial_coeffs,
            "laplace",
            route="interior",
            quad_order=10,
        )
        p2, _, _ = cut_cell_volume_potential_dual_switch(
            x_tgt,
            (0.0, 0.0, 0.0),
            h_box,
            dom,
            fit.monomial_coeffs,
            "laplace",
            route="exterior_cap",
            quad_order=10,
        )
        pd, chosen, _ = cut_cell_volume_potential_dual_switch(
            x_tgt,
            (0.0, 0.0, 0.0),
            h_box,
            dom,
            fit.monomial_coeffs,
            "laplace",
            route="dual_switch",
            quad_order=10,
        )
        assert abs(th_meas - theta) <= 1e-10
        e1 = float(abs(p1[0] - ref) / abs(ref))
        e2 = float(abs(p2[0] - ref) / abs(ref))
        ed = float(abs(pd[0] - ref) / abs(ref))
        r1_errs[theta] = e1
        r2_errs[theta] = e2
        assert ed < 1e-12, f"theta={theta}: dual switch err={ed:.2e}"
        if theta < 0.5:
            assert chosen == "interior"
        elif theta > 0.5:
            assert chosen == "exterior_cap"

    # At theta = 1e-6, Route 1 avoids Route 2's full-box minus ext-cap cancellation
    assert r1_errs[1e-6] < 1e-12
    assert r1_errs[1e-6] < r2_errs[1e-6] * 0.2


@pytest.mark.parametrize(
    ("kernel", "param"),
    [("laplace", 0.0), ("yukawa", 2.0), ("helmholtz", 2.0)],
)
def test_curved_spherical_cap_green_identity_and_bie_layer_fusion(
    kernel: str, param: float
) -> None:
    """Verify curved spherical-cap exterior-cap Green subtraction to < 1e-12."""
    ball = make_ball_domain(1.0)
    bc = np.array([0.75, 0.25, 0.25], dtype=np.float64)
    h_b = 0.5

    def f_smooth(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(pts)
        return np.cos(1.1 * p[:, 0] - 0.7 * p[:, 1] + 0.8 * p[:, 2])

    fit = fit_regularized_cell_extension(bc, h_b, ball, f_smooth, degree=6)
    psol = polynomial_particular_solution(
        fit.monomial_coeffs, kernel, param, box_width=h_b, center=bc
    )
    v_ext_p, v_ext_w = _cut_cell_volume_quadrature(
        bc - 0.5 * h_b, bc + 0.5 * h_b, ball, region_sign=+1.0, ng=10
    )
    f_ext = fit.eval_points(v_ext_p)

    # Targets inside Omega: far, adjacent, and inside the cut box itself
    tgts = np.array(
        [[0.1, 0.1, 0.1], [0.45, 0.2, 0.2], [0.65, 0.25, 0.25]],
        dtype=np.float64,
    )
    r_ext = np.linalg.norm(tgts[:, None, :] - v_ext_p[None, :, :], axis=2)
    if kernel == "laplace":
        g_m = -1.0 / (4.0 * math.pi * r_ext)
    elif kernel == "yukawa":
        g_m = -np.exp(-param * r_ext) / (4.0 * math.pi * r_ext)
    else:
        g_m = -np.exp(1j * param * r_ext) / (4.0 * math.pi * r_ext)
    ref_ext = -np.sum(g_m * (v_ext_w * f_ext)[None, :], axis=1)

    ext_res = exterior_cap_green_correction(
        tgts, bc, h_b, ball, psol, kernel, param, quad_order=10
    )
    rel_err = float(
        np.max(np.abs(ext_res.total_correction - ref_ext) / np.abs(ref_ext))
    )
    assert rel_err < 1e-12, f"{kernel}: spherical cap rel_err={rel_err:.2e}"

    # Verify CurvedCapLayerData reproduces curved_cap_contribution via (S, D)
    # for the well-separated target tgts[0]
    ld = ext_res.cap_layer_data
    g_v, dg_dn, _, _ = _eval_green_and_normal_deriv(
        tgts[0], ld.points, ld.normals, kernel, param
    )
    # Note: curved cap enters exterior-cap correction as +S[du_p/dn] - D[u_p]
    sd_val = np.sum(ld.weights * (g_v * ld.du_p_dn - dg_dn * ld.u_p))
    assert abs(sd_val - ext_res.curved_cap_contribution[0]) < 1e-13 * max(
        abs(sd_val), 1.0
    )


def test_windowed_dmk_short_range_mode_and_collar_localization() -> None:
    """Verify exact windowed-DMK short-range subtraction and 1-collar skipping."""
    ball = make_ball_domain(1.0)
    bc = np.array([0.75, 0.25, 0.25], dtype=np.float64)
    h_b = 0.5
    sigma = h_b / 4.0

    def f_smooth(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(pts)
        return np.cos(0.9 * p[:, 0] - 0.5 * p[:, 1] + 0.6 * p[:, 2])

    fit = fit_regularized_cell_extension(bc, h_b, ball, f_smooth, degree=6)
    psol = polynomial_particular_solution(
        fit.monomial_coeffs, "laplace", 0.0, box_width=h_b, center=bc
    )
    v_ext_p, v_ext_w = _cut_cell_volume_quadrature(
        bc - 0.5 * h_b, bc + 0.5 * h_b, ball, region_sign=+1.0, ng=10
    )
    f_ext = fit.eval_points(v_ext_p)

    # One 1-collar target, one far target (> 6.2 * sigma away)
    tgts = np.array([[0.45, 0.25, 0.25], [-0.5, -0.5, -0.5]], dtype=np.float64)
    r_dmk = np.linalg.norm(tgts[:, None, :] - v_ext_p[None, :, :], axis=2)
    ref_dmk = -np.sum(
        (-erfc(r_dmk / sigma) / (4.0 * math.pi * r_dmk))
        * (v_ext_w * f_ext)[None, :],
        axis=1,
    )
    dmk_res = exterior_cap_green_correction(
        tgts, bc, h_b, ball, psol, "laplace", dmk_sigma=sigma, quad_order=12
    )
    assert dmk_res.n_skipped_collar == 1
    assert dmk_res.total_correction[1] == 0.0
    assert abs(ref_dmk[1]) < 1e-15
    near_err = float(abs(dmk_res.total_correction[0] - ref_dmk[0]) / abs(ref_dmk[0]))
    assert near_err < 1e-10, f"DMK short-range near rel_err={near_err:.2e}"


# }}}


# {{{ Geometry, 3D convergence, BVP, and work-overhead tests


def test_torus_and_wavy_torus_analytic_gradients_and_parametrization() -> None:
    """Check analytic gradients vs finite differences and surface zero level."""
    for dom in (
        make_torus_domain(1.0, 0.35),
        make_wavy_torus_domain(1.0, 0.35, 0.04, 3, 2),
    ):
        pts = np.array(
            [[1.1, 0.2, 0.15], [-0.8, 0.7, -0.1], [0.2, -1.2, 0.2]],
            dtype=np.float64,
        )
        g_ana = dom.grad_phi(pts)
        eps = 1e-7
        g_fd = np.zeros_like(g_ana)
        for d in range(3):
            e = np.zeros(3, dtype=np.float64)
            e[d] = eps
            g_fd[:, d] = (dom.phi(pts + e) - dom.phi(pts - e)) / (2.0 * eps)
        assert float(np.max(np.abs(g_ana - g_fd))) < 1e-8

        u = np.linspace(0.05, 0.95, 8)
        v = np.linspace(0.05, 0.95, 8)
        uu, vv = np.meshgrid(u, v, indexing="ij")
        sp, sn, sj = dom.surface_parametrization(uu.ravel(), vv.ravel())
        assert float(np.max(np.abs(dom.phi(sp)))) < 1e-13
        assert float(np.max(np.abs(np.linalg.norm(sn, axis=1) - 1.0))) < 1e-13
        assert np.all(sj > 0.0)


def test_3d_ball_convergence_q6_q8_and_near_wall_accuracy() -> None:
    """Verify full high-order convergence (> 6.31) and zero near-wall blow-up."""
    ball = make_ball_domain(1.0)
    u_ball, f_ball = _make_ball_manufactured(1.0, "laplace")

    # q = 6 convergence at N = 4 -> 6
    tgts_int = np.array(
        [[0.0, 0.0, 0.0], [0.35, -0.25, 0.2], [0.55, 0.35, -0.25]],
        dtype=np.float64,
    )
    errs_6, hs_6 = [], []
    for n_ax in (4, 6):
        res = solve_cutcell_volume_potential_3d(
            ball,
            f_ball,
            tgts_int,
            n_per_axis=n_ax,
            degree=6,
            kernel="laplace",
            quad_order=6,
            near_tol=0.8,
        )
        u_ex = u_ball(tgts_int)
        denom = float(np.max(np.abs(u_ex)))
        errs_6.append(float(np.max(np.abs(res.potentials - u_ex)) / denom))
        hs_6.append(res.box_width)
    order_6 = math.log(errs_6[0] / errs_6[1]) / math.log(hs_6[0] / hs_6[1])
    assert order_6 > 6.31, f"q=6 order={order_6:.2f}, errs={errs_6}"

    # q = 8 accuracy at N = 4 including 1e-6*h near-wall target (beats q = 6)
    h_est = 2.16 / 4.0
    tgts_8 = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.35, -0.25, 0.2],
            [(1.0 - 1e-6 * h_est) / math.sqrt(3.0)] * 3,
        ],
        dtype=np.float64,
    )
    res_8 = solve_cutcell_volume_potential_3d(
        ball,
        f_ball,
        tgts_8,
        n_per_axis=4,
        degree=8,
        kernel="laplace",
        quad_order=8,
        near_tol=0.8,
    )
    u_ex_8 = u_ball(tgts_8)
    denom_8 = float(np.max(np.abs(u_ex_8)))
    err_8 = float(np.max(np.abs(res_8.potentials - u_ex_8)) / denom_8)
    nw_err_8 = float(abs(res_8.potentials[-1] - u_ex_8[-1]) / denom_8)
    assert err_8 < 2e-7, f"q=8 err={err_8:.2e}"
    assert err_8 < errs_6[0] * 0.1, (
        f"q=8 ({err_8:.2e}) should strongly beat q=6 ({errs_6[0]:.2e})"
    )
    assert nw_err_8 < 2e-9, f"q=8 nw(1e-6h)={nw_err_8:.2e}"


@pytest.mark.parametrize(("kernel", "param"), [("yukawa", 1.5), ("helmholtz", 1.5)])
def test_3d_ball_yukawa_and_helmholtz_volume_potential(
    kernel: str, param: float
) -> None:
    """Verify 3D cut-cell volume potential on a ball for Yukawa and Helmholtz."""
    ball = make_ball_domain(1.0)
    u_fn, f_fn = _make_ball_manufactured(1.0, kernel, param)
    tgts = np.array(
        [[0.0, 0.0, 0.0], [0.35, -0.25, 0.2], [0.98 / math.sqrt(3.0)] * 3],
        dtype=np.float64,
    )
    res = solve_cutcell_volume_potential_3d(
        ball,
        f_fn,
        tgts,
        n_per_axis=3,
        degree=6,
        kernel=kernel,
        k_or_kappa=param,
        quad_order=6,
        near_tol=0.8,
    )
    u_ex = u_fn(tgts)
    rel_err = float(np.max(np.abs(res.potentials - u_ex)) / np.max(np.abs(u_ex)))
    assert rel_err < 1e-5, f"{kernel}: rel_err={rel_err:.2e}"


def test_3d_torus_and_wavy_torus_high_order_and_near_wall() -> None:
    """Verify high-order cut-cell accuracy on torus and wavy torus down to 1e-6*h."""
    r_maj, r_min, amp = 0.75, 0.45, 0.04
    a1 = np.array([0.45, -0.35, 0.40], dtype=np.float64)
    a2 = np.array([0.35, 0.50, -0.30], dtype=np.float64)

    def f_src(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(pts)
        return -(float(np.dot(a1, a1))) * np.cos(p @ a1) - 0.3 * (
            float(np.dot(a2, a2))
        ) * np.sin(p @ a2)

    # Torus at N = 3, q = 6 including 1e-6*h near-wall target
    torus = make_torus_domain(r_maj, r_min)
    h_est_t = 2.8 / 3.0
    tgts_t = np.array(
        [
            [r_maj, 0.0, 0.0],
            [0.0, r_maj, 0.05],
            [r_maj + r_min - 1e-6 * h_est_t, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    res_t = solve_cutcell_volume_potential_3d(
        torus,
        f_src,
        tgts_t,
        n_per_axis=3,
        degree=6,
        kernel="laplace",
        quad_order=6,
        near_tol=0.8,
    )
    u_ex_t = _exact_toroidal_surface_reference(torus, r_maj, tgts_t, a1, a2)
    denom_t = float(np.max(np.abs(u_ex_t)))
    err_t = float(np.max(np.abs(res_t.potentials - u_ex_t)) / denom_t)
    nw_t = float(abs(res_t.potentials[-1] - u_ex_t[-1]) / denom_t)
    assert err_t < 1e-6, f"torus q=6 err={err_t:.2e}"
    assert nw_t < 5e-7, f"torus q=6 nw(1e-6h)={nw_t:.2e}"

    # Wavy torus: r = r0 + a * cos(3*phi) * cos(2*theta), N = 3, q = 6
    wtorus = make_wavy_torus_domain(r_maj, r_min, amp, 3, 2)
    h_est_w = 2.9 / 3.0
    tgts_w = np.array(
        [
            [r_maj, 0.0, 0.0],
            [0.0, r_maj, 0.05],
            [r_maj + r_min + amp - 1e-6 * h_est_w, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    res_w = solve_cutcell_volume_potential_3d(
        wtorus,
        f_src,
        tgts_w,
        n_per_axis=3,
        degree=6,
        kernel="laplace",
        quad_order=6,
        near_tol=0.8,
    )
    u_ex_w = _exact_toroidal_surface_reference(wtorus, r_maj, tgts_w, a1, a2)
    denom_w = float(np.max(np.abs(u_ex_w)))
    err_w = float(np.max(np.abs(res_w.potentials - u_ex_w)) / denom_w)
    nw_w = float(abs(res_w.potentials[-1] - u_ex_w[-1]) / denom_w)
    assert err_w < 1e-6, f"wavy torus q=6 err={err_w:.2e}"
    assert nw_w < 5e-7, f"wavy torus q=6 nw(1e-6h)={nw_w:.2e}"


def test_3d_bvp_extension_only_no_cap_subtraction_needed() -> None:
    """Verify extension-only BVP solves L u = f, u = g without cap subtraction."""
    ball = make_ball_domain(1.0)
    a1 = np.array([0.45, -0.35, 0.40], dtype=np.float64)
    b1 = np.array([0.30, -0.20, 0.40], dtype=np.float64)

    def u_exact(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(pts)
        return np.cos(p @ a1) + 0.3 * np.exp(p @ b1)

    def f_lap(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(pts)
        return -(float(np.dot(a1, a1))) * np.cos(p @ a1) + 0.3 * (
            float(np.dot(b1, b1))
        ) * np.exp(p @ b1)

    tgts = np.array(
        [[0.0, 0.0, 0.0], [0.4, -0.3, 0.2], [0.999999 / math.sqrt(3.0)] * 3],
        dtype=np.float64,
    )
    res_ext = solve_cutcell_bvp_3d(
        ball,
        f_lap,
        u_exact,
        tgts,
        n_per_axis=3,
        degree=5,
        kernel="laplace",
        mode="extension_only",
        quad_order=6,
        bie_order=6,
    )
    u_ref = u_exact(tgts)
    rel_err = float(np.max(np.abs(res_ext.solution - u_ref)) / np.max(np.abs(u_ref)))
    assert rel_err < 5e-5, f"extension-only BVP rel_err={rel_err:.2e}"
    assert res_ext.max_condition_number < 1e3


def test_work_and_storage_overhead_vs_uncut_boxcode() -> None:
    """Verify counted cut-cell add-on work stays < 1.15x uncut boxcode."""
    ball = make_ball_domain(1.0)
    torus = make_torus_domain(1.0, 0.35)
    wtorus = make_wavy_torus_domain(1.0, 0.35, 0.04, 3, 2)

    for dom in (ball, torus, wtorus):
        ov_16 = estimate_cutcell_work_overhead(dom, n_per_axis=16, degree=6)
        ov_32 = estimate_cutcell_work_overhead(dom, n_per_axis=32, degree=6)
        ov_64 = estimate_cutcell_work_overhead(dom, n_per_axis=64, degree=6)
        # Surface-to-volume ratio decreases strictly with refinement
        assert (
            ov_64.cut_box_fraction < ov_32.cut_box_fraction < ov_16.cut_box_fraction
        )
        assert ov_64.work_ratio < 1.15, (
            f"{dom.name} N=64 work={ov_64.work_ratio:.4f}"
        )
        if dom.name == "ball":
            assert ov_32.work_ratio < 1.15, f"ball N=32 work={ov_32.work_ratio:.4f}"
            assert ov_64.work_ratio < 1.08, f"ball N=64 work={ov_64.work_ratio:.4f}"


def test_particular_solution_edge_cases_parity_tensor_and_zero_param() -> None:
    """Cover even-only parity chains, tensor-degree inputs, and k=0 limit."""
    # Even-only constant source in normal-aligned Yukawa mode
    c_const = np.ones((1, 1, 1), dtype=np.float64)
    ps_y = polynomial_particular_solution(
        c_const, "yukawa", 1.0, box_width=2.0, mode="normal_aligned"
    )
    rng = np.random.default_rng(11)
    pts = rng.uniform(-1.0, 1.0, size=(50, 3))
    assert float(np.max(np.abs(ps_y.eval_pde_operator(pts) - 1.0))) < 1e-13

    # Tensor-product (q, q, q) source with nonzero terms above total degree q
    c_ten = rng.standard_normal((3, 3, 3))
    ps_t = polynomial_particular_solution(c_ten, "laplace", 0.0, box_width=2.0)
    f_t = _eval_monomial_3d(c_ten, pts)
    res_t = float(
        np.max(np.abs(ps_t.eval_pde_operator(pts) - f_t)) / np.max(np.abs(f_t))
    )
    assert res_t < 1e-13

    # Zero-parameter Yukawa & Helmholtz Green evaluation has no 0/0 NaNs
    nrm = np.tile(np.array([[1.0, 0.0, 0.0]]), (5, 1))
    src = rng.uniform(-0.5, 0.5, size=(5, 3))
    tgt = np.array([1.2, 0.3, -0.2], dtype=np.float64)
    g_l, dg_l, _, _ = _eval_green_and_normal_deriv(tgt, src, nrm, "laplace", 0.0)
    for kern in ("yukawa", "helmholtz"):
        g_k, dg_k, _, dgr_k = _eval_green_and_normal_deriv(tgt, src, nrm, kern, 0.0)
        assert np.all(np.isfinite(g_k))
        assert np.all(np.isfinite(dg_k))
        assert np.all(np.isfinite(dgr_k))
        assert np.allclose(g_k, g_l)
        assert np.allclose(dg_k, dg_l)


def test_cutcell_boundary_quadrature_exact_sphere_volume_and_area() -> None:
    """Verify cut-cell surface quadrature reproduces exact sphere area & volume."""
    ball = make_ball_domain(1.0)
    bquad = build_cutcell_boundary_quadrature(
        (0.0, 0.0, 0.0), 2.4, ball, quad_order=10
    )
    exact_vol = (4.0 / 3.0) * math.pi
    exact_area = 4.0 * math.pi
    meas_vol = bquad.volume_fraction * (2.4**3)
    meas_area = float(np.sum(bquad.cap_weights))
    assert abs(meas_vol - exact_vol) / exact_vol < 1e-11
    assert abs(meas_area - exact_area) / exact_area < 1e-11


def test_real_source_contract_scaled_levelset_and_large_yukawa_bie() -> None:
    """Verify real-source rejection, scale-invariant level sets, and ive Yukawa."""
    # 1. Complex sources/coefficients are rejected consistently (no silent drop)
    with pytest.raises(ValueError, match="real-valued"):
        polynomial_particular_solution(
            np.ones((2, 2, 2), dtype=np.complex128) * 1j,
            "helmholtz",
            2.0,
            box_width=1.0,
        )

    ball = make_ball_domain(1.0)
    with pytest.raises(ValueError, match="real-valued"):
        solve_cutcell_volume_potential_3d(
            ball,
            lambda pts: np.full(len(pts), 1.0j, dtype=np.complex128),
            np.array([[0.1, 0.2, 0.0]], dtype=np.float64),
            n_per_axis=2,
            degree=2,
            kernel="helmholtz",
            k_or_kappa=1.5,
        )

    # 2. Scale-invariant level set: phi(p) = -1e-16 * p[:, 0] (half-space x > 0)
    scaled_hs = SmoothDomain3D(
        name="scaled_halfspace",
        phi=lambda p: -1e-16 * p[:, 0],
        grad_phi=lambda p: np.tile(np.array([[-1e-16, 0.0, 0.0]]), (len(p), 1)),
        bbox_min=np.array([-1.0, -1.0, -1.0], dtype=np.float64),
        bbox_max=np.array([1.0, 1.0, 1.0], dtype=np.float64),
    )
    bquad_s = build_cutcell_boundary_quadrature(
        (0.0, 0.0, 0.0), 2.0, scaled_hs, quad_order=6
    )
    assert abs(bquad_s.volume_fraction - 0.5) < 1e-12
    assert abs(float(np.sum(bquad_s.cap_weights)) - 4.0) < 1e-12

    # 3. Exponentially scaled Yukawa ball BIE: large kappa=1000 + center r=0
    ctr = np.zeros(3, dtype=np.float64)
    tgts_large = np.array(
        [[0.0, 0.0, 0.0], [0.999, 0.0, 0.0], [0.0, 0.995, 0.0]], dtype=np.float64
    )
    u_large, _ = _evaluate_ball_bie_homogeneous(
        1.0,
        ctr,
        lambda pts: np.ones(len(pts), dtype=np.float64),
        tgts_large,
        "yukawa",
        1000.0,
        n_theta=8,
        n_phi=16,
    )
    assert np.all(np.isfinite(u_large))
    assert u_large[0] == 0.0
    # Exact constant-BC radial solution: sinh(kappa*r) / (r * sinh(kappa))
    # -> exp(kappa*(r - 1)) / r for large kappa
    for idx, r_val in ((1, 0.999), (2, 0.995)):
        exact_val = math.exp(1000.0 * (r_val - 1.0)) / r_val
        assert abs(u_large[idx] - exact_val) / exact_val < 1e-12

    # Moderate kappa=2.0: exact center limit 2 / sinh(2) and radial accuracy
    tgts_mod = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    u_mod, _ = _evaluate_ball_bie_homogeneous(
        1.0,
        ctr,
        lambda pts: np.ones(len(pts), dtype=np.float64),
        tgts_mod,
        "yukawa",
        2.0,
        n_theta=8,
        n_phi=16,
    )
    assert abs(u_mod[0] - 2.0 / math.sinh(2.0)) < 1e-13
    assert abs(u_mod[1] - math.sinh(1.0) / (0.5 * math.sinh(2.0))) < 1e-13

    # 4. Neumann series covers full tensor degree 3*q (e.g. c[2,2,2] = 1)
    c_corner = np.zeros((3, 3, 3), dtype=np.float64)
    c_corner[2, 2, 2] = 1.0
    ps_neu = polynomial_particular_solution(
        c_corner, "yukawa", 3.0, box_width=2.0, mode="neumann"
    )
    pts_c = np.array([[1.0, 1.0, 1.0], [0.5, -0.7, 0.4]], dtype=np.float64)
    f_c = _eval_monomial_3d(c_corner, pts_c)
    assert float(np.max(np.abs(ps_neu.eval_pde_operator(pts_c) - f_c))) < 1e-13

    # 5. Box classification retains steep tanh level set at n_per_axis=1
    tanh_ball = SmoothDomain3D(
        name="tanh_ball",
        phi=lambda p: np.tanh(10.0 * (np.sum(p * p, axis=1) - 1.0)),
        grad_phi=lambda p: (
            20.0
            / np.cosh(np.clip(10.0 * (np.sum(p * p, axis=1) - 1.0), -50.0, 50.0))
            ** 2
        )[:, None]
        * p,
        bbox_min=np.array([-1.0, -1.0, -1.0], dtype=np.float64),
        bbox_max=np.array([1.0, 1.0, 1.0], dtype=np.float64),
    )
    _, _, is_int, is_cut = _classify_grid_boxes(tanh_ball, n_per_axis=1)
    assert bool(np.any(is_cut) or np.any(is_int))


# }}}
