"""Tests for high-order 3D cut-cell volume potential and Dirichlet BVP solvers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from volumential.fmm.cutcell_high_order_bvp import (
    _cached_leggauss,
    _classify_grid_boxes,
    _eval_monomial_3d,
    _eval_torus_surface,
    build_intrinsic_bie_operator,
    cut_cell_volume_potential_dual_switch,
    estimate_cutcell_work_overhead,
    fit_legendre_agglomerated_extension,
    fit_naive_monomial_extension,
    make_ball_domain,
    make_halfspace_domain,
    make_torus_domain,
    make_wavy_torus_domain,
    polynomial_particular_solution,
    solve_cutcell_bvp_3d,
    solve_cutcell_volume_potential_3d,
)


def _u_smooth_and_lap(
    pts: np.ndarray,
    *,
    alpha: float = 0.25,
    wave: tuple[float, float, float] = (0.7, 0.5, -0.4),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(u, grad u, Delta u)`` for a smooth 3D test function."""
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    r2 = x * x + y * y + z * z
    e = np.exp(-alpha * r2)
    a, b, c = wave
    ang = a * x + b * y + c * z
    cs, sn = np.cos(ang), np.sin(ang)

    u = e * cs
    lap_e = (-6.0 * alpha + 4.0 * alpha * alpha * r2) * e
    lap_cs = -(a * a + b * b + c * c) * cs
    two_dot = 4.0 * alpha * e * sn * ang
    lap = lap_e * cs + e * lap_cs + two_dot

    gx = (-2.0 * alpha * x * cs - a * sn) * e
    gy = (-2.0 * alpha * y * cs - b * sn) * e
    gz = (-2.0 * alpha * z * cs - c * sn) * e
    return u, np.stack([gx, gy, gz], axis=1), lap


def _ball_zero_bc_u_and_lap(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact compactly supported ``(1 - r^2)^2 cos(...)`` solution on unit ball."""
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    r2 = x * x + y * y + z * z
    w = (1.0 - r2) ** 2
    ang = 0.7 * x + 0.5 * y - 0.4 * z
    cs, sn = np.cos(ang), np.sin(ang)
    u = w * cs
    lap = (20.0 * r2 - 12.0) * cs - 0.90 * w * cs + 8.0 * (1.0 - r2) * sn * ang
    return u, lap


def _torus_spectral_vol_ref(
    major_r: float,
    minor_r: float,
    amp: float,
    m: int,
    n: int,
    targets: np.ndarray,
) -> np.ndarray:
    """High-order spectral Green-surface reference for interior torus targets."""
    ctr = np.zeros(3, dtype=np.float64)
    p_g = np.linspace(0.0, 2.0 * math.pi, 192, endpoint=False)
    t_g = np.linspace(0.0, 2.0 * math.pi, 112, endpoint=False)
    pp, tt = np.meshgrid(p_g, t_g, indexing="ij")
    pts, nrm, jac, _, _ = _eval_torus_surface(
        pp.ravel(), tt.ravel(), major_r, minor_r, amp, m, n, ctr
    )
    w = jac * (2.0 * math.pi / 192.0) * (2.0 * math.pi / 112.0)
    us, gs, _ = _u_smooth_and_lap(pts)
    dus = np.sum(gs * nrm, axis=1)
    u_t, _, _ = _u_smooth_and_lap(targets)

    inv_4pi = 1.0 / (4.0 * math.pi)
    out = np.zeros(len(targets), dtype=np.float64)
    for i, xt in enumerate(targets):
        diff = xt[None, :] - pts
        r2 = np.sum(diff * diff, axis=1)
        r = np.sqrt(np.maximum(r2, 1e-300))
        dot_n = np.sum(diff * nrm, axis=1)
        out[i] = float(
            np.sum(
                w
                * (
                    (-inv_4pi / r) * dus
                    - (-inv_4pi * dot_n / (r * r2)) * (us - u_t[i])
                )
            )
        )
    return out


def test_polynomial_particular_solution_pde_residuals_q10() -> None:
    """Verify closed-form particular solutions up to q = 10 across PDEs."""
    rng = np.random.default_rng(17)
    for degree in (8, 10):
        c = rng.standard_normal((degree + 1, degree + 1, degree + 1))
        grid = np.indices((degree + 1, degree + 1, degree + 1)).sum(axis=0)
        c = np.where(grid <= degree, c / np.maximum(1.0, (grid + 1.0) ** 2), 0.0)

        for kernel, param in (
            ("laplace", 0.0),
            ("yukawa", 0.5),
            ("yukawa", 3.0),
            ("yukawa", 10.0),
            ("helmholtz", 0.5),
            ("helmholtz", 3.0),
            ("helmholtz", 10.0),
        ):
            psol = polynomial_particular_solution(c, kernel, param, box_width=1.0)
            res = psol.verify_pde_residual(c)
            assert res < 1e-13, (
                f"{kernel} (kh={param}, q={degree}) residual {res:.2e}"
            )


def test_sliver_conditioning_q8_and_q10_down_to_1e_minus_6() -> None:
    """Verify Legendre + host-box agglomeration caps kappa < 500 on slivers."""
    h_box = 0.25
    for degree in (8, 10):
        for theta in (0.5, 1e-2, 1e-4, 1e-6):
            dom = make_halfspace_domain(normal=(1.0, 0.0, 0.0), offset=theta * h_box)
            fit_leg = fit_legendre_agglomerated_extension(
                (0.5 * h_box, 0.0, 0.0),
                h_box,
                dom,
                lambda p: _u_smooth_and_lap(p)[0],
                degree,
                theta_est=theta,
                cond_target=200.0,
            )
            assert fit_leg.condition_number < 200.0, (
                f"q={degree}, theta={theta}: kappa={fit_leg.condition_number:.1f}"
            )
            assert fit_leg.fit_residual < 1e-9

        # Contrast against naive monomial blowup on a tiny sliver
        dom_tiny = make_halfspace_domain(normal=(1.0, 0.0, 0.0), offset=1e-6 * h_box)
        fit_naive = fit_naive_monomial_extension(
            (0.5 * h_box, 0.0, 0.0),
            h_box,
            dom_tiny,
            lambda p: _u_smooth_and_lap(p)[0],
            degree,
        )
        assert (
            not math.isfinite(fit_naive.condition_number)
            or fit_naive.condition_number > 1e8
        )


def test_curved_geometry_conditioning_ball_torus_wavy_torus() -> None:
    """Verify worst-case kappa < 500 on Ball, Torus, and Wavy Torus at q = 8, 10."""
    domains = (
        ("ball", make_ball_domain(1.0), 6),
        ("torus", make_torus_domain(1.0, 0.35), 6),
        ("wavy_torus", make_wavy_torus_domain(1.0, 0.35, 0.05, 3, 2), 6),
    )
    for name, dom, n_ax in domains:
        centers, h, is_int, is_cut = _classify_grid_boxes(dom, n_ax)
        int_c = centers[is_int]
        # Estimate volume fractions quickly via 4^3 interior probes
        t_p = np.linspace(-0.5 * h, 0.5 * h, 4)
        gx, gy, gz = np.meshgrid(t_p, t_p, t_p, indexing="ij")
        probe = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        cut_info = []
        for bc in centers[is_cut]:
            th_est = float(np.mean(dom.is_inside(bc[None, :] + probe)))
            if 0.0 < th_est < 1.0:
                cut_info.append((th_est, bc))
        cut_info.sort(key=lambda item: item[0])
        selected = (
            cut_info[:4] + cut_info[len(cut_info) // 2 : len(cut_info) // 2 + 2]
        )

        for degree in (8, 10):
            max_cond = 0.0
            for theta, bc in selected:
                fit = fit_legendre_agglomerated_extension(
                    bc,
                    h,
                    dom,
                    lambda p: _u_smooth_and_lap(p)[0],
                    degree,
                    theta_est=theta,
                    cond_target=200.0,
                    interior_box_centers=int_c,
                )
                max_cond = max(max_cond, fit.condition_number)
            assert max_cond < 500.0, f"{name} q={degree}: max_cond={max_cond:.1f}"


def test_dual_switch_parity_and_sliver_cancellation() -> None:
    """Verify Dual-Switch parity at theta=0.5 and cancellation resistance at 1e-6."""
    c_src = np.zeros((4, 4, 4), dtype=np.float64)
    c_src[0, 0, 0] = 1.0
    c_src[1, 0, 0] = 0.4
    c_src[0, 1, 0] = -0.3
    c_src[0, 0, 1] = 0.2
    c_src[2, 0, 0] = 0.15
    c_src[0, 1, 1] = -0.1

    t1, w1 = _cached_leggauss(14)
    gx, gy, gz = np.meshgrid(t1, t1, t1, indexing="ij")
    s_unit = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    w_unit = (
        0.5 * w1[:, None, None] * 0.5 * w1[None, :, None] * 0.5 * w1[None, None, :]
    ).ravel()
    f_unit = _eval_monomial_3d(c_src, s_unit)
    inv_4pi = 1.0 / (4.0 * math.pi)

    tgts = np.array([[2.7, 0.3, -0.2], [-1.9, -0.4, 0.5]], dtype=np.float64)
    pts_unit = np.column_stack(
        [0.5 + 0.5 * s_unit[:, 0], 0.5 * s_unit[:, 1], 0.5 * s_unit[:, 2]]
    )
    unit_pot = np.array(
        [
            float(
                np.sum(
                    -inv_4pi
                    / np.linalg.norm(xt[None, :] - pts_unit, axis=1)
                    * f_unit
                    * w_unit
                )
            )
            for xt in tgts
        ]
    )
    unit_scale = float(np.max(np.abs(unit_pot)))

    for theta, expected_route in (
        (0.8, "exterior_cap"),
        (0.5, "exterior_cap"),
        (1e-2, "interior"),
        (1e-6, "interior"),
    ):
        dom = make_halfspace_domain(normal=(1.0, 0.0, 0.0), offset=theta)
        xg = 0.5 * theta * (t1 + 1.0)
        wx = 0.5 * theta * w1
        yg = 0.5 * t1
        wy = 0.5 * w1
        x_g, y_g, z_g = np.meshgrid(xg, yg, yg, indexing="ij")
        pts_ex = np.stack([x_g.ravel(), y_g.ravel(), z_g.ravel()], axis=1)
        w_ex = (wx[:, None, None] * wy[None, :, None] * wy[None, None, :]).ravel()
        s_ex = np.column_stack(
            [2.0 * (pts_ex[:, 0] - 0.5), 2.0 * pts_ex[:, 1], 2.0 * pts_ex[:, 2]]
        )
        f_ex = _eval_monomial_3d(c_src, s_ex)
        ref = np.array(
            [
                float(
                    np.sum(
                        -inv_4pi
                        / np.linalg.norm(xt[None, :] - pts_ex, axis=1)
                        * f_ex
                        * w_ex
                    )
                )
                for xt in tgts
            ]
        )
        sliv_scale = float(np.max(np.abs(ref)))

        p1, _, _ = cut_cell_volume_potential_dual_switch(
            tgts, (0.5, 0.0, 0.0), 1.0, dom, c_src, route="interior", quad_order=12
        )
        p2, _, _ = cut_cell_volume_potential_dual_switch(
            tgts,
            (0.5, 0.0, 0.0),
            1.0,
            dom,
            c_src,
            route="exterior_cap",
            quad_order=12,
        )
        pd, chosen, _ = cut_cell_volume_potential_dual_switch(
            tgts,
            (0.5, 0.0, 0.0),
            1.0,
            dom,
            c_src,
            route="dual_switch",
            quad_order=12,
        )

        assert chosen == expected_route
        err_ds_sliv = float(np.max(np.abs(pd - ref)) / sliv_scale)
        err_ds_unit = float(np.max(np.abs(pd - ref)) / unit_scale)
        assert err_ds_sliv < 1e-13
        assert err_ds_unit < 1e-14

        if theta == 0.5:
            parity = float(np.max(np.abs(p1 - p2)) / sliv_scale)
            assert parity < 1e-14
        if theta == 1e-6:
            err_r2_sliv = float(np.max(np.abs(p2 - ref)) / sliv_scale)
            assert err_ds_sliv < 1e-5 * err_r2_sliv
            assert err_ds_unit < 1e-18


def test_three_way_ablation_eliminates_clipped_face_floor() -> None:
    """Verify composite-sinh + Legendre extension eliminates the q=8 floor."""
    ball = make_ball_domain(1.0)
    h6 = 2.0 * 1.16 / 6.0
    t_int = np.array(
        [[0.0, 0.0, 0.0], [0.37, -0.29, 0.19], [0.58, 0.41, -0.23]], dtype=np.float64
    )
    t_wall = (1.0 - 1e-6 * h6) * np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    tgts = np.vstack([t_int, t_wall])
    ref, _ = _ball_zero_bc_u_and_lap(tgts)
    ref_scale = float(np.max(np.abs(ref[:3])))

    r_no_flat = solve_cutcell_volume_potential_3d(
        ball,
        lambda p: _ball_zero_bc_u_and_lap(p)[1],
        tgts,
        n_per_axis=6,
        degree=8,
        quad_order=10,
        sinh_n_per=10,
        flat_quad_order=10,
        use_flat_sinh=False,
        use_cap_sinh=True,
    )
    r_no_cap = solve_cutcell_volume_potential_3d(
        ball,
        lambda p: _ball_zero_bc_u_and_lap(p)[1],
        tgts,
        n_per_axis=6,
        degree=8,
        quad_order=10,
        sinh_n_per=10,
        cap_quad_order=10,
        use_flat_sinh=True,
        use_cap_sinh=False,
    )
    r_full = solve_cutcell_volume_potential_3d(
        ball,
        lambda p: _ball_zero_bc_u_and_lap(p)[1],
        tgts,
        n_per_axis=6,
        degree=8,
        quad_order=10,
        sinh_n_per=10,
        use_flat_sinh=True,
        use_cap_sinh=True,
    )

    err_no_flat_int = float(
        np.max(np.abs(r_no_flat.potentials[:3] - ref[:3])) / ref_scale
    )
    err_no_cap_wall = float(
        np.max(np.abs(r_no_cap.potentials[3:] - ref[3:])) / ref_scale
    )
    err_full_int = float(np.max(np.abs(r_full.potentials[:3] - ref[:3])) / ref_scale)
    err_full_wall = float(
        np.max(np.abs(r_full.potentials[3:] - ref[3:])) / ref_scale
    )

    assert err_no_flat_int > 1e-4
    assert err_no_cap_wall > 1e-5
    assert err_full_int < 5e-10
    assert err_full_wall < 1e-10


def test_ball_volume_potential_q8_convergence_and_near_wall() -> None:
    """Verify < 1e-11 q=8 accuracy (interior & 1e-6 h) and EOC >= 7.5 on 3D Ball."""
    ball = make_ball_domain(1.0)
    t_int = np.array(
        [[0.0, 0.0, 0.0], [0.37, -0.29, 0.19], [0.58, 0.41, -0.23]], dtype=np.float64
    )
    p_w = np.array([[1.0, 0.0, 0.0], [1.0 / math.sqrt(3.0)] * 3], dtype=np.float64)

    errs_int: list[float] = []
    errs_wall: list[float] = []
    hs: list[float] = []
    for n_ax in (4, 6, 8):
        h_est = 2.0 * 1.16 / n_ax
        tgts = np.vstack([t_int, (1.0 - 1e-6 * h_est) * p_w])
        ref, _ = _ball_zero_bc_u_and_lap(tgts)
        ref_scale = float(np.max(np.abs(ref[:3])))
        res = solve_cutcell_volume_potential_3d(
            ball,
            lambda p: _ball_zero_bc_u_and_lap(p)[1],
            tgts,
            n_per_axis=n_ax,
            degree=8,
            quad_order=12,
            sinh_n_per=14,
        )
        assert res.max_condition_number < 100.0
        errs_int.append(
            float(np.max(np.abs(res.potentials[:3] - ref[:3])) / ref_scale)
        )
        errs_wall.append(
            float(np.max(np.abs(res.potentials[3:] - ref[3:])) / ref_scale)
        )
        hs.append(res.box_width)

    eoc_6_8 = math.log(errs_int[1] / errs_int[2]) / math.log(hs[1] / hs[2])
    assert errs_int[2] < 1e-11, f"Ball N=8 interior err={errs_int[2]:.3e}"
    assert errs_wall[2] < 1e-11, f"Ball N=8 near-wall err={errs_wall[2]:.3e}"
    assert eoc_6_8 >= 7.5, f"Ball q=8 EOC={eoc_6_8:.2f}"


def test_torus_and_wavy_torus_volume_potential_high_order() -> None:
    """Verify high-order q=8 volume potential accuracy on 3D Torus and Wavy Torus."""
    t_int = np.array(
        [[0.97, 0.19, 0.07], [-0.73, 0.71, -0.09], [0.13, -1.03, 0.11]],
        dtype=np.float64,
    )

    torus = make_torus_domain(1.0, 0.35)
    ref_t = _torus_spectral_vol_ref(1.0, 0.35, 0.0, 0, 0, t_int)
    res_t = solve_cutcell_volume_potential_3d(
        torus,
        lambda p: _u_smooth_and_lap(p)[2],
        t_int,
        n_per_axis=6,
        degree=8,
        quad_order=10,
        sinh_n_per=10,
    )
    err_t = float(np.max(np.abs(res_t.potentials - ref_t)) / np.max(np.abs(ref_t)))
    assert res_t.max_condition_number < 500.0
    assert err_t < 1e-9, f"Torus N=6 q=8 err={err_t:.3e}"

    wavy = make_wavy_torus_domain(1.0, 0.35, 0.05, 3, 2)
    ref_w = _torus_spectral_vol_ref(1.0, 0.35, 0.05, 3, 2, t_int)
    res_w6 = solve_cutcell_volume_potential_3d(
        wavy,
        lambda p: _u_smooth_and_lap(p)[2],
        t_int,
        n_per_axis=6,
        degree=8,
        quad_order=10,
        sinh_n_per=10,
    )
    err_w6 = float(np.max(np.abs(res_w6.potentials - ref_w)) / np.max(np.abs(ref_w)))
    assert res_w6.max_condition_number < 500.0
    assert err_w6 < 1e-7, f"Wavy torus N=6 q=8 err={err_w6:.3e}"


@pytest.mark.parametrize(
    ("kernel", "param"),
    [("laplace", 0.0), ("yukawa", 1.5), ("helmholtz", 1.5)],
)
def test_multi_kernel_cutcell_volume_potential(kernel: str, param: float) -> None:
    """Verify multi-kernel cut-cell volume potential across Laplace/Yukawa/Helm."""
    c_src = np.zeros((4, 4, 4), dtype=np.float64)
    c_src[0, 0, 0] = 1.0
    c_src[1, 0, 0] = 0.3
    c_src[0, 1, 0] = -0.2
    c_src[0, 0, 2] = 0.15

    theta = 0.35
    dom = make_halfspace_domain(normal=(1.0, 0.0, 0.0), offset=theta)
    tgts = np.array([[2.2, 0.25, -0.15], [-1.7, -0.3, 0.4]], dtype=np.float64)

    t1, w1 = _cached_leggauss(14)
    xg = 0.5 * theta * (t1 + 1.0)
    wx = 0.5 * theta * w1
    yg = 0.5 * t1
    wy = 0.5 * w1
    x_g, y_g, z_g = np.meshgrid(xg, yg, yg, indexing="ij")
    pts_ex = np.stack([x_g.ravel(), y_g.ravel(), z_g.ravel()], axis=1)
    w_ex = (wx[:, None, None] * wy[None, :, None] * wy[None, None, :]).ravel()
    s_ex = np.column_stack(
        [2.0 * (pts_ex[:, 0] - 0.5), 2.0 * pts_ex[:, 1], 2.0 * pts_ex[:, 2]]
    )
    f_ex = _eval_monomial_3d(c_src, s_ex)

    inv_4pi = 1.0 / (4.0 * math.pi)
    ref_list = []
    for xt in tgts:
        r = np.linalg.norm(xt[None, :] - pts_ex, axis=1)
        if kernel == "laplace":
            g = -inv_4pi / r
        elif kernel == "yukawa":
            g = -inv_4pi * np.exp(-param * r) / r
        else:
            g = -inv_4pi * np.exp(1j * param * r) / r
        ref_list.append(np.sum(g * f_ex * w_ex))
    ref = np.asarray(ref_list)

    pot, chosen, _ = cut_cell_volume_potential_dual_switch(
        tgts,
        (0.5, 0.0, 0.0),
        1.0,
        dom,
        c_src,
        kernel=kernel,
        k_or_kappa=param,
        route="dual_switch",
        quad_order=12,
    )
    assert chosen == "interior"
    err = float(np.max(np.abs(pot - ref)) / np.max(np.abs(ref)))
    assert err < 1e-13, f"{kernel} cut-cell volume potential err={err:.3e}"


@pytest.mark.parametrize(
    ("kernel", "param"),
    [("laplace", 0.0), ("yukawa", 1.5), ("helmholtz", 1.5)],
)
def test_multi_kernel_intrinsic_bie_ball_torus_wavy(
    kernel: str, param: float
) -> None:
    """Verify multi-kernel intrinsic BIE accuracy on Ball, Torus, and Wavy Torus."""
    src_ext = np.array([3.2, -2.1, 1.8], dtype=np.float64)

    def u_exact_hom(pts: np.ndarray) -> np.ndarray:
        r = np.linalg.norm(pts - src_ext[None, :], axis=1)
        if kernel == "laplace":
            return 1.0 / r
        if kernel == "yukawa":
            return np.exp(-param * r) / r
        return np.exp(1j * param * r) / r

    cases = (
        (
            make_ball_domain(1.0),
            16,
            np.array([[0.1, -0.2, 0.3], [0.5, 0.3, -0.4]]),
            1e-10,
        ),
        (
            make_torus_domain(1.0, 0.35),
            36,
            np.array([[0.97, 0.19, 0.07], [-0.73, 0.71, -0.09]]),
            1e-10,
        ),
        (
            make_wavy_torus_domain(1.0, 0.35, 0.05, 3, 2),
            42,
            np.array([[0.97, 0.19, 0.07], [-0.73, 0.71, -0.09]]),
            1e-9,
        ),
    )
    for dom, b_ord, tgts, tol in cases:
        op = build_intrinsic_bie_operator(dom, kernel, param, bie_order=b_ord)
        g_vals = u_exact_hom(op.boundary_points)
        sol, res = op.solve_and_evaluate(g_vals, tgts)
        ref = u_exact_hom(tgts)
        err = float(np.max(np.abs(sol - ref)) / np.max(np.abs(ref)))
        assert res < 1e-8
        assert err < tol, f"{dom.name} {kernel}: err={err:.3e} > {tol:.1e}"


def test_3d_dirichlet_bvp_sub_1e_minus_10_accuracy() -> None:
    """Verify end-to-end 3D Dirichlet BVP reaches < 1e-10 across kernels."""
    ball = make_ball_domain(1.0)
    tgts = np.array(
        [[0.0, 0.0, 0.0], [0.37, -0.29, 0.19], [0.58, 0.41, -0.23]], dtype=np.float64
    )
    alpha = 0.15
    wave = (0.4, 0.3, -0.2)
    u_ref, _, _ = _u_smooth_and_lap(tgts, alpha=alpha, wave=wave)

    # Laplace end-to-end 3D Dirichlet BVP on Ball (N=4, q=10) -> < 1e-11
    res = solve_cutcell_bvp_3d(
        ball,
        lambda p: _u_smooth_and_lap(p, alpha=alpha, wave=wave)[2],
        lambda p: _u_smooth_and_lap(p, alpha=alpha, wave=wave)[0],
        tgts,
        n_per_axis=4,
        degree=10,
        kernel="laplace",
        k_or_kappa=0.0,
        mode="fused_cap_bie",
        bie_order=9,
        quad_order=12,
        sinh_n_per=10,
    )
    err = float(np.max(np.abs(res.solution - u_ref)) / np.max(np.abs(u_ref)))
    assert res.max_condition_number < 300.0
    assert err < 1e-10, f"Ball laplace BVP err={err:.3e}"

    # Verify extension_only BVP mode runs cleanly
    res_ext = solve_cutcell_bvp_3d(
        ball,
        lambda p: _u_smooth_and_lap(p, alpha=alpha, wave=wave)[2],
        lambda p: _u_smooth_and_lap(p, alpha=alpha, wave=wave)[0],
        tgts,
        n_per_axis=4,
        degree=6,
        mode="extension_only",
        bie_order=8,
        quad_order=10,
        sinh_n_per=10,
    )
    err_ext = float(np.max(np.abs(res_ext.solution - u_ref)) / np.max(np.abs(u_ref)))
    assert err_ext < 1e-4


def test_work_and_storage_overhead_accounting() -> None:
    """Verify FLOP/storage overhead separates incremental BVP vs exact volume."""
    for dom in (
        make_ball_domain(1.0),
        make_torus_domain(1.0, 0.35),
        make_wavy_torus_domain(1.0, 0.35, 0.05, 3, 2),
    ):
        oh_ext_16 = estimate_cutcell_work_overhead(dom, 16, 8, mode="extension_only")
        oh_ext_32 = estimate_cutcell_work_overhead(dom, 32, 8, mode="extension_only")
        oh_vol_16 = estimate_cutcell_work_overhead(dom, 16, 8, mode="exact_volume")
        oh_vol_32 = estimate_cutcell_work_overhead(dom, 32, 8, mode="exact_volume")

        assert oh_ext_16.curved_cap_layer_flops == 0
        assert oh_ext_32.work_ratio < 1.02
        assert oh_ext_32.work_ratio <= oh_ext_16.work_ratio

        assert oh_vol_16.curved_cap_layer_flops > 0
        assert oh_vol_32.curved_cap_layer_flops > 0
        assert oh_vol_32.work_ratio < oh_vol_16.work_ratio
        assert oh_vol_32.work_ratio > oh_ext_32.work_ratio
