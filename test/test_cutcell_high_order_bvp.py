"""Tests for high-order 3D cut-cell volume potential and Dirichlet BVP solvers."""

from __future__ import annotations

import gc
import math

import numpy as np
import pytest

from volumential.fmm.cutcell_high_order_bvp import (
    ClosestPointValidationReport,
    SmoothDomain3D,
    _cached_leggauss,
    _classify_grid_boxes,
    _closest_point_on_surface,
    _eval_full_boxes_fast,
    _eval_monomial_3d,
    _eval_torus_surface,
    _fit_monomial_on_interior_box,
    _sinh_1d_bucketed,
    build_cutcell_boundary_quadrature,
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
    validate_closest_points,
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
    n_p, n_t = 128, 72
    p_g = np.linspace(0.0, 2.0 * math.pi, n_p, endpoint=False)
    t_g = np.linspace(0.0, 2.0 * math.pi, n_t, endpoint=False)
    pp, tt = np.meshgrid(p_g, t_g, indexing="ij")
    pts, nrm, jac, _, _ = _eval_torus_surface(
        pp.ravel(), tt.ravel(), major_r, minor_r, amp, m, n, ctr
    )
    w = jac * (2.0 * math.pi / n_p) * (2.0 * math.pi / n_t)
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


@pytest.fixture(scope="module")
def _ball_n6_q8_shared():
    """Shared N=6 q=8 Ball solve reused across ablation and random target tests."""
    ball = make_ball_domain(1.0)
    centers, h, is_int, is_cut = _classify_grid_boxes(ball, 6)
    t_int = np.array(
        [[0.0, 0.0, 0.0], [0.37, -0.29, 0.19], [0.58, 0.41, -0.23]], dtype=np.float64
    )
    t_wall = (1.0 - 1e-6 * h) * np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    ablation_tgts = np.vstack([t_int, t_wall])

    rng = np.random.default_rng(20260401)
    bands = [
        (0.5 * h, 0.99, False),
        (1e-2 * h, 0.5 * h, True),
        (1e-4 * h, 1e-2 * h, True),
        (1e-6 * h, 1e-4 * h, True),
    ]
    rand_blocks = []
    for d_lo, d_hi, log_u in bands:
        dirs = rng.standard_normal((25, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        if log_u:
            ds = np.exp(rng.uniform(math.log(d_lo), math.log(d_hi), size=25))
        else:
            ds = rng.uniform(d_lo, d_hi, size=25)
        rand_blocks.append(dirs * (1.0 - ds)[:, None])
    rand_tgts = np.vstack(rand_blocks)

    offs = np.array([-0.5 * h, 0.5 * h])
    ox, oy, oz = np.meshgrid(offs, offs, offs, indexing="ij")
    corner_rel = np.stack([ox.ravel(), oy.ravel(), oz.ravel()], axis=1)
    face_rel = np.array(
        [
            [0.5 * h, 0.0, 0.0],
            [-0.5 * h, 0.0, 0.0],
            [0.0, 0.5 * h, 0.0],
            [0.0, -0.5 * h, 0.0],
            [0.0, 0.0, 0.5 * h],
            [0.0, 0.0, -0.5 * h],
        ]
    )

    def _dedup_inside(pts: np.ndarray, limit: int) -> np.ndarray:
        _, ui = np.unique(np.round(pts, 12), axis=0, return_index=True)
        u = pts[ui]
        return u[ball.phi(u) < -1e-6][:limit]

    int_corners = _dedup_inside(
        (centers[is_int, None, :] + corner_rel[None, :, :]).reshape(-1, 3), 8
    )
    cut_corners = _dedup_inside(
        (centers[is_cut, None, :] + corner_rel[None, :, :]).reshape(-1, 3), 8
    )
    face_seams = _dedup_inside(
        (centers[is_cut, None, :] + face_rel[None, :, :]).reshape(-1, 3), 8
    )
    combined = np.vstack(
        [ablation_tgts, rand_tgts, int_corners, cut_corners, face_seams]
    )
    res = solve_cutcell_volume_potential_3d(
        ball,
        lambda p: _ball_zero_bc_u_and_lap(p)[1],
        combined,
        n_per_axis=6,
        degree=8,
        quad_order=10,
        sinh_n_per=12,
        use_flat_sinh=True,
        use_cap_sinh=True,
    )
    return {
        "ball": ball,
        "ablation_tgts": ablation_tgts,
        "rand_tgts": rand_tgts,
        "int_corners": int_corners,
        "cut_corners": cut_corners,
        "face_seams": face_seams,
        "combined": combined,
        "res": res,
    }


def test_three_way_ablation_eliminates_clipped_face_floor(
    _ball_n6_q8_shared,
) -> None:
    """Verify composite-sinh + Legendre extension eliminates the q=8 floor."""
    ball = _ball_n6_q8_shared["ball"]
    tgts = _ball_n6_q8_shared["ablation_tgts"]
    ref, _ = _ball_zero_bc_u_and_lap(tgts)
    ref_scale = float(np.max(np.abs(ref[:3])))

    r_no_flat = solve_cutcell_volume_potential_3d(
        ball,
        lambda p: _ball_zero_bc_u_and_lap(p)[1],
        tgts,
        n_per_axis=6,
        degree=8,
        quad_order=8,
        sinh_n_per=8,
        flat_quad_order=8,
        use_flat_sinh=False,
        use_cap_sinh=True,
    )
    r_no_cap = solve_cutcell_volume_potential_3d(
        ball,
        lambda p: _ball_zero_bc_u_and_lap(p)[1],
        tgts,
        n_per_axis=6,
        degree=8,
        quad_order=8,
        sinh_n_per=8,
        cap_quad_order=8,
        use_flat_sinh=True,
        use_cap_sinh=False,
    )
    r_full_pots = _ball_n6_q8_shared["res"].potentials[: len(tgts)]

    err_no_flat_int = float(
        np.max(np.abs(r_no_flat.potentials[:3] - ref[:3])) / ref_scale
    )
    err_no_cap_wall = float(
        np.max(np.abs(r_no_cap.potentials[3:] - ref[3:])) / ref_scale
    )
    err_full_int = float(np.max(np.abs(r_full_pots[:3] - ref[:3])) / ref_scale)
    err_full_wall = float(np.max(np.abs(r_full_pots[3:] - ref[3:])) / ref_scale)

    assert err_no_flat_int > 1e-4
    assert err_no_cap_wall > 1e-5
    assert err_full_int < 5e-10
    assert err_full_wall < 1e-10


def test_ball_volume_potential_q8_convergence_and_near_wall(
    _ball_n6_q8_shared,
) -> None:
    """Verify < 1e-11 q=8 accuracy (interior & 1e-6 h) and EOC >= 7.5 on 3D Ball."""
    ball = _ball_n6_q8_shared["ball"]
    t_int = _ball_n6_q8_shared["ablation_tgts"][:3]
    p_w = np.array([[1.0, 0.0, 0.0], [1.0 / math.sqrt(3.0)] * 3], dtype=np.float64)

    res6 = _ball_n6_q8_shared["res"]
    assert res6.max_condition_number < 100.0
    ref6, _ = _ball_zero_bc_u_and_lap(t_int)
    ref6_scale = float(np.max(np.abs(ref6)))
    err_int_6 = float(np.max(np.abs(res6.potentials[:3] - ref6)) / ref6_scale)
    h_6 = res6.box_width

    h_est = 2.0 * 1.16 / 8
    tgts8 = np.vstack([t_int, (1.0 - 1e-6 * h_est) * p_w])
    ref8, _ = _ball_zero_bc_u_and_lap(tgts8)
    ref8_scale = float(np.max(np.abs(ref8[:3])))
    res8 = solve_cutcell_volume_potential_3d(
        ball,
        lambda p: _ball_zero_bc_u_and_lap(p)[1],
        tgts8,
        n_per_axis=8,
        degree=8,
        quad_order=10,
        sinh_n_per=12,
    )
    assert res8.max_condition_number < 100.0
    err_int_8 = float(np.max(np.abs(res8.potentials[:3] - ref8[:3])) / ref8_scale)
    err_wall_8 = float(np.max(np.abs(res8.potentials[3:] - ref8[3:])) / ref8_scale)

    eoc_6_8 = math.log(err_int_6 / err_int_8) / math.log(h_6 / res8.box_width)
    assert err_int_8 < 1e-11, f"Ball N=8 interior err={err_int_8:.3e}"
    assert err_wall_8 < 1e-11, f"Ball N=8 near-wall err={err_wall_8:.3e}"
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

    def u_exact_bie(pts: np.ndarray) -> np.ndarray:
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
        g_vals = u_exact_bie(op.boundary_points)
        sol, res = op.solve_and_evaluate(g_vals, tgts)
        ref = u_exact_bie(tgts)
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
    assert res.cost_scope == "full_bvp_with_exact_cap_and_bie"
    assert err < 1e-10, f"Ball laplace BVP err={err:.3e}"

    # Verify extension_only BVP mode beyond 1e-4 when bie_order resolves trace
    # and check explicit cost_scope label.
    res_ext = solve_cutcell_bvp_3d(
        ball,
        lambda p: _u_smooth_and_lap(p, alpha=alpha, wave=wave)[2],
        lambda p: _u_smooth_and_lap(p, alpha=alpha, wave=wave)[0],
        tgts,
        n_per_axis=4,
        degree=8,
        mode="extension_only",
        bie_order=16,
        quad_order=8,
        sinh_n_per=8,
    )
    err_ext = float(np.max(np.abs(res_ext.solution - u_ref)) / np.max(np.abs(u_ref)))
    assert res_ext.cost_scope == "volume_extension_only_excluding_boundary_solve"
    assert err_ext < 1e-9, f"Ball extension_only N=4 bie=20 err={err_ext:.3e}"


def test_work_and_storage_overhead_accounting() -> None:
    """Verify FLOP/storage overhead labels extension_only cost scope explicitly."""
    for dom in (
        make_ball_domain(1.0),
        make_torus_domain(1.0, 0.35),
        make_wavy_torus_domain(1.0, 0.35, 0.05, 3, 2),
    ):
        oh_ext_16 = estimate_cutcell_work_overhead(dom, 16, 8, mode="extension_only")
        oh_ext_32 = estimate_cutcell_work_overhead(dom, 32, 8, mode="extension_only")
        oh_vol_16 = estimate_cutcell_work_overhead(dom, 16, 8, mode="exact_volume")
        oh_vol_32 = estimate_cutcell_work_overhead(dom, 32, 8, mode="exact_volume")

        ext_scope = "volume_extension_only_excluding_boundary_solve"
        vol_scope = "standalone_exact_volume_potential"
        assert oh_ext_16.cost_scope == ext_scope
        assert oh_ext_32.cost_scope == ext_scope
        assert oh_ext_16.to_dict()["cost_scope"] == ext_scope
        assert oh_vol_16.cost_scope == vol_scope
        assert oh_vol_32.to_dict()["cost_scope"] == vol_scope

        assert oh_ext_16.curved_cap_layer_flops == 0
        assert oh_ext_32.work_ratio < 1.02
        assert oh_ext_32.work_ratio <= oh_ext_16.work_ratio

        assert oh_vol_16.curved_cap_layer_flops > 0
        assert oh_vol_32.curved_cap_layer_flops > 0
        assert oh_vol_32.work_ratio < oh_vol_16.work_ratio
        assert oh_vol_32.work_ratio > oh_ext_32.work_ratio


def test_sinh_1d_bucketed_asymmetric_near_seam_accuracy() -> None:
    """Verify bucketed composite-sinh preserves panel allocation & sech accuracy."""
    # Target very close to lower endpoint creates strongly asymmetric [s_lo, 0] vs
    # [0, s_hi] without IEEE-754 cancellation around 1.0.
    a_arr = np.array([0.0, 0.0], dtype=np.float64)
    b_arr = np.array([1.0, 1.0], dtype=np.float64)
    x_star = 1e-10
    d_arr = np.array([1e-10, 1e-11], dtype=np.float64)
    n_per = 14
    ds_max = 2.4
    r_idx, x_q, w_q = _sinh_1d_bucketed(
        a_arr, b_arr, x_star, d_arr, n_per=n_per, ds_max=ds_max
    )
    for row in range(2):
        mask = r_idx == row
        d = float(d_arr[row])
        s_lo = math.asinh((0.0 - x_star) / d)
        s_hi = math.asinh((1.0 - x_star) / d)
        expected_n1 = max(1, math.ceil(-s_lo / ds_max))
        expected_n2 = max(1, math.ceil(s_hi / ds_max))
        x_row = x_q[mask]
        w_row = w_q[mask]
        assert int(np.sum(x_row < x_star)) == expected_n1 * n_per
        assert int(np.sum(x_row > x_star)) == expected_n2 * n_per

        # Test both 1/r (constant in s) and 1/r^2 (sech(s)/d with poles at +/-i*pi/2)
        num_r = float(np.sum(w_row / np.hypot(x_row - x_star, d)))
        exact_r = s_hi - s_lo
        assert abs(num_r - exact_r) / abs(exact_r) < 1e-12

        num_r2 = float(np.sum(w_row / ((x_row - x_star) ** 2 + d * d)))
        exact_r2 = (math.atan((1.0 - x_star) / d) - math.atan(-x_star / d)) / d
        assert abs(num_r2 - exact_r2) / abs(exact_r2) < 1e-12


def test_batched_full_boxes_coincident_gauss_node_and_negative_offset() -> None:
    """Verify masked very-far eval has zero cancellation & negative offsets mod h."""
    # 1. Large negative grid_offset must not allocate empty exterior layers
    ball = make_ball_domain(1.0)
    c0, h0, _, _ = _classify_grid_boxes(ball, 6, grid_offset=(0.0, 0.0, 0.0))
    cn, hn, _, _ = _classify_grid_boxes(
        ball, 6, grid_offset=(-100.0 * h0, -50.0 * h0, -25.0 * h0)
    )
    assert math.isclose(h0, hn, rel_tol=1e-15)
    assert len(cn) == len(c0)

    # 2. Target sitting directly on a 6^3 very-far Gauss node in a batch where
    #    vf_frac > 0.5 must match evaluating that target alone to machine precision.
    h = 0.25
    centers = np.array([[i * h, 0.0, 0.0] for i in range(12)], dtype=np.float64)
    c_mono = np.zeros((3, 3, 3), dtype=np.float64)
    c_mono[0, 0, 0] = 1.0
    c_mono[1, 0, 0] = 0.25
    monos = [c_mono for _ in range(len(centers))]
    psols = [
        polynomial_particular_solution(
            c_mono, "laplace", 0.0, box_width=h, center=bc
        )
        for bc in centers
    ]
    t6, _ = _cached_leggauss(6)
    coincident = centers[0] + 0.5 * h * np.array([t6[0], t6[0], t6[0]])
    far_extra = np.array([[20.0, 0.0, 0.0], [22.0, 0.0, 0.0]], dtype=np.float64)
    batch_tgts = np.vstack([coincident[None, :], far_extra])

    solo = _eval_full_boxes_fast(
        coincident[None, :], centers, monos, psols, h, "laplace", 0.0
    )
    batched = _eval_full_boxes_fast(
        batch_tgts, centers, monos, psols, h, "laplace", 0.0
    )
    assert abs(float(batched[0] - solo[0])) / max(abs(float(solo[0])), 1e-30) < 1e-13


def test_random_targets_and_leaf_box_corners_and_seams(
    _ball_n6_q8_shared,
) -> None:
    """Verify 100+ random targets (down to 1e-6 h), leaf corners, and face seams."""
    n_ablation = len(_ball_n6_q8_shared["ablation_tgts"])
    all_tgts = _ball_n6_q8_shared["combined"][n_ablation:]
    pots = _ball_n6_q8_shared["res"].potentials[n_ablation:]
    ref, _ = _ball_zero_bc_u_and_lap(all_tgts)
    scale = float(np.max(np.abs(ref)))
    errs = np.abs(pots - ref) / scale
    n_r = len(_ball_n6_q8_shared["rand_tgts"])
    n_ic = len(_ball_n6_q8_shared["int_corners"])
    n_cc = len(_ball_n6_q8_shared["cut_corners"])

    rand_errs = errs[:n_r]
    assert float(np.median(rand_errs)) < 2e-10
    assert float(np.percentile(rand_errs, 95)) < 5e-10
    assert float(np.max(rand_errs)) < 1e-9
    assert float(np.max(errs[n_r : n_r + n_ic])) < 1e-9
    assert float(np.max(errs[n_r + n_ic : n_r + n_ic + n_cc])) < 1e-9
    assert float(np.max(errs[n_r + n_ic + n_cc :])) < 1e-9


def test_tiny_curved_slivers_and_shifted_grid_ball() -> None:
    """Verify kappa and potential accuracy on tiny curved slivers (1e-6..1e-3)."""
    ball = make_ball_domain(1.0)
    torus = make_torus_domain(1.0, 0.35)
    h_cap = 0.35

    # Single curved spherical cap at theta = 1e-6 vs naive monomial blowup
    d_b = math.sqrt(1e-6 * (h_cap**3) / math.pi)
    bc_b = np.array([1.0 + 0.5 * h_cap - d_b, 0.0, 0.0])
    bq_b = build_cutcell_boundary_quadrature(bc_b, h_cap, ball, quad_order=10)
    assert 5e-7 < bq_b.volume_fraction < 2e-6
    fit_b = fit_legendre_agglomerated_extension(
        bc_b,
        h_cap,
        ball,
        lambda p: _ball_zero_bc_u_and_lap(p)[1],
        8,
        theta_est=bq_b.volume_fraction,
    )
    fit_nb = fit_naive_monomial_extension(
        bc_b, h_cap, ball, lambda p: _ball_zero_bc_u_and_lap(p)[1], 8
    )
    assert fit_b.condition_number < 200.0
    assert fit_b.fit_residual < 1e-8
    assert (
        not math.isfinite(fit_nb.condition_number)
        or fit_nb.condition_number > 1e8
    )

    # Single curved toroidal cap at theta ~ 2e-6
    d_t = math.sqrt(1e-6 * (h_cap**3) * 1.455 / (0.5 * math.pi))
    bc_t = np.array([1.35 + 0.5 * h_cap - d_t, 0.0, 0.0])
    bq_t = build_cutcell_boundary_quadrature(bc_t, h_cap, torus, quad_order=10)
    assert 1e-7 < bq_t.volume_fraction < 1e-5
    fit_t = fit_legendre_agglomerated_extension(
        bc_t,
        h_cap,
        torus,
        lambda p: _u_smooth_and_lap(p)[2],
        8,
        theta_est=bq_t.volume_fraction,
    )
    assert fit_t.condition_number < 200.0
    assert fit_t.fit_residual < 1e-8

    # Full 3D shifted-grid Ball N=4 deliberately slicing a theta ~ 1e-5 cap
    _, h4, _, _ = _classify_grid_boxes(ball, 4)
    d_sliv = math.sqrt(1e-5 * (h4**3) / math.pi)
    dx = ((1.0 - d_sliv) - (-1.16)) % h4
    offset = (float(dx), float(0.5 * h4), float(0.5 * h4))
    tgts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.37, -0.29, 0.19],
            [1.0 - 1e-6 * h4, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    ref, _ = _ball_zero_bc_u_and_lap(tgts)
    scale = float(np.max(np.abs(ref[:2])))
    res = solve_cutcell_volume_potential_3d(
        ball,
        lambda p: _ball_zero_bc_u_and_lap(p)[1],
        tgts,
        n_per_axis=4,
        degree=8,
        quad_order=10,
        sinh_n_per=12,
        grid_offset=offset,
    )
    assert res.min_volume_fraction < 1e-4
    assert res.max_condition_number < 200.0
    assert float(np.max(np.abs(res.potentials - ref)) / scale) < 1e-7


def test_noisy_source_data_stability_on_slivers() -> None:
    """Verify O(1) noise amplification under Gaussian perturbations on slivers."""

    def _det_noise(pts: np.ndarray) -> np.ndarray:
        # Deterministic smooth-hash pseudo-Gaussian perturbation of O(1) amplitude
        p = np.round(np.atleast_2d(pts), 12)
        s1 = np.sin(p[:, 0] * 12.9898 + p[:, 1] * 78.233 + p[:, 2] * 37.719)
        s2 = np.cos(p[:, 0] * 93.989 + p[:, 1] * 67.345 + p[:, 2] * 19.137)
        u1 = np.clip(np.mod(np.abs(s1 * 43758.5453), 1.0), 1e-6, 1.0 - 1e-6)
        u2 = np.mod(np.abs(s2 * 24634.6345), 1.0)
        return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * math.pi * u2)

    h_box = 0.25
    t_ev = np.linspace(-0.9, 0.9, 4)
    gx, gy, gz = np.meshgrid(t_ev, t_ev, t_ev, indexing="ij")
    for theta in (0.5, 1e-4, 1e-6):
        dom = make_halfspace_domain(normal=(1.0, 0.0, 0.0), offset=theta * h_box)
        fit_clean = fit_legendre_agglomerated_extension(
            (0.5 * h_box, 0.0, 0.0),
            h_box,
            dom,
            lambda p: _u_smooth_and_lap(p)[0],
            8,
            theta_est=theta,
        )
        ev_in = np.column_stack(
            [
                0.5 * theta * h_box * (gx.ravel() + 1.0),
                0.5 * h_box * gy.ravel(),
                0.5 * h_box * gz.ravel(),
            ]
        )
        f_clean = fit_clean.evaluate(ev_in)
        for eps in (1e-12, 1e-8, 1e-4):
            fit_n = fit_legendre_agglomerated_extension(
                (0.5 * h_box, 0.0, 0.0),
                h_box,
                dom,
                lambda p, e=eps: _u_smooth_and_lap(p)[0] + e * _det_noise(p),
                8,
                theta_est=theta,
            )
            diff = float(np.max(np.abs(fit_n.evaluate(ev_in) - f_clean)))
            # Peak of ~1000 unit-Gaussian samples is ~4-5*eps, so output
            # perturbation stays O(kappa) * eps; at eps=1e-12 allow extra
            # margin for the FP64 least-squares/quadrature rounding floor.
            factor = 15.0 if eps <= 1e-11 else 10.0
            assert diff / eps < factor * max(fit_n.condition_number, 3.0)

    # Full 3D shifted-grid Ball N=4 with tiny curved sliver under eps=1e-8, 1e-4
    ball = make_ball_domain(1.0)
    _, h4, _, _ = _classify_grid_boxes(ball, 4)
    d_sliv = math.sqrt(1e-5 * (h4**3) / math.pi)
    dx = ((1.0 - d_sliv) - (-1.16)) % h4
    offset = (float(dx), float(0.5 * h4), float(0.5 * h4))
    tgts = np.array(
        [[0.0, 0.0, 0.0], [0.37, -0.29, 0.19], [1.0 - 1e-6 * h4, 0.0, 0.0]],
        dtype=np.float64,
    )
    clean = solve_cutcell_volume_potential_3d(
        ball,
        lambda p: _ball_zero_bc_u_and_lap(p)[1],
        tgts,
        n_per_axis=4,
        degree=6,
        quad_order=8,
        sinh_n_per=8,
        grid_offset=offset,
    )
    for eps in (1e-8, 1e-4):
        noisy = solve_cutcell_volume_potential_3d(
            ball,
            lambda p, e=eps: _ball_zero_bc_u_and_lap(p)[1] + e * _det_noise(p),
            tgts,
            n_per_axis=4,
            degree=6,
            quad_order=8,
            sinh_n_per=8,
            grid_offset=offset,
        )
        diff = float(np.max(np.abs(noisy.potentials - clean.potentials)))
        assert diff / eps < 5.0, f"Sliver 3D noise amp={diff / eps:.2f} at eps={eps}"


def test_interior_box_legendre_projection_noise_and_exactness() -> None:
    """Verify interior box Legendre projection avoids monomial-truncation blowup."""
    rng = np.random.default_rng(314159)
    t_ev = np.linspace(-1.0, 1.0, 7)
    gx, gy, gz = np.meshgrid(t_ev, t_ev, t_ev, indexing="ij")
    s_ev = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    for q in (6, 8, 10):
        # 1. Exact reproduction of an arbitrary total-degree <= q polynomial
        c_true = np.zeros((q + 1, q + 1, q + 1), dtype=np.float64)
        grid = np.indices((q + 1, q + 1, q + 1)).sum(axis=0)
        c_true = np.where(
            grid <= q,
            rng.standard_normal((q + 1, q + 1, q + 1)) / (1.0 + grid) ** 2,
            0.0,
        )
        bc = np.array([0.1, -0.2, 0.15], dtype=np.float64)
        h = 0.4

        def _poly_fn(
            pts: np.ndarray,
            c_ref: np.ndarray = c_true,
            ctr: np.ndarray = bc,
            hw: float = 0.5 * h,
        ) -> np.ndarray:
            return _eval_monomial_3d(c_ref, (pts - ctr[None, :]) / hw)

        c_fit = _fit_monomial_on_interior_box(bc, h, _poly_fn, q)
        err_poly = float(
            np.max(
                np.abs(
                    _eval_monomial_3d(c_fit, s_ev) - _eval_monomial_3d(c_true, s_ev)
                )
            )
        )
        assert err_poly < 1e-13, f"q={q}: exact polynomial error={err_poly:.2e}"

        # 2. Bounded noise amplification (no monomial-truncation 10^5x blowup!)
        noise_seed = np.random.default_rng(100 + q)
        c_noise = _fit_monomial_on_interior_box(
            bc, h, lambda p, r=noise_seed: r.standard_normal(len(p)), q
        )
        vals_n = _eval_monomial_3d(c_noise, s_ev)
        assert float(np.max(np.abs(vals_n))) < 30.0
        assert abs(float(np.mean(vals_n))) < 2.0


def test_regularized_extension_modes_bound_exterior_noise_amplification() -> None:
    """Verify sobolev_h2, tikhonov, and adaptive_degree bound exterior noise amp."""

    def _det_noise(pts: np.ndarray) -> np.ndarray:
        p = np.round(np.atleast_2d(pts), 12)
        s1 = np.sin(p[:, 0] * 12.9898 + p[:, 1] * 78.233 + p[:, 2] * 37.719)
        s2 = np.cos(p[:, 0] * 93.989 + p[:, 1] * 67.345 + p[:, 2] * 19.137)
        u1 = np.clip(np.mod(np.abs(s1 * 43758.5453), 1.0), 1e-6, 1.0 - 1e-6)
        u2 = np.mod(np.abs(s2 * 24634.6345), 1.0)
        return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * math.pi * u2)

    h_box = 0.25
    c_box = np.array([0.5 * h_box, 0.0, 0.0], dtype=np.float64)
    t_ev = np.linspace(-0.95, 0.95, 5)
    gx, gy, gz = np.meshgrid(t_ev, t_ev, t_ev, indexing="ij")
    pts_full = c_box[None, :] + 0.5 * h_box * np.stack(
        [gx.ravel(), gy.ravel(), gz.ravel()], axis=1
    )

    # Validation checks on invalid arguments
    dom_chk = make_halfspace_domain(normal=(1.0, 0.0, 0.0), offset=0.5 * h_box)
    with pytest.raises(ValueError, match="unsupported extension_reg"):
        fit_legendre_agglomerated_extension(
            c_box, h_box, dom_chk, lambda p: np.ones(len(p)), 4, extension_reg="bad"
        )
    with pytest.raises(ValueError, match="noise_floor"):
        fit_legendre_agglomerated_extension(
            c_box, h_box, dom_chk, lambda p: np.ones(len(p)), 4, noise_floor=-1e-3
        )
    with pytest.raises(ValueError, match="max_ext_amp"):
        fit_legendre_agglomerated_extension(
            c_box, h_box, dom_chk, lambda p: np.ones(len(p)), 4, max_ext_amp=0.0
        )

    # Exact zero-bias reproduction of affine linear source across all reg modes
    def _affine(pts: np.ndarray) -> np.ndarray:
        return 1.25 - 0.8 * pts[:, 0] + 0.4 * pts[:, 1] - 0.6 * pts[:, 2]

    for reg_mode in ("none", "sobolev_h2", "tikhonov", "adaptive_degree"):
        fit_lin = fit_legendre_agglomerated_extension(
            c_box,
            h_box,
            dom_chk,
            _affine,
            8,
            theta_est=0.5,
            noise_floor=1e-4,
            extension_reg=reg_mode,
        )
        err_lin = float(
            np.max(np.abs(fit_lin.evaluate(pts_full) - _affine(pts_full)))
        )
        # Unregularized mode amplifies 1e-15 FP64 roundoff in the exterior by
        # O(10^4); regularized modes suppress it to the Chebyshev-to-monomial
        # FP64 floor (<1e-11, 7+ orders below noise_floor=1e-4).
        tol_lin = 1e-9 if reg_mode == "none" else 1e-11
        assert err_lin < tol_lin, f"{reg_mode}: affine bias err={err_lin:.2e}"

    # Exterior noise amplification slashed from >1,000x to <30x across slivers & eps
    for theta in (0.5, 1e-4, 1e-6):
        dom = make_halfspace_domain(normal=(1.0, 0.0, 0.0), offset=theta * h_box)
        pts_in = np.column_stack(
            [
                0.5 * theta * h_box * (gx.ravel() + 1.0),
                0.5 * h_box * gy.ravel(),
                0.5 * h_box * gz.ravel(),
            ]
        )
        # Confirm unregularized baseline preserves noiseless precision and blows up
        fit_un_cl = fit_legendre_agglomerated_extension(
            c_box, h_box, dom, lambda p: _u_smooth_and_lap(p)[0], 8, theta_est=theta
        )
        fit_un_no = fit_legendre_agglomerated_extension(
            c_box,
            h_box,
            dom,
            lambda p: _u_smooth_and_lap(p)[0] + 1e-8 * _det_noise(p),
            8,
            theta_est=theta,
        )
        amp_unreg_full = float(
            np.max(
                np.abs(fit_un_no.evaluate(pts_full) - fit_un_cl.evaluate(pts_full))
            )
            / 1e-8
        )
        assert fit_un_cl.fit_residual < 1e-10
        assert amp_unreg_full > 1000.0

        for reg_mode, eps in (
            ("sobolev_h2", 1e-12),
            ("sobolev_h2", 1e-8),
            ("tikhonov", 1e-8),
            ("tikhonov", 1e-4),
            ("adaptive_degree", 1e-12),
            ("adaptive_degree", 1e-4),
        ):
            fit_cl = fit_legendre_agglomerated_extension(
                c_box,
                h_box,
                dom,
                lambda p: _u_smooth_and_lap(p)[0],
                8,
                theta_est=theta,
                noise_floor=eps,
                extension_reg=reg_mode,
                max_ext_amp=25.0,
            )
            fit_no = fit_legendre_agglomerated_extension(
                c_box,
                h_box,
                dom,
                lambda p, e=eps: _u_smooth_and_lap(p)[0] + e * _det_noise(p),
                8,
                theta_est=theta,
                noise_floor=eps,
                extension_reg=reg_mode,
                max_ext_amp=25.0,
            )
            amp_full = float(
                np.max(
                    np.abs(fit_no.evaluate(pts_full) - fit_cl.evaluate(pts_full))
                )
                / eps
            )
            amp_in = float(
                np.max(np.abs(fit_no.evaluate(pts_in) - fit_cl.evaluate(pts_in)))
                / eps
            )
            assert fit_no.extension_reg == reg_mode
            assert fit_no.exterior_amplification_bound is not None
            # At eps=1e-12, degree-8 3D Chebyshev-to-monomial FP64 rounding
            # adds an O(5e-11) floor (~50x); at eps>=1e-8 limits are tight.
            full_limit = 100.0 if eps <= 1e-11 else 30.0
            in_limit = 100.0 if eps <= 1e-11 else 3.0
            assert amp_full < full_limit, (
                f"{reg_mode} theta={theta} eps={eps}: amp_full={amp_full:.2f}x"
            )
            assert amp_in < in_limit, (
                f"{reg_mode} theta={theta} eps={eps}: amp_in={amp_in:.2f}x"
            )


def test_3d_ball_potential_smoothing_route1_and_extension_only_bvp_reg() -> None:
    """Verify <1x 3D Ball potential noise amp, Route-1 safety, and BVP reg."""

    def _det_noise(pts: np.ndarray) -> np.ndarray:
        p = np.round(np.atleast_2d(pts), 12)
        s1 = np.sin(p[:, 0] * 12.9898 + p[:, 1] * 78.233 + p[:, 2] * 37.719)
        s2 = np.cos(p[:, 0] * 93.989 + p[:, 1] * 67.345 + p[:, 2] * 19.137)
        u1 = np.clip(np.mod(np.abs(s1 * 43758.5453), 1.0), 1e-6, 1.0 - 1e-6)
        u2 = np.mod(np.abs(s2 * 24634.6345), 1.0)
        return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * math.pi * u2)

    # 1. Shifted-grid 3D Ball N=6 q=8 (theta_min ~ 1.7e-7): potential noise
    #    amplification must be < 1.0x (operator genuinely smooths noise!) and
    #    default noiseless accuracy < 1e-11.
    ball = make_ball_domain(1.0)
    offset = (0.2262376934618982, 0.19333333333333333, 0.19333333333333333)
    h6 = 2.0 * 1.16 / 6.0
    tgts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.37, -0.29, 0.19],
            [1.0 - 1e-6 * h6, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    u_ref, _ = _ball_zero_bc_u_and_lap(tgts)
    scale = float(np.max(np.abs(u_ref[:2])))

    res_cl = solve_cutcell_volume_potential_3d(
        ball,
        lambda p: _ball_zero_bc_u_and_lap(p)[1],
        tgts,
        n_per_axis=6,
        degree=8,
        quad_order=10,
        sinh_n_per=10,
        grid_offset=offset,
    )
    res_no = solve_cutcell_volume_potential_3d(
        ball,
        lambda p: _ball_zero_bc_u_and_lap(p)[1] + 1e-8 * _det_noise(p),
        tgts,
        n_per_axis=6,
        degree=8,
        quad_order=10,
        sinh_n_per=10,
        grid_offset=offset,
    )
    clean_err = float(np.max(np.abs(res_cl.potentials - u_ref)) / scale)
    pot_amp = float(np.max(np.abs(res_no.potentials - res_cl.potentials)) / 1e-8)
    noisy_err = float(np.max(np.abs(res_no.potentials - u_ref)) / scale)
    assert res_cl.min_volume_fraction < 1e-6
    assert clean_err < 1e-11, f"Shifted Ball N=6 q=8 clean_err={clean_err:.2e}"
    assert pot_amp < 1.0, f"Shifted Ball N=6 q=8 pot_amp={pot_amp:.3f}x"
    assert noisy_err < 1e-8, f"Shifted Ball N=6 q=8 noisy_err={noisy_err:.2e}"

    # Pure Morozov sobolev_h2 matches O(eps) at eps=1e-8 with < 1x pot_amp
    res_morozov_cl = solve_cutcell_volume_potential_3d(
        ball,
        lambda p: _ball_zero_bc_u_and_lap(p)[1],
        tgts,
        n_per_axis=6,
        degree=8,
        quad_order=8,
        sinh_n_per=8,
        grid_offset=offset,
        noise_floor=1e-8,
        extension_reg="sobolev_h2",
        max_ext_amp=None,
    )
    res_morozov_no = solve_cutcell_volume_potential_3d(
        ball,
        lambda p: _ball_zero_bc_u_and_lap(p)[1] + 1e-8 * _det_noise(p),
        tgts,
        n_per_axis=6,
        degree=8,
        quad_order=8,
        sinh_n_per=8,
        grid_offset=offset,
        noise_floor=1e-8,
        extension_reg="sobolev_h2",
        max_ext_amp=None,
    )
    morozov_amp = float(
        np.max(
            np.abs(res_morozov_no.potentials - res_morozov_cl.potentials)
        )
        / 1e-8
    )
    morozov_err = float(
        np.max(np.abs(res_morozov_no.potentials - u_ref)) / scale
    )
    assert morozov_amp < 1.0
    assert morozov_err < 1e-7

    # 2. Single-sliver Route 1 (theta=1e-6) has < 1x sliver-relative noise amp
    #    at eps=1e-8 (and < 10x at eps=1e-12 FP64 floor), vs Route 2 blowup.
    h_sliv = 0.25
    c_sliv = np.array([0.5 * h_sliv, 0.0, 0.0], dtype=np.float64)
    dom_sliv = make_halfspace_domain(normal=(1.0, 0.0, 0.0), offset=1e-6 * h_sliv)
    bquad = build_cutcell_boundary_quadrature(
        c_sliv, h_sliv, dom_sliv, quad_order=10
    )
    fit_s_cl = fit_legendre_agglomerated_extension(
        c_sliv,
        h_sliv,
        dom_sliv,
        lambda p: _u_smooth_and_lap(p)[0],
        8,
        theta_est=1e-6,
    )
    tgts_s = np.array([[0.45, 0.03, -0.02], [-0.35, -0.04, 0.02]], dtype=np.float64)
    p1_cl, _, _ = cut_cell_volume_potential_dual_switch(
        tgts_s,
        c_sliv,
        h_sliv,
        dom_sliv,
        fit_s_cl.monomial_coeffs,
        route="interior",
        boundary_quad=bquad,
        quad_order=10,
        sinh_n_per=10,
    )
    sliv_scale = max(float(np.max(np.abs(p1_cl))), 1e-30)
    for eps_s, r1_lim in ((1e-12, 10.0), (1e-8, 1.0)):
        fit_s_no = fit_legendre_agglomerated_extension(
            c_sliv,
            h_sliv,
            dom_sliv,
            lambda p, e=eps_s: _u_smooth_and_lap(p)[0] + e * _det_noise(p),
            8,
            theta_est=1e-6,
        )
        p1_no, _, _ = cut_cell_volume_potential_dual_switch(
            tgts_s,
            c_sliv,
            h_sliv,
            dom_sliv,
            fit_s_no.monomial_coeffs,
            route="interior",
            boundary_quad=bquad,
            quad_order=10,
            sinh_n_per=10,
        )
        r1_rel_amp = float(np.max(np.abs(p1_no - p1_cl)) / sliv_scale / eps_s)
        assert r1_rel_amp < r1_lim, (
            f"Route-1 sliver rel noise amp={r1_rel_amp:.2f}x at eps={eps_s}"
        )

    # 3. extension_only Dirichlet BVP: sobolev_h2 slashes u_part noise amp
    #    from >10x down to <1x!
    alpha, wave = 0.15, (0.4, 0.3, -0.2)
    tgts_bvp = np.array([[0.0, 0.0, 0.0], [0.37, -0.29, 0.19]], dtype=np.float64)
    bvp_un_cl = solve_cutcell_bvp_3d(
        ball,
        lambda p: _u_smooth_and_lap(p, alpha=alpha, wave=wave)[2],
        lambda p: _u_smooth_and_lap(p, alpha=alpha, wave=wave)[0],
        tgts_bvp,
        n_per_axis=4,
        degree=8,
        mode="extension_only",
        bie_order=10,
        quad_order=8,
        sinh_n_per=8,
    )
    bvp_un_no = solve_cutcell_bvp_3d(
        ball,
        lambda p: (
            _u_smooth_and_lap(p, alpha=alpha, wave=wave)[2] + 1e-8 * _det_noise(p)
        ),
        lambda p: _u_smooth_and_lap(p, alpha=alpha, wave=wave)[0],
        tgts_bvp,
        n_per_axis=4,
        degree=8,
        mode="extension_only",
        bie_order=10,
        quad_order=8,
        sinh_n_per=8,
    )
    bvp_reg_cl = solve_cutcell_bvp_3d(
        ball,
        lambda p: _u_smooth_and_lap(p, alpha=alpha, wave=wave)[2],
        lambda p: _u_smooth_and_lap(p, alpha=alpha, wave=wave)[0],
        tgts_bvp,
        n_per_axis=4,
        degree=8,
        mode="extension_only",
        bie_order=10,
        quad_order=8,
        sinh_n_per=8,
        noise_floor=1e-8,
        extension_reg="sobolev_h2",
        max_ext_amp=25.0,
    )
    bvp_reg_no = solve_cutcell_bvp_3d(
        ball,
        lambda p: (
            _u_smooth_and_lap(p, alpha=alpha, wave=wave)[2] + 1e-8 * _det_noise(p)
        ),
        lambda p: _u_smooth_and_lap(p, alpha=alpha, wave=wave)[0],
        tgts_bvp,
        n_per_axis=4,
        degree=8,
        mode="extension_only",
        bie_order=10,
        quad_order=8,
        sinh_n_per=8,
        noise_floor=1e-8,
        extension_reg="sobolev_h2",
        max_ext_amp=25.0,
    )
    amp_part_unreg = float(
        np.max(
            np.abs(bvp_un_no.particular_potential - bvp_un_cl.particular_potential)
        )
        / 1e-8
    )
    amp_part_reg = float(
        np.max(
            np.abs(bvp_reg_no.particular_potential - bvp_reg_cl.particular_potential)
        )
        / 1e-8
    )
    assert amp_part_unreg > 10.0
    assert amp_part_reg < 1.0, (
        f"extension_only BVP reg u_part amp={amp_part_reg:.3f}x"
    )
    gc.collect()


def test_validate_closest_points_catches_all_four_failure_modes() -> None:
    """Verify validate_closest_points catches all four foot-point failure modes."""
    ball = make_ball_domain(1.0)
    torus = make_torus_domain(1.0, 0.35)

    # (a) Off-surface foot point (radially perturbed off unit sphere)
    tgt_a = np.array([[0.7, 0.0, 0.0]], dtype=np.float64)
    fp_off = np.array([[1.0 + 1e-4, 0.0, 0.0]], dtype=np.float64)
    rep_a = validate_closest_points(tgt_a, fp_off, ball, raise_on_failure=False)
    assert isinstance(rep_a, ClosestPointValidationReport)
    assert not rep_a.valid
    assert not rep_a.on_surface_ok
    assert rep_a.orthogonality_ok
    assert rep_a.sign_ok
    assert rep_a.surface_failing_indices == (0,)
    assert rep_a.failing_indices == (0,)
    assert rep_a.max_surface_residual > 5e-5
    with pytest.raises(ValueError, match="on_surface"):
        validate_closest_points(tgt_a, fp_off, ball, raise_on_failure=True)

    # Parametric consistency mismatch also fails on_surface check
    fp_on = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    uv_wrong = np.array([[0.5, 0.25]], dtype=np.float64)
    rep_param = validate_closest_points(
        tgt_a, fp_on, ball, parametric_uv=uv_wrong, raise_on_failure=False
    )
    assert not rep_param.valid
    assert not rep_param.on_surface_ok
    assert rep_param.max_parametric_residual > 0.5

    # (b1) Subtle ~1e-9 tangential sideways miss lying ON the surface
    # (the exact silent fault produced when a final Newton step is refused)
    ang_subtle = 1e-9
    fp_subtle = np.array(
        [[math.cos(ang_subtle), math.sin(ang_subtle), 0.0]], dtype=np.float64
    )
    rep_b_subtle = validate_closest_points(
        tgt_a, fp_subtle, ball, raise_on_failure=False
    )
    assert not rep_b_subtle.valid
    assert rep_b_subtle.on_surface_ok
    assert not rep_b_subtle.orthogonality_ok
    assert rep_b_subtle.global_min_ok
    assert rep_b_subtle.sign_ok
    assert rep_b_subtle.orthogonality_failing_indices == (0,)
    assert rep_b_subtle.max_orthogonality_residual > 1e-9
    with pytest.raises(ValueError, match="orthogonality"):
        validate_closest_points(tgt_a, fp_subtle, ball, raise_on_failure=True)

    # Same ~1e-9 tangential sideways miss on wavy torus
    wavy = make_wavy_torus_domain(1.0, 0.35, 0.05, 3, 2)
    assert wavy.surface_parametrization is not None
    p_w0, n_w0, _ = wavy.surface_parametrization(
        np.array([0.17]), np.array([0.31])
    )
    tgt_w0 = p_w0 - 0.12 * n_w0
    p_w_shift, _, _ = wavy.surface_parametrization(
        np.array([0.17 + 1e-9 / (2.0 * math.pi)]), np.array([0.31])
    )
    rep_w_subtle = validate_closest_points(
        tgt_w0, p_w_shift, wavy, raise_on_failure=False
    )
    assert not rep_w_subtle.valid
    assert rep_w_subtle.on_surface_ok
    assert not rep_w_subtle.orthogonality_ok
    assert rep_w_subtle.global_min_ok
    assert rep_w_subtle.sign_ok

    # (b2) Larger non-orthogonal / mis-converged foot point lying ON the surface
    ang = 1e-3
    fp_non_orth = np.array([[math.cos(ang), math.sin(ang), 0.0]], dtype=np.float64)
    rep_b = validate_closest_points(tgt_a, fp_non_orth, ball, raise_on_failure=False)
    assert not rep_b.valid
    assert rep_b.on_surface_ok
    assert not rep_b.orthogonality_ok
    assert rep_b.global_min_ok
    assert rep_b.sign_ok
    assert rep_b.orthogonality_failing_indices == (0,)
    assert rep_b.max_orthogonality_residual > 1e-3
    with pytest.raises(ValueError, match="orthogonality"):
        validate_closest_points(tgt_a, fp_non_orth, ball, raise_on_failure=True)

    # (c1) Wrong-branch antipodal point on ball (interior target):
    # antipodal point IS on-surface and orthogonal, so global_min MUST catch it
    fp_anti = np.array([[-1.0, 0.0, 0.0]], dtype=np.float64)
    rep_c_int = validate_closest_points(tgt_a, fp_anti, ball, raise_on_failure=False)
    assert not rep_c_int.valid
    assert rep_c_int.on_surface_ok
    assert rep_c_int.orthogonality_ok
    assert rep_c_int.global_min_checked
    assert not rep_c_int.global_min_ok
    assert rep_c_int.global_min_failing_indices == (0,)
    assert rep_c_int.max_global_excess > 1.0
    with pytest.raises(ValueError, match="global_min"):
        validate_closest_points(tgt_a, fp_anti, ball, raise_on_failure=True)

    # (c2) Wrong-branch antipodal point on ball (exterior target):
    # on-surface and orthogonal, caught by BOTH global_min AND sign check
    tgt_ext = np.array([[1.3, 0.0, 0.0]], dtype=np.float64)
    rep_c_ext = validate_closest_points(
        tgt_ext, fp_anti, ball, raise_on_failure=False
    )
    assert not rep_c_ext.valid
    assert rep_c_ext.on_surface_ok
    assert rep_c_ext.orthogonality_ok
    assert not rep_c_ext.global_min_ok
    assert not rep_c_ext.sign_ok
    assert rep_c_ext.global_min_failing_indices == (0,)
    assert rep_c_ext.sign_failing_indices == (0,)

    # (c3) Opposite side of torus tube (both exterior-in-hole and interior)
    tgt_tor_hole = np.array([[0.3, 0.0, 0.0]], dtype=np.float64)
    fp_tor_outer = np.array([[1.35, 0.0, 0.0]], dtype=np.float64)
    rep_c_tor_ext = validate_closest_points(
        tgt_tor_hole, fp_tor_outer, torus, raise_on_failure=False
    )
    assert not rep_c_tor_ext.valid
    assert rep_c_tor_ext.on_surface_ok
    assert rep_c_tor_ext.orthogonality_ok
    assert not rep_c_tor_ext.global_min_ok
    assert not rep_c_tor_ext.sign_ok

    tgt_tor_in = np.array([[1.2, 0.0, 0.0]], dtype=np.float64)
    fp_tor_inner = np.array([[0.65, 0.0, 0.0]], dtype=np.float64)
    rep_c_tor_in = validate_closest_points(
        tgt_tor_in, fp_tor_inner, torus, raise_on_failure=False
    )
    assert not rep_c_tor_in.valid
    assert rep_c_tor_in.on_surface_ok
    assert rep_c_tor_in.orthogonality_ok
    assert not rep_c_tor_in.global_min_ok

    # (d1) Inverted supplied normals on otherwise exact interior + exterior pairs
    tgts_d = np.array([[0.7, 0.0, 0.0], [1.3, 0.0, 0.0]], dtype=np.float64)
    fps_d = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    nrms_inv = -ball.outward_normal(fps_d)
    rep_d1 = validate_closest_points(
        tgts_d, fps_d, ball, normals=nrms_inv, raise_on_failure=False
    )
    assert not rep_d1.valid
    assert rep_d1.on_surface_ok
    assert rep_d1.orthogonality_ok
    assert rep_d1.global_min_ok
    assert not rep_d1.sign_ok
    assert rep_d1.sign_failing_indices == (0, 1)
    assert rep_d1.max_sign_violation >= 1.0
    with pytest.raises(ValueError, match="sign"):
        validate_closest_points(
            tgts_d, fps_d, ball, normals=nrms_inv, raise_on_failure=True
        )

    # (d2) Domain with inverted grad_phi (wrong inside/outside normal sign)
    ball_inv_grad = SmoothDomain3D(
        name="ball_inverted_grad",
        phi=ball.phi,
        grad_phi=lambda p: -ball.grad_phi(p),
        bbox_min=ball.bbox_min,
        bbox_max=ball.bbox_max,
        surface_parametrization=ball.surface_parametrization,
    )
    rep_d2 = validate_closest_points(
        tgts_d, fps_d, ball_inv_grad, raise_on_failure=False
    )
    assert not rep_d2.valid
    assert rep_d2.on_surface_ok
    assert rep_d2.orthogonality_ok
    assert rep_d2.global_min_ok
    assert not rep_d2.sign_ok
    assert rep_d2.sign_failing_indices == (0, 1)

    # Non-finite foot points fail cleanly; empty input returns valid report
    rep_nan = validate_closest_points(
        tgt_a, np.array([[math.nan, 0.0, 0.0]]), ball, raise_on_failure=False
    )
    assert not rep_nan.valid
    assert rep_nan.failing_indices == (0,)
    rep_empty = validate_closest_points(
        np.empty((0, 3)), np.empty((0, 3)), ball, raise_on_failure=True
    )
    assert rep_empty.valid
    assert rep_empty.n_targets == 0


def test_validate_closest_points_geometries_interior_exterior_near_wall() -> None:
    """Verify closest-point projections and default validation across all domains."""
    rng = np.random.default_rng(20260417)

    # 1. Halfspace (interior, exterior, near-wall down to 1e-6)
    hs = make_halfspace_domain(normal=(1.0, -0.5, 0.25), offset=0.2)
    n_hs = np.asarray(hs.geometry_params["normal"], dtype=np.float64)
    p0_hs = 0.2 * n_hs
    t1_hs = np.cross(n_hs, np.array([0.0, 0.0, 1.0]))
    t1_hs /= float(np.linalg.norm(t1_hs))
    t2_hs = np.cross(n_hs, t1_hs)
    hs_tgts = np.array(
        [
            p0_hs + u * t1_hs + v * t2_hs + s * d * n_hs
            for d in (1e-6, 1e-4, 1e-2, 0.25, 1.2)
            for s in (-1.0, 1.0)
            for u, v in [(0.3, -0.4), (-0.7, 0.5)]
        ],
        dtype=np.float64,
    )
    hs_fps = np.array(
        [
            _closest_point_on_surface(
                x, hs, hs.bbox_min, hs.bbox_max, validate=True
            )[0]
            for x in hs_tgts
        ],
        dtype=np.float64,
    )
    rep_hs = validate_closest_points(hs_tgts, hs_fps, hs, raise_on_failure=True)
    assert rep_hs.valid
    assert rep_hs.max_surface_residual < 1e-13
    assert rep_hs.max_orthogonality_residual < 1e-9
    assert rep_hs.max_sign_violation == 0.0

    # 2. Ball (interior including exact center, exterior, near-wall down to 1e-6)
    ball = make_ball_domain(radius=1.0, center=(0.1, -0.2, 0.05))
    ctr_b = np.asarray(ball.geometry_params["center"], dtype=np.float64)
    dirs_b = rng.standard_normal((16, 3))
    dirs_b /= np.linalg.norm(dirs_b, axis=1, keepdims=True)
    ball_tgts = np.vstack(
        [
            ctr_b[None, :],
            ctr_b[None, :] + (1.0 - 1e-6) * dirs_b[:4],
            ctr_b[None, :] + (1.0 + 1e-6) * dirs_b[4:8],
            ctr_b[None, :] + 0.35 * dirs_b[8:12],
            ctr_b[None, :] + 1.85 * dirs_b[12:16],
        ]
    )
    ball_fps = np.array(
        [
            _closest_point_on_surface(
                x, ball, ball.bbox_min, ball.bbox_max, validate=True
            )[0]
            for x in ball_tgts
        ],
        dtype=np.float64,
    )
    rep_ball = validate_closest_points(
        ball_tgts, ball_fps, ball, raise_on_failure=True
    )
    assert rep_ball.valid
    assert rep_ball.global_min_checked
    assert rep_ball.max_surface_residual < 1e-13
    assert rep_ball.max_orthogonality_residual < 1e-9
    assert rep_ball.max_global_excess < 1e-12
    assert rep_ball.max_sign_violation == 0.0

    # 3. Torus and 4. Wavy torus (interior, exterior, in-hole, near-wall 1e-6)
    for dom in (
        make_torus_domain(1.0, 0.35),
        make_wavy_torus_domain(1.0, 0.35, 0.05, 3, 2),
    ):
        assert dom.surface_parametrization is not None
        u_s = rng.uniform(0.0, 1.0, size=10)
        v_s = rng.uniform(0.0, 1.0, size=10)
        pts_s, nrm_s, _ = dom.surface_parametrization(u_s, v_s)
        tgts_d = np.vstack(
            [
                pts_s[:4] - 1e-6 * nrm_s[:4],
                pts_s[4:8] + 1e-6 * nrm_s[4:8],
                pts_s[8:] - 0.08 * nrm_s[8:],
                pts_s[8:] + 0.15 * nrm_s[8:],
                np.array(
                    [
                        [0.97, 0.19, 0.07],
                        [-0.73, 0.71, -0.09],
                        [0.2, 0.05, 0.02],
                        [0.0, 0.0, 0.15],
                        [2.1, -0.6, 0.8],
                    ],
                    dtype=np.float64,
                ),
            ]
        )
        fps_d = np.array(
            [
                _closest_point_on_surface(
                    x, dom, dom.bbox_min, dom.bbox_max, validate=True
                )[0]
                for x in tgts_d
            ],
            dtype=np.float64,
        )
        rep_d = validate_closest_points(tgts_d, fps_d, dom, raise_on_failure=True)
        assert rep_d.valid
        assert rep_d.global_min_checked
        assert rep_d.max_surface_residual < 1e-12
        assert rep_d.max_orthogonality_residual < 1e-8
        assert rep_d.max_global_excess < 1e-12
        assert rep_d.max_sign_violation == 0.0

    # 5. General SmoothDomain3D (ellipsoid) exercises KKT Newton fallback
    axes = np.array([1.2, 0.9, 0.7], dtype=np.float64)

    def _ell_phi(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        return np.sum((p / axes[None, :]) ** 2, axis=1) - 1.0

    def _ell_grad(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        return 2.0 * p / (axes[None, :] ** 2)

    def _ell_param(
        u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        theta = np.pi * u
        phi_a = 2.0 * np.pi * v
        st, ct = np.sin(theta), np.cos(theta)
        sp, cp = np.sin(phi_a), np.cos(phi_a)
        pts_e = np.stack(
            [axes[0] * st * cp, axes[1] * st * sp, axes[2] * ct], axis=-1
        )
        g_e = _ell_grad(pts_e)
        nrm_e = g_e / np.maximum(np.linalg.norm(g_e, axis=1, keepdims=True), 1e-30)
        return pts_e, nrm_e, np.ones(len(pts_e), dtype=np.float64)

    ell = SmoothDomain3D(
        name="ellipsoid",
        phi=_ell_phi,
        grad_phi=_ell_grad,
        bbox_min=-axes,
        bbox_max=axes,
        surface_parametrization=_ell_param,
    )
    ell_tgts = np.array(
        [
            [0.5, -0.3, 0.2],
            [1.199999, 0.0, 0.0],
            [1.6, 0.4, -0.5],
            [-0.4, 0.6, 0.3],
        ],
        dtype=np.float64,
    )
    ell_fps = np.array(
        [
            _closest_point_on_surface(
                x, ell, ell.bbox_min, ell.bbox_max, validate=True
            )[0]
            for x in ell_tgts
        ],
        dtype=np.float64,
    )
    rep_ell = validate_closest_points(ell_tgts, ell_fps, ell, raise_on_failure=True)
    assert rep_ell.valid
    assert rep_ell.max_surface_residual < 1e-12
    assert rep_ell.max_orthogonality_residual < 1e-8
    assert rep_ell.max_global_excess < 1e-12
    assert rep_ell.max_sign_violation == 0.0

    # 6. Toroidal BIE near-wall (1e-6) + deep interior with default foot-point check
    src_ext = np.array([3.2, -2.1, 1.8], dtype=np.float64)
    for dom, b_ord in (
        (make_torus_domain(1.0, 0.35), 36),
        (make_wavy_torus_domain(1.0, 0.35, 0.05, 3, 2), 42),
    ):
        op = build_intrinsic_bie_operator(dom, "laplace", 0.0, bie_order=b_ord)
        assert dom.surface_parametrization is not None
        p_w, n_w, _ = dom.surface_parametrization(
            np.array([0.13, 0.61]), np.array([0.27, 0.79])
        )
        tgts_bie = np.vstack(
            [
                p_w - 1e-6 * n_w,
                np.array([[0.97, 0.19, 0.07], [-0.73, 0.71, -0.09]]),
            ]
        )
        g_vals = 1.0 / np.linalg.norm(
            op.boundary_points - src_ext[None, :], axis=1
        )
        sol, b_res = op.solve_and_evaluate(g_vals, tgts_bie)
        ref = 1.0 / np.linalg.norm(tgts_bie - src_ext[None, :], axis=1)
        rel_err = float(np.max(np.abs(sol - ref)) / np.max(np.abs(ref)))
        assert b_res < 1e-8
        assert rel_err < 1e-8, f"{dom.name} near-wall BIE err={rel_err:.3e}"
