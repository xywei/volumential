# SPDX-License-Identifier: MIT
"""Regression tests for 3D curved cut-cell quadrature, extension, and BIE solvers."""

from __future__ import annotations

import dataclasses
import math
import warnings

import numpy as np
import pytest

from volumential.fmm.cutcell_high_order_bvp import (
    SmoothDomain3D,
    _classify_grid_boxes,
    _closest_point_on_surface,
    _eval_monomial_3d,
    _resolve_cutcell_quadrature_orders,
    _toroidal_duffy_config,
    build_cutcell_boundary_quadrature,
    build_intrinsic_bie_operator,
    fit_legendre_agglomerated_extension,
    make_ball_domain,
    make_torus_domain,
    make_wavy_torus_domain,
    solve_cutcell_bvp_3d,
    solve_cutcell_volume_potential_3d,
)


def test_toroidal_bie_evaluation_switch_continuity_between_nodes() -> None:
    """Toroidal BIE evaluation stays accurate across the 0.15*r_min switch."""
    pole = np.array([2.2, -1.4, 1.2], dtype=np.float64)

    def u_harm(pts: np.ndarray) -> np.ndarray:
        return 1.0 / np.linalg.norm(pts - pole[None, :], axis=1)

    for dom in (
        make_torus_domain(1.0, 0.35),
        make_wavy_torus_domain(1.0, 0.35, 0.05, 3, 2),
    ):
        assert dom.surface_parametrization is not None
        op = build_intrinsic_bie_operator(dom)
        y_surf, n_surf, _ = dom.surface_parametrization(
            np.array([0.8144]), np.array([0.0])
        )
        g_vals = u_harm(op.boundary_points)
        for depth_frac in (0.149, 0.151, 0.2, 0.3, 0.4, 0.9):
            x_tgt = y_surf - depth_frac * 0.35 * n_surf
            v_eval, b_res = op.solve_and_evaluate(g_vals, x_tgt)
            err = float(np.abs(v_eval[0] - u_harm(x_tgt)[0]))
            assert b_res < 1e-12
            assert err < 1e-10, (
                f"{dom.name} depth/r={depth_frac}: err={err:.2e}"
            )


def test_toroidal_bie_thin_and_fat_torus_auto_duffy_and_inner_hole() -> None:
    """Auto duffy_order and inner-hole resolution handle thin and fat tori."""
    pole = np.array([2.2, -1.4, 1.2], dtype=np.float64)

    def u_harm(pts: np.ndarray) -> np.ndarray:
        return 1.0 / np.linalg.norm(pts - pole[None, :], axis=1)

    rng = np.random.default_rng(9)
    uv = rng.uniform(0.0, 1.0, size=(8, 2))

    # Thin tori (r/R = 0.12, 0.20), wavy torus near wall, and fat torus (r/R = 0.80)
    cases = (
        (make_torus_domain(1.0, 0.12), 0.12, 0.1, 1e-9),
        (make_torus_domain(1.0, 0.20), 0.20, 0.1, 1e-12),
        (make_wavy_torus_domain(1.0, 0.35, 0.05, 3, 2), 0.35, 0.001, 1e-10),
        (make_torus_domain(1.0, 0.80), 0.80, 0.1, 1e-10),
    )
    for dom, r_min, depth_frac, tol in cases:
        assert dom.surface_parametrization is not None
        y_s, n_s, _ = dom.surface_parametrization(uv[:, 0], uv[:, 1])
        x_t = y_s - depth_frac * r_min * n_s
        op = build_intrinsic_bie_operator(dom, duffy_order="auto")
        g_vals = u_harm(op.boundary_points)
        v_eval, b_res = op.solve_and_evaluate(g_vals, x_t)
        err = float(np.max(np.abs(v_eval - u_harm(x_t))))
        assert b_res < 1e-12
        assert op.gauss_identity_error < 1e-10, (
            f"{dom.name} r={r_min}: gauss_err={op.gauss_identity_error:.2e}"
        )
        assert err < tol, f"{dom.name} r={r_min}: err={err:.2e} > {tol:.1e}"

    # Verify duffy_order arg and gauss_identity_error field on solve_cutcell_bvp_3d
    torus_thin = make_torus_domain(1.0, 0.20)
    tgt_thin = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.05]], dtype=np.float64)
    res_bvp = solve_cutcell_bvp_3d(
        torus_thin,
        lambda pts: np.zeros(len(pts), dtype=np.float64),
        u_harm,
        tgt_thin,
        n_per_axis=6,
        degree=4,
        mode="extension_only",
        bie_order=24,
        duffy_order="auto",
        quad_order=8,
        sinh_n_per=8,
    )
    assert res_bvp.gauss_identity_error < 1e-10
    assert float(np.max(np.abs(res_bvp.solution - u_harm(tgt_thin)))) < 1e-8


def test_small_grazing_cap_area_divergence_and_potential() -> None:
    """Small grazing caps (1e-7 h .. 1e-3 h) are captured with zero defect."""
    dom = make_torus_domain(1.0, 0.35)
    h_box = 0.3915

    for t_frac in (1e-3, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 1e-7):
        c_out = np.array(
            [1.35 - t_frac * h_box + 0.5 * h_box, 0.19 * h_box, 0.07 * h_box],
            dtype=np.float64,
        )
        c_in = c_out - np.array([h_box, 0.0, 0.0], dtype=np.float64)
        bq_out = build_cutcell_boundary_quadrature(c_out, h_box, dom, quad_order=12)
        bq_in = build_cutcell_boundary_quadrature(c_in, h_box, dom, quad_order=12)

        cap_area = float(np.sum(bq_out.cap_weights))
        expected = 2.0 * math.pi * t_frac * h_box * math.sqrt(0.35 * 1.35)
        assert abs(cap_area - expected) / expected < 1e-2, (
            f"t={t_frac:.0e}: cap_area={cap_area:.3e} vs expected={expected:.3e}"
        )
        assert bq_out.divergence_defect < 1e-12
        assert bq_in.divergence_defect < 1e-12

    # Potential invariance across grazing grid shifts (t = 1e-6, 1e-5, 3e-5 vs 0.03)
    k_vec = np.array([0.7, 0.5, -0.4], dtype=np.float64)

    def src_fn(pts: np.ndarray) -> np.ndarray:
        return np.cos(pts @ k_vec)

    p_eq = np.array([1.35, 0.0, 0.0], dtype=np.float64)
    span = 2.7
    h_grid = 1.16 * span / 8.0
    tgts = np.vstack(
        [
            p_eq
            + h_grid
            * np.array(
                [
                    (-0.02, 0.01, 0.0),
                    (-0.05, 0.0, 0.02),
                    (-0.1, 0.03, 0.0),
                ],
                dtype=np.float64,
            ),
            np.array([[-1.0, 0.1, 0.1], [0.7, 0.7, 0.0]], dtype=np.float64),
        ]
    )

    def eval_shift(t_val: float) -> np.ndarray:
        off = np.mod(
            p_eq
            - np.array([t_val, 0.31, 0.43]) * h_grid
            - (dom.bbox_min - 0.08 * span),
            h_grid,
        )
        return solve_cutcell_volume_potential_3d(
            dom,
            src_fn,
            tgts,
            n_per_axis=8,
            quad_order=12,
            sinh_n_per=14,
            grid_offset=off,
        ).potentials

    v_ref = eval_shift(0.03)
    scale = float(np.max(np.abs(v_ref)))
    for t_val in (1e-6, 1e-5, 3e-5):
        rel_diff = float(np.max(np.abs(eval_shift(t_val) - v_ref)) / scale)
        assert rel_diff < 1e-10, f"grazing potential shift t={t_val}: {rel_diff:.2e}"


def test_fallback_host_nearer_fit_and_distant_warning() -> None:
    """Thin-tube extension avoids distant extrapolation and warns on fallback."""
    w_scale = 1.0 / 1.16 / 1.4
    dom = make_wavy_torus_domain(w_scale, 0.35 * w_scale, 0.05 * w_scale, 3, 2)
    k_vec = 6.0 * np.array([2.0, -1.0, 2.0], dtype=np.float64) / 3.0

    def src_fn(pts: np.ndarray) -> np.ndarray:
        return np.cos(pts @ k_vec + 0.4)

    off = (0.008693431766893578, 0.24651331023762602, 0.07686136836541874)
    centers, h_box, is_int, is_cut = _classify_grid_boxes(dom, 8, grid_offset=off)
    g1 = (np.arange(12, dtype=np.float64) + 0.5) / 12.0 - 0.5
    gx, gy, gz = np.meshgrid(g1, g1, g1, indexing="ij")
    grid_rel = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    max_misfit = 0.0
    worst_misfit_host_dist_h = 0.0
    for bc in centers[is_cut]:
        theta = build_cutcell_boundary_quadrature(
            bc, h_box, dom, quad_order=10
        ).volume_fraction
        pts_b = bc[None, :] + h_box * grid_rel
        in_mask = dom.phi(pts_b) < 0.0
        if not (1e-15 < theta < 1.0 - 1e-15) or not np.any(in_mask):
            continue
        fit = fit_legendre_agglomerated_extension(
            bc,
            h_box,
            dom,
            src_fn,
            8,
            theta_est=theta,
            interior_box_centers=centers[is_int],
        )
        misfit = float(
            np.max(
                np.abs(
                    _eval_monomial_3d(fit.monomial_coeffs, 2.0 * grid_rel[in_mask])
                    - src_fn(pts_b[in_mask])
                )
            )
        )
        if misfit > max_misfit:
            max_misfit = misfit
            worst_misfit_host_dist_h = float(
                np.linalg.norm(fit.host_center - bc) / h_box
            )

    assert max_misfit < 1e-4, f"max thin-tube misfit={max_misfit:.2e}"
    assert worst_misfit_host_dist_h < 0.75, (
        f"worst-misfit host dist={worst_misfit_host_dist_h:.2f} h"
    )

    # Distant host_agglomeration fallback must emit a UserWarning when
    # extrapolating a non-trivial oscillatory source, but stay silent on a
    # constant source where extrapolation error is machine zero.
    thin_torus = make_torus_domain(1.0, 0.18)
    c_t, h_t, is_int_t, is_cut_t = _classify_grid_boxes(thin_torus, 6)
    with pytest.warns(UserWarning, match="distant host_agglomeration"):
        for bc_t in c_t[is_cut_t]:
            fit_t = fit_legendre_agglomerated_extension(
                bc_t,
                h_t,
                thin_torus,
                lambda pts: np.cos(8.0 * pts[:, 0]),
                8,
                interior_box_centers=c_t[is_int_t],
            )
            if (
                fit_t.strategy == "host_agglomeration"
                and float(np.linalg.norm(fit_t.host_center - bc_t) / h_t) > 0.75
            ):
                break

    with warnings.catch_warnings(record=True) as caught_const:
        warnings.simplefilter("always")
        for bc_t in c_t[is_cut_t][:12]:
            fit_legendre_agglomerated_extension(
                bc_t,
                h_t,
                thin_torus,
                lambda pts: np.ones(len(pts), dtype=np.float64),
                8,
                interior_box_centers=c_t[is_int_t],
            )
    assert not any(
        "distant host_agglomeration" in str(w.message) for w in caught_const
    )


def test_bvp_default_mode_and_noise_regularization_in_fused_cap_bie() -> None:
    """Default BVP mode is fused_cap_bie and clean/fused runs are not degraded."""
    ball = make_ball_domain(1.0)
    w_vec = np.array([1.1, -0.7, 0.9], dtype=np.float64)

    def u_exact(pts: np.ndarray) -> np.ndarray:
        return np.sin(pts @ w_vec) + 0.3 * pts[:, 2] ** 2

    def f_src(pts: np.ndarray) -> np.ndarray:
        return -float(w_vec @ w_vec) * np.sin(pts @ w_vec) + 0.6

    rng = np.random.default_rng(1)
    dirs = rng.normal(size=(12, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    radii = np.repeat([0.5, 0.9, 0.97, 0.99], 3)
    tgts = dirs * radii[:, None]
    u_ref = u_exact(tgts)

    res_def = solve_cutcell_bvp_3d(
        ball,
        f_src,
        u_exact,
        tgts,
        n_per_axis=4,
        bie_order=12,
        quad_order=10,
        sinh_n_per=10,
    )
    assert res_def.mode == "fused_cap_bie"
    assert res_def.cost_scope == "full_bvp_with_exact_cap_and_bie"
    err_def = float(np.max(np.abs(res_def.solution - u_ref)))
    assert err_def < 1e-8, f"default BVP err={err_def:.2e}"
    assert res_def.bie_offnode_residual < 1e-8

    # Clean noise_floor=0.0 must match unregularized fit despite max_ext_amp=25.0
    fit_unreg = fit_legendre_agglomerated_extension(
        (0.25, 0.0, 0.0),
        0.5,
        ball,
        f_src,
        8,
        noise_floor=0.0,
        extension_reg="none",
    )
    for reg_mode in ("tikhonov", "sobolev_h2", "adaptive_degree"):
        fit_clean_reg = fit_legendre_agglomerated_extension(
            (0.25, 0.0, 0.0),
            0.5,
            ball,
            f_src,
            8,
            noise_floor=0.0,
            extension_reg=reg_mode,
            max_ext_amp=25.0,
        )
        assert fit_clean_reg.reg_lambda == 0.0
        assert np.allclose(
            fit_clean_reg.monomial_coeffs,
            fit_unreg.monomial_coeffs,
            rtol=1e-14,
            atol=1e-14,
        )

    # fused_cap_bie with exterior extension_reg warns and preserves clean accuracy
    for reg_mode in ("tikhonov", "sobolev_h2", "adaptive_degree"):
        with pytest.warns(UserWarning, match="bypassed in mode='fused_cap_bie'"):
            res_reg = solve_cutcell_bvp_3d(
                ball,
                f_src,
                u_exact,
                tgts,
                n_per_axis=4,
                bie_order=12,
                quad_order=10,
                sinh_n_per=10,
                mode="fused_cap_bie",
                extension_reg=reg_mode,
                noise_floor=1e-9,
            )
        err_reg = float(np.max(np.abs(res_reg.solution - u_ref)))
        assert err_reg < 1e-8, f"fused_cap_bie {reg_mode} err={err_reg:.2e}"
        assert np.allclose(
            res_reg.solution, res_def.solution, rtol=1e-14, atol=1e-14
        )


def test_bie_offnode_boundary_residual_detects_aliasing_and_quad_error() -> None:
    """Off-node midpoint residual detects errors missed by nodal solve residual."""
    pole = np.array([2.2, -1.4, 1.2], dtype=np.float64)

    def u_near_pole(pts: np.ndarray) -> np.ndarray:
        return 1.0 / np.linalg.norm(pts - pole[None, :], axis=1)

    # Under-resolved toroidal BIE: nodal solve residual is ~1e-15, off-node is large
    torus = make_torus_domain(1.0, 0.35)
    op_coarse = build_intrinsic_bie_operator(torus, bie_order=16, duffy_order=16)
    g_coarse = u_near_pole(op_coarse.boundary_points)
    g_off = u_near_pole(op_coarse.offnode_boundary_points)
    _, nodal_res = op_coarse.solve_and_evaluate(
        g_coarse, np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    )
    offnode_res = op_coarse.evaluate_offnode_residual(g_coarse, offnode_data=g_off)
    assert nodal_res < 1e-13
    assert offnode_res > 1e-4, f"expected large offnode_res, got {offnode_res:.2e}"

    # Well-resolved operator drives off-node residual down to machine precision
    op_fine = build_intrinsic_bie_operator(torus, bie_order=64, duffy_order="auto")
    g_fine = u_near_pole(op_fine.boundary_points)
    g_fine_off = u_near_pole(op_fine.offnode_boundary_points)
    offnode_fine = op_fine.evaluate_offnode_residual(
        g_fine, offnode_data=g_fine_off
    )
    assert offnode_fine < 1e-12


def test_no_nan_near_box_corners_and_sheared_torus_lattice() -> None:
    """Sub-ULP corner perturbations and general lattice targets produce zero NaNs."""
    ball = make_ball_domain(1.0)
    centers, h_box, is_int, _ = _classify_grid_boxes(ball, 6)
    corners = centers[is_int] + 0.5 * h_box
    rng = np.random.default_rng(0)
    tgts_c = np.vstack(
        [
            corners + eps * rng.choice([-1.0, 0.0, 1.0], size=corners.shape)
            for eps in (2e-16, 1e-15, 5e-15)
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res_c = solve_cutcell_volume_potential_3d(
            ball,
            lambda pts: np.ones(len(pts), dtype=np.float64),
            tgts_c,
            n_per_axis=6,
            quad_order=10,
            sinh_n_per=12,
        )
    assert np.all(np.isfinite(res_c.potentials))
    exact_c = np.sum(tgts_c * tgts_c, axis=1) / 6.0 - 0.5
    assert float(np.max(np.abs(res_c.potentials - exact_c))) < 1e-11

    # Sheared elliptic torus (general SmoothDomain3D without surface parametrization)
    a_x, b_y, r_maj, a_r, c_z, shear = 0.94, 0.80, 0.66, 0.26, 0.24, 0.35

    def phi_s(pts: np.ndarray) -> np.ndarray:
        rho = np.hypot(pts[:, 0] / a_x, pts[:, 1] / b_y)
        return ((rho - r_maj) / a_r) ** 2 + (
            (pts[:, 2] - shear * pts[:, 0] * pts[:, 1]) / c_z
        ) ** 2 - 1.0

    def grad_s(pts: np.ndarray) -> np.ndarray:
        rho = np.maximum(np.hypot(pts[:, 0] / a_x, pts[:, 1] / b_y), 1e-30)
        k_r = 2.0 * (rho - r_maj) / (a_r * a_r * rho)
        z_t = 2.0 * (pts[:, 2] - shear * pts[:, 0] * pts[:, 1]) / (c_z * c_z)
        return np.stack(
            [
                k_r * pts[:, 0] / (a_x * a_x) - z_t * shear * pts[:, 1],
                k_r * pts[:, 1] / (b_y * b_y) - z_t * shear * pts[:, 0],
                z_t,
            ],
            axis=1,
        )

    hi = np.array([a_x * (r_maj + a_r), b_y * (r_maj + a_r), c_z + 0.35], float)
    sheared = SmoothDomain3D(
        name="sheared", phi=phi_s, grad_phi=grad_s, bbox_min=-hi, bbox_max=hi
    )
    off_s = (0.13438555644523179, 0.1335372213403398, 0.18944553876806247)
    c_s, h_s, _, _ = _classify_grid_boxes(sheared, 6, grid_offset=off_s)
    idx_1d = np.arange(0.0, 8.0, 0.5)
    jx, jy, jz = np.meshgrid(idx_1d, idx_1d, idx_1d, indexing="ij")
    j_arr = np.stack([jx.ravel(), jy.ravel(), jz.ravel()], axis=1)
    lat_pts = c_s.min(axis=0)[None, :] - 0.5 * h_s + j_arr * h_s
    whole = np.all((j_arr % 1.0) == 0.0, axis=1)
    inside = sheared.phi(lat_pts) < 0.0
    pick_w = np.nonzero(whole & inside)[0][:20]
    pick_h = np.nonzero((~whole) & inside)[0][:20]
    tgts_s = lat_pts[np.concatenate([pick_w, pick_h])]
    res_s = solve_cutcell_volume_potential_3d(
        sheared,
        lambda pts: np.ones(len(pts), dtype=np.float64),
        tgts_s,
        n_per_axis=6,
        quad_order=10,
        sinh_n_per=10,
        grid_offset=off_s,
    )
    assert np.all(np.isfinite(res_s.potentials))


def test_thin_tube_adaptive_quadrature_order() -> None:
    """Thin curved tubes auto-select high quadrature orders (>= 20)."""
    w_scale = 1.0 / 1.16 / 1.4
    wavy = make_wavy_torus_domain(w_scale, 0.35 * w_scale, 0.05 * w_scale, 3, 2)
    ball = make_ball_domain(1.0)

    _, h_wavy, _, _ = _classify_grid_boxes(wavy, 8)
    _, h_ball, _, _ = _classify_grid_boxes(ball, 8)
    q_w, s_w = _resolve_cutcell_quadrature_orders(wavy, h_wavy, 8, None, None)
    q_b, s_b = _resolve_cutcell_quadrature_orders(ball, h_ball, 8, None, None)
    assert q_w >= 20
    assert s_w >= 20
    assert q_b == 12
    assert s_b == 14


def test_unresolved_source_fit_residual_and_warning() -> None:
    """Under-resolved sources surface max_fit_residual and emit a UserWarning."""
    ball = make_ball_domain(1.0)
    k_hi = 24.0

    def f_osc(pts: np.ndarray) -> np.ndarray:
        r2 = np.sum(pts * pts, axis=1)
        cs = np.cos(k_hi * pts[:, 0])
        sn = np.sin(k_hi * pts[:, 0])
        return (
            cs * (20.0 * r2 - 12.0)
            + 8.0 * k_hi * pts[:, 0] * (1.0 - r2) * sn
            - (k_hi * k_hi) * ((1.0 - r2) ** 2) * cs
        )

    tgts = np.array([[0.0, 0.0, 0.0], [0.25, -0.15, 0.1]], dtype=np.float64)
    with pytest.warns(UserWarning, match="max_fit_residual"):
        res_hi = solve_cutcell_volume_potential_3d(
            ball, f_osc, tgts, n_per_axis=8, degree=6, quad_order=10, sinh_n_per=10
        )
    assert res_hi.max_fit_residual > 1e-2

    # Resolved polynomial source emits no unresolved-source warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_lo = solve_cutcell_volume_potential_3d(
            ball,
            lambda pts: np.ones(len(pts), dtype=np.float64),
            tgts,
            n_per_axis=6,
            degree=6,
            quad_order=10,
            sinh_n_per=10,
        )
    assert res_lo.max_fit_residual < 1e-12
    assert not any("max_fit_residual" in str(w.message) for w in caught)

    # Moderate-frequency ball: k=4 stays silent, k=6 warns on residual > 5e-5
    with warnings.catch_warnings(record=True) as caught_k4:
        warnings.simplefilter("always")
        res_k4 = solve_cutcell_volume_potential_3d(
            ball,
            lambda pts: np.cos(4.0 * pts[:, 0]),
            tgts,
            n_per_axis=8,
            degree=8,
            quad_order=10,
            sinh_n_per=10,
        )
    assert res_k4.max_fit_residual < 5e-5
    assert not any("max_fit_residual" in str(w.message) for w in caught_k4)
    with pytest.warns(UserWarning, match="max_fit_residual"):
        res_k6 = solve_cutcell_volume_potential_3d(
            ball,
            lambda pts: np.cos(6.0 * pts[:, 0]),
            tgts,
            n_per_axis=8,
            degree=8,
            quad_order=10,
            sinh_n_per=10,
        )
    assert res_k6.max_fit_residual > 5e-5


def test_domain_name_is_not_geometry_dispatch_switch() -> None:
    """Geometry dispatch uses validated geometry_kind, never SmoothDomain3D.name."""
    axes = np.array([1.0, 0.8, 0.7], dtype=np.float64)

    def phi_ell(pts: np.ndarray) -> np.ndarray:
        return np.sum((pts / axes[None, :]) ** 2, axis=1) - 1.0

    def grad_ell(pts: np.ndarray) -> np.ndarray:
        return 2.0 * pts / (axes[None, :] ** 2)

    ell_named_ball = SmoothDomain3D(
        name="ball",
        phi=phi_ell,
        grad_phi=grad_ell,
        bbox_min=-axes,
        bbox_max=axes,
    )
    tgts = np.array([[0.3, 0.2, -0.1], [0.5, -0.2, 0.3]], dtype=np.float64)

    with pytest.raises(ValueError, match="geometry_kind"):
        build_intrinsic_bie_operator(ell_named_ball)

    with pytest.raises(ValueError, match="geometry_kind"):
        solve_cutcell_bvp_3d(
            ell_named_ball,
            lambda pts: 6.0 * np.ones(len(pts), dtype=np.float64),
            lambda pts: np.sum(pts * pts, axis=1),
            tgts,
            n_per_axis=6,
        )

    # Closest point uses general KKT Newton on the true ellipsoid, not a sphere
    y_star, _ = _closest_point_on_surface(
        np.array([0.0, 0.5, 0.0]), ell_named_ball, -axes, axes, validate=True
    )
    assert abs(float(y_star[1]) - 0.8) < 1e-12

    # Even explicit geometry_kind="ball" with mismatched phi must fail validation
    ell_spoofed = SmoothDomain3D(
        name="ellipsoid",
        phi=phi_ell,
        grad_phi=grad_ell,
        bbox_min=-axes,
        bbox_max=axes,
        geometry_params={"radius": 1.0, "center": (0.0, 0.0, 0.0)},
        geometry_kind="ball",
    )
    with pytest.raises(ValueError, match="geometry_kind"):
        build_intrinsic_bie_operator(ell_spoofed)

    # Conversely, renaming a genuine ball's label preserves ball dispatch
    renamed_ball = dataclasses.replace(make_ball_domain(1.0), name="custom_sphere")
    op = build_intrinsic_bie_operator(renamed_ball, bie_order=8)
    assert op.domain_name == "ball"


def test_grazing_torus_ring_area_potential_and_bounded_cost() -> None:
    """1D critical ridge (torus top circle grazing faces) is accurate and fast."""
    dom = make_torus_domain(1.0, 0.35)
    span = float(np.max(dom.bbox_max - dom.bbox_min))
    h_grid = 1.16 * span / 8.0
    exact_area = 4.0 * math.pi * math.pi * 1.0 * 0.35
    exact_vol = 2.0 * math.pi * math.pi * 1.0 * (0.35**2)

    for t_frac in (1e-4, 1e-5, 1e-8):
        off = np.mod(
            np.array([1.0, 0.0, 0.35], dtype=np.float64)
            - np.array([0.31, 0.43, t_frac], dtype=np.float64) * h_grid
            - (dom.bbox_min - 0.08 * span),
            h_grid,
        )
        centers, hb, is_int, is_cut = _classify_grid_boxes(
            dom, 8, grid_offset=off
        )
        tot_area = 0.0
        tot_vol = float(is_int.sum()) * (hb**3)
        max_box_pts = 0
        max_def = 0.0
        for bc in centers[is_cut]:
            bq = build_cutcell_boundary_quadrature(bc, hb, dom, quad_order=12)
            tot_area += float(np.sum(bq.cap_weights))
            tot_vol += bq.volume_fraction * (hb**3)
            npts = (
                len(bq.in_face_weights)
                + len(bq.ext_face_weights)
                + len(bq.cap_weights)
            )
            max_box_pts = max(max_box_pts, npts)
            max_def = max(max_def, bq.divergence_defect)

        area_rel = abs(tot_area - exact_area) / exact_area
        assert area_rel < 1e-10, f"t={t_frac:.0e}: area rel err={area_rel:.2e}"
        assert abs(tot_vol - exact_vol) / exact_vol < 1e-9
        assert max_def < 1e-9, f"t={t_frac:.0e}: max_def={max_def:.2e}"
        assert max_box_pts < 60_000, (
            f"t={t_frac:.0e}: ridge point explosion max_box_pts={max_box_pts}"
        )

    # Full volume potential invariance across grazing ring heights
    k_vec = np.array([0.7, 0.5, -0.4], dtype=np.float64)

    def src_fn(pts: np.ndarray) -> np.ndarray:
        return np.cos(pts @ k_vec)

    tgts = np.array(
        [[0.0, 1.0, 0.1], [-1.0, 0.1, 0.1], [0.7, 0.7, 0.0]], dtype=np.float64
    )
    u_ref_0 = -0.181413946944
    for t_frac in (1e-4, 1e-5):
        off = np.mod(
            np.array([1.0, 0.0, 0.35], dtype=np.float64)
            - np.array([0.31, 0.43, t_frac], dtype=np.float64) * h_grid
            - (dom.bbox_min - 0.08 * span),
            h_grid,
        )
        res = solve_cutcell_volume_potential_3d(
            dom, src_fn, tgts, n_per_axis=8, grid_offset=off
        )
        rel_err = abs(float(res.potentials[0]) - u_ref_0) / abs(u_ref_0)
        assert rel_err < 1e-9, (
            f"ring potential t={t_frac:.0e}: got {res.potentials[0]:.12f}, "
            f"rel_err={rel_err:.2e}"
        )
        assert res.max_divergence_defect < 1e-9


def test_wavy_torus_default_bie_resolution_and_offnode_warning() -> None:
    """Default BIE nodes scale with wave count and warn on off-node residual."""

    def u_smooth(pts: np.ndarray) -> np.ndarray:
        return (
            np.exp(1.3 * pts[:, 2]) * np.sin(1.3 * pts[:, 0])
            + 0.4 * pts[:, 0] * pts[:, 1]
        )

    rng = np.random.default_rng(1)
    q_uv = rng.uniform(0.0, 1.0, size=(24, 2))
    depths = np.concatenate(
        [
            10.0 ** rng.uniform(-5.0, math.log10(0.15), size=16),
            rng.uniform(0.15, 0.95, size=8),
        ]
    )

    for r_min, amp, m_w, n_w in ((0.15, 0.015, 6, 2), (0.35, 0.07, 5, 3)):
        dom = make_wavy_torus_domain(1.0, r_min, amp, m_w, n_w)
        assert dom.surface_parametrization is not None
        y_s, nu_s, _ = dom.surface_parametrization(q_uv[:, 0], q_uv[:, 1])
        x_t = y_s - ((r_min - amp) * depths)[:, None] * nu_s

        op = build_intrinsic_bie_operator(dom)
        g_vals = u_smooth(op.boundary_points)
        u_eval, _ = op.solve_and_evaluate(g_vals, x_t)
        rel_err = float(
            np.max(np.abs(u_eval - u_smooth(x_t))) / np.max(np.abs(g_vals))
        )
        with warnings.catch_warnings(record=True) as caught_ok:
            warnings.simplefilter("always")
            off_res = op.evaluate_offnode_residual(
                g_vals, u_smooth(op.offnode_boundary_points)
            )
        assert rel_err < 1e-9, f"({r_min},{amp},{m_w},{n_w}) err={rel_err:.2e}"
        assert off_res < 1e-8
        assert not any("bie_offnode_residual" in str(w.message) for w in caught_ok)

        # Unresolved near-pole boundary data must emit UserWarning
        pole = (1.3 + r_min + amp) * np.array(
            [math.cos(1.0), math.sin(1.0), 0.0], dtype=np.float64
        )

        def u_pole(pts: np.ndarray, p: np.ndarray = pole) -> np.ndarray:
            return 1.0 / np.linalg.norm(pts - p[None, :], axis=1)

        g_pole = u_pole(op.boundary_points)
        with pytest.warns(UserWarning, match="bie_offnode_residual"):
            off_pole = op.evaluate_offnode_residual(
                g_pole, u_pole(op.offnode_boundary_points)
            )
        assert off_pole > 1e-8

    # solve_cutcell_bvp_3d must also warn when bie_offnode_residual > 1e-8
    torus = make_torus_domain(1.0, 0.35)
    pole_bvp = np.array([1.55, 0.0, 0.0], dtype=np.float64)

    def u_near_pole(pts: np.ndarray) -> np.ndarray:
        return 1.0 / np.linalg.norm(pts - pole_bvp[None, :], axis=1)

    with pytest.warns(UserWarning, match="bie_offnode_residual"):
        res_bvp = solve_cutcell_bvp_3d(
            torus,
            lambda pts: np.zeros(len(pts), dtype=np.float64),
            u_near_pole,
            np.array([[1.0, 0.0, 0.0]], dtype=np.float64),
            n_per_axis=4,
            degree=4,
            mode="extension_only",
            bie_order=16,
            duffy_order=16,
            quad_order=8,
            sinh_n_per=8,
        )
    assert res_bvp.bie_offnode_residual > 1e-8


def test_wavy_torus_auto_duffy_and_offnode_near_wall_sensitivity() -> None:
    """Auto duffy_order scales with wave curvature; offnode sees near-wall err."""
    d_plain, _, a_phi_plain, r_plain, _ = _toroidal_duffy_config(
        "auto", 1.0, 0.35, 0.0, 0, 0
    )
    d_53, _, _, _, _ = _toroidal_duffy_config("auto", 1.0, 0.35, 0.07, 5, 3)
    d_84, _, a_phi_84, r_84, _ = _toroidal_duffy_config(
        "auto", 1.0, 0.35, 0.05, 8, 4
    )
    assert d_plain == 24
    assert d_53 >= 40
    assert d_84 >= 40
    assert len(a_phi_84) > len(a_phi_plain)
    assert len(r_84) > len(r_plain)

    # With an artificially low duffy_order=16 on a fine wavy-torus mesh,
    # evaluate_offnode_residual must detect the near-wall Duffy quadrature error
    # (not hide behind a higher-order boundary-only rule).
    dom = make_wavy_torus_domain(1.0, 0.35, 0.07, 5, 3)
    assert dom.surface_parametrization is not None

    def u_smooth(pts: np.ndarray) -> np.ndarray:
        return (
            np.exp(1.3 * pts[:, 2]) * np.sin(1.3 * pts[:, 0])
            + 0.4 * pts[:, 0] * pts[:, 1]
        )

    op_low = build_intrinsic_bie_operator(dom, bie_order=80, duffy_order=16)
    g_low = u_smooth(op_low.boundary_points)
    y_s, nu_s, _ = dom.surface_parametrization(
        np.linspace(0.05, 0.95, 8), np.linspace(0.1, 0.9, 8)
    )
    x_near = y_s - (1e-3 * 0.28) * nu_s
    u_near, _ = op_low.solve_and_evaluate(g_low, x_near)
    near_err = float(
        np.max(np.abs(u_near - u_smooth(x_near))) / np.max(np.abs(g_low))
    )
    with pytest.warns(UserWarning, match="bie_offnode_residual"):
        off_low = op_low.evaluate_offnode_residual(
            g_low, u_smooth(op_low.offnode_boundary_points)
        )
    assert near_err > 1e-6
    assert off_low > 0.05 * near_err, (
        f"offnode residual {off_low:.2e} is blind to near_err={near_err:.2e}"
    )


def test_cutcell_closure_defect_reporting_and_warning() -> None:
    """Thin wavy torus closes at high order and warns when defect stays > 1e-9."""
    dom = make_wavy_torus_domain(1.0, 0.2, 0.04, 3, 2)
    off = np.array(
        [0.10141904782736261, 0.04390659871439693, 0.29937683634474604],
        dtype=np.float64,
    )
    centers, h_box, is_int, is_cut = _classify_grid_boxes(dom, 8, grid_offset=off)
    vol = float(is_int.sum()) * (h_box**3)
    max_def = 0.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for bc in centers[is_cut]:
            bq = build_cutcell_boundary_quadrature(bc, h_box, dom, quad_order=20)
            vol += bq.volume_fraction * (h_box**3)
            max_def = max(max_def, bq.divergence_defect)
    exact_vol = 2.0 * math.pi * math.pi * (0.2**2 + 0.04**2 / 4.0)
    assert max_def < 1e-9, f"expected closure defect < 1e-9, got {max_def:.2e}"
    assert abs(vol / exact_vol - 1.0) < 1e-10
    assert len(caught) == 0

    # Verify max_divergence_defect on VolumePotentialResult3D and BVPResult3D
    ball = make_ball_domain(1.0)
    tgts = np.array([[0.1, 0.2, -0.1]], dtype=np.float64)
    vol_res = solve_cutcell_volume_potential_3d(
        ball,
        lambda pts: np.ones(len(pts), dtype=np.float64),
        tgts,
        n_per_axis=4,
        degree=4,
        quad_order=8,
        sinh_n_per=8,
    )
    assert vol_res.max_divergence_defect < 1e-9
    bvp_res = solve_cutcell_bvp_3d(
        ball,
        lambda pts: np.zeros(len(pts), dtype=np.float64),
        lambda pts: pts[:, 0],
        tgts,
        n_per_axis=4,
        degree=4,
        bie_order=8,
        quad_order=8,
        sinh_n_per=8,
    )
    assert bvp_res.max_divergence_defect < 1e-9

    # Force a leftover closure defect > 1e-9 on a corrugated box at very low order
    corrugated = make_wavy_torus_domain(1.0, 0.25, 0.08, 8, 5)
    c_w, h_w, _, cut_w = _classify_grid_boxes(corrugated, 4)
    warned = False
    for bc in c_w[cut_w][:16]:
        with warnings.catch_warnings(record=True) as w_box:
            warnings.simplefilter("always")
            bq_w = build_cutcell_boundary_quadrature(
                bc, h_w, corrugated, quad_order=4
            )
        if bq_w.divergence_defect > 1e-9:
            assert any("divergence_defect" in str(w.message) for w in w_box)
            warned = True
            break
    assert warned, "expected closure defect warning on under-resolved wavy box"


def test_analytic_geometry_validation_large_scale_and_local_dent() -> None:
    """Scale-relative checks accept large balls; boundary check rejects dents."""

    def u_harm(pts: np.ndarray) -> np.ndarray:
        return (
            np.exp(1.3 * pts[:, 2]) * np.sin(1.3 * pts[:, 0])
            + 0.4 * pts[:, 0] * pts[:, 1]
        )

    x_unit = np.array([[0.3, 0.2, -0.1], [0.6, 0.5, 0.3]], dtype=np.float64)
    for radius in (1.0, 1e6, 1e7, 1e8):
        op = build_intrinsic_bie_operator(make_ball_domain(radius))
        u_eval, _ = op.solve_and_evaluate(
            u_harm(op.boundary_points / radius), radius * x_unit
        )
        err = float(np.max(np.abs(u_eval - u_harm(x_unit))))
        assert err < 1e-13, f"radius={radius:.0e}: err={err:.2e}"

    # Narrow Gaussian dent between the 14 coarse verification directions must be
    # rejected immediately by build_intrinsic_bie_operator.
    ball = make_ball_domain(1.0)
    y_dent = np.array([2.0, 1.0, 0.0], dtype=np.float64) / math.sqrt(5.0)

    def bump(pts: np.ndarray) -> np.ndarray:
        d2 = np.sum((pts - y_dent[None, :]) ** 2, axis=1)
        return 0.05 * np.exp(-d2 / (0.08**2))

    dented = dataclasses.replace(
        ball,
        phi=lambda pts: ball.phi(pts) + bump(pts),
        grad_phi=lambda pts: ball.grad_phi(pts)
        - 2.0 * (pts - y_dent[None, :]) / (0.08**2) * bump(pts)[:, None],
    )
    with pytest.raises(ValueError, match="boundary points"):
        build_intrinsic_bie_operator(dented)
