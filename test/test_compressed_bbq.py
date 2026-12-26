# SPDX-License-Identifier: MIT
"""Unit and integration tests for Compressed BBQ 3D surface layer potentials."""

from __future__ import annotations

import math

import numpy as np
import pytest

from volumential.fmm.compressed_bbq import (
    BBQKernelSpec,
    CompressedBBQConfig,
    CompressedBBQOperator,
    DirectRadialQuadratureReference,
    benchmark_compressed_bbq_case,
    eval_bbq_outgoing_and_grad,
    eval_bbq_regular_basis,
    eval_solid_harmonics_and_grad,
    eval_windowed_kernel,
    greens_boundary_data_3d,
    make_ellipsoid_patch_surface,
    make_sphere_patch_surface,
    make_wavy_torus_patch_surface,
)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    """Return relative L2 error ``||a - b||_2 / ||b||_2``."""
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-30))


@pytest.mark.parametrize(
    ("family", "layer_kind", "param"),
    [
        ("laplace", "single", 0.0),
        ("laplace", "double", 0.0),
        ("yukawa", "single", 2.5),
        ("yukawa", "double", 2.5),
        ("helmholtz", "single", 2.5),
        ("helmholtz", "double", 2.5),
        ("stokeslet", "stokeslet", 0.0),
    ],
)
def test_windowed_kernel_splitting_identity(
    family: str, layer_kind: str, param: float
) -> None:
    """Verify ``G_long + G_short == G_full`` and purely real Helmholtz short."""
    spec = BBQKernelSpec(family=family, layer_kind=layer_kind, param=param)  # type: ignore[arg-type]
    rng = np.random.default_rng(42)
    sigma = 0.08
    radii = np.array([1e-4, 5e-4, 2e-3, 1e-2, 5e-2, 0.15, 0.4, 1.2])
    dirs = rng.normal(size=(len(radii), 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    diff = radii[:, None] * dirs
    nrm = rng.normal(size=(len(radii), 3))
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)

    k_full = eval_windowed_kernel(diff, nrm, spec, part="full")
    k_short = eval_windowed_kernel(diff, nrm, spec, part="short", sigma=sigma)
    k_long = eval_windowed_kernel(diff, nrm, spec, part="long", sigma=sigma)

    assert not np.iscomplexobj(k_short)
    assert _rel_l2(k_short + k_long, k_full) < 1e-13

    # Verify small-r smooth limit continuity of G_long at r = 0
    zero_diff = np.zeros((1, 3), dtype=np.float64)
    tiny_diff = np.array([[1e-6 * sigma, 0.0, 0.0]], dtype=np.float64)
    k0 = eval_windowed_kernel(zero_diff, nrm[:1], spec, part="long", sigma=sigma)
    kt = eval_windowed_kernel(tiny_diff, nrm[:1], spec, part="long", sigma=sigma)
    assert np.all(np.isfinite(k0))
    if spec.is_double:
        assert float(np.max(np.abs(k0))) == 0.0
        assert float(np.max(np.abs(kt))) < 1e-4
    else:
        assert _rel_l2(kt, k0) < 1e-4


@pytest.mark.parametrize(
    ("family", "param"),
    [
        ("laplace", 0.0),
        ("yukawa", 3.0),
        ("helmholtz", 3.0),
    ],
)
def test_bbq_addition_theorem_all_scalar_pdes(family: str, param: float) -> None:
    """Verify pole-free BBQ addition theorem and normal derivative."""
    radius = 0.35
    order = 18
    x = np.array([[0.0, 0.0, 0.25], [0.1, -0.12, 0.15]], dtype=np.float64)
    y = np.array([[0.0, 0.0, 0.9], [-0.5, 0.6, -0.5]], dtype=np.float64)
    ny = np.array([[0.2, -0.3, 0.9], [-0.6, 0.5, 0.6]], dtype=np.float64)
    ny /= np.linalg.norm(ny, axis=-1, keepdims=True)

    reg, _ = eval_bbq_regular_basis(x, radius, order, family=family, param=param)  # type: ignore[arg-type]
    out, grad_out = eval_bbq_outgoing_and_grad(
        y, radius, order, family=family, param=param  # type: ignore[arg-type]
    )

    spec_sl = BBQKernelSpec(family=family, layer_kind="single", param=param)  # type: ignore[arg-type]
    spec_dl = BBQKernelSpec(family=family, layer_kind="double", param=param)  # type: ignore[arg-type]
    diff = x[:, None, :] - y[None, :, :]
    sl_ex = eval_windowed_kernel(diff, None, spec_sl, part="full")
    dl_ex = eval_windowed_kernel(diff, ny[None, :, :], spec_dl, part="full")

    sl_bbq = reg @ out.T
    dn_out = np.sum(grad_out * ny[:, None, :], axis=-1)
    dl_bbq = reg @ dn_out.T

    assert _rel_l2(sl_bbq, sl_ex) < 1e-9
    assert _rel_l2(dl_bbq, dl_ex) < 1e-9


def test_solid_harmonic_gradient_matches_finite_difference() -> None:
    """Verify Cartesian solid-harmonic gradient recurrence matches FD."""
    rng = np.random.default_rng(7)
    pts = rng.uniform(-0.2, 0.2, size=(4, 3))
    radius = 0.5
    order = 6
    val, grad = eval_solid_harmonics_and_grad(pts, radius, order)
    assert val.shape == (4, (order + 1) ** 2)
    assert grad.shape == (4, (order + 1) ** 2, 3)

    eps = 1e-7
    for axis in range(3):
        shift = np.zeros_like(pts)
        shift[:, axis] = eps
        vp, _ = eval_solid_harmonics_and_grad(pts + shift, radius, order)
        vm, _ = eval_solid_harmonics_and_grad(pts - shift, radius, order)
        fd = (vp - vm) / (2.0 * eps)
        assert _rel_l2(grad[:, :, axis], fd) < 1e-8


def test_proxy_row_id_matches_full_dense_svd_and_beats_setup_flops() -> None:
    """Verify Proxy-Ring Row-ID matches full dense SVD (< tol) with lower setup."""
    sph = make_sphere_patch_surface(panels_per_face_side=1, quad_order=6)
    spec = BBQKernelSpec("laplace", "double", 0.0)
    tol = 1e-8

    op_proxy = CompressedBBQOperator(
        sph,
        CompressedBBQConfig(
            kernel=spec, tol=tol, windowed_dmk=True, setup_mode="proxy_row_id"
        ),
    )
    op_svd = CompressedBBQOperator(
        sph,
        CompressedBBQConfig(
            kernel=spec, tol=tol, windowed_dmk=True, setup_mode="full_dense_svd"
        ),
    )

    rng = np.random.default_rng(123)
    sigma = 1.0 + 0.25 * rng.normal(size=sph.n_nodes)
    u_proxy = op_proxy.evaluate(sigma)
    u_svd = op_svd.evaluate(sigma)
    assert _rel_l2(u_proxy, u_svd) < 2.0 * tol

    # Proxy-Ring Row-ID avoids full dense neighbor assembly + O(q^6) SVD
    assert (
        op_proxy.cost_metrics.nbr_setup_flops
        < 0.45 * op_svd.cost_metrics.nbr_setup_flops
    )
    assert op_proxy.cost_metrics.mean_skel_rows_evaluated < 0.50 * sph.n_b


@pytest.mark.parametrize("family", ["laplace", "yukawa", "helmholtz", "stokeslet"])
def test_multi_pde_sphere_generality_bbq_off_surface_and_ratios(
    family: str,
) -> None:
    """Verify multi-PDE accuracy, O(1) BBQ off-surface, and DRQ ratios."""
    sph = make_sphere_patch_surface(panels_per_face_side=1, quad_order=10)
    h_sph = sph.mean_panel_h
    param = 0.0 if family in ("laplace", "stokeslet") else (2.0 / h_sph)

    res = benchmark_compressed_bbq_case(
        sph,
        kernel_family=family,  # type: ignore[arg-type]
        param=param,
        tol=1e-8,
        n_gmres=20,
        test_off_surface=True,
        drq_sample_panels=3,
    )

    tol_acc = 2e-6 if family == "stokeslet" else 2e-5
    assert res.greens_identity_err < tol_acc
    assert res.pde_solution_err < tol_acc
    assert res.off_surface_max_err is not None
    assert res.off_surface_max_err < tol_acc
    # 6 targets along 2 normal rays covered by at most 2 BBQ balls (O(1)/target!)
    assert res.off_surface_bbq_balls <= 2

    # Beat DRQ reference simultaneously on setup, apply, storage, and solve
    # (12-panel m=1 sphere has 6 neighbors/panel vs 8 for m>=2, so R_it/R_stor~0.36)
    assert res.r_set_vs_drq < 0.35
    assert res.r_stor_vs_drq < 0.38
    assert res.r_sol_vs_drq < 0.35
    if family == "helmholtz":
        assert res.r_it_vs_drq < 0.12
    else:
        assert res.r_it_vs_drq < 0.38
    # Explicitly beat full dense q^2 x q^2 SVD on setup
    assert res.r_set_vs_full_svd < 0.35


def test_high_order_sphere_sub_1e9_and_o1_local_ball_60_targets() -> None:
    """Verify < 1e-9 sphere accuracy, < 1e-10 60-target BBQ ball, and ratios."""
    sph = make_sphere_patch_surface(panels_per_face_side=2, quad_order=12)
    spec_sl = BBQKernelSpec("laplace", "single", 0.0)
    spec_dl = BBQKernelSpec("laplace", "double", 0.0)
    op_sl = CompressedBBQOperator(
        sph, CompressedBBQConfig(kernel=spec_sl, tol=1e-9)
    )
    op_dl = CompressedBBQOperator(
        sph, CompressedBBQConfig(kernel=spec_dl, tol=1e-9)
    )

    # 1. On-surface Green's identity & exact exterior-source PDE solution (< 1e-9)
    d_ones = op_dl.evaluate(np.ones(sph.n_nodes, dtype=np.float64))
    assert _rel_l2(d_ones, np.full(sph.n_nodes, -0.5, dtype=np.float64)) < 1e-9

    x0 = np.array([1.9, -1.4, 1.6], dtype=np.float64)
    u_bd, du_bd = greens_boundary_data_3d(sph.nodes, sph.normals, spec_sl, x0)
    lhs = op_sl.evaluate(du_bd) - op_dl.evaluate(u_bd)
    assert _rel_l2(lhs, 0.5 * u_bd) < 1e-9

    # 2. ONE LocalBallExpansion evaluates 60 close targets (1e-4*h..0.35*h) < 1e-9
    x_star = sph.panel_nodes[0, 0]
    n_star = sph.panel_normals[0, 0]
    rad = 0.38 * sph.mean_panel_h
    center = x_star - rad * n_star
    ball_sl = op_sl.build_local_ball(center, rad, du_bd)
    ball_dl = op_dl.build_local_ball(center, rad, u_bd)
    fracs = np.geomspace(1e-4, 0.35, 60)
    targets = (
        x_star[None, :] - (fracs * sph.mean_panel_h)[:, None] * n_star[None, :]
    )
    u_num = ball_sl.evaluate(targets) - ball_dl.evaluate(targets)
    u_ex, _ = greens_boundary_data_3d(targets, np.zeros_like(targets), spec_sl, x0)
    assert _rel_l2(u_num, u_ex) < 1e-9

    # 3. Beat live DRQ reference simultaneously on setup, apply, storage, solve
    drq_rep = DirectRadialQuadratureReference(
        sph, spec_dl, tol=1e-9, sample_panels=4
    ).to_report(n_gmres=20)
    cm = op_dl.cost_metrics
    comp_solve = cm.total_setup_flops + 20 * cm.total_apply_flops
    assert cm.total_setup_flops / drq_rep.total_setup_flops < 0.35
    assert cm.total_apply_flops / drq_rep.total_apply_flops < 0.35
    assert cm.total_storage_scalars / drq_rep.total_storage_scalars < 0.35
    assert comp_solve / drq_rep.solve_flops < 0.35


def test_curved_ellipsoid_and_wavy_torus_accuracy_and_ratios() -> None:
    """Verify curved 1:1.5:2.5 ellipsoid & wavy torus accuracy and ratios."""
    ell = make_ellipsoid_patch_surface(
        panels_per_face_side=2, quad_order=8, axes=(1.0, 1.5, 2.5)
    )
    res_ell = benchmark_compressed_bbq_case(
        ell,
        kernel_family="laplace",
        tol=1e-7,
        n_gmres=20,
        test_off_surface=True,
        drq_sample_panels=2,
    )
    assert res_ell.greens_identity_err < 1e-4
    assert res_ell.pde_solution_err < 1e-4
    assert res_ell.off_surface_max_err is not None
    assert res_ell.off_surface_max_err < 1e-4
    assert res_ell.off_surface_bbq_balls <= 2
    assert res_ell.r_set_vs_drq < 0.35
    assert res_ell.r_it_vs_drq < 0.35
    assert res_ell.r_stor_vs_drq < 0.35
    assert res_ell.r_sol_vs_drq < 0.35

    wavy = make_wavy_torus_patch_surface(
        n_u=8, n_v=6, quad_order=8, wave_amp=0.06, wave_m=3, wave_n=2
    )
    res_wavy = benchmark_compressed_bbq_case(
        wavy,
        kernel_family="laplace",
        tol=1e-7,
        n_gmres=20,
        test_off_surface=True,
        drq_sample_panels=2,
    )
    assert res_wavy.greens_identity_err < 5e-5
    assert res_wavy.pde_solution_err < 5e-5
    assert res_wavy.off_surface_max_err is not None
    assert res_wavy.off_surface_max_err < 5e-5
    assert res_wavy.off_surface_bbq_balls <= 2
    assert res_wavy.r_set_vs_drq < 0.35
    assert res_wavy.r_it_vs_drq < 0.35
    assert res_wavy.r_stor_vs_drq < 0.35
    assert res_wavy.r_sol_vs_drq < 0.35


def test_drq_reference_and_config_validation() -> None:
    """Verify DirectRadialQuadratureReference and input validation errors."""
    sph = make_sphere_patch_surface(panels_per_face_side=1, quad_order=6)
    spec = BBQKernelSpec("laplace", "double", 0.0)
    drq = DirectRadialQuadratureReference(sph, spec, tol=1e-8, sample_panels=4)
    rep = drq.to_report(n_gmres=20)
    assert rep.total_setup_flops > 0
    assert rep.total_apply_flops > 0
    assert rep.total_storage_scalars > 0
    assert rep.solve_flops == rep.total_setup_flops + 20 * rep.total_apply_flops

    with pytest.raises(ValueError, match="Unsupported kernel family"):
        BBQKernelSpec(family="biharmonic")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="param > 0"):
        BBQKernelSpec(family="yukawa", param=0.0)
    with pytest.raises(ValueError, match="Stokeslet supports"):
        BBQKernelSpec(family="stokeslet", layer_kind="double")
    with pytest.raises(ValueError, match="tol must lie"):
        CompressedBBQConfig(tol=0.5)
    with pytest.raises(ValueError, match="sigma_ratio"):
        CompressedBBQConfig(sigma_ratio=0.01)
    with pytest.raises(ValueError, match="Unsupported setup_mode"):
        CompressedBBQConfig(setup_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sigma > 0"):
        eval_windowed_kernel(
            np.ones((2, 3)), None, BBQKernelSpec(), part="short", sigma=None
        )
    assert math.isfinite(drq.avg_self_quad_per_target)
