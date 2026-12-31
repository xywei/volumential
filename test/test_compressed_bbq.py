# SPDX-License-Identifier: MIT
"""Unit and integration tests for Compressed BBQ 3D surface layer potentials."""

from __future__ import annotations

import gc
import math

import numpy as np
import pytest

from volumential.fmm.compressed_bbq import (
    BBQKernelSpec,
    CompressedBBQConfig,
    CompressedBBQOperator,
    DirectRadialQuadratureReference,
    PolarDuffyQuadratureReference,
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


@pytest.fixture(scope="module")
def _sphere_p1_q6():
    return make_sphere_patch_surface(panels_per_face_side=1, quad_order=6)


@pytest.fixture(scope="module")
def _sphere_p1_q8():
    return make_sphere_patch_surface(panels_per_face_side=1, quad_order=8)


@pytest.fixture(scope="module")
def _sphere_p1_q10():
    return make_sphere_patch_surface(panels_per_face_side=1, quad_order=10)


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
        y,
        radius,
        order,
        family=family,
        param=param,  # type: ignore[arg-type]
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


@pytest.mark.parametrize("windowed_dmk", [False, True])
def test_proxy_row_id_matches_full_dense_svd_and_beats_setup_flops(
    windowed_dmk: bool,
    _sphere_p1_q6,
    _sphere_p1_q8,
) -> None:
    """Verify Proxy-Ring Row-ID matches full dense SVD (< tol) with lower setup."""
    sph = _sphere_p1_q8 if not windowed_dmk else _sphere_p1_q6
    spec = BBQKernelSpec("laplace", "double", 0.0)
    tol = 1e-8

    op_proxy = CompressedBBQOperator(
        sph,
        CompressedBBQConfig(
            kernel=spec,
            tol=tol,
            windowed_dmk=windowed_dmk,
            setup_mode="proxy_row_id",
        ),
    )
    op_svd = CompressedBBQOperator(
        sph,
        CompressedBBQConfig(
            kernel=spec,
            tol=tol,
            windowed_dmk=windowed_dmk,
            setup_mode="full_dense_svd",
        ),
    )

    rng = np.random.default_rng(123)
    sigma = 1.0 + 0.25 * rng.normal(size=sph.n_nodes)
    u_proxy = op_proxy.evaluate(sigma)
    u_svd = op_svd.evaluate(sigma)
    assert _rel_l2(u_proxy, u_svd) < 3.0 * tol

    # Proxy-Ring Row-ID avoids full dense neighbor assembly + O(q^6) SVD
    if windowed_dmk:
        assert (
            op_proxy.cost_metrics.nbr_setup_flops
            < 0.45 * op_svd.cost_metrics.nbr_setup_flops
        )
        assert op_proxy.cost_metrics.mean_skel_rows_evaluated < 0.50 * sph.n_b
    else:
        assert (
            op_proxy.cost_metrics.nbr_setup_flops
            < op_svd.cost_metrics.nbr_setup_flops
        )
        assert op_proxy.cost_metrics.mean_skel_rows_evaluated < 0.80 * sph.n_b


@pytest.mark.parametrize(
    ("family", "layer_kind", "param"),
    [
        ("laplace", "double", 0.0),
        ("helmholtz", "double", 2.0),
        ("stokeslet", "stokeslet", 0.0),
    ],
)
def test_honest_cost_metrics_match_runtime_counters_both_modes(
    family: str, layer_kind: str, param: float, _sphere_p1_q6
) -> None:
    """Verify 4-component cost_metrics match actual executed matvecs & kevals."""
    sph = _sphere_p1_q6
    spec = BBQKernelSpec(family=family, layer_kind=layer_kind, param=param)  # type: ignore[arg-type]

    rng = np.random.default_rng(99)
    if family == "stokeslet":
        dens: np.ndarray = (1.0 + 0.25 * rng.normal(size=(sph.n_nodes, 3))).astype(
            np.float64
        )
    elif family == "helmholtz":
        dens = (
            1.0
            + 0.25 * rng.normal(size=sph.n_nodes)
            + 1j * (0.5 + 0.25 * rng.normal(size=sph.n_nodes))
        ).astype(np.complex128)
    else:
        dens = (1.0 + 0.25 * rng.normal(size=sph.n_nodes)).astype(np.float64)

    op_full = CompressedBBQOperator(
        sph, CompressedBBQConfig(kernel=spec, tol=1e-7, windowed_dmk=False)
    )
    op_dmk = CompressedBBQOperator(
        sph, CompressedBBQConfig(kernel=spec, tol=1e-7, windowed_dmk=True)
    )

    u_full = op_full.evaluate(dens)
    u_dmk = op_dmk.evaluate(dens)
    assert _rel_l2(u_full, u_dmk) < 2e-6

    # Direct G_full mode: ZERO near_set G_long work and ZERO upsampling in apply_far
    cm_full = op_full.cost_metrics
    cnt_full = op_full.last_apply_counters
    assert cm_full.near_long_kernel_evals == 0
    assert cm_full.near_long_matvec_flops == 0
    assert cm_full.near_long_upsampled_apply_flops == 0
    assert cm_full.mid_upsampled_kernel_evals == 0
    assert cm_full.mid_upsampled_apply_flops == 0
    assert cm_full.upsample_density_apply_flops == 0
    assert cm_full.upsample_storage_scalars == 0
    assert cnt_full.near_short_matvec_flops == cm_full.near_short_apply_flops
    assert cnt_full.near_long_kernel_evals == 0
    assert cnt_full.near_long_matvec_flops == 0
    assert cnt_full.mid_upsampled_kernel_evals == 0
    assert cnt_full.upsample_density_flops == 0
    assert cm_full.total_apply_flops == (
        cm_full.near_short_apply_flops
        + cm_full.near_long_upsampled_apply_flops
        + cm_full.mid_upsampled_apply_flops
        + cm_full.far_list2_fmm_apply_flops
    )

    # Windowed-DMK mode: MUST account for near_set G_long evals + upsampling
    cm_dmk = op_dmk.cost_metrics
    cnt_dmk = op_dmk.last_apply_counters
    assert cm_dmk.near_long_kernel_evals > 0
    assert cm_dmk.near_long_matvec_flops > 0
    assert cm_dmk.near_long_upsampled_apply_flops > cm_dmk.near_short_apply_flops
    assert cm_dmk.upsample_density_apply_flops > 0
    assert cm_dmk.upsample_storage_scalars > 0
    assert cnt_dmk.near_short_matvec_flops == cm_dmk.near_short_apply_flops
    assert cnt_dmk.near_long_kernel_evals == cm_dmk.near_long_kernel_evals
    assert cnt_dmk.near_long_matvec_flops == cm_dmk.near_long_matvec_flops
    assert cnt_dmk.mid_upsampled_kernel_evals == cm_dmk.mid_upsampled_kernel_evals
    assert cnt_dmk.mid_upsampled_matvec_flops == cm_dmk.mid_upsampled_matvec_flops
    assert cnt_dmk.upsample_density_flops == cm_dmk.upsample_density_apply_flops
    assert cm_dmk.total_apply_flops == (
        cm_dmk.near_short_apply_flops
        + cm_dmk.near_long_upsampled_apply_flops
        + cm_dmk.mid_upsampled_apply_flops
        + cm_dmk.far_list2_fmm_apply_flops
    )


def test_direct_full_pair_classes_dense_breakeven_and_seam_strip() -> None:
    """Verify per-pair-class stats, strict dense break-even, and seam-strip."""
    ell = make_ellipsoid_patch_surface(
        panels_per_face_side=2, quad_order=5, axes=(1.0, 1.5, 2.5)
    )
    spec = BBQKernelSpec("laplace", "double", 0.0)
    op_std = CompressedBBQOperator(
        ell,
        CompressedBBQConfig(
            kernel=spec, tol=1e-7, windowed_dmk=False, seam_strip_split=False
        ),
    )
    op_strip = CompressedBBQOperator(
        ell,
        CompressedBBQConfig(
            kernel=spec, tol=1e-7, windowed_dmk=False, seam_strip_split=True
        ),
    )

    ones = np.ones(ell.n_nodes, dtype=np.float64)
    u_std = op_std.evaluate(ones)
    u_strip = op_strip.evaluate(ones)
    assert _rel_l2(u_std, u_strip) < 2e-7
    assert op_strip.cost_metrics.nbr_storage_scalars <= (
        op_std.cost_metrics.nbr_storage_scalars
    )

    # Separate stats exist for edge_sharing and vertex_sharing pairs
    by_kind = {s.pair_kind: s for s in op_std.cost_metrics.pair_class_stats}
    assert "edge_sharing" in by_kind
    assert "vertex_sharing" in by_kind
    assert by_kind["edge_sharing"].n_pairs > 0
    assert by_kind["vertex_sharing"].n_pairs > 0

    # Strict break-even invariant: no compressed block may exceed dense storage
    for blk in op_std.near_blocks:
        if not blk.is_dense_active:
            dense_sz = len(blk.row_idx) * len(blk.col_idx)
            assert blk.storage_scalars < dense_sz


@pytest.mark.parametrize("family", ["laplace", "yukawa", "helmholtz", "stokeslet"])
def test_multi_pde_sphere_generality_bbq_off_surface_and_ratios(
    family: str,
    _sphere_p1_q10,
) -> None:
    """Verify multi-PDE direct G_full accuracy, BBQ off-surface, and honest costs."""
    sph = _sphere_p1_q10
    h_sph = sph.mean_panel_h
    param = 0.0 if family in ("laplace", "stokeslet") else (2.0 / h_sph)

    res = benchmark_compressed_bbq_case(
        sph,
        kernel_family=family,  # type: ignore[arg-type]
        param=param,
        tol=1e-8,
        n_gmres=20,
        windowed_dmk=False,
        test_off_surface=True,
        reference_sample_panels=1,
        measure_wall_applies=1,
    )

    tol_acc = 2e-6 if family == "stokeslet" else 2e-5
    assert res.greens_identity_err < tol_acc
    assert res.pde_solution_err < tol_acc
    assert res.off_surface_max_err is not None
    assert res.off_surface_max_err < tol_acc
    assert res.off_surface_bbq_balls <= 2
    assert res.comparison_label == "Compressed vs Uncompressed Polar-Duffy Reference"
    assert res.polar_duffy_report.method == "uncompressed_polar_duffy_reference"
    assert res.cost_metrics.near_long_kernel_evals == 0
    assert res.cost_metrics.near_long_upsampled_apply_flops == 0
    assert res.r_set_vs_full_svd < 0.85
    assert res.r_it_vs_polar_duffy < 1.0
    assert res.r_stor_vs_polar_duffy <= 1.0


def test_high_order_sphere_sub_1e9_and_o1_local_ball_60_targets() -> None:
    """Verify < 1e-9 direct G_full accuracy and < 1e-9 60-target BBQ ball."""
    sph = make_sphere_patch_surface(panels_per_face_side=2, quad_order=12)
    spec_sl = BBQKernelSpec("laplace", "single", 0.0)
    spec_dl = BBQKernelSpec("laplace", "double", 0.0)
    op_sl = CompressedBBQOperator(
        sph, CompressedBBQConfig(kernel=spec_sl, tol=1e-9, windowed_dmk=False)
    )
    op_dl = CompressedBBQOperator(
        sph, CompressedBBQConfig(kernel=spec_dl, tol=1e-9, windowed_dmk=False)
    )

    # 1. On-surface Green's identity & exact exterior-source PDE solution (< 1e-9)
    d_ones = op_dl.evaluate(np.ones(sph.n_nodes, dtype=np.float64))
    assert _rel_l2(d_ones, np.full(sph.n_nodes, -0.5, dtype=np.float64)) < 1e-9
    assert op_dl.cost_metrics.near_long_kernel_evals == 0
    assert (
        op_dl.last_apply_counters.near_short_matvec_flops
        == op_dl.cost_metrics.near_short_apply_flops
    )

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
    targets = x_star[None, :] - (fracs * sph.mean_panel_h)[:, None] * n_star[None, :]
    u_num = ball_sl.evaluate(targets) - ball_dl.evaluate(targets)
    u_ex, _ = greens_boundary_data_3d(targets, np.zeros_like(targets), spec_sl, x0)
    assert _rel_l2(u_num, u_ex) < 1e-9

    # 3. Direct G_full beats Uncompressed Polar-Duffy on setup, apply, storage, solve
    polar_rep = PolarDuffyQuadratureReference(
        sph, spec_dl, tol=1e-9, sample_panels=1
    ).to_report(n_gmres=20)
    cm = op_dl.cost_metrics
    comp_solve = cm.total_setup_flops + 20 * cm.total_apply_flops
    assert cm.total_setup_flops / polar_rep.total_setup_flops < 0.45
    assert cm.total_apply_flops / polar_rep.total_apply_flops < 0.80
    assert cm.total_storage_scalars / polar_rep.total_storage_scalars < 0.80
    assert comp_solve / polar_rep.solve_flops < 0.45
    del op_sl, op_dl, ball_sl, ball_dl
    gc.collect()


def test_curved_ellipsoid_and_wavy_torus_accuracy_and_ratios() -> None:
    """Verify curved 1:1.5:2.5 ellipsoid & wavy torus accuracy and honest costs."""
    ell = make_ellipsoid_patch_surface(
        panels_per_face_side=2, quad_order=8, axes=(1.0, 1.5, 2.5)
    )
    res_ell = benchmark_compressed_bbq_case(
        ell,
        kernel_family="laplace",
        tol=1e-7,
        n_gmres=20,
        windowed_dmk=False,
        test_off_surface=True,
        reference_sample_panels=1,
        measure_wall_applies=1,
    )
    assert res_ell.greens_identity_err < 1e-4
    assert res_ell.pde_solution_err < 1e-4
    assert res_ell.off_surface_max_err is not None
    assert res_ell.off_surface_max_err < 1e-4
    assert res_ell.off_surface_bbq_balls <= 2
    assert res_ell.cost_metrics.near_long_kernel_evals == 0
    assert res_ell.r_set_vs_polar_duffy < 0.75
    assert res_ell.r_sol_vs_polar_duffy < 0.75

    wavy = make_wavy_torus_patch_surface(
        n_u=8, n_v=6, quad_order=8, wave_amp=0.06, wave_m=3, wave_n=2
    )
    res_wavy = benchmark_compressed_bbq_case(
        wavy,
        kernel_family="laplace",
        tol=1e-7,
        n_gmres=20,
        windowed_dmk=False,
        test_off_surface=True,
        reference_sample_panels=1,
        measure_wall_applies=1,
    )
    assert res_wavy.greens_identity_err < 5e-5
    assert res_wavy.pde_solution_err < 5e-5
    assert res_wavy.off_surface_max_err is not None
    assert res_wavy.off_surface_max_err < 5e-5
    assert res_wavy.off_surface_bbq_balls <= 2
    assert res_wavy.cost_metrics.near_long_kernel_evals == 0
    assert res_wavy.r_set_vs_polar_duffy < 0.90
    assert res_wavy.r_sol_vs_polar_duffy < 0.90
    assert res_wavy.r_it_vs_polar_duffy < 1.0
    assert res_wavy.r_stor_vs_polar_duffy < 1.0
    del res_ell, res_wavy
    gc.collect()


def test_polar_duffy_reference_alias_and_config_validation(_sphere_p1_q6) -> None:
    """Verify PolarDuffyQuadratureReference, compat alias, and validation."""
    assert DirectRadialQuadratureReference is PolarDuffyQuadratureReference

    sph = _sphere_p1_q6
    spec = BBQKernelSpec("laplace", "double", 0.0)
    polar_ref = PolarDuffyQuadratureReference(sph, spec, tol=1e-8, sample_panels=2)
    rep = polar_ref.to_report(n_gmres=20)
    assert rep.method == "uncompressed_polar_duffy_reference"
    assert rep.total_setup_flops > 0
    assert rep.total_apply_flops > 0
    assert rep.total_storage_scalars > 0
    assert rep.solve_flops == rep.total_setup_flops + 20 * rep.total_apply_flops
    assert polar_ref.measure_near_apply_ms(n_applies=1) > 0.0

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
    assert math.isfinite(polar_ref.avg_self_quad_per_target)
