# SPDX-License-Identifier: MIT
"""Unit and regression tests for the universal O(p) target-specific local layer."""

from __future__ import annotations

import numpy as np
import pytest

from volumential.fmm.universal_target_specific import (
    ALL_UNIVERSAL_PDE_KINDS,
    AutomaticZonalExtractor,
    UniversalPDEKind,
    UniversalPDESpec,
    analyze_local_expansion_strategy,
    check_zonal_reducibility,
    eval_nonreducible_cubic_kernel,
    evaluate_direct,
    evaluate_ellipsoid_offgrid_close,
    evaluate_nonreducible_cubic_shared_ball,
    evaluate_shared_ball,
    evaluate_target_specific,
    make_all_default_pde_specs,
    select_local_expansion_strategy,
    universal_ts_c_available,
)


def _make_well_separated_ball(
    spec: UniversalPDESpec,
    *,
    n_sources: int = 48,
    n_targets: int = 5,
    r_max: float = 0.28,
    r_src_min: float = 1.1,
    r_src_max: float = 1.75,
    seed: int = 101,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate deterministic well-separated source/target geometry for a PDE."""
    rng = np.random.default_rng(seed)
    center = np.array([0.15, -0.25, 0.2], dtype=np.float64)

    dirs_s = rng.normal(size=(n_sources, 3))
    dirs_s /= np.linalg.norm(dirs_s, axis=1, keepdims=True)
    radii_s = rng.uniform(r_src_min, r_src_max, size=n_sources)

    dirs_t = rng.normal(size=(n_targets, 3))
    dirs_t /= np.linalg.norm(dirs_t, axis=1, keepdims=True)
    radii_t = rng.uniform(0.05, r_max, size=n_targets)

    if spec.kind == "anisotropic_diffusion":
        m_inv = np.linalg.inv(spec.whitening_matrix)
        sources = center[None, :] + (dirs_s * radii_s[:, None]) @ m_inv.T
        targets = center[None, :] + (dirs_t * radii_t[:, None]) @ m_inv.T
    else:
        sources = center[None, :] + dirs_s * radii_s[:, None]
        targets = center[None, :] + dirs_t * radii_t[:, None]

    # Include an exact ball-center target (r = 0) to verify pole-free behavior
    targets[0] = center

    normals = rng.normal(size=(n_sources, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)

    if spec.is_vector:
        strengths = rng.normal(size=(n_sources, 3))
    elif spec.is_complex:
        strengths = rng.normal(size=n_sources) + 0.5j * rng.normal(size=n_sources)
    else:
        strengths = rng.normal(size=n_sources)

    dipoles = (
        rng.normal(size=n_sources) + 0.3j * rng.normal(size=n_sources)
        if spec.is_complex
        else rng.normal(size=n_sources)
    )
    return center, sources, targets, strengths, normals, dipoles


def test_c99_backend_available() -> None:
    """Verify that the compiled C99+OpenMP backend builds and loads cleanly."""
    assert universal_ts_c_available()


@pytest.mark.parametrize("kind", ALL_UNIVERSAL_PDE_KINDS)
def test_all_pdes_monopole_ts_vs_shared_ball_and_convergence(
    kind: UniversalPDEKind,
) -> None:
    """Prove exact O(p) == O(p^2) identity (<= 1e-12) and exponential convergence."""
    spec = UniversalPDESpec(kind=kind)
    center, sources, targets, strengths, _, _ = _make_well_separated_ball(
        spec, seed=200 + ALL_UNIVERSAL_PDE_KINDS.index(kind)
    )
    v_exact = evaluate_direct(spec, sources, strengths, targets)
    denom = float(np.max(np.abs(v_exact))) + 1e-300

    errs_vs_exact: list[float] = []
    for order in (8, 12, 16):
        v_ts = evaluate_target_specific(
            spec, sources, strengths, targets, center, order, use_c=True
        )
        v_sb = evaluate_shared_ball(
            spec, sources, strengths, targets, center, order, use_c=True
        )
        e_ts_sb = float(np.max(np.abs(v_ts - v_sb))) / denom
        assert e_ts_sb <= 1e-12, f"{kind} p={order}: TS vs SB = {e_ts_sb:.2e}"

        if order == 12:
            v_np = evaluate_target_specific(
                spec, sources, strengths, targets, center, order, use_c=False
            )
            e_ts_np = float(np.max(np.abs(v_ts - v_np))) / denom
            assert e_ts_np <= 1e-12, f"{kind}: C vs NumPy = {e_ts_np:.2e}"

        errs_vs_exact.append(float(np.max(np.abs(v_ts - v_exact))) / denom)

    # Exponential convergence with order p
    assert errs_vs_exact[1] <= errs_vs_exact[0] + 1e-14
    assert errs_vs_exact[2] <= errs_vs_exact[1] + 1e-14
    assert errs_vs_exact[2] <= 1e-10, (
        f"{kind} p=16 vs exact = {errs_vs_exact[2]:.2e}"
    )


@pytest.mark.parametrize(
    "kind",
    [k for k in ALL_UNIVERSAL_PDE_KINDS if k not in ("stokes", "navier_elasticity")],
)
def test_all_scalar_pdes_normal_dipole_parity_and_accuracy(
    kind: UniversalPDEKind,
) -> None:
    """Verify exact O(p) == O(p^2) and C == NumPy parity for normal dipoles."""
    spec = UniversalPDESpec(kind=kind)
    center, sources, targets, _, normals, dipoles = _make_well_separated_ball(
        spec, seed=300 + ALL_UNIVERSAL_PDE_KINDS.index(kind)
    )
    order = 14
    v_ts = evaluate_target_specific(
        spec,
        sources,
        None,
        targets,
        center,
        order,
        normals=normals,
        dipoles=dipoles,
        use_c=True,
    )
    v_np = evaluate_target_specific(
        spec,
        sources,
        None,
        targets,
        center,
        order,
        normals=normals,
        dipoles=dipoles,
        use_c=False,
    )
    v_sb = evaluate_shared_ball(
        spec,
        sources,
        None,
        targets,
        center,
        order,
        normals=normals,
        dipoles=dipoles,
        use_c=True,
    )
    v_ex = evaluate_direct(
        spec, sources, None, targets, normals=normals, dipoles=dipoles
    )
    denom = float(np.max(np.abs(v_ex))) + 1e-300
    assert float(np.max(np.abs(v_ts - v_sb))) / denom <= 1e-12
    assert float(np.max(np.abs(v_ts - v_np))) / denom <= 1e-12
    assert float(np.max(np.abs(v_ts - v_ex))) / denom <= 5e-9


def test_automatic_extractor_matches_analytical_scalar_recurrences() -> None:
    """Verify AutomaticZonalExtractor matches exact analytical O(p) to <= 1e-12."""
    order = 12
    for kind in ("laplace", "yukawa", "biharmonic", "modified_biharmonic"):
        spec = UniversalPDESpec(kind=kind)
        center, sources, targets, charges, normals, dipoles = (
            _make_well_separated_ball(
                spec, r_max=0.30, r_src_min=1.05, r_src_max=1.8
            )
        )
        tbl = AutomaticZonalExtractor.build_scalar_table(
            spec.radial_kernel_scalar,
            order,
            r_max=0.32,
            r_min_src=1.0,
            r_max_src=1.85,
        )
        # Monopole parity against analytical O(p) recurrence
        v_auto = AutomaticZonalExtractor.evaluate_scalar(
            tbl, sources, charges, targets, center, use_c=True
        )
        v_anal = evaluate_target_specific(
            spec, sources, charges, targets, center, order, use_c=True
        )
        denom = float(np.max(np.abs(v_anal))) + 1e-300
        assert float(np.max(np.abs(v_auto - v_anal))) / denom <= 1e-12

        # Normal-dipole parity against analytical O(p) recurrence
        d_auto = AutomaticZonalExtractor.evaluate_scalar(
            tbl,
            sources,
            None,
            targets,
            center,
            normals=normals,
            dipoles=dipoles,
            use_c=True,
        )
        d_anal = evaluate_target_specific(
            spec,
            sources,
            None,
            targets,
            center,
            order,
            normals=normals,
            dipoles=dipoles,
            use_c=True,
        )
        d_denom = float(np.max(np.abs(d_anal))) + 1e-300
        assert float(np.max(np.abs(d_auto - d_anal))) / d_denom <= 1e-11

    # Also verify direct 1D meridian extraction formula on fractional Laplacian
    spec_frac = UniversalPDESpec(kind="fractional_laplacian", fractional_s=0.5)
    gl = AutomaticZonalExtractor.extract_scalar_zonal_coeffs(
        spec_frac.radial_kernel_scalar, 0.25, 1.2, 16
    )
    assert gl.shape == (17,)
    # Check against exact kernel at t = 0.37
    t_val = 0.37
    d_val = np.sqrt(0.25**2 + 1.2**2 - 2.0 * 0.25 * 1.2 * t_val)
    p_vals = np.polynomial.legendre.legvander(np.array([t_val]), 16)[0]
    approx = float(gl @ p_vals)
    exact = float(spec_frac.radial_kernel_scalar(np.array([d_val]))[0])
    assert abs(approx - exact) / abs(exact) <= 1e-11


@pytest.mark.parametrize("kind", ["stokes", "navier_elasticity"])
def test_automatic_extractor_vector_5_invariant(kind: UniversalPDEKind) -> None:
    """Verify formula-free 5-invariant vector extractor on Stokes & Kelvinlet."""
    spec = UniversalPDESpec(kind=kind)
    order = 14
    center, sources, targets, forces, _, _ = _make_well_separated_ball(
        spec, r_max=0.28, r_src_min=1.1, r_src_max=1.75, seed=77
    )
    vtbl = AutomaticZonalExtractor.build_vector_table(
        spec.tensor_kernel_eval, order, r_max=0.30, r_min_src=1.05, r_max_src=1.80
    )
    v_auto_c = AutomaticZonalExtractor.evaluate_vector(
        vtbl, sources, forces, targets, center, use_c=True
    )
    v_auto_np = AutomaticZonalExtractor.evaluate_vector(
        vtbl, sources, forces, targets, center, use_c=False
    )
    v_ex = evaluate_direct(spec, sources, forces, targets)
    denom = float(np.max(np.abs(v_ex))) + 1e-300
    assert float(np.max(np.abs(v_auto_c - v_auto_np))) / denom <= 1e-13
    assert float(np.max(np.abs(v_auto_c - v_ex))) / denom <= 1e-9


def test_stokes_divergence_free_and_kelvinlet_symmetry() -> None:
    """Verify physical PDE invariants: div(u) = 0 for truncated O(p) Stokeslet."""
    spec_stokes = UniversalPDESpec(kind="stokes", mu=1.2)
    center, sources, _, forces, _, _ = _make_well_separated_ball(
        spec_stokes, n_sources=24, n_targets=1, seed=99
    )
    x0 = center + np.array([0.12, -0.09, 0.14])
    eps = 1e-6
    pts = np.vstack(
        [
            x0 + eps * np.eye(3)[0],
            x0 - eps * np.eye(3)[0],
            x0 + eps * np.eye(3)[1],
            x0 - eps * np.eye(3)[1],
            x0 + eps * np.eye(3)[2],
            x0 - eps * np.eye(3)[2],
        ]
    )
    u = evaluate_target_specific(spec_stokes, sources, forces, pts, center, order=8)
    div_u = ((u[0, 0] - u[1, 0]) + (u[2, 1] - u[3, 1]) + (u[4, 2] - u[5, 2])) / (
        2.0 * eps
    )
    scale = float(np.linalg.norm(u[0])) + 1e-300
    assert abs(div_u) / scale <= 1e-9

    # Verify Kelvinlet Green's tensor symmetry K_{ab}(x, y) == K_{ba}(x, y)
    spec_nav = UniversalPDESpec(kind="navier_elasticity", mu=1.0, nu=0.33)
    src1 = (center + np.array([-0.8, 0.6, 0.7]))[None, :]
    tgt1 = x0[None, :]
    cols = []
    for a in range(3):
        f_unit = np.zeros((1, 3))
        f_unit[0, a] = 1.0
        cols.append(
            evaluate_target_specific(spec_nav, src1, f_unit, tgt1, center, order=6)[
                0
            ]
        )
    k_mat = np.column_stack(cols)
    assert float(np.max(np.abs(k_mat - k_mat.T))) <= 1e-15


def test_openmp_multithreaded_consistency() -> None:
    """Verify batched 1-thread vs 4-thread OpenMP outputs agree to machine eps."""
    rng = np.random.default_rng(55)
    n_balls = 16
    n_src = 96
    centers = rng.uniform(-0.2, 0.2, size=(n_balls, 3))
    dirs_s = rng.normal(size=(n_src, 3))
    dirs_s /= np.linalg.norm(dirs_s, axis=1, keepdims=True)
    sources = dirs_s * rng.uniform(1.6, 2.4, size=(n_src, 1))
    dirs_t = rng.normal(size=(n_balls, 3))
    dirs_t /= np.linalg.norm(dirs_t, axis=1, keepdims=True)
    targets = centers + dirs_t * rng.uniform(0.05, 0.25, size=(n_balls, 1))
    t_off = np.arange(0, n_balls + 1, dtype=np.int32)
    charges = rng.normal(size=n_src)
    forces = rng.normal(size=(n_src, 3))

    for kind in (
        "laplace",
        "yukawa",
        "helmholtz",
        "navier_elasticity",
        "windowed_rke_erf",
    ):
        spec = UniversalPDESpec(kind=kind)
        st = forces if spec.is_vector else charges
        v1 = evaluate_target_specific(
            spec, sources, st, targets, centers, 10, tgt_offsets=t_off, n_threads=1
        )
        v4 = evaluate_target_specific(
            spec, sources, st, targets, centers, 10, tgt_offsets=t_off, n_threads=4
        )
        denom = float(np.max(np.abs(v1))) + 1e-300
        assert float(np.max(np.abs(v1 - v4))) / denom <= 1e-14

        s1 = evaluate_shared_ball(
            spec, sources, st, targets, centers, 10, tgt_offsets=t_off, n_threads=1
        )
        s4 = evaluate_shared_ball(
            spec, sources, st, targets, centers, 10, tgt_offsets=t_off, n_threads=4
        )
        assert float(np.max(np.abs(s1 - s4))) / denom <= 1e-14


def test_strategy_selector_regimes_and_crossover() -> None:
    """Verify regime selector across sparse, dense, and non-reducible cases."""
    # Per-target ball (M = 1) and sparse adaptive List-4 leaf (M < p)
    assert (
        select_local_expansion_strategy(500, 1, 12, "isotropic") == "target_specific"
    )
    assert (
        select_local_expansion_strategy(500, 4, 12, "affine_isotropic")
        == "target_specific"
    )
    assert (
        select_local_expansion_strategy(500, 8, 12, "gauge_isotropic")
        == "target_specific"
    )

    # Dense shared ball (M >> p) routes to shared_ball
    assert (
        select_local_expansion_strategy(500, 169, 12, "isotropic") == "shared_ball"
    )
    assert select_local_expansion_strategy(500, 64, 10, "isotropic") == "shared_ball"

    # Non-reducible PDE ALWAYS routes to shared_ball even at M = 1
    assert (
        select_local_expansion_strategy(500, 1, 16, "non_reducible") == "shared_ball"
    )
    rec = analyze_local_expansion_strategy(500, 1, 12, "non_reducible")
    assert rec.strategy == "shared_ball"
    assert rec.crossover_targets == 0.0
    assert "SO(3)" in rec.reason


def test_nonreducible_cubic_control_case() -> None:
    """Verify cubic kernel fails 1D zonal collapse but converges in 3D ball."""
    probe_iso = check_zonal_reducibility(
        lambda d: 1.0 / (4.0 * np.pi * np.linalg.norm(d, axis=-1))
    )
    assert probe_iso["is_zonal_reducible"] is True
    assert probe_iso["max_rotational_rel_err"] <= 1e-14
    assert probe_iso["recommended_symmetry"] == "isotropic"

    probe_cub = check_zonal_reducibility(eval_nonreducible_cubic_kernel)
    assert probe_cub["is_zonal_reducible"] is False
    assert probe_cub["max_rotational_rel_err"] > 0.05
    assert probe_cub["recommended_symmetry"] == "non_reducible"
    assert (
        select_local_expansion_strategy(
            200, 1, 12, probe_cub["recommended_symmetry"]
        )
        == "shared_ball"
    )

    # Demonstrate that naive 1D meridian extraction along one axis cannot represent
    # the 3D cubic kernel at arbitrary rotated targets (O(1) error > 1%), whereas
    # the 3D tensor-Legendre shared-ball expansion converges to <= 1e-9.
    rng = np.random.default_rng(321)
    center = np.zeros(3)
    dirs_s = rng.normal(size=(40, 3))
    dirs_s /= np.linalg.norm(dirs_s, axis=1, keepdims=True)
    sources = dirs_s * rng.uniform(1.2, 1.8, size=(40, 1))
    charges = rng.normal(size=40)
    dirs_t = rng.normal(size=(8, 3))
    dirs_t /= np.linalg.norm(dirs_t, axis=1, keepdims=True)
    targets = dirs_t * rng.uniform(0.1, 0.3, size=(8, 1))

    v_exact = (
        eval_nonreducible_cubic_kernel(targets[:, None, :] - sources[None, :, :])
        @ charges
    )
    denom = float(np.max(np.abs(v_exact)))

    # Naive 1D radial approximation along the x-axis G(d, 0, 0)
    naive_tbl = AutomaticZonalExtractor.build_scalar_table(
        lambda d: eval_nonreducible_cubic_kernel(
            np.stack([d, np.zeros_like(d), np.zeros_like(d)], axis=-1)
        ),
        order=14,
        r_max=0.35,
        r_min_src=1.15,
        r_max_src=1.85,
    )
    v_naive = AutomaticZonalExtractor.evaluate_scalar(
        naive_tbl, sources, charges, targets, center
    )
    err_naive = float(np.max(np.abs(v_naive - v_exact))) / denom
    assert err_naive > 0.01

    v_sb = evaluate_nonreducible_cubic_shared_ball(
        sources, charges, targets, center, radius=0.35, order=12
    )
    err_sb = float(np.max(np.abs(v_sb - v_exact))) / denom
    assert err_sb <= 1e-9


@pytest.mark.parametrize(
    "kind",
    [
        "anisotropic_diffusion",
        "advection_diffusion",
        "biharmonic",
        "navier_elasticity",
        "fractional_laplacian",
    ],
)
def test_offgrid_curved_triaxial_ellipsoid_accuracy(kind: UniversalPDEKind) -> None:
    """Verify <= 1e-10 accuracy for close off-grid ellipsoid query targets."""
    spec = UniversalPDESpec(kind=kind)
    res = evaluate_ellipsoid_offgrid_close(
        spec,
        order=16,
        n_targets=16,
        offset_dist=0.02,
        center_shift=0.08,
        well_sep_ratio=4.2,
        n_theta=18,
        n_phi=36,
        n_threads=1,
    )
    assert res["far_fraction"] >= 0.70
    assert res["rel_err_ts_vs_sb"] <= 1e-12
    assert res["max_rel_err_ts_vs_exact"] <= 1e-10


def test_spec_defaults_and_validation() -> None:
    """Verify default spec factory and clear error messages on invalid arguments."""
    specs = make_all_default_pde_specs()
    assert tuple(specs.keys()) == ALL_UNIVERSAL_PDE_KINDS
    with pytest.raises(ValueError, match="kappa"):
        UniversalPDESpec(kind="yukawa", kappa=-1.0)
    with pytest.raises(ValueError, match="wavenumber"):
        UniversalPDESpec(kind="helmholtz", wavenumber=0.0)
    with pytest.raises(ValueError, match="nu"):
        UniversalPDESpec(kind="navier_elasticity", nu=0.5)
    with pytest.raises(ValueError, match="fractional_laplacian"):
        UniversalPDESpec(kind="fractional_laplacian", fractional_s=1.5)
    with pytest.raises(ValueError, match="sigma"):
        UniversalPDESpec(kind="windowed_rke_erf", sigma=0.0)
    with pytest.raises(ValueError, match="pde_symmetry"):
        select_local_expansion_strategy(10, 1, 8, "invalid")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kind",
    [
        "laplace",
        "yukawa",
        "helmholtz",
        "biharmonic",
        "stokes",
        "fractional_laplacian",
    ],
)
def test_fp32_precision_and_gradient_evaluation(kind: UniversalPDEKind) -> None:
    """Verify native fp32 precision and target gradient evaluation across PDEs."""
    spec = UniversalPDESpec(kind=kind)
    center, sources, targets, strengths, _, _ = _make_well_separated_ball(
        spec, seed=500 + ALL_UNIVERSAL_PDE_KINDS.index(kind)
    )
    v_ex, g_ex = evaluate_direct(spec, sources, strengths, targets, return_grad=True)
    _v_ts, g_ts = evaluate_target_specific(
        spec, sources, strengths, targets, center, 14, return_grad=True
    )
    _v_sb, g_sb = evaluate_shared_ball(
        spec, sources, strengths, targets, center, 14, return_grad=True
    )
    g_den = float(np.max(np.abs(g_ex))) + 1e-300
    assert float(np.max(np.abs(g_ts - g_ex))) / g_den <= 1e-8
    assert float(np.max(np.abs(g_sb - g_ex))) / g_den <= 1e-8

    exp_dt = np.complex64 if spec.is_complex else np.float32
    v32, g32 = evaluate_target_specific(
        spec,
        sources.astype(np.float32),
        strengths.astype(exp_dt),
        targets.astype(np.float32),
        center.astype(np.float32),
        10,
        precision="fp32",
        return_grad=True,
    )
    assert v32.dtype == exp_dt
    assert g32.dtype == exp_dt
    assert (
        float(np.max(np.abs(v32 - v_ex))) / (float(np.max(np.abs(v_ex))) + 1e-300)
        <= 1e-5
    )
    assert float(np.max(np.abs(g32 - g_ex))) / g_den <= 2e-5
