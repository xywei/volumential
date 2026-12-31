# SPDX-License-Identifier: MIT
"""Unit and integration tests for fast compiled BBQ (Ball + RKE) evaluators."""

from __future__ import annotations

import gc
import shutil

import numpy as np
import pytest

from volumential.fmm.bbq_fast_eval import (
    BallLocalExpansionBBQ,
    CompiledPolarDuffyReference,
    CompiledQBXBaseline,
    FastBBQEvaluator,
    FastBBQOperatorSpec,
    HybridPrecomputeBBQ,
    TargetSpecificBBQ,
    TwoLevelSpectralPreconditioner,
    bbq_fast_backend_available,
    bbq_fast_backend_info,
    estimate_breakeven_evals,
    eval_reducible_pde_addition_theorem,
)
from volumential.fmm.compressed_bbq import (
    BBQKernelSpec,
    IntrinsicPatchSurface,
    greens_boundary_data_3d,
    make_ellipsoid_patch_surface,
    make_sphere_patch_surface,
    make_wavy_torus_patch_surface,
)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    """Return relative L2 error ``||a - b||_2 / max(||b||_2, 1e-30)``."""
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-30))


def _eval_off_surface_potential(
    surface: IntrinsicPatchSurface,
    targets: np.ndarray,
    density: np.ndarray,
    spec: FastBBQOperatorSpec,
) -> np.ndarray:
    """Evaluate well-separated off-surface potential ``beta*D + gamma*S``."""
    from volumential.fmm.compressed_bbq import eval_windowed_kernel

    sw = density.reshape(surface.n_nodes) * surface.quad_weights
    diff = targets[:, None, :] - surface.nodes[None, :, :]
    dt = (
        np.complex128
        if (spec.is_complex or bool(np.iscomplexobj(density)))
        else np.float64
    )
    out = np.zeros(len(targets), dtype=dt)
    if spec.has_dl:
        k_dl = eval_windowed_kernel(
            diff,
            surface.normals[None, :, :],
            BBQKernelSpec(spec.family, "double", spec.param),
            part="full",
        )
        b_c = (
            complex(spec.beta_dl)
            if dt == np.complex128
            else float(complex(spec.beta_dl).real)
        )
        out = out + b_c * (k_dl @ sw)
    if spec.has_sl:
        k_sl = eval_windowed_kernel(
            diff,
            None,
            BBQKernelSpec(spec.family, "single", spec.param),
            part="full",
        )
        g_c = (
            complex(spec.gamma_sl)
            if dt == np.complex128
            else float(complex(spec.gamma_sl).real)
        )
        out = out + g_c * (k_sl @ sw)
    return out


@pytest.fixture(scope="module")
def sphere_surface() -> IntrinsicPatchSurface:
    """Build a moderate-resolution sphere surface for fast accuracy checks."""
    return make_sphere_patch_surface(
        panels_per_face_side=2, quad_order=12, radius=1.0
    )


@pytest.fixture(scope="module")
def ellipsoid_small_surface() -> IntrinsicPatchSurface:
    """Build a compact triaxial ellipsoid surface for fast operator-parity checks."""
    return make_ellipsoid_patch_surface(
        panels_per_face_side=2, quad_order=8, axes=(1.3, 1.0, 0.7)
    )


@pytest.fixture(scope="module")
def ellipsoid_surface() -> IntrinsicPatchSurface:
    """Build a non-symmetric triaxial ellipsoid (1.3 x 1.0 x 0.7) surface."""
    return make_ellipsoid_patch_surface(
        panels_per_face_side=4, quad_order=10, axes=(1.3, 1.0, 0.7)
    )


@pytest.fixture(scope="module")
def wavy_torus_surface() -> IntrinsicPatchSurface:
    """Build a non-symmetric wavy torus surface with varying curvature."""
    return make_wavy_torus_patch_surface(
        n_u=16,
        n_v=8,
        quad_order=12,
        major_radius=1.0,
        minor_radius=0.35,
        wave_amp=0.05,
        wave_m=3,
        wave_n=2,
    )


def test_backend_info_and_availability() -> None:
    """Verify compiled C99+OpenMP BBQ (Ball + RKE) backend info metadata."""
    avail = bbq_fast_backend_available()
    info = bbq_fast_backend_info()
    assert isinstance(avail, bool)
    assert info["available"] is avail
    assert isinstance(info["flags"], list)
    assert isinstance(info["openmp"], bool)
    if shutil.which("gcc") is not None or shutil.which("cc") is not None:
        assert avail, f"C compiler available but native BBQ backend failed: {info}"


@pytest.mark.parametrize(
    ("family", "param"),
    [
        ("laplace", 0.0),
        ("yukawa", 2.0),
        ("helmholtz", 3.0),
    ],
)
def test_ball_local_and_target_specific_accuracy_sphere_all_pdes(
    sphere_surface: IntrinsicPatchSurface,
    family: str,
    param: float,
) -> None:
    """Verify <= 1e-9 Green's identity accuracy on a sphere for all 3 PDEs."""
    src_ext = np.array([3.2, -2.6, 2.1], dtype=np.float64)
    u, dudn = greens_boundary_data_3d(
        sphere_surface.nodes,
        sphere_surface.normals,
        BBQKernelSpec(family, "single", param),  # type: ignore[arg-type]
        src_ext,
    )
    spec_dl = FastBBQOperatorSpec(
        family=family,
        param=param,
        alpha=0.0,
        beta_dl=1.0,
        gamma_sl=0.0,  # type: ignore[arg-type]
    )
    spec_sl = FastBBQOperatorSpec(
        family=family,
        param=param,
        alpha=0.0,
        beta_dl=0.0,
        gamma_sl=1.0,  # type: ignore[arg-type]
    )
    op_dl = BallLocalExpansionBBQ(sphere_surface, spec_dl, tol=1e-9, n_threads=0)
    op_sl = BallLocalExpansionBBQ(sphere_surface, spec_sl, tol=1e-9, n_threads=0)
    y_bl_dl = op_dl.apply(u)
    y_bl_sl = op_sl.apply(dudn)
    err_bl = _rel_l2(y_bl_dl - y_bl_sl, -0.5 * u)
    assert err_bl <= 1e-9, f"Sphere {family} BallLocal Green err={err_bl:.3e} > 1e-9"

    # Target-Specific O(p) addition-theorem BBQ (both off_surface and patch_center)
    ts_off_dl = TargetSpecificBBQ(
        sphere_surface,
        spec_dl,
        tol=1e-9,
        ball_center_mode="off_surface",
        n_threads=0,
    )
    ts_off_sl = TargetSpecificBBQ(
        sphere_surface,
        spec_sl,
        tol=1e-9,
        ball_center_mode="off_surface",
        n_threads=0,
    )
    err_ts = _rel_l2(ts_off_dl.apply(u) - ts_off_sl.apply(dudn), -0.5 * u)
    assert err_ts <= 1e-9, f"Sphere {family} TargetSpecific Green err={err_ts:.3e}"

    if family in ("laplace", "helmholtz"):
        ts_pc_dl = TargetSpecificBBQ(
            sphere_surface,
            spec_dl,
            tol=1e-9,
            ball_center_mode="patch_center",
            n_threads=0,
        )
        assert _rel_l2(ts_pc_dl.apply(u), y_bl_dl) <= 1e-13
    gc.collect()


@pytest.mark.parametrize(
    ("geom", "family", "param"),
    [
        ("ellipsoid", "laplace", 0.0),
        ("ellipsoid", "yukawa", 2.0),
        ("wavy_torus", "laplace", 0.0),
        ("wavy_torus", "helmholtz", 3.0),
    ],
)
def test_ball_local_accuracy_ellipsoid_and_wavy_torus(
    ellipsoid_surface: IntrinsicPatchSurface,
    wavy_torus_surface: IntrinsicPatchSurface,
    geom: str,
    family: str,
    param: float,
) -> None:
    """Verify <= 1e-9 accuracy on non-symmetric Ellipsoid & Wavy Torus."""
    src_ext = np.array([3.4, -2.7, 2.2], dtype=np.float64)
    surf = ellipsoid_surface if geom == "ellipsoid" else wavy_torus_surface
    u, dudn = greens_boundary_data_3d(
        surf.nodes,
        surf.normals,
        BBQKernelSpec(family, "single", param),  # type: ignore[arg-type]
        src_ext,
    )
    op_dl = BallLocalExpansionBBQ(
        surf,
        FastBBQOperatorSpec(
            family=family, param=param, alpha=0.0, beta_dl=1.0, gamma_sl=0.0
        ),  # type: ignore[arg-type]
        tol=1e-9,
        n_threads=0,
    )
    op_sl = BallLocalExpansionBBQ(
        surf,
        FastBBQOperatorSpec(
            family=family, param=param, alpha=0.0, beta_dl=0.0, gamma_sl=1.0
        ),  # type: ignore[arg-type]
        tol=1e-9,
        n_threads=0,
    )
    err = _rel_l2(op_dl.apply(u) - op_sl.apply(dudn), -0.5 * u)
    assert err <= 1e-9, f"{surf.name} {family} Green err={err:.3e} > 1e-9"
    del op_dl, op_sl
    gc.collect()


def test_reducible_pde_addition_theorem_all_four() -> None:
    """Verify O(p) Legendre addition-theorem reduction on 4 reducible PDEs."""
    rng = np.random.default_rng(11)
    center = np.array([0.1, -0.05, 0.08], dtype=np.float64)
    targets = center[None, :] + 0.14 * rng.standard_normal((10, 3))
    sources = center[None, :] + 1.6 * (
        rng.standard_normal((20, 3)) + np.array([2.4, 0.0, 0.0])
    )
    weights = rng.standard_normal(20)
    diff = targets[:, None, :] - sources[None, :, :]
    r = np.linalg.norm(diff, axis=-1)

    # 1. Biharmonic: G(x, y) = -|x - y| / (8 * pi)
    ref_bih = (-r / (8.0 * np.pi)) @ weights
    got_bih = eval_reducible_pde_addition_theorem(
        targets, center, sources, weights, pde="biharmonic", order=16
    )
    assert _rel_l2(got_bih, ref_bih) < 1e-12

    # 2. Modified biharmonic: G(x, y) = (1 - exp(-kappa*r)) / (4*pi*kappa^2*r)
    kap = 2.0
    ref_mbih = ((1.0 - np.exp(-kap * r)) / (4.0 * np.pi * kap * kap * r)) @ weights
    got_mbih = eval_reducible_pde_addition_theorem(
        targets,
        center,
        sources,
        weights,
        pde="modified_biharmonic",
        order=16,
        param=kap,
    )
    assert _rel_l2(got_mbih, ref_mbih) < 1e-11

    # 3. Rotated anisotropic diffusion via A^{-1/2} whitening -> Laplace
    a_mat = np.array(
        [[2.4, 0.5, -0.25], [0.5, 1.5, 0.2], [-0.25, 0.2, 0.95]], dtype=np.float64
    )
    a_inv = np.linalg.inv(a_mat)
    r_aniso = np.sqrt(np.einsum("ijk,kl,ijl->ij", diff, a_inv, diff))
    ref_aniso = (
        1.0 / (4.0 * np.pi * np.sqrt(np.linalg.det(a_mat)) * r_aniso)
    ) @ weights
    got_aniso = eval_reducible_pde_addition_theorem(
        targets,
        center,
        sources,
        weights,
        pde="anisotropic_diffusion",
        order=16,
        aniso_matrix=a_mat,
    )
    assert _rel_l2(got_aniso, ref_aniso) < 1e-10

    # 4. Advection-diffusion via exp(b . (x - y)) gauge -> Yukawa
    b_vec = np.array([0.6, -0.4, 0.35], dtype=np.float64)
    c0 = 1.5
    k_eff = float(np.sqrt(np.dot(b_vec, b_vec) + c0))
    ref_adv = (
        np.exp(np.einsum("ijk,k->ij", diff, b_vec))
        * np.exp(-k_eff * r)
        / (4.0 * np.pi * r)
    ) @ weights
    got_adv = eval_reducible_pde_addition_theorem(
        targets,
        center,
        sources,
        weights,
        pde="advection_diffusion",
        order=16,
        param=c0,
        drift_vec=b_vec,
    )
    assert _rel_l2(got_adv, ref_adv) < 1e-10


@pytest.mark.parametrize(
    ("family", "param", "alpha", "beta", "gamma"),
    [
        ("laplace", 0.0, -0.5, 1.0, 0.0),
        ("yukawa", 2.0, -0.5, 1.0, 0.0),
        ("helmholtz", 3.0, 0.5, 1.0, -3.0j),
    ],
)
def test_consistency_zero_kernel_evals_and_storage_invariant(
    ellipsoid_small_surface: IntrinsicPatchSurface,
    family: str,
    param: float,
    alpha: float,
    beta: float,
    gamma: complex | float,
) -> None:
    """Verify <= 1e-9 parity, zero near kernel evals, and storage <= dense."""
    surf = ellipsoid_small_surface
    spec = FastBBQOperatorSpec(
        family=family,  # type: ignore[arg-type]
        param=param,
        alpha=alpha,
        beta_dl=beta,
        gamma_sl=gamma,
    )
    src_ext = np.array([3.2, -2.5, 2.0], dtype=np.float64)
    u, _ = greens_boundary_data_3d(
        surf.nodes,
        surf.normals,
        BBQKernelSpec(family, "single", param),  # type: ignore[arg-type]
        src_ext,
    )

    op_bl = BallLocalExpansionBBQ(surf, spec, tol=1e-9, n_threads=0)
    op_ts = TargetSpecificBBQ(
        surf, spec, tol=1e-9, ball_center_mode="off_surface", n_threads=0
    )
    op_bp = HybridPrecomputeBBQ(
        surf, spec, tol=1e-9, compression="ball_p2l_l2p", n_threads=0
    )
    op_svd = HybridPrecomputeBBQ(
        surf, spec, tol=1e-9, compression="adaptive_svd", n_threads=0
    )
    op_den = HybridPrecomputeBBQ(
        surf, spec, tol=1e-9, compression="dense", n_threads=0
    )

    y_bl = op_bl.apply(u)
    y_ts = op_ts.apply(u)
    y_bp = op_bp.apply(u)
    y_svd = op_svd.apply(u)
    y_den = op_den.apply(u)

    # 1. Consistency <= 1e-9 across all BBQ (Ball + RKE) evaluators
    assert _rel_l2(y_bl, y_ts) <= 1e-9
    assert _rel_l2(y_bl, y_bp) <= 1e-9
    assert _rel_l2(y_bl, y_svd) <= 1e-9
    assert _rel_l2(y_bp, y_den) <= 1e-9
    assert _rel_l2(y_svd, y_den) <= 1e-9

    # 2. Strict zero runtime near-field kernel evaluations invariant
    for op_h in (op_bp, op_svd, op_den):
        assert op_h.last_stats is not None
        assert op_h.last_stats.runtime_near_kernel_evals == 0
        assert op_h.total_runtime_near_kernel_evals == 0

    # 3. Strict storage invariant: hybrid_floats <= dense_floats on EVERY pair class!
    for op_h in (op_bp, op_svd):
        assert op_h.near_storage_floats <= op_den.near_storage_floats
        assert op_h.pair_class_stats
        for pcs in op_h.pair_class_stats:
            assert pcs.storage_floats <= pcs.dense_equivalent_floats, (
                f"{op_h.compression} {pcs.pair_kind}: "
                f"{pcs.storage_floats} > {pcs.dense_equivalent_floats}"
            )
            assert 0.0 <= pcs.dense_fallback_fraction <= 1.0

    # Adaptive compression should strictly reduce near storage vs dense
    assert op_svd.near_storage_floats < op_den.near_storage_floats


def test_auto_dispatch_and_gmres_preconditioning_all_pdes(
    ellipsoid_small_surface: IntrinsicPatchSurface,
) -> None:
    """Verify mode='auto'/'target_specific' dispatch and GMRES preconditioning."""
    ell = ellipsoid_small_surface
    spec_lap = FastBBQOperatorSpec(
        "laplace", 0.0, alpha=-0.5, beta_dl=1.0, gamma_sl=0.0
    )

    # Verify auto dispatch selects ball_local below breakeven and hybrid above
    be = estimate_breakeven_evals(ell, spec_lap, tol=1e-8)
    assert be >= 2
    ev_single = FastBBQEvaluator(
        ell, spec_lap, mode="auto", expected_evals=1, tol=1e-8, n_threads=0
    )
    assert ev_single.resolved_mode == "ball_local"
    assert isinstance(ev_single.backend, BallLocalExpansionBBQ)

    ev_ts = FastBBQEvaluator(
        ell, spec_lap, mode="target_specific", tol=1e-8, n_threads=0
    )
    assert ev_ts.resolved_mode == "target_specific"
    assert isinstance(ev_ts.backend, TargetSpecificBBQ)

    ev_multi = FastBBQEvaluator(
        ell, spec_lap, mode="auto", expected_evals=max(be, 10), tol=1e-8, n_threads=0
    )
    assert ev_multi.resolved_mode == "hybrid_precompute"
    assert isinstance(ev_multi.backend, HybridPrecomputeBBQ)

    # Verify GMRES convergence with & without TwoLevelSpectralPreconditioner
    src_ext = np.array([3.3, -2.4, 2.0], dtype=np.float64)
    src_int = np.array([0.2, -0.15, 0.1], dtype=np.float64)
    test_int = np.array([[0.25, -0.1, 0.05], [-0.2, 0.15, -0.05]], dtype=np.float64)
    test_ext = np.array([[2.6, 1.8, -1.5], [-2.1, -1.9, 1.7]], dtype=np.float64)

    for family, param, alpha, beta, gamma, is_exterior in (
        ("laplace", 0.0, -0.5, 1.0, 0.0, False),
        ("yukawa", 2.0, -0.5, 1.0, 0.0, False),
        ("helmholtz", 3.0, 0.5, 1.0, -3.0j, True),
    ):
        spec = FastBBQOperatorSpec(
            family=family,  # type: ignore[arg-type]
            param=param,
            alpha=alpha,
            beta_dl=beta,
            gamma_sl=gamma,
        )
        src_pt = src_int if is_exterior else src_ext
        test_pts = test_ext if is_exterior else test_int
        rhs, _ = greens_boundary_data_3d(
            ell.nodes,
            ell.normals,
            BBQKernelSpec(family, "single", param),  # type: ignore[arg-type]
            src_pt,
        )
        u_exact, _ = greens_boundary_data_3d(
            test_pts,
            np.zeros_like(test_pts),
            BBQKernelSpec(family, "single", param),  # type: ignore[arg-type]
            src_pt,
        )

        op = HybridPrecomputeBBQ(
            ell, spec, tol=1e-8, compression="adaptive_svd", n_threads=0
        )
        pre = op.build_two_level_preconditioner(q_coarse=4, use_self_smoother=True)
        assert isinstance(pre, TwoLevelSpectralPreconditioner)

        res_unp = op.solve_gmres(rhs, tol=1e-9, n_threads=0)
        res_pre = op.solve_gmres(rhs, preconditioner=pre, tol=1e-9, n_threads=0)
        assert res_unp.converged
        assert res_pre.converged
        assert res_unp.final_rel_residual < 1e-8
        assert res_pre.final_rel_residual < 1e-8
        assert res_pre.n_iterations < res_unp.n_iterations
        assert res_pre.total_runtime_near_kernel_evals == 0
        assert _rel_l2(res_pre.solution, res_unp.solution) < 1e-7

        # Verify actual off-surface PDE solution accuracy!
        u_num = _eval_off_surface_potential(ell, test_pts, res_pre.solution, spec)
        assert _rel_l2(u_num, u_exact) < 1e-6


def test_compiled_tsqbx_and_polar_duffy_baselines_and_numpy_fallback() -> None:
    """Verify compiled O(p) TSQBX & Polar-Duffy baselines and NumPy fallback."""
    sph = make_sphere_patch_surface(
        panels_per_face_side=1, quad_order=10, radius=1.0
    )
    src_ext = np.array([3.2, -2.6, 2.1], dtype=np.float64)
    u, dudn = greens_boundary_data_3d(
        sph.nodes,
        sph.normals,
        BBQKernelSpec("laplace", "single", 0.0),
        src_ext,
    )
    spec_dl = FastBBQOperatorSpec(
        "laplace", 0.0, alpha=0.0, beta_dl=1.0, gamma_sl=0.0
    )
    spec_sl = FastBBQOperatorSpec(
        "laplace", 0.0, alpha=0.0, beta_dl=0.0, gamma_sl=1.0
    )

    # Compiled Polar-Duffy (both single-eval and precomputed)
    pd_s_dl = CompiledPolarDuffyReference(
        sph, spec_dl, tol=1e-7, precompute=False, n_threads=0
    )
    pd_s_sl = CompiledPolarDuffyReference(
        sph, spec_sl, tol=1e-7, precompute=False, n_threads=0
    )
    pd_p_dl = CompiledPolarDuffyReference(
        sph, spec_dl, tol=1e-7, precompute=True, n_threads=0
    )
    assert _rel_l2(pd_s_dl.apply(u) - pd_s_sl.apply(dudn), -0.5 * u) < 2e-6
    assert _rel_l2(pd_s_dl.apply(u), pd_p_dl.apply(u)) < 1e-8

    # Compiled O(p) Target-Specific QBX (TSQBX) baseline
    qbx_dl = CompiledQBXBaseline(
        sph,
        spec_dl,
        tol=1e-7,
        order_qbx=10,
        q_up=28,
        radius_factor=0.40,
        n_threads=0,
    )
    qbx_sl = CompiledQBXBaseline(
        sph,
        spec_sl,
        tol=1e-7,
        order_qbx=10,
        q_up=28,
        radius_factor=0.40,
        n_threads=0,
    )
    assert _rel_l2(qbx_dl.apply(u) - qbx_sl.apply(dudn), -0.5 * u) < 2e-5

    # Pure-NumPy fallback correctness & explicit compiled-vs-NumPy parity
    sph_tiny = make_sphere_patch_surface(
        panels_per_face_side=1, quad_order=8, radius=1.0
    )
    u_t, _ = greens_boundary_data_3d(
        sph_tiny.nodes,
        sph_tiny.normals,
        BBQKernelSpec("laplace", "single", 0.0),
        src_ext,
    )
    bl_py = BallLocalExpansionBBQ(sph_tiny, spec_dl, tol=1e-7, use_compiled=False)
    ts_py = TargetSpecificBBQ(sph_tiny, spec_dl, tol=1e-7, use_compiled=False)
    hyb_py = HybridPrecomputeBBQ(
        sph_tiny, spec_dl, tol=1e-7, compression="adaptive_svd", use_compiled=False
    )
    y_bl_py = bl_py.apply(u_t)
    y_ts_py = ts_py.apply(u_t)
    y_hyb_py = hyb_py.apply(u_t)
    assert _rel_l2(y_bl_py, y_ts_py) < 1e-7
    assert _rel_l2(y_bl_py, y_hyb_py) < 1e-7

    if bbq_fast_backend_available():
        bl_c = BallLocalExpansionBBQ(
            sph_tiny, spec_dl, tol=1e-7, n_threads=0, use_compiled=True
        )
        assert _rel_l2(bl_c.apply(u_t), y_bl_py) < 1e-8

        ts_c = TargetSpecificBBQ(
            sph_tiny, spec_dl, tol=1e-7, n_threads=0, use_compiled=True
        )
        assert _rel_l2(ts_c.apply(u_t), y_ts_py) < 1e-8

        hyb_c = HybridPrecomputeBBQ(
            sph_tiny,
            spec_dl,
            tol=1e-7,
            compression="adaptive_svd",
            n_threads=0,
            use_compiled=True,
        )
        assert _rel_l2(hyb_c.apply(u_t), y_hyb_py) < 1e-7

        # Verify shared counter accumulation in TargetSpecificBBQ.apply()
        assert ts_c.last_stats is not None
        assert ts_c.last_stats.runtime_near_kernel_evals > 0


def test_validation_guards() -> None:
    """Verify invalid configuration arguments raise descriptive ValueError."""
    with pytest.raises(ValueError, match="Unsupported kernel family"):
        FastBBQOperatorSpec(family="stokeslet")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="param > 0"):
        FastBBQOperatorSpec(family="yukawa", param=0.0)
    with pytest.raises(ValueError, match=r"param == 0\.0"):
        FastBBQOperatorSpec(family="laplace", param=1.0)

    sph = make_sphere_patch_surface(panels_per_face_side=1, quad_order=5, radius=1.0)
    spec = FastBBQOperatorSpec("laplace", 0.0)
    with pytest.raises(ValueError, match="compression"):
        HybridPrecomputeBBQ(sph, spec, compression="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="far_mode"):
        HybridPrecomputeBBQ(sph, spec, far_mode="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ball_center_mode"):
        TargetSpecificBBQ(sph, spec, ball_center_mode="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mode"):
        FastBBQEvaluator(sph, spec, mode="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="expected_evals"):
        FastBBQEvaluator(sph, spec, expected_evals=0)
    with pytest.raises(ValueError, match="far_mode"):
        FastBBQEvaluator(sph, spec, mode="ball_local", far_mode="direct")
    with pytest.raises(ValueError, match="aniso_matrix"):
        eval_reducible_pde_addition_theorem(
            np.zeros((2, 3)),
            np.zeros(3),
            np.ones((2, 3)),
            np.ones(2),
            pde="anisotropic_diffusion",
        )
    with pytest.raises(ValueError, match="drift_vec"):
        eval_reducible_pde_addition_theorem(
            np.zeros((2, 3)),
            np.zeros(3),
            np.ones((2, 3)),
            np.ones(2),
            pde="advection_diffusion",
        )


def test_lagrange_1d_deriv_no_cancellation_near_nodes() -> None:
    """Verify 1D Lagrange derivative evaluation avoids catastrophic cancellation."""
    from volumential.fmm.bbq_fast_eval import _lagrange_1d_val_deriv_safe

    gl_x = np.polynomial.legendre.leggauss(12)[0]
    f_vals = gl_x**5 - 0.3 * gl_x**3 + 0.7 * gl_x
    for dist in (1e-2, 1e-6, 1e-11, 1e-12):
        t = gl_x + dist
        l_mat, dl_mat = _lagrange_1d_val_deriv_safe(gl_x, t)
        val_est = l_mat @ f_vals
        val_exact = t**5 - 0.3 * t**3 + 0.7 * t
        d_est = dl_mat @ f_vals
        d_exact = 5.0 * t**4 - 0.9 * t**2 + 0.7
        rel_val = float(np.max(np.abs(val_est - val_exact))) / float(
            np.max(np.abs(val_exact))
        )
        rel_der = float(np.max(np.abs(d_est - d_exact))) / float(
            np.max(np.abs(d_exact))
        )
        assert rel_val < 1e-14
        assert rel_der < 1e-14


def test_wavy_torus_high_order_dl_identity_and_ball_p2l_l2p(
    wavy_torus_surface: IntrinsicPatchSurface,
) -> None:
    """Verify wavy-torus double-layer identity reaches <= 1e-9 on 16x8 q=12."""
    tor = wavy_torus_surface
    spec = FastBBQOperatorSpec("laplace", 0.0, alpha=0.0, beta_dl=1.0, gamma_sl=0.0)
    ones = np.ones(tor.n_nodes, dtype=np.float64)

    bl = BallLocalExpansionBBQ(tor, spec, tol=1e-9, n_threads=0)
    err_bl = float(np.max(np.abs(bl.apply(ones, n_threads=0) + 0.5)))
    assert err_bl <= 1e-9

    hp = HybridPrecomputeBBQ(
        tor, spec, tol=1e-9, compression="ball_p2l_l2p", n_threads=0
    )
    err_hp = float(np.max(np.abs(hp.apply(ones, n_threads=0) + 0.5)))
    assert err_hp <= 1e-9
    del bl, hp
    gc.collect()


def test_hybrid_memory_budget_streaming_and_auto_fallback() -> None:
    """Verify explicit memory budget triggers streaming and auto fallback."""
    tor = make_wavy_torus_patch_surface(
        n_u=6, n_v=4, quad_order=8, wave_amp=0.05, wave_m=3, wave_n=2
    )
    spec = FastBBQOperatorSpec("laplace", 0.0, alpha=0.0, beta_dl=1.0, gamma_sl=0.0)
    ones = np.ones(tor.n_nodes, dtype=np.float64)

    hp_full = HybridPrecomputeBBQ(
        tor, spec, tol=1e-8, compression="ball_p2l_l2p", n_threads=2
    )
    y_full = hp_full.apply(ones, n_threads=2)

    hp_cap = HybridPrecomputeBBQ(
        tor,
        spec,
        tol=1e-8,
        compression="ball_p2l_l2p",
        max_memory_bytes=2 * 1024 * 1024,
        n_threads=2,
    )
    y_cap = hp_cap.apply(ones, n_threads=2)
    assert hp_cap.memory_capped
    assert hp_cap.n_streaming_near_pairs > 0
    assert hp_cap.storage_floats < hp_full.storage_floats
    assert float(np.max(np.abs(y_cap - y_full))) <= 1e-8

    ev = FastBBQEvaluator(
        tor,
        spec,
        tol=1e-8,
        mode="auto",
        expected_evals=50,
        max_memory_bytes=512 * 1024,
        n_threads=2,
    )
    assert ev.resolved_mode == "ball_local"
    assert ev.memory_fallback
