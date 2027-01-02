# SPDX-License-Identifier: MIT
"""Unit and integration tests for compiled surface BIE apply & preconditioning."""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss

from volumential.fmm.compressed_bbq import (
    BBQKernelSpec,
    CompressedBBQConfig,
    CompressedBBQOperator,
    IntrinsicPatchSurface,
    make_ellipsoid_patch_surface,
    make_wavy_torus_patch_surface,
)
from volumential.fmm.fast_surface_bie import (
    CompiledDenseNearField,
    CompiledFarFieldDirect,
    CompiledHybridNearField,
    CompiledSurfaceBIEOperator,
    TwoLevelCoarseBIEPreconditioner,
    benchmark_compiled_near_field,
    benchmark_two_level_gmres,
    build_spectral_grid_transfer_1d,
    compiled_backend_available,
    compiled_backend_info,
    make_smooth_torus_patch_surface,
    prolongate_patch_field,
    restrict_patch_field,
    solve_surface_bie_gmres,
)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    """Return relative L2 error ``||a - b||_2 / max(||b||_2, 1e-30)``."""
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-30))


@pytest.fixture(scope="module")
def ellipsoid_ops() -> tuple[
    IntrinsicPatchSurface, dict[tuple[str, str], CompressedBBQOperator]
]:
    """Assemble shared small triaxial-ellipsoid operators across all 3 PDEs."""
    surf = make_ellipsoid_patch_surface(
        panels_per_face_side=1, quad_order=6, axes=(1.0, 1.5, 2.5)
    )
    h = surf.mean_panel_h
    specs = [
        ("laplace", "double", 0.0),
        ("yukawa", "double", 2.0 / h),
        ("helmholtz", "double", 2.0 / h),
        ("helmholtz", "single", 2.0 / h),
    ]
    ops: dict[tuple[str, str], CompressedBBQOperator] = {}
    for fam, lk, par in specs:
        spec = BBQKernelSpec(family=fam, layer_kind=lk, param=par)  # type: ignore[arg-type]
        ops[(fam, lk)] = CompressedBBQOperator(
            surf,
            CompressedBBQConfig(kernel=spec, tol=1e-7, windowed_dmk=False),
        )
    return surf, ops


def test_compiled_backend_info_and_availability() -> None:
    """Verify compiled C99 backend info structure is well-formed."""
    avail = compiled_backend_available()
    info = compiled_backend_info()
    assert isinstance(avail, bool)
    assert info["available"] is avail
    assert isinstance(info["flags"], list)
    assert isinstance(info["openmp"], bool)


@pytest.mark.parametrize(("q_fine", "q_coarse"), [(8, 4), (10, 4), (12, 5)])
def test_spectral_grid_transfer_projection_identities(
    q_fine: int, q_coarse: int
) -> None:
    """Verify exact R@P=I, L2-orthogonality, and separable 2D patch round-trip."""
    r_1d, p_1d = build_spectral_grid_transfer_1d(q_fine, q_coarse)
    assert r_1d.shape == (q_coarse, q_fine)
    assert p_1d.shape == (q_fine, q_coarse)

    # Exact left inverse: R @ P == I
    assert _rel_l2(r_1d @ p_1d, np.eye(q_coarse)) < 1e-14

    # Exact idempotence and W-self-adjointness of Pi = P @ R
    pi = p_1d @ r_1d
    assert _rel_l2(pi @ pi, pi) < 1e-14
    x_f, w_f = leggauss(q_fine)
    w_pi = w_f[:, None] * pi
    assert _rel_l2(w_pi, w_pi.T) < 1e-14

    # Exact 2D polynomial reproduction up to degree q_coarse - 1
    gu, gv = np.meshgrid(x_f, x_f, indexing="ij")
    poly_2d = (gu ** (q_coarse - 1)) * (gv ** (q_coarse - 2)) + 0.5 * gu - 0.3
    field = np.stack([poly_2d, 2.0 * poly_2d - 1.0], axis=0).ravel()
    restricted = restrict_patch_field(field, r_1d)
    prolongated = prolongate_patch_field(restricted, p_1d)
    assert _rel_l2(prolongated, field) < 1e-14


def test_smooth_torus_surface_geometry() -> None:
    """Verify smooth torus area and enclosed volume match exact formulas."""
    r_maj = 1.0
    r_min = 0.5
    tor = make_smooth_torus_patch_surface(
        n_u=12, n_v=8, quad_order=10, major_radius=r_maj, minor_radius=r_min
    )
    assert tor.n_panels == 96
    assert tor.quad_order == 10

    area = float(np.sum(tor.quad_weights))
    area_exact = 4.0 * (math.pi**2) * r_maj * r_min
    vol = (
        float(np.sum(np.sum(tor.nodes * tor.normals, axis=-1) * tor.quad_weights))
        / 3.0
    )
    vol_exact = 2.0 * (math.pi**2) * r_maj * (r_min**2)
    assert abs(area - area_exact) / area_exact < 1e-12
    assert abs(vol - vol_exact) / vol_exact < 1e-12


@pytest.mark.parametrize(
    ("family", "layer_kind"),
    [
        ("laplace", "double"),
        ("yukawa", "double"),
        ("helmholtz", "double"),
        ("helmholtz", "single"),
    ],
)
def test_compiled_near_and_far_parity_all_kernels(
    ellipsoid_ops: tuple[
        IntrinsicPatchSurface, dict[tuple[str, str], CompressedBBQOperator]
    ],
    family: str,
    layer_kind: str,
) -> None:
    """Verify compiled C99+OpenMP and NumPy fallbacks match CompressedBBQ."""
    surf, ops = ellipsoid_ops
    op = ops[(family, layer_kind)]

    rng = np.random.default_rng(123)
    if op.spec.is_complex:
        vec = rng.standard_normal(surf.n_nodes) + 1j * rng.standard_normal(
            surf.n_nodes
        )
    else:
        vec = rng.standard_normal(surf.n_nodes)

    y_near_ref = op.apply_near(vec)
    y_far_ref = op.apply_far(vec)

    dense_nf = CompiledDenseNearField.from_operator(op)
    hyb_id = CompiledHybridNearField.from_operator(
        op, low_rank_format="row_id", dense_breakeven=0.85
    )
    hyb_uv = CompiledHybridNearField.from_operator(
        op, low_rank_format="uv", dense_breakeven=0.85
    )
    far_dir = CompiledFarFieldDirect.from_operator(op)

    # Check both compiled (when available) and pure-NumPy fallback paths
    for use_c in (True, False):
        y_d = dense_nf.apply(vec, n_threads=2, use_compiled=use_c)
        y_id = hyb_id.apply(vec, n_threads=2, use_compiled=use_c)
        y_uv = hyb_uv.apply(vec, n_threads=2, use_compiled=use_c)
        y_f = far_dir.apply(vec, n_threads=2, use_compiled=use_c)
        assert _rel_l2(y_d, y_near_ref) < 1e-13
        assert _rel_l2(y_id, y_near_ref) < 1e-13
        assert _rel_l2(y_uv, y_near_ref) < 1e-13
        assert _rel_l2(y_f, y_far_ref) < 1e-13

    # Verify complex vector applied to real operators works transparently
    if not op.spec.is_complex:
        cvec = vec + 1j * rng.standard_normal(surf.n_nodes)
        c_ref = op.apply_near(cvec)
        assert _rel_l2(dense_nf.apply(cvec, n_threads=2), c_ref) < 1e-13
        assert _rel_l2(hyb_id.apply(cvec, n_threads=2), c_ref) < 1e-13

    # Hybrid Row-ID storage never exceeds dense storage
    assert hyb_id.stats.storage_scalars <= dense_nf.stats.storage_scalars
    assert hyb_uv.stats.storage_scalars <= dense_nf.stats.storage_scalars


def test_hybrid_dense_breakeven_promotion_and_benchmark_helper(
    ellipsoid_ops: tuple[
        IntrinsicPatchSurface, dict[tuple[str, str], CompressedBBQOperator]
    ],
) -> None:
    """Verify break-even promotion monotonicity and benchmark_compiled_near_field."""
    surf, ops = ellipsoid_ops
    op = ops[("laplace", "double")]

    h_strict = CompiledHybridNearField.from_operator(
        op, low_rank_format="row_id", dense_breakeven=0.45
    )
    h_loose = CompiledHybridNearField.from_operator(
        op, low_rank_format="row_id", dense_breakeven=0.99
    )
    assert h_strict.stats.n_dense_blocks >= h_loose.stats.n_dense_blocks

    rng = np.random.default_rng(7)
    x = rng.standard_normal(surf.n_nodes)
    y_strict = h_strict.apply(x, n_threads=2)
    y_loose = h_loose.apply(x, n_threads=2)
    assert _rel_l2(y_strict, y_loose) < 1e-13

    bm = benchmark_compiled_near_field(
        op, n_applies=4, n_threads=2, reference_sample_panels=4
    )
    d = bm.to_dict()
    assert d["parity_dense_vs_python"] < 1e-13
    assert d["parity_hybrid_row_id_vs_python"] < 1e-13
    assert d["parity_hybrid_uv_vs_python"] < 1e-13
    assert d["compiled_dense_apply_ms_20"] > 0.0
    assert d["compiled_hybrid_row_id_apply_ms_20"] > 0.0


@pytest.mark.parametrize("family", ["laplace", "yukawa", "helmholtz"])
def test_two_level_preconditioner_cuts_gmres_iterations_ellipsoid(
    ellipsoid_ops: tuple[
        IntrinsicPatchSurface, dict[tuple[str, str], CompressedBBQOperator]
    ],
    family: str,
) -> None:
    """Verify two-level preconditioner cuts GMRES iterations across all 3 PDEs."""
    ell, ops = ellipsoid_ops
    op_dl = ops[(family, "double")]
    op_sl = ops.get((family, "single"))
    bm = benchmark_two_level_gmres(
        ell,
        kernel_family=family,  # type: ignore[arg-type]
        param=op_dl.spec.param,
        tol=1e-8,
        q_coarse=3,
        use_self_smoother=True,
        op_dl=op_dl,
        op_sl=op_sl,
        n_threads=2,
    )
    assert bm.unprecond_converged
    assert bm.precond_converged
    assert bm.precond_rel_residual < 1e-7
    assert bm.precond_iters < bm.unprecond_iters
    assert bm.precond_iters <= 7
    assert abs(bm.precond_pde_err - bm.unprecond_pde_err) < 1e-6
    assert bm.to_dict()["iter_reduction_factor"] > 1.3


def test_two_level_preconditioner_wavy_torus_and_smoother_modes() -> None:
    """Verify coarse preconditioner on wavy torus with & without self smoother."""
    tor = make_wavy_torus_patch_surface(
        n_u=6, n_v=4, quad_order=6, wave_amp=0.05, wave_m=3, wave_n=2
    )
    op_dl = CompressedBBQOperator(
        tor,
        CompressedBBQConfig(
            kernel=BBQKernelSpec("laplace", "double", 0.0),
            tol=1e-7,
            windowed_dmk=False,
        ),
    )
    bie_op = CompiledSurfaceBIEOperator(
        alpha=-0.5, op_dl=op_dl, beta=1.0, near_mode="hybrid", n_threads=2
    )
    rng = np.random.default_rng(19)
    # Smooth interior harmonic RHS
    x0 = np.array([3.0, -2.5, 2.0], dtype=np.float64)
    rhs = 1.0 / (4.0 * math.pi * np.linalg.norm(tor.nodes - x0[None, :], axis=-1))

    res_unp = solve_surface_bie_gmres(bie_op, rhs, tol=1e-8)
    assert res_unp.converged

    for use_smooth in (True, False):
        pre = TwoLevelCoarseBIEPreconditioner(
            alpha=-0.5,
            op_dl=op_dl,
            beta=1.0,
            q_coarse=3,
            use_self_smoother=use_smooth,
            n_threads=2,
        )
        res_pre = solve_surface_bie_gmres(bie_op, rhs, preconditioner=pre, tol=1e-8)
        assert res_pre.converged
        assert res_pre.n_iterations < res_unp.n_iterations
        assert res_pre.n_iterations <= 7
        assert _rel_l2(res_pre.solution, res_unp.solution) < 1e-7

    # Also check NumPy fallback path of preconditioner assembly on small random vec
    pre_np = TwoLevelCoarseBIEPreconditioner(
        alpha=-0.5,
        op_dl=op_dl,
        beta=1.0,
        q_coarse=3,
        use_self_smoother=False,
        use_compiled=False,
    )
    v = rng.standard_normal(tor.n_nodes)
    assert np.all(np.isfinite(pre_np.apply(v)))


def test_validation_guards() -> None:
    """Verify invalid configuration arguments raise descriptive ValueError."""
    with pytest.raises(ValueError, match="q_coarse"):
        build_spectral_grid_transfer_1d(8, 1)
    with pytest.raises(ValueError, match="strictly greater"):
        build_spectral_grid_transfer_1d(6, 6)

    surf = make_ellipsoid_patch_surface(
        panels_per_face_side=1, quad_order=5, axes=(1.0, 1.2, 1.5)
    )
    op_stok = CompressedBBQOperator(
        surf,
        CompressedBBQConfig(
            kernel=BBQKernelSpec("stokeslet", "stokeslet", 0.0),
            tol=1e-6,
            windowed_dmk=False,
        ),
    )
    with pytest.raises(ValueError, match="scalar kernels"):
        CompiledDenseNearField.from_operator(op_stok)
    with pytest.raises(ValueError, match="scalar kernels"):
        CompiledHybridNearField.from_operator(op_stok)
    with pytest.raises(ValueError, match="scalar kernels"):
        TwoLevelCoarseBIEPreconditioner(op_dl=op_stok, q_coarse=3)


def test_constant_dl_identity_diagnostic(
    ellipsoid_ops: tuple[
        IntrinsicPatchSurface, dict[tuple[str, str], CompressedBBQOperator]
    ],
) -> None:
    """Verify constant-1 double-layer identity diagnostic catches row drift."""
    from volumential.fmm._bie_common.solvers import check_dl_constant_identity

    _, ops = ellipsoid_ops
    bie_op = CompiledSurfaceBIEOperator(
        alpha=-0.5, op_dl=ops[("laplace", "double")], beta=1.0, n_threads=2
    )
    # Coarse m=1, q=6 triaxial ellipsoid satisfies D[1] == -0.5 within 1e-3,
    # while a tighter 1e-4 threshold catches its ~5.8e-4 near-row drift.
    diag = bie_op.check_constant_dl_identity(tol=1e-3)
    assert diag["passed"] is True
    assert float(diag["max_err"]) < 1e-3
    assert float(diag["rel_l2_err"]) < 5e-4
    strict = bie_op.check_constant_dl_identity(tol=1e-4)
    assert strict["passed"] is False

    # Perturbed operator with 2e-3 drift must be flagged even at tol=1e-3
    bad = check_dl_constant_identity(
        lambda v: -0.5 * v + 2e-3, bie_op.surface.n_nodes, tol=1e-3
    )
    assert bad["passed"] is False
    assert float(bad["max_err"]) >= 1.5e-3
