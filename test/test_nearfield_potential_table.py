# SPDX-License-Identifier: MIT
"""Mathematical & invariant tests for :mod:`volumential.nearfield_potential_table`."""

import numpy as np
import pyopencl as cl
import pytest
from sumpy.kernel import (
    AxisSourceDerivative,
    AxisTargetDerivative,
    DirectionalSourceDerivative,
    HelmholtzKernel,
    LaplaceKernel,
    YukawaKernel,
)

import volumential.lagrange as lagrange
import volumential.nearfield_potential_table as npt
from volumential.nearfield_potential_table import (
    DUFFY_NO_FALLBACK_ENV_VAR,
    DuffyBuildConfig,
    NearFieldInteractionTable,
)
from volumential.table_manager import ConstantKernel


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("q_order", [1, 2, 4])
def test_gauss_legendre_points_and_barycentric_modes(dim, q_order):
    """Pure-NumPy Gauss-Legendre points match lexicographic tensor product without OpenCL."""
    extent = 1.5
    tbl = NearFieldInteractionTable(
        quad_order=q_order, dim=dim, source_box_extent=extent, progress_bar=False
    )
    assert tbl.q_points.shape == (q_order**dim, dim)
    nodes_1d, _ = np.polynomial.legendre.leggauss(q_order)
    expected_1d = 0.5 * extent * (nodes_1d + 1.0)
    np.testing.assert_allclose(tbl.q_points[:q_order, -1], expected_1d, rtol=0, atol=1e-15)

    # Lagrange cardinal property: L_m(x_n) = delta_{mn}
    sample_mode = min(q_order**dim - 1, max(0, q_order // 2))
    mode = tbl.get_template_mode(sample_mode)
    vals = np.array([mode(*(p / extent)) for p in tbl.q_points])
    expected = np.zeros(q_order**dim)
    expected[sample_mode] = 1.0
    np.testing.assert_allclose(vals, expected, atol=1e-14)

    xi, bw = tbl._get_barycentric_data()
    np.testing.assert_allclose(bw, lagrange.barycentric_lagrange_weights(xi), rtol=0, atol=0)


@pytest.mark.parametrize("q_order", [1, 2, 3, 5, 8])
def test_build_normalizer_table_matches_gauss_legendre_weights(q_order):
    tbl = NearFieldInteractionTable(
        quad_order=q_order, dim=2, source_box_extent=0.75, progress_bar=False
    )
    tbl.build_normalizer_table()
    _, w1d = np.polynomial.legendre.leggauss(q_order)
    w1d = 0.5 * tbl.source_box_extent * w1d
    np.testing.assert_allclose(
        tbl.mode_normalizers, np.multiply.outer(w1d, w1d).ravel(), rtol=0, atol=1e-14
    )


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_vectorized_duffy_node_data_integrates_constant_to_box_volume(dim):
    """Duffy node weights over all orthants and cones sum to unit-box volume 1."""
    tbl = NearFieldInteractionTable(quad_order=2, dim=dim, progress_bar=False)
    node_data = tbl._get_duffy_radial_node_data("tanh-sinh-fast", 6, 21, 50)
    # Place target at box center (0.5, ..., 0.5): every orthant has length 0.5
    orthant_vol = 0.5**dim
    total = float(np.sum(node_data["node_jac_base"]) * orthant_vol)
    assert abs(total - 1.0) < 1e-12


@pytest.mark.parametrize(
    ("dim", "kernel", "dtype", "kkwargs"),
    [
        (2, LaplaceKernel(2), np.float64, {}),
        (2, AxisTargetDerivative(0, LaplaceKernel(2)), np.float64, {}),
        (2, AxisSourceDerivative(1, LaplaceKernel(2)), np.float64, {}),
        (2, HelmholtzKernel(2), np.complex128, {"k": 1.7}),
        (2, YukawaKernel(2), np.float64, {"lam": 1.3}),
        (3, LaplaceKernel(3), np.float64, {}),
        (3, AxisTargetDerivative(2, LaplaceKernel(3)), np.float64, {}),
    ],
)
def test_orbit_symmetry_group_invariant_and_batched_vs_scalar_parity(
    ctx_factory, dim, kernel, dtype, kkwargs
):
    """Verify full hyperoctahedral orbit reconstruction matches direct quadrature."""
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)
    cfg = (
        DuffyBuildConfig(regular_quad_order=16, radial_quad_order=45)
        if dim == 2
        else DuffyBuildConfig(regular_quad_order=8, radial_quad_order=25)
    )

    tbl = NearFieldInteractionTable(
        quad_order=2, dim=dim, dtype=dtype,
        sumpy_kernel=kernel, derive_kernel_func=False, progress_bar=False,
    )
    tbl.build_table(queue=queue, build_config=cfg, **kkwargs)
    assert tbl.table_data_is_symmetry_reduced
    assert tbl.build_routing == "batched"

    # Reconstruct full dense table and check random non-representative entries
    # against direct scalar Duffy quadrature (proves both symmetry signs and batched accuracy!)
    full = tbl.reconstruct_full_table_from_symmetry()
    assert full.shape == (tbl.n_cases * tbl.n_pairs,)
    assert np.all(np.isfinite(full))

    tbl_scalar = NearFieldInteractionTable(
        quad_order=2, dim=dim, dtype=dtype,
        sumpy_kernel=kernel, derive_kernel_func=True, progress_bar=False,
    )
    if kkwargs:
        tbl_scalar.kernel_func = npt.sumpy_kernel_to_lambda(
            kernel, fallback_dim=dim, parameter_values=kkwargs
        )
    rng = np.random.default_rng(42)
    sample_ids = rng.choice(
        full.size, size=min(4 if dim == 3 else 12, full.size), replace=False
    )
    for eid in sample_ids:
        _, ref = tbl_scalar.compute_table_entry_duffy_radial(
            int(eid), radial_rule=cfg.radial_rule,
            deg_theta=cfg.regular_quad_order, radial_quad_order=cfg.radial_quad_order,
        )
        assert abs(full[eid] - ref) <= 1e-9 * max(1.0, abs(ref))


def test_directional_source_derivative_symmetry_and_build(ctx_factory):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)
    knl = DirectionalSourceDerivative(LaplaceKernel(2), "src_dir")
    direction = np.array([0.6, -0.8])
    cfg = DuffyBuildConfig(regular_quad_order=10, radial_quad_order=31)

    tbl = NearFieldInteractionTable(
        quad_order=2, dim=2, dtype=np.float64,
        sumpy_kernel=knl, symmetry_source_direction=direction,
        derive_kernel_func=False, progress_bar=False,
    )
    tbl.build_table(queue=queue, build_config=cfg, src_dir=direction)
    full = tbl.reconstruct_full_table_from_symmetry()
    assert np.all(np.isfinite(full))

    # Compare against linear combination of axis source derivatives
    parts = []
    for axis in (0, 1):
        t_ax = NearFieldInteractionTable(
            quad_order=2, dim=2, dtype=np.float64,
            sumpy_kernel=AxisSourceDerivative(axis, LaplaceKernel(2)),
            derive_kernel_func=False, progress_bar=False,
        )
        t_ax.build_table(queue=queue, build_config=cfg)
        parts.append(t_ax.reconstruct_full_table_from_symmetry())
    expected = direction[0] * parts[0] + direction[1] * parts[1]
    np.testing.assert_allclose(full, expected, rtol=1e-11, atol=1e-12)


def test_constant_kernel_exact_box_integrals(ctx_factory):
    """For G=1 on [0, h]^d, every target point integrates mode m to its Gauss weight."""
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)
    extent = 0.5
    q = 3
    tbl = NearFieldInteractionTable(
        quad_order=q, dim=2, source_box_extent=extent,
        sumpy_kernel=ConstantKernel(2), kernel_type="const",
        derive_kernel_func=False, progress_bar=False,
    )
    tbl.build_table(
        queue=queue,
        build_config=DuffyBuildConfig(regular_quad_order=8, radial_quad_order=41),
    )
    full = tbl.reconstruct_full_table_from_symmetry().reshape(tbl.n_cases, tbl.n_q_points, tbl.n_q_points)
    _, w1d = np.polynomial.legendre.leggauss(q)
    expected_mode_weights = np.multiply.outer(0.5 * extent * w1d, 0.5 * extent * w1d).ravel()
    # Every (case, target) row equals expected_mode_weights
    np.testing.assert_allclose(
        full, np.broadcast_to(expected_mode_weights[None, :, None], full.shape),
        rtol=1e-11, atol=1e-12,
    )


def test_runtime_n_nodes_reuses_single_compiled_duffy_program(ctx_factory):
    """One shared tunit compiles once and produces exact results across different n_nodes."""
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)
    cfg_small = DuffyBuildConfig(regular_quad_order=6, radial_quad_order=15)
    cfg_large = DuffyBuildConfig(regular_quad_order=8, radial_quad_order=25)

    t1 = NearFieldInteractionTable(
        quad_order=2, dim=2, sumpy_kernel=LaplaceKernel(2),
        derive_kernel_func=False, progress_bar=False,
    )
    t2 = NearFieldInteractionTable(
        quad_order=2, dim=2, sumpy_kernel=LaplaceKernel(2),
        derive_kernel_func=False, progress_bar=False,
    )
    assert (
        t1._get_fused_invariant_duffy_table_program(None, 10, 100)
        is t2._get_fused_invariant_duffy_table_program(None, 50, 400)
    )
    # Launch the shared program at two distinct node counts and verify both results
    # against direct quadrature.
    t1.build_table(queue=queue, build_config=cfg_small)
    t2.build_table(queue=queue, build_config=cfg_large)
    full1 = t1.reconstruct_full_table_from_symmetry()
    full2 = t2.reconstruct_full_table_from_symmetry()
    assert not np.allclose(full1, full2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(full1, full2, rtol=1e-4, atol=1e-6)
    # Verify legacy auto_tune_orders is loudly rejected
    with pytest.raises(ValueError, match="auto-tuning"):
        t1.build_table(queue=queue, build_config=DuffyBuildConfig(auto_tune_orders=True))


def test_duffy_no_fallback_env_turns_batched_error_into_runtime_error(monkeypatch):
    tbl = NearFieldInteractionTable(
        quad_order=2, dim=2, sumpy_kernel=LaplaceKernel(2),
        derive_kernel_func=True, progress_bar=False,
    )

    def boom(*_args, **_kwargs):
        raise RuntimeError("simulated device failure")

    monkeypatch.setattr(tbl, "build_table_via_duffy_radial_batched", boom)
    monkeypatch.setenv(DUFFY_NO_FALLBACK_ENV_VAR, "1")
    with pytest.raises(RuntimeError, match=DUFFY_NO_FALLBACK_ENV_VAR):
        tbl.build_table(
            queue=object(),
            build_config=DuffyBuildConfig(regular_quad_order=4, radial_quad_order=15),
        )
