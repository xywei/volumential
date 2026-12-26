# SPDX-License-Identifier: MIT
"""Verification suite for fractional Laplacian (-Δ)^s and Riesz potential (-Δ)^(-s).

Covers:
1. Exact 1D/2D/3D normalization constants C_{d,s} and gamma_{d,2s} with clean
   s -> 0, 1, d/2 limit guards.
2. 3D exterior normalization across s in {0.25, 0.5, 0.75}, automatic order
   inference on FractionalLaplacianKernel, and Duffy hypersingular guards.
3. Closed-form analytic verification against radial Gaussian identities
   (-Δ)^sigma exp(-a |x|^2) = (4a)^sigma [Gamma(d/2 + sigma) / Gamma(d/2)]
   * 1F1(d/2 + sigma; d/2; -a |x|^2) in 2D and 3D.
4. Adaptive non-uniform graded trees explicitly exercising non-empty List-3-close
   and List-4-close refinement boundaries with extent_aware=True,
   close_quadrature_order, list4_upsampling, and p2m_quadrature_order.
"""

from __future__ import annotations

import gc
from functools import partial
from itertools import product
from math import gamma, pi

import numpy as np
import pytest
from scipy.special import hyp1f1

from volumential.fmm.driver import drive_volume_fmm, make_volume_fmm_wrangler
from volumential.kernels import (
    FractionalLaplacianExterior,
    FractionalLaplacianKernel,
    RieszPotentialKernel,
    fractional_laplacian_constant,
    get_kernel_scaling_policy,
    inferred_scaling_spec,
    riesz_potential_constant,
)
from volumential.tables.table import (
    NearFieldInteractionTable,
    fractional_cell_constant_table,
)


def _analytic_gaussian_fractional_power(
    coords: np.ndarray, dim: int, sigma: float, alpha: float
) -> np.ndarray:
    """Return exact (-Delta)^sigma exp(-alpha |x|^2) via 1F1."""
    r2 = np.sum(coords * coords, axis=1)
    pref = (4.0 * alpha) ** sigma * (gamma(0.5 * dim + sigma) / gamma(0.5 * dim))
    return pref * hyp1f1(0.5 * dim + sigma, 0.5 * dim, -alpha * r2)


@pytest.fixture(scope="module")
def cl_queue():
    """Reuse one OpenCL context/queue across module tests to cap JIT RSS."""
    from _opencl_test_utils import create_table_build_queue_or_skip

    queue = create_table_build_queue_or_skip()
    yield queue
    gc.collect()


@pytest.fixture(autouse=True)
def _release_temporary_buffers():
    """Release temporary device/host buffers after each test."""
    yield
    gc.collect()


# {{{ Normalization constants, limits, and scaling metadata


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("s", [0.25, 0.5, 0.75])
def test_fractional_and_riesz_normalization_constants(dim, s):
    """Verify exact C_{d,s} and gamma_{d,2s} against Gamma definitions."""
    c_val = fractional_laplacian_constant(dim, s)
    c_expected = (2.0 ** (2.0 * s)) * gamma(0.5 * dim + s) / (
        (pi ** (0.5 * dim)) * abs(gamma(-s))
    )
    assert c_val == pytest.approx(c_expected, rel=1e-14)
    assert FractionalLaplacianExterior(s).constant(dim) == pytest.approx(
        c_expected, rel=1e-14
    )

    if s < 0.5 * dim:
        g_val = riesz_potential_constant(dim, s)
        g_expected = gamma(0.5 * dim - s) / (
            (2.0 ** (2.0 * s)) * (pi ** (0.5 * dim)) * gamma(s)
        )
        assert g_val == pytest.approx(g_expected, rel=1e-14)


def test_normalization_limits_and_validation_guards():
    """Guard s -> 0, 1, d/2 limits cleanly and check 3D Laplace s=1 recovery."""
    # 3D Riesz potential at s = 1 recovers 1 / (4 pi r).
    assert riesz_potential_constant(3, 1.0) == pytest.approx(
        1.0 / (4.0 * pi), rel=1e-14
    )

    # Near s -> 0+ and s -> 1- limits remain finite and match leading asymptotics.
    eps = 1e-10
    for dim in (2, 3):
        c_small = fractional_laplacian_constant(dim, eps)
        assert np.isfinite(c_small)
        assert c_small == pytest.approx(
            eps * gamma(0.5 * dim) / (pi ** (0.5 * dim)), rel=1e-8
        )

        c_near_one = fractional_laplacian_constant(dim, 1.0 - eps)
        assert np.isfinite(c_near_one)
        assert c_near_one == pytest.approx(
            4.0 * eps * gamma(0.5 * dim + 1.0) / (pi ** (0.5 * dim)), rel=1e-8
        )

        g_small = riesz_potential_constant(dim, eps)
        assert np.isfinite(g_small)
        assert g_small == pytest.approx(
            eps * gamma(0.5 * dim) / (pi ** (0.5 * dim)), rel=1e-8
        )

    # Reject s <= 0 and s >= 1 for fractional Laplacian.
    for bad_s in (-0.25, 0.0, 1.0, 1.5, np.nan, np.inf):
        with pytest.raises(ValueError, match="fractional order"):
            fractional_laplacian_constant(3, bad_s)
        with pytest.raises(ValueError, match="fractional order"):
            FractionalLaplacianKernel(3, bad_s)

    # Reject s <= 0 and s >= d/2 (including 2D log pole at s = 1) for Riesz.
    for dim, bad_s in [
        (1, 0.0),
        (1, 0.5),
        (2, 0.0),
        (2, 1.0),
        (2, 1.25),
        (3, 0.0),
        (3, 1.5),
        (3, np.nan),
    ]:
        with pytest.raises(ValueError, match="Riesz potential order"):
            riesz_potential_constant(dim, bad_s)
        with pytest.raises(ValueError, match="Riesz potential order"):
            RieszPotentialKernel(dim, bad_s)

    # Reject invalid dimensions.
    for bad_dim in (0, 4, True):
        with pytest.raises(ValueError, match="dimension 1, 2, or 3"):
            fractional_laplacian_constant(bad_dim, 0.5)
        with pytest.raises(ValueError, match="dimension 1, 2, or 3"):
            riesz_potential_constant(bad_dim, 0.25)


def test_fractional_and_riesz_homogeneous_scaling_policy():
    """Homogeneous power-law kernels expose exact single-table scaling."""
    for dim in (1, 2, 3):
        fk = FractionalLaplacianKernel(dim, 0.25)
        assert fk.s == 0.25
        assert inferred_scaling_spec(fk) == (-0.5, False)
        policy = get_kernel_scaling_policy(fk, n_tables=1)
        assert policy.mode == "canonical_single_table"
        assert "** (-0.5)" in policy.scaling_code

    rk2 = RieszPotentialKernel(2, 0.75)
    assert inferred_scaling_spec(rk2) == (1.5, False)
    policy2 = get_kernel_scaling_policy(rk2, n_tables=1)
    assert policy2.mode == "canonical_single_table"

    rk3 = RieszPotentialKernel(3, 0.5)
    assert inferred_scaling_spec(rk3) == (1.0, False)
    policy3 = get_kernel_scaling_policy(rk3, n_tables=1)
    assert policy3.mode == "canonical_single_table"


# }}}


# {{{ 3D exterior normalization and Duffy hypersingular guard


@pytest.mark.parametrize("s", [0.25, 0.5, 0.75])
def test_3d_exterior_normalization_and_auto_kernel_order(s):
    """Verify 3D exterior normalizer across s in {0.25, 0.5, 0.75}."""
    pts = np.array([[0.5, 0.5, 0.5], [0.27, 0.41, 0.68]], dtype=np.float64)
    nodes, weights = np.polynomial.legendre.leggauss(28)
    pref = fractional_laplacian_constant(3, s) / (2.0 * s)

    expected = []
    for x in pts:
        flux = 0.0
        for axis in range(3):
            for side in (0.0, 1.0):
                height = abs(x[axis] - side)
                for idx in product(range(len(nodes)), repeat=2):
                    face_pt = np.insert((nodes[list(idx)] + 1.0) / 2.0, axis, side)
                    w = weights[idx[0]] * weights[idx[1]] / 4.0
                    dist = np.linalg.norm(face_pt - x)
                    flux += w * height / (dist ** (3.0 + 2.0 * s))
        expected.append(pref * flux)
    expected = np.asarray(expected)

    kernel = FractionalLaplacianKernel(3, s)
    table = NearFieldInteractionTable(
        1,
        dim=3,
        sumpy_kernel=kernel,
        source_box_extent=1.0,
        precomputed_q_points=pts[:1],
        progress_bar=False,
    )
    # Infers s directly from FractionalLaplacianKernel without passing config=.
    table.build_kernel_exterior_normalizer_table()
    assert table.kernel_exterior_normalizers[0] == pytest.approx(
        expected[0], rel=1e-10
    )

    ext = FractionalLaplacianExterior(s)
    np.testing.assert_allclose(ext.on_box(pts, 1.0), expected, rtol=1e-10)
    # Scaling by h scales the exterior integral by h^(-2s).
    h = 2.5
    np.testing.assert_allclose(
        ext.on_box(h * pts, h), expected * (h ** (-2.0 * s)), rtol=1e-10
    )


def test_duffy_rejects_hypersingular_fractional_laplacian():
    """Ordinary Duffy builder rejects hypersingular fractional/Riesz derivatives."""
    from sumpy.kernel import AxisTargetDerivative

    from volumential.tables.table import _require_integrable_duffy_kernel

    knl = FractionalLaplacianKernel(2, 0.5)
    tbl = NearFieldInteractionTable(
        2, dim=2, sumpy_kernel=knl, source_box_extent=1.0, progress_bar=False
    )
    with pytest.raises(ValueError, match="hypersingular fractional Laplacian"):
        tbl.build_table()

    # Non-integrable Riesz derivatives (2*s - deriv_order <= 0) must be rejected.
    for bad_s in (0.25, 0.5):
        bad_deriv = AxisTargetDerivative(0, RieszPotentialKernel(2, bad_s))
        bad_tbl = NearFieldInteractionTable(
            2,
            dim=2,
            sumpy_kernel=bad_deriv,
            source_box_extent=1.0,
            progress_bar=False,
        )
        with pytest.raises(ValueError, match="non-integrable self singularity"):
            bad_tbl.build_table()

    # Integrable Riesz derivative (2*s - 1 = 0.5 > 0) passes the guard.
    _require_integrable_duffy_kernel(
        AxisTargetDerivative(0, RieszPotentialKernel(3, 0.75))
    )


# }}}


# {{{ Adaptive Riesz potential (-Delta)^(-s) in 2D and 3D


@pytest.mark.parametrize("s", [0.25, 0.5, 0.75])
def test_2d_riesz_potential_adaptive_close_lists_and_convergence(cl_queue, s):
    """2D Riesz potential on an adaptive graded tree with List-3/4-close pairs."""
    import pyopencl.array as cla

    from volumential.mesh import meshgen

    queue = cl_queue
    ctx = queue.context
    alpha = 80.0
    kernel = RieszPotentialKernel(2, s)
    bbox = np.array([[-0.5, 0.5], [-0.5, 0.5]])

    errors = []
    for q_order in (2, 4):
        # Single root-level Duffy table scaled homogeneously (+2s) across levels.
        table = NearFieldInteractionTable(
            q_order,
            dim=2,
            sumpy_kernel=kernel,
            source_box_extent=1.0,
            progress_bar=False,
        )
        table.build_table(queue=queue)

        mesh = meshgen.MeshGen2D(q_order, 2, -0.5, 0.5, queue=queue)
        for _ in range(2):
            centers = mesh.get_cell_centers()
            mesh.update_mesh(-np.linalg.norm(centers, axis=1), 0.25, 0.0)

        points, weights, _tree, trav = meshgen.build_geometry_info(
            ctx, queue, 2, q_order, mesh, bbox=bbox, target_extent_factor=0.6
        )
        assert len(trav.from_sep_close_smaller_lists) > 0
        assert len(trav.from_sep_close_bigger_lists) > 0

        coords = np.array([v.get(queue) for v in points]).T
        rho = np.exp(-alpha * np.sum(coords * coords, axis=1))
        exact = _analytic_gaussian_fractional_power(coords, 2, -s, alpha)

        wrangler = make_volume_fmm_wrangler(
            queue,
            trav,
            kernel,
            table,
            quad_order=q_order,
            fmm_order=4,
            dtype=np.float64,
            list4_upsampling=2.0,
            close_quadrature_order=q_order + 2,
        )
        dev_rho = cla.to_device(queue, rho)
        (out,) = drive_volume_fmm(
            trav, wrangler, weights * dev_rho, dev_rho, extent_aware=True
        )
        rel_l2 = float(np.linalg.norm(out.get() - exact) / np.linalg.norm(exact))
        errors.append(rel_l2)

    assert errors[1] < errors[0] / 10.0, f"expected high-order drop: {errors}"
    assert errors[1] < 2.5e-3, f"q=4 adaptive 2D Riesz error too high: {errors}"


def test_3d_riesz_potential_adaptive_close_lists_and_high_order_convergence(
    cl_queue,
):
    """3D Riesz potential s=0.5 converges on an adaptive tree with close lists."""
    import pyopencl.array as cla

    from volumential.mesh import meshgen

    queue = cl_queue
    ctx = queue.context
    alpha = 50.0
    s = 0.5
    kernel = RieszPotentialKernel(3, s)
    bbox = np.array([[-0.5, 0.5]] * 3)

    errors = []
    for q_order in (2, 3):
        table = NearFieldInteractionTable(
            q_order,
            dim=3,
            sumpy_kernel=kernel,
            source_box_extent=1.0,
            progress_bar=False,
        )
        table.build_table(queue=queue)

        mesh = meshgen.MeshGen3D(q_order, 2, -0.5, 0.5, queue=queue)
        for _ in range(2):
            centers = mesh.get_cell_centers()
            mesh.update_mesh(-np.linalg.norm(centers, axis=1), 0.30, 0.0)

        points, weights, _tree, trav = meshgen.build_geometry_info(
            ctx, queue, 3, q_order, mesh, bbox=bbox, target_extent_factor=0.6
        )
        assert len(trav.from_sep_close_smaller_lists) > 0
        assert len(trav.from_sep_close_bigger_lists) > 0

        coords = np.array([v.get(queue) for v in points]).T
        rho = np.exp(-alpha * np.sum(coords * coords, axis=1))
        exact = _analytic_gaussian_fractional_power(coords, 3, -s, alpha)

        wrangler = make_volume_fmm_wrangler(
            queue,
            trav,
            kernel,
            table,
            quad_order=q_order,
            fmm_order=3,
            dtype=np.float64,
            list4_upsampling=2.0,
            close_quadrature_order=q_order + 1,
        )
        dev_rho = cla.to_device(queue, rho)
        (out,) = drive_volume_fmm(
            trav, wrangler, weights * dev_rho, dev_rho, extent_aware=True
        )
        rel_l2 = float(np.linalg.norm(out.get() - exact) / np.linalg.norm(exact))
        errors.append(rel_l2)

    assert errors[1] < errors[0] / 8.0, f"expected 3D high-order drop: {errors}"
    assert errors[1] < 1e-2, f"3D adaptive Riesz s=0.5 q=3 error too high: {errors}"


@pytest.mark.parametrize("s", [0.25, 0.75])
def test_3d_riesz_potential_analytic_gaussian_orders(cl_queue, s):
    """3D Riesz potential matches analytic 1F1 solution for s in {0.25, 0.75}."""
    import pyopencl.array as cla

    from volumential.mesh import meshgen

    queue = cl_queue
    ctx = queue.context
    alpha = 40.0
    q_order = 2
    kernel = RieszPotentialKernel(3, s)
    bbox = np.array([[-0.5, 0.5]] * 3)

    table = NearFieldInteractionTable(
        q_order,
        dim=3,
        sumpy_kernel=kernel,
        source_box_extent=1.0,
        progress_bar=False,
    )
    table.build_table(queue=queue)

    mesh = meshgen.MeshGen3D(q_order, 2, -0.5, 0.5, queue=queue)
    for _ in range(2):
        centers = mesh.get_cell_centers()
        mesh.update_mesh(-np.linalg.norm(centers, axis=1), 0.30, 0.0)

    points, weights, _tree, trav = meshgen.build_geometry_info(
        ctx, queue, 3, q_order, mesh, bbox=bbox, target_extent_factor=0.6
    )
    assert len(trav.from_sep_close_smaller_lists) > 0
    assert len(trav.from_sep_close_bigger_lists) > 0

    coords = np.array([v.get(queue) for v in points]).T
    rho = np.exp(-alpha * np.sum(coords * coords, axis=1))
    exact = _analytic_gaussian_fractional_power(coords, 3, -s, alpha)

    wrangler = make_volume_fmm_wrangler(
        queue,
        trav,
        kernel,
        table,
        quad_order=q_order,
        fmm_order=2,
        dtype=np.float64,
        list4_upsampling=2.0,
        close_quadrature_order=q_order + 1,
    )
    dev_rho = cla.to_device(queue, rho)
    (out,) = drive_volume_fmm(
        trav, wrangler, weights * dev_rho, dev_rho, extent_aware=True
    )
    rel_l2 = float(np.linalg.norm(out.get() - exact) / np.linalg.norm(exact))
    assert rel_l2 < 6e-2, f"3D adaptive Riesz s={s} rel L2 error too high: {rel_l2}"


# }}}


# {{{ Hypersingular fractional Laplacian (-Delta)^s adaptive & 3D tests


def test_fractional_laplacian_upsampled_p2m_list4_and_close_lists(cl_queue):
    """Upsampling P2M, List-4, and close-P2P fixes graded cell-constant error."""
    from test_fractional_cell_constant import _references

    import pyopencl.array as cla
    from sumpy.expansion.local import VolumeTaylorLocalExpansion
    from sumpy.expansion.multipole import VolumeTaylorMultipoleExpansion

    from volumential.fmm import (
        FPNDExpansionWrangler,
        FPNDTreeIndependentDataForWrangler,
    )
    from volumential.mesh import meshgen

    queue = cl_queue
    ctx = queue.context
    mesh = meshgen.MeshGen2D(1, 2, -0.5, 0.5, queue=queue)
    for _ in range(2):
        centers = mesh.get_cell_centers()
        mesh.update_mesh(-np.linalg.norm(centers + 0.4, axis=1), 0.22, 0.0)

    points, weights, tree, trav = meshgen.build_geometry_info(
        ctx,
        queue,
        2,
        1,
        mesh,
        bbox=np.array([[-0.5, 0.5]] * 2),
        target_extent_factor=0.6,
    )
    assert len(trav.from_sep_close_smaller_lists) > 0
    assert len(trav.from_sep_close_bigger_lists) > 0

    coords = np.array([v.get(queue) for v in points]).T
    rho = np.where(
        coords[:, 0] < -0.2,
        np.exp(-8.0 * np.sum((coords + 0.32) ** 2, axis=1)),
        0.0,
    )
    dev_rho = cla.to_device(queue, rho)
    _, cell_ref = _references(coords, weights.get(queue), rho, tree, trav, queue)

    # Single root-level table scales automatically across adaptive levels via -2s.
    table = fractional_cell_constant_table(2, 0.5, tree.root_extent)
    kernel = table.integral_knl
    ops = FPNDTreeIndependentDataForWrangler(
        ctx,
        partial(VolumeTaylorMultipoleExpansion, kernel),
        partial(VolumeTaylorLocalExpansion, kernel),
        [kernel],
        exclude_self=True,
    )

    def _solve(fmm_order, p2m_q, l4_up, close_q):
        wrangler = FPNDExpansionWrangler(
            tree_indep=ops,
            queue=queue,
            traversal=trav,
            near_field_table=table,
            dtype=np.float64,
            fmm_level_to_order=lambda *args: fmm_order,
            quad_order=1,
            potential_kind=2,
            list4_upsampling=l4_up,
            close_quadrature_order=close_q,
            p2m_quadrature_order=p2m_q,
            self_extra_kwargs={
                "target_to_source": np.arange(tree.ntargets, dtype=np.int32)
            },
        )
        (out,) = drive_volume_fmm(
            trav, wrangler, weights * dev_rho, dev_rho, extent_aware=True
        )
        return float(
            np.linalg.norm(out.get() - cell_ref) / np.linalg.norm(cell_ref)
        )

    err_baseline = _solve(2, None, 1.0, None)
    err_upsampled_p2 = _solve(2, 4, 4.0, 4)
    err_upsampled_p4 = _solve(4, 4, 4.0, 4)

    assert err_upsampled_p2 < err_baseline / 10.0, (err_baseline, err_upsampled_p2)
    assert err_upsampled_p4 < err_upsampled_p2 / 10.0, (
        err_upsampled_p2,
        err_upsampled_p4,
    )
    assert err_upsampled_p4 < 5e-5, err_upsampled_p4


def test_3d_fractional_laplacian_analytic_gaussian_refinement(cl_queue):
    """3D (-Delta)^0.5 cell-constant FMM converges to analytic 1F1 solution."""
    import pyopencl.array as cla
    from sumpy.expansion.local import VolumeTaylorLocalExpansion
    from sumpy.expansion.multipole import VolumeTaylorMultipoleExpansion

    from volumential.fmm import (
        FPNDExpansionWrangler,
        FPNDTreeIndependentDataForWrangler,
    )
    from volumential.mesh import meshgen

    queue = cl_queue
    ctx = queue.context
    alpha = 60.0
    s = 0.5
    table = fractional_cell_constant_table(3, s, 1.0)
    kernel = table.integral_knl
    ops = FPNDTreeIndependentDataForWrangler(
        ctx,
        partial(VolumeTaylorMultipoleExpansion, kernel),
        partial(VolumeTaylorLocalExpansion, kernel),
        [kernel],
        exclude_self=True,
    )

    errors = []
    for n_levels in (3, 4):
        mesh = meshgen.MeshGen3D(1, n_levels, -0.5, 0.5, queue=queue)
        points, weights, tree, trav = meshgen.build_geometry_info(
            ctx, queue, 3, 1, mesh, bbox=np.array([[-0.5, 0.5]] * 3)
        )
        coords = np.array([v.get(queue) for v in points]).T
        rho = np.exp(-alpha * np.sum(coords * coords, axis=1))
        exact = _analytic_gaussian_fractional_power(coords, 3, s, alpha)
        dev_rho = cla.to_device(queue, rho)

        wrangler = FPNDExpansionWrangler(
            tree_indep=ops,
            queue=queue,
            traversal=trav,
            near_field_table=table,
            dtype=np.float64,
            fmm_level_to_order=lambda *args: 2,
            quad_order=1,
            potential_kind=2,
            p2m_quadrature_order=2,
            self_extra_kwargs={
                "target_to_source": np.arange(tree.ntargets, dtype=np.int32)
            },
        )
        (out,) = drive_volume_fmm(trav, wrangler, weights * dev_rho, dev_rho)
        got = out.get()
        if n_levels == 3:
            # Verify single-table -2s scaling matches an exact-level 3D table.
            exact_lev_tbl = fractional_cell_constant_table(
                3, s, tree.root_extent * (2.0 ** (-(n_levels - 1)))
            )
            w_lev = FPNDExpansionWrangler(
                tree_indep=ops,
                queue=queue,
                traversal=trav,
                near_field_table=exact_lev_tbl,
                dtype=np.float64,
                fmm_level_to_order=lambda *args: 2,
                quad_order=1,
                potential_kind=2,
                p2m_quadrature_order=2,
                self_extra_kwargs={
                    "target_to_source": np.arange(tree.ntargets, dtype=np.int32)
                },
            )
            (out_lev,) = drive_volume_fmm(
                trav, w_lev, weights * dev_rho, dev_rho
            )
            np.testing.assert_allclose(got, out_lev.get(), rtol=1e-13, atol=1e-13)
        rel_l2 = float(np.linalg.norm(got - exact) / np.linalg.norm(exact))
        errors.append(rel_l2)

    assert errors[1] < errors[0] / 5.0, f"expected 3D refinement drop: {errors}"
    assert errors[1] < 0.2, errors


def test_quadrature_order_and_native_extent_aware_validation():
    """Reject invalid close/p2m quadrature orders, native extent, and PDE bypass."""
    from types import SimpleNamespace

    from volumential.fmm.sumpy import FPNDSumpyExpansionWrangler

    with pytest.raises(ValueError, match="close_quadrature_order must be >="):
        FPNDSumpyExpansionWrangler._normalize_optional_quad_order(
            1, 2, "close_quadrature_order"
        )
    with pytest.raises(TypeError, match="p2m_quadrature_order must be an integer"):
        FPNDSumpyExpansionWrangler._normalize_optional_quad_order(
            True, 1, "p2m_quadrature_order"
        )
    with pytest.raises(NotImplementedError, match="traversal_mode='boxtree'"):
        drive_volume_fmm(
            SimpleNamespace(),
            SimpleNamespace(),
            np.ones(1),
            np.ones(1),
            extent_aware=True,
            traversal_mode="auto",
        )

    # Explicit p2m_quadrature_order > quad_order must bypass PDE-conforming P2M.
    calls = []
    trav = SimpleNamespace(
        level_start_source_box_nrs="starts",
        source_boxes="boxes",
    )

    class _StubEngine:
        def form_multipoles(self, *args):
            calls.append("pde_engine")
            return "engine_res", None

    stub = SimpleNamespace(
        traversal=trav,
        quad_order=1,
        p2m_quadrature_order=4,
        _pde_conforming_engine=_StubEngine(),
        _pde_conforming_active=lambda: True,
        _timed_sumpy_stage=lambda fn, *args: (calls.append("sumpy_p2m"), None),
    )
    FPNDSumpyExpansionWrangler.form_multipoles(
        stub, trav.level_start_source_box_nrs, trav.source_boxes, "w"
    )
    assert calls == ["sumpy_p2m"]


# }}}
