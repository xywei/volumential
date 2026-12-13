"""Rigorous mathematical tests for DMK kernel splitting across all 5 families."""

from __future__ import annotations

import math

import numpy as np
import pytest

from volumential.dmk import (
    DMKLevelSpec,
    DMKPlanSpec,
    HelmholtzDMKKernel,
    LaplaceDMKKernel,
    MaxwellDMKKernel,
    StokesDMKKernel,
    YukawaDMKKernel,
    select_dmk_parameters,
)


def _reconstruct_fourier(
    level_spec: DMKLevelSpec,
    f_hat: np.ndarray,
    dx: np.ndarray,
    is_matrix: bool,
    is_complex: bool,
) -> np.ndarray:
    """Reconstruct ``f(dx)`` from Fourier symbol ``f_hat`` via separable sum.

    Evaluates

    .. math::

        f(\\mathbf{x}) = \\sum_{\\mathbf{k}}
            \\frac{w_{\\mathbf{k}}}{(2\\pi)^d} \\hat{f}(\\mathbf{k})
            e^{i \\mathbf{k} \\cdot \\mathbf{x}}

    using sequential 1D tensor contractions for speed.
    """
    dim, n_pts = dx.shape
    k_1d = level_spec.k_1d
    w_1d = level_spec.w_1d
    scale = 1.0 / ((2.0 * math.pi) ** dim)

    # Precompute weighted 1D exponentials: shape (n_pw, n_pts) per axis.
    # Multiply by w_1d along each axis.
    exps = [
        (w_1d[:, None] * np.exp(1j * np.outer(k_1d, dx[ax])))
        for ax in range(dim)
    ]

    if not is_matrix:
        if dim == 2:
            # f_hat: (N, N)
            tmp = f_hat @ exps[1]  # (N, n_pts)
            val = np.sum(exps[0] * tmp, axis=0) * scale
        else:
            # f_hat: (N, N, N)
            # Contract axis 2, then 1, then 0 per point cleanly.
            val = np.empty(n_pts, dtype=np.complex128)
            for p in range(n_pts):
                v = ((f_hat @ exps[2][:, p]) @ exps[1][:, p]) @ exps[0][:, p]
                val[p] = v * scale
        return val if is_complex else np.real(val)

    n_out, n_in = f_hat.shape[:2]
    val = np.empty((n_out, n_in, n_pts), dtype=np.complex128)
    for p in range(n_pts):
        if dim == 2:
            v = (f_hat @ exps[1][:, p]) @ exps[0][:, p]
        else:
            v = ((f_hat @ exps[2][:, p]) @ exps[1][:, p]) @ exps[0][:, p]
        val[:, :, p] = v * scale
    return val if is_complex else np.real(val)


def _all_kernels():
    """Return representative instances of all 5 DMK kernel families (2D & 3D)."""
    return [
        pytest.param(LaplaceDMKKernel(2), id="laplace-2d"),
        pytest.param(LaplaceDMKKernel(3), id="laplace-3d"),
        pytest.param(YukawaDMKKernel(2, lam=1.7), id="yukawa-2d"),
        pytest.param(YukawaDMKKernel(3, lam=1.7), id="yukawa-3d"),
        pytest.param(StokesDMKKernel(2), id="stokes-2d"),
        pytest.param(StokesDMKKernel(3), id="stokes-3d"),
        pytest.param(HelmholtzDMKKernel(2, k=2.3), id="helmholtz-2d"),
        pytest.param(HelmholtzDMKKernel(3, k=2.3), id="helmholtz-3d"),
        pytest.param(MaxwellDMKKernel(k=2.3), id="maxwell-3d"),
    ]


def _make_test_displacements(dim: int, root_extent: float) -> np.ndarray:
    """Build near-field, colleague, and far-field displacements inside root box."""
    if dim == 2:
        pts = np.array(
            [
                [0.02, 0.015],      # near field (r ~ 0.025)
                [0.08, -0.05],      # leaf-colleague range (r ~ 0.094)
                [0.22, 0.17],       # mid-level colleague (r ~ 0.278)
                [0.52, -0.31],      # coarse colleague (r ~ 0.605)
                [0.88, 0.79],       # far field near root corner (r ~ 1.18)
            ],
            dtype=np.float64,
        )
    else:
        pts = np.array(
            [
                [0.02, 0.015, -0.01],   # near field (r ~ 0.027)
                [0.09, -0.06, 0.05],    # leaf-colleague (r ~ 0.119)
                [0.24, 0.18, -0.14],    # mid-level colleague (r ~ 0.331)
                [0.55, -0.32, 0.28],    # coarse colleague (r ~ 0.695)
                [0.86, 0.78, -0.71],    # far field near root corner (r ~ 1.36)
            ],
            dtype=np.float64,
        )
    return (pts.T) * root_extent


def _reconstruct_full_telescoping(
    kernel, plan: DMKPlanSpec, dx: np.ndarray
) -> np.ndarray:
    """Reconstruct ``G_root + sum_l D_l + G_local`` using ``plan``."""
    is_mat = kernel.n_in > 1 or kernel.n_out > 1
    total = kernel.eval_local_residual(dx, plan.sigma_leaf)

    # Root level contribution (covers the entire root box [-L, L]^d).
    r_trunc = math.sqrt(plan.dim) * plan.root_extent
    k_grid_r = np.meshgrid(
        *([plan.root_level.k_1d] * plan.dim), indexing="ij"
    )
    g_root_hat = kernel.eval_root_fourier(k_grid_r, plan.sigma_root, r_trunc)
    total = total + _reconstruct_fourier(
        plan.root_level, g_root_hat, dx, is_mat, kernel.is_complex
    )

    # Difference levels 0 .. nlevels - 1 (active on colleagues |dx|_inf <= 2*b_l).
    max_coord = np.max(np.abs(dx), axis=0)
    for lev_spec in plan.diff_levels:
        active = max_coord <= 2.0 * lev_spec.box_extent
        if not np.any(active):
            continue
        k_grid_l = np.meshgrid(*([lev_spec.k_1d] * plan.dim), indexing="ij")
        d_hat = kernel.eval_diff_fourier(
            k_grid_l, lev_spec.sigma_fine, lev_spec.sigma_coarse
        )
        d_rec = _reconstruct_fourier(
            lev_spec, d_hat, dx[:, active], is_mat, kernel.is_complex
        )
        if is_mat:
            total[:, :, active] += d_rec
        else:
            total[active] += d_rec

    return total


def _pointwise_rel_errors(
    approx: np.ndarray, exact: np.ndarray, is_matrix: bool
) -> np.ndarray:
    """Compute pointwise relative (or scaled) errors across the N points."""
    if is_matrix:
        diff_norm = np.linalg.norm(approx - exact, axis=(0, 1))
        ref_norm = np.linalg.norm(exact, axis=(0, 1))
    else:
        diff_norm = np.abs(approx - exact)
        ref_norm = np.abs(exact)
    # Guard against near-zero exact values (e.g. -ln(1)/(2*pi) = 0 in 2D Laplace).
    denom = np.maximum(ref_norm, 0.1)
    return diff_norm / denom


@pytest.mark.parametrize("kernel", _all_kernels())
@pytest.mark.parametrize("eps", [1e-6, 1e-10])
def test_exact_telescoping_identity(kernel, eps):
    """Verify G_root + sum_l D_l + G_local == G across near/colleague/far dx."""
    root_extent = 1.0
    nlevels = 2
    plan = select_dmk_parameters(
        kernel.dim, kernel, root_extent=root_extent, nlevels=nlevels, eps=eps
    )
    dx = _make_test_displacements(kernel.dim, root_extent)
    exact = kernel.eval_free_space(dx)
    reconstructed = _reconstruct_full_telescoping(kernel, plan, dx)

    is_mat = kernel.n_in > 1 or kernel.n_out > 1
    rel_errs = _pointwise_rel_errors(reconstructed, exact, is_mat)
    tol = max(10.0 * eps, 1e-11)
    assert np.all(rel_errs < tol), (
        f"Telescoping error exceeded {tol:.1e} for {type(kernel).__name__} "
        f"(dim={kernel.dim}, eps={eps}): rel_errs={rel_errs}"
    )


@pytest.mark.parametrize("kernel", _all_kernels())
def test_diff_fourier_matches_real_space_difference(kernel):
    """Verify exact (2*pi)^d normalization: FT^{-1}[D_hat] == G_loc(sc)-G_loc(sf)."""
    plan = select_dmk_parameters(
        kernel.dim, kernel, root_extent=1.0, nlevels=2, eps=1e-8
    )
    lev0 = plan.diff_levels[0]
    dx = _make_test_displacements(kernel.dim, 0.5)
    exact_diff = kernel.eval_local_residual(
        dx, lev0.sigma_coarse
    ) - kernel.eval_local_residual(dx, lev0.sigma_fine)

    k_grid = np.meshgrid(*([lev0.k_1d] * kernel.dim), indexing="ij")
    d_hat = kernel.eval_diff_fourier(k_grid, lev0.sigma_fine, lev0.sigma_coarse)
    is_mat = kernel.n_in > 1 or kernel.n_out > 1
    rec_diff = _reconstruct_fourier(lev0, d_hat, dx, is_mat, kernel.is_complex)

    err = np.max(np.abs(rec_diff - exact_diff))
    scale = max(float(np.max(np.abs(exact_diff))), 1.0)
    assert err / scale < 1e-7


@pytest.mark.parametrize("kernel", _all_kernels())
def test_colleague_support_decay(kernel):
    """Verify |G_local| and |D_l| are < eps outside their colleague support."""
    eps = 1e-6
    plan = select_dmk_parameters(
        kernel.dim, kernel, root_extent=1.0, nlevels=2, eps=eps
    )
    is_mat = kernel.n_in > 1 or kernel.n_out > 1

    # Points at distance r >= b_lev (outside colleague box width b_lev)
    # and within 2*b_lev (still inside alias-free periodic box).
    for lev in plan.diff_levels:
        b = lev.box_extent
        if kernel.dim == 2:
            dx_out = np.array([[1.05 * b, 1.4 * b], [0.0, 0.5 * b]])
        else:
            dx_out = np.array(
                [[1.05 * b, 1.4 * b], [0.0, 0.5 * b], [0.0, -0.3 * b]]
            )

        # Real-space difference kernel D_l = G_local(sc) - G_local(sf).
        d_real = kernel.eval_local_residual(
            dx_out, lev.sigma_coarse
        ) - kernel.eval_local_residual(dx_out, lev.sigma_fine)
        ref = kernel.eval_free_space(dx_out)
        if is_mat:
            d_mag = np.linalg.norm(d_real, axis=(0, 1))
            ref_mag = np.maximum(np.linalg.norm(ref, axis=(0, 1)), 0.1)
        else:
            d_mag = np.abs(d_real)
            ref_mag = np.maximum(np.abs(ref), 0.1)
        assert np.all(d_mag / ref_mag < eps), (
            f"|D_l| outside support too large for {type(kernel).__name__} "
            f"(dim={kernel.dim}): {d_mag / ref_mag}"
        )

        # Also verify Fourier reconstruction of D_l is < eps on [b, 2b].
        k_grid = np.meshgrid(*([lev.k_1d] * kernel.dim), indexing="ij")
        d_hat = kernel.eval_diff_fourier(k_grid, lev.sigma_fine, lev.sigma_coarse)
        d_rec = _reconstruct_fourier(lev, d_hat, dx_out, is_mat, kernel.is_complex)
        rec_mag = (
            np.linalg.norm(d_rec, axis=(0, 1)) if is_mat else np.abs(d_rec)
        )
        assert np.all(rec_mag / ref_mag < 10.0 * eps)

    # Leaf local residual outside leaf box extent b_leaf.
    b_leaf = plan.diff_levels[-1].box_extent
    if kernel.dim == 2:
        dx_leaf_out = np.array([[1.05 * b_leaf, 1.5 * b_leaf], [0.0, 0.3 * b_leaf]])
    else:
        dx_leaf_out = np.array(
            [
                [1.05 * b_leaf, 1.5 * b_leaf],
                [0.0, 0.3 * b_leaf],
                [0.0, -0.2 * b_leaf],
            ]
        )
    g_loc = kernel.eval_local_residual(dx_leaf_out, plan.sigma_leaf)
    ref_leaf = kernel.eval_free_space(dx_leaf_out)
    if is_mat:
        loc_mag = np.linalg.norm(g_loc, axis=(0, 1))
        ref_mag = np.maximum(np.linalg.norm(ref_leaf, axis=(0, 1)), 0.1)
    else:
        loc_mag = np.abs(g_loc)
        ref_mag = np.maximum(np.abs(ref_leaf), 0.1)
    assert np.all(loc_mag / ref_mag < eps)


@pytest.mark.parametrize("kernel", _all_kernels())
def test_smoothness_and_finiteness_at_k_zero(kernel):
    """Verify both diff and root Fourier symbols are smooth and finite at k=0."""
    plan = select_dmk_parameters(
        kernel.dim, kernel, root_extent=1.0, nlevels=2, eps=1e-6
    )
    lev0 = plan.diff_levels[0]
    r_trunc = math.sqrt(plan.dim) * plan.root_extent

    # Probe exact k=0 and progressively smaller nonzero k.
    k_probes = np.array([0.0, 1e-12, 1e-8, 1e-6, 1e-4, 0.5], dtype=np.float64)
    zeros = np.zeros_like(k_probes)
    k_grid = (k_probes, zeros) if kernel.dim == 2 else (k_probes, zeros, zeros)

    d_hat = kernel.eval_diff_fourier(k_grid, lev0.sigma_fine, lev0.sigma_coarse)
    r_hat = kernel.eval_root_fourier(k_grid, plan.sigma_root, r_trunc)

    assert np.all(np.isfinite(d_hat))
    assert np.all(np.isfinite(r_hat))

    # Continuity at k = 0: value at k = 1e-8 should match value at k = 0 closely.
    if kernel.n_in == 1:
        assert abs(d_hat[2] - d_hat[0]) < 1e-8 * max(abs(d_hat[0]), 1.0)
        assert abs(r_hat[2] - r_hat[0]) < 1e-8 * max(abs(r_hat[0]), 1.0)
    else:
        d_scale = max(float(np.linalg.norm(d_hat[:, :, 0])), 1.0)
        r_scale = max(float(np.linalg.norm(r_hat[:, :, 0])), 1.0)
        assert np.linalg.norm(d_hat[:, :, 2] - d_hat[:, :, 0]) < 1e-8 * d_scale
        assert np.linalg.norm(r_hat[:, :, 2] - r_hat[:, :, 0]) < 1e-8 * r_scale


@pytest.mark.parametrize("dim", [2, 3])
def test_stokes_symmetry_and_incompressibility(dim):
    """Verify Stokes tensor symmetry and exact k . D_Stokes(k) == 0."""
    kernel = StokesDMKKernel(dim)
    plan = select_dmk_parameters(dim, kernel, root_extent=1.0, nlevels=2, eps=1e-6)
    lev0 = plan.diff_levels[0]

    # Fourier-space symmetry and exact orthogonality k . D_hat(k) = 0.
    k1 = np.linspace(-3.0, 3.0, 9)
    k_grid = np.meshgrid(*([k1] * dim), indexing="ij")
    d_hat = kernel.eval_diff_fourier(k_grid, lev0.sigma_fine, lev0.sigma_coarse)
    r_hat = kernel.eval_root_fourier(
        k_grid, plan.sigma_root, math.sqrt(dim) * plan.root_extent
    )

    np.testing.assert_allclose(d_hat, np.swapaxes(d_hat, 0, 1), atol=1e-14)
    np.testing.assert_allclose(r_hat, np.swapaxes(r_hat, 0, 1), atol=1e-14)

    # Contract k_i * D_{ij}(k) == 0 everywhere.
    k_stack = np.stack(k_grid, axis=0)
    k_dot_d = np.einsum("i...,ij...->j...", k_stack, d_hat)
    assert np.max(np.abs(k_dot_d)) < 1e-13 * np.max(np.abs(d_hat))

    # Real-space symmetry and divergence-freeness of G_local.
    dx = _make_test_displacements(dim, 1.0)
    g_free = kernel.eval_free_space(dx)
    g_loc = kernel.eval_local_residual(dx, plan.sigma_root)
    np.testing.assert_allclose(g_free, np.swapaxes(g_free, 0, 1), atol=1e-14)
    np.testing.assert_allclose(g_loc, np.swapaxes(g_loc, 0, 1), atol=1e-14)

    # Finite-difference divergence check: sum_i d/dx_i G_local_{ij}(x) == 0.
    h = 1e-6
    x0 = np.array([[0.23], [-0.17]] if dim == 2 else [[0.23], [-0.17], [0.19]])
    div = np.zeros(dim, dtype=np.float64)
    for ax in range(dim):
        step = np.zeros_like(x0)
        step[ax, 0] = h
        gp = kernel.eval_local_residual(x0 + step, plan.sigma_root)[:, :, 0]
        gm = kernel.eval_local_residual(x0 - step, plan.sigma_root)[:, :, 0]
        div += (gp[ax, :] - gm[ax, :]) / (2.0 * h)
    ref = float(np.linalg.norm(kernel.eval_local_residual(x0, plan.sigma_root)))
    assert np.linalg.norm(div) < 1e-8 * ref


def test_maxwell_symmetry_and_pde_identities():
    """Verify Maxwell dyadic symmetry, real-space divergence-free, and curl-curl."""
    k0 = 2.4
    kernel = MaxwellDMKKernel(k=k0)
    plan = select_dmk_parameters(3, kernel, root_extent=1.0, nlevels=2, eps=1e-6)
    lev0 = plan.diff_levels[0]

    # Symmetry in both real and Fourier space.
    dx = _make_test_displacements(3, 1.0)
    g_free = kernel.eval_free_space(dx)
    g_loc = kernel.eval_local_residual(dx, plan.sigma_root)
    np.testing.assert_allclose(g_free, np.swapaxes(g_free, 0, 1), atol=1e-13)
    np.testing.assert_allclose(g_loc, np.swapaxes(g_loc, 0, 1), atol=1e-13)

    k1 = np.linspace(-3.0, 3.0, 7)
    k_grid = np.meshgrid(k1, k1, k1, indexing="ij")
    d_hat = kernel.eval_diff_fourier(k_grid, lev0.sigma_fine, lev0.sigma_coarse)
    r_hat = kernel.eval_root_fourier(
        k_grid, plan.sigma_root, math.sqrt(3.0) * plan.root_extent
    )
    np.testing.assert_allclose(d_hat, np.swapaxes(d_hat, 0, 1), atol=1e-13)
    np.testing.assert_allclose(r_hat, np.swapaxes(r_hat, 0, 1), atol=1e-13)

    # Check exact Fourier relation: k . D_hat(k) = (1 - |k|^2 / k0^2) D_helm(k) k.
    helm3d = HelmholtzDMKKernel(3, k0)
    d_helm = helm3d.eval_diff_fourier(k_grid, lev0.sigma_fine, lev0.sigma_coarse)
    k_stack = np.stack(k_grid, axis=0)
    k2 = np.sum(k_stack * k_stack, axis=0)
    lhs = np.einsum("i...,ij...->j...", k_stack, d_hat)
    rhs = (1.0 - k2 / (k0 * k0)) * d_helm * k_stack
    np.testing.assert_allclose(lhs, rhs, rtol=1e-13, atol=1e-13)

    # Finite-difference check that div G_free == 0 for r > 0.
    h = 1e-6
    x0 = np.array([[0.31], [-0.22], [0.18]])
    div = np.zeros(3, dtype=np.complex128)
    for ax in range(3):
        step = np.zeros_like(x0)
        step[ax, 0] = h
        gp = kernel.eval_free_space(x0 + step)[:, :, 0]
        gm = kernel.eval_free_space(x0 - step)[:, :, 0]
        div += (gp[ax, :] - gm[ax, :]) / (2.0 * h)
    ref = float(np.linalg.norm(kernel.eval_free_space(x0)))
    assert np.linalg.norm(div) < 1e-7 * ref


def test_plan_telescoping_invariants_and_zero_levels():
    """Verify DMKPlanSpec scale telescoping invariants and nlevels == 0."""
    kernel = LaplaceDMKKernel(3)
    plan = select_dmk_parameters(3, kernel, root_extent=2.5, nlevels=4, eps=1e-8)

    assert isinstance(plan, DMKPlanSpec)
    assert plan.dim == 3
    assert plan.root_extent == pytest.approx(2.5)
    assert plan.nlevels == 4
    assert plan.sigma_root == pytest.approx(plan.sigma_leaf * (2**4))
    assert plan.root_level.level == -1
    assert plan.root_level.sigma_fine == pytest.approx(plan.sigma_root)
    assert math.isinf(plan.root_level.sigma_coarse)
    assert len(plan.diff_levels) == 4

    assert plan.diff_levels[0].sigma_coarse == pytest.approx(plan.sigma_root)
    assert plan.diff_levels[-1].sigma_fine == pytest.approx(plan.sigma_leaf)
    for lev, spec in enumerate(plan.diff_levels):
        assert spec.level == lev
        assert spec.box_extent == pytest.approx(2.5 * (0.5**lev))
        assert spec.sigma_coarse == pytest.approx(2.0 * spec.sigma_fine)
        assert spec.n_pw == len(spec.k_1d) == len(spec.w_1d)
        assert spec.n_pw % 2 == 1
        assert spec.k_1d[-1] == pytest.approx(spec.k_max)
        assert spec.k_1d[0] == pytest.approx(-spec.k_max)
        if lev + 1 < plan.nlevels:
            assert spec.sigma_fine == pytest.approx(
                plan.diff_levels[lev + 1].sigma_coarse
            )

    # Edge case: nlevels == 0 (single root + local splitting).
    plan0 = select_dmk_parameters(3, kernel, root_extent=1.0, nlevels=0, eps=1e-6)
    assert plan0.diff_levels == ()
    assert plan0.sigma_root == pytest.approx(plan0.sigma_leaf)
    dx = _make_test_displacements(3, 1.0)
    rec0 = _reconstruct_full_telescoping(kernel, plan0, dx)
    exact0 = kernel.eval_free_space(dx)
    assert np.all(_pointwise_rel_errors(rec0, exact0, False) < 1e-5)


def test_input_validation():
    """Verify clear ValueError messages for invalid inputs."""
    with pytest.raises(ValueError, match="dim"):
        LaplaceDMKKernel(4)
    with pytest.raises(ValueError, match="lam"):
        YukawaDMKKernel(3, lam=0.0)
    with pytest.raises(ValueError, match="k"):
        HelmholtzDMKKernel(2, k=-1.0)
    with pytest.raises(ValueError, match="k"):
        MaxwellDMKKernel(k=float("nan"))

    k3 = LaplaceDMKKernel(3)
    with pytest.raises(ValueError, match="does not match"):
        select_dmk_parameters(2, k3, root_extent=1.0, nlevels=2)
    with pytest.raises(ValueError, match="nlevels"):
        select_dmk_parameters(3, k3, root_extent=1.0, nlevels=-1)
    with pytest.raises(ValueError, match="eps"):
        select_dmk_parameters(3, k3, root_extent=1.0, nlevels=2, eps=1.5)
    with pytest.raises(ValueError, match="sigma_coarse"):
        k3.eval_diff_fourier(
            (np.zeros(2), np.zeros(2), np.zeros(2)), 0.5, 0.25
        )
    with pytest.raises(ValueError, match="dx"):
        k3.eval_free_space(np.ones((2, 4)))
    with pytest.raises(ValueError, match="k_grid"):
        k3.eval_diff_fourier((np.zeros(2), np.zeros(2)), 0.1, 0.2)
