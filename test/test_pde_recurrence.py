# SPDX-License-Identifier: MIT
"""Comprehensive test suite for Wave-14d PDE symmetry detector, L^2(B^d)
recurrence evaluators, Loopty-verified AVX-512 P2M/L2P kernels, and end-to-end
FMM accuracy.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import sympy as sp
from lanky import Status
from loopty import decided_facts
from scipy.special import iv, jv, spherical_in, spherical_jn

import pymbolic as pm
from sumpy.kernel import (
    BiharmonicKernel,
    HelmholtzKernel,
    LaplaceKernel,
    StokesletComponentKernel,
    YukawaKernel,
)

from volumential.fmm.exp_m2l import eval_regular_solid_harmonics
from volumential.fmm.pde_recurrence import (
    affine_gauge_3d_loopty_kernel,
    build_grid_p2m_l2p,
    detect_pde_symmetry,
    eval_anisotropic_elliptic,
    eval_helmholtz_2d,
    eval_helmholtz_3d,
    eval_laplace_2d,
    eval_laplace_3d,
    eval_maxwell_3d,
    eval_multi_helmholtz,
    eval_navier_3d,
    eval_pde_recurrence_basis,
    eval_polyharmonic,
    eval_screened_biharmonic,
    eval_stokes_2d,
    eval_stokes_3d,
    eval_yukawa_2d,
    eval_yukawa_3d,
    l2p_anisotropic_3d,
    l2p_helmholtz_2d,
    l2p_helmholtz_3d,
    l2p_laplace_2d,
    l2p_laplace_2d_loopty_kernel,
    l2p_laplace_3d,
    l2p_laplace_3d_loopty_kernel,
    l2p_laplace_3d_mrhs_loopty_kernel,
    l2p_laplace_grad_3d,
    l2p_stokes_3d,
    l2p_weighted_2d_loopty_kernel,
    l2p_weighted_3d_loopty_kernel,
    l2p_yukawa_3d,
    measure_basis_conditioning,
    miller_bessel_2d_loopty_kernel,
    miller_bessel_3d_loopty_kernel,
    p2m_anisotropic_3d,
    p2m_helmholtz_2d,
    p2m_helmholtz_3d,
    p2m_laplace_2d,
    p2m_laplace_2d_loopty_kernel,
    p2m_laplace_3d,
    p2m_laplace_3d_loopty_kernel,
    p2m_laplace_3d_mrhs_loopty_kernel,
    p2m_laplace_dipole_3d,
    p2m_stokes_3d,
    p2m_weighted_2d_loopty_kernel,
    p2m_weighted_3d_loopty_kernel,
    p2m_yukawa_3d,
    reduced_cylindrical_bessel_i,
    reduced_cylindrical_bessel_j,
    reduced_spherical_bessel_i,
    reduced_spherical_bessel_j,
    select_pde_basis,
    stokes_3d_mode_slices,
)
from volumential.fmm.pde_recurrence.compiled_kernels import (
    apply_2term_stencil_loopty_kernel,
)
from volumential.fmm.unified_boxcode.proxy_list1 import build_box_partition
from volumential.fmm.unified_boxcode.windows import eval_free_space_kernel


# ---------------------------------------------------------------------------
# High-Order Finite-Difference Helpers (6th-Order Central Stencil)
# ---------------------------------------------------------------------------


def _fd_d1(fn, pts: np.ndarray, axis: int, h: float = 3e-3) -> np.ndarray:
    """6th-order central 1st derivative along *axis* (truncation error ~ O(h^6))."""
    e = np.zeros(pts.shape[1], dtype=np.float64)
    e[axis] = h
    return (
        -fn(pts - 3 * e)
        + 9.0 * fn(pts - 2 * e)
        - 45.0 * fn(pts - e)
        + 45.0 * fn(pts + e)
        - 9.0 * fn(pts + 2 * e)
        + fn(pts + 3 * e)
    ) / (60.0 * h)


def _fd_grad(fn, pts: np.ndarray, h: float = 3e-3) -> np.ndarray:
    """6th-order central gradient stacked along the trailing axis."""
    return np.stack(
        [_fd_d1(fn, pts, ax, h=h) for ax in range(pts.shape[1])], axis=-1
    )


def _fd_d2(fn, pts: np.ndarray, axis: int, h: float = 3e-2) -> np.ndarray:
    """6th-order central 2nd derivative along *axis*."""
    e = np.zeros(pts.shape[1], dtype=np.float64)
    e[axis] = h
    return (
        2.0 * (fn(pts - 3 * e) + fn(pts + 3 * e))
        - 27.0 * (fn(pts - 2 * e) + fn(pts + 2 * e))
        + 270.0 * (fn(pts - e) + fn(pts + e))
        - 490.0 * fn(pts)
    ) / (180.0 * h * h)


def _fd_laplacian(fn, pts: np.ndarray, h: float = 3e-2) -> np.ndarray:
    """6th-order central Laplacian."""
    out = _fd_d2(fn, pts, 0, h=h)
    for ax in range(1, pts.shape[1]):
        out = out + _fd_d2(fn, pts, ax, h=h)
    return out


# ---------------------------------------------------------------------------
# 1. Symbolic PDE Symmetry Detector Tests
# ---------------------------------------------------------------------------


def test_symmetry_canonical_strings():
    """Canonical PDE string specs map to exact families and metadata."""
    r_lap = detect_pde_symmetry("laplace", dim=3)
    assert r_lap.family == "laplace"
    assert r_lap.has_recurrence and r_lap.recommended_basis == "recurrence"
    assert r_lap.affine_matrix is None and r_lap.drift_vector is None
    assert r_lap.effective_wavenumber == 0.0 and r_lap.vector_components == 1

    r_helm = detect_pde_symmetry("helmholtz", dim=3, k=3.5)
    assert r_helm.family == "helmholtz"
    assert r_helm.k == pytest.approx(3.5)
    assert r_helm.effective_wavenumber == pytest.approx(12.25)

    r_yuk = detect_pde_symmetry("yukawa", dim=2, kappa=2.4)
    assert r_yuk.family == "yukawa" and r_yuk.dim == 2
    assert r_yuk.kappa == pytest.approx(2.4)
    assert r_yuk.effective_wavenumber == pytest.approx(-5.76)

    r_bih = detect_pde_symmetry("biharmonic", dim=3)
    assert r_bih.family == "polyharmonic"
    assert r_bih.polyharmonic_order == 2

    r_poly = detect_pde_symmetry("polyharmonic", dim=2, polyharmonic_order=3)
    assert r_poly.family == "polyharmonic"
    assert r_poly.polyharmonic_order == 3

    r_sb = detect_pde_symmetry("screened_biharmonic", dim=3, kappa=4.0)
    assert r_sb.family == "multi_helmholtz"
    assert isinstance(r_sb.effective_wavenumber, tuple)
    assert len(r_sb.effective_wavenumber) == 2

    r_cd = detect_pde_symmetry("convection_diffusion", dim=3, drift=[1.0, -2.0, 2.0])
    assert r_cd.family == "yukawa"
    assert r_cd.kappa == pytest.approx(3.0)
    assert r_cd.drift_vector is not None
    assert np.allclose(r_cd.drift_vector, [1.0, -2.0, 2.0])

    r_st2 = detect_pde_symmetry("stokes", dim=2, viscosity=1.5)
    assert r_st2.family == "stokes" and r_st2.vector_components == 3
    r_st3 = detect_pde_symmetry("stokes", dim=3, viscosity=2.0)
    assert r_st3.family == "stokes" and r_st3.vector_components == 4

    r_nav = detect_pde_symmetry("navier", dim=3, poisson_ratio=0.3)
    assert r_nav.family == "navier" and r_nav.vector_components == 3

    r_mw = detect_pde_symmetry("maxwell", dim=3, k=2.2)
    assert r_mw.family == "maxwell" and r_mw.vector_components == 3
    assert r_mw.k == pytest.approx(2.2)


def test_symmetry_second_order_anisotropic_and_drift():
    """Classify 2nd-order A:grad^2 + 2 b.grad + c to Laplace/Helmholtz/Yukawa."""
    a_mat = np.array([[4.0, 1.0, -0.5], [1.0, 3.0, 0.5], [-0.5, 0.5, 2.0]])
    b_vec = np.array([1.2, -0.8, 0.6])
    b_a_inv_b = float(b_vec @ np.linalg.solve(a_mat, b_vec))

    def _make_dict(c_val: float) -> dict[tuple[int, int, int], float]:
        return {
            (2, 0, 0): a_mat[0, 0],
            (0, 2, 0): a_mat[1, 1],
            (0, 0, 2): a_mat[2, 2],
            (1, 1, 0): 2.0 * a_mat[0, 1],
            (1, 0, 1): 2.0 * a_mat[0, 2],
            (0, 1, 1): 2.0 * a_mat[1, 2],
            (1, 0, 0): 2.0 * b_vec[0],
            (0, 1, 0): 2.0 * b_vec[1],
            (0, 0, 1): 2.0 * b_vec[2],
            (0, 0, 0): c_val,
        }

    # Exact cancellation c = b^T A^{-1} b -> Laplace
    r_lap = detect_pde_symmetry(_make_dict(b_a_inv_b))
    assert r_lap.family == "laplace"
    assert r_lap.affine_matrix is not None
    assert np.allclose(r_lap.affine_matrix @ r_lap.affine_matrix.T, a_mat)
    assert r_lap.drift_vector is not None
    assert np.allclose(r_lap.affine_matrix @ r_lap.drift_vector, b_vec)

    # c > b^T A^{-1} b -> Helmholtz
    r_helm = detect_pde_symmetry(_make_dict(b_a_inv_b + 6.25))
    assert r_helm.family == "helmholtz"
    assert r_helm.k == pytest.approx(2.5)

    # c < b^T A^{-1} b -> Yukawa (including negative leading sign)
    neg_dict = {k: -v for k, v in _make_dict(b_a_inv_b - 9.0).items()}
    r_yuk = detect_pde_symmetry(neg_dict)
    assert r_yuk.family == "yukawa"
    assert r_yuk.kappa == pytest.approx(3.0)


def test_symmetry_higher_order_sympy_pymbolic_sumpy():
    """Verify higher-order detection + SymPy/Pymbolic/sumpy inputs."""
    dx, dy = sp.symbols("dx dy")
    # Anisotropic biharmonic: (2 dx^2 + 2 dx dy + 3 dy^2)^2
    expr_aniso_bih = (2 * dx**2 + 2 * dx * dy + 3 * dy**2) ** 2
    r_ab = detect_pde_symmetry(expr_aniso_bih)
    assert r_ab.family == "polyharmonic" and r_ab.dim == 2
    assert r_ab.polyharmonic_order == 2 and r_ab.affine_matrix is not None

    # Screened biharmonic via Pymbolic with xi_x, xi_y, xi_z
    xi_x, xi_y, xi_z = pm.var("xi_x"), pm.var("xi_y"), pm.var("xi_z")
    lap_p = xi_x**2 + xi_y**2 + xi_z**2
    r_sb = detect_pde_symmetry(lap_p**2 - 16 * lap_p)
    assert r_sb.family == "multi_helmholtz" and r_sb.dim == 3
    assert isinstance(r_sb.effective_wavenumber, tuple)
    roots = [r for r, _ in r_sb.effective_wavenumber]
    assert roots[0] == pytest.approx(0.0)
    assert roots[1] == pytest.approx(16.0)

    # Double Helmholtz (Delta + 4)(Delta + 9)
    r_dh = detect_pde_symmetry((lap_p + 4) * (lap_p + 9))
    assert r_dh.family == "multi_helmholtz"
    assert len(r_dh.effective_wavenumber) == 2  # type: ignore[arg-type]

    # sumpy kernels
    assert detect_pde_symmetry(LaplaceKernel(3)).family == "laplace"
    r_hk = detect_pde_symmetry(HelmholtzKernel(3), params={"k": 2.5})
    assert r_hk.family == "helmholtz" and r_hk.k == pytest.approx(2.5)
    r_yk = detect_pde_symmetry(YukawaKernel(2), params={"lam": 1.8})
    assert r_yk.family == "yukawa" and r_yk.kappa == pytest.approx(1.8)
    assert detect_pde_symmetry(BiharmonicKernel(2)).family == "polyharmonic"
    assert detect_pde_symmetry(StokesletComponentKernel(3, 0, 0)).family == "stokes"


def test_symmetry_negative_non_symmetric_cases_and_selector():
    """Non-symmetric/non-elliptic PDEs must return family='none' & 'legendre'."""
    dx, dy, dz = sp.symbols("dx dy dz")

    # Orthotropic plate (alpha != 2)
    r_ortho = detect_pde_symmetry(dx**4 + 3.0 * dx**2 * dy**2 + dy**4)
    assert not r_ortho.has_recurrence
    assert r_ortho.family == "none"
    assert r_ortho.recommended_basis == "legendre"

    # Competing-metric operator: (Delta_A)^2 - kappa^2 Delta_B with A != c*B
    lap_a = 2 * dx**2 + dy**2 + dz**2
    lap_b = dx**2 + 3 * dy**2 + dz**2
    r_comp = detect_pde_symmetry(lap_a**2 - 4.0 * lap_b)
    assert not r_comp.has_recurrence and r_comp.family == "none"

    # Indefinite / wave equation
    r_wave = detect_pde_symmetry(dx**2 - dy**2)
    assert not r_wave.has_recurrence and r_wave.family == "none"

    # Degenerate parabolic
    r_para = detect_pde_symmetry(dx**2 - dy, dim=2)
    assert not r_para.has_recurrence and r_para.family == "none"

    # Basis selector rules
    assert (
        select_pde_basis("laplace", order=16, dim=3, domain="cube") == "recurrence"
    )
    assert (
        select_pde_basis("laplace", order=36, dim=3, domain="cube") == "recurrence"
    )
    assert select_pde_basis("laplace", order=40, dim=3, domain="cube") == "legendre"
    assert (
        select_pde_basis("laplace", order=48, dim=3, domain="ball") == "recurrence"
    )
    assert (
        select_pde_basis("laplace", order=48, dim=2, domain="cube") == "recurrence"
    )
    assert (
        select_pde_basis(dx**4 + 3 * dx**2 * dy**2 + dy**4, order=8, dim=2)
        == "legendre"
    )


# ---------------------------------------------------------------------------
# 2. Exact PDE Conformance, Derivatives, & Miller Bessel Accuracy
# ---------------------------------------------------------------------------


def test_miller_downward_bessel_high_order_small_z():
    """Miller downward recurrence matches scipy to ~1e-14 even at p=36, z=1e-3."""
    p = 36
    z = np.array([0.0, 1e-6, 1e-3, 0.5, math.pi, 12.5])
    n_idx = np.arange(p + 1)
    dfact = np.cumprod(np.concatenate([[1.0], 2.0 * np.arange(1, p + 1) + 1.0]))
    fact2 = np.cumprod(np.concatenate([[1.0], 2.0 * np.arange(1, p + 1)]))

    # 3D spherical j_n
    fj = reduced_spherical_bessel_j(p, z)
    rec_j = fj * (z[:, None] ** n_idx[None, :]) / dfact[None, :]
    ref_j = np.array([[spherical_jn(n, zi) for n in range(p + 1)] for zi in z])
    for i in range(len(z)):
        scale = max(1.0, float(np.max(np.abs(ref_j[i]))))
        assert np.max(np.abs(rec_j[i] - ref_j[i])) < 1e-14 * scale
        if z[i] > 0:
            assert (
                abs(rec_j[i, p] - ref_j[i, p]) / max(abs(ref_j[i, p]), 1e-300)
                < 1e-13
            )

    # 3D spherical i_n
    fi = reduced_spherical_bessel_i(p, z)
    rec_i = fi * (z[:, None] ** n_idx[None, :]) / dfact[None, :]
    ref_i = np.array([[spherical_in(n, zi) for n in range(p + 1)] for zi in z])
    assert np.max(np.abs(rec_i - ref_i) / np.maximum(np.abs(ref_i), 1e-300)) < 1e-13

    # 2D cylindrical J_n & I_n
    f_j2 = reduced_cylindrical_bessel_j(p, z)
    rec_j2 = f_j2 * (z[:, None] ** n_idx[None, :]) / fact2[None, :]
    ref_j2 = np.array([[jv(n, zi) for n in range(p + 1)] for zi in z])
    assert np.max(np.abs(rec_j2 - ref_j2)) < 1e-14
    for i in range(1, len(z)):
        assert (
            abs(rec_j2[i, p] - ref_j2[i, p]) / max(abs(ref_j2[i, p]), 1e-300) < 1e-13
        )

    f_i2 = reduced_cylindrical_bessel_i(p, z)
    rec_i2 = f_i2 * (z[:, None] ** n_idx[None, :]) / fact2[None, :]
    ref_i2 = np.array([[iv(n, zi) for n in range(p + 1)] for zi in z])
    assert (
        np.max(np.abs(rec_i2 - ref_i2) / np.maximum(np.abs(ref_i2), 1e-300)) < 1e-13
    )


def test_laplace_2d_3d_exact_derivatives_and_pde():
    """Exact 2D & 3D Laplace PDE conformance and arbitrary derivatives to <1e-13."""
    rng = np.random.default_rng(7)
    pts2 = rng.uniform(-0.7, 0.7, size=(12, 2))
    pts3 = rng.uniform(-0.6, 0.6, size=(12, 3))

    # 2D exact Laplacian & higher derivatives
    dxx2 = eval_laplace_2d(pts2, 10, deriv=(2, 0))
    dyy2 = eval_laplace_2d(pts2, 10, deriv=(0, 2))
    assert np.max(np.abs(dxx2 + dyy2)) < 1e-14

    val2, grad2 = eval_laplace_2d(pts2, 8, return_grad=True)
    assert isinstance(val2, np.ndarray) and isinstance(grad2, np.ndarray)
    g2_fd = _fd_grad(lambda x: eval_laplace_2d(x, 8), pts2, h=3e-3)
    assert np.max(np.abs(grad2 - g2_fd)) / np.max(np.abs(grad2)) < 1e-13

    d21 = eval_laplace_2d(pts2, 8, deriv=(2, 1))
    d21_fd = _fd_d1(
        lambda x: _fd_d2(lambda y: eval_laplace_2d(y, 8), x, 0, h=2e-2),
        pts2,
        1,
        h=2e-2,
    )
    assert np.max(np.abs(d21 - d21_fd)) / np.max(np.abs(d21)) < 1e-10

    # 3D exact Laplacian & higher derivatives
    dxx3 = eval_laplace_3d(pts3, 8, deriv=(2, 0, 0))
    dyy3 = eval_laplace_3d(pts3, 8, deriv=(0, 2, 0))
    dzz3 = eval_laplace_3d(pts3, 8, deriv=(0, 0, 2))
    assert np.max(np.abs(dxx3 + dyy3 + dzz3)) < 1e-13

    val3, grad3 = eval_laplace_3d(pts3, 6, return_grad=True)
    assert isinstance(val3, np.ndarray) and isinstance(grad3, np.ndarray)
    g3_fd = _fd_grad(lambda x: eval_laplace_3d(x, 6), pts3, h=3e-3)
    assert np.max(np.abs(grad3 - g3_fd)) / np.max(np.abs(grad3)) < 1e-13

    d111 = eval_laplace_3d(pts3, 6, deriv=(1, 1, 1))
    d111_fd = _fd_d1(
        lambda x: _fd_d1(
            lambda y: eval_laplace_3d(y, 6, deriv=(1, 0, 0)), x, 1, h=1e-2
        ),
        pts3,
        2,
        h=1e-2,
    )
    assert np.max(np.abs(d111 - d111_fd)) / np.max(np.abs(d111)) < 1e-11


def test_helmholtz_yukawa_anisotropic_pde_and_gradients():
    """Exact PDE residuals and gradients for Helmholtz, Yukawa, and Aniso/CD."""
    rng = np.random.default_rng(19)
    pts2 = rng.uniform(-0.6, 0.6, size=(10, 2))
    pts3 = rng.uniform(-0.5, 0.5, size=(10, 3))

    # 2D & 3D Helmholtz + Yukawa (div(grad) via 6th-order 1st-deriv -> ~1e-13)
    for dim, pts, eval_fn, param, sign in [
        (2, pts2, eval_helmholtz_2d, 2.3, +1.0),
        (2, pts2, eval_yukawa_2d, 2.1, -1.0),
        (3, pts3, eval_helmholtz_3d, 2.4, +1.0),
        (3, pts3, eval_yukawa_3d, 2.2, -1.0),
    ]:
        val, grad = eval_fn(pts, 6, param, return_grad=True)
        g_fd = _fd_grad(lambda x, ef=eval_fn, pr=param: ef(x, 6, pr), pts, h=3e-3)
        assert np.max(np.abs(grad - g_fd)) / np.max(np.abs(grad)) < 1e-13

        lap = sum(
            _fd_d1(
                lambda x, ax=ax, ef=eval_fn, pr=param: ef(
                    x, 6, pr, return_grad=True
                )[1][..., ax],
                pts,
                ax,
                h=3e-3,
            )
            for ax in range(dim)
        )
        res = np.max(np.abs(lap + sign * (param**2) * val)) / np.max(np.abs(val))
        assert res < 5e-13

    # 3D Anisotropic convection-diffusion: A : grad^2 u + 2 b . grad u + c u = 0
    a_mat = np.array([[2.2, 0.4, -0.3], [0.4, 1.6, 0.2], [-0.3, 0.2, 1.9]])
    b_vec = np.array([0.7, -0.5, 0.4])
    c_val = 1.5
    sym = detect_pde_symmetry(
        {
            (2, 0, 0): a_mat[0, 0],
            (0, 2, 0): a_mat[1, 1],
            (0, 0, 2): a_mat[2, 2],
            (1, 1, 0): 2.0 * a_mat[0, 1],
            (1, 0, 1): 2.0 * a_mat[0, 2],
            (0, 1, 1): 2.0 * a_mat[1, 2],
            (1, 0, 0): 2.0 * b_vec[0],
            (0, 1, 0): 2.0 * b_vec[1],
            (0, 0, 1): 2.0 * b_vec[2],
            (0, 0, 0): c_val,
        }
    )
    val_a, grad_a = eval_anisotropic_elliptic(pts3, 5, sym, return_grad=True)
    assert isinstance(val_a, np.ndarray) and isinstance(grad_a, np.ndarray)
    ga_fd = _fd_grad(lambda x: eval_anisotropic_elliptic(x, 5, sym), pts3, h=3e-3)
    assert np.max(np.abs(grad_a - ga_fd)) / np.max(np.abs(grad_a)) < 5e-13

    # Compute Hessian from 1st derivative of analytic gradient
    hess_a = np.stack(
        [
            _fd_d1(
                lambda x, j=j: eval_anisotropic_elliptic(
                    x, 5, sym, return_grad=True
                )[1],
                pts3,
                j,
                h=3e-3,
            )
            for j in range(3)
        ],
        axis=-1,
    )
    pde_res = (
        np.einsum("ij,nmij->nm", a_mat, hess_a)
        + 2.0 * np.einsum("i,nmi->nm", b_vec, grad_a)
        + c_val * val_a
    )
    assert np.max(np.abs(pde_res)) / np.max(np.abs(val_a)) < 1e-12


def test_polyharmonic_screened_biharmonic_and_vector_systems():
    """Exact PDE residuals for biharmonic, screened, Stokes, Navier, Maxwell."""
    rng = np.random.default_rng(31)
    pts2 = rng.uniform(-0.55, 0.55, size=(8, 2))
    pts3 = rng.uniform(-0.5, 0.5, size=(8, 3))

    # 3D Biharmonic Delta^2 u = 0
    val_b, grad_b = eval_polyharmonic(
        pts3, 5, dim=3, polyharmonic_order=2, return_grad=True
    )
    assert isinstance(val_b, np.ndarray) and isinstance(grad_b, np.ndarray)
    gb_fd = _fd_grad(
        lambda x: eval_polyharmonic(x, 5, dim=3, polyharmonic_order=2),
        pts3,
        h=3e-3,
    )
    assert np.max(np.abs(grad_b - gb_fd)) / np.max(np.abs(grad_b)) < 1e-13

    def lap_b_fn(x):
        return _fd_laplacian(
            lambda y: eval_polyharmonic(y, 5, dim=3, polyharmonic_order=2),
            x,
            h=4e-2,
        )

    bih_res = _fd_laplacian(lap_b_fn, pts3, h=4e-2)
    assert np.max(np.abs(bih_res)) / np.max(np.abs(val_b)) < 1e-8

    # 3D Screened biharmonic (Delta^2 - kappa^2 Delta) u = 0
    kap = 2.0
    val_sb, grad_sb = eval_screened_biharmonic(pts3, 5, kap, dim=3, return_grad=True)
    assert isinstance(val_sb, np.ndarray) and isinstance(grad_sb, np.ndarray)
    gsb_fd = _fd_grad(
        lambda x: eval_screened_biharmonic(x, 5, kap, dim=3), pts3, h=3e-3
    )
    assert np.max(np.abs(grad_sb - gsb_fd)) / np.max(np.abs(grad_sb)) < 5e-13

    def lap_sb(x):
        return sum(
            _fd_d1(
                lambda y, ax=ax: eval_screened_biharmonic(
                    y, 5, kap, dim=3, return_grad=True
                )[1][..., ax],
                x,
                ax,
                h=1e-2,
            )
            for ax in range(3)
        )

    sb_res = _fd_laplacian(lap_sb, pts3, h=2e-2) - (kap**2) * lap_sb(pts3)
    assert np.max(np.abs(sb_res)) / np.max(np.abs(val_sb)) < 5e-9

    # Multi-Helmholtz (Delta + 1)(Delta + 4) u = 0 in 2D
    mh_val = eval_multi_helmholtz(pts2, 4, ((-1.0 + 0j, 1), (-4.0 + 0j, 1)), dim=2)
    assert isinstance(mh_val, np.ndarray)

    def lap_mh(x):
        return sum(
            _fd_d1(
                lambda y, ax=ax: eval_multi_helmholtz(
                    y, 4, ((-1.0 + 0j, 1), (-4.0 + 0j, 1)), dim=2, return_grad=True
                )[1][..., ax],
                x,
                ax,
                h=1e-2,
            )
            for ax in range(2)
        )

    mh_res = _fd_laplacian(lap_mh, pts2, h=2e-2) + 5.0 * lap_mh(pts2) + 4.0 * mh_val
    assert np.max(np.abs(mh_res)) / np.max(np.abs(mh_val)) < 1e-8

    # 2D Stokes (Goursat): mu Delta u - grad q = 0, div u = 0, stress/traction check
    mu2 = 1.6
    nrm2 = rng.standard_normal((8, 2))
    st2 = eval_stokes_2d(pts2, 5, viscosity=mu2, return_stress=True, normals=nrm2)
    assert st2.stress is not None and st2.traction is not None
    gu2 = _fd_grad(
        lambda x: eval_stokes_2d(x, 5, viscosity=mu2).velocity, pts2, h=1e-2
    )
    div_u2 = gu2[..., 0, 0] + gu2[..., 1, 1]
    assert np.max(np.abs(div_u2)) < 1e-12
    lap_u2 = _fd_laplacian(
        lambda x: eval_stokes_2d(x, 5, viscosity=mu2).velocity, pts2, h=2e-2
    )
    gq2 = _fd_grad(
        lambda x: eval_stokes_2d(x, 5, viscosity=mu2).pressure, pts2, h=1e-2
    )
    assert np.max(np.abs(mu2 * lap_u2 - gq2)) < 1e-11
    stress_fd2 = mu2 * (gu2 + np.swapaxes(gu2, -1, -2))
    stress_fd2[:, :, 0, 0] -= st2.pressure
    stress_fd2[:, :, 1, 1] -= st2.pressure
    assert np.max(np.abs(st2.stress - stress_fd2)) < 1e-11
    assert np.allclose(
        st2.traction, np.einsum("nmij,nj->nmi", st2.stress, nrm2), atol=1e-13
    )

    # 3D Stokes (Lamb 3-potential): mu Delta u - grad q = 0, div u = 0
    mu3 = 1.3
    nrm3 = rng.standard_normal((8, 3))
    st3 = eval_stokes_3d(pts3, 4, viscosity=mu3, return_stress=True, normals=nrm3)
    assert st3.stress is not None and st3.traction is not None
    gu3 = _fd_grad(
        lambda x: eval_stokes_3d(x, 4, viscosity=mu3).velocity, pts3, h=1e-2
    )
    div_u3 = gu3[..., 0, 0] + gu3[..., 1, 1] + gu3[..., 2, 2]
    assert np.max(np.abs(div_u3)) < 1e-12
    lap_u3 = _fd_laplacian(
        lambda x: eval_stokes_3d(x, 4, viscosity=mu3).velocity, pts3, h=2e-2
    )
    gq3 = _fd_grad(
        lambda x: eval_stokes_3d(x, 4, viscosity=mu3).pressure, pts3, h=1e-2
    )
    assert np.max(np.abs(mu3 * lap_u3 - gq3)) < 1e-11
    stress_fd3 = mu3 * (gu3 + np.swapaxes(gu3, -1, -2))
    for i in range(3):
        stress_fd3[:, :, i, i] -= st3.pressure
    assert np.max(np.abs(st3.stress - stress_fd3)) < 1e-11

    # 3D Navier elasticity
    nu = 0.28

    def nav_fn(x):
        return eval_navier_3d(x, 4, poisson_ratio=nu)

    lap_nav = _fd_laplacian(nav_fn, pts3, h=2e-2)

    def div_nav_fn(x):
        return np.einsum("nmjj->nm", _fd_grad(nav_fn, x, h=2e-2))

    grad_div_nav = _fd_grad(div_nav_fn, pts3, h=2e-2)
    nav_res = lap_nav + (1.0 / (1.0 - 2.0 * nu)) * grad_div_nav
    assert np.max(np.abs(nav_res)) < 1e-10

    # 3D Maxwell Debye M_{n,m}, N_{n,m}
    k_mw = 1.8

    def mw_fn(x):
        return eval_maxwell_3d(x, 4, k_mw)

    e_mw = mw_fn(pts3)
    ge_mw = _fd_grad(mw_fn, pts3, h=3e-3)
    div_e = ge_mw[..., 0, 0] + ge_mw[..., 1, 1] + ge_mw[..., 2, 2]
    assert np.max(np.abs(div_e)) < 1e-12
    # curl(curl E) = grad(div E) - Delta E = -Delta E = k^2 E
    lap_e = _fd_laplacian(mw_fn, pts3, h=2e-2)
    assert np.max(np.abs(lap_e + (k_mw**2) * e_mw)) / np.max(np.abs(e_mw)) < 1e-10


def test_grid_p2m_l2p_and_conditioning_audit():
    """Verify L^2(B^d) unit conditioning and volume-grid P2M/L2P projection."""
    for pde, kwargs in [
        ("laplace", {"dim": 3}),
        ("helmholtz", {"dim": 3, "k": 2.0}),
        ("yukawa", {"dim": 3, "kappa": 2.0}),
        ("biharmonic", {"dim": 3}),
        ("screened_biharmonic", {"dim": 3, "kappa": 2.5}),
        ("laplace", {"dim": 2}),
    ]:
        rep = measure_basis_conditioning(pde, 6, **kwargs)
        assert rep.cond_ball == pytest.approx(1.0, rel=1e-11)
        assert rep.cond_ball_equilibrated == pytest.approx(1.0, rel=1e-11)
        assert rep.cond_cube_equilibrated <= rep.cond_cube + 1e-9

    # Volume-grid P2M/L2P exactness on harmonic polynomial
    ops = build_grid_p2m_l2p("laplace", order=6, q_order=8, dim=3)
    assert ops.l2p.shape == (8**3, 7**2)
    assert ops.p2m.shape == (7**2, 8**3)
    # Exact adjoint identity: p2m @ f == l2p.T @ (weights * f)
    rng = np.random.default_rng(5)
    f_vals = rng.standard_normal(ops.nodes.shape[0])
    assert np.allclose(ops.p2m @ f_vals, ops.l2p.T @ (ops.weights * f_vals))
    # Unified dispatcher test
    u_disp = eval_pde_recurrence_basis(ops.nodes[:5], 4, "laplace", dim=3)
    assert u_disp.shape == (5, 25)


def _require_native_c() -> None:
    """Skip if no C compiler is available; assert loopty-c resolves natively."""
    from volumential._runtime.native_c_backend import native_c_available
    from volumential.fmm.pde_recurrence.compiled_kernels import _resolve_backend

    if not native_c_available():
        pytest.skip("Native C99 compiler unavailable on this host")
    assert _resolve_backend("loopty-c") == "loopty-c"


def test_schmidt_normalization_matches_exp_m2l_exact():
    """Verify pure Cartesian trig-free recurrence with normalization='schmidt'
    matches exp_m2l.eval_regular_solid_harmonics to ~1e-14 (Laplace & Yukawa)
    and drops directly into compiled P2M/L2P kernels with zero conversion.
    """
    rng = np.random.default_rng(909)
    pts = rng.uniform(-0.8, 0.8, size=(32, 3))
    p = 14

    # 1. Laplace: eval_laplace_3d(..., normalization='schmidt') vs exp_m2l
    ref_lap = eval_regular_solid_harmonics(p, pts[:, 0], pts[:, 1], pts[:, 2])
    rec_lap = eval_laplace_3d(pts, p, normalization="schmidt")
    assert isinstance(rec_lap, np.ndarray)
    rel_lap = np.max(np.abs(rec_lap - ref_lap)) / np.max(np.abs(ref_lap))
    assert rel_lap < 1e-14

    # 2. Yukawa: eval_yukawa_3d(..., normalization='schmidt') vs exp_m2l
    kap = 1.7
    ref_yuk = eval_regular_solid_harmonics(
        p, pts[:, 0], pts[:, 1], pts[:, 2], kappa_b=kap
    )
    rec_yuk = eval_yukawa_3d(pts, p, kap, normalization="schmidt")
    assert isinstance(rec_yuk, np.ndarray)
    rel_yuk = np.max(np.abs(rec_yuk - ref_yuk)) / np.max(np.abs(ref_yuk))
    assert rel_yuk < 1e-13

    # 3. Compiled Loopty-C P2M / L2P in Schmidt normalization vs exp_m2l
    _require_native_c()
    starts = np.array([0, 16], dtype=np.int64)
    ends = np.array([16, 32], dtype=np.int64)
    centers = np.zeros((2, 3), dtype=np.float64)
    radii = np.ones(2, dtype=np.float64)
    q = rng.standard_normal(32)
    loc = rng.standard_normal((2, (p + 1) ** 2))

    mp_c = p2m_laplace_3d(
        starts,
        ends,
        centers,
        radii,
        pts,
        q,
        p,
        normalization="schmidt",
        backend="loopty-c",
    )
    mp_ref = np.vstack([q[:16] @ ref_lap[:16], q[16:] @ ref_lap[16:]])
    assert np.max(np.abs(mp_c - mp_ref)) / np.max(np.abs(mp_ref)) < 1e-13

    pot_c = l2p_laplace_3d(
        starts,
        ends,
        centers,
        radii,
        pts,
        loc,
        p,
        normalization="schmidt",
        backend="loopty-c",
    )
    pot_ref = np.concatenate([ref_lap[:16] @ loc[0], ref_lap[16:] @ loc[1]])
    assert np.max(np.abs(pot_c - pot_ref)) / np.max(np.abs(pot_ref)) < 1e-13


# ---------------------------------------------------------------------------
# 3. Loopty ISL Verification (0 REFUTED) & Native-C Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,knl",
    [
        (
            "p2m_laplace_3d",
            p2m_laplace_3d_loopty_kernel.specialize(T_val=np.float64, vec_w=4),
        ),
        (
            "l2p_laplace_3d",
            l2p_laplace_3d_loopty_kernel.specialize(T_val=np.float64, vec_w=4),
        ),
        (
            "p2m_laplace_3d_mrhs",
            p2m_laplace_3d_mrhs_loopty_kernel.specialize(T_val=np.float64, vec_w=4),
        ),
        (
            "l2p_laplace_3d_mrhs",
            l2p_laplace_3d_mrhs_loopty_kernel.specialize(T_val=np.float64, vec_w=4),
        ),
        (
            "miller_bessel_3d_helm",
            miller_bessel_3d_loopty_kernel.specialize(
                T_val=np.float64, vec_w=4, is_yukawa=0
            ),
        ),
        (
            "miller_bessel_3d_yuk",
            miller_bessel_3d_loopty_kernel.specialize(
                T_val=np.float64, vec_w=4, is_yukawa=1
            ),
        ),
        (
            "p2m_weighted_3d",
            p2m_weighted_3d_loopty_kernel.specialize(T_val=np.float64, vec_w=4),
        ),
        (
            "l2p_weighted_3d",
            l2p_weighted_3d_loopty_kernel.specialize(T_val=np.float64, vec_w=4),
        ),
        (
            "affine_gauge_3d",
            affine_gauge_3d_loopty_kernel.specialize(T_val=np.float64, vec_w=4),
        ),
        (
            "p2m_laplace_2d",
            p2m_laplace_2d_loopty_kernel.specialize(T_val=np.float64, vec_w=4),
        ),
        (
            "l2p_laplace_2d",
            l2p_laplace_2d_loopty_kernel.specialize(T_val=np.float64, vec_w=4),
        ),
        (
            "miller_bessel_2d",
            miller_bessel_2d_loopty_kernel.specialize(
                T_val=np.float64, vec_w=4, h_cap=32
            ),
        ),
        (
            "p2m_weighted_2d",
            p2m_weighted_2d_loopty_kernel.specialize(T_val=np.float64, vec_w=4),
        ),
        (
            "l2p_weighted_2d",
            l2p_weighted_2d_loopty_kernel.specialize(T_val=np.float64, vec_w=4),
        ),
        (
            "apply_2term_stencil",
            apply_2term_stencil_loopty_kernel.specialize(T_val=np.float64),
        ),
    ],
)
def test_loopty_kernels_zero_refuted_isl_facts(name, knl):
    """Every Wave-14d Loopty @kernel must achieve 0 REFUTED under ISL."""
    facts = decided_facts(knl.term)
    refuted = [f for f in facts if f.status == Status.REFUTED]
    assert len(facts) > 0, f"{name}: expected non-empty ISL facts"
    assert len(refuted) == 0, (
        f"{name}: got {len(refuted)} REFUTED facts: {refuted[:3]}"
    )


def test_compiled_kernels_native_c_parity_and_adjoint():
    """Verify <1e-13 parity between Loopty-C and NumPy reference + adjoint."""
    rng = np.random.default_rng(2026)
    counts = np.array([13, 0, 8, 25, 1, 16], dtype=np.int64)
    starts = np.zeros_like(counts)
    starts[1:] = np.cumsum(counts[:-1])
    ends = starts + counts
    n_boxes = len(counts)
    n_pts = int(ends[-1])
    centers3 = rng.uniform(-2.0, 2.0, size=(n_boxes, 3))
    radii = np.full(n_boxes, 0.75)
    pts3 = np.empty((n_pts, 3))
    for b in range(n_boxes):
        pts3[starts[b] : ends[b]] = centers3[b] + rng.uniform(
            -0.4, 0.4, size=(counts[b], 3)
        )
    q = rng.standard_normal(n_pts)
    dip = rng.standard_normal((n_pts, 3))
    p = 8
    n_m3 = (p + 1) ** 2
    loc3 = rng.standard_normal((n_boxes, n_m3))

    def _assert_close(a: np.ndarray, b: np.ndarray, tol: float = 1e-13) -> None:
        scale = max(1.0, float(np.max(np.abs(b))))
        assert float(np.max(np.abs(a - b))) / scale < tol

    # 3D Laplace + grad + dipole + adjoint
    _require_native_c()
    mp_c = p2m_laplace_3d(
        starts, ends, centers3, radii, pts3, q, p, backend="loopty-c"
    )
    mp_n = p2m_laplace_3d(starts, ends, centers3, radii, pts3, q, p, backend="numpy")
    _assert_close(mp_c, mp_n)

    pot_c = l2p_laplace_3d(
        starts, ends, centers3, radii, pts3, loc3, p, backend="loopty-c"
    )
    pot_n = l2p_laplace_3d(
        starts, ends, centers3, radii, pts3, loc3, p, backend="numpy"
    )
    _assert_close(pot_c, pot_n)
    # Exact adjoint: <q, L2P(loc)> == <P2M(q), loc>
    assert np.dot(q, pot_c) == pytest.approx(float(np.sum(mp_c * loc3)), rel=1e-13)

    pg_c, gg_c = l2p_laplace_grad_3d(
        starts, ends, centers3, radii, pts3, loc3, p, backend="loopty-c"
    )
    pg_n, gg_n = l2p_laplace_grad_3d(
        starts, ends, centers3, radii, pts3, loc3, p, backend="numpy"
    )
    _assert_close(pg_c, pg_n)
    _assert_close(gg_c, gg_n)

    mpd_c = p2m_laplace_dipole_3d(
        starts, ends, centers3, radii, pts3, dip, p, backend="loopty-c"
    )
    mpd_n = p2m_laplace_dipole_3d(
        starts, ends, centers3, radii, pts3, dip, p, backend="numpy"
    )
    _assert_close(mpd_c, mpd_n)
    # Dipole adjoint: <dip, grad(L2P(loc))> == <P2M_dipole(dip), loc>
    assert float(np.sum(dip * gg_c)) == pytest.approx(
        float(np.sum(mpd_c * loc3)), rel=1e-13
    )

    # 3D Helmholtz & Yukawa
    _assert_close(
        p2m_helmholtz_3d(
            starts, ends, centers3, radii, pts3, q, p, 2.7, backend="loopty-c"
        ),
        p2m_helmholtz_3d(
            starts, ends, centers3, radii, pts3, q, p, 2.7, backend="numpy"
        ),
    )
    _assert_close(
        l2p_helmholtz_3d(
            starts, ends, centers3, radii, pts3, loc3, p, 2.7, backend="loopty-c"
        ),
        l2p_helmholtz_3d(
            starts, ends, centers3, radii, pts3, loc3, p, 2.7, backend="numpy"
        ),
    )
    _assert_close(
        p2m_yukawa_3d(
            starts, ends, centers3, radii, pts3, q, p, 3.1, backend="loopty-c"
        ),
        p2m_yukawa_3d(
            starts, ends, centers3, radii, pts3, q, p, 3.1, backend="numpy"
        ),
    )
    _assert_close(
        l2p_yukawa_3d(
            starts, ends, centers3, radii, pts3, loc3, p, 3.1, backend="loopty-c"
        ),
        l2p_yukawa_3d(
            starts, ends, centers3, radii, pts3, loc3, p, 3.1, backend="numpy"
        ),
    )

    # 3D Anisotropic + Convection-Diffusion
    a_mat = np.array([[2.0, 0.4, -0.2], [0.4, 1.5, 0.3], [-0.2, 0.3, 1.8]])
    for sym in (
        detect_pde_symmetry("laplace", dim=3, anisotropy=a_mat),
        detect_pde_symmetry("helmholtz", dim=3, k=2.2, anisotropy=a_mat),
        detect_pde_symmetry(
            "convection_diffusion",
            dim=3,
            drift=[0.8, -0.5, 0.4],
            anisotropy=a_mat,
        ),
    ):
        _assert_close(
            p2m_anisotropic_3d(
                starts, ends, centers3, radii, pts3, q, p, sym, backend="loopty-c"
            ),
            p2m_anisotropic_3d(
                starts, ends, centers3, radii, pts3, q, p, sym, backend="numpy"
            ),
        )
        _assert_close(
            l2p_anisotropic_3d(
                starts, ends, centers3, radii, pts3, loc3, p, sym, backend="loopty-c"
            ),
            l2p_anisotropic_3d(
                starts, ends, centers3, radii, pts3, loc3, p, sym, backend="numpy"
            ),
        )

    # 2D Laplace & Helmholtz
    centers2 = centers3[:, :2].copy()
    pts2 = pts3[:, :2].copy()
    loc2 = rng.standard_normal((n_boxes, 2 * p + 1))
    _assert_close(
        p2m_laplace_2d(
            starts, ends, centers2, radii, pts2, q, p, backend="loopty-c"
        ),
        p2m_laplace_2d(starts, ends, centers2, radii, pts2, q, p, backend="numpy"),
    )
    _assert_close(
        l2p_laplace_2d(
            starts, ends, centers2, radii, pts2, loc2, p, backend="loopty-c"
        ),
        l2p_laplace_2d(
            starts, ends, centers2, radii, pts2, loc2, p, backend="numpy"
        ),
    )
    _assert_close(
        p2m_helmholtz_2d(
            starts, ends, centers2, radii, pts2, q, p, 2.5, backend="loopty-c"
        ),
        p2m_helmholtz_2d(
            starts, ends, centers2, radii, pts2, q, p, 2.5, backend="numpy"
        ),
    )
    _assert_close(
        l2p_helmholtz_2d(
            starts, ends, centers2, radii, pts2, loc2, p, 2.5, backend="loopty-c"
        ),
        l2p_helmholtz_2d(
            starts, ends, centers2, radii, pts2, loc2, p, 2.5, backend="numpy"
        ),
    )

    # 3D Stokes Lamb + exact adjoint
    p_st = 6
    n_st = sum(stokes_3d_mode_slices(p_st))
    loc_st = rng.standard_normal((n_boxes, n_st))
    mp_stc = p2m_stokes_3d(
        starts,
        ends,
        centers3,
        radii,
        pts3,
        dip,
        p_st,
        pressure_weights=q,
        viscosity=1.4,
        backend="loopty-c",
    )
    mp_stn = p2m_stokes_3d(
        starts,
        ends,
        centers3,
        radii,
        pts3,
        dip,
        p_st,
        pressure_weights=q,
        viscosity=1.4,
        backend="numpy",
    )
    _assert_close(mp_stc, mp_stn)
    vc, prc = l2p_stokes_3d(
        starts,
        ends,
        centers3,
        radii,
        pts3,
        loc_st,
        p_st,
        viscosity=1.4,
        backend="loopty-c",
    )
    vn, prn = l2p_stokes_3d(
        starts,
        ends,
        centers3,
        radii,
        pts3,
        loc_st,
        p_st,
        viscosity=1.4,
        backend="numpy",
    )
    _assert_close(vc, vn)
    _assert_close(prc, prn)
    assert float(np.sum(dip * vc) + np.dot(q, prc)) == pytest.approx(
        float(np.sum(mp_stc * loc_st)), rel=1e-13
    )


# ---------------------------------------------------------------------------
# 4. End-to-End FMM Integration (Tree Partition + Recurrence P2M/M2L/L2P)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kernel_type,param",
    [("laplace", 0.0), ("yukawa", 1.5), ("helmholtz", 1.5)],
)
def test_end_to_end_fmm_tree_m2l_accuracy(kernel_type, param):
    """Verify end-to-end FMM far-field accuracy coupling compiled recurrence
    P2M/L2P with Volumential's box-tree partition and List-2 M2L translation.
    """
    rng = np.random.default_rng(77)
    n_pts = 512
    pts = rng.uniform(0.05, 0.95, size=(n_pts, 3))
    charges = rng.standard_normal(n_pts)

    # Build level-2 uniform 3D box partition (4x4x4 = 64 boxes) via unified_boxcode
    _require_native_c()
    part = build_box_partition(pts, level=2)
    h_box = float(part.h)
    half_h = 0.5 * h_box
    r_box = math.sqrt(3.0) * half_h
    n_boxes = part.n_boxes
    box_starts = part.box_offsets[:-1].astype(np.int64)
    box_ends = part.box_offsets[1:].astype(np.int64)
    centers = part.box_centers.astype(np.float64)
    radii = np.full(n_boxes, r_box, dtype=np.float64)
    pts_sorted = part.pts_sorted.astype(np.float64)
    q_sorted = charges[part.order].astype(np.float64)

    # Identify all well-separated List-2 box pairs (max(|dx_i|) >= 2)
    ijk = part.box_ijk.astype(np.int64)
    pairs_by_offset: dict[tuple[int, int, int], list[tuple[int, int]]] = {}
    for tb in range(n_boxes):
        if box_ends[tb] <= box_starts[tb]:
            continue
        for sb in range(n_boxes):
            if box_ends[sb] <= box_starts[sb]:
                continue
            off = tuple(int(v) for v in (ijk[tb] - ijk[sb]))
            if max(abs(off[0]), abs(off[1]), abs(off[2])) >= 2:
                pairs_by_offset.setdefault(off, []).append((sb, tb))

    # Exact direct far-field reference (real part for Helmholtz cos(kr)/(4*pi*r))
    pot_ref = np.zeros(n_pts, dtype=np.float64)
    for pairs in pairs_by_offset.values():
        for sb, tb in pairs:
            s_pts = pts_sorted[box_starts[sb] : box_ends[sb]]
            t_pts = pts_sorted[box_starts[tb] : box_ends[tb]]
            diff = t_pts[:, None, :] - s_pts[None, :, :]
            r_mat = np.sqrt(np.sum(diff * diff, axis=-1))
            k_mat = eval_free_space_kernel(
                r_mat, dim=3, kernel_type=kernel_type, param=param
            )
            pot_ref[box_starts[tb] : box_ends[tb]] += (
                np.real(k_mat) @ q_sorted[box_starts[sb] : box_ends[sb]]
            )

    ref_norm = float(np.linalg.norm(pot_ref))
    assert ref_norm > 0.0

    # Check exponential convergence across orders p = 4, 8, 12
    errs: list[float] = []
    for p in (4, 8, 12):
        # 1. Compiled Loopty-C recurrence P2M
        if kernel_type == "laplace":
            mp = p2m_laplace_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts_sorted,
                q_sorted,
                p,
                backend="loopty-c",
            )
        elif kernel_type == "yukawa":
            mp = p2m_yukawa_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts_sorted,
                q_sorted,
                p,
                param,
                backend="loopty-c",
            )
        else:
            mp = p2m_helmholtz_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts_sorted,
                q_sorted,
                p,
                param,
                backend="loopty-c",
            )

        # 2. Exact proxy-sphere collocation M2L in the L^2(B^3) recurrence basis
        # Use spherical shell at radius r_proxy = r_box (circumscribing sphere)
        n_proxy = max(2 * (p + 1) * (p + 1), 64)
        idx_f = np.arange(n_proxy, dtype=np.float64) + 0.5
        phi_f = math.pi * (1.0 + math.sqrt(5.0)) * idx_f
        cos_t = 1.0 - 2.0 * idx_f / float(n_proxy)
        sin_t = np.sqrt(np.maximum(1.0 - cos_t * cos_t, 0.0))
        proxy_pts = r_box * np.column_stack(
            [sin_t * np.cos(phi_f), sin_t * np.sin(phi_f), cos_t]
        )
        pde_kw = (
            {"k": param}
            if kernel_type == "helmholtz"
            else ({"kappa": param} if kernel_type == "yukawa" else {})
        )
        phi_proxy = eval_pde_recurrence_basis(
            proxy_pts, p, kernel_type, dim=3, radius=r_box, **pde_kw
        )
        phi_pinv = np.linalg.pinv(phi_proxy, rcond=1e-13)

        loc = np.zeros_like(mp)
        for off, pairs in pairs_by_offset.items():
            shift = np.array(off, dtype=np.float64) * h_box
            diff = (proxy_pts + shift[None, :])[:, None, :] - proxy_pts[None, :, :]
            r_mat = np.sqrt(np.sum(diff * diff, axis=-1))
            k_mat = np.real(
                eval_free_space_kernel(
                    r_mat,
                    dim=3,
                    kernel_type=kernel_type,
                    param=param,
                )
            )
            t_m2l = (phi_pinv @ k_mat) @ phi_pinv.T
            sb_idx = np.array([pr[0] for pr in pairs], dtype=np.int64)
            tb_idx = np.array([pr[1] for pr in pairs], dtype=np.int64)
            contrib = mp[sb_idx] @ t_m2l.T
            np.add.at(loc, tb_idx, contrib)

        # 3. Compiled Loopty-C recurrence L2P
        if kernel_type == "laplace":
            pot = l2p_laplace_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts_sorted,
                loc,
                p,
                backend="loopty-c",
            )
        elif kernel_type == "yukawa":
            pot = l2p_yukawa_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts_sorted,
                loc,
                p,
                param,
                backend="loopty-c",
            )
        else:
            pot = l2p_helmholtz_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts_sorted,
                loc,
                p,
                param,
                backend="loopty-c",
            )

        rel_l2 = float(np.linalg.norm(pot - pot_ref) / ref_norm)
        errs.append(rel_l2)

    # Exponential convergence (~50x per +4 orders in 3D List-2) at p=12
    assert errs[1] < errs[0] * 0.05
    assert errs[2] < errs[1] * 0.05
    assert errs[2] < 1e-6


def test_review_edge_cases_scale_roots_orthogonality_and_overflow():
    """Regression suite covering scale invariance, root clustering, multi-Helmholtz
    orthogonality & affine/drift gauges, sparse differentiation, float32 Miller
    overflow rescaling, and relative radius uniformity checks.
    """
    from volumential.fmm.pde_recurrence.compiled_kernels import (
        _laplace_3d_orthonormal_diff_ops,
    )
    from volumential.fmm.pde_recurrence.recurrences import eval_multi_helmholtz

    # 1. Scale-invariant scalar classification (1e14*(Delta+1) and 1e-13*Delta^2)
    res_big = detect_pde_symmetry({(2, 0): 1e14, (0, 2): 1e14, (0, 0): 1e14})
    assert res_big.family == "helmholtz"
    assert res_big.k == pytest.approx(1.0, rel=1e-12)

    res_tiny = detect_pde_symmetry({(4, 0): 1e-13, (2, 2): 2e-13, (0, 4): 1e-13})
    assert res_tiny.family == "polyharmonic"
    assert res_tiny.polyharmonic_order == 2

    # 2. Resolvable nonzero screening root Delta^2 - 2.5e-7*Delta not erased
    res_scr = detect_pde_symmetry(
        {(4, 0): 1.0, (2, 2): 2.0, (0, 4): 1.0, (2, 0): -2.5e-7, (0, 2): -2.5e-7}
    )
    assert res_scr.family == "multi_helmholtz"
    assert isinstance(res_scr.effective_wavenumber, tuple)
    assert len(res_scr.effective_wavenumber) == 2
    assert res_scr.effective_wavenumber[0] == (0.0 + 0.0j, 1)
    assert res_scr.effective_wavenumber[1][0].real == pytest.approx(2.5e-7)

    # 3. Reject unsupported complex roots (Delta^2 + 1) & repeated nonzero roots
    res_cplx = detect_pde_symmetry(
        {(4, 0): 1.0, (2, 2): 2.0, (0, 4): 1.0, (0, 0): 1.0}
    )
    assert not res_cplx.has_recurrence
    assert res_cplx.family == "none"
    assert res_cplx.recommended_basis == "legendre"

    res_rep = detect_pde_symmetry(
        {
            (4, 0): 1.0,
            (2, 2): 2.0,
            (0, 4): 1.0,
            (2, 0): 2.0,
            (0, 2): 2.0,
            (0, 0): 1.0,
        }
    )
    assert not res_rep.has_recurrence
    assert res_rep.family == "none"

    # 4. Canonical isotropic scaling (anisotropy = 4*I)
    res_iso_h = detect_pde_symmetry(
        "helmholtz", dim=2, anisotropy=4.0 * np.eye(2), k=2.0
    )
    assert res_iso_h.family == "helmholtz"
    assert res_iso_h.affine_matrix is None
    assert res_iso_h.k == pytest.approx(1.0, rel=1e-12)

    res_iso_y = detect_pde_symmetry(
        "yukawa", dim=2, anisotropy=4.0 * np.eye(2), kappa=2.0
    )
    assert res_iso_y.family == "yukawa"
    assert res_iso_y.kappa == pytest.approx(1.0, rel=1e-12)

    res_iso_sb = detect_pde_symmetry(
        "screened_biharmonic", dim=2, anisotropy=4.0 * np.eye(2), kappa=2.0
    )
    assert res_iso_sb.family == "multi_helmholtz"
    assert isinstance(res_iso_sb.effective_wavenumber, tuple)
    assert res_iso_sb.effective_wavenumber[1][0].real == pytest.approx(1.0)

    # 5. General multi-Helmholtz L2(B^2) orthonormality across nonzero roots
    roots_2y = ((1.0 + 0.0j, 1), (4.0 + 0.0j, 1))
    from numpy.polynomial.legendre import leggauss

    tr, wr = leggauss(24)
    r_q = 0.5 * (tr + 1.0)
    w_r = 0.5 * wr
    nt = 32
    th = np.linspace(0.0, 2.0 * math.pi, nt, endpoint=False)
    w_th = 2.0 * math.pi / nt
    rr, tt = np.meshgrid(r_q, th, indexing="ij")
    pts_b2 = np.column_stack([(rr * np.cos(tt)).ravel(), (rr * np.sin(tt)).ravel()])
    w_b2 = (w_r[:, None] * r_q[:, None] * np.full((1, nt), w_th)).ravel()
    u_2y, _g_2y = eval_multi_helmholtz(
        pts_b2, 4, roots_2y, dim=2, radius=1.0, return_grad=True
    )
    gram_2y = (u_2y * w_b2[:, None]).T @ u_2y
    assert np.max(np.abs(gram_2y - np.eye(u_2y.shape[1]))) < 1e-11
    # Check gradients match FD
    pts_g = np.array([[0.25, -0.35], [-0.4, 0.2]])
    _, g_an = eval_multi_helmholtz(
        pts_g, 4, roots_2y, dim=2, radius=1.0, return_grad=True
    )
    g_fd = _fd_grad(
        lambda x: eval_multi_helmholtz(x, 4, roots_2y, dim=2, radius=1.0),
        pts_g,
        h=3e-3,
    )
    assert np.max(np.abs(g_an - g_fd)) / np.max(np.abs(g_fd)) < 1e-10

    # 6. Affine map applied to multi-Helmholtz (Delta_A (Delta_A - 4) u = 0)
    a_aniso = np.diag([4.0, 1.0])
    pts_a = np.array([[0.2, 0.3], [-0.25, 0.15]])

    def _eval_sb_a_grad(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out = eval_pde_recurrence_basis(
            x,
            2,
            "screened_biharmonic",
            dim=2,
            anisotropy=a_aniso,
            kappa=2.0,
            return_grad=True,
        )
        assert isinstance(out, tuple)
        return out

    def _lap_a_from_grad(x: np.ndarray) -> np.ndarray:
        dxx = _fd_d1(lambda y: _eval_sb_a_grad(y)[1][..., 0], x, 0, h=1e-2)
        dyy = _fd_d1(lambda y: _eval_sb_a_grad(y)[1][..., 1], x, 1, h=1e-2)
        return 4.0 * dxx + dyy

    def _lap_a_scalar(fn, x: np.ndarray, h: float = 2e-2) -> np.ndarray:
        ex = np.array([h, 0.0])
        ey = np.array([0.0, h])
        u0 = fn(x)
        # 4th-order central 2nd derivative
        dxx = (
            -fn(x + 2.0 * ex)
            + 16.0 * fn(x + ex)
            - 30.0 * u0
            + 16.0 * fn(x - ex)
            - fn(x - 2.0 * ex)
        ) / (12.0 * h * h)
        dyy = (
            -fn(x + 2.0 * ey)
            + 16.0 * fn(x + ey)
            - 30.0 * u0
            + 16.0 * fn(x - ey)
            - fn(x - 2.0 * ey)
        ) / (12.0 * h * h)
        return 4.0 * dxx + dyy

    u_sba, _ = _eval_sb_a_grad(pts_a)
    la_u = _lap_a_from_grad(pts_a)
    la2_u = _lap_a_scalar(_lap_a_from_grad, pts_a, h=5e-3)
    res_sba = la2_u - 4.0 * la_u
    assert np.max(np.abs(res_sba)) / np.max(np.abs(u_sba)) < 1e-8

    # 7. Equilibration happens AFTER drift gauge
    pts_eq = np.array([[0.0, 0.0], [1.0, 0.0]])
    u_eq, g_eq = eval_pde_recurrence_basis(
        pts_eq,
        0,
        {
            (4, 0): 1.0,
            (3, 0): 4.0,
            (2, 2): 2.0,
            (2, 0): 6.0,
            (1, 2): 4.0,
            (1, 0): 4.0,
            (0, 4): 1.0,
            (0, 2): 2.0,
            (0, 0): 1.0,
        },
        return_grad=True,
        equilibrate=True,
    )
    assert np.allclose(np.linalg.norm(u_eq, axis=0), 1.0, rtol=1e-14)
    assert np.all(np.isfinite(g_eq))

    # 8. Sparse O(p^2) 2-term differentiation stencils (no dense O(p^4) storage)
    dx_st, dy_st, dz_st, _, _, _ = _laplace_3d_orthonormal_diff_ops(16)
    for st in (dx_st, dy_st, dz_st):
        assert len(st) == 4
        assert all(arr.shape == (17 * 17,) for arr in st)

    # 9. Float32 Yukawa compiled Miller overflow protection at kappa=150, R=1
    _require_native_c()
    src_ov = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    chg_ov = np.array([1.0], dtype=np.float32)
    ctr_ov = np.zeros((1, 3), dtype=np.float32)
    rad_ov = np.ones(1, dtype=np.float32)
    st_ov = np.array([0], dtype=np.int64)
    en_ov = np.array([1], dtype=np.int64)
    mp_ov_c = p2m_yukawa_3d(
        st_ov, en_ov, ctr_ov, rad_ov, src_ov, chg_ov, 8, 150.0, backend="loopty-c"
    )
    mp_ov_n = p2m_yukawa_3d(
        st_ov, en_ov, ctr_ov, rad_ov, src_ov, chg_ov, 8, 150.0, backend="numpy"
    )
    assert np.all(np.isfinite(mp_ov_c))
    assert np.max(np.abs(mp_ov_c - mp_ov_n)) / np.max(np.abs(mp_ov_n)) < 1e-4

    # 10. Scale-relative radius uniformity check on tiny radii [1e-14, 9e-13]
    src_tr = np.zeros((2, 3), dtype=np.float64)
    chg_tr = np.ones(2, dtype=np.float64)
    ctr_tr = np.zeros((2, 3), dtype=np.float64)
    rad_tr = np.array([1e-14, 9e-13], dtype=np.float64)
    st_tr = np.array([0, 1], dtype=np.int64)
    en_tr = np.array([1, 2], dtype=np.int64)
    mp_tr_c = p2m_yukawa_3d(
        st_tr, en_tr, ctr_tr, rad_tr, src_tr, chg_tr, 4, 1e12, backend="loopty-c"
    )
    mp_tr_n = p2m_yukawa_3d(
        st_tr, en_tr, ctr_tr, rad_tr, src_tr, chg_tr, 4, 1e12, backend="numpy"
    )
    assert np.allclose(mp_tr_c, mp_tr_n, rtol=1e-12, atol=1e-14)
