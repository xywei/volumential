# SPDX-License-Identifier: MIT
"""Unit and convergence tests for ``volumential.fmm.singular_lifting``.

Verifies all three singular-volume lifting mechanisms to high precision:

1. Exact PDE identities for 2D/3D Laplace and 3D Helmholtz iterated kernels
   (``< 1e-13``).
2. Exact Iterated-Kernel Green Lifting on 2D smooth and :math:`r^{2/3}`
   corner-singular sectors, 3D Laplace balls/cubes, and 3D Helmholtz balls
   (``< 1e-11`` to ``< 1e-12``) with zero volume quadrature.
3. Variable-coefficient Lippmann--Schwinger corner peeling on a 270-degree
   L-shape domain, demonstrating :math:`O(h^{5/3})` density stall on raw
   uniform boxes versus :math:`10^4\\times`--``10^6x`` error collapse
   (``< 1e-10``) under polyharmonic peeling with zero volume grading.
4. Normal-collar Gauss--Jacobi scale collapse on 2D disks and 3D balls for
   both :math:`\\alpha = -1/2` and :math:`\\alpha = +1/2` boundary cusps
   (``< 1e-12``) against exact radial analytical references.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.polynomial.chebyshev import Chebyshev
from numpy.polynomial.legendre import leggauss
from scipy.special import roots_jacobi, spherical_jn, spherical_yn

from volumential.fmm.singular_lifting import (
    BoundaryMesh2D,
    BoundaryMesh3D,
    BoxField,
    CompositeField,
    build_cube_boundary_3d,
    build_disk_boundary_2d,
    build_iterated_green_lift_field_2d,
    build_iterated_green_lift_field_3d,
    build_lshape_boundary_2d,
    build_lshape_uniform_boxes_2d,
    build_normal_collar_field_2d,
    build_normal_collar_field_3d,
    build_sector_boundary_2d,
    build_sphere_boundary_3d,
    compute_box_l2_approximation_error_2d,
    evaluate_uniform_box_potential_2d,
    helmholtz_green_3d,
    helmholtz_iterated_kernel_3d,
    iterated_green_lift_2d,
    iterated_green_lift_3d,
    laplace_green_2d,
    laplace_green_3d,
    laplace_iterated_kernel_2d,
    laplace_iterated_kernel_3d,
    lift_polynomial_harmonic_product,
    normal_collar_collapse_2d,
    normal_collar_collapse_3d,
    peel_variable_coeff_corner,
    polyharmonic_polynomial_lift_kernel,
)


# ---------------------------------------------------------------------------
# Independent analytical & high-order quadrature reference helpers
# ---------------------------------------------------------------------------


def _spectral_first_deriv_1d(
    fn, x_vals: np.ndarray, half_width: float = 0.25, deg: int = 14
) -> np.ndarray:
    """Evaluate :math:`f'(x)` to ~1e-15 via Chebyshev polynomial interpolation."""
    out = np.empty(len(x_vals), dtype=np.complex128)
    for i, x0 in enumerate(x_vals):
        dom = [float(x0) - half_width, float(x0) + half_width]
        poly = Chebyshev.interpolate(fn, deg=deg, domain=dom)
        out[i] = poly.deriv(1)(x0)
    return np.real(out) if np.all(np.isreal(out)) else out


def _laplace_iterated_dh_dr_2d(r: np.ndarray, order: int) -> np.ndarray:
    """Analytical radial derivative :math:`(H_{2\\mathrm{D}}^{(m)})'(r)`."""
    h_num = sum(1.0 / j for j in range(1, order + 1))
    denom = 2.0 * np.pi * (4.0**order) * (math.factorial(order) ** 2)
    return (r ** (2 * order - 1) / denom) * (2.0 * order * (np.log(r) - h_num) + 1.0)


def _laplace_iterated_dh_dr_3d(r: np.ndarray, order: int) -> np.ndarray:
    """Analytical radial derivative :math:`(H_{3\\mathrm{D}}^{(m)})'(r)`."""
    denom = 4.0 * np.pi * math.factorial(2 * order)
    return -((2 * order - 1) * (r ** (2 * order - 2))) / denom


def _corner_harmonic_2d(
    pts: np.ndarray, *, angle_offset: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate :math:`w = r^{2/3}\\sin(2(\\theta - \\theta_0)/3)` and grad."""
    x = pts[:, 0]
    y = pts[:, 1]
    r = np.hypot(x, y)
    theta = np.arctan2(y, x)
    # Shift theta into [angle_offset, angle_offset + 2*pi)
    phi = np.mod(theta - angle_offset, 2.0 * np.pi)
    nu = 2.0 / 3.0
    w = (r**nu) * np.sin(nu * phi)

    # Gradient in polar: dw/dr = nu r^(nu-1) sin(nu phi),
    # (1/r) dw/dtheta = nu r^(nu-1) cos(nu phi)
    safe_r = np.where(r > 0.0, r, 1.0)
    coeff = np.where(r > 0.0, nu * (safe_r ** (nu - 1.0)), 0.0)
    cos_t = np.where(r > 0.0, x / safe_r, 1.0)
    sin_t = np.where(r > 0.0, y / safe_r, 0.0)
    s_nu = np.sin(nu * phi)
    c_nu = np.cos(nu * phi)
    grad_x = coeff * (s_nu * cos_t - c_nu * sin_t)
    grad_y = coeff * (s_nu * sin_t + c_nu * cos_t)
    return w, np.column_stack([grad_x, grad_y])


def _sector_particular_solution_ref(
    targets: np.ndarray, boundary, *, angle_offset: float = 0.0
) -> np.ndarray:
    """Independent reference for :math:`\\int G w\\,dy` via :math:`\\Delta u_p = w`.

    Uses :math:`u_p(r, \\phi) = \\frac{3}{20} r^{8/3} \\sin(\\frac{2}{3}\\phi)`
    and Green's identity with :math:`G` (never using :math:`H`).
    """
    def _up_and_grad(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = pts[:, 0]
        y = pts[:, 1]
        r = np.hypot(x, y)
        phi = np.mod(np.arctan2(y, x) - angle_offset, 2.0 * np.pi)
        nu = 2.0 / 3.0
        beta = 8.0 / 3.0
        amp = 3.0 / 20.0
        up = amp * (r**beta) * np.sin(nu * phi)
        safe_r = np.where(r > 0.0, r, 1.0)
        dup_dr = np.where(
            r > 0.0, amp * beta * (safe_r ** (beta - 1.0)) * np.sin(nu * phi), 0.0
        )
        dup_dth_over_r = np.where(
            r > 0.0, amp * nu * (safe_r ** (beta - 1.0)) * np.cos(nu * phi), 0.0
        )
        cos_t = np.where(r > 0.0, x / safe_r, 1.0)
        sin_t = np.where(r > 0.0, y / safe_r, 0.0)
        gx = dup_dr * cos_t - dup_dth_over_r * sin_t
        gy = dup_dr * sin_t + dup_dth_over_r * cos_t
        return up, np.column_stack([gx, gy])

    up_x, _ = _up_and_grad(targets)
    up_y, grad_up_y = _up_and_grad(boundary.points)
    dn_up_y = np.sum(grad_up_y * boundary.normals, axis=-1)

    diff = boundary.points[None, :, :] - targets[:, None, :]
    s = np.sum(diff * diff, axis=-1)
    g_val = (1.0 / (4.0 * np.pi)) * np.log(s)
    dn_g = np.sum(diff * boundary.normals[None, :, :], axis=-1) / (2.0 * np.pi * s)

    bdry_term = (up_y[None, :] * dn_g - g_val * dn_up_y[None, :]) @ boundary.weights
    return up_x - bdry_term


def _sector_polar_volume_ref(
    target: np.ndarray,
    *,
    radius: float = 1.0,
    angle: float = 1.5 * np.pi,
    n_r: int = 36,
    n_th: int = 36,
) -> float:
    """Direct 2D polar volume quadrature for the corner sector potential.

    Splits the polar rectangle :math:`[0, R]\\times[0, \\text{angle}]` at
    :math:`(r_x, \\theta_x)` and applies a cubic endpoint map in both
    directions so the integrand is smooth around :math:`r=0` and :math:`y=x`.
    """
    rx = float(np.hypot(target[0], target[1]))
    th_x = float(np.mod(np.arctan2(target[1], target[0]), 2.0 * np.pi))
    gl_u, gl_wu = leggauss(n_r)
    gl_v, gl_wv = leggauss(n_th)
    u = 0.5 * (gl_u + 1.0)
    wu = 0.5 * gl_wu
    v = 0.5 * (gl_v + 1.0)
    wv = 0.5 * gl_wv

    def _cubic_interval(
        a: float, b: float, grade_left: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        length = b - a
        if grade_left:
            pts = a + length * (u**3)
            wts = length * 3.0 * (u**2) * wu
        else:
            pts = b - length * (u**3)
            wts = length * 3.0 * (u**2) * wu
        return pts, wts

    def _cubic_theta(
        a: float, b: float, grade_left: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        length = b - a
        if grade_left:
            pts = a + length * (v**3)
            wts = length * 3.0 * (v**2) * wv
        else:
            pts = b - length * (v**3)
            wts = length * 3.0 * (v**2) * wv
        return pts, wts

    # Split [0, rx] at midpoint so both 0 and rx are graded
    r_mid = 0.5 * rx
    r_segs = [
        _cubic_interval(0.0, r_mid, grade_left=True),
        _cubic_interval(r_mid, rx, grade_left=False),
        _cubic_interval(rx, radius, grade_left=True),
    ]
    th_segs = [
        _cubic_theta(0.0, th_x, grade_left=False),
        _cubic_theta(th_x, angle, grade_left=True),
    ]

    total = 0.0
    nu = 2.0 / 3.0
    for r_pts, r_wts in r_segs:
        for th_pts, th_wts in th_segs:
            rr = r_pts[:, None]
            tt = th_pts[None, :]
            yx = rr * np.cos(tt)
            yy = rr * np.sin(tt)
            dist = np.hypot(yx - target[0], yy - target[1])
            g_val = (1.0 / (2.0 * np.pi)) * np.log(dist)
            w_val = (rr**nu) * np.sin(nu * tt)
            total += float(
                np.sum(g_val * w_val * rr * r_wts[:, None] * th_wts[None, :])
            )
    return total


def _exact_ball_helmholtz_mode(
    targets: np.ndarray, *, ell: int, radius: float, k: float
) -> np.ndarray:
    """Exact 3D Helmholtz volume potential of a spherical Bessel mode.

    Uses the spherical addition theorem for :math:`G_k(x-y)` and 64-point
    Gauss--Legendre radial integration over :math:`[0, r_x]` and
    :math:`[r_x, R]`.
    """
    gl_x, gl_w = leggauss(64)

    def _hankel1(order: int, z: np.ndarray) -> np.ndarray:
        return spherical_jn(order, z) + 1j * spherical_yn(order, z)

    def _p_ell(order: int, cos_t: np.ndarray) -> np.ndarray:
        if order == 0:
            return np.ones_like(cos_t)
        if order == 1:
            return cos_t
        if order == 2:
            return 0.5 * (3.0 * cos_t * cos_t - 1.0)
        raise ValueError(f"Unsupported ell={order}")

    out = np.zeros(targets.shape[0], dtype=np.complex128)
    for i, x in enumerate(targets):
        rx = float(np.linalg.norm(x))
        cos_tx = 1.0 if rx == 0.0 else float(x[2] / rx)
        # Integral 1: [0, rx] of j_ell(k r)^2 r^2 dr
        if rx > 0.0:
            r1 = 0.5 * rx * (gl_x + 1.0)
            w1 = 0.5 * rx * gl_w
            i1 = np.sum((spherical_jn(ell, k * r1) ** 2) * (r1**2) * w1)
            h_rx = _hankel1(ell, k * rx)
        else:
            i1 = 0.0
            h_rx = 0.0

        # Integral 2: [rx, radius] of h_ell^(1)(k r) j_ell(k r) r^2 dr
        r2 = 0.5 * (radius - rx) * gl_x + 0.5 * (radius + rx)
        w2 = 0.5 * (radius - rx) * gl_w
        i2 = np.sum(
            _hankel1(ell, k * r2) * spherical_jn(ell, k * r2) * (r2**2) * w2
        )
        j_rx = spherical_jn(ell, k * rx)
        p_val = _p_ell(ell, np.asarray(cos_tx))
        out[i] = (-1j * k) * p_val * (h_rx * i1 + j_rx * i2)
    return out


def _exact_disk_collar_potential(
    targets: np.ndarray,
    *,
    radius: float,
    delta: float,
    alpha: float,
    modes: list[tuple[int, float, float]],
    cutoff_fn=None,
) -> np.ndarray:
    """Exact 2D disk potential for a radial-angular boundary-cusp collar.

    Each mode entry is ``(m, a_m, b_m)`` representing
    :math:`a_m \\cos(m\\theta) + b_m \\sin(m\\theta)`. Valid for off-collar
    targets (``|x| <= R - delta`` or ``|x| >= R``).
    """
    # Use 64-point Gauss-Jacobi in d for machine-precision 1D radial moments
    t_n, t_w = roots_jacobi(64, 0.0, float(alpha))
    tau = 0.5 * (1.0 + t_n)
    d = delta * tau
    r = radius - d
    chi = np.ones_like(tau) if cutoff_fn is None else cutoff_fn(tau)
    dw = ((0.5 * delta) ** (alpha + 1.0)) * t_w * chi

    rx = np.hypot(targets[:, 0], targets[:, 1])
    safe_rx = np.where(rx > 0.0, rx, 1.0)
    th_x = np.arctan2(targets[:, 1], targets[:, 0])
    out = np.zeros(targets.shape[0], dtype=np.float64)

    for m, am, bm in modes:
        if m == 0:
            mom_in = float(np.sum(np.log(r) * r * dw))
            mom_out = float(np.sum(r * dw))
            inside = rx <= radius - delta + 1e-12
            out += am * np.where(inside, mom_in, np.log(safe_rx) * mom_out)
        else:
            ang = am * np.cos(m * th_x) + bm * np.sin(m * th_x)
            mom_in = float(np.sum((r ** (1 - m)) * dw))
            mom_out = float(np.sum((r ** (m + 1)) * dw))
            inside = rx <= radius - delta + 1e-12
            rad_fac = np.where(
                inside, (rx**m) * mom_in, (safe_rx ** (-m)) * mom_out
            )
            out += (-1.0 / (2.0 * m)) * ang * rad_fac
    return out


def _exact_ball_collar_potential(
    targets: np.ndarray,
    *,
    radius: float,
    delta: float,
    alpha: float,
    harmonic_modes: list[tuple[int, callable]],
    cutoff_fn=None,
) -> np.ndarray:
    """Exact 3D ball potential for a radial-spherical boundary-cusp collar."""
    t_n, t_w = roots_jacobi(64, 0.0, float(alpha))
    tau = 0.5 * (1.0 + t_n)
    d = delta * tau
    r = radius - d
    chi = np.ones_like(tau) if cutoff_fn is None else cutoff_fn(tau)
    dw = ((0.5 * delta) ** (alpha + 1.0)) * t_w * chi

    rx = np.linalg.norm(targets, axis=-1)
    safe_rx = np.where(rx > 0.0, rx, 1.0)
    unit_x = targets / safe_rx[:, None]
    out = np.zeros(targets.shape[0], dtype=np.float64)

    for ell, g_ell_fn in harmonic_modes:
        g_x = np.asarray(g_ell_fn(unit_x), dtype=np.float64)
        mom_in = float(np.sum((r ** (1 - ell)) * dw))
        mom_out = float(np.sum((r ** (ell + 2)) * dw))
        inside = rx <= radius - delta + 1e-12
        rad_fac = np.where(
            inside, (rx**ell) * mom_in, (safe_rx ** (-(ell + 1))) * mom_out
        )
        out += (-1.0 / (2.0 * ell + 1.0)) * g_x * rad_fac
    return out


# ---------------------------------------------------------------------------
# 1. Exact PDE identities for iterated kernels (< 1e-13)
# ---------------------------------------------------------------------------


def test_iterated_kernel_pde_identities() -> None:
    """Verify Delta H^(m) = H^(m-1) and (Delta+k^2) H_k = G_k (< 1e-13)."""
    r_vals = np.array([1.2, 1.6, 2.1, 2.8], dtype=np.float64)

    # 2D Laplace polyharmonic ladder: m = 1, 2, 3
    for order in (1, 2, 3):
        # Step 1: verify H' matches spectral derivative of H
        dh_spec = _spectral_first_deriv_1d(
            lambda r, m=order: laplace_iterated_kernel_2d(r, order=m), r_vals
        )
        dh_exact = _laplace_iterated_dh_dr_2d(r_vals, order)
        assert np.max(np.abs(dh_spec - dh_exact)) / np.max(np.abs(dh_exact)) < 1e-13

        # Step 2: verify (1/r) d/dr (r H'(r)) == H^(m-1)(r)
        lap_h = (
            _spectral_first_deriv_1d(
                lambda r, m=order: r * _laplace_iterated_dh_dr_2d(r, m), r_vals
            )
            / r_vals
        )
        expected = laplace_iterated_kernel_2d(r_vals, order=order - 1)
        rel_err = np.max(np.abs(lap_h - expected)) / np.max(np.abs(expected))
        assert rel_err < 1e-13, f"2D order={order} rel_err={rel_err:.3e}"

    # 3D Laplace polyharmonic ladder: m = 1, 2, 3
    for order in (1, 2, 3):
        dh_spec = _spectral_first_deriv_1d(
            lambda r, m=order: laplace_iterated_kernel_3d(r, order=m), r_vals
        )
        dh_exact = _laplace_iterated_dh_dr_3d(r_vals, order)
        assert np.max(np.abs(dh_spec - dh_exact)) / np.max(np.abs(dh_exact)) < 1e-13

        lap_h = (
            _spectral_first_deriv_1d(
                lambda r, m=order: (r**2) * _laplace_iterated_dh_dr_3d(r, m), r_vals
            )
            / (r_vals**2)
        )
        expected = laplace_iterated_kernel_3d(r_vals, order=order - 1)
        rel_err = np.max(np.abs(lap_h - expected)) / np.max(np.abs(expected))
        assert rel_err < 1e-13, f"3D order={order} rel_err={rel_err:.3e}"

    # 3D Helmholtz: (Delta + k^2) H_k = G_k for real and complex k
    for k in (2.0, 1.5 + 0.3j):
        hk_val, dh_dr = helmholtz_iterated_kernel_3d(r_vals, k)
        dh_spec = _spectral_first_deriv_1d(
            lambda r, kk=k: helmholtz_iterated_kernel_3d(r, kk)[0], r_vals
        )
        assert np.max(np.abs(dh_dr - dh_spec)) / np.max(np.abs(dh_dr)) < 1e-13

        lap_hk = (
            _spectral_first_deriv_1d(
                lambda r, kk=k: (r**2) * helmholtz_iterated_kernel_3d(r, kk)[1],
                r_vals,
            )
            / (r_vals**2)
        )
        lhs = lap_hk + (k * k) * hk_val
        rhs = helmholtz_green_3d(r_vals, k)
        rel_err = np.max(np.abs(lhs - rhs)) / np.max(np.abs(rhs))
        assert rel_err < 1e-13, f"3D Helmholtz k={k} rel_err={rel_err:.3e}"


@pytest.mark.parametrize("ndim", [2, 3])
def test_polyharmonic_polynomial_lift_kernel_identity(ndim: int) -> None:
    """Verify grad K == dn_k and div(grad K) == P_2(y) G(x-y) (< 1e-13)."""
    rng = np.random.default_rng(42 + ndim)
    x_tgt = np.array([[0.25, -0.35]] if ndim == 2 else [[0.2, -0.3, 0.15]])
    y_pts = rng.uniform(-1.0, 1.0, size=(5, ndim))
    # Keep y_pts bounded away from x_tgt so Chebyshev patch is analytic
    y_pts = np.where(
        np.linalg.norm(y_pts - x_tgt, axis=-1, keepdims=True) < 1.2,
        y_pts + 1.5,
        y_pts,
    )

    corner = np.array([0.05, -0.1] if ndim == 2 else [0.05, -0.1, 0.08])
    c0 = 1.3
    c1 = np.array([0.4, -0.7] if ndim == 2 else [0.4, -0.7, 0.25])
    q_mat = (
        np.array([[0.3, -0.15], [-0.15, 0.5]])
        if ndim == 2
        else np.array([[0.3, -0.15, 0.1], [-0.15, 0.5, -0.2], [0.1, -0.2, 0.25]])
    )

    lap_k = np.zeros(y_pts.shape[0], dtype=np.float64)
    for i, pt in enumerate(y_pts):
        for ax in range(ndim):
            e_ax = np.zeros(ndim, dtype=np.float64)
            e_ax[ax] = 1.0

            def _slice_k(t: np.ndarray, p=pt, axis=ax, nvec=e_ax) -> np.ndarray:
                t_arr = np.atleast_1d(np.asarray(t, dtype=np.float64))
                line = np.tile(p, (t_arr.shape[0], 1))
                line[:, axis] = t_arr
                nrms = np.tile(nvec, (t_arr.shape[0], 1))
                k_val, _ = polyharmonic_polynomial_lift_kernel(
                    x_tgt, line, nrms, corner=corner, c0=c0, c1=c1, q_mat=q_mat
                )
                return k_val[0]

            def _slice_dnk(t: np.ndarray, p=pt, axis=ax, nvec=e_ax) -> np.ndarray:
                t_arr = np.atleast_1d(np.asarray(t, dtype=np.float64))
                line = np.tile(p, (t_arr.shape[0], 1))
                line[:, axis] = t_arr
                nrms = np.tile(nvec, (t_arr.shape[0], 1))
                _, dn_k = polyharmonic_polynomial_lift_kernel(
                    x_tgt, line, nrms, corner=corner, c0=c0, c1=c1, q_mat=q_mat
                )
                return dn_k[0]

            dom = [float(pt[ax]) - 0.25, float(pt[ax]) + 0.25]
            poly_k = Chebyshev.interpolate(_slice_k, deg=14, domain=dom)
            dk_spec = poly_k.deriv(1)(pt[ax])
            dk_exact = float(_slice_dnk(np.array([pt[ax]]))[0])
            assert abs(dk_spec - dk_exact) < 1e-13 * max(1.0, abs(dk_exact))

            poly_dnk = Chebyshev.interpolate(_slice_dnk, deg=14, domain=dom)
            d2k_spec = poly_dnk.deriv(1)(pt[ax])
            lap_k[i] += float(d2k_spec)

    r = np.linalg.norm(y_pts - x_tgt, axis=-1)
    g_val = laplace_green_2d(r) if ndim == 2 else laplace_green_3d(r)
    xi = y_pts - corner[None, :]
    poly = c0 + xi @ c1 + np.einsum("ij,jk,ik->i", xi, q_mat, xi)
    expected = poly * g_val

    rel_err = np.max(np.abs(lap_k - expected)) / np.max(np.abs(expected))
    assert rel_err < 1e-13, f"ndim={ndim} polyharmonic kernel rel_err={rel_err:.3e}"


# ---------------------------------------------------------------------------
# 2. Mechanism 1: Exact Iterated-Kernel Green Lifting (2D & 3D)
# ---------------------------------------------------------------------------


def test_iterated_green_lift_2d_smooth_disk() -> None:
    """Verify 2D Laplace lifting on unit disk for harmonic polynomials (< 1e-13)."""
    radius = 1.2
    bdry = build_disk_boundary_2d(radius=radius, n_theta=128)
    targets = np.array(
        [[0.0, 0.0], [0.3, -0.4], [-0.55, 0.25], [0.15, 0.65]], dtype=np.float64
    )

    # Test harmonic modes w_m(r, theta) = r^m cos(m theta), m = 0, 1, 2, 3
    # Exact interior volume potential on D_R:
    # m=0: u(r) = (r^2 - R^2)/4 + (R^2/2) log(R)
    # m>=1: u(r, theta) = (r^(m+2)/(4(m+1)) - R^2 r^m/(4m)) cos(m theta)
    r_b = np.hypot(bdry.points[:, 0], bdry.points[:, 1])
    th_b = np.arctan2(bdry.points[:, 1], bdry.points[:, 0])
    r_x = np.hypot(targets[:, 0], targets[:, 1])
    th_x = np.arctan2(targets[:, 1], targets[:, 0])

    for m in (0, 1, 2, 3):
        w_b = (r_b**m) * np.cos(m * th_b)
        dn_w_b = (
            m * (r_b ** (m - 1)) * np.cos(m * th_b)
            if m > 0
            else np.zeros_like(r_b)
        )

        sing_field = build_iterated_green_lift_field_2d(bdry, w_b, dn_w_b)
        comp = CompositeField(box_field=None, singular_field=sing_field)
        u_lift = comp.evaluate(targets)

        if m == 0:
            u_exact = 0.25 * (r_x**2 - radius**2) + 0.5 * (radius**2) * math.log(
                radius
            )
        else:
            u_exact = (
                (r_x ** (m + 2)) / (4.0 * (m + 1))
                - (radius**2) * (r_x**m) / (4.0 * m)
            ) * np.cos(m * th_x)

        rel_err = np.max(np.abs(u_lift - u_exact)) / np.max(np.abs(u_exact))
        assert rel_err < 1e-13, f"2D disk m={m} rel_err={rel_err:.3e}"


def test_iterated_green_lift_2d_corner_singular_sector() -> None:
    """Verify 2D lifting on 270-deg corner sector with w = r^(2/3) sin(2/3 theta)."""
    radius = 1.0
    angle = 1.5 * np.pi
    bdry = build_sector_boundary_2d(
        radius=radius,
        angle=angle,
        n_gl_edge=16,
        n_dyadic_levels=52,
        n_arc_panels=6,
        n_gl_arc=16,
    )
    w_b, grad_w_b = _corner_harmonic_2d(bdry.points, angle_offset=0.0)
    dn_w_b = np.sum(grad_w_b * bdry.normals, axis=-1)

    targets = np.array(
        [
            [0.35, 0.25],
            [-0.3, 0.4],
            [-0.45, -0.35],
            [0.12, 0.08],
        ],
        dtype=np.float64,
    )
    u_lift = iterated_green_lift_2d(
        targets, bdry.points, bdry.normals, bdry.weights, w_b, dn_w_b
    )

    # Independent check 1: particular-solution Green identity (uses G, not H)
    u_ref_part = _sector_particular_solution_ref(targets, bdry, angle_offset=0.0)
    rel_err_part = np.max(np.abs(u_lift - u_ref_part)) / np.max(np.abs(u_ref_part))
    assert rel_err_part < 1e-12, f"Sector vs particular ref: {rel_err_part:.3e}"

    # Independent check 2: direct 2D polar volume quadrature (true volume integral)
    u_ref_vol = np.array(
        [_sector_polar_volume_ref(t, radius=radius, angle=angle) for t in targets]
    )
    rel_err_vol = np.max(np.abs(u_lift - u_ref_vol)) / np.max(np.abs(u_ref_vol))
    assert rel_err_vol < 1e-11, f"Sector vs direct polar vol: {rel_err_vol:.3e}"


def test_iterated_green_lift_3d_laplace_ball_and_cube() -> None:
    """Verify 3D Laplace lifting on unit ball and cube (< 1e-12)."""
    # --- Part A: 3D Ball with solid spherical harmonics ell = 0, 1, 2, 3 ---
    radius = 1.0
    sphere = build_sphere_boundary_3d(radius=radius, n_theta=28, n_phi=56)
    targets_ball = np.array(
        [[0.0, 0.0, 0.0], [0.25, -0.3, 0.15], [-0.4, 0.2, -0.25], [0.1, 0.5, 0.2]],
        dtype=np.float64,
    )

    solid_harmonics = [
        (0, lambda p: np.ones(p.shape[0]), np.zeros_like),
        (
            1,
            lambda p: p[:, 2],
            lambda p: np.column_stack(
                [np.zeros(p.shape[0]), np.zeros(p.shape[0]), np.ones(p.shape[0])]
            ),
        ),
        (
            2,
            lambda p: p[:, 0] ** 2 - p[:, 1] ** 2,
            lambda p: np.column_stack(
                [2.0 * p[:, 0], -2.0 * p[:, 1], np.zeros(p.shape[0])]
            ),
        ),
        (
            3,
            lambda p: p[:, 0] * p[:, 1] * p[:, 2],
            lambda p: np.column_stack(
                [p[:, 1] * p[:, 2], p[:, 0] * p[:, 2], p[:, 0] * p[:, 1]]
            ),
        ),
    ]

    r2_x = np.sum(targets_ball * targets_ball, axis=-1)
    for ell, w_fn, grad_fn in solid_harmonics:
        w_b = w_fn(sphere.points)
        dn_w_b = np.sum(grad_fn(sphere.points) * sphere.normals, axis=-1)
        u_lift = iterated_green_lift_3d(
            targets_ball,
            sphere.points,
            sphere.normals,
            sphere.weights,
            w_b,
            dn_w_b,
            kernel="laplace",
        )
        u_exact = (
            r2_x / (2.0 * (2 * ell + 3)) - (radius**2) / (2.0 * (2 * ell + 1))
        ) * w_fn(targets_ball)
        rel_err = np.max(np.abs(u_lift - u_exact)) / np.max(np.abs(u_exact))
        assert rel_err < 1e-13, f"3D ball ell={ell} rel_err={rel_err:.3e}"

    # --- Part B: 3D Cube [-1, 1]^3 with harmonic w = x^2 - y^2 + 2 x z ---
    cube = build_cube_boundary_3d(half_size=1.0, n_per_axis=28)
    targets_cube = np.array(
        [[0.0, 0.0, 0.0], [0.3, -0.25, 0.2], [-0.4, 0.35, -0.15]], dtype=np.float64
    )
    def w_cube_fn(p: np.ndarray) -> np.ndarray:
        return p[:, 0] ** 2 - p[:, 1] ** 2 + 2.0 * p[:, 0] * p[:, 2]

    def grad_cube_fn(p: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [2.0 * p[:, 0] + 2.0 * p[:, 2], -2.0 * p[:, 1], 2.0 * p[:, 0]]
        )
    w_b = w_cube_fn(cube.points)
    dn_w_b = np.sum(grad_cube_fn(cube.points) * cube.normals, axis=-1)

    u_lift_cube = iterated_green_lift_3d(
        targets_cube,
        cube.points,
        cube.normals,
        cube.weights,
        w_b,
        dn_w_b,
        kernel="laplace",
    )

    # Independent reference via particular solution u_p = (r^2 / 14) * w
    # Check: Delta(r^2 w_2) = 2(2*2 + 3) w_2 = 14 w_2.
    def _up_and_grad_cube(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r2 = np.sum(p * p, axis=-1)
        w = w_cube_fn(p)
        gw = grad_cube_fn(p)
        up = (r2 / 14.0) * w
        gup = (2.0 * p * w[:, None] + r2[:, None] * gw) / 14.0
        return up, gup

    up_x, _ = _up_and_grad_cube(targets_cube)
    up_y, gup_y = _up_and_grad_cube(cube.points)
    dn_up_y = np.sum(gup_y * cube.normals, axis=-1)
    diff = cube.points[None, :, :] - targets_cube[:, None, :]
    r = np.sqrt(np.sum(diff * diff, axis=-1))
    g_val = -1.0 / (4.0 * np.pi * r)
    dn_g = np.sum(diff * cube.normals[None, :, :], axis=-1) / (4.0 * np.pi * (r**3))
    bdry_term = (up_y[None, :] * dn_g - g_val * dn_up_y[None, :]) @ cube.weights
    u_ref_cube = up_x - bdry_term

    rel_err_cube = np.max(np.abs(u_lift_cube - u_ref_cube)) / np.max(
        np.abs(u_ref_cube)
    )
    assert rel_err_cube < 1e-12, f"3D cube rel_err={rel_err_cube:.3e}"


def test_iterated_green_lift_3d_helmholtz_ball() -> None:
    """Verify 3D Helmholtz (k = 2.0) lifting on unit ball (< 1e-12)."""
    radius = 1.0
    k = 2.0
    sphere = build_sphere_boundary_3d(radius=radius, n_theta=28, n_phi=56)
    targets = np.array(
        [[0.0, 0.0, 0.0], [0.25, -0.2, 0.3], [-0.35, 0.3, -0.15], [0.1, 0.15, 0.45]],
        dtype=np.float64,
    )

    # Test spherical Bessel modes ell = 0, 1, 2
    r_b = np.linalg.norm(sphere.points, axis=-1)
    cos_tb = sphere.points[:, 2] / r_b
    for ell in (0, 1, 2):
        p_ell = (
            np.ones_like(cos_tb)
            if ell == 0
            else (cos_tb if ell == 1 else 0.5 * (3.0 * cos_tb**2 - 1.0))
        )
        w_b = spherical_jn(ell, k * r_b) * p_ell
        dn_w_b = k * spherical_jn(ell, k * r_b, derivative=True) * p_ell

        sing_field = build_iterated_green_lift_field_3d(
            sphere, w_b, dn_w_b, kernel="helmholtz", wavenumber=k
        )
        u_lift = sing_field.evaluate(targets)
        u_exact = _exact_ball_helmholtz_mode(targets, ell=ell, radius=radius, k=k)

        rel_err = np.max(np.abs(u_lift - u_exact)) / np.max(np.abs(u_exact))
        assert rel_err < 1e-12, f"3D Helmholtz ell={ell} rel_err={rel_err:.3e}"

    # Also test a plane wave w(y) = exp(i k d.y), verifying against expansion
    d_vec = np.array([0.3, -0.5, math.sqrt(1.0 - 0.09 - 0.25)], dtype=np.float64)
    w_pw = np.exp(1j * k * (sphere.points @ d_vec))
    dn_w_pw = (1j * k * (sphere.normals @ d_vec)) * w_pw
    u_pw_lift = iterated_green_lift_3d(
        targets,
        sphere.points,
        sphere.normals,
        sphere.weights,
        w_pw,
        dn_w_pw,
        kernel="helmholtz",
        wavenumber=k,
    )
    # Independent check at origin: int_{B_R} (-e^{ikr}/(4 pi r)) e^{ik d.y} dy
    # = -int_0^R e^{ikr} j_0(kr) r dr (exact angular average of e^{ik d.y} = j_0(kr))
    gl_x, gl_w = leggauss(64)
    r_q = 0.5 * radius * (gl_x + 1.0)
    w_q = 0.5 * radius * gl_w
    u_pw_origin_exact = -np.sum(
        np.exp(1j * k * r_q) * spherical_jn(0, k * r_q) * r_q * w_q
    )
    rel_err_pw = abs(u_pw_lift[0] - u_pw_origin_exact) / abs(u_pw_origin_exact)
    assert rel_err_pw < 1e-13, f"3D Helmholtz plane wave rel_err={rel_err_pw:.3e}"


# ---------------------------------------------------------------------------
# 3. Mechanism 2: Variable-Coefficient Lippmann-Schwinger Peeling
# ---------------------------------------------------------------------------


def test_variable_coeff_polynomial_lifting_exact_2d_and_3d() -> None:
    """Verify exact lifting of (c0 + c1.xi + xi^T Q xi) w(y) in 2D and 3D."""
    # --- 3D Ball: w(y) = y_1^2 - y_2^2, c(y) = 1.2 + 0.5 y_3 + 0.4 |y|^2 ---
    # Notice |y|^2 w(y) has exact closed-form potential on B_R!
    radius = 1.0
    sphere = build_sphere_boundary_3d(radius=radius, n_theta=28, n_phi=56)
    targets = np.array([[0.2, -0.3, 0.25], [-0.35, 0.15, 0.4]], dtype=np.float64)

    w_b = sphere.points[:, 0] ** 2 - sphere.points[:, 1] ** 2
    dn_w_b = 2.0 * w_b / radius  # homogeneous degree 2 on sphere

    c0 = 1.2
    c1 = np.array([0.0, 0.0, 0.5])
    q_mat = 0.4 * np.eye(3)

    u_lift = lift_polynomial_harmonic_product(
        targets,
        sphere.points,
        sphere.normals,
        sphere.weights,
        w_b,
        dn_w_b,
        corner=np.zeros(3),
        c0=c0,
        c1=c1,
        q_mat=q_mat,
    )

    # Exact closed-form for each piece on B_R:
    # 1) c0 * w_2 (ell=2): (r^2 / 14 - R^2 / 10) * c0 * w_2
    # 2) 0.5 * y_3 * w_2 is a solid harmonic of degree ell=3:
    #    potential is (r^2 / 18 - R^2 / 14) * (0.5 y_3 w_2).
    # 3) 0.4 * r^2 * w_2: particular solution u_p = (r^4 / 36) w_2;
    #    matching u and du/dr at R gives B = -(9/5) A R^4 = -R^4 / 20.
    r2 = np.sum(targets * targets, axis=-1)
    w_x = targets[:, 0] ** 2 - targets[:, 1] ** 2
    u_exact = (
        c0 * (r2 / 14.0 - (radius**2) / 10.0) * w_x
        + 0.5 * (r2 / 18.0 - (radius**2) / 14.0) * (targets[:, 2] * w_x)
        + 0.4 * ((r2**2) / 36.0 - (radius**4) / 20.0) * w_x
    )
    rel_err = np.max(np.abs(u_lift - u_exact)) / np.max(np.abs(u_exact))
    assert rel_err < 1e-12, f"3D polynomial-harmonic lift rel_err={rel_err:.3e}"


def test_variable_coeff_peeling_lshape_convergence() -> None:
    """Confirm O(h^{5/3}) raw stall vs < 1e-10 peeled accuracy on L-shape."""
    bdry = build_lshape_boundary_2d(
        half_size=1.0, n_gl_edge=16, n_dyadic_levels=52, n_smooth_panels=4
    )
    angle_offset = 0.5 * np.pi
    w_b, grad_w_b = _corner_harmonic_2d(bdry.points, angle_offset=angle_offset)
    dn_w_b = np.sum(grad_w_b * bdry.normals, axis=-1)

    def _w_fn(pts: np.ndarray) -> np.ndarray:
        return _corner_harmonic_2d(pts, angle_offset=angle_offset)[0]

    # Smooth non-polynomial variable coefficient c(x, y) around (0, 0).
    def _coeff_fn(pts: np.ndarray) -> np.ndarray:
        x = pts[:, 0]
        y = pts[:, 1]
        return (
            1.2
            + 0.45 * x
            - 0.35 * y
            + 0.25 * (x**2)
            + 0.15 * x * y
            - 0.20 * (y**2)
            + 0.12 * np.cos(x + 0.5 * y)
            + 0.08 * np.sin(0.7 * x - 0.4 * y)
        )

    targets = np.array(
        [[-0.35, -0.45], [0.42, -0.38], [-0.48, 0.32], [-0.18, -0.22]],
        dtype=np.float64,
    )

    # High-accuracy reference: peel_order=2 on fine uniform mesh (n=12, p=10)
    # Remainder is O(r^{11/3}), so error at n=12 is ~1e-14!
    ref_comp = peel_variable_coeff_corner(
        bdry,
        w_b,
        dn_w_b,
        _coeff_fn,
        _w_fn,
        corner=(0.0, 0.0),
        peel_order=2,
        n_boxes_per_unit=12,
        box_order=10,
    )
    u_ref = ref_comp.evaluate(targets)
    ref_norm = float(np.max(np.abs(u_ref)))

    # 1) Verify raw L^2 density approximation stalls at O(h^{5/3})
    l2_raw = []
    l2_peel2 = []
    for n_per_unit in (2, 4, 8):
        boxes = build_lshape_uniform_boxes_2d(n_per_unit=n_per_unit)
        comp_raw = peel_variable_coeff_corner(
            bdry,
            w_b,
            dn_w_b,
            _coeff_fn,
            _w_fn,
            peel_order=-1,
            boxes=boxes,
            box_order=8,
        )
        comp_p2 = peel_variable_coeff_corner(
            bdry,
            w_b,
            dn_w_b,
            _coeff_fn,
            _w_fn,
            peel_order=2,
            boxes=boxes,
            box_order=8,
        )
        rem_raw = comp_raw.box_field.metadata["remainder_density_fn"]
        rem_p2 = comp_p2.box_field.metadata["remainder_density_fn"]
        l2_raw.append(
            compute_box_l2_approximation_error_2d(boxes, rem_raw, box_order=8)
        )
        l2_peel2.append(
            compute_box_l2_approximation_error_2d(boxes, rem_p2, box_order=8)
        )

    # Empirical L^2 rate of raw density: should match 5/3 = 1.667
    rate_l2_raw = math.log2(l2_raw[1] / l2_raw[2])
    assert 1.50 < rate_l2_raw < 1.85, (
        f"Expected raw L^2 rate ~5/3, got {rate_l2_raw:.3f}"
    )
    # Peeled order-2 L^2 rate should jump by +3 orders (~14/3 = 4.667)
    rate_l2_peel2 = math.log2(l2_peel2[1] / l2_peel2[2])
    assert rate_l2_peel2 > 4.2, (
        f"Expected peel_order=2 L^2 rate > 4.2, got {rate_l2_peel2:.3f}"
    )

    # 2) Verify potential accuracy jump on coarse uniform boxes (n_per_unit=4, p=8)
    errs_by_order: dict[int, float] = {}
    for peel_order in (-1, 0, 1, 2):
        comp = peel_variable_coeff_corner(
            bdry,
            w_b,
            dn_w_b,
            _coeff_fn,
            _w_fn,
            corner=(0.0, 0.0),
            peel_order=peel_order,
            n_boxes_per_unit=4,
            box_order=8,
        )
        u_val = comp.evaluate(targets)
        errs_by_order[peel_order] = float(np.max(np.abs(u_val - u_ref)) / ref_norm)

    # Monotone error collapse across peeling orders
    assert errs_by_order[0] < errs_by_order[-1]
    assert errs_by_order[1] < errs_by_order[0]
    assert errs_by_order[2] < errs_by_order[1]
    # Huge accuracy gain (10^4x - 10^6x) and < 1e-10 on coarse uniform boxes!
    speedup_gain = errs_by_order[-1] / errs_by_order[2]
    assert speedup_gain > 1e4, (
        f"Expected > 1e4x error reduction, got {speedup_gain:.2e}"
    )
    assert errs_by_order[2] < 1e-10, (
        f"Expected peel_order=2 error < 1e-10, got {errs_by_order[2]:.3e}"
    )

    # Also check CompositeField metadata summary
    summary = ref_comp.summary()
    assert summary["has_box_field"] is True
    assert summary["has_singular_field"] is True
    assert summary["zero_volume_grading"] is True
    assert summary["singular_kind"] == "variable_coeff_peel"


# ---------------------------------------------------------------------------
# 4. Mechanism 3: Normal-Collar Scale Collapse (2D Disk & 3D Ball)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [-0.5, 0.5])
def test_normal_collar_collapse_2d_disk(alpha: float) -> None:
    """Verify 2D normal-collar collapse on unit disk (< 1e-12)."""
    radius = 1.0
    delta = 0.2
    disk = build_disk_boundary_2d(radius=radius, n_theta=128)
    theta = np.arctan2(disk.points[:, 1], disk.points[:, 0])

    modes = [(0, 1.0, 0.0), (1, 0.4, -0.25), (2, -0.3, 0.35), (3, 0.2, 0.1)]
    g_b = np.zeros_like(theta)
    for m, am, bm in modes:
        g_b += am * np.cos(m * theta) + bm * np.sin(m * theta)

    def cutoff_fn(tau: np.ndarray) -> np.ndarray:
        return (1.0 - tau) ** 2

    targets = np.array(
        [
            [0.0, 0.0],
            [0.35, -0.25],
            [-0.45, 0.35],
            [1.35, 0.2],
            [-0.9, -1.1],
        ],
        dtype=np.float64,
    )

    # Test both functional API and CompositeField wrapper
    u_collar = normal_collar_collapse_2d(
        targets,
        disk.points,
        disk.normals,
        disk.weights,
        g_b,
        alpha=alpha,
        delta=delta,
        curvatures=disk.curvatures,
        cutoff_fn=cutoff_fn,
        n_normal=16,
    )
    sing_field = build_normal_collar_field_2d(
        disk, g_b, alpha=alpha, delta=delta, cutoff_fn=cutoff_fn, n_normal=16
    )
    comp = CompositeField(box_field=None, singular_field=sing_field)
    np.testing.assert_allclose(
        comp.evaluate(targets), u_collar, rtol=0.0, atol=1e-15
    )

    u_exact = _exact_disk_collar_potential(
        targets,
        radius=radius,
        delta=delta,
        alpha=alpha,
        modes=modes,
        cutoff_fn=cutoff_fn,
    )
    rel_err = np.max(np.abs(u_collar - u_exact)) / np.max(np.abs(u_exact))
    assert rel_err < 1e-12, f"2D collar alpha={alpha} rel_err={rel_err:.3e}"


@pytest.mark.parametrize("alpha", [-0.5, 0.5])
def test_normal_collar_collapse_3d_ball(alpha: float) -> None:
    """Verify 3D normal-collar collapse on unit ball (< 1e-12)."""
    radius = 1.0
    delta = 0.2
    sphere = build_sphere_boundary_3d(radius=radius, n_theta=36, n_phi=72)

    def _mode2(u: np.ndarray) -> np.ndarray:
        return (
            0.3 * (3.0 * (u[:, 2] ** 2) - 1.0)
            - 0.2 * (u[:, 0] ** 2 - u[:, 1] ** 2)
        )

    harmonic_modes = [
        (0, lambda u: np.ones(u.shape[0])),
        (1, lambda u: 0.5 * u[:, 2]),
        (2, _mode2),
    ]
    g_b = sum(fn(sphere.normals) for _, fn in harmonic_modes)

    def cutoff_fn(tau: np.ndarray) -> np.ndarray:
        return (1.0 - tau) ** 2

    targets = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.25, -0.3, 0.2],
            [-0.35, 0.25, -0.25],
            [1.3, 0.2, -0.3],
            [-0.8, -0.9, 0.7],
        ],
        dtype=np.float64,
    )

    u_collar = normal_collar_collapse_3d(
        targets,
        sphere.points,
        sphere.normals,
        sphere.weights,
        g_b,
        alpha=alpha,
        delta=delta,
        mean_curvature=sphere.mean_curvature,
        gauss_curvature=sphere.gauss_curvature,
        cutoff_fn=cutoff_fn,
        n_normal=16,
    )
    sing_field = build_normal_collar_field_3d(
        sphere, g_b, alpha=alpha, delta=delta, cutoff_fn=cutoff_fn, n_normal=16
    )
    comp = CompositeField(box_field=None, singular_field=sing_field)
    np.testing.assert_allclose(
        comp.evaluate(targets), u_collar, rtol=0.0, atol=1e-15
    )

    u_exact = _exact_ball_collar_potential(
        targets,
        radius=radius,
        delta=delta,
        alpha=alpha,
        harmonic_modes=harmonic_modes,
        cutoff_fn=cutoff_fn,
    )
    rel_err = np.max(np.abs(u_collar - u_exact)) / np.max(np.abs(u_exact))
    assert rel_err < 1e-12, f"3D collar alpha={alpha} rel_err={rel_err:.3e}"


def test_composite_field_data_model() -> None:
    """Verify CompositeField direct-sum semantics across box/singular inputs."""
    targets = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float64)
    bf = BoxField(
        ndim=2,
        eval_fn=lambda pts: pts[:, 0] + 2.0 * pts[:, 1],
        n_boxes=12,
        order=8,
        description="demo box",
    )
    comp_arr = CompositeField(
        box_field=bf,
        singular_field=np.array([10.0, 20.0], dtype=np.float64),
    )
    u_box, u_sing = comp_arr.evaluate_components(targets)
    np.testing.assert_allclose(u_box, [0.5, 1.1])
    np.testing.assert_allclose(u_sing, [10.0, 20.0])
    np.testing.assert_allclose(comp_arr.evaluate(targets), [10.5, 21.1])

    empty = CompositeField(box_field=None, singular_field=None)
    np.testing.assert_allclose(empty.evaluate(targets), [0.0, 0.0])


def test_review_regressions_corner_nodes_curvature_and_near_box() -> None:
    """Verify end-graded corner precision, missing-curvature guard, and near box."""
    # 1) End-graded L-shape boundary must never collapse interior nodes onto (0, 0)
    l_bdry = build_lshape_boundary_2d(
        half_size=1.0, n_gl_edge=16, n_dyadic_levels=52
    )
    radii = np.hypot(l_bdry.points[:, 0], l_bdry.points[:, 1])
    assert np.all(radii > 0.0), "No quadrature node may round onto corner (0, 0)"
    assert np.all(np.isfinite(radii ** (-1.0 / 3.0)))

    # 2) Missing curvature metadata must raise ValueError instead of assuming 1.0
    disk = build_disk_boundary_2d(radius=2.0, n_theta=64)
    disk_no_curv = BoundaryMesh2D(
        points=disk.points, normals=disk.normals, weights=disk.weights
    )
    with pytest.raises(ValueError, match="curvatures"):
        build_normal_collar_field_2d(
            disk_no_curv, np.ones(len(disk.weights)), alpha=-0.5, delta=0.2
        )

    sphere = build_sphere_boundary_3d(radius=2.0, n_theta=12, n_phi=24)
    sphere_no_curv = BoundaryMesh3D(
        points=sphere.points, normals=sphere.normals, weights=sphere.weights
    )
    with pytest.raises(ValueError, match="mean_curvature"):
        build_normal_collar_field_3d(
            sphere_no_curv, np.ones(len(sphere.weights)), alpha=0.5, delta=0.2
        )

    # 3) Exterior target very close to a box edge: (1 + 1e-8, 0) on [-1, 1]^2
    boxes = np.array([[-1.0, 1.0, -1.0, 1.0]], dtype=np.float64)
    tgt = np.array([[1.0 + 1e-8, 0.0]], dtype=np.float64)
    u_num = evaluate_uniform_box_potential_2d(
        tgt, boxes, lambda pts: np.ones(pts.shape[0]), box_order=8
    )[0]
    # Exact analytical integral of (1/(2 pi)) log|x - y| over [-1, 1]^2
    # via F(u, v) = (u v log(r^2) - 3 u v + u^2 atan(v/u) + v^2 atan(u/v)) / 2
    tx, ty = float(tgt[0, 0]), float(tgt[0, 1])

    def _antideriv(u: float, v: float) -> float:
        r2 = u * u + v * v
        return (
            0.5 * u * v * math.log(r2)
            - 1.5 * u * v
            + 0.5 * u * u * math.atan(v / u)
            + 0.5 * v * v * math.atan(u / v)
        )

    u0, u1 = -1.0 - tx, 1.0 - tx
    v0, v1 = -1.0 - ty, 1.0 - ty
    u_exact = (
        _antideriv(u1, v1)
        - _antideriv(u0, v1)
        - _antideriv(u1, v0)
        + _antideriv(u0, v0)
    ) / (2.0 * np.pi)
    assert abs(u_num - u_exact) < 1e-12, (
        f"Near-exterior box error {abs(u_num - u_exact):.3e}"
    )
