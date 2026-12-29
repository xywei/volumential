# SPDX-License-Identifier: MIT
"""Closed-loop 3D variable-coefficient Laplace/Helmholtz and cube lifting."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.special import spherical_jn, spherical_yn

from volumential.fmm.composite_ls_solver._kernels import (
    QuadraticCoeff,
    _eval_3d_box_potential_points,
    _get_gl,
    _safe_rel_norm,
)


def _real_spherical_harmonics_basis(
    theta: np.ndarray,
    phi: np.ndarray,
    l_max: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate orthonormal real spherical harmonics ``Y_{l,m}(theta, phi)``."""
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    n_pts = len(theta)
    n_modes = (l_max + 1) ** 2
    y_mat = np.zeros((n_pts, n_modes), dtype=np.float64)
    ell_vec = np.zeros(n_modes, dtype=np.int64)

    p_lm: dict[tuple[int, int], np.ndarray] = {}
    p_lm[(0, 0)] = np.ones(n_pts, dtype=np.float64)
    for m in range(1, l_max + 1):
        p_lm[(m, m)] = (2 * m - 1) * sin_t * p_lm[(m - 1, m - 1)]
    for m in range(l_max):
        p_lm[(m + 1, m)] = (2 * m + 1) * cos_t * p_lm[(m, m)]
    for m in range(l_max + 1):
        for ell in range(m + 2, l_max + 1):
            p_lm[(ell, m)] = (
                (2 * ell - 1) * cos_t * p_lm[(ell - 1, m)]
                - (ell + m - 1) * p_lm[(ell - 2, m)]
            ) / (ell - m)

    col = 0
    for ell in range(l_max + 1):
        for m in range(-ell, ell + 1):
            am = abs(m)
            norm = math.sqrt(
                (2 * ell + 1)
                * math.factorial(ell - am)
                / (4.0 * np.pi * math.factorial(ell + am))
            )
            if m == 0:
                y_mat[:, col] = norm * p_lm[(ell, 0)]
            elif m > 0:
                y_mat[:, col] = (
                    math.sqrt(2.0) * norm * p_lm[(ell, am)] * np.cos(am * phi)
                )
            else:
                y_mat[:, col] = (
                    math.sqrt(2.0) * norm * p_lm[(ell, am)] * np.sin(am * phi)
                )
            ell_vec[col] = ell
            col += 1
    return y_mat, ell_vec


def _complex_matmul_fast(a_mat: np.ndarray, b_mat: np.ndarray) -> np.ndarray:
    """Fast complex/real matrix multiply avoiding tiny-zgemm thread overhead."""
    a_is_c = np.iscomplexobj(a_mat)
    b_is_c = np.iscomplexobj(b_mat)
    if not a_is_c and not b_is_c:
        return a_mat @ b_mat
    ar = np.ascontiguousarray(np.real(a_mat))
    ai = np.ascontiguousarray(np.imag(a_mat)) if a_is_c else None
    br = np.ascontiguousarray(np.real(b_mat))
    bi = np.ascontiguousarray(np.imag(b_mat)) if b_is_c else None
    if ai is not None and bi is not None:
        return (ar @ br - ai @ bi) + 1j * (ar @ bi + ai @ br)
    if ai is not None:
        return (ar @ br) + 1j * (ai @ br)
    assert bi is not None
    return (ar @ br) + 1j * (ar @ bi)


def _eval_3d_almansi_green_lift(
    x_tgt: np.ndarray,
    x_bdy: np.ndarray,
    n_bdy: np.ndarray,
    w_bdy_quad: np.ndarray,
    w_trace: np.ndarray,
    dn_w_trace: np.ndarray,
    coeff: QuadraticCoeff,
    *,
    wavenumber: float = 0.0,
) -> np.ndarray:
    """Lift ``int_Omega G(x-y) c(y) w(y) dy`` to ``partial Omega`` in 3D.

    Works for both 3D Laplace (``wavenumber == 0.0``, using
    ``H(r) = -r / (8 pi)``) and 3D Helmholtz (``wavenumber > 0.0``, using
    ``H_k(r) = -i exp(i k r) / (8 pi k)``) with exact Almansi linear and
    isotropic quadratic peeling kernels.
    """
    diff = x_tgt[:, None, :] - x_bdy[None, :, :]
    r2 = np.sum(diff * diff, axis=-1)
    r = np.sqrt(np.maximum(r2, 1e-300))

    a0 = coeff.eval_points(x_tgt)[:, None]
    c1_arr = np.asarray(coeff.c1, dtype=np.float64)
    a1 = -(c1_arr[None, :] + 2.0 * coeff.c2 * x_tgt)
    a2 = coeff.c2
    a1_dot_z = np.einsum("md,mnd->mn", a1, diff)

    if wavenumber == 0.0:
        k_val = (
            a0 * (r / (8.0 * np.pi))
            + a1_dot_z * (r / (16.0 * np.pi))
            + a2 * (r2 * r / (48.0 * np.pi))
        )
        inv_r = np.where(r > 1e-14, 1.0 / r, 0.0)
        z_dot_n = np.einsum("mnd,nd->mn", diff, n_bdy)
        a1_dot_n = np.einsum("md,nd->mn", a1, n_bdy)
        dn_k = (
            a0 * (-z_dot_n * inv_r / (8.0 * np.pi))
            + (-(a1_dot_n * r + a1_dot_z * z_dot_n * inv_r) / (16.0 * np.pi))
            + a2 * (-r * z_dot_n / (16.0 * np.pi))
        )
        return (dn_k * w_bdy_quad[None, :]) @ w_trace - (
            k_val * w_bdy_quad[None, :]
        ) @ dn_w_trace

    k = wavenumber
    kr = k * r
    e_ikr = np.exp(1j * kr)
    h1 = (-1j / (8.0 * np.pi * k)) * e_ikr
    dh1_dr = e_ikr / (8.0 * np.pi)
    f_lin = (-1j / (16.0 * np.pi * k)) * e_ikr
    df_lin_dr = (1.0 / (16.0 * np.pi)) * e_ikr
    k_iso = ((-2j * kr * kr + 3.0 * kr + 3j) / (48.0 * np.pi * (k**3))) * e_ikr
    dk_iso_dr = (
        (2.0 * k * kr * r - 1j * k * r) / (48.0 * np.pi * (k**2))
    ) * e_ikr

    k_val = a0 * h1 + a1_dot_z * f_lin + a2 * k_iso
    inv_r = np.where(r > 1e-14, 1.0 / r, 0.0)
    z_dot_n = np.einsum("mnd,nd->mn", diff, n_bdy)
    a1_dot_n = np.einsum("md,nd->mn", a1, n_bdy)

    dn_h1 = -(z_dot_n * inv_r) * dh1_dr
    dn_lin = -(a1_dot_n * f_lin + a1_dot_z * (z_dot_n * inv_r) * df_lin_dr)
    dn_iso = -(z_dot_n * inv_r) * dk_iso_dr
    dn_k = a0 * dn_h1 + dn_lin + a2 * dn_iso

    return _complex_matmul_fast(
        dn_k * w_bdy_quad[None, :], w_trace
    ) - _complex_matmul_fast(k_val * w_bdy_quad[None, :], dn_w_trace)


@dataclass(frozen=True)
class Ball3DCompositeLSResult:
    """Result summary for 3D closed-loop variable-coefficient GMRES solve."""

    pde: str
    wavenumber: float
    rel_err_interior: float
    max_err_interior: float
    gmres_iters: int
    gmres_residual: float
    n_volume_dofs: int
    n_boundary_dofs: int
    lift_enabled: bool
    solve_ms: float


def _hankel_sph_h1(ell: int, z: np.ndarray | float) -> np.ndarray:
    """Spherical Hankel function of the first kind ``h_l^(1)(z) = j_l + i y_l``."""
    return spherical_jn(ell, z) + 1j * spherical_yn(ell, z)


def _build_ball_3d_radial_green_matrix(
    r_nodes: np.ndarray,
    ell: int,
    wavenumber: float,
) -> np.ndarray:
    """Exact 1D radial volume Green's operator for spherical mode ``ell``."""
    n_r = len(r_nodes)
    xi_r = 2.0 * r_nodes - 1.0
    leg_inv = np.linalg.inv(legvander(xi_r, n_r - 1))
    xi_q, wi_q = _get_gl(max(16, n_r + 6))

    dtype = np.float64 if wavenumber == 0.0 else np.complex128
    g_mat = np.zeros((n_r, n_r), dtype=dtype)

    for i, ri in enumerate(r_nodes):
        s_l = 0.5 * ri * (xi_q + 1.0)
        w_l = 0.5 * ri * wi_q
        s_r = 0.5 * (1.0 - ri) * xi_q + 0.5 * (1.0 + ri)
        w_r = 0.5 * (1.0 - ri) * wi_q

        if wavenumber == 0.0:
            k_l = (s_l**ell) / ((2 * ell + 1) * (ri ** (ell + 1))) * (s_l * s_l)
            k_r = (ri**ell) / ((2 * ell + 1) * (s_r ** (ell + 1))) * (s_r * s_r)
        else:
            k = wavenumber
            k_l = (
                1j
                * k
                * spherical_jn(ell, k * s_l)
                * _hankel_sph_h1(ell, k * ri)
                * (s_l * s_l)
            )
            k_r = (
                1j
                * k
                * spherical_jn(ell, k * ri)
                * _hankel_sph_h1(ell, k * s_r)
                * (s_r * s_r)
            )

        p_l = legvander(2.0 * s_l - 1.0, n_r - 1)
        p_r = legvander(2.0 * s_r - 1.0, n_r - 1)
        modal_row = (k_l * w_l) @ p_l + (k_r * w_r) @ p_r
        g_mat[i, :] = modal_row @ leg_inv
    return g_mat


def _ball_3d_polar_lift_counts(l_bdy: int) -> tuple[int, int, int]:
    """Return ``(n_gamma_near, n_gamma_bdy, n_alpha)`` for polar-aligned 3D lifting.

    Because the quadratic polar grading ``t = u^2`` maps
    ``cos(gamma) = 1 - 2 u^4``, a degree-``l`` spherical harmonic has
    polynomial degree ``4 l`` in ``u``; scaling ``n_gamma >= 2 l + margin``
    preserves near-machine accuracy across all supported spherical-harmonic
    orders.
    """
    n_gamma_near = max(22, 2 * l_bdy + 10)
    n_gamma_bdy = max(20, 2 * l_bdy + 8)
    n_alpha = max(22, 2 * l_bdy + 2)
    return n_gamma_near, n_gamma_bdy, n_alpha


def solve_ball_3d_composite_ls(
    coeff: QuadraticCoeff,
    rhs_fn: Callable[[np.ndarray], np.ndarray],
    bc_fn: Callable[[np.ndarray], np.ndarray],
    *,
    wavenumber: float = 0.0,
    n_radial: int = 10,
    l_max: int = 8,
    n_theta_bdy: int = 20,
    lift_enabled: bool = True,
    rtol: float = 1e-12,
    maxiter: int = 80,
    exact_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> Ball3DCompositeLSResult:
    """Solve 3D variable-coefficient Laplace or Helmholtz PDE in the unit ball.

    Solves ``(-Delta - k^2 + c(x)) u = f`` in ``B_1(0)``, ``u = b`` on
    ``partial B_1``, representing ``u = v_vol + w_layer(sigma) - w_1(sigma)``
    where both the smooth bulk density ``rho_vol`` and the boundary density
    ``sigma`` are solved jointly by GMRES, lifting ``c(x) w_layer(sigma)`` via
    the exact 3D iterated kernel ``H(r) = -r / (8 pi)`` (Laplace) or
    ``H_k(r) = -i exp(i k r) / (8 pi k)`` (Helmholtz) inside every matvec.
    """
    is_helm = wavenumber > 0.0
    dtype = np.complex128 if is_helm else np.float64

    mu_b, w_mu_b = _get_gl(n_theta_bdy)
    theta_b = np.arccos(mu_b)
    n_phi_b = 2 * n_theta_bdy
    phi_b = np.linspace(0.0, 2.0 * np.pi, n_phi_b, endpoint=False)
    dphi_b = 2.0 * np.pi / n_phi_b
    th_grid, ph_grid = np.meshgrid(theta_b, phi_b, indexing="ij")
    w_s2 = np.outer(w_mu_b, np.full(n_phi_b, dphi_b)).ravel()
    th_flat = th_grid.ravel()
    ph_flat = ph_grid.ravel()
    x_s2 = np.stack(
        [
            np.sin(th_flat) * np.cos(ph_flat),
            np.sin(th_flat) * np.sin(ph_flat),
            np.cos(th_flat),
        ],
        axis=-1,
    )
    n_s2 = x_s2.copy()

    l_bdy = min(l_max, n_theta_bdy - 2)
    y_s2, ell_bdy = _real_spherical_harmonics_basis(th_flat, ph_flat, l_bdy)
    n_bdy_modes = len(ell_bdy)

    n_th_vol = l_max + 2
    n_ph_vol = 2 * n_th_vol
    mu_v, w_mu_v = _get_gl(n_th_vol)
    th_v = np.arccos(mu_v)
    ph_v = np.linspace(0.0, 2.0 * np.pi, n_ph_vol, endpoint=False)
    th_vg, ph_vg = np.meshgrid(th_v, ph_v, indexing="ij")
    w_ang_v = np.outer(w_mu_v, np.full(n_ph_vol, 2.0 * np.pi / n_ph_vol)).ravel()
    th_vf = th_vg.ravel()
    ph_vf = ph_vg.ravel()
    y_vol, ell_vol = _real_spherical_harmonics_basis(th_vf, ph_vf, l_max)
    ang_to_modes = y_vol.T * w_ang_v[None, :]

    xi_r, wi_r = _get_gl(n_radial)
    r_nodes = 0.5 * (xi_r + 1.0)
    r_weights = 0.5 * wi_r

    unit_v = np.stack(
        [
            np.sin(th_vf) * np.cos(ph_vf),
            np.sin(th_vf) * np.sin(ph_vf),
            np.cos(th_vf),
        ],
        axis=-1,
    )
    pts_vol = (r_nodes[:, None, None] * unit_v[None, :, :]).reshape(-1, 3)
    n_ang_v = len(th_vf)
    n_vol_dofs = n_radial * n_ang_v
    c_vol = coeff.eval_points(pts_vol)

    g_rad_by_ell = [
        _build_ball_3d_radial_green_matrix(r_nodes, ell, wavenumber)
        for ell in range(l_max + 1)
    ]
    v_bdy_rad_by_ell: list[np.ndarray] = []
    for ell in range(l_max + 1):
        if not is_helm:
            v_bdy_rad_by_ell.append(
                (r_nodes ** (ell + 2)) * r_weights / (2 * ell + 1)
            )
        else:
            k = wavenumber
            v_bdy_rad_by_ell.append(
                1j
                * k
                * _hankel_sph_h1(ell, k)
                * spherical_jn(ell, k * r_nodes)
                * (r_nodes * r_nodes)
                * r_weights
            )

    dl_eig = np.zeros(n_bdy_modes, dtype=dtype)
    dtn_eig = np.zeros(n_bdy_modes, dtype=dtype)
    radial_layer_modes = np.zeros((n_radial, n_bdy_modes), dtype=dtype)
    for m_idx, ell in enumerate(ell_bdy):
        ell_i = int(ell)
        if not is_helm:
            dl_eig[m_idx] = -(ell_i + 1.0) / (2.0 * ell_i + 1.0)
            dtn_eig[m_idx] = float(ell_i)
            radial_layer_modes[:, m_idx] = r_nodes**ell_i
        else:
            k = wavenumber
            jl_k = float(spherical_jn(ell_i, k))
            jl_p = float(spherical_jn(ell_i, k, derivative=True))
            hl_p = float(spherical_jn(ell_i, k, derivative=True)) + 1j * float(
                spherical_yn(ell_i, k, derivative=True)
            )
            dl_eig[m_idx] = 1j * (k * k) * jl_k * hl_p
            dtn_eig[m_idx] = k * jl_p / jl_k
            radial_layer_modes[:, m_idx] = spherical_jn(ell_i, k * r_nodes) / jl_k

    # Fast polar-aligned 3D Green lift for near-boundary targets (|x| > 0.52).
    n_gamma_near, n_gamma_bdy, n_alpha_lift = _ball_3d_polar_lift_counts(l_bdy)

    def _build_polar_aligned_lift_matrix(
        x_targets: np.ndarray,
        n_gamma: int = n_gamma_bdy,
        n_alpha: int = n_alpha_lift,
    ) -> np.ndarray:
        # Quadratic grading t = u^2 clusters nodes around the north pole
        # gamma = 0 so sqrt((1 - r)^2 + 4 r t^2) is resolved to ~1e-14 even
        # on the outermost radial GL shell r ~ 0.99!
        xi_u, wi_u = _get_gl(n_gamma)
        u_q = 0.5 * (xi_u + 1.0)
        t_q = u_q * u_q
        w_t = 2.0 * u_q * (0.5 * wi_u)
        cos_g = 1.0 - 2.0 * (t_q * t_q)
        sin_g = 2.0 * t_q * np.sqrt(np.maximum(1.0 - t_q * t_q, 0.0))
        dalpha = 2.0 * np.pi / n_alpha
        alpha = np.linspace(0.0, 2.0 * np.pi, n_alpha, endpoint=False)
        w_pol = np.outer(4.0 * t_q * w_t, np.full(n_alpha, dalpha)).ravel()
        cg_g, al_g = np.meshgrid(cos_g, alpha, indexing="ij")
        sg_g, _ = np.meshgrid(sin_g, alpha, indexing="ij")
        cg_f = cg_g.ravel()
        sg_f = sg_g.ravel()
        ca_f = np.cos(al_g.ravel())
        sa_f = np.sin(al_g.ravel())

        n_tgt = len(x_targets)
        lift_mat = np.zeros((n_tgt, n_bdy_modes), dtype=dtype)
        for idx_t in range(n_tgt):
            xt = x_targets[idx_t]
            rt = float(np.linalg.norm(xt))
            e3 = np.array([0.0, 0.0, 1.0]) if rt < 1e-14 else xt / rt
            ref = (
                np.array([1.0, 0.0, 0.0])
                if abs(e3[0]) < 0.9
                else np.array([0.0, 1.0, 0.0])
            )
            e1 = np.cross(e3, ref)
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(e3, e1)

            y_pts = (
                cg_f[:, None] * e3[None, :]
                + (sg_f * ca_f)[:, None] * e1[None, :]
                + (sg_f * sa_f)[:, None] * e2[None, :]
            )
            th_y = np.arccos(np.clip(y_pts[:, 2], -1.0, 1.0))
            ph_y = np.mod(np.arctan2(y_pts[:, 1], y_pts[:, 0]), 2.0 * np.pi)
            y_basis, _ = _real_spherical_harmonics_basis(th_y, ph_y, l_bdy)
            dn_basis = y_basis * dtn_eig[None, :]
            lift_mat[idx_t, :] = _eval_3d_almansi_green_lift(
                xt[None, :],
                y_pts,
                y_pts,
                w_pol,
                y_basis,
                dn_basis,
                coeff,
                wavenumber=wavenumber,
            )[0, :]
        return lift_mat

    n_th_c = l_bdy + 2
    n_ph_c = 2 * n_th_c
    mu_c, w_mu_c = _get_gl(n_th_c)
    th_c = np.arccos(mu_c)
    ph_c = np.linspace(0.0, 2.0 * np.pi, n_ph_c, endpoint=False)
    th_cg, ph_cg = np.meshgrid(th_c, ph_c, indexing="ij")
    w_c_s2 = np.outer(w_mu_c, np.full(n_ph_c, 2.0 * np.pi / n_ph_c)).ravel()
    th_cf = th_cg.ravel()
    ph_cf = ph_cg.ravel()
    x_c_s2 = np.stack(
        [
            np.sin(th_cf) * np.cos(ph_cf),
            np.sin(th_cf) * np.sin(ph_cf),
            np.cos(th_cf),
        ],
        axis=-1,
    )
    y_c_s2, _ = _real_spherical_harmonics_basis(th_cf, ph_cf, l_bdy)
    c_s2_to_modes = y_c_s2.T * w_c_s2[None, :]

    lift_vol_mat: np.ndarray | None = None
    lift_bdy_mode_mat: np.ndarray | None = None
    if lift_enabled:
        lift_vol_mat = np.zeros((n_vol_dofs, n_bdy_modes), dtype=dtype)
        r_pts = np.linalg.norm(pts_vol, axis=-1)
        far_mask = r_pts <= 0.52
        near_mask = ~far_mask
        if np.any(far_mask):
            dn_y_s2 = y_s2 * dtn_eig[None, :]
            lift_vol_mat[far_mask, :] = _eval_3d_almansi_green_lift(
                pts_vol[far_mask],
                x_s2,
                n_s2,
                w_s2,
                y_s2,
                dn_y_s2,
                coeff,
                wavenumber=wavenumber,
            )
        if np.any(near_mask):
            lift_vol_mat[near_mask, :] = _build_polar_aligned_lift_matrix(
                pts_vol[near_mask], n_gamma=n_gamma_near, n_alpha=n_alpha_lift
            )
        lift_bdy_pts = _build_polar_aligned_lift_matrix(
            x_c_s2, n_gamma=n_gamma_bdy, n_alpha=n_alpha_lift
        )
        lift_bdy_mode_mat = _complex_matmul_fast(c_s2_to_modes, lift_bdy_pts)

    y_vol_bdy, _ = _real_spherical_harmonics_basis(th_vf, ph_vf, l_bdy)

    def _eval_v_vol_and_bdy(
        rho_grid: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        rho_2d = rho_grid.reshape(n_radial, n_ang_v)
        rho_modes = _complex_matmul_fast(rho_2d, ang_to_modes.T)
        v_modes = np.zeros_like(rho_modes, dtype=dtype)
        v_bdy_modes = np.zeros(n_bdy_modes, dtype=dtype)
        for m_idx, ell in enumerate(ell_vol):
            ell_i = int(ell)
            v_modes[:, m_idx] = _complex_matmul_fast(
                g_rad_by_ell[ell_i], rho_modes[:, m_idx]
            )
            if m_idx < n_bdy_modes:
                v_bdy_modes[m_idx] = np.dot(
                    v_bdy_rad_by_ell[ell_i], rho_modes[:, m_idx]
                )
        v_grid = _complex_matmul_fast(v_modes, y_vol.T).ravel()
        return v_grid, v_bdy_modes

    rhs_vol = np.asarray(rhs_fn(pts_vol), dtype=dtype)
    bc_vals = np.asarray(bc_fn(x_c_s2), dtype=dtype)
    rhs_bdy_modes = _complex_matmul_fast(c_s2_to_modes, bc_vals)
    rhs_vec = np.concatenate([rhs_vol, rhs_bdy_modes])

    def _matvec(x_vec: np.ndarray) -> np.ndarray:
        rho_box = x_vec[:n_vol_dofs]
        sigma_modes = x_vec[n_vol_dofs:]

        v_vol, v_bdy_modes = _eval_v_vol_and_bdy(rho_box)
        w0_bdy_modes = dl_eig * sigma_modes

        if not lift_enabled:
            w0_vol = _complex_matmul_fast(
                radial_layer_modes * w0_bdy_modes[None, :], y_vol_bdy.T
            ).ravel()
            vol_res = rho_box + c_vol * (v_vol + w0_vol)
            bdy_res = w0_bdy_modes + v_bdy_modes
            return np.concatenate([vol_res, bdy_res])

        assert lift_vol_mat is not None and lift_bdy_mode_mat is not None
        w1_vol = _complex_matmul_fast(lift_vol_mat, w0_bdy_modes)
        w1_bdy_modes = _complex_matmul_fast(lift_bdy_mode_mat, w0_bdy_modes)
        vol_res = rho_box + c_vol * v_vol - c_vol * w1_vol
        bdy_res = w0_bdy_modes + v_bdy_modes - w1_bdy_modes
        return np.concatenate([vol_res, bdy_res])

    lin_op = cast(Any, LinearOperator)(
        shape=(n_vol_dofs + n_bdy_modes, n_vol_dofs + n_bdy_modes),
        matvec=_matvec,
        dtype=dtype,
    )
    n_iters = 0

    def _cb(_rk: Any) -> None:
        nonlocal n_iters
        n_iters += 1

    t0 = time.perf_counter()
    sol_vec, info = gmres(
        lin_op,
        rhs_vec,
        rtol=rtol,
        atol=0.0,
        restart=min(60, maxiter),
        maxiter=maxiter,
        callback=_cb,
        callback_type="pr_norm",
    )
    solve_ms = (time.perf_counter() - t0) * 1e3
    if info < 0:
        raise RuntimeError(f"3D Ball GMRES breakdown with info={info}")
    res_norm = _safe_rel_norm(
        float(np.linalg.norm(_matvec(sol_vec) - rhs_vec)),
        float(np.linalg.norm(rhs_vec)),
    )

    chk_pts = np.array(
        [
            [0.25, -0.30, 0.18],
            [-0.40, 0.22, -0.25],
            [0.10, 0.45, 0.30],
            [-0.18, -0.35, 0.42],
            [0.52, -0.10, -0.20],
            [0.05, 0.12, -0.55],
        ],
        dtype=np.float64,
    )
    rho_sol = sol_vec[:n_vol_dofs]
    sigma_sol = sol_vec[n_vol_dofs:]
    w0_bdy_sol = dl_eig * sigma_sol

    rho_modes_sol = rho_sol.reshape(n_radial, n_ang_v) @ ang_to_modes.T
    r_chk = np.linalg.norm(chk_pts, axis=-1)
    th_chk = np.arccos(
        np.clip(chk_pts[:, 2] / np.maximum(r_chk, 1e-300), -1.0, 1.0)
    )
    ph_chk = np.mod(np.arctan2(chk_pts[:, 1], chk_pts[:, 0]), 2.0 * np.pi)
    y_chk_vol, _ = _real_spherical_harmonics_basis(th_chk, ph_chk, l_max)
    y_chk_bdy, _ = _real_spherical_harmonics_basis(th_chk, ph_chk, l_bdy)

    xi_r_ref = 2.0 * r_nodes - 1.0
    leg_inv_r = np.linalg.inv(legvander(xi_r_ref, n_radial - 1))
    xi_q, wi_q = _get_gl(max(18, n_radial + 6))

    v_chk = np.zeros(len(chk_pts), dtype=dtype)
    for ic, rc in enumerate(r_chk):
        s_l = 0.5 * rc * (xi_q + 1.0)
        w_l = 0.5 * rc * wi_q
        s_r = 0.5 * (1.0 - rc) * xi_q + 0.5 * (1.0 + rc)
        w_r = 0.5 * (1.0 - rc) * wi_q
        p_l = legvander(2.0 * s_l - 1.0, n_radial - 1)
        p_r = legvander(2.0 * s_r - 1.0, n_radial - 1)
        for m_idx, ell in enumerate(ell_vol):
            ell_i = int(ell)
            if not is_helm:
                kl = (
                    (s_l**ell_i)
                    / ((2 * ell_i + 1) * (rc ** (ell_i + 1)))
                    * (s_l**2)
                )
                kr = (
                    (rc**ell_i)
                    / ((2 * ell_i + 1) * (s_r ** (ell_i + 1)))
                    * (s_r**2)
                )
            else:
                k = wavenumber
                kl = (
                    1j
                    * k
                    * spherical_jn(ell_i, k * s_l)
                    * _hankel_sph_h1(ell_i, k * rc)
                    * (s_l**2)
                )
                kr = (
                    1j
                    * k
                    * spherical_jn(ell_i, k * rc)
                    * _hankel_sph_h1(ell_i, k * s_r)
                    * (s_r**2)
                )
            row = ((kl * w_l) @ p_l + (kr * w_r) @ p_r) @ leg_inv_r
            v_chk[ic] += (row @ rho_modes_sol[:, m_idx]) * y_chk_vol[ic, m_idx]

    w0_chk = np.zeros(len(chk_pts), dtype=dtype)
    for m_idx, ell in enumerate(ell_bdy):
        ell_i = int(ell)
        rad_val = (
            (r_chk**ell_i)
            if not is_helm
            else spherical_jn(ell_i, wavenumber * r_chk)
            / float(spherical_jn(ell_i, wavenumber))
        )
        w0_chk += w0_bdy_sol[m_idx] * rad_val * y_chk_bdy[:, m_idx]

    u_chk = v_chk + w0_chk
    if lift_enabled:
        w_s2_sol = y_s2 @ w0_bdy_sol
        dn_s2_sol = y_s2 @ (dtn_eig * w0_bdy_sol)
        w1_chk = _eval_3d_almansi_green_lift(
            chk_pts,
            x_s2,
            n_s2,
            w_s2,
            w_s2_sol,
            dn_s2_sol,
            coeff,
            wavenumber=wavenumber,
        )
        u_chk = u_chk - w1_chk

    rel_err = float("nan")
    max_err = float("nan")
    if exact_fn is not None:
        u_ex = np.asarray(exact_fn(chk_pts), dtype=dtype)
        err = u_chk - u_ex
        rel_err = _safe_rel_norm(
            float(np.linalg.norm(err)), float(np.linalg.norm(u_ex))
        )
        max_err = float(np.max(np.abs(err)))

    return Ball3DCompositeLSResult(
        pde="helmholtz_3d" if is_helm else "laplace_3d",
        wavenumber=float(wavenumber),
        rel_err_interior=rel_err,
        max_err_interior=max_err,
        gmres_iters=n_iters,
        gmres_residual=res_norm,
        n_volume_dofs=n_vol_dofs,
        n_boundary_dofs=n_bdy_modes,
        lift_enabled=lift_enabled,
        solve_ms=solve_ms,
    )


def make_3d_ball_manufactured_problem(
    coeff: QuadraticCoeff,
    *,
    wavenumber: float = 0.0,
) -> tuple[
    Callable[[np.ndarray], np.ndarray],
    Callable[[np.ndarray], np.ndarray],
    Callable[[np.ndarray], np.ndarray],
]:
    """Build exact 3D variable-coefficient Laplace or Helmholtz test problem.

    Combines a smooth off-center Gaussian bulk component with a rich exact
    asymmetric harmonic (Laplace) or spherical-Bessel (Helmholtz) boundary
    layer (modes ``l = 1..4``), returning ``(exact_u, rhs_f, bc_b)``.
    """
    is_helm = wavenumber > 0.0
    center = np.array([-0.10, 0.08, -0.06], dtype=np.float64)
    alp = 0.25

    def _eval_layer(pts: np.ndarray) -> np.ndarray:
        r = np.linalg.norm(pts, axis=-1)
        th = np.arccos(np.clip(pts[:, 2] / np.maximum(r, 1e-300), -1.0, 1.0))
        ph = np.mod(np.arctan2(pts[:, 1], pts[:, 0]), 2.0 * np.pi)
        y_mat, _ = _real_spherical_harmonics_basis(th, ph, 4)
        spec = [(1, 0, 0.45), (2, 1, 0.60), (3, -2, -0.45), (4, 3, 0.35)]
        dtype = np.complex128 if is_helm else np.float64
        out = np.zeros(len(pts), dtype=dtype)
        for ell, m, amp in spec:
            col = ell * ell + (m + ell)
            rad = (
                (r**ell)
                if not is_helm
                else spherical_jn(ell, wavenumber * r)
                / float(spherical_jn(ell, wavenumber))
            )
            out += amp * rad * y_mat[:, col]
        return out

    def exact_u(pts: np.ndarray) -> np.ndarray:
        dp = pts - center[None, :]
        r2 = np.sum(dp * dp, axis=-1)
        u_sm = np.exp(-alp * r2)
        u_lay = _eval_layer(pts)
        if not is_helm:
            return u_sm + u_lay
        return u_sm.astype(np.complex128) + u_lay

    def rhs_f(pts: np.ndarray) -> np.ndarray:
        dp = pts - center[None, :]
        r2 = np.sum(dp * dp, axis=-1)
        u_sm = np.exp(-alp * r2)
        neg_lap_sm = -(4.0 * alp * alp * r2 - 6.0 * alp) * u_sm
        c_val = coeff.eval_points(pts)
        u_tot = exact_u(pts)
        if not is_helm:
            return neg_lap_sm + c_val * u_tot
        return (
            neg_lap_sm - (wavenumber**2) * u_sm
        ).astype(np.complex128) + c_val * u_tot

    return exact_u, rhs_f, exact_u


def verify_cube_3d_almansi_green_lift(
    coeff: QuadraticCoeff,
    *,
    n_face_gl: int = 16,
    box_order_ref: int = 10,
) -> dict[str, Any]:
    """Verify exact 6-face 3D Almansi Green lifting on the cube ``[-0.5, 0.5]^3``.

    Compares the zero-volume-box iterated Green lift of ``c(x) w(x)`` (for a
    singular exterior-pole harmonic layer ``w(x) = 1 / |x - x_pole|`` plus
    harmonic polynomial) via ``H(r) = -r / (8 pi)`` + Almansi linear/quadratic
    peeling against an independent 3D tensor-product box volume integral.
    """
    t0 = time.perf_counter()
    xi_f, wi_f = _get_gl(n_face_gl)
    u_1d = 0.5 * xi_f
    u_g, v_g = np.meshgrid(u_1d, u_1d, indexing="ij")
    wf_loc = np.outer(0.5 * wi_f, 0.5 * wi_f).ravel()
    uf, vf = u_g.ravel(), v_g.ravel()
    face_pts, face_nrm, face_w = [], [], []
    for axis in range(3):
        for sgn in (-1.0, 1.0):
            p = np.zeros((len(uf), 3), dtype=np.float64)
            n = np.zeros((len(uf), 3), dtype=np.float64)
            other = [a for a in range(3) if a != axis]
            p[:, axis] = 0.5 * sgn
            p[:, other[0]] = uf
            p[:, other[1]] = vf
            n[:, axis] = sgn
            face_pts.append(p)
            face_nrm.append(n)
            face_w.append(wf_loc)
    x_f = np.vstack(face_pts)
    n_f = np.vstack(face_nrm)
    w_f = np.concatenate(face_w)

    pole = np.array([1.35, 1.15, -1.05], dtype=np.float64)

    def eval_w_and_grad(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dp = pts - pole[None, :]
        r = np.linalg.norm(dp, axis=-1)
        x0, x1, x2 = pts[:, 0], pts[:, 1], pts[:, 2]
        w_val = 0.6 / r + 0.4 * (x0 * x0 - x1 * x1) + 0.5 * x0 * x1 * x2
        gw = -0.6 * dp / ((r**3)[:, None])
        gw[:, 0] += 0.8 * x0 + 0.5 * x1 * x2
        gw[:, 1] += -0.8 * x1 + 0.5 * x0 * x2
        gw[:, 2] += 0.5 * x0 * x1
        return w_val, gw

    w_face, gw_face = eval_w_and_grad(x_f)
    dn_w_face = np.sum(gw_face * n_f, axis=-1)

    chk_pts = np.array(
        [
            [0.12, -0.18, 0.20],
            [-0.22, 0.14, -0.16],
            [0.24, 0.18, -0.10],
            [-0.14, -0.20, 0.22],
            [0.02, 0.05, -0.24],
        ],
        dtype=np.float64,
    )
    v_lift = _eval_3d_almansi_green_lift(
        chk_pts, x_f, n_f, w_f, w_face, dn_w_face, coeff, wavenumber=0.0
    )

    # Independent 3D volume reference on [-0.5, 0.5]^3 via separable box potential
    xi_r, _ = _get_gl(box_order_ref)
    v_inv_r = np.linalg.inv(legvander(xi_r, box_order_ref - 1))
    xx, yy, zz = np.meshgrid(
        0.5 * xi_r, 0.5 * xi_r, 0.5 * xi_r, indexing="ij"
    )
    pts_r = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1)
    w_r, _ = eval_w_and_grad(pts_r)
    rho_r = coeff.eval_points(pts_r) * w_r
    v_ref = (
        _eval_3d_box_potential_points(
            chk_pts[:, 0] / 0.5,
            chk_pts[:, 1] / 0.5,
            chk_pts[:, 2] / 0.5,
            1.0,
            box_order_ref,
            v_inv_r,
        )
        @ rho_r
    )
    err = v_lift - v_ref
    return {
        "domain": "cube_3d_[-0.5,0.5]^3",
        "n_surface_nodes": len(x_f),
        "n_volume_boxes": 0,
        "rel_err_vs_3d_box_ref": float(
            np.linalg.norm(err) / np.linalg.norm(v_ref)
        ),
        "max_err_vs_3d_box_ref": float(np.max(np.abs(err))),
        "eval_ms": round((time.perf_counter() - t0) * 1e3, 2),
    }

