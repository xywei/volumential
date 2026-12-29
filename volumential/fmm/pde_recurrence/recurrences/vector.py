# SPDX-License-Identifier: MIT
"""Vector PDE recurrence evaluators: 2D/3D Stokes, 3D Navier, and 3D Maxwell."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from volumential.fmm.pde_recurrence.recurrences.bessel import (
    _quantize_param,
    _radial_l2_norms_bessel,
    reduced_spherical_bessel_j,
)
from volumential.fmm.pde_recurrence.recurrences.laplace import (
    _as_points,
    _default_radius,
    _laplace_3d_raw_cs,
    _laplace_3d_raw_grad,
    eval_laplace_2d,
    eval_laplace_3d,
)


# ---------------------------------------------------------------------------
# 8. Vector PDE Systems: 2D/3D Stokes, 3D Navier, 3D Maxwell
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StokesBasisEvaluation:
    """Evaluated Stokes velocity, pressure, and optional stress/traction."""

    velocity: np.ndarray
    pressure: np.ndarray
    stress: np.ndarray | None = None
    traction: np.ndarray | None = None


def eval_stokes_2d(
    pts: np.ndarray,
    order: int,
    *,
    viscosity: float = 1.0,
    radius: float | None = None,
    return_stress: bool = False,
    normals: np.ndarray | None = None,
) -> StokesBasisEvaluation:
    """Evaluate 2D Stokes (Goursat) regular basis satisfying
    :math:`\\mu\\Delta\\mathbf{u} - \\nabla q = 0` and
    :math:`\\nabla\\cdot\\mathbf{u} = 0` to machine precision.

    Combines:

    - Irrotational harmonic velocity modes :math:`\\mathbf{u} = \\nabla\\phi_n,
      q = 0` for :math:`n = 1 \\dots p + 1`,
    - Constant pressure mode :math:`\\mathbf{u} = \\mathbf{0}, q = 1`,
    - Pressure-driven modes :math:`\\mathbf{u} = \\frac{n+2}{4n(n+1)} r^2
      \\nabla p_n - \\frac{1}{2(n+1)}\\mathbf{x} p_n, q = \\mu p_n` for
      :math:`n = 1 \\dots p - 1`.
    """
    p = int(order)
    if p < 0:
        raise ValueError(f"order must be >= 0, got {order!r}")
    mu = float(viscosity)
    if mu <= 0.0:
        raise ValueError(f"viscosity must be > 0, got {viscosity!r}")
    xy = _as_points(pts, 2)
    r_sc = _default_radius(2, radius)
    n_pts = xy.shape[0]
    r2 = xy[:, 0] ** 2 + xy[:, 1] ** 2

    # Harmonic basis up to degree p + 1 with exact gradients & Hessians
    phi, grad_phi = eval_laplace_2d(xy, p + 1, radius=r_sc, return_grad=True)
    assert isinstance(phi, np.ndarray) and isinstance(grad_phi, np.ndarray)

    need_hess = return_stress or (normals is not None)
    if need_hess:
        hxx = eval_laplace_2d(xy, p + 1, radius=r_sc, deriv=(2, 0))
        hxy = eval_laplace_2d(xy, p + 1, radius=r_sc, deriv=(1, 1))
        hyy = eval_laplace_2d(xy, p + 1, radius=r_sc, deriv=(0, 2))
        assert (
            isinstance(hxx, np.ndarray)
            and isinstance(hxy, np.ndarray)
            and isinstance(hyy, np.ndarray)
        )
    else:
        hxx = hxy = hyy = None

    u_list: list[np.ndarray] = []
    q_list: list[np.ndarray] = []
    gu_list: list[np.ndarray] = []

    # 1. Irrotational harmonic modes: n = 1 .. p + 1 (indices 1 .. 2*(p+1))
    n_irrot = 2 * (p + 1)
    u_irrot = grad_phi[:, 1 : 1 + n_irrot, :] * r_sc
    q_irrot = np.zeros((n_pts, n_irrot), dtype=np.float64)
    u_list.append(u_irrot)
    q_list.append(q_irrot)
    if need_hess:
        assert hxx is not None and hxy is not None and hyy is not None
        gu_ir = np.empty((n_pts, n_irrot, 2, 2), dtype=np.float64)
        gu_ir[:, :, 0, 0] = hxx[:, 1 : 1 + n_irrot] * r_sc
        gu_ir[:, :, 0, 1] = hxy[:, 1 : 1 + n_irrot] * r_sc
        gu_ir[:, :, 1, 0] = hxy[:, 1 : 1 + n_irrot] * r_sc
        gu_ir[:, :, 1, 1] = hyy[:, 1 : 1 + n_irrot] * r_sc
        gu_list.append(gu_ir)

    # 2. Constant pressure mode (u = 0, q = 1)
    u_list.append(np.zeros((n_pts, 1, 2), dtype=np.float64))
    q_list.append(np.full((n_pts, 1), mu / math.sqrt(math.pi), dtype=np.float64))
    if need_hess:
        gu_list.append(np.zeros((n_pts, 1, 2, 2), dtype=np.float64))

    # 3. Pressure-driven modes: n = 1 .. p - 1
    for n in range(1, p):
        sl = slice(2 * n - 1, 2 * n + 1)
        alpha = float(n + 2) / float(4 * n * (n + 1))
        beta = -1.0 / float(2 * (n + 1))
        pn = phi[:, sl]
        gpn = grad_phi[:, sl, :]
        # Scale by 1 / r_sc so velocity is O(1) on B_R^2
        sc = 1.0 / r_sc
        un = sc * (
            alpha * r2[:, None, None] * gpn + beta * pn[:, :, None] * xy[:, None, :]
        )
        qn = (sc * mu) * pn
        u_list.append(un)
        q_list.append(qn)
        if need_hess:
            assert hxx is not None and hxy is not None and hyy is not None
            # d_j u_i = sc * (alpha*(2 x_j d_i p + r^2 d_i d_j p)
            #                 + beta*(delta_ij p + x_i d_j p))
            gu = np.empty((n_pts, 2, 2, 2), dtype=np.float64)
            hess_n = np.stack(
                [
                    np.stack([hxx[:, sl], hxy[:, sl]], axis=-1),
                    np.stack([hxy[:, sl], hyy[:, sl]], axis=-1),
                ],
                axis=-2,
            )  # (N, 2, 2, 2)
            for i in range(2):
                for j in range(2):
                    dij = 1.0 if i == j else 0.0
                    gu[:, :, i, j] = sc * (
                        alpha
                        * (
                            2.0 * xy[:, j : j + 1] * gpn[:, :, i]
                            + r2[:, None] * hess_n[:, :, i, j]
                        )
                        + beta * (dij * pn + xy[:, i : i + 1] * gpn[:, :, j])
                    )
            gu_list.append(gu)

    vel = np.concatenate(u_list, axis=1)
    pres = np.concatenate(q_list, axis=1)

    stress: np.ndarray | None = None
    traction: np.ndarray | None = None
    if need_hess:
        grad_u = np.concatenate(gu_list, axis=1)
        stress = mu * (grad_u + np.swapaxes(grad_u, -1, -2))
        stress[:, :, 0, 0] -= pres
        stress[:, :, 1, 1] -= pres
        if normals is not None:
            n_arr = _as_points(normals, 2)
            traction = np.einsum("nmij,nj->nmi", stress, n_arr)

    return StokesBasisEvaluation(
        velocity=vel,
        pressure=pres,
        stress=stress if return_stress else None,
        traction=traction,
    )


def eval_stokes_3d(
    pts: np.ndarray,
    order: int,
    *,
    viscosity: float = 1.0,
    radius: float | None = None,
    return_stress: bool = False,
    normals: np.ndarray | None = None,
) -> StokesBasisEvaluation:
    """Evaluate 3D Stokes Lamb 3-potential regular basis satisfying
    :math:`\\mu\\Delta\\mathbf{u} - \\nabla q = 0` and
    :math:`\\nabla\\cdot\\mathbf{u} = 0` to machine precision.

    Combines Lamb's three scalar solid-harmonic potentials:

    1. Irrotational :math:`\\mathbf{u} = \\nabla\\Phi_n, q = 0`
       (:math:`n=1\\dots p+1`).
    2. Toroidal :math:`\\mathbf{u} = \\mathbf{x}\\times\\nabla\\chi_n, q = 0`
       (:math:`n=1\\dots p`).
    3. Poloidal / pressure-driven (:math:`n=1\\dots p-1`, plus constant pressure
       :math:`n=0`):
       :math:`\\mathbf{u} = \\frac{n+3}{2(n+1)(2n+3)} r^2\\nabla p_n -
       \\frac{n}{(n+1)(2n+3)}\\mathbf{x} p_n, q = \\mu p_n`.
    """
    p = int(order)
    if p < 0:
        raise ValueError(f"order must be >= 0, got {order!r}")
    mu = float(viscosity)
    if mu <= 0.0:
        raise ValueError(f"viscosity must be > 0, got {viscosity!r}")
    xyz = _as_points(pts, 3)
    r_sc = _default_radius(3, radius)
    n_pts = xyz.shape[0]
    r2 = np.sum(xyz * xyz, axis=1)

    phi, grad_phi = eval_laplace_3d(xyz, p + 1, radius=r_sc, return_grad=True)
    assert isinstance(phi, np.ndarray) and isinstance(grad_phi, np.ndarray)

    need_hess = return_stress or (normals is not None)
    hess_phi: np.ndarray | None = None
    if need_hess:
        # Compute all 6 unique second derivatives of scalar harmonic basis
        d_pairs = [(2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2)]
        d2 = [eval_laplace_3d(xyz, p + 1, radius=r_sc, deriv=dp) for dp in d_pairs]
        h_xx, h_xy, h_xz, h_yy, h_yz, h_zz = d2
        hess_phi = np.empty((n_pts, phi.shape[1], 3, 3), dtype=np.float64)
        hess_phi[:, :, 0, 0] = h_xx
        hess_phi[:, :, 0, 1] = h_xy
        hess_phi[:, :, 1, 0] = h_xy
        hess_phi[:, :, 0, 2] = h_xz
        hess_phi[:, :, 2, 0] = h_xz
        hess_phi[:, :, 1, 1] = h_yy
        hess_phi[:, :, 1, 2] = h_yz
        hess_phi[:, :, 2, 1] = h_yz
        hess_phi[:, :, 2, 2] = h_zz

    u_list: list[np.ndarray] = []
    q_list: list[np.ndarray] = []
    gu_list: list[np.ndarray] = []

    # 1. Irrotational harmonic modes: n = 1 .. p + 1 (indices 1 .. (p+2)^2 - 1)
    n_irrot = (p + 2) * (p + 2) - 1
    u_list.append(grad_phi[:, 1 : 1 + n_irrot, :] * r_sc)
    q_list.append(np.zeros((n_pts, n_irrot), dtype=np.float64))
    if need_hess:
        assert hess_phi is not None
        gu_list.append(hess_phi[:, 1 : 1 + n_irrot, :, :] * r_sc)

    # 2. Toroidal modes: u = x cross grad(chi_n), n = 1 .. p
    if p >= 1:
        n_tor = (p + 1) * (p + 1) - 1
        g_chi = grad_phi[:, 1 : 1 + n_tor, :]
        x_bc = np.broadcast_to(xyz[:, None, :], g_chi.shape)
        u_tor = np.cross(x_bc, g_chi, axis=-1)
        u_list.append(u_tor)
        q_list.append(np.zeros((n_pts, n_tor), dtype=np.float64))
        if need_hess:
            assert hess_phi is not None
            h_chi = hess_phi[:, 1 : 1 + n_tor, :, :]
            # d_j (x x grad chi)_i = (e_j x grad chi)_i + (x x grad(d_j chi))_i
            gu_tor = np.empty((n_pts, n_tor, 3, 3), dtype=np.float64)
            eye3 = np.eye(3, dtype=np.float64)
            for j in range(3):
                ej = np.broadcast_to(eye3[j][None, None, :], g_chi.shape)
                gu_tor[:, :, :, j] = np.cross(ej, g_chi, axis=-1) + np.cross(
                    x_bc, h_chi[:, :, :, j], axis=-1
                )
            gu_list.append(gu_tor)

    # 3. Constant pressure mode (n = 0)
    u_list.append(np.zeros((n_pts, 1, 3), dtype=np.float64))
    q_list.append(
        np.full((n_pts, 1), mu * math.sqrt(3.0 / (4.0 * math.pi)), dtype=np.float64)
    )
    if need_hess:
        gu_list.append(np.zeros((n_pts, 1, 3, 3), dtype=np.float64))

    # 4. Poloidal / pressure-driven modes: n = 1 .. p - 1
    sc = 1.0 / r_sc
    for n in range(1, p):
        sl = slice(n * n, (n + 1) * (n + 1))
        m_cnt = 2 * n + 1
        alpha = float(n + 3) / float(2 * (n + 1) * (2 * n + 3))
        beta = -float(n) / float((n + 1) * (2 * n + 3))
        pn = phi[:, sl]
        gpn = grad_phi[:, sl, :]
        un = sc * (
            alpha * r2[:, None, None] * gpn + beta * pn[:, :, None] * xyz[:, None, :]
        )
        u_list.append(un)
        q_list.append((sc * mu) * pn)
        if need_hess:
            assert hess_phi is not None
            hpn = hess_phi[:, sl, :, :]
            gu = np.empty((n_pts, m_cnt, 3, 3), dtype=np.float64)
            for i in range(3):
                for j in range(3):
                    dij = 1.0 if i == j else 0.0
                    gu[:, :, i, j] = sc * (
                        alpha
                        * (
                            2.0 * xyz[:, j : j + 1] * gpn[:, :, i]
                            + r2[:, None] * hpn[:, :, i, j]
                        )
                        + beta * (dij * pn + xyz[:, i : i + 1] * gpn[:, :, j])
                    )
            gu_list.append(gu)

    vel = np.concatenate(u_list, axis=1)
    pres = np.concatenate(q_list, axis=1)

    stress: np.ndarray | None = None
    traction: np.ndarray | None = None
    if need_hess:
        grad_u = np.concatenate(gu_list, axis=1)
        stress = mu * (grad_u + np.swapaxes(grad_u, -1, -2))
        stress[:, :, 0, 0] -= pres
        stress[:, :, 1, 1] -= pres
        stress[:, :, 2, 2] -= pres
        if normals is not None:
            n_arr = _as_points(normals, 3)
            traction = np.einsum("nmij,nj->nmi", stress, n_arr)

    return StokesBasisEvaluation(
        velocity=vel,
        pressure=pres,
        stress=stress if return_stress else None,
        traction=traction,
    )


def eval_navier_3d(
    pts: np.ndarray,
    order: int,
    *,
    poisson_ratio: float = 0.25,
    radius: float | None = None,
) -> np.ndarray:
    """Evaluate 3D Navier linear elasticity regular basis satisfying
    :math:`\\mu\\Delta\\mathbf{u} +
    (\\lambda + \\mu)\\nabla(\\nabla\\cdot\\mathbf{u}) = 0` with Poisson ratio
    :math:`\\nu = \\frac{\\lambda}{2(\\lambda+\\mu)}`.

    Uses the exact 3-potential Papkovich--Neuber / Lamb representation built
    from scalar 3D solid harmonics; returns displacement array of shape
    ``(N, M, 3)``.
    """
    p = int(order)
    if p < 0:
        raise ValueError(f"order must be >= 0, got {order!r}")
    nu = float(poisson_ratio)
    if not (-1.0 < nu < 0.5):
        raise ValueError(f"poisson_ratio must lie in (-1, 0.5), got {nu!r}")
    xyz = _as_points(pts, 3)
    r_sc = _default_radius(3, radius)
    r2 = np.sum(xyz * xyz, axis=1)

    phi, grad_phi = eval_laplace_3d(xyz, p + 1, radius=r_sc, return_grad=True)
    assert isinstance(phi, np.ndarray) and isinstance(grad_phi, np.ndarray)

    blocks: list[np.ndarray] = []

    # 1. Harmonic irrotational: u = grad(Phi_n), n = 1 .. p + 1
    n_irrot = (p + 2) * (p + 2) - 1
    blocks.append(grad_phi[:, 1 : 1 + n_irrot, :] * r_sc)

    # 2. Harmonic toroidal: u = x cross grad(chi_n), n = 1 .. p
    if p >= 1:
        n_tor = (p + 1) * (p + 1) - 1
        g_chi = grad_phi[:, 1 : 1 + n_tor, :]
        blocks.append(
            np.cross(np.broadcast_to(xyz[:, None, :], g_chi.shape), g_chi, axis=-1)
        )

    # 3. Dilatational n = 0 radial expansion mode: u = x / R
    if p >= 1:
        blocks.append((xyz / r_sc)[:, None, :])

    # 4. Dilatational Papkovich-Neuber / Lamb modes: n = 1 .. p - 1
    # alpha * r^2 * grad(psi_n) + beta * x * psi_n with
    # [6n + 2 - 4*nu*(2n+1)] alpha + [n + 5 - 4*nu] beta = 0
    sc = 1.0 / r_sc
    for n in range(1, p):
        sl = slice(n * n, (n + 1) * (n + 1))
        denom = float(n + 5) - 4.0 * nu
        alpha = -1.0
        beta = (float(6 * n + 2) - 4.0 * nu * float(2 * n + 1)) / denom
        norm_c = sc / max(1.0, abs(beta))
        psi_n = phi[:, sl]
        g_psi = grad_phi[:, sl, :]
        un = norm_c * (
            alpha * r2[:, None, None] * g_psi
            + beta * psi_n[:, :, None] * xyz[:, None, :]
        )
        blocks.append(un)

    return np.concatenate(blocks, axis=1)


def eval_maxwell_3d(
    pts: np.ndarray,
    order: int,
    k: float,
    *,
    radius: float | None = None,
) -> np.ndarray:
    """Evaluate 3D time-harmonic Maxwell Debye regular vector wave basis
    :math:`\\mathbf{M}_{n,m}, \\mathbf{N}_{n,m}` (:math:`n = 1 \\dots \\text{order}`)
    satisfying :math:`\\nabla\\times\\nabla\\times\\mathbf{E} - k^2\\mathbf{E} = 0`
    and :math:`\\nabla\\cdot\\mathbf{E} = 0` to machine precision.

    Uses exact singularity-free Cartesian formulas built from reduced spherical
    Bessel functions :math:`f_n(kr)` and real solid harmonics :math:`H_n^m`.
    Returns electric-field basis of shape ``(N, 2 * ((order + 1)^2 - 1), 3)``.
    """
    p = int(order)
    if p < 1:
        raise ValueError(f"Maxwell Debye basis requires order >= 1, got {order!r}")
    k_val = float(k)
    if k_val < 0.0:
        raise ValueError(f"Maxwell wavenumber k must be >= 0, got {k!r}")
    xyz = _as_points(pts, 3)
    r_sc = _default_radius(3, radius)
    inv_r = 1.0 / r_sc
    xh = xyz[:, 0] * inv_r
    yh = xyz[:, 1] * inv_r
    zh = xyz[:, 2] * inv_r
    r2 = np.sum(xyz * xyz, axis=1)
    r_phys = np.sqrt(r2)
    z = k_val * r_phys
    k2 = k_val * k_val

    fn = reduced_spherical_bessel_j(p + 1, z)
    rad_norms = _radial_l2_norms_bessel(
        3, p, "helmholtz", _quantize_param(k_val * r_sc)
    )
    raw = _laplace_3d_raw_cs(xh, yh, zh, p)
    grad_raw = _laplace_3d_raw_grad(raw, p, inv_r)

    n_modes_nz = (p + 1) * (p + 1) - 1
    mode_w = np.empty(n_modes_nz, dtype=np.float64)
    mode_deg = np.empty(n_modes_nz, dtype=np.int32)
    for n in range(1, p + 1):
        # Include 1/sqrt(n*(n+1)) angular VSH normalization
        vsh_sc = 1.0 / (math.sqrt(float(n * (n + 1))) * rad_norms[n])
        w0 = math.sqrt((2.0 * n + 1.0) / (4.0 * math.pi)) * vsh_sc
        wm = math.sqrt((2.0 * n + 1.0) / (2.0 * math.pi)) * vsh_sc
        off = n * n - 1
        mode_w[off + n] = w0
        mode_deg[off + n] = n
        for m in range(1, n + 1):
            mode_w[off + n + m] = wm
            mode_w[off + n - m] = wm
            mode_deg[off + n + m] = n
            mode_deg[off + n - m] = n

    raw_nz = raw[:, 1:]
    grad_nz = grad_raw[:, 1:, :]
    fn_m = fn[:, mode_deg]
    fn1_m = fn[:, mode_deg + 1]
    deg_f = mode_deg.astype(np.float64)

    # TE mode: M_{n,m} = -f_n(kr) * (x cross grad(H_n^m))
    x_bc = np.broadcast_to(xyz[:, None, :], grad_nz.shape)
    m_modes = (-(fn_m * mode_w[None, :]))[:, :, None] * np.cross(
        x_bc, grad_nz, axis=-1
    )

    # TM mode: N_tilde_{n,m} = curl(M_{n,m}) (smooth as k -> 0):
    # [(n+1) f_n - (k^2 r^2 / (2n+3)) f_{n+1}] grad(H_n)
    #   + (n k^2 / (2n+3)) f_{n+1} x H_n
    # Scale by R so M and N have comparable O(1) norms on B_R^3
    denom = 2.0 * deg_f[None, :] + 3.0
    coef_g = (deg_f[None, :] + 1.0) * fn_m - (k2 * r2[:, None] / denom) * fn1_m
    coef_x = (deg_f[None, :] * k2 / denom) * fn1_m
    n_modes = (
        (coef_g[:, :, None] * grad_nz)
        + (coef_x * raw_nz)[:, :, None] * xyz[:, None, :]
    ) * (r_sc * mode_w[None, :, None])

    return np.concatenate([m_modes, n_modes], axis=1)


