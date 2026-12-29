# SPDX-License-Identifier: MIT
"""Variable-curvature 2D/3D normal-collar collapse and singular-RHS BVP."""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.special import roots_jacobi

from volumential.fmm.composite_ls_solver._kernels import (
    _eval_2d_box_potential_points,
    _get_gl,
)


def collar_cutoff_chi(u: np.ndarray | float) -> np.ndarray:
    """Smooth polynomial cutoff ``chi(u)`` on ``[0, 1]`` with ``chi(0) = 1``.

    Vanishes to third order at ``u = 1`` so the collar density blends smoothly
    into the interior bulk.
    """
    u_arr = np.asarray(u, dtype=np.float64)
    return ((1.0 - u_arr) ** 4) * (
        1.0 + 4.0 * u_arr + 10.0 * (u_arr**2) + 20.0 * (u_arr**3)
    )


@dataclass(frozen=True)
class Curve2DGeometry:
    """Smooth closed variable-curvature 2D boundary curve ``gamma(t)``."""

    name: str
    eval_fn: Callable[
        [np.ndarray],
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ],
    ]
    max_abs_curvature: float

    def check_collar_thickness(self, delta: float) -> None:
        """Enforce injectivity safety bound ``delta < 0.5 / max |kappa|``."""
        limit = 0.5 / self.max_abs_curvature
        if delta <= 0.0 or delta >= limit:
            raise ValueError(
                f"Collar thickness delta={delta:.6g} violates safety bound "
                f"0 < delta < 0.5 / max|kappa| = {limit:.6g} for {self.name}"
            )


def make_ellipse_2d(a: float = 1.5, b: float = 0.8) -> Curve2DGeometry:
    """Construct a 2D ellipse ``(a cos t, b sin t)`` with exact curvature."""

    def _eval(
        t: np.ndarray,
    ) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
    ]:
        ct, st = np.cos(t), np.sin(t)
        x = a * ct
        y = b * st
        xp = -a * st
        yp = b * ct
        xpp = -a * ct
        ypp = -b * st
        spd = np.hypot(xp, yp)
        nx = yp / spd
        ny = -xp / spd
        kappa = (xp * ypp - yp * xpp) / (spd**3)
        return x, y, spd, nx, ny, kappa

    max_k = max(a / (b * b), b / (a * a))
    return Curve2DGeometry(
        name=f"ellipse_2d_{a}x{b}", eval_fn=_eval, max_abs_curvature=max_k
    )


def make_starfish_2d(
    amp: float = 0.2,
    lobes: int = 3,
) -> Curve2DGeometry:
    """Construct a non-convex 2D starfish ``r(t) = 1 + amp cos(lobes * t)``."""

    def _eval(
        t: np.ndarray,
    ) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
    ]:
        r = 1.0 + amp * np.cos(lobes * t)
        rp = -amp * lobes * np.sin(lobes * t)
        rpp = -amp * (lobes**2) * np.cos(lobes * t)
        ct, st = np.cos(t), np.sin(t)
        x = r * ct
        y = r * st
        xp = rp * ct - r * st
        yp = rp * st + r * ct
        xpp = (rpp - r) * ct - 2.0 * rp * st
        ypp = (rpp - r) * st + 2.0 * rp * ct
        spd = np.hypot(xp, yp)
        nx = yp / spd
        ny = -xp / spd
        kappa = (xp * ypp - yp * xpp) / (spd**3)
        return x, y, spd, nx, ny, kappa

    t_scan = np.linspace(0.0, 2.0 * np.pi, 2048, endpoint=False)
    _, _, _, _, _, k_scan = _eval(t_scan)
    return Curve2DGeometry(
        name=f"starfish_2d_a{amp}_m{lobes}",
        eval_fn=_eval,
        max_abs_curvature=float(np.max(np.abs(k_scan))),
    )


@dataclass(frozen=True)
class Surface3DGeometry:
    """Smooth closed variable-curvature 3D surface with Weingarten curvatures."""

    name: str
    points: np.ndarray
    normals: np.ndarray
    area_weights: np.ndarray
    kappa1: np.ndarray
    kappa2: np.ndarray
    max_abs_curvature: float

    def check_collar_thickness(self, delta: float) -> None:
        """Enforce injectivity safety bound ``delta < 0.5 / max |kappa_i|``."""
        limit = 0.5 / self.max_abs_curvature
        if delta <= 0.0 or delta >= limit:
            raise ValueError(
                f"Collar thickness delta={delta:.6g} violates safety bound "
                f"0 < delta < 0.5 / max|kappa_i| = {limit:.6g} for {self.name}"
            )

    def collar_jacobian(self, d: np.ndarray) -> np.ndarray:
        """Exact Weingarten collar Jacobian ``(1 - k1 d)(1 - k2 d)``."""
        return (1.0 - self.kappa1[:, None] * d[None, :]) * (
            1.0 - self.kappa2[:, None] * d[None, :]
        )


def _weingarten_principal_curvatures(
    ru: np.ndarray,
    rv: np.ndarray,
    ruu: np.ndarray,
    ruv: np.ndarray,
    rvv: np.ndarray,
    outward_sign: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute outward normal, area element, and exact principal curvatures."""
    cross = np.cross(ru, rv) * outward_sign
    area_el = np.linalg.norm(cross, axis=-1)
    nrm = cross / np.maximum(area_el[:, None], 1e-300)

    e_f = np.sum(ru * ru, axis=-1)
    f_f = np.sum(ru * rv, axis=-1)
    g_f = np.sum(rv * rv, axis=-1)
    det_i = np.maximum(e_f * g_f - f_f * f_f, 1e-300)

    l_s = -np.sum(ruu * nrm, axis=-1)
    m_s = -np.sum(ruv * nrm, axis=-1)
    n_s = -np.sum(rvv * nrm, axis=-1)

    h_mean = 0.5 * (e_f * n_s - 2.0 * f_f * m_s + g_f * l_s) / det_i
    k_gauss = (l_s * n_s - m_s * m_s) / det_i
    disc = np.sqrt(np.maximum(h_mean * h_mean - k_gauss, 0.0))
    kappa1 = h_mean + disc
    kappa2 = h_mean - disc
    return nrm, area_el, kappa1, kappa2


def make_ellipsoid_3d(
    axes: tuple[float, float, float] = (1.0, 1.5, 2.5),
    *,
    n_theta: int = 32,
    n_phi: int = 64,
) -> Surface3DGeometry:
    """Build 3D ellipsoid surface with exact Weingarten principal curvatures."""
    a, b, c = axes
    xi_t, wi_t = _get_gl(n_theta)
    theta = 0.5 * np.pi * (xi_t + 1.0)
    w_th = 0.5 * np.pi * wi_t
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    dphi = 2.0 * np.pi / n_phi
    th_g, ph_g = np.meshgrid(theta, phi, indexing="ij")
    w_param = np.outer(w_th, np.full(n_phi, dphi)).ravel()
    th = th_g.ravel()
    ph = ph_g.ravel()

    st, ct = np.sin(th), np.cos(th)
    sp, cp = np.sin(ph), np.cos(ph)

    pts = np.stack([a * st * cp, b * st * sp, c * ct], axis=-1)
    r_th = np.stack([a * ct * cp, b * ct * sp, -c * st], axis=-1)
    r_ph = np.stack([-a * st * sp, b * st * cp, np.zeros_like(th)], axis=-1)
    r_tt = np.stack([-a * st * cp, -b * st * sp, -c * ct], axis=-1)
    r_tp = np.stack([-a * ct * sp, b * ct * cp, np.zeros_like(th)], axis=-1)
    r_pp = np.stack([-a * st * cp, -b * st * sp, np.zeros_like(th)], axis=-1)

    nrm, area_el, k1, k2 = _weingarten_principal_curvatures(
        r_th, r_ph, r_tt, r_tp, r_pp, outward_sign=1.0
    )
    # Exact continuous maximum principal curvature of an ellipsoid with
    # semi-axes (a, b, c) is max(a, b, c) / min(a, b, c)^2.
    max_k = float(max(a, b, c) / (min(a, b, c) ** 2))
    return Surface3DGeometry(
        name=f"ellipsoid_3d_{a}:{b}:{c}",
        points=pts,
        normals=nrm,
        area_weights=area_el * w_param,
        kappa1=k1,
        kappa2=k2,
        max_abs_curvature=max_k,
    )


def make_wavy_torus_3d(
    major_r: float = 2.0,
    minor_r: float = 0.65,
    wave_amp: float = 0.08,
    *,
    n_theta: int = 36,
    n_phi: int = 72,
) -> Surface3DGeometry:
    """Build 3D wavy torus with signed Gaussian curvature and Weingarten map."""
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    dth = 2.0 * np.pi / n_theta
    dph = 2.0 * np.pi / n_phi
    th_g, ph_g = np.meshgrid(theta, phi, indexing="ij")
    th = th_g.ravel()
    ph = ph_g.ravel()
    w_param = np.full(len(th), dth * dph, dtype=np.float64)

    c2t, s2t = np.cos(2.0 * th), np.sin(2.0 * th)
    c3p, s3p = np.cos(3.0 * ph), np.sin(3.0 * ph)
    rho = minor_r + wave_amp * c3p * c2t
    rho_t = -2.0 * wave_amp * c3p * s2t
    rho_p = -3.0 * wave_amp * s3p * c2t
    rho_tt = -4.0 * wave_amp * c3p * c2t
    rho_tp = 6.0 * wave_amp * s3p * s2t
    rho_pp = -9.0 * wave_amp * c3p * c2t

    ct, st = np.cos(th), np.sin(th)
    cp, sp = np.cos(ph), np.sin(ph)

    rc = major_r + rho * ct
    rc_t = rho_t * ct - rho * st
    rc_p = rho_p * ct
    rc_tt = rho_tt * ct - 2.0 * rho_t * st - rho * ct
    rc_tp = rho_tp * ct - rho_p * st
    rc_pp = rho_pp * ct

    z = rho * st
    z_t = rho_t * st + rho * ct
    z_p = rho_p * st
    z_tt = rho_tt * st + 2.0 * rho_t * ct - rho * st
    z_tp = rho_tp * st + rho_p * ct
    z_pp = rho_pp * st

    pts = np.stack([rc * cp, rc * sp, z], axis=-1)
    r_th = np.stack([rc_t * cp, rc_t * sp, z_t], axis=-1)
    r_ph = np.stack([rc_p * cp - rc * sp, rc_p * sp + rc * cp, z_p], axis=-1)
    r_tt = np.stack([rc_tt * cp, rc_tt * sp, z_tt], axis=-1)
    r_tp = np.stack(
        [rc_tp * cp - rc_t * sp, rc_tp * sp + rc_t * cp, z_tp], axis=-1
    )
    r_pp = np.stack(
        [
            rc_pp * cp - 2.0 * rc_p * sp - rc * cp,
            rc_pp * sp + 2.0 * rc_p * cp - rc * sp,
            z_pp,
        ],
        axis=-1,
    )

    nrm, area_el, k1, k2 = _weingarten_principal_curvatures(
        r_th, r_ph, r_tt, r_tp, r_pp, outward_sign=-1.0
    )
    max_k = float(max(np.max(np.abs(k1)), np.max(np.abs(k2))))
    return Surface3DGeometry(
        name="wavy_torus_3d",
        points=pts,
        normals=nrm,
        area_weights=area_el * w_param,
        kappa1=k1,
        kappa2=k2,
        max_abs_curvature=max_k,
    )


def evaluate_collar_potential_2d(
    curve: Curve2DGeometry,
    x_targets: np.ndarray,
    y_targets: np.ndarray,
    g_fn: Callable[[np.ndarray], np.ndarray],
    *,
    delta: float = 0.12,
    alpha: float = -0.5,
    n_normal: int = 16,
    n_surface: int = 160,
) -> np.ndarray:
    """Evaluate 2D collar potential via Gauss-Jacobi normal collapse.

    Collapses ``rho(x) = d(x)^alpha g(s) chi(d / delta)`` onto ``curve`` with
    exact curvature Jacobian ``J(s, d) = 1 - kappa(s) d`` and zero volume boxes.
    Valid for targets outside the collar (``d(x) > delta`` or exterior).
    """
    curve.check_collar_thickness(delta)
    t_s = np.linspace(0.0, 2.0 * np.pi, n_surface, endpoint=False)
    dt = 2.0 * np.pi / n_surface
    xb, yb, spd, nx, ny, kap = curve.eval_fn(t_s)

    xi_j, wi_j = roots_jacobi(n_normal, 0.0, alpha)
    d_nodes = 0.5 * delta * (1.0 + xi_j)
    w_d = ((0.5 * delta) ** (alpha + 1.0)) * wi_j

    xs = (xb[:, None] - d_nodes[None, :] * nx[:, None]).ravel()
    ys = (yb[:, None] - d_nodes[None, :] * ny[:, None]).ravel()
    jac = 1.0 - kap[:, None] * d_nodes[None, :]
    wts = (
        (spd * dt * g_fn(t_s))[:, None]
        * jac
        * (w_d * collar_cutoff_chi(d_nodes / delta))[None, :]
    ).ravel()

    dx = x_targets[:, None] - xs[None, :]
    dy = y_targets[:, None] - ys[None, :]
    g_kern = (-1.0 / (4.0 * np.pi)) * np.log(dx * dx + dy * dy)
    return g_kern @ wts


def evaluate_collar_potential_2d_on_boundary(
    curve: Curve2DGeometry,
    t_targets: np.ndarray,
    g_fn: Callable[[np.ndarray], np.ndarray],
    *,
    delta: float = 0.12,
    alpha: float = -0.5,
    n_normal: int = 16,
    n_near: int = 28,
    n_far_panels: int = 8,
    n_far_gl: int = 16,
) -> np.ndarray:
    """Evaluate 2D collar potential right on the singular boundary ``d = 0``.

    Vectorized over ``n_normal`` normal layers using polynomial grading
    ``d = delta u^4`` and split ``sinh``-clustered near + composite far
    tangential quadrature, reaching ``~1e-14`` with only 16 normal nodes.
    """
    curve.check_collar_thickness(delta)
    q_pow = 4
    xi_u, wi_u = _get_gl(n_normal)
    u_n = 0.5 * (xi_u + 1.0)
    w_u = 0.5 * wi_u
    d_nodes = delta * (u_n**q_pow)  # (N_d,)
    w_d = (
        (delta ** (alpha + 1.0))
        * q_pow
        * (u_n ** (q_pow * (alpha + 1.0) - 1.0))
        * w_u
        * collar_cutoff_chi(d_nodes / delta)
    )

    xi_n, wi_n = _get_gl(n_near)
    xi_f, wi_f = _get_gl(n_far_gl)
    t_win = 0.25

    # Precompute vectorized near-window sinh offsets for all d_nodes: (N_d, 2*n_near)
    eta_max = np.arcsinh(t_win / d_nodes)  # (N_d,)
    eta_grid = np.concatenate(
        [
            0.5 * eta_max[:, None] * (xi_n[None, :] - 1.0),
            0.5 * eta_max[:, None] * (xi_n[None, :] + 1.0),
        ],
        axis=1,
    )
    w_eta_grid = np.concatenate(
        [
            0.5 * eta_max[:, None] * wi_n[None, :],
            0.5 * eta_max[:, None] * wi_n[None, :],
        ],
        axis=1,
    )
    dt_near = d_nodes[:, None] * np.sinh(eta_grid)
    w_near_tot = d_nodes[:, None] * np.cosh(eta_grid) * w_eta_grid

    # Precompute relative far offsets in [t_win, 2*pi - t_win]
    edges_rel = np.linspace(t_win, 2.0 * np.pi - t_win, n_far_panels + 1)
    t_far_rel = np.concatenate(
        [
            0.5 * (a + b) + 0.5 * (b - a) * xi_f
            for a, b in itertools.pairwise(edges_rel)
        ]
    )
    w_far_rel = np.concatenate(
        [0.5 * (b - a) * wi_f for a, b in itertools.pairwise(edges_rel)]
    )

    x0_arr, y0_arr, _, _, _, _ = curve.eval_fn(t_targets)
    out = np.zeros(len(t_targets), dtype=np.float64)

    for idx_t, t0 in enumerate(t_targets):
        x0 = float(x0_arr[idx_t])
        y0 = float(y0_arr[idx_t])
        t0_f = float(t0)

        # Far part: vectorized over (N_d, N_far)
        t_far = t0_f + t_far_rel
        xbf, ybf, spdf, nxf, nyf, kapf = curve.eval_fn(t_far)
        gf_far = g_fn(t_far) * spdf * w_far_rel  # (N_far,)
        xf = xbf[None, :] - d_nodes[:, None] * nxf[None, :]
        yf = ybf[None, :] - d_nodes[:, None] * nyf[None, :]
        gf = (-1.0 / (4.0 * np.pi)) * np.log((x0 - xf) ** 2 + (y0 - yf) ** 2)
        val_far = np.sum(
            gf * (1.0 - d_nodes[:, None] * kapf[None, :]) * gf_far[None, :],
            axis=1,
        )

        # Near part: vectorized over (N_d, 2*n_near)
        t_n = t0_f + dt_near
        xbn, ybn, spdn, nxn, nyn, kapn = curve.eval_fn(t_n)
        xn = xbn - d_nodes[:, None] * nxn
        yn = ybn - d_nodes[:, None] * nyn
        gn = (-1.0 / (4.0 * np.pi)) * np.log((x0 - xn) ** 2 + (y0 - yn) ** 2)
        val_near = np.sum(
            gn
            * (1.0 - d_nodes[:, None] * kapn)
            * spdn
            * g_fn(t_n)
            * w_near_tot,
            axis=1,
        )

        out[idx_t] = float(np.dot(w_d, val_far + val_near))
    return out


def evaluate_collar_potential_3d(
    surface: Surface3DGeometry,
    targets: np.ndarray,
    g_vals: np.ndarray,
    *,
    delta: float = 0.10,
    alpha: float = -0.5,
    n_normal: int = 16,
) -> np.ndarray:
    """Evaluate 3D collar potential via Gauss-Jacobi + exact Weingarten Jacobian.

    Integrates ``rho(x) = d(x)^alpha g(s) chi(d / delta)`` over the inward
    normal collar of ``surface`` using ``n_normal`` Gauss-Jacobi normal nodes
    and exact Jacobian ``J(s, d) = (1 - kappa_1(s) d)(1 - kappa_2(s) d)``.
    """
    surface.check_collar_thickness(delta)
    xi_j, wi_j = roots_jacobi(n_normal, 0.0, alpha)
    d_nodes = 0.5 * delta * (1.0 + xi_j)
    w_d = ((0.5 * delta) ** (alpha + 1.0)) * wi_j * collar_cutoff_chi(
        d_nodes / delta
    )
    jac = surface.collar_jacobian(d_nodes)
    wts = (surface.area_weights * g_vals)[:, None] * jac * w_d[None, :]

    out = np.zeros(len(targets), dtype=np.float64)
    for j, dj in enumerate(d_nodes):
        pts_j = surface.points - float(dj) * surface.normals
        diff = targets[:, None, :] - pts_j[None, :, :]
        r = np.sqrt(np.sum(diff * diff, axis=-1))
        out += (1.0 / (4.0 * np.pi * r)) @ wts[:, j]
    return out


@dataclass(frozen=True)
class SingularRHSBVPResult:
    """Result summary for the curved-domain ``d^(-1/2)`` singular-RHS BVP."""

    domain: str
    alpha: float
    delta: float
    n_normal_nodes: int
    n_boundary_nodes: int
    n_volume_boxes: int
    box_order: int
    zero_volume_grading: bool
    rel_err_interior: float
    max_err_interior: float
    bdy_residual_max: float
    solve_ms: float


def solve_singular_rhs_poisson_bvp_2d(
    curve: Curve2DGeometry,
    *,
    delta: float = 0.12,
    alpha: float = -0.5,
    n_normal: int = 16,
    n_bdy: int = 160,
    box_n: int = 4,
    box_order: int = 10,
) -> SingularRHSBVPResult:
    """Solve ``-Delta u = d^(-1/2) g chi(d/delta) + f_smooth`` on a 2D curve.

    Decomposes ``u = V_collar + V_box[f_smooth] + D[sigma]`` with zero volume
    grading: ``V_collar`` collapses the ``d^(-1/2)`` boundary blow-up cusp onto
    ``partial Omega`` via ``n_normal`` normal nodes and exact curvature
    Jacobian ``1 - kappa(s) d``, ``V_box`` integrates the smooth bulk forcing
    on ``box_n x box_n`` uniform boxes, and ``D[sigma]`` enforces Dirichlet
    boundary conditions via a smooth periodic second-kind Nystrom BIE.
    """
    curve.check_collar_thickness(delta)
    t0 = time.perf_counter()

    def g_surf(t: np.ndarray) -> np.ndarray:
        return 1.0 + 0.35 * np.cos(2.0 * t) - 0.25 * np.sin(t)

    alp_g = 0.45

    def u_smooth_fn(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        dx = x - 0.15
        dy = y + 0.12
        return np.exp(-alp_g * (dx * dx + dy * dy)) + 0.25 * np.cos(
            0.9 * x - 0.7 * y
        )

    def f_smooth_fn(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        dx = x - 0.15
        dy = y + 0.12
        r2 = dx * dx + dy * dy
        g_val = np.exp(-alp_g * r2)
        neg_lap_g = -(4.0 * alp_g * alp_g * r2 - 4.0 * alp_g) * g_val
        neg_lap_c = (0.9 * 0.9 + 0.7 * 0.7) * 0.25 * np.cos(0.9 * x - 0.7 * y)
        return neg_lap_g + neg_lap_c

    def u_harm_fn(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return 0.4 * np.exp(0.35 * x) * np.cos(0.35 * y) + 0.3 * np.log(
            np.hypot(x - 2.8, y - 2.2)
        )

    t_bdy = np.linspace(0.0, 2.0 * np.pi, n_bdy, endpoint=False)
    dt_bdy = 2.0 * np.pi / n_bdy
    xb, yb, spd, nx, ny, kap = curve.eval_fn(t_bdy)
    lim = float(max(np.max(np.abs(xb)), np.max(np.abs(yb)))) + 0.25
    box_h = (2.0 * lim) / box_n
    half_h = 0.5 * box_h
    xi_b, wi_b = _get_gl(box_order)
    v_inv = np.linalg.inv(legvander(xi_b, box_order - 1))
    lx, ly = np.meshgrid(half_h * xi_b, half_h * xi_b, indexing="ij")
    w_loc = np.outer(half_h * wi_b, half_h * wi_b).ravel()

    box_centers = []
    rho_smooth_list = []
    for ix in range(box_n):
        for iy in range(box_n):
            cx = -lim + (ix + 0.5) * box_h
            cy = -lim + (iy + 0.5) * box_h
            box_centers.append((cx, cy))
            rho_smooth_list.append(
                f_smooth_fn(cx + lx.ravel(), cy + ly.ravel())
            )

    def _eval_v_box(xt: np.ndarray, yt: np.ndarray) -> np.ndarray:
        val = np.zeros(len(xt), dtype=np.float64)
        for (cx, cy), rho_b in zip(box_centers, rho_smooth_list, strict=True):
            xr = (xt - cx) / half_h
            yr = (yt - cy) / half_h
            near = (np.abs(xr) <= 2.5) & (np.abs(yr) <= 2.5)
            if np.any(near):
                mat_n = _eval_2d_box_potential_points(
                    xr[near], yr[near], box_h, box_order, v_inv
                )
                val[near] += mat_n @ rho_b
            far = ~near
            if np.any(far):
                dx_ = xt[far, None] - (cx + lx.ravel())[None, :]
                dy_ = yt[far, None] - (cy + ly.ravel())[None, :]
                val[far] += (
                    (-1.0 / (4.0 * np.pi))
                    * np.log(dx_ * dx_ + dy_ * dy_)
                    @ (w_loc * rho_b)
                )
        return val

    v_collar_bdy = evaluate_collar_potential_2d_on_boundary(
        curve, t_bdy, g_surf, delta=delta, alpha=alpha, n_normal=n_normal
    )
    v_box_bdy = _eval_v_box(xb, yb)

    v_collar_bdy_ref = evaluate_collar_potential_2d_on_boundary(
        curve,
        t_bdy,
        g_surf,
        delta=delta,
        alpha=alpha,
        n_normal=24,
        n_near=36,
        n_far_panels=12,
        n_far_gl=18,
    )
    bc_bdy = v_collar_bdy_ref + u_smooth_fn(xb, yb) + u_harm_fn(xb, yb)

    dx_b = xb[:, None] - xb[None, :]
    dy_b = yb[:, None] - yb[None, :]
    r2_b = dx_b * dx_b + dy_b * dy_b
    np.fill_diagonal(r2_b, 1.0)
    ds_b = spd * dt_bdy
    d_mat = (
        (1.0 / (2.0 * np.pi))
        * (dx_b * nx[None, :] + dy_b * ny[None, :])
        / r2_b
        * ds_b[None, :]
    )
    np.fill_diagonal(d_mat, (-kap / (4.0 * np.pi)) * ds_b)
    bie_rhs = bc_bdy - v_collar_bdy - v_box_bdy
    sigma = np.linalg.solve(-0.5 * np.eye(n_bdy) + d_mat, bie_rhs)
    bdy_res = float(
        np.max(np.abs((-0.5 * np.eye(n_bdy) + d_mat) @ sigma - bie_rhs))
    )
    solve_ms = (time.perf_counter() - t0) * 1e3

    chk_x = np.array([0.0, 0.25, -0.22, 0.15, -0.18, 0.30], dtype=np.float64)
    chk_y = np.array([0.0, 0.18, -0.20, -0.25, 0.22, -0.10], dtype=np.float64)

    v_collar_chk = evaluate_collar_potential_2d(
        curve,
        chk_x,
        chk_y,
        g_surf,
        delta=delta,
        alpha=alpha,
        n_normal=n_normal,
        n_surface=n_bdy,
    )
    v_box_chk = _eval_v_box(chk_x, chk_y)
    dxc = chk_x[:, None] - xb[None, :]
    dyc = chk_y[:, None] - yb[None, :]
    w_harm_chk = (
        (1.0 / (2.0 * np.pi))
        * (dxc * nx[None, :] + dyc * ny[None, :])
        / (dxc * dxc + dyc * dyc)
        * ds_b[None, :]
    ) @ sigma
    u_num = v_collar_chk + v_box_chk + w_harm_chk

    v_collar_ref_chk = evaluate_collar_potential_2d(
        curve,
        chk_x,
        chk_y,
        g_surf,
        delta=delta,
        alpha=alpha,
        n_normal=32,
        n_surface=2 * n_bdy,
    )
    u_exact = (
        v_collar_ref_chk + u_smooth_fn(chk_x, chk_y) + u_harm_fn(chk_x, chk_y)
    )
    err = u_num - u_exact

    return SingularRHSBVPResult(
        domain=curve.name,
        alpha=alpha,
        delta=delta,
        n_normal_nodes=n_normal,
        n_boundary_nodes=n_bdy,
        n_volume_boxes=box_n * box_n,
        box_order=box_order,
        zero_volume_grading=True,
        rel_err_interior=float(np.linalg.norm(err) / np.linalg.norm(u_exact)),
        max_err_interior=float(np.max(np.abs(err))),
        bdy_residual_max=bdy_res,
        solve_ms=solve_ms,
    )

