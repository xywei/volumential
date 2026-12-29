# SPDX-License-Identifier: MIT
"""Reference polar/sinh quadrature tables, upsampling, and order selection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.compressed_bbq import (
    IntrinsicPatchSurface,
    eval_bbq_regular_basis,
    eval_intrinsic_patch_chart_batched,
)


@dataclass(frozen=True)
class _SelfPolarSinhTable:
    """Geometry-independent reference-square 1D polar-sinh tables for order ``q``."""

    quad_order: int
    n_rad: int
    n_ang: int
    psi_panel_width: float
    n_tris: int
    tri_tgt_node: np.ndarray
    tri_is_u_perp: np.ndarray
    tri_n_rad: np.ndarray
    tri_n_psi: np.ndarray
    tri_lp_off: np.ndarray
    tri_lpar_off: np.ndarray
    tri_w_off: np.ndarray
    all_l_perp: np.ndarray
    all_d_perp: np.ndarray
    all_l_par: np.ndarray
    all_d_par: np.ndarray
    all_w_tri: np.ndarray
    total_quad_pts_per_panel: int


@lru_cache(maxsize=32)
def _cached_bary_diff_1d(
    nodes_bytes: bytes, q: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cached ``(gl_x, bary_w, diff_mat)`` for 1D Lagrange interpolation."""
    x = np.frombuffer(nodes_bytes, dtype=np.float64).copy()
    diff = x[:, None] - x[None, :]
    np.fill_diagonal(diff, 1.0)
    bw = np.ascontiguousarray(1.0 / np.prod(diff, axis=1), dtype=np.float64)
    d_nod = (bw[None, :] / bw[:, None]) / diff
    np.fill_diagonal(d_nod, 0.0)
    np.fill_diagonal(d_nod, -np.sum(d_nod, axis=1))
    return x, bw, np.ascontiguousarray(d_nod, dtype=np.float64)


def _lagrange_1d_val_deriv_safe(
    src_nodes: np.ndarray, eval_pts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute cancellation-free 1D barycentric Lagrange values and derivatives.

    Evaluates derivatives via ``D(t) = L(t) @ D_nodal``, avoiding catastrophic
    ``1 / (t - x_j)`` cancellation near interpolation nodes.
    """
    x_in = np.ascontiguousarray(src_nodes, dtype=np.float64)
    x, bw, d_nod = _cached_bary_diff_1d(x_in.tobytes(), len(x_in))
    t = np.asarray(eval_pts, dtype=np.float64).ravel()
    if t.size == 0:
        q = x.size
        return np.empty((0, q), dtype=np.float64), np.empty((0, q), dtype=np.float64)

    dt = t[:, None] - x[None, :]
    ex = np.abs(dt) < 1e-14
    safe = np.where(ex, 1.0, dt)
    w_over_dt = bw[None, :] / safe
    s0 = np.sum(w_over_dt, axis=1, keepdims=True)
    l_mat = w_over_dt / s0

    er = np.any(ex, axis=1)
    if np.any(er):
        l_mat[er] = ex[er].astype(np.float64)

    d_mat = l_mat @ d_nod
    return (
        np.ascontiguousarray(l_mat, dtype=np.float64),
        np.ascontiguousarray(d_mat, dtype=np.float64),
    )


@lru_cache(maxsize=32)
def _build_self_polar_sinh_table(
    quad_order: int,
    n_rad: int,
    n_ang: int,
    psi_panel_width: float,
) -> _SelfPolarSinhTable:
    """Build cached geometry-independent 1D polar-sinh tables on ``[-1, 1]^2``."""
    q = int(quad_order)
    gl_x, _ = leggauss(q)
    gu, gv = np.meshgrid(gl_x, gl_x, indexing="ij")
    u_ref = gu.ravel()
    v_ref = gv.ravel()
    n_b = q * q

    ga, gwa = leggauss(n_ang)
    gr, gwr = leggauss(n_rad)
    t_rad = 0.5 * (gr + 1.0)
    wt_rad = 0.5 * gwr

    tri_tgt: list[int] = []
    tri_u: list[int] = []
    tri_nr: list[int] = []
    tri_np: list[int] = []
    perp_pts_list: list[np.ndarray] = []
    par_pts_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    lp_offs: list[int] = []
    lpar_offs: list[int] = []
    w_offs: list[int] = []

    lp_pos = 0
    lpar_pos = 0
    w_pos = 0
    total_q = 0

    for a in range(n_b):
        u0 = float(u_ref[a])
        v0 = float(v_ref[a])
        tri_specs = (
            (1.0 - u0, 1.0, v0, True),
            (1.0 + u0, -1.0, v0, True),
            (1.0 - v0, 1.0, u0, False),
            (1.0 + v0, -1.0, u0, False),
        )
        for h_perp, sign_perp, par0, is_u_perp in tri_specs:
            if h_perp <= 1e-12:
                continue
            p_min = math.asinh((-1.0 - par0) / h_perp)
            p_max = math.asinh((1.0 - par0) / h_perp)
            if p_min < -0.25 and p_max > 0.25:
                n_lo = max(1, math.ceil(-p_min / psi_panel_width))
                n_hi = max(1, math.ceil(p_max / psi_panel_width))
                cuts = list(np.linspace(p_min, 0.0, n_lo + 1))[:-1] + list(
                    np.linspace(0.0, p_max, n_hi + 1)
                )
            else:
                n_a = max(1, math.ceil((p_max - p_min) / psi_panel_width))
                cuts = list(np.linspace(p_min, p_max, n_a + 1))
            psi = np.concatenate(
                [
                    0.5 * (cuts[k] + cuts[k + 1])
                    + 0.5 * (cuts[k + 1] - cuts[k]) * ga
                    for k in range(len(cuts) - 1)
                ]
            )
            w_psi = np.concatenate(
                [0.5 * (cuts[k + 1] - cuts[k]) * gwa for k in range(len(cuts) - 1)]
            )
            n_psi = len(psi)
            ch = np.cosh(psi)
            sh = np.sinh(psi)

            perp_1d = (u0 if is_u_perp else v0) + t_rad * (sign_perp * h_perp)
            par_2d = par0 + t_rad[:, None] * (h_perp * sh[None, :])
            w_tri = (t_rad * wt_rad)[:, None] * (h_perp * h_perp * ch * w_psi)[
                None, :
            ]

            tri_tgt.append(a)
            tri_u.append(1 if is_u_perp else 0)
            tri_nr.append(n_rad)
            tri_np.append(n_psi)
            lp_offs.append(lp_pos)
            lpar_offs.append(lpar_pos)
            w_offs.append(w_pos)

            perp_pts_list.append(perp_1d)
            par_pts_list.append(par_2d.ravel())
            w_f = np.ascontiguousarray(w_tri.ravel(), dtype=np.float64)
            w_list.append(w_f)

            lp_pos += n_rad * q
            lpar_pos += n_rad * n_psi * q
            w_pos += w_f.size
            total_q += n_rad * n_psi

    # Two batched cancellation-free Lagrange evaluations instead of 2*n_tris calls
    all_l_perp, all_d_perp = _lagrange_1d_val_deriv_safe(
        gl_x, np.concatenate(perp_pts_list)
    )
    all_l_par, all_d_par = _lagrange_1d_val_deriv_safe(
        gl_x, np.concatenate(par_pts_list)
    )

    return _SelfPolarSinhTable(
        quad_order=q,
        n_rad=n_rad,
        n_ang=n_ang,
        psi_panel_width=psi_panel_width,
        n_tris=len(tri_tgt),
        tri_tgt_node=np.ascontiguousarray(tri_tgt, dtype=np.int32),
        tri_is_u_perp=np.ascontiguousarray(tri_u, dtype=np.int32),
        tri_n_rad=np.ascontiguousarray(tri_nr, dtype=np.int32),
        tri_n_psi=np.ascontiguousarray(tri_np, dtype=np.int32),
        tri_lp_off=np.ascontiguousarray(lp_offs, dtype=np.int64),
        tri_lpar_off=np.ascontiguousarray(lpar_offs, dtype=np.int64),
        tri_w_off=np.ascontiguousarray(w_offs, dtype=np.int64),
        all_l_perp=np.ascontiguousarray(all_l_perp.ravel(), dtype=np.float64),
        all_d_perp=np.ascontiguousarray(all_d_perp.ravel(), dtype=np.float64),
        all_l_par=np.ascontiguousarray(all_l_par.ravel(), dtype=np.float64),
        all_d_par=np.ascontiguousarray(all_d_par.ravel(), dtype=np.float64),
        all_w_tri=np.ascontiguousarray(np.concatenate(w_list), dtype=np.float64),
        total_quad_pts_per_panel=int(total_q),
    )


def _barycentric_weights_1d(gl_x: np.ndarray) -> np.ndarray:
    """Return barycentric interpolation weights for 1D Gauss--Legendre nodes."""
    diff = gl_x[:, None] - gl_x[None, :]
    np.fill_diagonal(diff, 1.0)
    return np.ascontiguousarray(1.0 / np.prod(diff, axis=1), dtype=np.float64)


def _gl_sphere_quadrature(n_theta: int) -> tuple[np.ndarray, np.ndarray]:
    """Return exact Gauss--Legendre x equispaced unit-sphere nodes and weights."""
    mu, wmu = leggauss(n_theta)
    st = np.sqrt(np.maximum(0.0, 1.0 - mu * mu))
    n_phi = 2 * n_theta
    phi = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False, dtype=np.float64)
    w_phi = 2.0 * math.pi / float(n_phi)
    pts = np.stack(
        [
            (st[:, None] * np.cos(phi)[None, :]).ravel(),
            (st[:, None] * np.sin(phi)[None, :]).ravel(),
            np.broadcast_to(mu[:, None], (n_theta, n_phi)).ravel(),
        ],
        axis=-1,
    )
    wts = np.broadcast_to(wmu[:, None] * w_phi, (n_theta, n_phi)).ravel()
    return (
        np.ascontiguousarray(pts, dtype=np.float64),
        np.ascontiguousarray(wts, dtype=np.float64),
    )


@lru_cache(maxsize=32)
def _cached_check_sphere_basis(
    order_fmm: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cached ``(chk_dirs, chk_wts, y_chk_T)`` for spherical check grids."""
    dirs, wts = _gl_sphere_quadrature(int(order_fmm) + 1)
    y_chk, _ = eval_bbq_regular_basis(
        dirs, 1.0, int(order_fmm), family="laplace", param=0.0
    )
    y_chk_t = np.ascontiguousarray(y_chk.T, dtype=np.float64)
    return dirs, wts, y_chk_t


def _build_panel_upsampling_geometry(
    surface: IntrinsicPatchSurface, q_up: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(l_1d, up_nodes, up_normals, up_weights)`` for order ``q_up``."""
    xu, wu = leggauss(q_up)
    gu, gv = np.meshgrid(xu, xu, indexing="ij")
    lu_1d, _du_1d = _lagrange_1d_val_deriv_safe(surface.gl_x, xu)
    lu_2d, du_2d = _lagrange_1d_val_deriv_safe(surface.gl_x, gu.ravel())
    lv_2d, dv_2d = _lagrange_1d_val_deriv_safe(surface.gl_x, gv.ravel())
    p_grid = surface.panel_nodes.reshape(
        surface.n_panels, surface.quad_order, surface.quad_order, 3
    )
    coords, nrms, jac = eval_intrinsic_patch_chart_batched(
        p_grid, lu_2d, du_2d, lv_2d, dv_2d
    )
    w2d = (wu[:, None] * wu[None, :]).ravel()
    wts = jac * w2d[None, :]
    return (
        np.ascontiguousarray(lu_1d, dtype=np.float64),
        np.ascontiguousarray(coords, dtype=np.float64),
        np.ascontiguousarray(nrms, dtype=np.float64),
        np.ascontiguousarray(wts, dtype=np.float64),
    )


def _select_quadrature_params(
    surface: IntrinsicPatchSurface, tol: float
) -> tuple[int, int, float, int, float, float, float]:
    """Return ``(n_rad, n_ang, psi_pw, n_sinh, sinh_pw, d_sinh_cut, d_mid_cut)``."""
    q = surface.quad_order
    aniso = surface.metric_anisotropy
    if tol <= 5e-10:
        n_rad, n_ang, n_sinh, sinh_pw = max(11, q + 1), 12, max(11, q), 1.95
        d_sinh_cut = 0.70
        d_mid_cut = 1.65 if q <= 8 else 1.40
    elif tol <= 5e-8:
        n_rad, n_ang, n_sinh, sinh_pw = max(10, q + 1), 12, max(10, q), 2.05
        d_sinh_cut = 0.65
        d_mid_cut = 1.55 if q <= 8 else 1.30
    else:
        n_rad, n_ang, n_sinh, sinh_pw = max(9, q), 9, max(9, q - 1), 2.4
        d_sinh_cut = 0.45
        d_mid_cut = 1.15
    psi_pw = min(2.3, max(1.0, 3.0 / max(aniso, 1.0)))
    if aniso > 2.0:
        n_ang = max(n_ang, 14)
        sinh_pw = min(sinh_pw, 1.75 if aniso > 2.6 else 1.95)
    return n_rad, n_ang, psi_pw, n_sinh, sinh_pw, d_sinh_cut, d_mid_cut


def _select_ball_order(tol: float) -> int:
    """Select spherical-harmonic/Bessel local-ball order for ``tol``."""
    if tol <= 2e-9:
        return 14
    if tol <= 5e-8:
        return 12
    return 10
