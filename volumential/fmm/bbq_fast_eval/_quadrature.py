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
from volumential.fmm.compressed_bbq.compression import _psi_rule
from volumential.fmm.compressed_bbq.geometry import lagrange_1d_val_deriv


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
    """Compute cancellation-free 1D barycentric Lagrange values and derivatives."""
    x_in = np.ascontiguousarray(src_nodes, dtype=np.float64)
    t = np.asarray(eval_pts, dtype=np.float64).ravel()
    if t.size == 0:
        q = x_in.size
        return np.empty((0, q), dtype=np.float64), np.empty((0, q), dtype=np.float64)
    l_mat, d_mat = lagrange_1d_val_deriv(x_in, t)
    return (
        np.ascontiguousarray(l_mat, dtype=np.float64),
        np.ascontiguousarray(d_mat, dtype=np.float64),
    )


def _barycentric_weights_1d(gl_x: np.ndarray) -> np.ndarray:
    """Return barycentric interpolation weights for 1D Gauss--Legendre nodes."""
    x_in = np.ascontiguousarray(gl_x, dtype=np.float64)
    return _cached_bary_diff_1d(x_in.tobytes(), x_in.size)[1]


@lru_cache(maxsize=32)
def _build_self_polar_sinh_table(
    quad_order: int, n_rad: int, n_ang: int, psi_panel_width: float
) -> _SelfPolarSinhTable:
    """Build cached geometry-independent 1D polar-sinh tables on ``[-1, 1]^2``."""
    q = int(quad_order)
    gl_x, _ = leggauss(q)
    gu, gv = np.meshgrid(gl_x, gl_x, indexing="ij")
    u_ref, v_ref = gu.ravel(), gv.ravel()
    gr, gwr = leggauss(n_rad)
    t_rad, wt_rad = 0.5 * (gr + 1.0), 0.5 * gwr

    tri_tgt: list[int] = []
    tri_u: list[int] = []
    tri_nr: list[int] = []
    tri_np: list[int] = []
    lp_offs: list[int] = []
    lpar_offs: list[int] = []
    w_offs: list[int] = []
    perp_pts: list[np.ndarray] = []
    par_pts: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    lp_pos = lpar_pos = w_pos = total_q = 0

    for a in range(q * q):
        u0, v0 = float(u_ref[a]), float(v_ref[a])
        for h_perp, s_perp, par0, is_u in (
            (1.0 - u0, 1.0, v0, True),
            (1.0 + u0, -1.0, v0, True),
            (1.0 - v0, 1.0, u0, False),
            (1.0 + v0, -1.0, u0, False),
        ):
            if h_perp <= 1e-12:
                continue
            psi, w_psi = _psi_rule(par0, h_perp, n_ang, psi_panel_width)
            n_psi = len(psi)
            perp_1d = (u0 if is_u else v0) + t_rad * (s_perp * h_perp)
            par_2d = par0 + t_rad[:, None] * (h_perp * np.sinh(psi)[None, :])
            w_f = np.ascontiguousarray(
                (
                    (t_rad * wt_rad)[:, None]
                    * (h_perp * h_perp * np.cosh(psi) * w_psi)[None, :]
                ).ravel(),
                dtype=np.float64,
            )
            tri_tgt.append(a)
            tri_u.append(1 if is_u else 0)
            tri_nr.append(n_rad)
            tri_np.append(n_psi)
            lp_offs.append(lp_pos)
            lpar_offs.append(lpar_pos)
            w_offs.append(w_pos)
            perp_pts.append(perp_1d)
            par_pts.append(par_2d.ravel())
            w_list.append(w_f)
            lp_pos += n_rad * q
            lpar_pos += n_rad * n_psi * q
            w_pos += w_f.size
            total_q += n_rad * n_psi

    all_lp, all_dp = _lagrange_1d_val_deriv_safe(gl_x, np.concatenate(perp_pts))
    all_lpar, all_dpar = _lagrange_1d_val_deriv_safe(gl_x, np.concatenate(par_pts))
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
        all_l_perp=np.ascontiguousarray(all_lp.ravel(), dtype=np.float64),
        all_d_perp=np.ascontiguousarray(all_dp.ravel(), dtype=np.float64),
        all_l_par=np.ascontiguousarray(all_lpar.ravel(), dtype=np.float64),
        all_d_par=np.ascontiguousarray(all_dpar.ravel(), dtype=np.float64),
        all_w_tri=np.ascontiguousarray(np.concatenate(w_list), dtype=np.float64),
        total_quad_pts_per_panel=int(total_q),
    )


def _gl_sphere_quadrature(n_theta: int) -> tuple[np.ndarray, np.ndarray]:
    """Return exact Gauss--Legendre x equispaced unit-sphere nodes and weights."""
    mu, wmu = leggauss(n_theta)
    st = np.sqrt(np.maximum(0.0, 1.0 - mu * mu))
    n_phi = 2 * n_theta
    phi = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False, dtype=np.float64)
    pts = np.stack(
        [
            (st[:, None] * np.cos(phi)[None, :]).ravel(),
            (st[:, None] * np.sin(phi)[None, :]).ravel(),
            np.broadcast_to(mu[:, None], (n_theta, n_phi)).ravel(),
        ],
        axis=-1,
    )
    wts = np.broadcast_to(
        wmu[:, None] * (2.0 * math.pi / float(n_phi)), (n_theta, n_phi)
    ).ravel()
    return np.ascontiguousarray(pts, dtype=np.float64), np.ascontiguousarray(
        wts, dtype=np.float64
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
    return dirs, wts, np.ascontiguousarray(y_chk.T, dtype=np.float64)


def _build_panel_upsampling_geometry(
    surface: IntrinsicPatchSurface, q_up: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(l_1d, up_nodes, up_normals, up_weights)`` for order ``q_up``."""
    xu, wu = leggauss(q_up)
    gu, gv = np.meshgrid(xu, xu, indexing="ij")
    lu_1d, _ = _lagrange_1d_val_deriv_safe(surface.gl_x, xu)
    lu_2d, du_2d = _lagrange_1d_val_deriv_safe(surface.gl_x, gu.ravel())
    lv_2d, dv_2d = _lagrange_1d_val_deriv_safe(surface.gl_x, gv.ravel())
    p_grid = surface.panel_nodes.reshape(
        surface.n_panels, surface.quad_order, surface.quad_order, 3
    )
    coords, nrms, jac = eval_intrinsic_patch_chart_batched(
        p_grid, lu_2d, du_2d, lv_2d, dv_2d
    )
    wts = jac * (wu[:, None] * wu[None, :]).ravel()[None, :]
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
    q, aniso = surface.quad_order, surface.metric_anisotropy
    if tol <= 5e-10:
        n_rad, n_ang, n_sinh, sinh_pw = max(11, q + 1), 12, max(11, q), 1.95
        d_sinh_cut, d_mid_cut = 0.70, (1.65 if q <= 8 else 1.40)
    elif tol <= 5e-8:
        n_rad, n_ang, n_sinh, sinh_pw = max(10, q + 1), 12, max(10, q), 2.05
        d_sinh_cut, d_mid_cut = 0.65, (1.55 if q <= 8 else 1.30)
    else:
        n_rad, n_ang, n_sinh, sinh_pw = max(9, q), 9, max(9, q - 1), 2.4
        d_sinh_cut, d_mid_cut = 0.45, 1.15
    psi_pw = min(2.3, max(1.0, 3.0 / max(aniso, 1.0)))
    if aniso > 2.0:
        n_ang = max(n_ang, 14)
        sinh_pw = min(sinh_pw, 1.75 if aniso > 2.6 else 1.95)
    return n_rad, n_ang, psi_pw, n_sinh, sinh_pw, d_sinh_cut, d_mid_cut


def _select_ball_order(tol: float) -> int:
    """Select spherical-harmonic/Bessel local-ball order for ``tol``."""
    return 14 if tol <= 2e-9 else (12 if tol <= 5e-8 else 10)
