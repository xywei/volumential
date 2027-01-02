# SPDX-License-Identifier: MIT
"""Shared Gauss--Legendre, barycentric, polar-sinh, sphere, and chart rules."""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import numpy as np
from loopty.special import barycentric_weights_and_diff_matrix
from numpy.polynomial.legendre import leggauss

from volumential.fmm._bie_common.dispatch import as_f64


@lru_cache(maxsize=64)
def cached_leggauss(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cached read-only 1D Gauss--Legendre nodes and weights."""
    x, w = leggauss(int(n))
    xc, wc = as_f64(x), as_f64(w)
    xc.setflags(write=False)
    wc.setflags(write=False)
    return xc, wc


@lru_cache(maxsize=64)
def cached_bary_data(
    src_bytes: bytes, n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cached ``(x, bary_weights, d_nodal)`` for 1D Lagrange nodes."""
    x = np.frombuffer(src_bytes, dtype=np.float64).reshape(n).copy()
    dx = x[:, None] - x[None, :]
    np.fill_diagonal(dx, 1.0)
    bw = as_f64(1.0 / np.prod(dx, axis=1))
    d_nod = (bw[None, :] / bw[:, None]) / dx
    np.fill_diagonal(d_nod, 0.0)
    np.fill_diagonal(d_nod, -np.sum(d_nod, axis=1))
    d_nod = as_f64(d_nod)
    for arr in (x, bw, d_nod):
        arr.setflags(write=False)
    return x, bw, d_nod


def barycentric_weights_1d(gl_x: np.ndarray) -> np.ndarray:
    """Return barycentric interpolation weights for 1D nodes *gl_x*."""
    x_in = as_f64(gl_x).ravel()
    return cached_bary_data(x_in.tobytes(), x_in.size)[1]


def lagrange_1d_val_deriv(
    src_nodes: np.ndarray, eval_pts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute cancellation-free 1D barycentric Lagrange values and derivs."""
    x_in = as_f64(src_nodes).ravel()
    x, bw, d_nod = cached_bary_data(x_in.tobytes(), len(x_in))
    t = np.asarray(eval_pts, dtype=np.float64).ravel()
    if t.size == 0:
        return (
            np.empty((0, x.size), dtype=np.float64),
            np.empty((0, x.size), dtype=np.float64),
        )
    dt = t[:, None] - x[None, :]
    ex = np.abs(dt) < 1e-14
    w_over_dt = bw[None, :] / np.where(ex, 1.0, dt)
    l_mat = w_over_dt / np.sum(w_over_dt, axis=1, keepdims=True)
    er = np.any(ex, axis=1)
    if np.any(er):
        l_mat[er] = ex[er].astype(np.float64)
    return as_f64(l_mat), as_f64(l_mat @ d_nod)


@lru_cache(maxsize=64)
def _cached_padded_lagrange(
    q: int, gx_bytes: bytes, bw_bytes: bytes, max_q: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build cached padded ``(gl_x, bary_w, diff_mat)`` of size ``max_q``."""
    gx_in = np.frombuffer(gx_bytes, dtype=np.float64).copy()
    bw_exact, d_exact = barycentric_weights_and_diff_matrix(gx_in)
    gx_pad = np.zeros(max_q, dtype=np.float64)
    bw_pad = np.zeros(max_q, dtype=np.float64)
    d_pad = np.zeros((max_q, max_q), dtype=np.float64)
    gx_pad[:q] = gx_in
    bw_in = np.frombuffer(bw_bytes, dtype=np.float64)
    bw_pad[:q] = bw_in if bw_in.size == q else bw_exact
    d_pad[:q, :q] = d_exact
    for arr in (gx_pad, bw_pad, d_pad):
        arr.setflags(write=False)
    return gx_pad, bw_pad, d_pad


def lagrange_tables_padded(
    q: int, gl_x: Any, bary_w: Any, *, max_q: int = 20
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cached padded ``(gl_x, bary_w, diff_mat)`` of size ``max_q``."""
    gx_in = as_f64(gl_x).ravel()[:q]
    bw_in = as_f64(bary_w).ravel()[:q]
    return _cached_padded_lagrange(int(q), gx_in.tobytes(), bw_in.tobytes(), max_q)


def spectral_grid_transfer_1d(src_order: int, tgt_order: int) -> np.ndarray:
    """Build 1D Gauss--Legendre Lagrange interpolation matrix."""
    x_src, _ = cached_leggauss(src_order)
    x_tgt, _ = cached_leggauss(tgt_order)
    return lagrange_1d_val_deriv(x_src, x_tgt)[0]


def gl_sphere_quadrature(
    n_theta: int, n_phi: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact Gauss--Legendre x equispaced unit-sphere nodes/weights."""
    mu, wmu = cached_leggauss(n_theta)
    st = np.sqrt(np.maximum(0.0, 1.0 - mu * mu))
    np_ = 2 * n_theta if n_phi is None else int(n_phi)
    phi = np.linspace(0.0, 2.0 * math.pi, np_, endpoint=False, dtype=np.float64)
    pts = np.stack(
        [
            (st[:, None] * np.cos(phi)[None, :]).ravel(),
            (st[:, None] * np.sin(phi)[None, :]).ravel(),
            np.broadcast_to(mu[:, None], (n_theta, np_)).ravel(),
        ],
        axis=-1,
    )
    wts = np.broadcast_to(
        wmu[:, None] * (2.0 * math.pi / float(np_)), (n_theta, np_)
    ).ravel()
    return as_f64(pts), as_f64(wts)


def _composite_gl(
    edges: Sequence[float] | np.ndarray, n_pts: int
) -> tuple[np.ndarray, np.ndarray]:
    """Map 1D Gauss--Legendre nodes/weights onto sub-intervals *edges*."""
    gx, gw = cached_leggauss(n_pts)
    e = np.asarray(edges, dtype=np.float64)
    mid = 0.5 * (e[:-1] + e[1:])
    half = 0.5 * (e[1:] - e[:-1])
    pts = (mid[:, None] + half[:, None] * gx[None, :]).ravel()
    wts = (half[:, None] * gw[None, :]).ravel()
    return pts, wts


def psi_rule(
    par0: float, h_perp: float, n_ang: int, psi_panel_width: float
) -> tuple[np.ndarray, np.ndarray]:
    """Build composite Gauss--Legendre angular ``psi`` rule on a triangle."""
    p_min = math.asinh((-1.0 - par0) / h_perp)
    p_max = math.asinh((1.0 - par0) / h_perp)
    if p_min < -0.25 and p_max > 0.25:
        n_lo = max(1, math.ceil(-p_min / psi_panel_width))
        n_hi = max(1, math.ceil(p_max / psi_panel_width))
        cuts = np.concatenate(
            [
                np.linspace(p_min, 0.0, n_lo + 1)[:-1],
                np.linspace(0.0, p_max, n_hi + 1),
            ]
        )
    else:
        n_sub = max(1, math.ceil((p_max - p_min) / psi_panel_width))
        cuts = np.linspace(p_min, p_max, n_sub + 1)
    return _composite_gl(cuts, n_ang)


def build_polar_sinh_rule(
    u0: float,
    v0: float,
    delta: float,
    *,
    n_rad: int = 12,
    n_ang: int = 12,
    psi_panel_width: float = 2.6,
    tau_panel_width: float = 2.4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build polar/sinh-angular Duffy quadrature rule on ``[-1, 1]^2``."""
    u_list: list[np.ndarray] = []
    v_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    gr, gwr = cached_leggauss(n_rad)
    for h_perp, sign_perp, par0, is_u_perp in (
        (1.0 - u0, 1.0, v0, True),
        (1.0 + u0, -1.0, v0, True),
        (1.0 - v0, 1.0, u0, False),
        (1.0 + v0, -1.0, u0, False),
    ):
        if h_perp <= 1e-12:
            continue
        psi, w_psi = psi_rule(par0, h_perp, n_ang, psi_panel_width)
        ch, sh = np.cosh(psi), np.sinh(psi)
        r_max = h_perp * ch
        if delta <= 0.0:
            t_rad, wt_rad = 0.5 * (gr + 1.0), 0.5 * gwr
            s = t_rad[:, None]
            par = par0 + s * (h_perp * sh[None, :])
            perp = np.broadcast_to(
                (u0 if is_u_perp else v0) + s * (sign_perp * h_perp), par.shape
            )
            jac = (t_rad * wt_rad)[:, None] * (h_perp * h_perp * ch * w_psi)[
                None, :
            ]
        else:
            tau_max = np.arcsinh(r_max / delta)
            n_sub = max(1, math.ceil(float(np.max(tau_max)) / tau_panel_width))
            t01, wt01 = _composite_gl(np.linspace(0.0, 1.0, n_sub + 1), n_rad)
            tau = t01[:, None] * tau_max[None, :]
            rho = delta * np.sinh(tau)
            s = rho / r_max[None, :]
            drho = (wt01[:, None] * tau_max[None, :]) * delta * np.cosh(tau)
            perp = (u0 if is_u_perp else v0) + s * (sign_perp * h_perp)
            par = par0 + s * (h_perp * sh[None, :])
            jac = (rho * drho) * (w_psi / ch)[None, :]
        u_list.append((perp if is_u_perp else par).ravel())
        v_list.append((par if is_u_perp else perp).ravel())
        w_list.append(jac.ravel())
    return np.concatenate(u_list), np.concatenate(v_list), np.concatenate(w_list)


def sinh_1d_rule(
    x0: float,
    delta: float,
    *,
    n_pts: int = 12,
    panel_width: float = 2.0,
    x_lo: float = -1.0,
    x_hi: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 1D sinh-graded composite Gauss--Legendre rule on ``[x_lo, x_hi]``."""
    t_lo = math.asinh((x_lo - x0) / delta)
    t_hi = math.asinh((x_hi - x0) / delta)
    if t_lo < -0.25 and t_hi > 0.25:
        edges = np.concatenate(
            [
                np.linspace(
                    t_lo, 0.0, max(1, math.ceil(-t_lo / panel_width)) + 1
                )[:-1],
                np.linspace(0.0, t_hi, max(1, math.ceil(t_hi / panel_width)) + 1),
            ]
        )
    else:
        n_sub = max(
            2 if delta < 0.7 else 1, math.ceil((t_hi - t_lo) / panel_width)
        )
        edges = np.linspace(t_lo, t_hi, n_sub + 1, dtype=np.float64)
    tau, w_tau = _composite_gl(edges, n_pts)
    return x0 + delta * np.sinh(tau), w_tau * delta * np.cosh(tau)


def eval_patch_tensor_grid(
    y_mat: np.ndarray, gl_x: np.ndarray, u_1d: np.ndarray, v_1d: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate patch chart on a 2D tensor grid ``u_1d x v_1d`` via 1D BLAS."""
    q, nu = len(gl_x), len(u_1d)
    lu, du = lagrange_1d_val_deriv(gl_x, u_1d)
    lv, dv = lagrange_1d_val_deriv(gl_x, v_1d)
    tl = (lu @ y_mat).reshape(nu, q, 3).transpose(0, 2, 1)
    tdu = (du @ y_mat).reshape(nu, q, 3).transpose(0, 2, 1)
    pts = (tl @ lv.T).transpose(0, 2, 1)
    dyu = (tdu @ lv.T).transpose(0, 2, 1)
    dyv = (tl @ dv.T).transpose(0, 2, 1)
    cr = np.cross(dyu, dyv)
    jac = np.linalg.norm(cr, axis=-1)
    nrm = cr / np.maximum(jac[..., None], 1e-30)
    return pts, nrm, jac, lu, lv


def eval_intrinsic_patch_chart(
    panel_nodes: np.ndarray,
    gl_x: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    *,
    return_factors_1d: bool = False,
) -> tuple[np.ndarray, ...]:
    """Evaluate blind patch-native geometry at intrinsic coordinates ``(u, v)``."""
    q, m = len(gl_x), len(u)
    y_mat = as_f64(panel_nodes).reshape(q, q * 3)
    lu, du = lagrange_1d_val_deriv(gl_x, u)
    lv, dv = lagrange_1d_val_deriv(gl_x, v)
    tmp_l = (lu @ y_mat).reshape(m, q, 3)
    tmp_du = (du @ y_mat).reshape(m, q, 3)
    coords = np.sum(tmp_l * lv[:, :, None], axis=1)
    cross = np.cross(
        np.sum(tmp_du * lv[:, :, None], axis=1),
        np.sum(tmp_l * dv[:, :, None], axis=1),
    )
    jac = np.linalg.norm(cross, axis=-1)
    nrm = cross / np.maximum(jac[:, None], 1e-30)
    return (coords, nrm, jac, lu, lv) if return_factors_1d else (coords, nrm, jac)


def eval_intrinsic_patch_chart_batched(
    panels_nodes: np.ndarray,
    lu: np.ndarray,
    du: np.ndarray,
    lv: np.ndarray,
    dv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batch-evaluate patch geometry across many patches sharing ``(u, v)``."""
    n_p, q, m = panels_nodes.shape[0], panels_nodes.shape[1], lu.shape[0]
    n_b = q * q
    y_mat = as_f64(panels_nodes.reshape(n_p, n_b, 3).transpose(1, 0, 2)).reshape(
        n_b, n_p * 3
    )
    w_val = (lu[:, :, None] * lv[:, None, :]).reshape(m, n_b)
    w_du = (du[:, :, None] * lv[:, None, :]).reshape(m, n_b)
    w_dv = (lu[:, :, None] * dv[:, None, :]).reshape(m, n_b)
    coords = (w_val @ y_mat).reshape(m, n_p, 3).transpose(1, 0, 2)
    dyu = (w_du @ y_mat).reshape(m, n_p, 3).transpose(1, 0, 2)
    dyv = (w_dv @ y_mat).reshape(m, n_p, 3).transpose(1, 0, 2)
    cross = np.cross(dyu, dyv)
    jac = np.linalg.norm(cross, axis=-1)
    nrm = cross / np.maximum(jac[..., None], 1e-30)
    return coords, nrm, jac
