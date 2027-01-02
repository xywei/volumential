# SPDX-License-Identifier: MIT
"""2D normal-plane wedge RCIP compression and Chebyshev dihedral-angle tables."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from . import primitives as _pr, redheffer as _rh


@dataclass(frozen=True)
class WedgeRCIPBlock:
    """Scale-invariant 2D normal-plane asymmetric wedge RCIP compression block."""

    theta_rad: float
    gamma: float
    p_u: int
    n_deep: int
    r_cb: np.ndarray
    k_2d_coarse: np.ndarray
    a_lap: np.ndarray
    r_stack: np.ndarray | None
    n_doubling_stars: int

def build_2d_wedge_rcip_block(
    theta_rad: float, gamma: float, p_u: int, n_deep: int, *,
    include_unwind: bool = True, use_doubling: bool = True,
    basis: str = "dyadic_rcip", power_band: tuple[float, float] = (0.5, 50.0),
    power_tol: float = 1e-12, power_outer_shells: int = 2,
) -> WedgeRCIPBlock:
    """Build a ``sinh``-integrated Redheffer or power-band 2D wedge block."""
    if n_deep < 2:
        raise ValueError(f"n_deep must be >= 2, got {n_deep}")
    if gamma <= 0.0:
        raise ValueError(f"gamma must be positive, got {gamma}")
    if basis not in ("dyadic_rcip", "power_band"):
        raise ValueError(
            f"basis must be 'dyadic_rcip' or 'power_band', got {basis!r}"
        )
    th = float(theta_rad)
    ch, sh = math.cos(0.5 * th), math.sin(0.5 * th)
    cth, sth = math.cos(th), math.sin(th)
    nq = max(36, 3 * p_u + 12)

    def _opp(sat, sbt, sas, sbs, pos):
        st, ss = _pr.gl_panel(p_u, sat, sbt)[0], _pr.gl_panel(p_u, sas, sbs)[0]
        rat = (1.0 / gamma) if pos else gamma
        s_cl = np.clip(st * rat * cth, sas, sbs)
        delta = np.hypot(
            np.maximum(np.abs(st * rat * sth), 1e-14 * (sbs - sas)),
            np.abs(st * rat * cth - s_cl),
        )
        sq, wq = _pr.sinh_quad_1d_batch(sas, sbs, s_cl, delta, nq)
        lm = _pr.barycentric_lagrange_batch(ss, sq)
        if pos:
            dx = st[:, None] * ch - sq * (gamma * ch)
            dy = st[:, None] * sh + sq * (gamma * sh)
            dot, sp = -sh * dx - ch * dy, gamma
        else:
            dx = st[:, None] * (gamma * ch) - sq * ch
            dy = -st[:, None] * (gamma * sh) - sq * sh
            dot, sp = -sh * dx + ch * dy, 1.0
        kern = (dot / (2.0 * np.pi * (dx * dx + dy * dy))) * (wq * sp)
        return np.einsum("ij,ijk->ik", kern, lm)

    def _sh(sat, sbt, sas, sbs):
        o = np.zeros((2 * p_u, 2 * p_u), dtype=float)
        o[:p_u, p_u:] = _opp(sat, sbt, sas, sbs, True)
        o[p_u:, :p_u] = _opp(sat, sbt, sas, sbs, False)
        return o

    n_sh, n_lvl = 2 * p_u, n_deep - 1
    k2 = -2.0 * np.block([
        [_sh(0.0, 0.25, 0.0, 0.25), _sh(0.0, 0.25, 0.25, 0.5)],
        [_sh(0.25, 0.5, 0.0, 0.25), _sh(0.25, 0.5, 0.25, 0.5)],
    ])
    r_base = np.linalg.inv(np.eye(2 * n_sh, dtype=float) + k2)
    a_lap = -2.0 * np.vstack([_sh(0.0, 0.25, 0.5, 1.0), _sh(0.25, 0.5, 0.5, 1.0)])
    b_lap = -2.0 * np.hstack([_sh(0.5, 1.0, 0.0, 0.25), _sh(0.5, 1.0, 0.25, 0.5)])
    m_oo = np.eye(n_sh, dtype=float) - 2.0 * _sh(0.5, 1.0, 0.5, 1.0)
    p2, pw2 = _pr._build_2side_step_ops(p_u)
    r_stack, n_stars = None, 0
    if basis == "power_band":
        r_cb = _pr._pb_corner_op(
            th, p_u, power_band, power_tol, power_outer_shells, gamma,
        ).compressed_inverse
        if include_unwind:
            r_stack = np.broadcast_to(r_cb, (n_lvl + 1, 2 * n_sh, 2 * n_sh)).copy()
    elif include_unwind:
        r_stack = np.empty((n_lvl + 1, 2 * n_sh, 2 * n_sh), dtype=float)
        r_stack[0] = r_cur = r_base
        for m in range(1, n_lvl + 1):
            r_cur, _ = _rh.schur_rcip_step(r_cur, a_lap, b_lap, m_oo, p2, pw2)
            r_stack[m] = r_cur
        r_cb = r_stack[-1]
    elif use_doubling:
        step = _rh.build_rcip_redheffer_step(a_lap, b_lap, m_oo, p2, pw2)
        r_cb = _rh.redheffer_apply(_rh.redheffer_power(step, n_lvl), r_base)
        n_stars = int(n_lvl.bit_length() - 1 + n_lvl.bit_count() - 1)
    else:
        r_cb = r_base
        for _ in range(n_lvl):
            r_cb, _ = _rh.schur_rcip_step(r_cb, a_lap, b_lap, m_oo, p2, pw2)
    return WedgeRCIPBlock(
        th, float(gamma), p_u, n_deep, r_cb, k2, a_lap, r_stack, n_stars,
    )

@dataclass(frozen=True)
class ChebyshevWedgeRCIPTable:
    """Chebyshev interpolation table of deep 2D wedge RCIP operators."""

    theta_nodes: np.ndarray
    log_gamma_nodes: np.ndarray
    p_u: int
    n_deep: int
    r_grid: np.ndarray
    k2_grid: np.ndarray
    a_lap_grid: np.ndarray
    r_stack_grid: np.ndarray | None
    setup_time_s: float
    n_doubling_stars_per_node: int

    def _interp_weights(self, theta_rad, gamma=None):
        th = np.atleast_1d(np.asarray(theta_rad, dtype=float))
        l_th = _pr.barycentric_lagrange_matrix(self.theta_nodes, th)
        if len(self.log_gamma_nodes) == 1:
            return l_th, np.ones((len(th), 1), dtype=float)
        lg = (
            np.zeros_like(th) if gamma is None
            else np.log(np.atleast_1d(np.asarray(gamma, dtype=float)))
        )
        return l_th, _pr.barycentric_lagrange_matrix(self.log_gamma_nodes, lg)

    def _interp_grid(self, grid, l_th, l_g):
        if len(self.log_gamma_nodes) == 1:
            return np.tensordot(l_th, grid[:, 0], axes=([1], [0]))
        tmp = np.einsum("ib,ab...->ia...", l_g, grid)
        return np.einsum("ia,ia...->i...", l_th, tmp)

    def interpolate(
        self, theta_rad: np.ndarray, gamma: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Interpolate ``(r_cb, k_2d_coarse)`` to arbitrary ridge stations."""
        lt, lg = self._interp_weights(theta_rad, gamma)
        return (
            self._interp_grid(self.r_grid, lt, lg),
            self._interp_grid(self.k2_grid, lt, lg),
        )

    def interpolate_unwind(
        self, theta_rad: np.ndarray, gamma: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Interpolate downward unwinding operators ``(r_stack, a_lap)``."""
        if self.r_stack_grid is None:
            raise ValueError("Table was built with include_unwind=False")
        lt, lg = self._interp_weights(theta_rad, gamma)
        return (
            self._interp_grid(self.r_stack_grid, lt, lg),
            self._interp_grid(self.a_lap_grid, lt, lg),
        )

def build_chebyshev_wedge_rcip_table(
    theta_min: float, theta_max: float, p_u: int, n_deep: int, *,
    m_theta: int = 12, gamma_min: float = 1.0, gamma_max: float = 1.0,
    m_gamma: int | None = None, include_unwind: bool = True,
    use_doubling: bool = True, basis: str = "dyadic_rcip",
    power_band: tuple[float, float] = (0.5, 50.0), power_tol: float = 1e-12,
    power_outer_shells: int = 2,
) -> ChebyshevWedgeRCIPTable:
    """Build a Chebyshev-in-``theta`` (or ``(theta, log(gamma))``) RCIP table."""
    t0 = time.perf_counter()
    if m_theta < 2:
        raise ValueError(f"m_theta must be >= 2, got {m_theta}")
    mg = (
        (7 if gamma_max > gamma_min * (1.0 + 1e-12) else 1)
        if m_gamma is None else int(m_gamma)
    )
    if mg < 1:
        raise ValueError(f"m_gamma must be >= 1, got {mg}")

    def _cheb(lo, hi, m):
        if m == 1:
            return np.array([0.5 * (lo + hi)], dtype=float)
        ang = np.pi * (2 * np.arange(m) + 1) / (2 * m)
        return 0.5 * (lo + hi) + 0.5 * (hi - lo) * np.cos(ang)

    th_n = _cheb(theta_min, theta_max, m_theta)
    lg_n = _cheb(math.log(gamma_min), math.log(gamma_max), mg)
    ncb, nsh = 4 * p_u, 2 * p_u
    r_g, k2_g = np.empty((m_theta, mg, ncb, ncb)), np.empty((m_theta, mg, ncb, ncb))
    al_g = np.empty((m_theta, mg, ncb, nsh))
    rs_g = np.empty((m_theta, mg, n_deep, ncb, ncb)) if include_unwind else None
    n_stars = 0
    for it, th in enumerate(th_n):
        for ig, lg in enumerate(lg_n):
            blk = build_2d_wedge_rcip_block(
                float(th), math.exp(float(lg)), p_u, n_deep,
                include_unwind=include_unwind, use_doubling=use_doubling,
                basis=basis, power_band=power_band, power_tol=power_tol,
                power_outer_shells=power_outer_shells,
            )
            r_g[it, ig] = blk.r_cb
            k2_g[it, ig], al_g[it, ig] = blk.k_2d_coarse, blk.a_lap
            if rs_g is not None and blk.r_stack is not None:
                rs_g[it, ig] = blk.r_stack
            n_stars = blk.n_doubling_stars
    return ChebyshevWedgeRCIPTable(
        th_n, lg_n, p_u, n_deep, r_g, k2_g, al_g, rs_g,
        time.perf_counter() - t0, n_stars,
    )
