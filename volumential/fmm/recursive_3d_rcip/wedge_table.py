# SPDX-License-Identifier: MIT
"""2D normal-plane wedge RCIP compression and Chebyshev dihedral-angle tables."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from volumential.fmm.recursive_3d_rcip.primitives import (
    _build_2side_step_ops,
    barycentric_lagrange_batch,
    barycentric_lagrange_matrix,
    gl_panel,
    sinh_quad_1d_batch,
)
from volumential.fmm.recursive_3d_rcip.redheffer import (
    build_rcip_redheffer_step,
    redheffer_apply,
    redheffer_power,
    schur_rcip_step,
)


@dataclass(frozen=True)
class WedgeRCIPBlock:
    """Scale-invariant 2D normal-plane asymmetric wedge RCIP compression block.

    Parameters:
        theta_rad: Interior dihedral angle in radians.
        gamma: Ratio of lower-to-upper normal-plane arm speeds ``L_- / L_+``.
        p_u: Across-edge Gauss-Legendre order per panel.
        n_deep: Number of dyadic refinement levels compressed into ``r_cb``.
        r_cb: Compressed buffered-shell inverse of shape ``(4*p_u, 4*p_u)`` in
            ``[C+, C-, B+, B-]`` ordering.
        k_2d_coarse: Coarse 2D wedge double-layer operator ``-2 * D_2d`` of
            shape ``(4*p_u, 4*p_u)`` for residual-corrected 3D splitting.
        a_lap: Outer-to-inner coupling block ``K_{CB, O}`` of shape
            ``(4*p_u, 2*p_u)`` used during downward shell unwinding.
        r_stack: Optional stack of intermediate compressed inverses of shape
            ``(n_levels + 1, 4*p_u, 4*p_u)`` for downward density unwinding.
        n_doubling_stars: Number of Redheffer star products used when
            ``use_doubling=True``.
    """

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
    theta_rad: float,
    gamma: float,
    p_u: int,
    n_deep: int,
    *,
    include_unwind: bool = True,
    use_doubling: bool = True,
    basis: str = "dyadic_rcip",
    power_band: tuple[float, float] = (0.5, 50.0),
    power_tol: float = 1e-12,
    power_outer_shells: int = 2,
) -> WedgeRCIPBlock:
    """Build a ``sinh``-integrated Redheffer-doubled or power-band 2D wedge block.

    Constructs the exact scale-invariant 2D Laplace double-layer RCIP operator
    for two straight arms meeting at interior angle ``theta_rad`` with
    arm-length ratio ``gamma = L_- / L_+``. Using batched ``sinh`` quadrature
    for opposite-arm near-vertex interactions eliminates Gauss-Legendre node
    aliasing poles so Chebyshev interpolation in ``theta`` converges
    geometrically to ``< 1e-11`` in 12 nodes. When ``basis="power_band"``,
    replaces the deep dyadic tail with the universal fixed-band-of-powers
    operator from :mod:`volumential.fmm.corner_power_band` without choosing
    ``n_deep`` or hardcoding wedge exponents.

    Parameters:
        theta_rad: Interior dihedral angle in radians (in ``(0, 2*pi)``).
        gamma: Positive arm-length ratio ``L_- / L_+``.
        p_u: Across-edge Gauss-Legendre order per panel.
        n_deep: Number of dyadic refinement levels compressed (``>= 2``).
        include_unwind: If ``True``, also compute the ``n_deep`` intermediate
            compressed inverses ``r_stack`` for close-to-edge density
            reconstruction.
        use_doubling: If ``True``, compute ``r_cb`` via exact Redheffer binary
            squaring in :math:`O(\\log n_{\\mathrm{deep}})` star products.
        basis: ``"dyadic_rcip"`` (default) or ``"power_band"``.
        power_band: Power range ``(beta_min, beta_max)`` when
            ``basis="power_band"`` (default ``(0.5, 50.0)``).
        power_tol: Truncation tolerance for ``basis="power_band"`` (default
            ``1e-12``).
        power_outer_shells: Outer dyadic Gauss shells wrapped around the
            terminal power-band block (default ``2``).

    Returns:
        :class:`WedgeRCIPBlock` containing ``r_cb``, ``k_2d_coarse``, and
        optional unwinding operators.
    """
    if n_deep < 2:
        raise ValueError(f"n_deep must be >= 2, got {n_deep}")
    if gamma <= 0.0:
        raise ValueError(f"gamma must be positive, got {gamma}")
    if basis not in ("dyadic_rcip", "power_band"):
        raise ValueError(
            f"basis must be 'dyadic_rcip' or 'power_band', got {basis!r}"
        )

    half = 0.5 * float(theta_rad)
    ch = math.cos(half)
    sh = math.sin(half)
    cos_th = math.cos(float(theta_rad))
    sin_th = math.sin(float(theta_rad))
    nq = max(36, 3 * p_u + 12)

    def _opp_block(
        sa_t: float, sb_t: float, sa_s: float, sb_s: float, t_is_pos: bool
    ) -> np.ndarray:
        st, _ = gl_panel(p_u, sa_t, sb_t)
        ss, _ = gl_panel(p_u, sa_s, sb_s)
        ratio = (1.0 / gamma) if t_is_pos else gamma
        s_cl = np.clip(st * ratio * cos_th, sa_s, sb_s)
        d_perp = np.maximum(np.abs(st * ratio * sin_th), 1e-14 * (sb_s - sa_s))
        d_along = np.abs(st * ratio * cos_th - s_cl)
        delta = np.hypot(d_perp, d_along)
        sq, wq = sinh_quad_1d_batch(sa_s, sb_s, s_cl, delta, nq)
        l_mat = barycentric_lagrange_batch(ss, sq)
        if t_is_pos:
            dx = st[:, None] * ch - sq * (gamma * ch)
            dy = st[:, None] * sh + sq * (gamma * sh)
            dot = dx * (-sh) + dy * (-ch)
            sp = gamma
        else:
            dx = st[:, None] * (gamma * ch) - sq * ch
            dy = -st[:, None] * (gamma * sh) - sq * sh
            dot = dx * (-sh) + dy * ch
            sp = 1.0
        r2 = dx * dx + dy * dy
        kv = (dot / (2.0 * np.pi * r2)) * (wq * sp)
        return np.einsum("ij,ijk->ik", kv, l_mat)

    def _sh2d(sa_t: float, sb_t: float, sa_s: float, sb_s: float) -> np.ndarray:
        out = np.zeros((2 * p_u, 2 * p_u), dtype=float)
        out[:p_u, p_u:] = _opp_block(sa_t, sb_t, sa_s, sb_s, True)
        out[p_u:, :p_u] = _opp_block(sa_t, sb_t, sa_s, sb_s, False)
        return out

    d_cc = _sh2d(0.0, 0.25, 0.0, 0.25)
    d_cb = _sh2d(0.0, 0.25, 0.25, 0.5)
    d_bc = _sh2d(0.25, 0.5, 0.0, 0.25)
    d_bb = _sh2d(0.25, 0.5, 0.25, 0.5)
    n_sh = 2 * p_u
    k_2d_coarse = -2.0 * np.block([[d_cc, d_cb], [d_bc, d_bb]])
    m_base = np.eye(2 * n_sh, dtype=float) + k_2d_coarse
    r_base = np.linalg.inv(m_base)

    d_co = _sh2d(0.0, 0.25, 0.5, 1.0)
    d_bo = _sh2d(0.25, 0.5, 0.5, 1.0)
    d_oc = _sh2d(0.5, 1.0, 0.0, 0.25)
    d_ob = _sh2d(0.5, 1.0, 0.25, 0.5)
    d_oo = _sh2d(0.5, 1.0, 0.5, 1.0)

    a_lap = -2.0 * np.vstack([d_co, d_bo])
    b_lap = -2.0 * np.hstack([d_oc, d_ob])
    m_oo = np.eye(n_sh, dtype=float) - 2.0 * d_oo
    p2, pw2 = _build_2side_step_ops(p_u)
    n_levels = n_deep - 1

    r_stack: np.ndarray | None = None
    n_stars = 0
    if basis == "power_band":
        from volumential.fmm.corner_power_band import (
            CornerOptions,
            build_power_band_corner_operator,
        )

        blk_pb = build_power_band_corner_operator(
            float(theta_rad),
            CornerOptions(
                basis="power_band",
                band=power_band,
                power_tol=power_tol,
                kind="dirichlet",
                n_coarse=p_u,
                outer_shells=int(power_outer_shells),
            ),
            panel_ordering="rcip_3d",
            aspect_ratio=float(gamma),
        )
        r_cb = blk_pb.compressed_inverse
        if include_unwind:
            r_stack = np.broadcast_to(
                r_cb, (n_levels + 1, 2 * n_sh, 2 * n_sh)
            ).copy()
    elif include_unwind:
        r_stack_arr = np.empty((n_levels + 1, 2 * n_sh, 2 * n_sh), dtype=float)
        r_stack_arr[0] = r_base
        r_cur = r_base
        for m in range(1, n_levels + 1):
            r_cur, _ = schur_rcip_step(r_cur, a_lap, b_lap, m_oo, p2, pw2)
            r_stack_arr[m] = r_cur
        r_stack = r_stack_arr
        r_cb = r_stack_arr[-1]
    elif use_doubling:
        q_step = build_rcip_redheffer_step(a_lap, b_lap, m_oo, p2, pw2)
        q_pow = redheffer_power(q_step, n_levels)
        r_cb = redheffer_apply(q_pow, r_base)
        n_stars = int(n_levels.bit_length() - 1 + n_levels.bit_count() - 1)
    else:
        r_cur = r_base
        for _ in range(n_levels):
            r_cur, _ = schur_rcip_step(r_cur, a_lap, b_lap, m_oo, p2, pw2)
        r_cb = r_cur

    return WedgeRCIPBlock(
        theta_rad=float(theta_rad),
        gamma=float(gamma),
        p_u=p_u,
        n_deep=n_deep,
        r_cb=r_cb,
        k_2d_coarse=k_2d_coarse,
        a_lap=a_lap,
        r_stack=r_stack,
        n_doubling_stars=n_stars,
    )


@dataclass(frozen=True)
class ChebyshevWedgeRCIPTable:
    """Chebyshev interpolation table of deep 2D wedge RCIP operators.

    Supports both 1D Chebyshev interpolation in dihedral angle ``theta``
    (``m_gamma == 1``, e.g., equal-arm or symmetric cross-sections) and 2D
    tensor Chebyshev interpolation in ``(theta, log(gamma))`` (``m_gamma > 1``,
    for general tilted non-planar 3D ridges with unequal cap speeds).

    Parameters:
        theta_nodes: Chebyshev nodes in dihedral angle ``theta`` (radians),
            shape ``(m_theta,)``.
        log_gamma_nodes: Chebyshev nodes in ``log(gamma)``, shape ``(m_gamma,)``.
        p_u: Across-edge Gauss-Legendre order per panel.
        n_deep: Number of compressed deep dyadic levels.
        r_grid: Sampled ``r_cb`` matrices of shape
            ``(m_theta, m_gamma, 4*p_u, 4*p_u)``.
        k2_grid: Sampled ``k_2d_coarse`` matrices, shape
            ``(m_theta, m_gamma, 4*p_u, 4*p_u)``.
        a_lap_grid: Sampled ``a_lap`` matrices, shape
            ``(m_theta, m_gamma, 4*p_u, 2*p_u)``.
        r_stack_grid: Optional sampled unwinding stacks, shape
            ``(m_theta, m_gamma, n_deep, 4*p_u, 4*p_u)``.
        setup_time_s: Wall-clock seconds spent building the table.
        n_doubling_stars_per_node: Redheffer star products per sample node.
    """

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

    def _interp_weights(
        self,
        theta_rad: np.ndarray,
        gamma: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute 1D barycentric weights in ``theta`` and ``log(gamma)``."""
        th_arr = np.atleast_1d(np.asarray(theta_rad, dtype=float))
        l_th = barycentric_lagrange_matrix(self.theta_nodes, th_arr)
        if len(self.log_gamma_nodes) == 1:
            l_g = np.ones((len(th_arr), 1), dtype=float)
        else:
            if gamma is None:
                lg_arr = np.zeros_like(th_arr)
            else:
                lg_arr = np.log(np.atleast_1d(np.asarray(gamma, dtype=float)))
            l_g = barycentric_lagrange_matrix(self.log_gamma_nodes, lg_arr)
        return l_th, l_g

    def interpolate(
        self,
        theta_rad: np.ndarray,
        gamma: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Interpolate ``(r_cb, k_2d_coarse)`` to arbitrary ridge stations.

        Parameters:
            theta_rad: 1D array of interior dihedral angles in radians.
            gamma: Optional 1D array of cross-sectional arm-length ratios
                ``L_- / L_+`` (defaults to ``1.0`` when ``m_gamma == 1``).

        Returns:
            Tuple ``(r_phi, k2_phi)`` each of shape ``(n_stations, 4*p_u, 4*p_u)``.
        """
        l_th, l_g = self._interp_weights(theta_rad, gamma)
        if len(self.log_gamma_nodes) == 1:
            r_phi = np.einsum("ia,akl->ikl", l_th, self.r_grid[:, 0])
            k2_phi = np.einsum("ia,akl->ikl", l_th, self.k2_grid[:, 0])
            return r_phi, k2_phi
        r_tmp = np.einsum("ib,abkl->iakl", l_g, self.r_grid)
        r_phi = np.einsum("ia,iakl->ikl", l_th, r_tmp)
        k2_tmp = np.einsum("ib,abkl->iakl", l_g, self.k2_grid)
        k2_phi = np.einsum("ia,iakl->ikl", l_th, k2_tmp)
        return r_phi, k2_phi

    def interpolate_unwind(
        self,
        theta_rad: np.ndarray,
        gamma: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Interpolate downward unwinding operators ``(r_stack, a_lap)``.

        Parameters:
            theta_rad: 1D array of interior dihedral angles in radians.
            gamma: Optional 1D array of arm-length ratios.

        Returns:
            Tuple ``(r_stack_phi, a_lap_phi)`` of shapes
            ``(n_stations, n_deep, 4*p_u, 4*p_u)`` and
            ``(n_stations, 4*p_u, 2*p_u)``.
        """
        if self.r_stack_grid is None:
            raise ValueError(
                "ChebyshevWedgeRCIPTable was built with include_unwind=False"
            )
        l_th, l_g = self._interp_weights(theta_rad, gamma)
        if len(self.log_gamma_nodes) == 1:
            r_st = np.einsum("ia,amkl->imkl", l_th, self.r_stack_grid[:, 0])
            a_lp = np.einsum("ia,akl->ikl", l_th, self.a_lap_grid[:, 0])
            return r_st, a_lp
        r_tmp = np.einsum("ib,abmkl->iamkl", l_g, self.r_stack_grid)
        r_st = np.einsum("ia,iamkl->imkl", l_th, r_tmp)
        a_tmp = np.einsum("ib,abkl->iakl", l_g, self.a_lap_grid)
        a_lp = np.einsum("ia,iakl->ikl", l_th, a_tmp)
        return r_st, a_lp


def build_chebyshev_wedge_rcip_table(
    theta_min: float,
    theta_max: float,
    p_u: int,
    n_deep: int,
    *,
    m_theta: int = 12,
    gamma_min: float = 1.0,
    gamma_max: float = 1.0,
    m_gamma: int | None = None,
    include_unwind: bool = True,
    use_doubling: bool = True,
    basis: str = "dyadic_rcip",
    power_band: tuple[float, float] = (0.5, 50.0),
    power_tol: float = 1e-12,
    power_outer_shells: int = 2,
) -> ChebyshevWedgeRCIPTable:
    """Build a Chebyshev-in-``theta`` (or ``(theta, log(gamma))``) RCIP table.

    Samples Chebyshev nodes of the first kind across ``[theta_min, theta_max]``
    (zero periodicity or symmetry assumptions on the ridge curve) and, when
    ``gamma_max > gamma_min``, across ``[log(gamma_min), log(gamma_max)]``.

    Parameters:
        theta_min: Minimum dihedral angle in radians.
        theta_max: Maximum dihedral angle in radians.
        p_u: Across-edge Gauss-Legendre order per panel.
        n_deep: Number of dyadic refinement levels compressed per sample.
        m_theta: Number of Chebyshev nodes in ``theta`` (default ``12``).
        gamma_min: Minimum arm-length ratio ``L_- / L_+`` (default ``1.0``).
        gamma_max: Maximum arm-length ratio ``L_- / L_+`` (default ``1.0``).
        m_gamma: Optional Chebyshev node count in ``log(gamma)`` (defaults to
            ``1`` when ``gamma_min == gamma_max``, else ``7``).
        include_unwind: If ``True``, store intermediate ``r_stack`` operators
            for downward density reconstruction.
        use_doubling: If ``True``, use Redheffer binary squaring when
            ``include_unwind=False``.
        basis: ``"dyadic_rcip"`` (default) or ``"power_band"``.
        power_band: Power range ``(beta_min, beta_max)`` for
            ``basis="power_band"``.
        power_tol: Truncation tolerance for ``basis="power_band"``.
        power_outer_shells: Outer dyadic shells around the power-band tip.

    Returns:
        :class:`ChebyshevWedgeRCIPTable` ready for barycentric interpolation.
    """
    t0 = time.perf_counter()
    if m_theta < 2:
        raise ValueError(f"m_theta must be >= 2, got {m_theta}")
    has_gamma_var = gamma_max > gamma_min * (1.0 + 1e-12)
    mg = (7 if has_gamma_var else 1) if m_gamma is None else int(m_gamma)
    if mg < 1:
        raise ValueError(f"m_gamma must be >= 1, got {mg}")

    ct_th = np.cos(np.pi * (2 * np.arange(m_theta) + 1) / (2 * m_theta))
    theta_nodes = (
        0.5 * (theta_min + theta_max) + 0.5 * (theta_max - theta_min) * ct_th
    )

    lg_min = math.log(gamma_min)
    lg_max = math.log(gamma_max)
    if mg == 1:
        log_gamma_nodes = np.array([0.5 * (lg_min + lg_max)], dtype=float)
    else:
        ct_g = np.cos(np.pi * (2 * np.arange(mg) + 1) / (2 * mg))
        log_gamma_nodes = 0.5 * (lg_min + lg_max) + 0.5 * (lg_max - lg_min) * ct_g

    n_cb = 4 * p_u
    n_sh = 2 * p_u
    r_grid = np.empty((m_theta, mg, n_cb, n_cb), dtype=float)
    k2_grid = np.empty((m_theta, mg, n_cb, n_cb), dtype=float)
    a_lap_grid = np.empty((m_theta, mg, n_cb, n_sh), dtype=float)
    r_stack_grid: np.ndarray | None = (
        np.empty((m_theta, mg, n_deep, n_cb, n_cb), dtype=float)
        if include_unwind
        else None
    )
    n_stars = 0

    for it, th in enumerate(theta_nodes):
        for ig, lg in enumerate(log_gamma_nodes):
            blk = build_2d_wedge_rcip_block(
                float(th),
                math.exp(float(lg)),
                p_u,
                n_deep,
                include_unwind=include_unwind,
                use_doubling=use_doubling,
                basis=basis,
                power_band=power_band,
                power_tol=power_tol,
                power_outer_shells=power_outer_shells,
            )
            r_grid[it, ig] = blk.r_cb
            k2_grid[it, ig] = blk.k_2d_coarse
            a_lap_grid[it, ig] = blk.a_lap
            if r_stack_grid is not None and blk.r_stack is not None:
                r_stack_grid[it, ig] = blk.r_stack
            n_stars = blk.n_doubling_stars

    return ChebyshevWedgeRCIPTable(
        theta_nodes=theta_nodes,
        log_gamma_nodes=log_gamma_nodes,
        p_u=p_u,
        n_deep=n_deep,
        r_grid=r_grid,
        k2_grid=k2_grid,
        a_lap_grid=a_lap_grid,
        r_stack_grid=r_stack_grid,
        setup_time_s=time.perf_counter() - t0,
        n_doubling_stars_per_node=n_stars,
    )
