# SPDX-License-Identifier: MIT
"""RCIP-compatible corner options, compressed operators, and dyadic recursion."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from volumential.fmm.corner_power_band._dd_linalg import (
    _gauss_legendre_rule,
    _legendre_interp_matrix,
)
from volumential.fmm.corner_power_band.basis import (
    PowerBandCornerBasis,
    build_power_band_basis,
)
from volumential.fmm.corner_power_band.geometry import (
    _kernel_alpha,
    _pde_dtype,
    _validate_pde,
)


# ---------------------------------------------------------------------------
# RCIP-compatible corner options, compressed operator R, and dyadic recursion
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CornerOptions:
    """Configuration for a 2D corner discretization and RCIP interface.

    Parameters:
        basis: Corner basis choice: ``"power_band"`` or ``"dyadic_rcip"``.
        band: Power range ``(beta_min, beta_max)`` for Dirichlet densities
            (default ``(0.5, 50.0)``).
        power_tol: Truncation tolerance for the power-band table.
        kind: Boundary condition kind (``"dirichlet"`` or ``"neumann"``).
        n_coarse: Gauss-Legendre order per coarse panel (default ``16``).
        split_corner_value: Whether to subtract the corner density constant
            when evaluating near-corner gradients.
        project_rings: Whether to project out the constant mode on every
            dyadic ring during backward recursion unwinding.
        outer_shells: Number of outer dyadic RCIP shells wrapped around the
            terminal power-band block (``0`` replaces the entire dyadic tail;
            ``m > 0`` places the power-band block on ``[0, H * 2**-m]`` and
            runs ``m`` outer Gauss-Legendre shells).
        include_constant: Optional override for the Dirichlet constant mode
            in the power-band basis.
        pde: Governing 2D PDE: ``"laplace"`` (default), ``"yukawa"``, or
            ``"helmholtz"``.
        param: Positive screening parameter :math:`\\kappa` (Yukawa) or
            wavenumber :math:`k` (Helmholtz); ignored for Laplace.
    """

    basis: str = "power_band"
    band: tuple[float, float] = (0.5, 50.0)
    power_tol: float = 1e-15
    kind: str = "dirichlet"
    n_coarse: int = 16
    split_corner_value: bool = True
    project_rings: bool = True
    outer_shells: int = 0
    include_constant: bool | None = None
    pde: str = "laplace"
    param: float = 0.0


@dataclass(frozen=True)
class _DyadicShellLevel:
    """One 6-panel dyadic RCIP shell step for downward density unwinding."""

    u_mat: np.ndarray
    v_mat: np.ndarray
    x_mat: np.ndarray
    r_prev: np.ndarray
    scale_factor: float


def _rcip_prolong_restrict_1d(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return 1-panel coarse-to-2-half interpolation and moment restriction."""
    x, w, _ = _gauss_legendre_rule(n)
    interp_mat = _legendre_interp_matrix(
        n, np.concatenate([0.5 * (x - 1.0), 0.5 * (x + 1.0)])
    )
    w_fine = 0.5 * np.concatenate([w, w])
    restrict_mat = (w_fine[:, None] * interp_mat) / w[None, :]
    return interp_mat, restrict_mat


def _rcip_step_ccw(
    r_prev: np.ndarray,
    u_mat: np.ndarray,
    v_mat: np.ndarray,
    d_oo: np.ndarray,
    interp_1d: np.ndarray,
    restrict_1d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Perform one Helsing RCIP block step in CCW 4-panel star ordering.

    Star panels are ordered ``[side1_out, side1_in, side0_in, side0_out]``,
    with 6-panel refined blocks split into inner 4 panels ``1..4`` and outer
    2 panels ``0, 5``.
    """
    n = interp_1d.shape[1]
    m = 2 * n
    va = v_mat @ r_prev
    x_mat = np.linalg.inv(d_oo - va @ u_mat)
    au = r_prev @ u_mat

    w_au = np.vstack([restrict_1d.T @ au[:m], restrict_1d.T @ au[m:]])
    va_p = np.hstack([va[:, :m] @ interp_1d, va[:, m:] @ interp_1d])
    g_mat = w_au @ x_mat

    r_left = np.vstack([restrict_1d.T @ r_prev[:m], restrict_1d.T @ r_prev[m:]])
    r_center = np.hstack([r_left[:, :m] @ interp_1d, r_left[:, m:] @ interp_1d])

    r_next = np.empty((4 * n, 4 * n), dtype=np.result_type(r_prev, d_oo))
    inner = np.r_[n : 3 * n]
    outer = np.r_[0:n, 3 * n : 4 * n]
    r_next[np.ix_(inner, inner)] = r_center + g_mat @ va_p
    r_next[np.ix_(inner, outer)] = -g_mat
    r_next[np.ix_(outer, inner)] = -x_mat @ va_p
    r_next[np.ix_(outer, outer)] = x_mat
    return r_next, x_mat


def _wedge_opposite_kernel(
    r_tgt: np.ndarray,
    r_src: np.ndarray,
    opening_angle: float,
    kind: str,
    *,
    pde: str = "laplace",
    param: float = 0.0,
) -> np.ndarray:
    """Evaluate opposite-side straight-wedge kernel ``K~`` without weights.

    For Dirichlet (``K~ = -2K``) returns ``+alpha(r) * r_t * sin(om)/(pi*|d|^2)``;
    for Neumann (``K~ = 2K'``) returns ``-alpha(r) * r_s * sin(om)/(pi*|d|^2)``.
    """
    sin_om = math.sin(opening_angle)
    sin_half = math.sin(0.5 * opening_angle)
    rt = r_tgt[:, None]
    rs = r_src[None, :]
    diff = rt - rs
    r2 = diff * diff + (4.0 * sin_half * sin_half) * rt * rs
    base = (
        (sin_om / math.pi) * (rt / r2)
        if kind == "dirichlet"
        else -(sin_om / math.pi) * (rs / r2)
    )
    if pde == "laplace":
        return base
    return _kernel_alpha(np.sqrt(r2), pde, param) * base


def _wedge_6panel_blocks_ccw(
    opening_angle: float,
    n_coarse: int,
    kind: str,
    *,
    aspect_ratio: float = 1.0,
    pde: str = "laplace",
    param: float = 0.0,
    shell_radius: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 6-panel straight-wedge blocks ``(k_in, u, v, d_oo)`` in CCW order.

    Panels on side 1 (scaled by ``aspect_ratio``) run CW-to-CCW from outer to
    tip: ``[1, 2], [1/2, 1], [0, 1/2]`` (reversed nodes), scaled by
    ``2 * shell_radius``. Panels on side 0 (unit scale) run from tip to outer:
    ``[0, 1/2], [1/2, 1], [1, 2]``.
    """
    pde_n, p_val = _validate_pde(pde, param)
    dtype = _pde_dtype(pde_n)
    gx, gw, _ = _gauss_legendre_rule(n_coarse)
    phys = 2.0 * float(shell_radius)
    specs = [
        (1, 1.0, 2.0, aspect_ratio * phys),
        (1, 0.5, 1.0, aspect_ratio * phys),
        (1, 0.0, 0.5, aspect_ratio * phys),
        (0, 0.0, 0.5, phys),
        (0, 0.5, 1.0, phys),
        (0, 1.0, 2.0, phys),
    ]
    r_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    b_list: list[int] = []
    for branch, a, b, scale in specs:
        sgn = 1.0 if branch == 0 else -1.0
        r_list.append(scale * (0.5 * (a + b) + 0.5 * (b - a) * sgn * gx))
        w_list.append(scale * 0.5 * (b - a) * gw)
        b_list.append(branch)

    n_tot = 6 * n_coarse
    k_full = np.zeros((n_tot, n_tot), dtype=dtype)
    for i in range(6):
        sl_i = slice(i * n_coarse, (i + 1) * n_coarse)
        for j in range(6):
            if b_list[i] == b_list[j]:
                continue
            sl_j = slice(j * n_coarse, (j + 1) * n_coarse)
            k_full[sl_i, sl_j] = (
                _wedge_opposite_kernel(
                    r_list[i],
                    r_list[j],
                    opening_angle,
                    kind,
                    pde=pde_n,
                    param=p_val,
                )
                * w_list[j][None, :]
            )
    inner = np.r_[n_coarse : 5 * n_coarse]
    outer = np.r_[0:n_coarse, 5 * n_coarse : 6 * n_coarse]
    k_in = k_full[np.ix_(inner, inner)]
    u_mat = k_full[np.ix_(inner, outer)]
    v_mat = k_full[np.ix_(outer, inner)]
    d_oo = np.eye(2 * n_coarse, dtype=dtype) + k_full[np.ix_(outer, outer)]
    return k_in, u_mat, v_mat, d_oo


def _ccw_to_rcip3d_permutation(n_coarse: int) -> np.ndarray:
    """Return index permutation from CCW star order to ``[C+, C-, B+, B-]``.

    CCW star panels are ``[side1_out(rev), side1_in(rev), side0_in, side0_out]``.
    ``rcip_3d`` ordering (matching ``WedgeRCIPBlock.r_cb`` in
    :mod:`volumential.fmm.recursive_3d_rcip`) is
    ``[side0_in(asc), side1_in(asc), side0_out(asc), side1_out(asc)]``.
    """
    n = n_coarse
    idx_s0_in = np.arange(2 * n, 3 * n)
    idx_s1_in = np.arange(n, 2 * n)[::-1]
    idx_s0_out = np.arange(3 * n, 4 * n)
    idx_s1_out = np.arange(0, n)[::-1]
    return np.concatenate([idx_s0_in, idx_s1_in, idx_s0_out, idx_s1_out])


@dataclass(frozen=True)
class CornerBlock:
    """Compressed corner operator ``R`` and expansion handle for a 2D corner.

    Provides the shared interface between ``basis="power_band"``, hybrid
    power-band-in-dyadic-recursion, and ``basis="dyadic_rcip"`` on a 4-panel
    corner zone :math:`[0, H]` on both incident sides.

    Parameters:
        opening_angle: Interior opening angle :math:`\\omega \\in (0, 2\\pi)`.
        kind: ``"dirichlet"`` or ``"neumann"``.
        basis_type: ``"power_band"``, ``"hybrid_power_band_rcip"``, or
            ``"dyadic_rcip"``.
        n_coarse: Gauss-Legendre order per coarse star panel.
        panel_ordering: ``"ccw"`` (2D polygon counterclockwise star) or
            ``"rcip_3d"`` (``[C+, C-, B+, B-]`` ordering for 3D edge RCIP).
        aspect_ratio: Ratio ``H_side1 / H_side0`` (default ``1.0``).
        prolongation: Matrix ``P`` mapping coarse star values (``4*n_coarse``)
            to inner band RHS values (``2*num_nodes``), or ``None`` for pure
            dyadic RCIP.
        compressed_inverse: Compressed inverse matrix ``R`` of shape
            ``(4*n_coarse, 4*n_coarse)``.
        inner_matrix: 2-side power-band system matrix ``A_bb = I + K_bb``
            (ordered ``[side 1, side 0]``), or ``None`` for pure dyadic RCIP.
        inner_lu: LU factorization of ``inner_matrix`` for fast expansion.
        power_basis: Underlying :class:`PowerBandCornerBasis`, if applicable.
        outer_shells: Number of outer dyadic shells above the terminal block.
        coupled_star_lu: LU factorization of the coupled inner-band + outer-Gauss
            4-panel star system for exact power-band/hybrid expansion.
        rcip_levels: Outer dyadic shell records for exact downward unwinding.
        rcip_fixed_blocks: Tuple ``(u, v, r_star, x_star)`` for pure
            fixed-point dyadic RCIP unwinding.
    """

    opening_angle: float
    kind: str
    basis_type: str
    n_coarse: int
    panel_ordering: str
    aspect_ratio: float
    prolongation: np.ndarray | None
    compressed_inverse: np.ndarray
    inner_matrix: np.ndarray | None
    inner_lu: tuple[np.ndarray, np.ndarray] | None
    power_basis: PowerBandCornerBasis | None
    outer_shells: int
    coupled_star_lu: tuple[np.ndarray, np.ndarray] | None = None
    rcip_levels: tuple[_DyadicShellLevel, ...] | None = None
    rcip_fixed_blocks: (
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
    ) = None

    def expand(
        self,
        coarse_rhs: np.ndarray,
        *,
        corner_radius: float = 1.0,
        project_rings: bool = False,
        deep_levels: int = 45,
    ) -> list[tuple[int, float, float, np.ndarray]]:
        """Expand coarse star RHS values into fine panel density samples.

        Parameters:
            coarse_rhs: 1D array of length ``4 * n_coarse`` in
                ``self.panel_ordering`` containing the right-hand side on the
                4 coarse star panels.
            corner_radius: Physical corner zone length ``H`` on side 0
                (side 1 has length ``aspect_ratio * H``).
            project_rings: If ``True``, subtract the corner-extrapolated
                constant mode from the inner RHS after each dyadic shell step
                (relevant when ``outer_shells > 0`` or ``dyadic_rcip``).
            deep_levels: Number of downward shells to unwind for pure
                fixed-point ``dyadic_rcip``.

        Returns:
            List of ``(branch, r_lo, r_hi, values)`` tuples, where
            ``branch in (0, 1)`` (0 = leaving side, 1 = arriving side),
            ``[r_lo, r_hi]`` is the panel's radial interval, and ``values``
            contains the density at Gauss-Legendre nodes ordered in
            counterclockwise boundary orientation (ascending ``r`` on branch 0,
            descending ``r`` on branch 1).
        """
        y = np.asarray(
            coarse_rhs,
            dtype=np.result_type(np.asarray(coarse_rhs), self.compressed_inverse),
        ).copy()
        n = self.n_coarse
        if self.panel_ordering == "rcip_3d":
            perm = _ccw_to_rcip3d_permutation(n)
            y_ccw = np.empty_like(y)
            y_ccw[perm] = y
            y = y_ccw

        interp_1d, _ = _rcip_prolong_restrict_1d(n)
        ev_tip_s1 = _legendre_interp_matrix(n, np.array([1.0]))[0]
        ev_tip_s0 = _legendre_interp_matrix(n, np.array([-1.0]))[0]

        def _project_ccw(vec: np.ndarray) -> np.ndarray:
            out = vec.copy()
            c1 = ev_tip_s1 @ out[n : 2 * n]
            c0 = ev_tip_s0 @ out[2 * n : 3 * n]
            out[: 2 * n] -= c1
            out[2 * n :] -= c0
            return out

        panels_out: list[tuple[int, float, float, np.ndarray]] = []
        h_cur = float(corner_radius)
        h_scale_1 = self.aspect_ratio

        def _unwind_step(
            vec: np.ndarray,
            u_m: np.ndarray,
            v_m: np.ndarray,
            x_m: np.ndarray,
            r_m: np.ndarray,
            h_val: float,
        ) -> tuple[np.ndarray, float]:
            p_vec = np.concatenate(
                [interp_1d @ vec[n : 2 * n], interp_1d @ vec[2 * n : 3 * n]]
            )
            q_vec = np.concatenate([vec[:n], vec[3 * n :]])
            w_out = x_m @ (q_vec - v_m @ (r_m @ p_vec))
            next_v = p_vec - u_m @ w_out
            if project_rings:
                next_v = _project_ccw(next_v)
            panels_out.append(
                (1, 0.5 * h_val * h_scale_1, h_val * h_scale_1, w_out[:n])
            )
            panels_out.append((0, 0.5 * h_val, h_val, w_out[n:]))
            return next_v, 0.5 * h_val

        if self.rcip_levels:
            if project_rings:
                y = _project_ccw(y)
            for lvl in reversed(self.rcip_levels):
                y, h_cur = _unwind_step(
                    y, lvl.u_mat, lvl.v_mat, lvl.x_mat, lvl.r_prev, h_cur
                )

        if self.basis_type == "dyadic_rcip":
            if self.rcip_fixed_blocks is not None:
                if project_rings and not self.rcip_levels:
                    y = _project_ccw(y)
                u_mat, v_mat, r_star, x_star = self.rcip_fixed_blocks
                n_tail = (
                    max(0, deep_levels - len(self.rcip_levels))
                    if self.rcip_levels
                    else deep_levels
                )
                for _ in range(n_tail):
                    y, h_cur = _unwind_step(y, u_mat, v_mat, x_star, r_star, h_cur)
                tip_vals = r_star @ y
            else:
                r_base = (
                    self.rcip_levels[0].r_prev
                    if self.rcip_levels
                    else self.compressed_inverse
                )
                tip_vals = r_base @ y
            panels_out.extend(
                [
                    (1, 0.5 * h_cur * h_scale_1, h_cur * h_scale_1, tip_vals[:n]),
                    (1, 0.0, 0.5 * h_cur * h_scale_1, tip_vals[n : 2 * n]),
                    (0, 0.0, 0.5 * h_cur, tip_vals[2 * n : 3 * n]),
                    (0, 0.5 * h_cur, h_cur, tip_vals[3 * n :]),
                ]
            )
            return panels_out

        assert self.power_basis is not None
        assert self.prolongation is not None
        assert self.coupled_star_lu is not None
        pb = self.power_basis
        p_ccw = self.prolongation
        if self.panel_ordering == "rcip_3d":
            perm = _ccw_to_rcip3d_permutation(n)
            p_ccw = np.empty_like(self.prolongation)
            p_ccw[:, perm] = self.prolongation

        sol_vec = lu_solve(self.coupled_star_lu, p_ccw @ y)
        n_b = pb.num_nodes
        y_band_s1 = sol_vec[:n_b]
        y_band_s0 = sol_vec[n_b : 2 * n_b]
        y_out_s1 = sol_vec[2 * n_b : 2 * n_b + n]
        y_out_s0 = sol_vec[2 * n_b + n :]

        panels_out.append((1, 0.5 * h_cur * h_scale_1, h_cur * h_scale_1, y_out_s1))
        panels_out.append((0, 0.5 * h_cur, h_cur, y_out_s0))

        h_in = 0.5 * h_cur
        rho_s1 = pb.fine_interp @ y_band_s1
        rho_s0 = pb.fine_interp @ y_band_s0
        nf = pb.n_fine_per_panel
        edges = pb.fine_edges
        for q in range(len(edges) - 1):
            a_e = float(edges[q])
            b_e = float(edges[q + 1])
            sl = slice(q * nf, (q + 1) * nf)
            panels_out.append(
                (
                    1,
                    h_in * h_scale_1 * a_e,
                    h_in * h_scale_1 * b_e,
                    rho_s1[sl][::-1],
                )
            )
            panels_out.append((0, h_in * a_e, h_in * b_e, rho_s0[sl]))
        return panels_out


def build_power_band_corner_operator(
    opening_angle: float,
    options: CornerOptions | None = None,
    *,
    panel_ordering: str = "ccw",
    aspect_ratio: float = 1.0,
    corner_radius: float = 1.0,
) -> CornerBlock:
    """Build the power-band compressed corner operator ``R`` for a 2D wedge.

    Forms the 2-side power-band corner system :math:`A_{bb} = I + K_{bb}` on
    a straight wedge of opening angle ``opening_angle`` for Laplace, Yukawa,
    or Helmholtz and compresses it onto the 4-panel coarse RCIP star via
    :math:`R = W_c^{-1} M A_{bb}^{-1} P`. When ``options.outer_shells > 0``,
    wraps ``outer_shells`` outer Gauss-Legendre dyadic shells around it.

    Parameters:
        opening_angle: Interior corner opening angle in radians
            (``0 < opening_angle < 2*pi``).
        options: :class:`CornerOptions` controlling the band, tolerance,
            boundary condition kind, PDE/parameter, coarse panel order, and
            outer shells.
        panel_ordering: ``"ccw"`` or ``"rcip_3d"``.
        aspect_ratio: Positive ratio ``H_side1 / H_side0`` (default ``1.0``).
        corner_radius: Physical corner zone length ``H`` on side 0 (used for
            scale-dependent Yukawa/Helmholtz kernels; ignored for Laplace).

    Returns:
        :class:`CornerBlock` ready to plug into a coarse BIE or RCIP solver.
    """
    if not (0.0 < opening_angle < 2.0 * math.pi):
        raise ValueError(f"opening_angle must lie in (0, 2*pi), got {opening_angle}")
    if aspect_ratio <= 0.0:
        raise ValueError(f"aspect_ratio must be positive, got {aspect_ratio}")
    if panel_ordering not in ("ccw", "rcip_3d"):
        raise ValueError(
            f"panel_ordering must be 'ccw' or 'rcip_3d', got {panel_ordering!r}"
        )

    opts = CornerOptions() if options is None else options
    pde_n, p_val = _validate_pde(opts.pde, opts.param)
    dtype = _pde_dtype(pde_n)
    pb = build_power_band_basis(
        band=opts.band,
        tol=opts.power_tol,
        kind=opts.kind,
        n_coarse=opts.n_coarse,
        include_constant=opts.include_constant,
    )
    n_b = pb.num_nodes
    nc = opts.n_coarse
    scale_t = pb.nodes**pb.weight_exponent
    h_tip = (
        float(corner_radius) * (2.0 ** (-opts.outer_shells))
        if pde_n != "laplace"
        else 1.0
    )

    r_t1 = 0.5 * h_tip * aspect_ratio * pb.nodes
    r_s1 = 0.5 * h_tip * aspect_ratio * pb.fine_nodes
    w_s1 = 0.5 * h_tip * aspect_ratio * pb.fine_weights
    r_t0 = 0.5 * h_tip * pb.nodes
    r_s0 = 0.5 * h_tip * pb.fine_nodes
    w_s0 = 0.5 * h_tip * pb.fine_weights

    k_10 = (
        scale_t[:, None]
        * (
            _wedge_opposite_kernel(
                r_t1, r_s0, opening_angle, opts.kind, pde=pde_n, param=p_val
            )
            * w_s0[None, :]
        )
        @ pb.fine_interp
    )
    k_01 = (
        scale_t[:, None]
        * (
            _wedge_opposite_kernel(
                r_t0, r_s1, opening_angle, opts.kind, pde=pde_n, param=p_val
            )
            * w_s1[None, :]
        )
        @ pb.fine_interp
    )

    a_bb = np.eye(2 * n_b, dtype=dtype)
    a_bb[:n_b, n_b:] = k_10
    a_bb[n_b:, :n_b] = k_01
    lu_bb = lu_factor(a_bb)

    p_in_1d, m_in_1d, w_in_1d = pb.coarse_prolongation_and_moments(
        nc, single_panel=True
    )
    wm_in_1d = m_in_1d / w_in_1d[:, None]
    gx, gw, _ = _gauss_legendre_rule(nc)
    r_o1 = h_tip * aspect_ratio * (0.75 - 0.25 * gx)
    w_o1 = h_tip * aspect_ratio * 0.25 * gw
    r_o0 = h_tip * (0.75 + 0.25 * gx)
    w_o0 = h_tip * 0.25 * gw

    k_io = np.zeros((2 * n_b, 2 * nc), dtype=dtype)
    k_io[:n_b, nc:] = (
        scale_t[:, None]
        * _wedge_opposite_kernel(
            r_t1, r_o0, opening_angle, opts.kind, pde=pde_n, param=p_val
        )
        * w_o0[None, :]
    )
    k_io[n_b:, :nc] = (
        scale_t[:, None]
        * _wedge_opposite_kernel(
            r_t0, r_o1, opening_angle, opts.kind, pde=pde_n, param=p_val
        )
        * w_o1[None, :]
    )

    k_oi = np.zeros((2 * nc, 2 * n_b), dtype=dtype)
    k_oi[:nc, n_b:] = (
        _wedge_opposite_kernel(
            r_o1, r_s0, opening_angle, opts.kind, pde=pde_n, param=p_val
        )
        * w_s0[None, :]
    ) @ pb.fine_interp
    k_oi[nc:, :n_b] = (
        _wedge_opposite_kernel(
            r_o0, r_s1, opening_angle, opts.kind, pde=pde_n, param=p_val
        )
        * w_s1[None, :]
    ) @ pb.fine_interp

    k_oo = np.zeros((2 * nc, 2 * nc), dtype=dtype)
    k_oo[:nc, nc:] = (
        _wedge_opposite_kernel(
            r_o1, r_o0, opening_angle, opts.kind, pde=pde_n, param=p_val
        )
        * w_o0[None, :]
    )
    k_oo[nc:, :nc] = (
        _wedge_opposite_kernel(
            r_o0, r_o1, opening_angle, opts.kind, pde=pde_n, param=p_val
        )
        * w_o1[None, :]
    )

    a_star = np.block([[a_bb, k_io], [k_oi, np.eye(2 * nc, dtype=dtype) + k_oo]])
    lu_star = lu_factor(a_star)

    p_ccw = np.zeros((2 * n_b + 2 * nc, 4 * nc), dtype=float)
    p_ccw[:n_b, nc : 2 * nc] = p_in_1d[:, ::-1]
    p_ccw[n_b : 2 * n_b, 2 * nc : 3 * nc] = p_in_1d
    p_ccw[2 * n_b : 2 * n_b + nc, :nc] = np.eye(nc, dtype=float)
    p_ccw[2 * n_b + nc :, 3 * nc :] = np.eye(nc, dtype=float)

    wm_ccw = np.zeros((4 * nc, 2 * n_b + 2 * nc), dtype=float)
    wm_ccw[:nc, 2 * n_b : 2 * n_b + nc] = np.eye(nc, dtype=float)
    wm_ccw[nc : 2 * nc, :n_b] = wm_in_1d[::-1, :]
    wm_ccw[2 * nc : 3 * nc, n_b : 2 * n_b] = wm_in_1d
    wm_ccw[3 * nc :, 2 * n_b + nc :] = np.eye(nc, dtype=float)

    r_ccw = wm_ccw @ lu_solve(lu_star, p_ccw.astype(dtype))

    levels_list: list[_DyadicShellLevel] = []
    if opts.outer_shells > 0:
        interp_1d, restrict_1d = _rcip_prolong_restrict_1d(nc)
        r_cur = r_ccw
        u_lap = v_lap = d_lap = None
        if pde_n == "laplace":
            _, u_lap, v_lap, d_lap = _wedge_6panel_blocks_ccw(
                opening_angle, nc, opts.kind, aspect_ratio=aspect_ratio
            )
        for step_idx in range(opts.outer_shells):
            sf = 2.0 ** (step_idx + 1 - opts.outer_shells)
            if pde_n == "laplace":
                assert u_lap is not None and v_lap is not None and d_lap is not None
                u_mat, v_mat, d_oo = u_lap, v_lap, d_lap
            else:
                _, u_mat, v_mat, d_oo = _wedge_6panel_blocks_ccw(
                    opening_angle,
                    nc,
                    opts.kind,
                    aspect_ratio=aspect_ratio,
                    pde=pde_n,
                    param=p_val,
                    shell_radius=0.25 * float(corner_radius) * sf,
                )
            r_next, x_mat = _rcip_step_ccw(
                r_cur, u_mat, v_mat, d_oo, interp_1d, restrict_1d
            )
            levels_list.append(_DyadicShellLevel(u_mat, v_mat, x_mat, r_cur, sf))
            r_cur = r_next
        r_ccw = r_cur

    if panel_ordering == "rcip_3d":
        perm = _ccw_to_rcip3d_permutation(nc)
        r_out = r_ccw[np.ix_(perm, perm)]
        p_out = p_ccw[:, perm]
    else:
        r_out = r_ccw
        p_out = p_ccw

    btype = "hybrid_power_band_rcip" if opts.outer_shells > 0 else "power_band"
    return CornerBlock(
        opening_angle=float(opening_angle),
        kind=opts.kind.lower(),
        basis_type=btype,
        n_coarse=nc,
        panel_ordering=panel_ordering,
        aspect_ratio=float(aspect_ratio),
        prolongation=p_out,
        compressed_inverse=r_out,
        inner_matrix=a_bb,
        inner_lu=lu_bb,
        power_basis=pb,
        outer_shells=int(opts.outer_shells),
        coupled_star_lu=lu_star,
        rcip_levels=tuple(levels_list) if levels_list else None,
    )


def _rcip_fixed_point_ccw(
    r_init: np.ndarray,
    u_mat: np.ndarray,
    v_mat: np.ndarray,
    d_oo: np.ndarray,
    interp_1d: np.ndarray,
    restrict_1d: np.ndarray,
    max_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Iterate scale-invariant CCW RCIP steps to fixed point ``(R*, X*)``."""
    r_cur = r_init
    old_diff = 1.0
    x_last = np.eye(d_oo.shape[0], dtype=float)
    for _ in range(max_steps):
        r_next, x_last = _rcip_step_ccw(
            r_cur, u_mat, v_mat, d_oo, interp_1d, restrict_1d
        )
        diff = float(
            np.linalg.norm(r_next - r_cur) / max(np.linalg.norm(r_next), 1e-300)
        )
        r_cur = r_next
        if diff < 4e-16 or (diff < 1e-13 and diff > 0.75 * old_diff):
            break
        old_diff = diff
    return r_cur, x_last


def build_dyadic_rcip_corner_operator(
    opening_angle: float,
    *,
    kind: str = "dirichlet",
    n_coarse: int = 16,
    n_levels: int | None = None,
    panel_ordering: str = "ccw",
    aspect_ratio: float = 1.0,
    max_fixed_point_steps: int = 400,
    pde: str = "laplace",
    param: float = 0.0,
    corner_radius: float = 1.0,
) -> CornerBlock:
    """Build a reference dyadic RCIP compressed corner operator ``R``.

    Constructs the Helsing RCIP compressed inverse on the 4-panel corner star
    for Laplace, Yukawa, or Helmholtz. For Yukawa/Helmholtz, starts from the
    scale-invariant Laplace fixed point :math:`R^*` at an asymptotically small
    tip radius and marches outer physical-scale dyadic shells up to
    ``corner_radius``.

    Parameters:
        opening_angle: Interior corner opening angle in radians.
        kind: ``"dirichlet"`` or ``"neumann"``.
        n_coarse: Gauss-Legendre order per coarse star panel.
        n_levels: Fixed number of dyadic recursion steps, or ``None`` to
            iterate to the wedge fixed point :math:`R^*`.
        panel_ordering: ``"ccw"`` or ``"rcip_3d"``.
        aspect_ratio: Positive ratio ``H_side1 / H_side0``.
        max_fixed_point_steps: Maximum iterations for fixed-point convergence.
        pde: ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: Screening parameter (Yukawa) or wavenumber (Helmholtz).
        corner_radius: Physical corner zone length ``H`` on side 0.

    Returns:
        :class:`CornerBlock` with ``basis_type="dyadic_rcip"``.
    """
    kind_norm = kind.lower()
    if kind_norm not in ("dirichlet", "neumann"):
        raise ValueError(f"kind must be 'dirichlet' or 'neumann', got {kind!r}")
    if panel_ordering not in ("ccw", "rcip_3d"):
        raise ValueError(
            f"panel_ordering must be 'ccw' or 'rcip_3d', got {panel_ordering!r}"
        )
    pde_n, p_val = _validate_pde(pde, param)
    dtype = _pde_dtype(pde_n)

    interp_1d, restrict_1d = _rcip_prolong_restrict_1d(n_coarse)
    k_in, u_mat, v_mat, d_oo = _wedge_6panel_blocks_ccw(
        opening_angle, n_coarse, kind_norm, aspect_ratio=aspect_ratio
    )
    r_cur = np.linalg.inv(np.eye(4 * n_coarse, dtype=float) + k_in)

    levels_list: list[_DyadicShellLevel] | None = None
    fixed_blocks: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    if pde_n != "laplace":
        r_star, x_last = _rcip_fixed_point_ccw(
            r_cur, u_mat, v_mat, d_oo, interp_1d, restrict_1d, max_fixed_point_steps
        )
        fixed_blocks = (
            u_mat.astype(dtype),
            v_mat.astype(dtype),
            r_star.astype(dtype),
            x_last.astype(dtype),
        )
        m_phys = (
            int(n_levels)
            if n_levels is not None
            else max(
                24,
                math.ceil(math.log2(max(p_val * float(corner_radius), 1e-6) / 1e-7)),
            )
        )
        levels_list = []
        r_cur = r_star.astype(dtype)
        for idx in range(m_phys):
            sf = 2.0 ** (idx + 1 - m_phys)
            _, u_s, v_s, d_s = _wedge_6panel_blocks_ccw(
                opening_angle,
                n_coarse,
                kind_norm,
                aspect_ratio=aspect_ratio,
                pde=pde_n,
                param=p_val,
                shell_radius=0.25 * float(corner_radius) * sf,
            )
            r_next, x_s = _rcip_step_ccw(
                r_cur, u_s, v_s, d_s, interp_1d, restrict_1d
            )
            levels_list.append(_DyadicShellLevel(u_s, v_s, x_s, r_cur, sf))
            r_cur = r_next
    elif n_levels is not None:
        levels_list = []
        for idx in range(n_levels):
            r_next, x_mat = _rcip_step_ccw(
                r_cur, u_mat, v_mat, d_oo, interp_1d, restrict_1d
            )
            levels_list.append(
                _DyadicShellLevel(
                    u_mat, v_mat, x_mat, r_cur, 2.0 ** (idx + 1 - n_levels)
                )
            )
            r_cur = r_next
    else:
        r_cur, x_last = _rcip_fixed_point_ccw(
            r_cur, u_mat, v_mat, d_oo, interp_1d, restrict_1d, max_fixed_point_steps
        )
        fixed_blocks = (u_mat, v_mat, r_cur, x_last)

    if panel_ordering == "rcip_3d":
        perm = _ccw_to_rcip3d_permutation(n_coarse)
        r_out = r_cur[np.ix_(perm, perm)]
    else:
        r_out = r_cur

    return CornerBlock(
        opening_angle=float(opening_angle),
        kind=kind_norm,
        basis_type="dyadic_rcip",
        n_coarse=n_coarse,
        panel_ordering=panel_ordering,
        aspect_ratio=float(aspect_ratio),
        prolongation=None,
        compressed_inverse=r_out,
        inner_matrix=None,
        inner_lu=None,
        power_basis=None,
        outer_shells=len(levels_list) if levels_list is not None else 0,
        rcip_levels=tuple(levels_list) if levels_list is not None else None,
        rcip_fixed_blocks=fixed_blocks,
    )
