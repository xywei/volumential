# SPDX-License-Identifier: MIT
"""Closed-loop 2D L-shape Lippmann-Schwinger GMRES solver and box mesh."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.sparse.linalg import LinearOperator, gmres

from volumential.fmm.composite_ls_solver._kernels import (
    QuadraticCoeff,
    _eval_2d_box_potential_points,
    _eval_2d_box_potential_tensor,
    _get_gl,
    _safe_rel_norm,
)
from volumential.fmm.composite_ls_solver._lshape_rcip import (
    LShapeRCIPBoundary,
    _build_lshape_almansi_lift_matrices,
    _cauchy_panel_weights_leg,
    _eval_lshape_dl_potential,
    build_lshape_rcip_boundary,
)


@dataclass(frozen=True)
class UniformLShapeBoxMesh:
    """Strictly uniform (zero-grading) box mesh tiling the 2D L-shape."""

    n_per_unit: int
    box_order: int
    box_h: float
    box_centers: np.ndarray
    box_grid_idx: np.ndarray
    nodes_x: np.ndarray
    nodes_y: np.ndarray
    weights: np.ndarray
    near_tables: dict[tuple[int, int], np.ndarray]
    v_inv: np.ndarray
    w_1d: np.ndarray


def build_lshape_uniform_boxes(
    n_per_unit: int = 2,
    box_order: int = 8,
) -> UniformLShapeBoxMesh:
    """Tile the 2D L-shape ``[-1,1]^2 \\ (0,1)^2`` with uniform square boxes."""
    h = 1.0 / n_per_unit
    xi, wi = _get_gl(box_order)
    v_inv = np.linalg.inv(legvander(xi, box_order - 1))

    centers: list[tuple[float, float]] = []
    grid_idx: list[tuple[int, int]] = []
    for ix in range(-n_per_unit, n_per_unit):
        for iy in range(-n_per_unit, n_per_unit):
            if ix >= 0 and iy >= 0:
                continue
            centers.append(((ix + 0.5) * h, (iy + 0.5) * h))
            grid_idx.append((ix, iy))

    centers_arr = np.asarray(centers, dtype=np.float64)
    grid_idx_arr = np.asarray(grid_idx, dtype=np.int64)
    n_boxes = len(centers)

    loc_x, loc_y = np.meshgrid(0.5 * h * xi, 0.5 * h * xi, indexing="ij")
    loc_w = np.outer(0.5 * h * wi, 0.5 * h * wi).ravel()
    loc_x_flat = loc_x.ravel()
    loc_y_flat = loc_y.ravel()

    n_loc = box_order * box_order
    nodes_x = np.empty(n_boxes * n_loc, dtype=np.float64)
    nodes_y = np.empty_like(nodes_x)
    weights = np.empty_like(nodes_x)
    for b in range(n_boxes):
        sl = slice(b * n_loc, (b + 1) * n_loc)
        nodes_x[sl] = centers_arr[b, 0] + loc_x_flat
        nodes_y[sl] = centers_arr[b, 1] + loc_y_flat
        weights[sl] = loc_w

    # Fast 1D-separable tensor precomputation of all 9 relative near-field tables
    near_tables: dict[tuple[int, int], np.ndarray] = {}
    for d_ix in (-1, 0, 1):
        for d_iy in (-1, 0, 1):
            near_tables[(d_ix, d_iy)] = _eval_2d_box_potential_tensor(
                xi + 2.0 * d_ix, xi + 2.0 * d_iy, h, box_order, v_inv
            )

    return UniformLShapeBoxMesh(
        n_per_unit=n_per_unit,
        box_order=box_order,
        box_h=h,
        box_centers=centers_arr,
        box_grid_idx=grid_idx_arr,
        nodes_x=nodes_x,
        nodes_y=nodes_y,
        weights=weights,
        near_tables=near_tables,
        v_inv=v_inv,
        w_1d=wi,
    )


def _build_lshape_box_volume_operator(
    mesh: UniformLShapeBoxMesh,
) -> np.ndarray:
    """Assemble exact box-to-box volume potential matrix on uniform L-shape."""
    n_loc = mesh.box_order * mesh.box_order
    n_boxes = len(mesh.box_centers)

    dx = mesh.nodes_x[:, None] - mesh.nodes_x[None, :]
    dy = mesh.nodes_y[:, None] - mesh.nodes_y[None, :]
    r2 = dx * dx + dy * dy
    np.fill_diagonal(r2, 1.0)
    v_mat = (-1.0 / (4.0 * np.pi)) * np.log(r2) * mesh.weights[None, :]

    for bi in range(n_boxes):
        ix_i, iy_i = int(mesh.box_grid_idx[bi, 0]), int(mesh.box_grid_idx[bi, 1])
        sl_i = slice(bi * n_loc, (bi + 1) * n_loc)
        for bj in range(n_boxes):
            d_ix = ix_i - int(mesh.box_grid_idx[bj, 0])
            d_iy = iy_i - int(mesh.box_grid_idx[bj, 1])
            if abs(d_ix) <= 1 and abs(d_iy) <= 1:
                sl_j = slice(bj * n_loc, (bj + 1) * n_loc)
                v_mat[sl_i, sl_j] = mesh.near_tables[(d_ix, d_iy)]
    return v_mat


def _build_lshape_box_to_targets_operator(
    mesh: UniformLShapeBoxMesh,
    x_tgt: np.ndarray,
    y_tgt: np.ndarray,
) -> np.ndarray:
    """Assemble exact box-to-arbitrary-targets 2D volume potential matrix."""
    n_loc = mesh.box_order * mesh.box_order
    n_boxes = len(mesh.box_centers)
    half_h = 0.5 * mesh.box_h

    dx = x_tgt[:, None] - mesh.nodes_x[None, :]
    dy = y_tgt[:, None] - mesh.nodes_y[None, :]
    r2 = np.maximum(dx * dx + dy * dy, 1e-300)
    out = (-1.0 / (4.0 * np.pi)) * np.log(r2) * mesh.weights[None, :]

    for bj in range(n_boxes):
        cx = float(mesh.box_centers[bj, 0])
        cy = float(mesh.box_centers[bj, 1])
        xr = (x_tgt - cx) / half_h
        yr = (y_tgt - cy) / half_h
        near_idx = np.where((np.abs(xr) <= 2.5) & (np.abs(yr) <= 2.5))[0]
        if len(near_idx) > 0:
            sl_j = slice(bj * n_loc, (bj + 1) * n_loc)
            out[near_idx, sl_j] = _eval_2d_box_potential_points(
                xr[near_idx],
                yr[near_idx],
                mesh.box_h,
                mesh.box_order,
                mesh.v_inv,
            )
    return out


class ExactLShapeSingularSolution:
    """Exact analytic ``r^(2/3)``-singular solution of ``(-Delta + c(x)) u = f``.

    Constructs ``u_exact = u_smooth + u_0 - u_1 + u_2 - u_3`` where
    ``u_0 = r^(2/3) sin(2/3 (theta - pi/2))`` is the exact 270-degree L-shape
    corner singularity and ``-Delta u_j = c(x) u_{j-1}`` is solved analytically
    in polar harmonics, so the forcing ``f = (-Delta + c) u_smooth - c u_3`` is
    ``C^6`` smooth (``r^(20/3)``) while ``u_exact`` carries the full genuine
    ``r^(2/3)`` corner singularity and its variable-coefficient cascade.
    """

    def __init__(
        self,
        coeff: QuadraticCoeff,
        *,
        sing_amp: float = 1.0,
        cascade_depth: int = 3,
    ) -> None:
        self.coeff = coeff
        self.sing_amp = float(sing_amp)
        self.cascade_depth = int(cascade_depth)
        u0_terms: list[tuple[float, float, float, bool]] = [
            (self.sing_amp, 2.0 / 3.0, 2.0 / 3.0, True)
        ]
        self._layers: list[list[tuple[float, float, float, bool]]] = [u0_terms]
        for _ in range(self.cascade_depth):
            prev = self._layers[-1]
            c_prev = self._multiply_by_c(prev)
            self._layers.append(self._invert_neg_laplacian(c_prev))

    def _multiply_by_c(
        self,
        terms: list[tuple[float, float, float, bool]],
    ) -> list[tuple[float, float, float, bool]]:
        """Multiply polar expansion by ``c0 + c1x x + c1y y + c2 r^2``."""
        c0 = self.coeff.c0
        c1x = self.coeff.c1[0]
        c1y = self.coeff.c1[1]
        c2 = self.coeff.c2
        accum: dict[tuple[int, int, bool], float] = {}

        def _add(amp: float, beta_3: int, mu_3: int, is_sin: bool) -> None:
            if abs(amp) < 1e-16:
                return
            if mu_3 < 0:
                mu_3 = -mu_3
                if is_sin:
                    amp = -amp
            if mu_3 == 0 and is_sin:
                return
            key = (beta_3, mu_3, is_sin)
            accum[key] = accum.get(key, 0.0) + amp

        for amp, beta, mu, is_sin in terms:
            b3 = round(3.0 * beta)
            m3 = round(3.0 * mu)
            _add(c0 * amp, b3, m3, is_sin)
            _add(c2 * amp, b3 + 6, m3, is_sin)
            _add(0.5 * c1y * amp, b3 + 3, m3 + 3, is_sin)
            _add(0.5 * c1y * amp, b3 + 3, m3 - 3, is_sin)
            if is_sin:
                _add(0.5 * c1x * amp, b3 + 3, m3 + 3, False)
                _add(-0.5 * c1x * amp, b3 + 3, m3 - 3, False)
            else:
                _add(-0.5 * c1x * amp, b3 + 3, m3 + 3, True)
                _add(0.5 * c1x * amp, b3 + 3, m3 - 3, True)

        return [
            (val, b3 / 3.0, m3 / 3.0, is_sin)
            for (b3, m3, is_sin), val in accum.items()
            if abs(val) > 1e-16
        ]

    @staticmethod
    def _invert_neg_laplacian(
        terms: list[tuple[float, float, float, bool]],
    ) -> list[tuple[float, float, float, bool]]:
        """Solve ``-Delta(a_new r^(beta+2) trig) = a r^beta trig``."""
        out: list[tuple[float, float, float, bool]] = []
        for amp, beta, mu, is_sin in terms:
            denom = -((beta + 2.0) ** 2 - mu * mu)
            if abs(denom) < 1e-12:
                raise ValueError(
                    f"Resonant polar harmonic encountered: beta={beta}, mu={mu}"
                )
            out.append((amp / denom, beta + 2.0, mu, is_sin))
        return out

    @staticmethod
    def _eval_polar_terms(
        terms: list[tuple[float, float, float, bool]],
        x: np.ndarray,
        y: np.ndarray,
    ) -> np.ndarray:
        """Evaluate a polar harmonic expansion in ``phi = theta - pi/2``."""
        r = np.hypot(x, y)
        theta = np.mod(np.arctan2(y, x), 2.0 * np.pi)
        theta = np.where((np.abs(y) < 1e-14) & (x > 0.0), 2.0 * np.pi, theta)
        phi = theta - 0.5 * np.pi
        out = np.zeros_like(r, dtype=np.float64)
        for amp, beta, mu, is_sin in terms:
            trig = np.sin(mu * phi) if is_sin else np.cos(mu * phi)
            out += amp * (r**beta) * trig
        return out

    @staticmethod
    def _u_smooth_and_neg_lap(
        x: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Smooth bulk component and its negative Laplacian."""
        dx = x + 0.35
        dy = y + 0.4
        r2 = dx * dx + dy * dy
        alp = 0.6
        g_val = np.exp(-alp * r2)
        neg_lap_g = -(4.0 * alp * alp * r2 - 4.0 * alp) * g_val

        kx, ky = 1.1, -0.8
        w_val = 0.35 * np.cos(kx * x + ky * y)
        neg_lap_w = (kx * kx + ky * ky) * w_val
        return g_val + w_val, neg_lap_g + neg_lap_w

    def eval_u(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Evaluate the exact singular solution ``u_exact(x, y)``."""
        u_sm, _ = self._u_smooth_and_neg_lap(x, y)
        out = u_sm.copy()
        for idx, layer in enumerate(self._layers):
            sign = 1.0 if (idx % 2 == 0) else -1.0
            out += sign * self._eval_polar_terms(layer, x, y)
        return out

    def eval_rhs(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Evaluate the ``C^6``-smooth forcing ``f = (-Delta + c(x)) u_exact``."""
        u_sm, neg_lap_sm = self._u_smooth_and_neg_lap(x, y)
        c_val = self.coeff.eval_2d(x, y)
        last_sign = 1.0 if (self.cascade_depth % 2 == 0) else -1.0
        u_last = self._eval_polar_terms(self._layers[-1], x, y)
        return neg_lap_sm + c_val * u_sm + last_sign * c_val * u_last


@dataclass(frozen=True)
class CompositeLSSolveResult:
    """Result summary for the 2D L-shape closed-loop Lippmann-Schwinger solve."""

    rel_err_interior: float
    max_err_interior: float
    l2_density_err: float
    gmres_iters: int
    gmres_residual: float
    n_volume_boxes: int
    n_volume_dofs: int
    n_boundary_dofs: int
    zero_volume_grading: bool
    lift_depth: int
    solve_ms: float
    setup_ms: float
    u_interior: np.ndarray
    u_exact_interior: np.ndarray | None


def _default_lshape_interior_targets() -> tuple[np.ndarray, np.ndarray]:
    """Return representative interior check points across all 3 L-shape arms."""
    pts = np.array(
        [
            [-0.45, 0.55],
            [-0.65, 0.25],
            [-0.25, 0.72],
            [-0.55, -0.55],
            [-0.25, -0.30],
            [-0.08, -0.06],
            [0.35, -0.45],
            [0.65, -0.25],
            [0.20, -0.75],
            [-0.04, 0.12],
        ],
        dtype=np.float64,
    )
    return pts[:, 0], pts[:, 1]


def solve_lshape_composite_ls(
    coeff: QuadraticCoeff,
    rhs_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    bc_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    n_per_unit: int = 4,
    box_order: int = 8,
    lift_depth: int = 1,
    n_gl_bdy: int = 16,
    n_sub_reentrant: int = 28,
    n_sub_convex: int = 16,
    rtol: float = 1e-12,
    maxiter: int = 80,
    exact_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    check_targets: tuple[np.ndarray, np.ndarray] | None = None,
    bdy: LShapeRCIPBoundary | None = None,
) -> CompositeLSSolveResult:
    """Solve ``(-Delta + c(x)) u = f`` on the 2D L-shape via closed-loop GMRES.

    Represents the solution jointly as ``u = v_box + w_0 - w_1`` (for
    ``lift_depth == 1``, exact iterated Green + Almansi quadratic lifting)
    or ``u = v_box + w_0`` (for ``lift_depth == 0``, naive unfitted boxcode),
    solving simultaneously for the smooth coarse-box density ``rho_box`` and
    the RCIP-compressed boundary density ``sigma_tilde`` via GMRES.
    """
    if lift_depth not in (0, 1):
        raise ValueError(f"lift_depth must be 0 or 1, got {lift_depth}")

    t_setup0 = time.perf_counter()
    if bdy is None:
        bdy = build_lshape_rcip_boundary(
            n_gl=n_gl_bdy,
            n_sub_reentrant=n_sub_reentrant,
            n_sub_convex=n_sub_convex,
        )
    mesh = build_lshape_uniform_boxes(
        n_per_unit=n_per_unit, box_order=box_order
    )
    v_box_vol = _build_lshape_box_volume_operator(mesh)
    v_box_bdy = _build_lshape_box_to_targets_operator(
        mesh, np.real(bdy.z_coarse), np.imag(bdy.z_coarse)
    )

    n_vol = len(mesh.nodes_x)
    n_bdy = bdy.n_coarse_dofs
    c_vol = coeff.eval_2d(mesh.nodes_x, mesh.nodes_y)
    z_vol = mesh.nodes_x + 1j * mesh.nodes_y

    dl_vol_mat: np.ndarray | None = None
    mw1_vol: np.ndarray | None = None
    ms1_vol: np.ndarray | None = None
    mw1_bdy: np.ndarray | None = None
    ms1_bdy: np.ndarray | None = None

    if lift_depth == 0:
        dz_f = bdy.t_fine * bdy.w_fine
        dl_vol_mat = np.real(
            (-1.0 / (2j * np.pi))
            * (dz_f[None, :] / (bdy.z_fine[None, :] - z_vol[:, None]))
        )
        n_gl = bdy.n_gl
        for j, (za, zb) in enumerate(bdy.fine_panels):
            z_mid = 0.5 * (za + zb)
            z_half = 0.5 * (zb - za)
            idx_c = np.where(np.abs((z_vol - z_mid) / z_half) < 1.8)[0]
            if len(idx_c) > 0:
                sl_j = slice(j * n_gl, (j + 1) * n_gl)
                w_gl = dz_f[None, sl_j] / (
                    bdy.z_fine[None, sl_j] - z_vol[idx_c, None]
                )
                w_ho = _cauchy_panel_weights_leg(
                    za, zb, z_vol[idx_c], bdy.leg_inv, is_self=False
                )
                dl_vol_mat[idx_c, sl_j] += np.real(
                    (-1.0 / (2j * np.pi)) * (w_ho - w_gl)
                )
    else:
        mw1_vol, ms1_vol = _build_lshape_almansi_lift_matrices(
            bdy, mesh.nodes_x, mesh.nodes_y, coeff, level=1, patch_close=True
        )
        mw1_bdy, ms1_bdy = _build_lshape_almansi_lift_matrices(
            bdy,
            np.real(bdy.z_coarse),
            np.imag(bdy.z_coarse),
            coeff,
            level=1,
            patch_close=True,
        )

    setup_ms = (time.perf_counter() - t_setup0) * 1e3

    rhs_vol = rhs_fn(mesh.nodes_x, mesh.nodes_y)
    rhs_bdy = -2.0 * bc_fn(np.real(bdy.z_coarse), np.imag(bdy.z_coarse))
    rhs_vec = np.concatenate([rhs_vol, rhs_bdy])

    def _matvec(x_vec: np.ndarray) -> np.ndarray:
        rho_box = x_vec[:n_vol]
        sigma_tilde = x_vec[n_vol:]

        v_vol = v_box_vol @ rho_box
        v_bdy = v_box_bdy @ rho_box
        bdy_res = bdy.rcip_operator @ sigma_tilde - 2.0 * v_bdy

        if lift_depth == 0:
            assert dl_vol_mat is not None
            sigma_fine = bdy.reconstruct_mat @ sigma_tilde
            w0_vol = dl_vol_mat @ sigma_fine
            vol_res = rho_box + c_vol * (v_vol + w0_vol)
            return np.concatenate([vol_res, bdy_res])

        # Live holomorphic traces F = w + i w* directly from live sigma_tilde
        assert mw1_vol is not None and ms1_vol is not None
        assert mw1_bdy is not None and ms1_bdy is not None
        f_bdy = bdy.trace_mat @ sigma_tilde
        w_live = np.real(f_bdy)
        wstar_live = np.imag(f_bdy)

        # Exact quadratic Almansi Green lift w_1 = V[c * w_0]
        w1_vol = mw1_vol @ w_live + ms1_vol @ wstar_live
        w1_bdy = mw1_bdy @ w_live + ms1_bdy @ wstar_live

        vol_res = rho_box + c_vol * v_vol - c_vol * w1_vol
        bdy_res = bdy_res + 2.0 * w1_bdy
        return np.concatenate([vol_res, bdy_res])

    lin_op = cast(Any, LinearOperator)(
        shape=(n_vol + n_bdy, n_vol + n_bdy),
        matvec=_matvec,
        dtype=np.float64,
    )

    n_iters = 0

    def _callback(_rk: Any) -> None:
        nonlocal n_iters
        n_iters += 1

    t_solve0 = time.perf_counter()
    sol_vec, info = gmres(
        lin_op,
        rhs_vec,
        rtol=rtol,
        atol=0.0,
        restart=min(60, maxiter),
        maxiter=maxiter,
        callback=_callback,
        callback_type="pr_norm",
    )
    solve_ms = (time.perf_counter() - t_solve0) * 1e3
    if info < 0:
        raise RuntimeError(f"GMRES breakdown with info={info}")
    res_norm = _safe_rel_norm(
        float(np.linalg.norm(_matvec(sol_vec) - rhs_vec)),
        float(np.linalg.norm(rhs_vec)),
    )

    if check_targets is None:
        xt, yt = _default_lshape_interior_targets()
    else:
        xt, yt = check_targets

    rho_sol = sol_vec[:n_vol]
    sigma_tilde_sol = sol_vec[n_vol:]
    sigma_fine_sol = bdy.reconstruct_mat @ sigma_tilde_sol

    v_box_tgt = _build_lshape_box_to_targets_operator(mesh, xt, yt) @ rho_sol
    w0_tgt = _eval_lshape_dl_potential(bdy, xt + 1j * yt, sigma_fine_sol)
    u_tgt = v_box_tgt + w0_tgt

    if lift_depth == 1:
        f_bdy_sol = bdy.trace_mat @ sigma_tilde_sol
        w_sol = np.real(f_bdy_sol)
        wstar_sol = np.imag(f_bdy_sol)
        mw1_t, ms1_t = _build_lshape_almansi_lift_matrices(
            bdy, xt, yt, coeff, level=1, patch_close=True
        )
        u_tgt = u_tgt - (mw1_t @ w_sol + ms1_t @ wstar_sol)

    # Measure continuous L2(Omega) density representation error on oversampled
    # 2*box_order quadrature inside each box (shows exact O(h^(5/3)) stall
    # for naive lift_depth=0 vs spectral/high-order accuracy for lifted!)
    l2_density_err = float("nan")
    u_ex_tgt: np.ndarray | None = None
    rel_err = float("nan")
    max_err = float("nan")
    if exact_fn is not None:
        u_ex_tgt = exact_fn(xt, yt)
        err = u_tgt - u_ex_tgt
        rel_err = _safe_rel_norm(
            float(np.linalg.norm(err)), float(np.linalg.norm(u_ex_tgt))
        )
        max_err = float(np.max(np.abs(err)))

        # Oversampled 1D interpolation from box_order GL nodes -> 2*box_order GL
        n_over = 2 * box_order
        xi_o, wi_o = _get_gl(n_over)
        interp_1d = legvander(xi_o, box_order - 1) @ mesh.v_inv
        half_h = 0.5 * mesh.box_h
        ox_g, oy_g = np.meshgrid(half_h * xi_o, half_h * xi_o, indexing="ij")
        ow_loc = np.outer(half_h * wi_o, half_h * wi_o).ravel()
        n_loc = box_order * box_order
        n_boxes = len(mesh.box_centers)
        rho_over_all = np.empty(n_boxes * n_over * n_over, dtype=np.float64)
        x_over_all = np.empty_like(rho_over_all)
        y_over_all = np.empty_like(rho_over_all)
        w_over_all = np.tile(ow_loc, n_boxes)
        n_oloc = n_over * n_over
        for b, (cx, cy) in enumerate(mesh.box_centers):
            rho_b = rho_sol[b * n_loc : (b + 1) * n_loc].reshape(
                box_order, box_order
            )
            sl_o = slice(b * n_oloc, (b + 1) * n_oloc)
            rho_over_all[sl_o] = (interp_1d @ rho_b @ interp_1d.T).ravel()
            x_over_all[sl_o] = cx + ox_g.ravel()
            y_over_all[sl_o] = cy + oy_g.ravel()

        if lift_depth == 0:
            rho_ref = rhs_fn(x_over_all, y_over_all) - coeff.eval_2d(
                x_over_all, y_over_all
            ) * exact_fn(x_over_all, y_over_all)
        else:
            w0_o = _eval_lshape_dl_potential(
                bdy, x_over_all + 1j * y_over_all, sigma_fine_sol
            )
            rho_ref = rhs_fn(x_over_all, y_over_all) - coeff.eval_2d(
                x_over_all, y_over_all
            ) * (exact_fn(x_over_all, y_over_all) - w0_o)
        err_sq = float(np.sum(w_over_all * ((rho_over_all - rho_ref) ** 2)))
        ref_sq = float(np.sum(w_over_all * (rho_ref**2)))
        l2_density_err = math.sqrt(err_sq / max(ref_sq, 1e-300))

    return CompositeLSSolveResult(
        rel_err_interior=rel_err,
        max_err_interior=max_err,
        l2_density_err=l2_density_err,
        gmres_iters=n_iters,
        gmres_residual=res_norm,
        n_volume_boxes=len(mesh.box_centers),
        n_volume_dofs=n_vol,
        n_boundary_dofs=n_bdy,
        zero_volume_grading=True,
        lift_depth=lift_depth,
        solve_ms=solve_ms,
        setup_ms=setup_ms,
        u_interior=u_tgt,
        u_exact_interior=u_ex_tgt,
    )


def compare_lshape_naive_vs_composite(
    coeff: QuadraticCoeff | None = None,
    *,
    n_per_unit_list: tuple[int, ...] = (2, 4),
    box_order: int = 8,
) -> dict[str, Any]:
    """Compare naive unfitted boxcode GMRES against lifted composite GMRES."""
    if coeff is None:
        coeff = QuadraticCoeff(c0=1.5, c1=(0.4, -0.3), c2=0.6)
    exact = ExactLShapeSingularSolution(coeff, sing_amp=1.0, cascade_depth=3)
    bdy = build_lshape_rcip_boundary(
        n_gl=16, n_sub_reentrant=28, n_sub_convex=16
    )

    naive_rows: list[dict[str, Any]] = []
    lifted_rows: list[dict[str, Any]] = []

    for n_pu in n_per_unit_list:
        for depth, bucket in ((0, naive_rows), (1, lifted_rows)):
            res = solve_lshape_composite_ls(
                coeff,
                exact.eval_rhs,
                exact.eval_u,
                n_per_unit=n_pu,
                box_order=box_order,
                lift_depth=depth,
                exact_fn=exact.eval_u,
                bdy=bdy,
            )
            bucket.append(
                {
                    "n_per_unit": n_pu,
                    "h": 1.0 / n_pu,
                    "n_boxes": res.n_volume_boxes,
                    "n_vol_dofs": res.n_volume_dofs,
                    "n_bdy_dofs": res.n_boundary_dofs,
                    "rel_err_interior": res.rel_err_interior,
                    "max_err_interior": res.max_err_interior,
                    "l2_density_err": res.l2_density_err,
                    "gmres_iters": res.gmres_iters,
                    "gmres_residual": res.gmres_residual,
                    "solve_ms": round(res.solve_ms, 2),
                }
            )

    naive_density_rate = float("nan")
    naive_pot_rate = float("nan")
    if len(naive_rows) >= 2:
        h0 = naive_rows[0]["h"]
        h1 = naive_rows[-1]["h"]
        d0 = naive_rows[0]["l2_density_err"]
        d1 = naive_rows[-1]["l2_density_err"]
        p0 = naive_rows[0]["rel_err_interior"]
        p1 = naive_rows[-1]["rel_err_interior"]
        if d0 > 0.0 and d1 > 0.0:
            naive_density_rate = float(math.log(d0 / d1) / math.log(h0 / h1))
        if p0 > 0.0 and p1 > 0.0:
            naive_pot_rate = float(math.log(p0 / p1) / math.log(h0 / h1))

    per_level_summary: list[dict[str, Any]] = []
    for n_row, l_row in zip(naive_rows, lifted_rows, strict=True):
        per_level_summary.append(
            {
                "n_per_unit": n_row["n_per_unit"],
                "h": n_row["h"],
                "n_boxes": n_row["n_boxes"],
                "naive_rel_err": n_row["rel_err_interior"],
                "lifted_rel_err": l_row["rel_err_interior"],
                "pot_error_reduction": float(
                    n_row["rel_err_interior"]
                    / max(l_row["rel_err_interior"], 1e-16)
                ),
                "naive_l2_density_err": n_row["l2_density_err"],
                "lifted_l2_density_err": l_row["l2_density_err"],
                "density_error_reduction": float(
                    n_row["l2_density_err"]
                    / max(l_row["l2_density_err"], 1e-16)
                ),
                "naive_gmres_iters": n_row["gmres_iters"],
                "lifted_gmres_iters": l_row["gmres_iters"],
            }
        )

    return {
        "domain": "2D_270deg_L_shape",
        "method_context": (
            "Truncated 1-step Multiple Reciprocity Method (Nowak & Brebbia "
            "1989) with Almansi polynomial peeling coupled to unfitted "
            "coarse-box volume potentials"
        ),
        "box_order": box_order,
        "zero_volume_grading": True,
        "naive_lift0": naive_rows,
        "composite_lifted": lifted_rows,
        "per_level_summary": per_level_summary,
        "naive_empirical_density_rate": naive_density_rate,
        "naive_empirical_pot_rate": naive_pot_rate,
        "error_reduction_factor": per_level_summary[-1]["pot_error_reduction"],
        "density_error_reduction_factor": per_level_summary[-1][
            "density_error_reduction"
        ],
    }

