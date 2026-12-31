# SPDX-License-Identifier: MIT
"""Mixed Dirichlet/Neumann 2D polygon Laplace/Yukawa/Helmholtz power-band solver."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import Any

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.linalg.lapack import get_lapack_funcs

from volumential.fmm.corner_power_band._dd_linalg import (
    _gauss_legendre_rule,
    _gauss_unit_interval,
    _legendre_interp_matrix,
)
from volumential.fmm.corner_power_band.basis import (
    PowerBandCornerBasis,
    build_power_band_basis,
)
from volumential.fmm.corner_power_band.eval import (
    _evaluate_panel_potential_and_grad,
    _expand_pb_local_panels,
    _far_dirichlet_diff_action,
    _group_panels_by_order,
    _solve_neumann_corner_dyadic,
)
from volumential.fmm.corner_power_band.geometry import (
    BoundaryPoints2D,
    PolygonDomain2D,
    ShiftedChebyshevSideFit,
    _boundary_displacements,
    _BoundaryPanel,
    _coarse_polygon_mesh,
    _free_space_green_2d,
    _kernel_alpha,
    _kernel_alpha_beta,
    _panel_points,
    _pde_dtype,
    _validate_pde,
)
from volumential.fmm.corner_power_band.operator import (
    CornerOptions,
    build_power_band_corner_operator,
)


def _eval_mixed_harmonic_basis(
    v_mix: np.ndarray, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate smooth Lagrange harmonic basis ``phi_m(z)`` and ``f_m'(z)``."""
    z_arr = np.asarray(z, dtype=complex)
    m_cnt = len(v_mix)
    phi = np.empty((len(z_arr), m_cnt), dtype=float)
    dphi = np.empty((len(z_arr), m_cnt), dtype=complex)
    if m_cnt == 1:
        phi[:, 0], dphi[:, 0] = 1.0, 0.0 + 0.0j
        return phi, dphi
    for i in range(m_cnt):
        denom = 1.0 + 0.0j
        li = np.ones(len(z_arr), dtype=complex)
        dli = np.zeros(len(z_arr), dtype=complex)
        for j in range(m_cnt):
            if j != i:
                denom *= complex(v_mix[i] - v_mix[j])
                dz = z_arr - v_mix[j]
                dli = dli * dz + li
                li = li * dz
        phi[:, i], dphi[:, i] = np.real(li / denom), dli / denom
    return phi, dphi


def _eval_mixed_pde_basis(
    domain: PolygonDomain2D,
    v_mix: np.ndarray,
    z: np.ndarray,
    pde: str,
    param: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate smooth PDE basis ``(phi, gx, gy)`` with ``phi_m(V_k)=delta_mk``."""
    if pde == "laplace":
        phi, dphi = _eval_mixed_harmonic_basis(v_mix, z)
        return phi, np.real(dphi), -np.imag(dphi)
    z_arr, m_cnt = np.asarray(z, dtype=complex), len(v_mix)
    center = complex(np.mean(domain.vertices))
    r_ext = 2.0 * max(
        float(np.max(np.abs(domain.vertices - center))), 0.5 * domain.diameter
    )
    angs = np.angle(v_mix - center)
    if m_cnt > 1:
        sa = np.sort(angs)
        if (
            float(np.min(np.diff(np.concatenate([sa, [sa[0] + 2.0 * math.pi]]))))
            < 0.2
        ):
            angs = 2.0 * math.pi * np.arange(m_cnt) / m_cnt + 0.37
    w_ext = center + r_ext * np.exp(1j * angs)
    c_inv = np.linalg.inv(
        _free_space_green_2d(np.abs(v_mix[:, None] - w_ext[None, :]), pde, param)
    )
    disp = z_arr[:, None] - w_ext[None, :]
    r_arr = np.abs(disp)
    alpha, _ = _kernel_alpha_beta(r_arr, pde, param)
    fac = -alpha / (2.0 * math.pi * r_arr * r_arr)
    return (
        _free_space_green_2d(r_arr, pde, param) @ c_inv,
        (fac * disp.real) @ c_inv,
        (fac * disp.imag) @ c_inv,
    )


def _slp_diff_from_tip(
    d0: np.ndarray, dz: np.ndarray, pde: str, param: float
) -> np.ndarray:
    """Evaluate ``-2 * (G_k(d0 + dz) - G_k(d0))`` without cancellation."""
    r0_sq = np.real(d0 * np.conj(d0))
    if pde == "laplace":
        ratio = (2.0 * np.real(np.conj(d0) * dz) + np.real(dz * np.conj(dz))) / r0_sq
        return 0.5 * np.log1p(ratio) / math.pi
    r0 = np.sqrt(r0_sq)
    dm = d0 + 0.5 * dz
    rm = np.abs(dm)
    am, _ = _kernel_alpha_beta(rm, pde, param)
    tay = (am / (math.pi * rm * rm)) * np.real(np.conj(dm) * dz)
    direct = -2.0 * (
        _free_space_green_2d(np.abs(d0 + dz), pde, param)
        - _free_space_green_2d(r0, pde, param)
    )
    return np.where(np.abs(dz) < 1e-5 * np.maximum(r0, 1e-300), tay, direct)


def _mixed_ds_kernel_matrix(
    x_pts: BoundaryPoints2D,
    y_pts: BoundaryPoints2D,
    x_is_d: np.ndarray,
    y_is_d: np.ndarray,
    *,
    pde: str = "laplace",
    param: float = 0.0,
) -> np.ndarray:
    """Evaluate scaled mixed D+S kernel matrix without quadrature weights."""
    pde_n, p_val = _validate_pde(pde, param)
    is_lap = pde_n == "laplace"
    disp, same_side = _boundary_displacements(x_pts, y_pts)
    r2_raw = np.real(disp * np.conj(disp))
    same_pt = same_side & (r2_raw <= 1e-300)
    r2 = np.where(same_side if is_lap else same_pt, 1.0, r2_raw)
    kap_y = np.broadcast_to(y_pts.curvature[None, :], disp.shape)
    xd, yd = x_is_d[:, None], y_is_d[None, :]
    any_xd, any_xn = bool(np.any(x_is_d)), bool(np.any(~x_is_d))
    any_yd, any_yn = bool(np.any(y_is_d)), bool(np.any(~y_is_d))
    out = np.zeros(disp.shape, dtype=_pde_dtype(pde_n))

    if is_lap:
        r_arr, alpha, beta = None, 1.0, 0.0
    else:
        r_arr = np.sqrt(r2)
        alpha, beta = _kernel_alpha_beta(r_arr, pde_n, p_val)
    same_d = (kap_y / (2.0 * math.pi)) * alpha

    if any_xd and any_yd:
        u_y = np.real(disp * np.conj(y_pts.normal[None, :]))
        k_dd = np.where(
            same_pt,
            kap_y / (2.0 * math.pi),
            np.where(same_side, same_d, -alpha * u_y / (math.pi * r2)),
        )
        out = np.where(xd & yd, k_dd, out)
    if any_xd and any_yn:
        g_blk = (
            0.5 * np.log(r2) / math.pi
            if is_lap
            else -2.0 * _free_space_green_2d(r_arr, pde_n, p_val)
        )
        out = np.where(xd & (~yd), np.where(same_side, 0.0, g_blk), out)
    if any_xn and any_yn:
        u_x = np.real(disp * np.conj(x_pts.normal[:, None]))
        k_nn = np.where(
            same_pt,
            -kap_y / (2.0 * math.pi),
            np.where(same_side, -same_d, -alpha * u_x / (math.pi * r2)),
        )
        out = np.where((~xd) & (~yd), k_nn, out)
    if any_xn and any_yd:
        if is_lap:
            safe_d2 = np.where(same_side, 1.0 + 0.0j, disp * disp)
            k_nd = np.real(
                x_pts.normal[:, None]
                * (-y_pts.tangent[None, :] / (1j * math.pi * safe_d2))
            )
        else:
            u_y = np.real(disp * np.conj(y_pts.normal[None, :]))
            u_x = np.real(disp * np.conj(x_pts.normal[:, None]))
            nu_dot = np.real(x_pts.normal[:, None] * np.conj(y_pts.normal[None, :]))
            k_nd = (alpha / (math.pi * r2)) * (
                nu_dot - 2.0 * u_x * u_y / r2
            ) + 2.0 * beta * (u_x * u_y / r2)
        out = np.where((~xd) & yd, np.where(same_side, 0.0, k_nd), out)
    return out


def _solve_equilibrated_lu(
    a_sys: np.ndarray, rhs: np.ndarray
) -> tuple[np.ndarray, float, float]:
    """Solve ``a_sys @ x = rhs`` with column equilibration and SVD rank fallback."""
    col_norm = np.linalg.norm(a_sys, axis=0)
    col_norm = np.where(col_norm > 0.0, col_norm, 1.0)
    a_eq = a_sys / col_norm[None, :]
    lu_eq, piv_eq = lu_factor(a_eq)
    gecon: Any = get_lapack_funcs("gecon", (lu_eq,))
    rcond_val, _ = gecon(lu_eq, float(np.linalg.norm(a_eq, 1)))
    rcond_f = float(rcond_val)
    cond_est = (1.0 / rcond_f) if rcond_f > 0.0 else math.inf
    if rcond_f < 1e-16:
        sol_eq, _, _, _ = np.linalg.lstsq(a_eq, rhs, rcond=None)
    else:
        sol_eq = lu_solve((lu_eq, piv_eq), rhs)
    sol_vec = sol_eq / col_norm
    res = float(
        np.linalg.norm(a_sys @ sol_vec - rhs) / max(np.linalg.norm(rhs), 1e-300)
    )
    return sol_vec, cond_est, res


def _analytic_wedge_dlp_const(
    domain: PolygonDomain2D,
    corner_idx: int,
    h_j: float,
    targets_z: np.ndarray,
    corner_indices: np.ndarray | None,
    corner_offsets: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact Laplace DLP and gradient of constant 1 on corner wedge."""
    z_arr, v_j = np.asarray(targets_z, dtype=complex), domain.vertices[corner_idx]
    dz = (
        np.where(
            np.asarray(corner_indices, dtype=int) == corner_idx,
            np.asarray(corner_offsets, dtype=complex),
            z_arr - v_j,
        )
        if (corner_indices is not None and corner_offsets is not None)
        else (z_arr - v_j)
    )
    off_0 = BoundaryPoints2D(domain, corner_idx, 0, np.array([h_j])).offset[0]
    off_1 = BoundaryPoints2D(domain, corner_idx, 1, np.array([h_j])).offset[0]
    w0, w1, wv = off_0 - dz, off_1 - dz, -dz
    pot_u = -(np.angle(wv / w1) + np.angle(w0 / wv)) / (2.0 * math.pi)
    fp_u = (1.0 / w0 - 1.0 / w1) / (2j * math.pi)
    return pot_u, np.column_stack([np.real(fp_u), -np.imag(fp_u)])


def _eval_mixed_far_on_points(
    domain: PolygonDomain2D,
    far_d: Sequence[tuple[_BoundaryPanel, np.ndarray]],
    far_n: Sequence[tuple[_BoundaryPanel, np.ndarray]],
    x_pts: BoundaryPoints2D,
    x_is_d: np.ndarray,
    pde: str,
    param: float,
) -> np.ndarray:
    """Evaluate chunked mixed far-panel action on ``x_pts``."""
    out = np.zeros(len(x_pts), dtype=_pde_dtype(pde))
    for is_d_src, plist in ((True, far_d), (False, far_n)):
        by_ord: dict[int, list[tuple[_BoundaryPanel, np.ndarray]]] = {}
        for p, v in plist:
            by_ord.setdefault(len(v), []).append((p, v))
        for n_p, grp in by_ord.items():
            for st in range(0, len(grp), 64):
                chunk = grp[st : st + 64]
                y_g, w_g = _panel_points(domain, [p for p, _ in chunk], n_p)
                v_g = np.concatenate([v for _, v in chunk])
                k_m = _mixed_ds_kernel_matrix(
                    x_pts,
                    y_g,
                    x_is_d,
                    np.full(len(y_g), is_d_src, dtype=bool),
                    pde=pde,
                    param=param,
                )
                out += k_m @ (w_g * v_g)
    return out


def _eval_mixed_far_on_arm_interp(
    domain: PolygonDomain2D,
    far_d: Sequence[tuple[_BoundaryPanel, np.ndarray]],
    far_n: Sequence[tuple[_BoundaryPanel, np.ndarray]],
    corner_idx: int,
    br: int,
    is_d_br: bool,
    h_j: float,
    r_targets: np.ndarray,
    pde: str,
    param: float,
) -> np.ndarray:
    """Evaluate smooth mixed far-panel action on one arm via 3-segment GL fit."""
    out = np.zeros(len(r_targets), dtype=_pde_dtype(pde))
    n_fit = 20
    gx, _, _ = _gauss_legendre_rule(n_fit)
    for r_a, r_b in ((0.0, 0.25 * h_j), (0.25 * h_j, 0.6 * h_j), (0.6 * h_j, h_j)):
        m = (r_targets >= r_a) & (r_targets <= r_b * (1.0 + 1e-12))
        if not np.any(m):
            continue
        x_n = BoundaryPoints2D(
            domain, corner_idx, br, 0.5 * (r_a + r_b) + 0.5 * (r_b - r_a) * gx
        )
        f_n = _eval_mixed_far_on_points(
            domain,
            far_d,
            far_n,
            x_n,
            np.full(n_fit, is_d_br, dtype=bool),
            pde,
            param,
        )
        out[m] = (
            _legendre_interp_matrix(
                n_fit, (2.0 * r_targets[m] - (r_a + r_b)) / (r_b - r_a)
            )
            @ f_n
        )
    return out


def _dyadic_arm_panels(
    corner_idx: int, h_j: float, n_lvl: int, include_tip: bool = True
) -> list[_BoundaryPanel]:
    """Build CCW-ordered dyadic panels on both arms of ``corner_idx``."""
    edges = ([0.0] if include_tip else []) + [
        h_j * (2.0 ** (-k)) for k in range(n_lvl, -1, -1)
    ]
    segs = list(pairwise(edges))
    return [
        _BoundaryPanel(corner_idx, br, a_e, b_e)
        for br in (1, 0)
        for a_e, b_e in (list(reversed(segs)) if br == 1 else segs)
    ]


class MixedCornerBVPSolution:
    """Solved 2D mixed Dirichlet/Neumann BIE solution (Laplace/Yukawa/Helmholtz)."""

    def __init__(
        self,
        domain: PolygonDomain2D,
        side_kinds: tuple[str, ...],
        dirichlet_panels: list[tuple[_BoundaryPanel, np.ndarray]],
        neumann_panels: list[tuple[_BoundaryPanel, np.ndarray]],
        mixed_corners: tuple[int, ...],
        harmonic_coeffs: np.ndarray,
        options: CornerOptions,
        *,
        corner_radii: np.ndarray | None = None,
        dirichlet_data: Callable[[BoundaryPoints2D], np.ndarray] | None = None,
        neumann_data: Callable[[BoundaryPoints2D], np.ndarray] | None = None,
    ) -> None:
        self.domain = domain
        self.side_kinds = side_kinds
        self.dirichlet_panels = dirichlet_panels
        self.neumann_panels = neumann_panels
        self.mixed_corners = mixed_corners
        self.harmonic_coeffs = np.asarray(
            harmonic_coeffs, dtype=np.result_type(harmonic_coeffs, float)
        )
        self.options = options
        self.corner_radii = (
            0.5 * domain.shorter_side
            if corner_radii is None
            else np.asarray(corner_radii, dtype=float)
        )
        self.dirichlet_data = dirichlet_data
        self.neumann_data = neumann_data

    def split_corner_density(
        self,
        corner_idx: int,
        *,
        exact_data_diff: Callable[[int, np.ndarray], np.ndarray] | None = None,
        drop_constant_in_split: bool = True,
    ) -> tuple[
        float | complex,
        list[tuple[_BoundaryPanel, np.ndarray]],
        list[tuple[_BoundaryPanel, np.ndarray]],
        float,
    ]:
        """Stabilize near-corner densities at pure-D, pure-N, or mixed corner."""
        dom, nv = self.domain, self.domain.num_vertices
        pde_n, p_val = _validate_pde(self.options.pde, self.options.param)
        dtype = _pde_dtype(pde_n)
        h_j = float(self.corner_radii[corner_idx])
        d0 = self.side_kinds[corner_idx] == "dirichlet"
        d1 = self.side_kinds[(corner_idx - 1) % nv] == "dirichlet"
        v_mix = dom.vertices[list(self.mixed_corners)]
        far_d = [
            (p, v)
            for p, v in self.dirichlet_panels
            if not (p.corner == corner_idx and p.r_hi <= h_j * (1.0 + 1e-9))
        ]
        far_n = [
            (p, v)
            for p, v in self.neumann_panels
            if not (p.corner == corner_idx and p.r_hi <= h_j * (1.0 + 1e-9))
        ]

        if not d0 and not d1:
            if self.neumann_data is None:
                return (
                    0.0,
                    list(self.dirichlet_panels),
                    list(self.neumann_panels),
                    0.0,
                )
            nc = self.options.n_coarse
            star = _dyadic_arm_panels(corner_idx, h_j, 1, include_tip=True)
            x_s, _ = _panel_points(dom, star, nc)
            _, gx_p, gy_p = _eval_mixed_pde_basis(dom, v_mix, x_s.z, pde_n, p_val)
            dn_phi = (
                gx_p * x_s.normal.real[:, None] + gy_p * x_s.normal.imag[:, None]
            ) @ self.harmonic_coeffs
            rhs_star = (
                2.0 * np.asarray(self.neumann_data(x_s), dtype=dtype)
                - 2.0 * dn_phi
                - _eval_mixed_far_on_points(
                    dom,
                    far_d,
                    far_n,
                    x_s,
                    np.zeros(len(x_s), dtype=bool),
                    pde_n,
                    p_val,
                )
            )
            loc_n, tip_r = _solve_neumann_corner_dyadic(
                dom, corner_idx, h_j, nc, rhs_star, pde_n, p_val
            )
            return 0.0, list(self.dirichlet_panels), far_n + loc_n, tip_r

        if d0 != d1:
            if self.dirichlet_data is None or self.neumann_data is None:
                return (
                    0.0,
                    list(self.dirichlet_panels),
                    list(self.neumann_panels),
                    0.0,
                )
            n_lvl, nc_loc = 40, 10
            loc_panels = _dyadic_arm_panels(corner_idx, h_j, n_lvl, include_tip=True)
            x_loc, w_loc = _panel_points(dom, loc_panels, nc_loc)
            sw, n_loc = np.sqrt(w_loc), len(w_loc)
            loc_d = np.array(
                [self.side_kinds[int(s)] == "dirichlet" for s in x_loc.side]
            )
            d_idx, n_idx = np.nonzero(loc_d)[0], np.nonzero(~loc_d)[0]
            x_n_pts = BoundaryPoints2D(
                dom, x_loc.corner[n_idx], x_loc.branch[n_idx], x_loc.r[n_idx]
            )

            k_loc = np.zeros((n_loc, n_loc), dtype=dtype)
            if not dom.is_straight:
                k_loc = (
                    _mixed_ds_kernel_matrix(
                        x_loc, x_loc, loc_d, loc_d, pde=pde_n, param=p_val
                    )
                    * w_loc[None, :]
                )
            else:
                x_d_pts = BoundaryPoints2D(
                    dom, x_loc.corner[d_idx], x_loc.branch[d_idx], x_loc.r[d_idx]
                )
                k_loc[np.ix_(n_idx, d_idx)] = (
                    _mixed_ds_kernel_matrix(
                        x_n_pts,
                        x_d_pts,
                        np.zeros(len(n_idx), dtype=bool),
                        np.ones(len(d_idx), dtype=bool),
                        pde=pde_n,
                        param=p_val,
                    )
                    * w_loc[None, d_idx]
                )
            k_loc[np.ix_(d_idx, n_idx)] = (
                _slp_diff_from_tip(
                    -x_loc.offset[None, n_idx],
                    x_loc.offset[d_idx, None],
                    pde_n,
                    p_val,
                )
                * w_loc[None, n_idx]
            )

            r_scale = np.where(loc_d, x_loc.r, 1.0)
            row_sc, col_sc = sw / r_scale, r_scale / sw
            m_pos = self.mixed_corners.index(corner_idx)
            a_loc = np.zeros((n_loc + 1, n_loc + 1), dtype=dtype)
            a_loc[:n_loc, :n_loc] = (
                np.eye(n_loc, dtype=dtype)
                + row_sc[:, None] * k_loc * col_sc[None, :]
            )

            d_br, n_br = (0, 1) if d0 else (1, 0)
            r_u_fit, _ = _gauss_unit_interval(40)
            x_fit = BoundaryPoints2D(dom, corner_idx, d_br, h_j * r_u_fit)
            phi_fit, _, _ = _eval_mixed_pde_basis(dom, v_mix, x_fit.z, pde_n, p_val)
            far_fit = _eval_mixed_far_on_points(
                dom,
                far_d,
                far_n,
                x_fit,
                np.ones(len(x_fit), dtype=bool),
                pde_n,
                p_val,
            )
            d_fit = ShiftedChebyshevSideFit(
                r_u_fit,
                -2.0
                * (
                    np.asarray(self.dirichlet_data(x_fit), dtype=dtype)
                    - phi_fit @ self.harmonic_coeffs
                )
                - far_fit,
            )
            phi_m_fit = ShiftedChebyshevSideFit(r_u_fit, phi_fit[:, m_pos])
            a_loc[d_idx, n_loc] = (
                -2.0
                * np.asarray(
                    phi_m_fit.difference_from_tip(x_loc.r[d_idx] / h_j), dtype=dtype
                )
                * row_sc[d_idx]
            )

            _, gx_n, gy_n = _eval_mixed_pde_basis(
                dom, v_mix, x_n_pts.z, pde_n, p_val
            )
            dn_n_all = (
                gx_n * x_n_pts.normal.real[:, None]
                + gy_n * x_n_pts.normal.imag[:, None]
            )
            a_loc[n_idx, n_loc] = 2.0 * dn_n_all[:, m_pos] * row_sc[n_idx]
            far_n_act = _eval_mixed_far_on_arm_interp(
                dom,
                far_d,
                far_n,
                corner_idx,
                n_br,
                False,
                h_j,
                x_loc.r[n_idx],
                pde_n,
                p_val,
            )

            x_v = BoundaryPoints2D(dom, corner_idx, d_br, np.array([0.0]))
            phi_v, _, _ = _eval_mixed_pde_basis(dom, v_mix, x_v.z, pde_n, p_val)
            far_v = _eval_mixed_far_on_points(
                dom, far_d, far_n, x_v, np.array([True]), pde_n, p_val
            )[0]
            a_loc[n_loc, n_idx] = (
                -2.0
                * _free_space_green_2d(np.abs(x_loc.offset[n_idx]), pde_n, p_val)
                * sw[n_idx]
            )
            a_loc[n_loc, n_loc] = -2.0

            rhs_loc = np.empty(n_loc + 1, dtype=dtype)
            rhs_loc[d_idx] = (
                np.asarray(
                    d_fit.difference_from_tip(x_loc.r[d_idx] / h_j), dtype=dtype
                )
                * row_sc[d_idx]
            )
            rhs_loc[n_idx] = (
                2.0
                * (
                    np.asarray(self.neumann_data(x_n_pts), dtype=dtype)
                    - dn_n_all @ self.harmonic_coeffs
                )
                - far_n_act
            ) * row_sc[n_idx]
            rhs_loc[n_loc] = (
                -2.0
                * (self.dirichlet_data(x_v)[0] - (phi_v @ self.harmonic_coeffs)[0])
                - far_v
            )

            sol_loc, _, _ = _solve_equilibrated_lu(a_loc, rhs_loc)
            d_loc, n_loc_p = _split_gauss_panels_by_kind(
                loc_panels, sol_loc[:n_loc] * col_sc, nc_loc, self.side_kinds, nv
            )
            tip_res = float(
                max(
                    (
                        abs(v[0] if p.branch == 0 else v[-1])
                        for p, v in d_loc
                        if p.r_lo == 0.0
                    ),
                    default=0.0,
                )
            )
            delta_a_m: float | complex = (
                complex(sol_loc[n_loc])
                if pde_n == "helmholtz"
                else float(sol_loc[n_loc])
            )
            return delta_a_m, far_d + d_loc, far_n + n_loc_p, tip_res

        if self.dirichlet_data is None:
            return 0.0, list(self.dirichlet_panels), list(self.neumann_panels), 0.0
        om_j, v_j = float(dom.opening_angles[corner_idx]), dom.vertices[corner_idx]
        x_v = BoundaryPoints2D(dom, corner_idx, 0, np.array([0.0]))
        phi_v, _, _ = _eval_mixed_pde_basis(
            dom, v_mix, np.array([v_j]), pde_n, p_val
        )
        c_far_v = _eval_mixed_far_on_points(
            dom, far_d, far_n, x_v, np.array([True]), pde_n, p_val
        )[0]
        b_raw = (
            -2.0 * (self.dirichlet_data(x_v)[0] - (phi_v @ self.harmonic_coeffs)[0])
            - c_far_v
        ) / (2.0 - om_j / math.pi)
        b_const: float | complex = (
            complex(b_raw) if pde_n == "helmholtz" else float(b_raw)
        )

        side_fits: dict[int, ShiftedChebyshevSideFit] = {}
        r_u, _ = _gauss_unit_interval(60)
        for br in (0, 1):
            pts_f = BoundaryPoints2D(dom, corner_idx, br, h_j * r_u)
            phi_vals = (
                _eval_mixed_pde_basis(dom, v_mix, pts_f.z, pde_n, p_val)[0]
                @ self.harmonic_coeffs
            )
            vals_fit = (
                -phi_vals
                if exact_data_diff is not None
                else (np.asarray(self.dirichlet_data(pts_f), dtype=dtype) - phi_vals)
            )
            side_fits[br] = ShiftedChebyshevSideFit(r_u, vals_fit)

        far_d_grps = _group_panels_by_order(dom, far_d)
        far_n_grps = _group_panels_by_order(dom, far_n)
        loc_opp_quad = None
        if pde_n != "laplace":
            pb_q = build_power_band_basis(
                band=self.options.band,
                tol=self.options.power_tol,
                kind="dirichlet",
                n_coarse=self.options.n_coarse,
            )
            loc_opp_quad = {
                br: (
                    BoundaryPoints2D(dom, corner_idx, br, h_j * pb_q.fine_nodes),
                    h_j * pb_q.fine_weights,
                )
                for br in (0, 1)
            }

        def _local_diff_rhs(br: int, r_vals: np.ndarray) -> np.ndarray:
            d_fit = np.asarray(
                side_fits[br].difference_from_tip(r_vals / h_j), dtype=dtype
            )
            if exact_data_diff is not None:
                d_fit = np.asarray(exact_data_diff(br, r_vals), dtype=dtype) + d_fit
            rhs_v = -2.0 * d_fit - _far_dirichlet_diff_action(
                dom,
                corner_idx,
                br,
                r_vals,
                far_d_grps,
                0.0,
                pde_n,
                p_val,
                loc_opp_quad,
                b_const,
            )
            dz = BoundaryPoints2D(dom, corner_idx, br, r_vals).offset[:, None]
            for yg, wg, vg in far_n_grps:
                rhs_v -= _slp_diff_from_tip(
                    (v_j - yg.z)[None, :], dz, pde_n, p_val
                ) @ (wg * vg)
            rhs_v -= b_const * (
                -np.arctan2(r_vals * math.sin(om_j), h_j - r_vals * math.cos(om_j))
                / math.pi
            )
            return rhs_v

        loc_opts = CornerOptions(
            basis="power_band",
            band=self.options.band,
            power_tol=self.options.power_tol,
            kind="dirichlet",
            n_coarse=self.options.n_coarse,
            outer_shells=0,
            include_constant=not drop_constant_in_split,
            pde=pde_n,
            param=p_val,
        )
        blk = build_power_band_corner_operator(
            om_j, loc_opts, corner_radius=2.0 * h_j
        )
        assert blk.power_basis is not None and blk.inner_lu is not None
        r_nodes = h_j * blk.power_basis.nodes
        y_b = lu_solve(
            blk.inner_lu,
            np.concatenate(
                [_local_diff_rhs(1, r_nodes), _local_diff_rhs(0, r_nodes)]
            ),
        )
        loc_d_panels, tip_res = _expand_pb_local_panels(
            corner_idx, h_j, blk.power_basis, y_b
        )
        return b_const, far_d + loc_d_panels, list(self.neumann_panels), tip_res

    def evaluate_field(
        self,
        targets_z: np.ndarray,
        *,
        corner_indices: np.ndarray | None = None,
        corner_offsets: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate the interior potential ``u(z)`` at targets."""
        pde_n, p_val = _validate_pde(self.options.pde, self.options.param)
        z_arr = np.asarray(targets_z, dtype=complex)
        v_mix = self.domain.vertices[list(self.mixed_corners)]
        pot = (
            _eval_mixed_pde_basis(self.domain, v_mix, z_arr, pde_n, p_val)[0]
            @ self.harmonic_coeffs
        )
        for kind_k, plist in (
            ("dirichlet", self.dirichlet_panels),
            ("neumann", self.neumann_panels),
        ):
            if plist:
                pot = (
                    pot
                    + _evaluate_panel_potential_and_grad(
                        self.domain,
                        plist,
                        kind_k,
                        z_arr,
                        corner_indices=corner_indices,
                        corner_offsets=corner_offsets,
                        compute_gradient=False,
                        pde=pde_n,
                        param=p_val,
                    )[0]
                )
        return pot

    def evaluate_field_and_gradient(
        self,
        targets_z: np.ndarray,
        *,
        corner_indices: np.ndarray | None = None,
        corner_offsets: np.ndarray | None = None,
        split_corner: int | None = None,
        exact_data_diff: Callable[[int, np.ndarray], np.ndarray] | None = None,
        drop_constant_in_split: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``u(z)`` and ``grad u(z)`` with optional corner stabilization."""
        pde_n, p_val = _validate_pde(self.options.pde, self.options.param)
        z_arr = np.asarray(targets_z, dtype=complex)
        v_mix = self.domain.vertices[list(self.mixed_corners)]
        phi, gx_p, gy_p = _eval_mixed_pde_basis(
            self.domain, v_mix, z_arr, pde_n, p_val
        )
        pot = phi @ self.harmonic_coeffs
        grad_xy = np.column_stack(
            [gx_p @ self.harmonic_coeffs, gy_p @ self.harmonic_coeffs]
        )

        def _ev(
            plist: list[tuple[_BoundaryPanel, np.ndarray]],
            kind_k: str,
            pde_k: str = pde_n,
            par_k: float = p_val,
            delta_lap: bool = False,
        ) -> tuple[np.ndarray, np.ndarray]:
            p_v, g_v = _evaluate_panel_potential_and_grad(
                self.domain,
                plist,
                kind_k,
                z_arr,
                corner_indices=corner_indices,
                corner_offsets=corner_offsets,
                compute_gradient=True,
                pde=pde_k,
                param=par_k,
                delta_laplace=delta_lap,
            )
            assert g_v is not None
            return p_v, g_v

        d_panels, n_panels = self.dirichlet_panels, self.neumann_panels
        b_const: float | complex = 0.0
        is_mixed_split = False
        if split_corner is not None:
            b_const, d_panels, n_panels, _ = self.split_corner_density(
                split_corner,
                exact_data_diff=exact_data_diff,
                drop_constant_in_split=drop_constant_in_split,
            )
            if split_corner in self.mixed_corners:
                is_mixed_split = True
                m_pos = self.mixed_corners.index(split_corner)
                pot = pot + b_const * phi[:, m_pos]
                grad_xy = grad_xy + b_const * np.column_stack(
                    [gx_p[:, m_pos], gy_p[:, m_pos]]
                )
        if d_panels:
            if split_corner is not None and not is_mixed_split and b_const != 0.0:
                h_j = float(self.corner_radii[split_corner])
                loc_d = [
                    (p, v)
                    for p, v in d_panels
                    if p.corner == split_corner and p.r_hi <= h_j * (1.0 + 1e-9)
                ]
                far_d = [
                    (p, v)
                    for p, v in d_panels
                    if not (
                        p.corner == split_corner and p.r_hi <= h_j * (1.0 + 1e-9)
                    )
                ]
                p0, g0 = _ev(loc_d, "dirichlet", "laplace", 0.0)
                pu, gu = _analytic_wedge_dlp_const(
                    self.domain,
                    split_corner,
                    h_j,
                    z_arr,
                    corner_indices,
                    corner_offsets,
                )
                pot, grad_xy = pot + p0 + b_const * pu, grad_xy + g0 + b_const * gu
                if pde_n != "laplace":
                    dp, dg = _ev(
                        [(p, v + b_const) for p, v in loc_d],
                        "dirichlet",
                        delta_lap=True,
                    )
                    pot, grad_xy = pot + dp, grad_xy + dg
                if far_d:
                    pf, gf = _ev(far_d, "dirichlet")
                    pot, grad_xy = pot + pf, grad_xy + gf
            else:
                pd, gd = _ev(d_panels, "dirichlet")
                pot, grad_xy = pot + pd, grad_xy + gd
        if n_panels:
            pn, gn = _ev(n_panels, "neumann")
            pot, grad_xy = pot + pn, grad_xy + gn
        return pot, grad_xy


def _split_gauss_panels_by_kind(
    panels: Sequence[_BoundaryPanel],
    rho: np.ndarray,
    nc: int,
    side_kinds: tuple[str, ...],
    nv: int,
) -> tuple[
    list[tuple[_BoundaryPanel, np.ndarray]],
    list[tuple[_BoundaryPanel, np.ndarray]],
]:
    """Partition Gauss panels and densities into ``(dirichlet, neumann)`` lists."""
    d_panels: list[tuple[_BoundaryPanel, np.ndarray]] = []
    n_panels: list[tuple[_BoundaryPanel, np.ndarray]] = []
    for idx_p, pan in enumerate(panels):
        side_p = pan.corner if pan.branch == 0 else (pan.corner - 1) % nv
        vals_p = rho[idx_p * nc : (idx_p + 1) * nc].copy()
        (d_panels if side_kinds[side_p] == "dirichlet" else n_panels).append(
            (pan, vals_p)
        )
    return d_panels, n_panels


def solve_polygon_laplace_mixed(
    domain: PolygonDomain2D,
    side_kinds: Sequence[str],
    dirichlet_data: Callable[[BoundaryPoints2D], np.ndarray],
    neumann_data: Callable[[BoundaryPoints2D], np.ndarray],
    *,
    options: CornerOptions | None = None,
    panels_per_shortest_side: int = 4,
    mixed_band: tuple[float, float] = (0.25, 25.0),
    deep_rcip_levels: int = 24,
) -> tuple[MixedCornerBVPSolution, dict[str, Any]]:
    """Solve a 2D interior mixed Dirichlet/Neumann BVP (Laplace/Yukawa/Helmholtz)."""
    nv = domain.num_vertices
    if len(side_kinds) != nv:
        raise ValueError(
            f"side_kinds length ({len(side_kinds)}) != domain.num_vertices ({nv})"
        )
    sk = tuple(k.lower() for k in side_kinds)
    if any(k not in ("dirichlet", "neumann") for k in sk):
        raise ValueError(
            f"Each side kind must be 'dirichlet' or 'neumann', got {sk!r}"
        )
    if "dirichlet" not in sk or "neumann" not in sk:
        raise ValueError(
            "solve_polygon_laplace_mixed needs at least one 'dirichlet' and "
            "one 'neumann' side."
        )

    opts = CornerOptions() if options is None else options
    if opts.basis not in ("dyadic_rcip", "power_band"):
        raise ValueError(f"Unknown basis {opts.basis!r}")
    pde_n, p_val = _validate_pde(opts.pde, opts.param)
    dtype, nc = _pde_dtype(pde_n), opts.n_coarse
    coarse_panels, star_starts, h_corner = _coarse_polygon_mesh(
        domain, panels_per_shortest_side
    )
    corner_radii = 2.0 * h_corner
    mixed_corners = tuple(c for c in range(nv) if sk[(c - 1) % nv] != sk[c])
    mixed_set = set(mixed_corners)
    v_mix, m_mix = domain.vertices[list(mixed_corners)], len(mixed_corners)
    star_set = {idx for s in star_starts for idx in range(s, s + 4)}
    gauss_panels = [p for idx, p in enumerate(coarse_panels) if idx not in star_set]

    def _aug_block(pts_b: BoundaryPoints2D, is_d_b: np.ndarray) -> np.ndarray:
        phi_b, gx_b, gy_b = _eval_mixed_pde_basis(
            domain, v_mix, pts_b.z, pde_n, p_val
        )
        dn_b = gx_b * pts_b.normal.real[:, None] + gy_b * pts_b.normal.imag[:, None]
        return np.where(is_d_b[:, None], -2.0 * phi_b, 2.0 * dn_b)

    is_dyadic = opts.basis == "dyadic_rcip"
    if is_dyadic:
        m_shells = max(int(deep_rcip_levels), 2)
        for c in range(nv):
            gauss_panels.extend(
                _dyadic_arm_panels(
                    c, float(corner_radii[c]), m_shells, include_tip=True
                )
            )
        n_branches, tip_radii = 0, corner_radii
        br_is_d: list[bool] = []
        pbs: list[PowerBandCornerBasis] = []
        mode_name = "mixed_dyadic_rcip"
    else:
        m_shells = max(0, int(opts.outer_shells))
        tip_radii = corner_radii * (2.0 ** (-m_shells))
        tol_pb = float(opts.power_tol)
        dec_p = 75 if tol_pb <= 1e-13 else 65
        pb_kw = {"tol": tol_pb, "n_coarse": nc, "decimal_prec": dec_p}
        pb_dp = build_power_band_basis(
            band=opts.band, kind="dirichlet", include_constant=True, **pb_kw
        )
        pb_np = build_power_band_basis(
            band=opts.band, kind="neumann", include_constant=False, **pb_kw
        )
        pb_dm = build_power_band_basis(
            band=mixed_band, kind="dirichlet", include_constant=False, **pb_kw
        )
        pb_nm = build_power_band_basis(
            band=mixed_band, kind="neumann", include_constant=False, **pb_kw
        )
        if m_shells > 0:
            for c in range(nv):
                gauss_panels.extend(
                    _dyadic_arm_panels(
                        c, float(corner_radii[c]), m_shells, include_tip=False
                    )
                )
        n_branches = 2 * nv
        br_is_d = [
            sk[(i // 2) if (i % 2 == 0) else (i // 2 - 1) % nv] == "dirichlet"
            for i in range(n_branches)
        ]
        pbs = [
            (pb_dm if br_is_d[i] else pb_nm)
            if (i // 2) in mixed_set
            else (pb_dp if br_is_d[i] else pb_np)
            for i in range(n_branches)
        ]
        mode_name = (
            "mixed_hybrid_power_band_rcip" if m_shells > 0 else "mixed_power_band"
        )

    sl_br, off = [], 0
    for pb_i in pbs:
        sl_br.append(slice(off, off + pb_i.num_nodes))
        off += pb_i.num_nodes
    n_gauss = len(gauss_panels) * nc
    sl_gauss = slice(off, off + n_gauss)
    sl_aug = slice(off + n_gauss, off + n_gauss + m_mix)
    n_tot = off + n_gauss + m_mix

    branch_pts = [
        BoundaryPoints2D(
            domain, i // 2, i % 2, float(tip_radii[i // 2]) * pbs[i].nodes
        )
        for i in range(n_branches)
    ]
    a_sys = np.zeros((n_tot, n_tot), dtype=dtype)
    rhs = np.zeros(n_tot, dtype=dtype)

    if n_gauss > 0:
        x_g, w_g = _panel_points(domain, gauss_panels, nc)
        sw_g = np.sqrt(w_g)
        g_is_d = np.array([sk[int(s)] == "dirichlet" for s in x_g.side])
        k_gg = (
            _mixed_ds_kernel_matrix(x_g, x_g, g_is_d, g_is_d, pde=pde_n, param=p_val)
            * w_g[None, :]
        )
        a_sys[sl_gauss, sl_gauss] = sw_g[:, None] * k_gg / sw_g[None, :]
        a_sys[sl_gauss, sl_aug] = _aug_block(x_g, g_is_d) * sw_g[:, None]
        rhs[sl_gauss] = (
            np.where(
                g_is_d,
                -2.0 * np.asarray(dirichlet_data(x_g), dtype=dtype),
                2.0 * np.asarray(neumann_data(x_g), dtype=dtype),
            )
            * sw_g
        )
    else:
        x_g, sw_g, g_is_d = None, np.empty(0, dtype=float), np.empty(0, dtype=bool)

    fine_cache: dict[int, tuple[BoundaryPoints2D, np.ndarray, np.ndarray]] = {}

    def _get_fine(idx_b: int) -> tuple[BoundaryPoints2D, np.ndarray, np.ndarray]:
        if idx_b not in fine_cache:
            c_i, br_i, pb_i = idx_b // 2, idx_b % 2, pbs[idx_b]
            h_i, nf, edges_pb = (
                float(tip_radii[c_i]),
                pb_i.n_fine_per_panel,
                pb_i.fine_edges,
            )
            yf, wf = _panel_points(
                domain,
                [
                    _BoundaryPanel(
                        c_i,
                        br_i,
                        h_i * float(edges_pb[q]),
                        h_i * float(edges_pb[q + 1]),
                    )
                    for q in range(len(edges_pb) - 1)
                ],
                nf,
            )
            em = (
                pb_i.fine_interp
                if br_i == 0
                else pb_i.fine_interp.reshape(-1, nf, pb_i.num_nodes)[
                    :, ::-1, :
                ].reshape(-1, pb_i.num_nodes)
            )
            fine_cache[idx_b] = (yf, wf, em)
        return fine_cache[idx_b]

    for i in range(n_branches):
        c_i, br_i, pb_i = i // 2, i % 2, pbs[i]
        h_i, sx_i = float(tip_radii[c_i]), pb_i.nodes**pb_i.weight_exponent
        bi_d = np.full(len(branch_pts[i]), br_is_d[i], dtype=bool)
        a_sys[sl_br[i], sl_aug] = _aug_block(branch_pts[i], bi_d) * sx_i[:, None]
        rhs[sl_br[i]] = (
            -2.0 * np.asarray(dirichlet_data(branch_pts[i]), dtype=dtype)
            if br_is_d[i]
            else 2.0 * np.asarray(neumann_data(branch_pts[i]), dtype=dtype)
        ) * sx_i
        yq_pts = BoundaryPoints2D(domain, c_i, br_i, h_i * pb_i.far_nodes)
        yi_d_far = np.full(len(yq_pts), br_is_d[i], dtype=bool)

        for j in range(n_branches):
            sx_j = pbs[j].nodes ** pbs[j].weight_exponent
            xj_d = np.full(len(branch_pts[j]), br_is_d[j], dtype=bool)
            if j // 2 == c_i:
                if j == i and domain.curvatures[int(branch_pts[i].side[0])] == 0.0:
                    continue
                y_f, w_f, e_m = _get_fine(i)
                k_f = (
                    _mixed_ds_kernel_matrix(
                        branch_pts[j],
                        y_f,
                        xj_d,
                        np.full(len(y_f), br_is_d[i], dtype=bool),
                        pde=pde_n,
                        param=p_val,
                    )
                    * w_f[None, :]
                )
                a_sys[sl_br[j], sl_br[i]] = sx_j[:, None] * (k_f @ e_m)
            else:
                k_far = (
                    _mixed_ds_kernel_matrix(
                        branch_pts[j], yq_pts, xj_d, yi_d_far, pde=pde_n, param=p_val
                    )
                    * h_i
                )
                a_sys[sl_br[j], sl_br[i]] = sx_j[:, None] * (k_far @ pb_i.far_matrix)

        if n_gauss > 0:
            assert x_g is not None
            if np.any(x_g.corner == c_i):
                y_f, w_f, e_m = _get_fine(i)
                k_gf = (
                    _mixed_ds_kernel_matrix(
                        x_g,
                        y_f,
                        g_is_d,
                        np.full(len(y_f), br_is_d[i], dtype=bool),
                        pde=pde_n,
                        param=p_val,
                    )
                    * w_f[None, :]
                )
                a_sys[sl_gauss, sl_br[i]] = sw_g[:, None] * (k_gf @ e_m)
            else:
                k_gf = (
                    _mixed_ds_kernel_matrix(
                        x_g, yq_pts, g_is_d, yi_d_far, pde=pde_n, param=p_val
                    )
                    * h_i
                )
                a_sys[sl_gauss, sl_br[i]] = sw_g[:, None] * (k_gf @ pb_i.far_matrix)

    if n_gauss > 0:
        assert x_g is not None
        for j in range(n_branches):
            sx_j = pbs[j].nodes ** pbs[j].weight_exponent
            xj_d = np.full(len(branch_pts[j]), br_is_d[j], dtype=bool)
            a_sys[sl_br[j], sl_gauss] = sx_j[:, None] * (
                _mixed_ds_kernel_matrix(
                    branch_pts[j], x_g, xj_d, g_is_d, pde=pde_n, param=p_val
                )
                * sw_g[None, :]
            )

    for m_idx, c_m in enumerate(mixed_corners):
        row = sl_aug.start + m_idx
        d_br_m = 0 if sk[c_m] == "dirichlet" else 1
        x_v = BoundaryPoints2D(domain, c_m, d_br_m, np.array([0.0]))
        rhs[row], a_sys[row, row] = -2.0 * dirichlet_data(x_v)[0], -2.0
        xv_d = np.array([True])
        if n_gauss > 0:
            assert x_g is not None
            k_vg = _mixed_ds_kernel_matrix(
                x_v, x_g, xv_d, g_is_d, pde=pde_n, param=p_val
            )[0]
            inc_n_g = (x_g.corner == c_m) & (~g_is_d)
            if np.any(inc_n_g):
                k_vg[inc_n_g] = -2.0 * _free_space_green_2d(
                    np.abs(x_g.offset[inc_n_g]), pde_n, p_val
                )
            a_sys[row, sl_gauss] = k_vg * sw_g
        for i in range(n_branches):
            c_i, br_i, pb_i = i // 2, i % 2, pbs[i]
            h_i = float(tip_radii[c_i])
            if c_i == c_m:
                if (
                    br_is_d[i]
                    and domain.curvatures[int(branch_pts[i].side[0])] == 0.0
                ):
                    continue
                y_f, w_f, e_m = _get_fine(i)
                k_v = (
                    (y_f.curvature / (2.0 * math.pi))
                    * _kernel_alpha(np.abs(y_f.offset), pde_n, p_val)
                    * w_f
                    if br_is_d[i]
                    else -2.0
                    * _free_space_green_2d(np.abs(y_f.offset), pde_n, p_val)
                    * w_f
                )
                a_sys[row, sl_br[i]] = k_v @ e_m
            else:
                yq_pts = BoundaryPoints2D(domain, c_i, br_i, h_i * pb_i.far_nodes)
                k_far = (
                    _mixed_ds_kernel_matrix(
                        x_v,
                        yq_pts,
                        xv_d,
                        np.full(len(yq_pts), br_is_d[i], dtype=bool),
                        pde=pde_n,
                        param=p_val,
                    )[0]
                    * h_i
                )
                a_sys[row, sl_br[i]] = k_far @ pb_i.far_matrix

    for k in range(sl_aug.start):
        a_sys[k, k] += 1.0
    sol_vec, cond_est, res = _solve_equilibrated_lu(a_sys, rhs)

    d_panels: list[tuple[_BoundaryPanel, np.ndarray]] = []
    n_panels: list[tuple[_BoundaryPanel, np.ndarray]] = []
    for i in range(n_branches):
        c_i, br_i, pb_i = i // 2, i % 2, pbs[i]
        h_i, nf, edges_pb = (
            float(tip_radii[c_i]),
            pb_i.n_fine_per_panel,
            pb_i.fine_edges,
        )
        rho_f = pb_i.fine_interp @ sol_vec[sl_br[i]]
        t_list = d_panels if br_is_d[i] else n_panels
        for q in range(len(edges_pb) - 1):
            sl = slice(q * nf, (q + 1) * nf)
            t_list.append(
                (
                    _BoundaryPanel(
                        c_i,
                        br_i,
                        h_i * float(edges_pb[q]),
                        h_i * float(edges_pb[q + 1]),
                    ),
                    rho_f[sl] if br_i == 0 else rho_f[sl][::-1],
                )
            )
    if n_gauss > 0:
        d_g, n_g = _split_gauss_panels_by_kind(
            gauss_panels, sol_vec[sl_gauss] / sw_g, nc, sk, nv
        )
        d_panels.extend(d_g)
        n_panels.extend(n_g)

    return (
        MixedCornerBVPSolution(
            domain,
            sk,
            d_panels,
            n_panels,
            mixed_corners,
            sol_vec[sl_aug],
            opts,
            corner_radii=corner_radii,
            dirichlet_data=dirichlet_data,
            neumann_data=neumann_data,
        ),
        {
            "basis": opts.basis,
            "pde": pde_n,
            "param": p_val,
            "mode": mode_name,
            "unknowns": n_tot,
            "mixed_corners": mixed_corners,
            "condition_number": cond_est,
            "residual": res,
            "outer_shells": m_shells,
        },
    )
