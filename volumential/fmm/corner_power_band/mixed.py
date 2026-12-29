# SPDX-License-Identifier: MIT
"""Mixed Dirichlet/Neumann 2D polygon Laplace solver with power-band basis."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import Any

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.linalg.lapack import get_lapack_funcs

from volumential.fmm.corner_power_band.basis import (
    PowerBandCornerBasis,
    build_power_band_basis,
)
from volumential.fmm.corner_power_band.eval import (
    _evaluate_panel_potential_and_grad,
)
from volumential.fmm.corner_power_band.geometry import (
    BoundaryPoints2D,
    PolygonDomain2D,
    _boundary_displacements,
    _BoundaryPanel,
    _coarse_polygon_mesh,
    _panel_points,
)
from volumential.fmm.corner_power_band.operator import CornerOptions


# ---------------------------------------------------------------------------
# Mixed Dirichlet / Neumann 2D Laplace solver (power-band & dyadic RCIP)
# ---------------------------------------------------------------------------


def _eval_mixed_harmonic_basis(
    v_mix: np.ndarray, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate smooth Lagrange harmonic basis ``phi_m(z)`` and ``f_m'(z)``.

    Constructs ``M = len(v_mix)`` harmonic functions ``phi_m(z) = Re(L_m(z))``
    with ``phi_m(v_mix[k]) = delta_mk`` so the double-layer density vanishes at
    every mixed Dirichlet/Neumann corner while matching exact corner traces.
    """
    z_arr = np.asarray(z, dtype=complex)
    m_cnt = len(v_mix)
    phi = np.empty((len(z_arr), m_cnt), dtype=float)
    dphi = np.empty((len(z_arr), m_cnt), dtype=complex)
    if m_cnt == 1:
        phi[:, 0] = 1.0
        dphi[:, 0] = 0.0 + 0.0j
        return phi, dphi
    for i in range(m_cnt):
        denom = 1.0 + 0.0j
        for j in range(m_cnt):
            if j != i:
                denom *= complex(v_mix[i] - v_mix[j])
        li = np.ones(len(z_arr), dtype=complex)
        dli = np.zeros(len(z_arr), dtype=complex)
        for j in range(m_cnt):
            if j != i:
                dz = z_arr - v_mix[j]
                dli = dli * dz + li
                li = li * dz
        phi[:, i] = np.real(li / denom)
        dphi[:, i] = dli / denom
    return phi, dphi


def _mixed_ds_kernel_matrix(
    x_pts: BoundaryPoints2D,
    y_pts: BoundaryPoints2D,
    x_is_d: np.ndarray,
    y_is_d: np.ndarray,
) -> np.ndarray:
    """Evaluate scaled mixed D+S kernel matrix without quadrature weights.

    Dirichlet rows carry factor ``-2`` (matching ``(I - 2K) rho_D - 2S rho_N``)
    and Neumann rows carry factor ``+2`` (matching
    ``(I + 2K') rho_N + 2T rho_D``), where ``T = d(D)/dn_x`` acts strictly
    between distinct Dirichlet and Neumann sides.
    """
    disp, same_side = _boundary_displacements(x_pts, y_pts)
    r2 = np.where(same_side, 1.0, np.real(disp * np.conj(disp)))
    kap_y = np.broadcast_to(y_pts.curvature[None, :], disp.shape)

    k_dd = np.where(
        same_side,
        kap_y / (2.0 * math.pi),
        -np.real(disp * np.conj(y_pts.normal[None, :])) / (math.pi * r2),
    )
    k_dn = np.where(same_side, 0.0, np.log(np.sqrt(r2)) / math.pi)
    k_nn = np.where(
        same_side,
        -kap_y / (2.0 * math.pi),
        -np.real(disp * np.conj(x_pts.normal[:, None])) / (math.pi * r2),
    )
    safe_d2 = np.where(same_side, 1.0 + 0.0j, disp * disp)
    k_nd = np.where(
        same_side,
        0.0,
        np.real(
            x_pts.normal[:, None]
            * (-y_pts.tangent[None, :] / (1j * math.pi * safe_d2))
        ),
    )
    xd = x_is_d[:, None]
    yd = y_is_d[None, :]
    return np.where(xd, np.where(yd, k_dd, k_dn), np.where(yd, k_nd, k_nn))


class MixedCornerBVPSolution:
    """Solved 2D mixed Dirichlet/Neumann Laplace BIE solution.

    Represents the interior harmonic field as

    .. math::

       u(z) = \\sum_{m=1}^{M} a_m \\phi_m(z)
            + \\mathcal{D}_{\\Gamma_D}[\\rho_D](z)
            + \\mathcal{S}_{\\Gamma_N}[\\rho_N](z),

    with exact corner-relative evaluation for both field and gradient down to
    :math:`r = 10^{-12}`.

    Parameters:
        domain: Underlying :class:`PolygonDomain2D`.
        side_kinds: Per-side boundary condition tuple (``"dirichlet"`` or
            ``"neumann"``).
        dirichlet_panels: List of ``(_BoundaryPanel, density_values)`` on
            Dirichlet sides.
        neumann_panels: List of ``(_BoundaryPanel, density_values)`` on
            Neumann sides.
        mixed_corners: Indices of corners where boundary condition kind changes.
        harmonic_coeffs: Coefficients ``a_m`` of the corner-trace harmonic
            basis ``phi_m(z)``.
        options: :class:`CornerOptions` used for the solve.
    """

    def __init__(
        self,
        domain: PolygonDomain2D,
        side_kinds: tuple[str, ...],
        dirichlet_panels: list[tuple[_BoundaryPanel, np.ndarray]],
        neumann_panels: list[tuple[_BoundaryPanel, np.ndarray]],
        mixed_corners: tuple[int, ...],
        harmonic_coeffs: np.ndarray,
        options: CornerOptions,
    ) -> None:
        self.domain = domain
        self.side_kinds = side_kinds
        self.dirichlet_panels = dirichlet_panels
        self.neumann_panels = neumann_panels
        self.mixed_corners = mixed_corners
        self.harmonic_coeffs = np.asarray(harmonic_coeffs, dtype=float)
        self.options = options

    def evaluate_field(
        self,
        targets_z: np.ndarray,
        *,
        corner_indices: np.ndarray | None = None,
        corner_offsets: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate the interior harmonic potential ``u(z)`` at targets."""
        z_arr = np.asarray(targets_z, dtype=complex)
        v_mix = self.domain.vertices[list(self.mixed_corners)]
        phi, _ = _eval_mixed_harmonic_basis(v_mix, z_arr)
        pot = phi @ self.harmonic_coeffs
        if self.dirichlet_panels:
            p_d, _ = _evaluate_panel_potential_and_grad(
                self.domain,
                self.dirichlet_panels,
                "dirichlet",
                z_arr,
                corner_indices=corner_indices,
                corner_offsets=corner_offsets,
                compute_gradient=False,
            )
            pot = pot + p_d
        if self.neumann_panels:
            p_n, _ = _evaluate_panel_potential_and_grad(
                self.domain,
                self.neumann_panels,
                "neumann",
                z_arr,
                corner_indices=corner_indices,
                corner_offsets=corner_offsets,
                compute_gradient=False,
            )
            pot = pot + p_n
        return pot

    def evaluate_field_and_gradient(
        self,
        targets_z: np.ndarray,
        *,
        corner_indices: np.ndarray | None = None,
        corner_offsets: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``u(z)`` and ``grad u(z)`` at interior targets.

        Parameters:
            targets_z: 1D complex array of interior target points.
            corner_indices: Optional integer corner index per target (``-1``
                for interior points away from corners).
            corner_offsets: Optional complex offset ``z - V_j`` per target.

        Returns:
            Tuple ``(u, grad_xy)`` with ``u`` of shape ``(M,)`` and
            ``grad_xy`` of shape ``(M, 2)``.
        """
        z_arr = np.asarray(targets_z, dtype=complex)
        v_mix = self.domain.vertices[list(self.mixed_corners)]
        phi, dphi = _eval_mixed_harmonic_basis(v_mix, z_arr)
        pot = phi @ self.harmonic_coeffs
        df_base = dphi @ self.harmonic_coeffs
        grad_xy = np.column_stack([np.real(df_base), -np.imag(df_base)])
        if self.dirichlet_panels:
            p_d, g_d = _evaluate_panel_potential_and_grad(
                self.domain,
                self.dirichlet_panels,
                "dirichlet",
                z_arr,
                corner_indices=corner_indices,
                corner_offsets=corner_offsets,
                compute_gradient=True,
            )
            assert g_d is not None
            pot = pot + p_d
            grad_xy = grad_xy + g_d
        if self.neumann_panels:
            p_n, g_n = _evaluate_panel_potential_and_grad(
                self.domain,
                self.neumann_panels,
                "neumann",
                z_arr,
                corner_indices=corner_indices,
                corner_offsets=corner_offsets,
                compute_gradient=True,
            )
            assert g_n is not None
            pot = pot + p_n
            grad_xy = grad_xy + g_n
        return pot, grad_xy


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
    """Solve a 2D interior mixed Dirichlet/Neumann Laplace BVP.

    Uses the augmented mixed layer representation

    .. math::

       u(z) = \\sum_{m=1}^{M} a_m \\phi_m(z)
            + \\mathcal{D}_{\\Gamma_D}[\\rho_D](z)
            + \\mathcal{S}_{\\Gamma_N}[\\rho_N](z),

    enforcing :math:`\\rho_D(V_m) = 0` at every mixed Dirichlet/Neumann corner
    :math:`V_m` (eliminating the :math:`1/r` hypersingular endpoint term) while
    matching exact corner traces :math:`u(V_m) = g(V_m)` via the smooth
    harmonic basis :math:`\\phi_m`.

    Supports both ``basis="power_band"`` (with optional ``outer_shells >= 0``
    dyadic Gauss-Legendre shells wrapped around each corner's power-band tip)
    and ``basis="dyadic_rcip"`` (dyadically graded panels down to
    ``2**(-deep_rcip_levels)``) for head-to-head comparison of accuracy,
    gradient fidelity, DOF count, conditioning, and runtime.

    Parameters:
        domain: 2D polygon or circular-arc domain.
        side_kinds: Per-side boundary condition types (``"dirichlet"`` or
            ``"neumann"``), length equal to ``domain.num_vertices``. Must
            include at least one Dirichlet side and one Neumann side.
        dirichlet_data: Callable mapping :class:`BoundaryPoints2D` to Dirichlet
            values ``g`` on Dirichlet sides.
        neumann_data: Callable mapping :class:`BoundaryPoints2D` to outward
            normal fluxes ``h = du/dn`` on Neumann sides.
        options: :class:`CornerOptions` controlling ``basis``, ``band``,
            ``power_tol``, ``n_coarse``, and ``outer_shells``.
        panels_per_shortest_side: Coarse mesh factor ``p`` (default ``4``).
        mixed_band: Power band ``(beta_min, beta_max)`` used on mixed corners
            (default ``(0.25, 25.0)``, covering every mixed opening angle
            ``0 < omega < 2*pi`` since ``pi / (2*omega) > 1/4``).
        deep_rcip_levels: Number of dyadic shells per corner when
            ``basis="dyadic_rcip"`` (default ``24``).

    Returns:
        Tuple ``(solution, info)`` where ``info`` records DOF count, condition
        number estimate, residual, solver mode, and mixed corner indices.
    """
    nv = domain.num_vertices
    if len(side_kinds) != nv:
        raise ValueError(
            f"side_kinds length ({len(side_kinds)}) must match "
            f"domain.num_vertices ({nv})"
        )
    sk = tuple(k.lower() for k in side_kinds)
    for k in sk:
        if k not in ("dirichlet", "neumann"):
            raise ValueError(
                f"Each side kind must be 'dirichlet' or 'neumann', got {k!r}"
            )
    if "dirichlet" not in sk or "neumann" not in sk:
        raise ValueError(
            "solve_polygon_laplace_mixed requires at least one 'dirichlet' "
            "and one 'neumann' side."
        )

    opts = CornerOptions() if options is None else options
    nc = opts.n_coarse
    coarse_panels, star_starts, h_corner = _coarse_polygon_mesh(
        domain, panels_per_shortest_side
    )
    corner_radii = 2.0 * h_corner
    mixed_corners = tuple(
        c for c in range(nv) if sk[(c - 1) % nv] != sk[c]
    )
    mixed_set = set(mixed_corners)
    v_mix = domain.vertices[list(mixed_corners)]
    m_mix = len(mixed_corners)

    star_set = {idx for s in star_starts for idx in range(s, s + 4)}
    base_mid_panels = [
        p for idx, p in enumerate(coarse_panels) if idx not in star_set
    ]

    if opts.basis == "dyadic_rcip":
        # Pure dyadic graded panel discretization for direct comparison
        all_panels: list[_BoundaryPanel] = list(base_mid_panels)
        n_lvl = max(int(deep_rcip_levels), 2)
        for c in range(nv):
            h_c = float(corner_radii[c])
            edges_c = [0.0] + [
                h_c * (2.0 ** (-k)) for k in range(n_lvl, -1, -1)
            ]
            for br in (1, 0):
                segs = list(pairwise(edges_c))
                if br == 1:
                    segs = list(reversed(segs))
                for a_e, b_e in segs:
                    all_panels.append(_BoundaryPanel(c, br, a_e, b_e))

        pts, w = _panel_points(domain, all_panels, nc)
        sw = np.sqrt(w)
        n_p_tot = len(w)
        n_tot = n_p_tot + m_mix
        is_d = np.array([sk[int(s)] == "dirichlet" for s in pts.side])

        k_mat = _mixed_ds_kernel_matrix(pts, pts, is_d, is_d) * w[None, :]
        a_sys = np.zeros((n_tot, n_tot), dtype=float)
        a_sys[:n_p_tot, :n_p_tot] = (
            np.eye(n_p_tot, dtype=float)
            + sw[:, None] * k_mat / sw[None, :]
        )
        phi_p, dphi_p = _eval_mixed_harmonic_basis(v_mix, pts.z)
        a_sys[:n_p_tot, n_p_tot:] = (
            np.where(
                is_d[:, None],
                -2.0 * phi_p,
                2.0 * np.real(dphi_p * pts.normal[:, None]),
            )
            * sw[:, None]
        )

        rhs = np.zeros(n_tot, dtype=float)
        g_vals = dirichlet_data(pts)
        h_vals = neumann_data(pts)
        rhs[:n_p_tot] = np.where(is_d, -2.0 * g_vals, 2.0 * h_vals) * sw

        for m_idx, c_m in enumerate(mixed_corners):
            row = n_p_tot + m_idx
            x_v = BoundaryPoints2D(domain, c_m, 0, np.array([0.0]))
            rhs[row] = -2.0 * float(dirichlet_data(x_v)[0])
            a_sys[row, row] = -2.0
            xv_d = np.array([True])
            k_row = _mixed_ds_kernel_matrix(x_v, pts, xv_d, is_d)[0]
            # Handle incident Neumann branch directly from exact corner offset
            inc_n = (pts.corner == c_m) & (~is_d)
            if np.any(inc_n):
                k_row[inc_n] = np.log(np.abs(pts.offset[inc_n])) / math.pi
            a_sys[row, :n_p_tot] = k_row * sw

        # Column equilibration + LU with fast O(n^2) LAPACK 1-norm rcond
        col_norm = np.linalg.norm(a_sys, axis=0)
        col_norm = np.where(col_norm > 0.0, col_norm, 1.0)
        a_eq = a_sys / col_norm[None, :]
        lu_eq, piv_eq = lu_factor(a_eq)
        anorm = float(np.linalg.norm(a_eq, 1))
        gecon_d: Any = get_lapack_funcs("gecon", (lu_eq,))
        rcond_val, _ = gecon_d(lu_eq, anorm)
        cond_est = (
            (1.0 / float(rcond_val)) if float(rcond_val) > 0.0 else math.inf
        )
        sol_eq = lu_solve((lu_eq, piv_eq), rhs)
        sol_vec = sol_eq / col_norm
        res = float(
            np.linalg.norm(a_sys @ sol_vec - rhs)
            / max(np.linalg.norm(rhs), 1e-300)
        )
        rho_all = sol_vec[:n_p_tot] / sw
        a_coef = sol_vec[n_p_tot:]
        d_panels: list[tuple[_BoundaryPanel, np.ndarray]] = []
        n_panels: list[tuple[_BoundaryPanel, np.ndarray]] = []
        for idx_p, pan in enumerate(all_panels):
            side_p = (
                pan.corner
                if pan.branch == 0
                else (pan.corner - 1) % nv
            )
            vals_p = rho_all[idx_p * nc : (idx_p + 1) * nc].copy()
            if sk[side_p] == "dirichlet":
                d_panels.append((pan, vals_p))
            else:
                n_panels.append((pan, vals_p))
        sol = MixedCornerBVPSolution(
            domain=domain,
            side_kinds=sk,
            dirichlet_panels=d_panels,
            neumann_panels=n_panels,
            mixed_corners=mixed_corners,
            harmonic_coeffs=a_coef,
            options=opts,
        )
        info: dict[str, Any] = {
            "basis": "dyadic_rcip",
            "mode": "mixed_dyadic_rcip",
            "unknowns": n_tot,
            "mixed_corners": mixed_corners,
            "condition_number": cond_est,
            "residual": res,
            "outer_shells": n_lvl,
        }
        return sol, info

    if opts.basis != "power_band":
        raise ValueError(f"Unknown basis {opts.basis!r}")

    # Power-band (m=0) or hybrid m outer dyadic shells + power-band tip on
    # [0, H * 2^(-m)] for every corner!
    m_shells = max(0, int(opts.outer_shells))
    tip_scale = 2.0 ** (-m_shells)
    tol_pb = float(opts.power_tol)
    dec_prec = 75 if tol_pb <= 1e-13 else 65
    pb_d_pure = build_power_band_basis(
        band=opts.band,
        tol=tol_pb,
        kind="dirichlet",
        n_coarse=nc,
        include_constant=True,
        decimal_prec=dec_prec,
    )
    pb_n_pure = build_power_band_basis(
        band=opts.band,
        tol=tol_pb,
        kind="neumann",
        n_coarse=nc,
        include_constant=False,
        decimal_prec=dec_prec,
    )
    pb_d_mix = build_power_band_basis(
        band=mixed_band,
        tol=tol_pb,
        kind="dirichlet",
        n_coarse=nc,
        include_constant=False,
        decimal_prec=dec_prec,
    )
    pb_n_mix = build_power_band_basis(
        band=mixed_band,
        tol=tol_pb,
        kind="neumann",
        n_coarse=nc,
        include_constant=False,
        decimal_prec=dec_prec,
    )

    # Outer dyadic Gauss-Legendre shells + middle panels
    gauss_panels: list[_BoundaryPanel] = list(base_mid_panels)
    if m_shells > 0:
        for c in range(nv):
            h_c = float(corner_radii[c])
            outer_edges = [
                h_c * (2.0 ** (-k)) for k in range(m_shells, -1, -1)
            ]
            for br in (1, 0):
                segs = list(pairwise(outer_edges))
                if br == 1:
                    segs = list(reversed(segs))
                for a_e, b_e in segs:
                    gauss_panels.append(_BoundaryPanel(c, br, a_e, b_e))

    n_branches = 2 * nv
    pbs: list[PowerBandCornerBasis] = []
    br_is_d: list[bool] = []
    for i in range(n_branches):
        c_i, br_i = i // 2, i % 2
        s_i = c_i if br_i == 0 else (c_i - 1) % nv
        is_d_i = sk[s_i] == "dirichlet"
        br_is_d.append(is_d_i)
        if c_i in mixed_set:
            pbs.append(pb_d_mix if is_d_i else pb_n_mix)
        else:
            pbs.append(pb_d_pure if is_d_i else pb_n_pure)

    sl_br: list[slice] = []
    off = 0
    for pb_i in pbs:
        sl_br.append(slice(off, off + pb_i.num_nodes))
        off += pb_i.num_nodes
    n_gauss = len(gauss_panels) * nc
    sl_gauss = slice(off, off + n_gauss)
    off += n_gauss
    sl_aug = slice(off, off + m_mix)
    n_tot = off + m_mix

    tip_radii = corner_radii * tip_scale
    branch_pts = [
        BoundaryPoints2D(
            domain, i // 2, i % 2, float(tip_radii[i // 2]) * pbs[i].nodes
        )
        for i in range(n_branches)
    ]

    a_sys = np.zeros((n_tot, n_tot), dtype=float)
    rhs = np.zeros(n_tot, dtype=float)

    if n_gauss > 0:
        x_g, w_g = _panel_points(domain, gauss_panels, nc)
        sw_g = np.sqrt(w_g)
        g_is_d = np.array([sk[int(s)] == "dirichlet" for s in x_g.side])
        k_gg = _mixed_ds_kernel_matrix(x_g, x_g, g_is_d, g_is_d) * w_g[None, :]
        a_sys[sl_gauss, sl_gauss] = (
            sw_g[:, None] * k_gg / sw_g[None, :]
        )
        phi_g, dphi_g = _eval_mixed_harmonic_basis(v_mix, x_g.z)
        a_sys[sl_gauss, sl_aug] = (
            np.where(
                g_is_d[:, None],
                -2.0 * phi_g,
                2.0 * np.real(dphi_g * x_g.normal[:, None]),
            )
            * sw_g[:, None]
        )
        rhs[sl_gauss] = (
            np.where(
                g_is_d, -2.0 * dirichlet_data(x_g), 2.0 * neumann_data(x_g)
            )
            * sw_g
        )
    else:
        x_g = None
        sw_g = np.empty(0, dtype=float)
        g_is_d = np.empty(0, dtype=bool)

    for i in range(n_branches):
        c_i, br_i = i // 2, i % 2
        h_i = float(tip_radii[c_i])
        pb_i = pbs[i]
        sx_i = pb_i.nodes ** pb_i.weight_exponent
        phi_i, dphi_i = _eval_mixed_harmonic_basis(v_mix, branch_pts[i].z)
        if br_is_d[i]:
            rhs[sl_br[i]] = -2.0 * dirichlet_data(branch_pts[i]) * sx_i
            a_sys[sl_br[i], sl_aug] = -2.0 * phi_i * sx_i[:, None]
        else:
            rhs[sl_br[i]] = 2.0 * neumann_data(branch_pts[i]) * sx_i
            a_sys[sl_br[i], sl_aug] = (
                2.0
                * np.real(dphi_i * branch_pts[i].normal[:, None])
                * sx_i[:, None]
            )

        yq_pts = BoundaryPoints2D(domain, c_i, br_i, h_i * pb_i.far_nodes)
        yi_d_far = np.full(len(yq_pts), br_is_d[i], dtype=bool)
        nf = pb_i.n_fine_per_panel
        edges_pb = pb_i.fine_edges
        fine_panels_i: list[_BoundaryPanel] | None = None
        y_f_i: BoundaryPoints2D | None = None
        w_f_i: np.ndarray | None = None
        e_m_i: np.ndarray | None = None

        def _ensure_fine(
            _c: int = c_i,
            _br: int = br_i,
            _h: float = h_i,
            _pb: PowerBandCornerBasis = pb_i,
            _nf: int = nf,
            _edges: np.ndarray = edges_pb,
        ) -> tuple[BoundaryPoints2D, np.ndarray, np.ndarray]:
            nonlocal fine_panels_i, y_f_i, w_f_i, e_m_i
            if y_f_i is None:
                fine_panels_i = [
                    _BoundaryPanel(
                        _c,
                        _br,
                        _h * float(_edges[q]),
                        _h * float(_edges[q + 1]),
                    )
                    for q in range(len(_edges) - 1)
                ]
                y_f_i, w_f_i = _panel_points(domain, fine_panels_i, _nf)
                e_m_i = (
                    _pb.fine_interp
                    if _br == 0
                    else _pb.fine_interp.reshape(-1, _nf, _pb.num_nodes)[
                        :, ::-1, :
                    ].reshape(-1, _pb.num_nodes)
                )
            assert y_f_i is not None and w_f_i is not None and e_m_i is not None
            return y_f_i, w_f_i, e_m_i

        for j in range(n_branches):
            sx_j = pbs[j].nodes ** pbs[j].weight_exponent
            xj_d = np.full(len(branch_pts[j]), br_is_d[j], dtype=bool)
            if j // 2 == c_i:
                side_i = int(branch_pts[i].side[0])
                if j == i and domain.curvatures[side_i] == 0.0:
                    continue
                y_f, w_f, e_m = _ensure_fine()
                yi_d_f = np.full(len(y_f), br_is_d[i], dtype=bool)
                k_f = (
                    _mixed_ds_kernel_matrix(
                        branch_pts[j], y_f, xj_d, yi_d_f
                    )
                    * w_f[None, :]
                )
                a_sys[sl_br[j], sl_br[i]] = sx_j[:, None] * (k_f @ e_m)
            else:
                k_far = (
                    _mixed_ds_kernel_matrix(
                        branch_pts[j], yq_pts, xj_d, yi_d_far
                    )
                    * h_i
                )
                a_sys[sl_br[j], sl_br[i]] = sx_j[:, None] * (
                    k_far @ pb_i.far_matrix
                )

        if n_gauss > 0:
            assert x_g is not None
            # Use fine rule for outer dyadic shells sharing the same corner c_i
            same_c_g = x_g.corner == c_i
            if np.any(same_c_g):
                y_f, w_f, e_m = _ensure_fine()
                yi_d_f = np.full(len(y_f), br_is_d[i], dtype=bool)
                k_gf = (
                    _mixed_ds_kernel_matrix(x_g, y_f, g_is_d, yi_d_f)
                    * w_f[None, :]
                )
                a_sys[sl_gauss, sl_br[i]] = sw_g[:, None] * (k_gf @ e_m)
            else:
                k_gf = (
                    _mixed_ds_kernel_matrix(x_g, yq_pts, g_is_d, yi_d_far)
                    * h_i
                )
                a_sys[sl_gauss, sl_br[i]] = sw_g[:, None] * (
                    k_gf @ pb_i.far_matrix
                )

    if n_gauss > 0:
        assert x_g is not None
        for j in range(n_branches):
            sx_j = pbs[j].nodes ** pbs[j].weight_exponent
            xj_d = np.full(len(branch_pts[j]), br_is_d[j], dtype=bool)
            a_sys[sl_br[j], sl_gauss] = sx_j[:, None] * (
                _mixed_ds_kernel_matrix(branch_pts[j], x_g, xj_d, g_is_d)
                * sw_g[None, :]
            )

    # Augmented corner trace rows: -2 a_m - 2 D_D(V_m) - 2 S_N(V_m) = -2 g(V_m)
    for m_idx, c_m in enumerate(mixed_corners):
        row = sl_aug.start + m_idx
        x_v = BoundaryPoints2D(domain, c_m, 0, np.array([0.0]))
        rhs[row] = -2.0 * float(dirichlet_data(x_v)[0])
        a_sys[row, sl_aug.start + m_idx] = -2.0
        xv_d = np.array([True])
        if n_gauss > 0:
            assert x_g is not None
            k_vg = _mixed_ds_kernel_matrix(x_v, x_g, xv_d, g_is_d)[0]
            inc_n_g = (x_g.corner == c_m) & (~g_is_d)
            if np.any(inc_n_g):
                k_vg[inc_n_g] = np.log(np.abs(x_g.offset[inc_n_g])) / math.pi
            a_sys[row, sl_gauss] = k_vg * sw_g
        for i in range(n_branches):
            c_i, br_i = i // 2, i % 2
            h_i = float(tip_radii[c_i])
            pb_i = pbs[i]
            if c_i == c_m:
                side_i = int(branch_pts[i].side[0])
                if br_is_d[i] and domain.curvatures[side_i] == 0.0:
                    continue
                nf = pb_i.n_fine_per_panel
                edges_pb = pb_i.fine_edges
                f_pans = [
                    _BoundaryPanel(
                        c_i,
                        br_i,
                        h_i * float(edges_pb[q]),
                        h_i * float(edges_pb[q + 1]),
                    )
                    for q in range(len(edges_pb) - 1)
                ]
                y_f, w_f = _panel_points(domain, f_pans, nf)
                e_m = (
                    pb_i.fine_interp
                    if br_i == 0
                    else pb_i.fine_interp.reshape(-1, nf, pb_i.num_nodes)[
                        :, ::-1, :
                    ].reshape(-1, pb_i.num_nodes)
                )
                if br_is_d[i]:
                    k_v = (y_f.curvature / (2.0 * math.pi)) * w_f
                else:
                    k_v = (np.log(np.abs(y_f.offset)) / math.pi) * w_f
                a_sys[row, sl_br[i]] = k_v @ e_m
            else:
                yq_pts = BoundaryPoints2D(
                    domain, c_i, br_i, h_i * pb_i.far_nodes
                )
                yi_d_far = np.full(len(yq_pts), br_is_d[i], dtype=bool)
                k_far = (
                    _mixed_ds_kernel_matrix(x_v, yq_pts, xv_d, yi_d_far)[0]
                    * h_i
                )
                a_sys[row, sl_br[i]] = k_far @ pb_i.far_matrix

    for k in range(sl_aug.start):
        a_sys[k, k] += 1.0

    # Column-equilibrated LU with fast O(n^2) LAPACK 1-norm rcond
    col_norm = np.linalg.norm(a_sys, axis=0)
    col_norm = np.where(col_norm > 0.0, col_norm, 1.0)
    a_eq = a_sys / col_norm[None, :]
    lu_eq, piv_eq = lu_factor(a_eq)
    anorm = float(np.linalg.norm(a_eq, 1))
    gecon_p: Any = get_lapack_funcs("gecon", (lu_eq,))
    rcond_val, _ = gecon_p(lu_eq, anorm)
    cond_est = (1.0 / float(rcond_val)) if float(rcond_val) > 0.0 else math.inf
    sol_eq = lu_solve((lu_eq, piv_eq), rhs)
    sol_vec = sol_eq / col_norm
    res = float(
        np.linalg.norm(a_sys @ sol_vec - rhs)
        / max(np.linalg.norm(rhs), 1e-300)
    )

    d_panels = []
    n_panels = []
    for i in range(n_branches):
        c_i, br_i = i // 2, i % 2
        h_i = float(tip_radii[c_i])
        pb_i = pbs[i]
        nf = pb_i.n_fine_per_panel
        edges_pb = pb_i.fine_edges
        rho_f = pb_i.fine_interp @ sol_vec[sl_br[i]]
        target_list = d_panels if br_is_d[i] else n_panels
        for q in range(len(edges_pb) - 1):
            sl = slice(q * nf, (q + 1) * nf)
            vals = rho_f[sl] if br_i == 0 else rho_f[sl][::-1]
            target_list.append(
                (
                    _BoundaryPanel(
                        c_i,
                        br_i,
                        h_i * float(edges_pb[q]),
                        h_i * float(edges_pb[q + 1]),
                    ),
                    vals,
                )
            )
    if n_gauss > 0:
        y_g = sol_vec[sl_gauss] / sw_g
        for idx_p, pan in enumerate(gauss_panels):
            side_p = (
                pan.corner
                if pan.branch == 0
                else (pan.corner - 1) % nv
            )
            vals_p = y_g[idx_p * nc : (idx_p + 1) * nc].copy()
            if sk[side_p] == "dirichlet":
                d_panels.append((pan, vals_p))
            else:
                n_panels.append((pan, vals_p))

    sol = MixedCornerBVPSolution(
        domain=domain,
        side_kinds=sk,
        dirichlet_panels=d_panels,
        neumann_panels=n_panels,
        mixed_corners=mixed_corners,
        harmonic_coeffs=sol_vec[sl_aug].copy(),
        options=opts,
    )
    info = {
        "basis": "power_band",
        "mode": (
            "mixed_hybrid_power_band"
            if m_shells > 0
            else "mixed_power_band"
        ),
        "unknowns": n_tot,
        "mixed_corners": mixed_corners,
        "condition_number": cond_est,
        "residual": res,
        "outer_shells": m_shells,
    }
    return sol, info
