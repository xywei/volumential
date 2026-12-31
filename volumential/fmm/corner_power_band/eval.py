# SPDX-License-Identifier: MIT
"""Near-corner potential/gradient evaluation and GMRES linear solver."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from scipy.linalg import lu_solve

from volumential.fmm.corner_power_band._dd_linalg import (
    _gauss_legendre_rule,
    _gauss_unit_interval,
    _legendre_interp_matrix,
)
from volumential.fmm.corner_power_band.basis import (
    PowerBandCornerBasis,
    build_power_band_basis,
)
from volumential.fmm.corner_power_band.geometry import (
    BoundaryPoints2D,
    PolygonDomain2D,
    ShiftedChebyshevSideFit,
    _bie_kernel_matrix,
    _BoundaryPanel,
    _free_space_green_2d,
    _kernel_alpha_beta,
    _kernel_alpha_m1_over_r2,
    _panel_points,
    _pde_dtype,
    _validate_pde,
)
from volumential.fmm.corner_power_band.operator import (
    CornerBlock,
    CornerOptions,
    build_dyadic_rcip_corner_operator,
    build_power_band_corner_operator,
)


def _mgs_gmres(
    matvec: Callable[[np.ndarray], np.ndarray],
    rhs: np.ndarray,
    *,
    tol: float = 1e-15,
    maxiter: int = 250,
) -> tuple[np.ndarray, int, float]:
    """Unrestarted modified Gram-Schmidt GMRES for real or complex systems."""
    dtype = np.result_type(rhs, float)
    rhs_arr = np.asarray(rhs, dtype=dtype)
    n = len(rhs_arr)
    beta = float(np.linalg.norm(rhs_arr))
    if beta == 0.0:
        return np.zeros(n, dtype=dtype), 0, 0.0
    m_cap = min(maxiter, n)
    q_basis = np.empty((m_cap + 1, n), dtype=dtype)
    q_basis[0] = rhs_arr / beta
    hessenberg = np.zeros((m_cap + 1, m_cap), dtype=dtype)
    old_res, res, last_k = 1.0, 1.0, 0
    y_sol = np.zeros(1, dtype=dtype)
    for k in range(m_cap):
        last_k = k
        v = matvec(q_basis[k])
        for _ in range(2):
            for j in range(k + 1):
                c = np.vdot(q_basis[j], v)
                hessenberg[j, k] += c
                v = v - c * q_basis[j]
        h_next = float(np.linalg.norm(v))
        hessenberg[k + 1, k] = h_next
        e1 = np.zeros(k + 2, dtype=dtype)
        e1[0] = beta
        y_sol, *_ = np.linalg.lstsq(hessenberg[: k + 2, : k + 1], e1, rcond=None)
        res = float(np.linalg.norm(hessenberg[: k + 2, : k + 1] @ y_sol - e1) / beta)
        if res < tol or h_next < 1e-300 or (res < 1e-13 and res > 0.5 * old_res):
            break
        old_res = res
        q_basis[k + 1] = v / h_next
    return q_basis[: last_k + 1].T @ y_sol, last_k + 1, res


def _group_panels_by_order(
    domain: PolygonDomain2D,
    panels: Sequence[tuple[_BoundaryPanel, np.ndarray]],
) -> list[tuple[BoundaryPoints2D, np.ndarray, np.ndarray]]:
    """Batch panels by quadrature order into ``(pts, weights, values)``."""
    by_order: dict[int, list[tuple[_BoundaryPanel, np.ndarray]]] = {}
    for p, v in panels:
        by_order.setdefault(len(v), []).append((p, v))
    out: list[tuple[BoundaryPoints2D, np.ndarray, np.ndarray]] = []
    for n_p, grp in by_order.items():
        yg, wg = _panel_points(domain, [p for p, _ in grp], n_p)
        out.append((yg, wg, np.concatenate([v for _, v in grp])))
    return out


def _expand_pb_local_panels(
    corner_idx: int,
    h_j: float,
    pb: PowerBandCornerBasis,
    y_band: np.ndarray,
) -> tuple[list[tuple[_BoundaryPanel, np.ndarray]], float]:
    """Expand local 2-side power-band coefficients ``[s1, s0]`` into fine panels."""
    n_b, nf, edges = pb.num_nodes, pb.n_fine_per_panel, pb.fine_edges
    rho_s1 = pb.fine_interp @ y_band[:n_b]
    rho_s0 = pb.fine_interp @ y_band[n_b:]
    tip_res = float(max(abs(rho_s1[0]), abs(rho_s0[0])))
    out: list[tuple[_BoundaryPanel, np.ndarray]] = []
    for q in range(len(edges) - 1):
        sl = slice(q * nf, (q + 1) * nf)
        a_e, b_e = float(h_j * edges[q]), float(h_j * edges[q + 1])
        out.append((_BoundaryPanel(corner_idx, 1, a_e, b_e), rho_s1[sl][::-1]))
        out.append((_BoundaryPanel(corner_idx, 0, a_e, b_e), rho_s0[sl]))
    return out, tip_res


def _eval_kernel_block(
    disp: np.ndarray,
    ny: np.ndarray,
    kind: str,
    pde: str,
    param: float,
    *,
    compute_gradient: bool,
    delta_laplace: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Evaluate 2D layer potential kernel and optional ``(gx, gy)`` blocks."""
    r2 = np.real(disp * np.conj(disp))
    r_arr = np.sqrt(r2)
    if kind == "dirichlet":
        dot = np.real(disp * np.conj(ny))
        if delta_laplace:
            am1_r2 = _kernel_alpha_m1_over_r2(r_arr, pde, param)
            k_pot = am1_r2 * dot / (2.0 * math.pi)
            if not compute_gradient:
                return k_pot, None, None
            _, beta = _kernel_alpha_beta(r_arr, pde, param)
            fac = am1_r2 / (2.0 * math.pi)
        else:
            alpha, beta = _kernel_alpha_beta(r_arr, pde, param)
            k_pot = alpha * dot / (2.0 * math.pi * r2)
            if not compute_gradient:
                return k_pot, None, None
            fac = alpha / (2.0 * math.pi * r2)
        u_r2 = dot / r2
        kx = fac * (ny.real - 2.0 * u_r2 * disp.real) + beta * u_r2 * disp.real
        ky = fac * (ny.imag - 2.0 * u_r2 * disp.imag) + beta * u_r2 * disp.imag
        return k_pot, kx, ky

    k_pot = _free_space_green_2d(r_arr, pde, param)
    if not compute_gradient:
        return k_pot, None, None
    alpha, _ = _kernel_alpha_beta(r_arr, pde, param)
    fac = -alpha / (2.0 * math.pi * r2)
    return k_pot, fac * disp.real, fac * disp.imag


def _evaluate_panel_potential_and_grad(
    domain: PolygonDomain2D,
    panels: Sequence[tuple[_BoundaryPanel, np.ndarray]],
    kind: str,
    targets_z: np.ndarray,
    *,
    corner_indices: np.ndarray | None = None,
    corner_offsets: np.ndarray | None = None,
    compute_gradient: bool = False,
    pde: str = "laplace",
    param: float = 0.0,
    delta_laplace: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate 2D layer potential and optional gradient via adaptive panels."""
    pde_n, p_val = _validate_pde(pde, param)
    dtype = _pde_dtype(pde_n)
    if panels and np.iscomplexobj(panels[0][1]):
        dtype = np.complex128
    z_arr = np.asarray(targets_z, dtype=complex)
    n_tgt = len(z_arr)
    cor_t = (
        np.full(n_tgt, -1, dtype=int)
        if corner_indices is None
        else np.asarray(corner_indices, dtype=int)
    )
    off_t = (
        np.zeros(n_tgt, dtype=complex)
        if corner_offsets is None
        else np.asarray(corner_offsets, dtype=complex)
    )
    pot = np.zeros(n_tgt, dtype=dtype)
    gx_out = np.zeros(n_tgt, dtype=dtype) if compute_gradient else None
    gy_out = np.zeros(n_tgt, dtype=dtype) if compute_gradient else None

    def _disp(mask: np.ndarray, y_pts: BoundaryPoints2D) -> np.ndarray:
        return np.where(
            cor_t[mask, None] == y_pts.corner[None, :],
            off_t[mask, None] - y_pts.offset[None, :],
            z_arr[mask, None] - y_pts.z[None, :],
        )

    def _accum(
        mask: np.ndarray | None, disp: np.ndarray, ny: np.ndarray, wv: np.ndarray
    ) -> None:
        k_p, k_x, k_y = _eval_kernel_block(
            disp,
            ny,
            kind,
            pde_n,
            p_val,
            compute_gradient=compute_gradient,
            delta_laplace=delta_laplace,
        )
        sl = slice(None) if mask is None else mask
        pot[sl] += k_p @ wv
        if gx_out is not None and gy_out is not None:
            assert k_x is not None and k_y is not None
            gx_out[sl] += k_x @ wv
            gy_out[sl] += k_y @ wv

    order_groups: dict[int, list[tuple[_BoundaryPanel, np.ndarray]]] = {}
    for panel, vals in panels:
        order_groups.setdefault(len(vals), []).append((panel, vals))

    all_mask = np.ones(n_tgt, dtype=bool)
    for n_p, grp in order_groups.items():
        gx, gw, _ = _gauss_legendre_rule(n_p)
        xe, we, _ = _gauss_legendre_rule(max(n_p, 20))
        for start in range(0, len(grp), 128):
            chunk = grp[start : start + 128]
            c_len = len(chunk)
            c_panels = [p for p, _ in chunk]
            c_lens = np.array([p.length for p in c_panels], dtype=float)
            c_vals = np.concatenate([v for _, v in chunk])
            y_chunk, w_chunk = _panel_points(domain, c_panels, n_p)
            disp_q = _disp(all_mask, y_chunk).reshape(n_tgt, c_len, n_p)
            d_min = np.min(np.abs(disp_q), axis=2)

            ep_r = np.empty(2 * c_len, dtype=float)
            ep_r[0::2], ep_r[1::2] = (
                [p.r_lo for p in c_panels],
                [p.r_hi for p in c_panels],
            )
            y_ep = BoundaryPoints2D(
                domain,
                np.repeat([p.corner for p in c_panels], 2),
                np.repeat([p.branch for p in c_panels], 2),
                ep_r,
            )
            far_mat = (
                np.minimum(
                    d_min,
                    np.min(
                        np.abs(_disp(all_mask, y_ep).reshape(n_tgt, c_len, 2)),
                        axis=2,
                    ),
                )
                >= c_lens[None, :]
            )

            all_far = np.all(far_mat, axis=0)
            if np.any(all_far):
                f_cols = np.nonzero(all_far)[0]
                n_idx = (f_cols[:, None] * n_p + np.arange(n_p)[None, :]).ravel()
                _accum(
                    None,
                    disp_q[:, f_cols, :].reshape(n_tgt, len(f_cols) * n_p),
                    y_chunk.normal[n_idx][None, :],
                    c_vals[n_idx] * w_chunk[n_idx],
                )

            for col in np.nonzero(~all_far)[0]:
                panel, vals = chunk[int(col)]
                far = far_mat[:, int(col)]
                if np.any(far):
                    y_far = BoundaryPoints2D(
                        domain, panel.corner, panel.branch, panel.map_r(gx)
                    )
                    _accum(
                        far,
                        _disp(far, y_far),
                        y_far.normal[None, :],
                        vals * gw * (0.5 * panel.length),
                    )
                stack: list[tuple[float, float, np.ndarray]] = [
                    (-1.0, 1.0, np.nonzero(~far)[0])
                ]
                while stack:
                    a_xi, b_xi, idx_sub = stack.pop()
                    seg_len = 0.5 * (b_xi - a_xi) * panel.length
                    y_chk = BoundaryPoints2D(
                        domain,
                        panel.corner,
                        panel.branch,
                        panel.map_r(np.linspace(a_xi, b_xi, 9)),
                    )
                    sub_m = np.zeros(n_tgt, dtype=bool)
                    sub_m[idx_sub] = True
                    dd = np.min(np.abs(_disp(sub_m, y_chk)), axis=1)
                    ok = (
                        dd >= 0.999 * seg_len
                        if seg_len > 1e-14 * panel.length
                        else np.ones(len(idx_sub), dtype=bool)
                    )
                    if np.any(ok):
                        xi_ev = 0.5 * (a_xi + b_xi) + 0.5 * (b_xi - a_xi) * xe
                        y_ev = BoundaryPoints2D(
                            domain, panel.corner, panel.branch, panel.map_r(xi_ev)
                        )
                        ok_m = np.zeros(n_tgt, dtype=bool)
                        ok_m[idx_sub[ok]] = True
                        _accum(
                            ok_m,
                            _disp(ok_m, y_ev),
                            y_ev.normal[None, :],
                            (_legendre_interp_matrix(n_p, xi_ev) @ vals)
                            * we
                            * (0.5 * seg_len),
                        )
                    if np.any(~ok):
                        mid_xi = 0.5 * (a_xi + b_xi)
                        rem = idx_sub[~ok]
                        stack.extend(((a_xi, mid_xi, rem), (mid_xi, b_xi, rem)))

    if gx_out is None or gy_out is None:
        return pot, None
    return pot, np.column_stack([gx_out, gy_out])


def _dirichlet_kernel_diff_from_corner(
    domain: PolygonDomain2D,
    corner_idx: int,
    tgt_branch: int,
    tgt_r: np.ndarray,
    src_panel: _BoundaryPanel,
    src_order: int,
) -> np.ndarray:
    """Evaluate ``K~(x, y) - K~(V_j, y)`` for Dirichlet without cancellation."""
    src_side = (
        src_panel.corner
        if src_panel.branch == 0
        else (src_panel.corner - 1) % domain.num_vertices
    )
    tgt_side = (
        corner_idx if tgt_branch == 0 else (corner_idx - 1) % domain.num_vertices
    )
    if src_side == tgt_side:
        return np.zeros((len(tgt_r), src_order), dtype=float)
    gx, gw, _ = _gauss_legendre_rule(src_order)
    y_pts = BoundaryPoints2D(
        domain, src_panel.corner, src_panel.branch, src_panel.map_r(gx)
    )
    x_pts = BoundaryPoints2D(domain, corner_idx, tgt_branch, tgt_r)
    d0 = (
        -y_pts.offset[None, :]
        if src_panel.corner == corner_idx
        else (domain.vertices[corner_idx] - y_pts.z)[None, :]
    )
    dz = x_pts.offset[:, None]
    return (np.imag(y_pts.tangent[None, :] * dz / ((d0 + dz) * d0)) / math.pi) * (
        0.5 * src_panel.length * gw
    )[None, :]


def _delta_dirichlet_kernel_diff(
    d0: np.ndarray,
    dz: np.ndarray,
    ny: np.ndarray,
    pde: str,
    param: float,
) -> np.ndarray:
    """Evaluate ``-2 * (delta_K_k(d0 + dz) - delta_K_k(d0))`` cancellation-free."""
    small = np.abs(dz) < 1e-5 * np.maximum(np.abs(d0), 1e-300)
    _, gx_m, gy_m = _eval_kernel_block(
        d0 + 0.5 * dz,
        ny,
        "dirichlet",
        pde,
        param,
        compute_gradient=True,
        delta_laplace=True,
    )
    assert gx_m is not None and gy_m is not None
    taylor = -2.0 * (gx_m * dz.real + gy_m * dz.imag)
    kp1, _, _ = _eval_kernel_block(
        d0 + dz,
        ny,
        "dirichlet",
        pde,
        param,
        compute_gradient=False,
        delta_laplace=True,
    )
    kp0, _, _ = _eval_kernel_block(
        d0, ny, "dirichlet", pde, param, compute_gradient=False, delta_laplace=True
    )
    return np.where(small, taylor, -2.0 * (kp1 - kp0))


def _far_dirichlet_diff_action(
    domain: PolygonDomain2D,
    corner_idx: int,
    br: int,
    r_vals: np.ndarray,
    far_groups: Sequence[tuple[BoundaryPoints2D, np.ndarray, np.ndarray]],
    b_shift: float | complex,
    pde: str,
    param: float,
    loc_opp_quad: dict[int, tuple[BoundaryPoints2D, np.ndarray]] | None = None,
    b_loc_const: float | complex = 0.0,
) -> np.ndarray:
    """Evaluate cancellation-free far Dirichlet difference action on an arm."""
    dtype = _pde_dtype(pde)
    out = np.zeros(len(r_vals), dtype=dtype)
    tgt_side = corner_idx if br == 0 else (corner_idx - 1) % domain.num_vertices
    v_j = domain.vertices[corner_idx]
    x_pts = BoundaryPoints2D(domain, corner_idx, br, r_vals)
    dz = x_pts.offset[:, None]
    for yg, wg, vg in far_groups:
        diff_s = yg.side != tgt_side
        if not np.any(diff_s):
            continue
        d0 = np.where(yg.corner == corner_idx, -yg.offset, v_j - yg.z)[None, :]
        sd0 = np.where(diff_s[None, :], d0, 1.0)
        sd = np.where(diff_s[None, :], d0 + dz, 1.0)
        dk0 = np.where(
            diff_s[None, :],
            np.imag(yg.tangent[None, :] * dz / (sd * sd0)) / math.pi,
            0.0,
        )
        out += dk0 @ (wg * (vg - b_shift))
        if pde != "laplace":
            dk_p = np.where(
                diff_s[None, :],
                _delta_dirichlet_kernel_diff(
                    sd0, dz, yg.normal[None, :], pde, param
                ),
                0.0,
            )
            out += dk_p @ (wg * vg)
    if pde != "laplace" and loc_opp_quad is not None and b_loc_const != 0.0:
        y_opp, w_opp = loc_opp_quad[1 - br]
        dk_l, _, _ = _eval_kernel_block(
            x_pts.offset[:, None] - y_opp.offset[None, :],
            y_opp.normal[None, :],
            "dirichlet",
            pde,
            param,
            compute_gradient=False,
            delta_laplace=True,
        )
        out += b_loc_const * ((-2.0 * dk_l) @ w_opp)
    return out


def _eval_far_neumann_on_points(
    domain: PolygonDomain2D,
    far_panels: Sequence[tuple[_BoundaryPanel, np.ndarray]],
    x_pts: BoundaryPoints2D,
    pde: str,
    param: float,
) -> np.ndarray:
    """Evaluate ``int_{far} 2 K'_k(x, y) sigma(y) ds_y`` with near subdivision."""
    dtype = (
        np.complex128
        if (pde == "helmholtz" or (far_panels and np.iscomplexobj(far_panels[0][1])))
        else np.float64
    )
    out = np.zeros(len(x_pts), dtype=dtype)
    by_order: dict[int, list[tuple[_BoundaryPanel, np.ndarray]]] = {}
    for p, v in far_panels:
        by_order.setdefault(len(v), []).append((p, v))
    for n_p, grp in by_order.items():
        xe, we, _ = _gauss_legendre_rule(max(n_p, 24))
        c_panels = [p for p, _ in grp]
        y_all, w_all = _panel_points(domain, c_panels, n_p)
        v_all = np.concatenate([v for _, v in grp])
        disp_all = np.where(
            x_pts.corner[:, None] == y_all.corner[None, :],
            x_pts.offset[:, None] - y_all.offset[None, :],
            x_pts.z[:, None] - y_all.z[None, :],
        )
        d_mat = np.min(
            np.abs(disp_all).reshape(len(x_pts), len(grp), n_p), axis=(0, 2)
        )
        lens = np.array([p.length for p in c_panels], dtype=float)
        far_idx = np.nonzero(d_mat >= 0.8 * lens)[0]
        if len(far_idx) > 0:
            n_idx = (far_idx[:, None] * n_p + np.arange(n_p)[None, :]).ravel()
            y_f = BoundaryPoints2D(
                domain, y_all.corner[n_idx], y_all.branch[n_idx], y_all.r[n_idx]
            )
            out += _bie_kernel_matrix(
                x_pts, y_f, "neumann", pde=pde, param=param
            ) @ (w_all[n_idx] * v_all[n_idx])
        for idx_near in np.nonzero(d_mat < 0.8 * lens)[0]:
            panel, vals = grp[int(idx_near)]
            for a_xi, b_xi in ((-1.0, 0.0), (0.0, 1.0)):
                xi_s = 0.5 * (a_xi + b_xi) + 0.5 * (b_xi - a_xi) * xe
                y_s = BoundaryPoints2D(
                    domain, panel.corner, panel.branch, panel.map_r(xi_s)
                )
                v_s = _legendre_interp_matrix(n_p, xi_s) @ vals
                out += _bie_kernel_matrix(
                    x_pts, y_s, "neumann", pde=pde, param=param
                ) @ (0.25 * panel.length * we * v_s)
    return out


def _solve_neumann_corner_dyadic(
    domain: PolygonDomain2D,
    corner_idx: int,
    h_j: float,
    nc: int,
    rhs_star: np.ndarray,
    pde: str,
    param: float,
) -> tuple[list[tuple[_BoundaryPanel, np.ndarray]], float]:
    """Expand a local Neumann 4-panel star RHS into 45 unwound dyadic shells."""
    blk = build_dyadic_rcip_corner_operator(
        float(domain.opening_angles[corner_idx]),
        kind="neumann",
        n_coarse=nc,
        pde=pde,
        param=param,
        corner_radius=h_j,
    )
    local_panels = [
        (_BoundaryPanel(corner_idx, br, r_lo, r_hi), vals)
        for br, r_lo, r_hi, vals in blk.expand(
            rhs_star, corner_radius=h_j, project_rings=False, deep_levels=45
        )
    ]
    tip_vals = [
        abs(vals[0] if p.branch == 0 else vals[-1])
        for p, vals in local_panels
        if p.r_lo == 0.0
    ]
    return local_panels, float(max(tip_vals, default=0.0))


class CornerBVPSolution:
    """Solved 2D boundary integral density supporting field and gradient queries."""

    def __init__(
        self,
        domain: PolygonDomain2D,
        kind: str,
        panels: list[tuple[_BoundaryPanel, np.ndarray]],
        corner_radii: np.ndarray,
        options: CornerOptions,
        boundary_data: Callable[[BoundaryPoints2D], np.ndarray],
        *,
        corner_blocks: list[CornerBlock] | None = None,
        coarse_star_rhs: list[np.ndarray] | None = None,
    ) -> None:
        self.domain = domain
        self.kind = kind
        self.panels = panels
        self.corner_radii = np.asarray(corner_radii, dtype=float)
        self.options = options
        self.boundary_data = boundary_data
        self.corner_blocks = corner_blocks
        self.coarse_star_rhs = coarse_star_rhs

    def evaluate_field(
        self,
        targets_z: np.ndarray,
        *,
        corner_indices: np.ndarray | None = None,
        corner_offsets: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate the interior potential ``u(z)`` at targets."""
        pde_n, p_val = _validate_pde(self.options.pde, self.options.param)
        pot, _ = _evaluate_panel_potential_and_grad(
            self.domain,
            self.panels,
            self.kind,
            targets_z,
            corner_indices=corner_indices,
            corner_offsets=corner_offsets,
            compute_gradient=False,
            pde=pde_n,
            param=p_val,
        )
        return pot

    def split_corner_density(
        self,
        corner_idx: int,
        *,
        exact_data_diff: Callable[[int, np.ndarray], np.ndarray] | None = None,
        drop_constant_in_split: bool = True,
        project_rings: bool | None = None,
    ) -> tuple[float | complex, list[tuple[_BoundaryPanel, np.ndarray]], float]:
        """Compute stabilized near-corner density at corner ``j`` (D or N)."""
        dom = self.domain
        pde_n, p_val = _validate_pde(self.options.pde, self.options.param)
        dtype = _pde_dtype(pde_n)
        h_j = float(self.corner_radii[corner_idx])
        far_panels = [
            (p, v)
            for p, v in self.panels
            if not (p.corner == corner_idx and p.r_hi <= h_j * (1.0 + 1e-9))
        ]
        hc = 0.5 * h_j
        star_panels = [
            _BoundaryPanel(corner_idx, 1, hc, 2.0 * hc),
            _BoundaryPanel(corner_idx, 1, 0.0, hc),
            _BoundaryPanel(corner_idx, 0, 0.0, hc),
            _BoundaryPanel(corner_idx, 0, hc, 2.0 * hc),
        ]

        if self.kind == "neumann":
            nc = self.options.n_coarse
            x_star, _ = _panel_points(dom, star_panels, nc)
            rhs_star = 2.0 * np.asarray(
                self.boundary_data(x_star), dtype=dtype
            ) - _eval_far_neumann_on_points(dom, far_panels, x_star, pde_n, p_val)
            if pde_n == "laplace":
                c_null = sum(
                    float(
                        np.dot(0.5 * p.length * _gauss_legendre_rule(len(v))[1], v)
                    )
                    for p, v in self.panels
                )
                rhs_star = rhs_star - c_null
            loc_n, tip_r = _solve_neumann_corner_dyadic(
                dom, corner_idx, h_j, nc, rhs_star, pde_n, p_val
            )
            return 0.0, far_panels + loc_n, tip_r

        far_groups = _group_panels_by_order(dom, far_panels)
        c0 = np.zeros(2, dtype=dtype)
        c1 = np.zeros(2, dtype=float)
        zero_r = np.array([0.0], dtype=float)
        for y_grp, w_grp, v_grp in far_groups:
            for br in (0, 1):
                tgt_side = (
                    corner_idx if br == 0 else (corner_idx - 1) % dom.num_vertices
                )
                valid = (y_grp.side != tgt_side) & (y_grp.corner != corner_idx)
                if not np.any(valid):
                    continue
                x_tip = BoundaryPoints2D(dom, corner_idx, br, zero_r)
                k_row = (
                    _bie_kernel_matrix(
                        x_tip, y_grp, "dirichlet", pde=pde_n, param=p_val
                    )[0]
                    * w_grp
                )
                c0[br] += np.where(valid, k_row, 0.0) @ v_grp
                k_lap = _bie_kernel_matrix(x_tip, y_grp, "dirichlet")[0] * w_grp
                c1[br] += float(np.sum(np.where(valid, k_lap, 0.0)))

        g_corner = self.boundary_data(BoundaryPoints2D(dom, corner_idx, 0, zero_r))[
            0
        ]
        b_raw = np.mean((2.0 * g_corner + c0) / (-2.0 + c1))
        b_const: float | complex = (
            complex(b_raw) if pde_n == "helmholtz" else float(b_raw)
        )

        side_fits: dict[int, ShiftedChebyshevSideFit] = {}
        if exact_data_diff is None:
            r_u, _ = _gauss_unit_interval(60)
            for br in (0, 1):
                side_fits[br] = ShiftedChebyshevSideFit(
                    r_u,
                    self.boundary_data(
                        BoundaryPoints2D(dom, corner_idx, br, h_j * r_u)
                    ),
                )

        loc_fine_opp: dict[int, tuple[BoundaryPoints2D, np.ndarray]] | None = None
        if pde_n != "laplace":
            pb_q = build_power_band_basis(
                band=self.options.band,
                tol=self.options.power_tol,
                kind="dirichlet",
                n_coarse=self.options.n_coarse,
            )
            loc_fine_opp = {
                br: (
                    BoundaryPoints2D(dom, corner_idx, br, h_j * pb_q.fine_nodes),
                    h_j * pb_q.fine_weights,
                )
                for br in (0, 1)
            }

        def _far_diff_rhs(br: int, r_vals: np.ndarray) -> np.ndarray:
            g_d = (
                np.asarray(exact_data_diff(br, r_vals), dtype=dtype)
                if exact_data_diff is not None
                else np.asarray(
                    side_fits[br].difference_from_tip(r_vals / h_j), dtype=dtype
                )
            )
            return -2.0 * g_d - _far_dirichlet_diff_action(
                dom,
                corner_idx,
                br,
                r_vals,
                far_groups,
                b_const,
                pde_n,
                p_val,
                loc_fine_opp,
                b_const,
            )

        om_j = float(dom.opening_angles[corner_idx])
        proj_flag = (
            self.options.project_rings
            if project_rings is None
            else bool(project_rings)
        )
        shifted_far = [(p, v - b_const) for p, v in far_panels]

        if self.options.basis == "power_band" and self.options.outer_shells == 0:
            local_opts = CornerOptions(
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
                om_j, local_opts, corner_radius=2.0 * h_j
            )
            assert blk.power_basis is not None and blk.inner_lu is not None
            r_nodes = h_j * blk.power_basis.nodes
            y_band = lu_solve(
                blk.inner_lu,
                np.concatenate(
                    [_far_diff_rhs(1, r_nodes), _far_diff_rhs(0, r_nodes)]
                ),
            )
            local_panels, tip_res = _expand_pb_local_panels(
                corner_idx, h_j, blk.power_basis, y_band
            )
        else:
            nc = self.options.n_coarse
            gx, _, _ = _gauss_legendre_rule(nc)
            rhs_star = np.concatenate(
                [_far_diff_rhs(p.branch, p.map_r(gx)) for p in star_panels]
            )
            if self.options.basis == "power_band":
                local_opts = CornerOptions(
                    basis="power_band",
                    band=self.options.band,
                    power_tol=self.options.power_tol,
                    kind="dirichlet",
                    n_coarse=nc,
                    outer_shells=self.options.outer_shells,
                    include_constant=not drop_constant_in_split,
                    pde=pde_n,
                    param=p_val,
                )
                blk = build_power_band_corner_operator(
                    om_j, local_opts, corner_radius=h_j
                )
            else:
                blk = build_dyadic_rcip_corner_operator(
                    om_j,
                    kind="dirichlet",
                    n_coarse=nc,
                    pde=pde_n,
                    param=p_val,
                    corner_radius=h_j,
                )
            local_panels = [
                (_BoundaryPanel(corner_idx, br, r_lo, r_hi), vals)
                for br, r_lo, r_hi, vals in blk.expand(
                    rhs_star, corner_radius=h_j, project_rings=proj_flag
                )
            ]
            tip_res = float(
                max(
                    (
                        abs(v[0] if p.branch == 0 else v[-1])
                        for p, v in local_panels
                        if p.r_lo == 0.0
                    ),
                    default=0.0,
                )
            )
        return b_const, shifted_far + local_panels, tip_res

    def evaluate_field_and_gradient(
        self,
        targets_z: np.ndarray,
        *,
        corner_indices: np.ndarray | None = None,
        corner_offsets: np.ndarray | None = None,
        split_corner: int | None = None,
        exact_data_diff: Callable[[int, np.ndarray], np.ndarray] | None = None,
        drop_constant_in_split: bool = True,
        project_rings: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``u(z)`` and ``grad u(z)`` with optional stabilization."""
        pde_n, p_val = _validate_pde(self.options.pde, self.options.param)

        def _ev(
            plist: list[tuple[_BoundaryPanel, np.ndarray]],
            pde_k: str = pde_n,
            par_k: float = p_val,
            delta_lap: bool = False,
        ) -> tuple[np.ndarray, np.ndarray]:
            p_v, g_v = _evaluate_panel_potential_and_grad(
                self.domain,
                plist,
                self.kind,
                targets_z,
                corner_indices=corner_indices,
                corner_offsets=corner_offsets,
                compute_gradient=True,
                pde=pde_k,
                param=par_k,
                delta_laplace=delta_lap,
            )
            assert g_v is not None
            return p_v, g_v

        if split_corner is not None:
            b_const, use_panels, _ = self.split_corner_density(
                split_corner,
                exact_data_diff=exact_data_diff,
                drop_constant_in_split=drop_constant_in_split,
                project_rings=project_rings,
            )
            if self.kind == "dirichlet" and pde_n != "laplace":
                pot0, grad0 = _ev(use_panels, "laplace", 0.0)
                dpot, dgrad = _ev(
                    [(p, v + b_const) for p, v in use_panels], delta_lap=True
                )
                return pot0 - b_const + dpot, grad0 + dgrad
            pot, grad_xy = _ev(use_panels)
            return pot - b_const, grad_xy
        return _ev(self.panels)
