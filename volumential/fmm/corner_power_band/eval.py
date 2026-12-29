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
from volumential.fmm.corner_power_band.geometry import (
    BoundaryPoints2D,
    PolygonDomain2D,
    ShiftedChebyshevSideFit,
    _bie_kernel_matrix,
    _BoundaryPanel,
    _panel_points,
)
from volumential.fmm.corner_power_band.operator import (
    CornerBlock,
    CornerOptions,
    build_dyadic_rcip_corner_operator,
    build_power_band_corner_operator,
)


# ---------------------------------------------------------------------------
# GMRES helper, near-corner evaluator, and polygon Laplace solver
# ---------------------------------------------------------------------------


def _mgs_gmres(
    matvec: Callable[[np.ndarray], np.ndarray],
    rhs: np.ndarray,
    *,
    tol: float = 1e-15,
    maxiter: int = 250,
) -> tuple[np.ndarray, int, float]:
    """Unrestarted modified Gram-Schmidt GMRES for real linear systems."""
    n = len(rhs)
    beta = float(np.linalg.norm(rhs))
    if beta == 0.0:
        return np.zeros(n, dtype=float), 0, 0.0
    m_cap = min(maxiter, n)
    q_basis = np.empty((m_cap + 1, n), dtype=float)
    q_basis[0] = rhs / beta
    hessenberg = np.zeros((m_cap + 1, m_cap), dtype=float)
    old_res = 1.0
    y_sol = np.zeros(1, dtype=float)
    res = 1.0
    last_k = 0
    for k in range(m_cap):
        last_k = k
        v = matvec(q_basis[k])
        for _ in range(2):
            for j in range(k + 1):
                c = float(np.dot(q_basis[j], v))
                hessenberg[j, k] += c
                v = v - c * q_basis[j]
        h_next = float(np.linalg.norm(v))
        hessenberg[k + 1, k] = h_next
        e1 = np.zeros(k + 2, dtype=float)
        e1[0] = beta
        y_sol, *_ = np.linalg.lstsq(
            hessenberg[: k + 2, : k + 1], e1, rcond=None
        )
        res = float(
            np.linalg.norm(hessenberg[: k + 2, : k + 1] @ y_sol - e1) / beta
        )
        if res < tol or h_next < 1e-300 or (res < 1e-13 and res > 0.5 * old_res):
            break
        old_res = res
        q_basis[k + 1] = v / h_next
    return q_basis[: last_k + 1].T @ y_sol, last_k + 1, res


def _evaluate_panel_potential_and_grad(
    domain: PolygonDomain2D,
    panels: Sequence[tuple[_BoundaryPanel, np.ndarray]],
    kind: str,
    targets_z: np.ndarray,
    *,
    corner_indices: np.ndarray | None = None,
    corner_offsets: np.ndarray | None = None,
    compute_gradient: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate Laplace layer potential and optional gradient via adaptive panels.

    Uses exact corner-relative displacements whenever a target carries a
    matching corner index, and adaptively subdivides any panel whose distance
    to a target is smaller than the panel length.
    """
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

    pot = np.zeros(n_tgt, dtype=float)
    grad_cplx = np.zeros(n_tgt, dtype=complex) if compute_gradient else None

    def _disp_mask(
        mask: np.ndarray, y_pts: BoundaryPoints2D
    ) -> np.ndarray:
        return np.where(
            (cor_t[mask, None] == y_pts.corner[None, :]),
            off_t[mask, None] - y_pts.offset[None, :],
            z_arr[mask, None] - y_pts.z[None, :],
        )

    def _eval_kern(
        mask: np.ndarray, y_pts: BoundaryPoints2D, weights_v: np.ndarray
    ) -> None:
        disp = _disp_mask(mask, y_pts)
        if kind == "dirichlet":
            r2 = np.real(disp * np.conj(disp))
            k_val = np.real(disp * np.conj(y_pts.normal[None, :])) / (
                2.0 * math.pi * r2
            )
            pot[mask] += k_val @ weights_v
            if grad_cplx is not None:
                # f'(z) = -(1/(2*pi*i)) int rho(w)/(w - z)^2 dw, dw = tau ds
                # w - z = -disp, so (w - z)^2 = disp^2.
                k_grad = (
                    -y_pts.tangent[None, :]
                    / (2j * math.pi * disp * disp)
                )
                grad_cplx[mask] += k_grad @ weights_v
        else:
            k_val = -np.log(np.abs(disp)) / (2.0 * math.pi)
            pot[mask] += k_val @ weights_v
            if grad_cplx is not None:
                # f'(z) = -(1/(2*pi)) int rho(y) / (z - y) ds
                k_grad = -1.0 / (2.0 * math.pi * disp)
                grad_cplx[mask] += k_grad @ weights_v

    # Group panels by quadrature order so well-separated panels are evaluated
    # in vectorized batches rather than one Python call per fine panel.
    order_groups: dict[int, list[tuple[_BoundaryPanel, np.ndarray]]] = {}
    for panel, vals in panels:
        order_groups.setdefault(len(vals), []).append((panel, vals))

    chunk_size = 128
    for n_p, grp in order_groups.items():
        gx, gw, _ = _gauss_legendre_rule(n_p)
        ne = max(n_p, 20)
        xe, we, _ = _gauss_legendre_rule(ne)
        n_grp = len(grp)
        for start in range(0, n_grp, chunk_size):
            chunk = grp[start : start + chunk_size]
            c_len = len(chunk)
            c_panels = [p for p, _ in chunk]
            c_lens = np.array([p.length for p in c_panels], dtype=float)
            c_vals = np.concatenate([v for _, v in chunk])

            y_chunk, w_chunk = _panel_points(domain, c_panels, n_p)
            all_mask = np.ones(n_tgt, dtype=bool)
            disp_q = _disp_mask(all_mask, y_chunk).reshape(n_tgt, c_len, n_p)
            d_min = np.min(np.abs(disp_q), axis=2)

            # Also check panel endpoints [-1, 1] to match probe_xi = [-1, gx, 1]
            ep_cor = np.repeat([p.corner for p in c_panels], 2)
            ep_br = np.repeat([p.branch for p in c_panels], 2)
            ep_r = np.empty(2 * c_len, dtype=float)
            ep_r[0::2] = [p.r_lo for p in c_panels]
            ep_r[1::2] = [p.r_hi for p in c_panels]
            y_ep = BoundaryPoints2D(domain, ep_cor, ep_br, ep_r)
            d_ep = np.min(
                np.abs(_disp_mask(all_mask, y_ep).reshape(n_tgt, c_len, 2)),
                axis=2,
            )
            d_min = np.minimum(d_min, d_ep)
            far_mat = d_min >= c_lens[None, :]

            all_far_cols = np.all(far_mat, axis=0)
            if np.any(all_far_cols):
                far_col_idx = np.nonzero(all_far_cols)[0]
                node_idx = (
                    far_col_idx[:, None] * n_p + np.arange(n_p)[None, :]
                ).ravel()
                w_vec = c_vals[node_idx] * w_chunk[node_idx]
                disp_f = disp_q[:, far_col_idx, :].reshape(
                    n_tgt, len(far_col_idx) * n_p
                )
                if kind == "dirichlet":
                    r2_f = np.real(disp_f * np.conj(disp_f))
                    ny_f = y_chunk.normal[node_idx][None, :]
                    pot += (
                        np.real(disp_f * np.conj(ny_f)) / (2.0 * math.pi * r2_f)
                    ) @ w_vec
                    if grad_cplx is not None:
                        ty_f = y_chunk.tangent[node_idx][None, :]
                        grad_cplx += (
                            -ty_f / (2j * math.pi * disp_f * disp_f)
                        ) @ w_vec
                else:
                    pot += (-np.log(np.abs(disp_f)) / (2.0 * math.pi)) @ w_vec
                    if grad_cplx is not None:
                        grad_cplx += (-1.0 / (2.0 * math.pi * disp_f)) @ w_vec

            mixed_cols = np.nonzero(~all_far_cols)[0]
            for col in mixed_cols:
                panel, vals = chunk[int(col)]
                far = far_mat[:, int(col)]
                if np.any(far):
                    y_far = BoundaryPoints2D(
                        domain, panel.corner, panel.branch, panel.map_r(gx)
                    )
                    _eval_kern(far, y_far, vals * gw * (0.5 * panel.length))

                near_idx = np.nonzero(~far)[0]
                stack: list[tuple[float, float, np.ndarray]] = [
                    (-1.0, 1.0, near_idx)
                ]
                while stack:
                    a_xi, b_xi, idx_sub = stack.pop()
                    seg_len = 0.5 * (b_xi - a_xi) * panel.length
                    xi_chk = np.linspace(a_xi, b_xi, 9)
                    y_chk = BoundaryPoints2D(
                        domain, panel.corner, panel.branch, panel.map_r(xi_chk)
                    )
                    sub_mask = np.zeros(n_tgt, dtype=bool)
                    sub_mask[idx_sub] = True
                    dd = np.min(np.abs(_disp_mask(sub_mask, y_chk)), axis=1)
                    if seg_len > 1e-14 * panel.length:
                        ok = dd >= 0.999 * seg_len
                    else:
                        ok = np.ones(len(idx_sub), dtype=bool)
                    if np.any(ok):
                        xi_eval = 0.5 * (a_xi + b_xi) + 0.5 * (b_xi - a_xi) * xe
                        y_eval = BoundaryPoints2D(
                            domain,
                            panel.corner,
                            panel.branch,
                            panel.map_r(xi_eval),
                        )
                        v_eval = _legendre_interp_matrix(n_p, xi_eval) @ vals
                        ok_mask = np.zeros(n_tgt, dtype=bool)
                        ok_mask[idx_sub[ok]] = True
                        _eval_kern(
                            ok_mask, y_eval, v_eval * we * (0.5 * seg_len)
                        )
                    if np.any(~ok):
                        mid_xi = 0.5 * (a_xi + b_xi)
                        rem = idx_sub[~ok]
                        stack.append((a_xi, mid_xi, rem))
                        stack.append((mid_xi, b_xi, rem))

    if grad_cplx is None:
        return pot, None
    # u = Re(f), f'(z) = u_x - i u_y => grad u = (Re f', -Im f')
    grad_xy = np.column_stack([np.real(grad_cplx), -np.imag(grad_cplx)])
    return pot, grad_xy


def _dirichlet_kernel_diff_from_corner(
    domain: PolygonDomain2D,
    corner_idx: int,
    tgt_branch: int,
    tgt_r: np.ndarray,
    src_panel: _BoundaryPanel,
    src_order: int,
) -> np.ndarray:
    """Evaluate ``K~(x, y) - K~(V_j, y)`` for Dirichlet without cancellation.

    Uses the exact complex identity
    :math:`\\operatorname{Im}[(z - z_0) / ((w - z)(w - z_0))]` on straight
    source panels so no digits are lost as ``tgt_r -> 0``.
    """
    src_side = (
        src_panel.corner
        if src_panel.branch == 0
        else (src_panel.corner - 1) % domain.num_vertices
    )
    tgt_side = (
        corner_idx
        if tgt_branch == 0
        else (corner_idx - 1) % domain.num_vertices
    )
    if src_side == tgt_side:
        return np.zeros((len(tgt_r), src_order), dtype=float)

    gx, gw, _ = _gauss_legendre_rule(src_order)
    y_pts = BoundaryPoints2D(
        domain,
        src_panel.corner,
        src_panel.branch,
        src_panel.map_r(gx),
    )
    w_src = 0.5 * src_panel.length * gw
    x_pts = BoundaryPoints2D(domain, corner_idx, tgt_branch, tgt_r)

    # Exact displacements: d = x - y, d0 = V_j - y, dz = x - V_j = x_pts.offset
    v_j = domain.vertices[corner_idx]
    d0 = (
        -y_pts.offset[None, :]
        if src_panel.corner == corner_idx
        else (v_j - y_pts.z)[None, :]
    )
    dz = x_pts.offset[:, None]
    d = d0 + dz
    # K~ = -2K = -(1/pi) Re((x - y) conj(nu_y)) / |x - y|^2
    # Since tau_y = i * nu_y, nu_y = -i * tau_y,
    # -(1/pi) Re(d * conj(nu_y)) / |d|^2 = -(1/pi) Re(conj(nu_y) / conj(d))
    # = -(1/pi) Re(nu_y / d) = -(1/pi) Re(-i tau_y / d) = -(1/pi) Im(tau_y / d).
    # Difference: -(1/pi) Im(tau_y * (1/d - 1/d0))
    #           = +(1/pi) Im(tau_y * dz / (d * d0)).
    diff_k = (
        np.imag(y_pts.tangent[None, :] * dz / (d * d0)) / math.pi
    )
    return diff_k * w_src[None, :]


class CornerBVPSolution:
    """Solved 2D boundary integral density supporting field and gradient queries.

    Parameters:
        domain: Underlying :class:`PolygonDomain2D`.
        kind: ``"dirichlet"`` or ``"neumann"``.
        panels: List of ``(_BoundaryPanel, density_values)`` pairs covering
            the entire boundary.
        corner_radii: Corner zone lengths ``H_c`` for each corner.
        options: :class:`CornerOptions` used for the solve.
        boundary_data: Original boundary data callable ``data(BoundaryPoints2D)``.
        corner_blocks: Optional list of :class:`CornerBlock` per corner (when
            solved via compressed coarse RCIP or hybrid mode).
        coarse_star_rhs: Optional list of coarse star RHS arrays per corner.
    """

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
        """Evaluate the interior harmonic potential ``u(z)`` at targets."""
        pot, _ = _evaluate_panel_potential_and_grad(
            self.domain,
            self.panels,
            self.kind,
            targets_z,
            corner_indices=corner_indices,
            corner_offsets=corner_offsets,
            compute_gradient=False,
        )
        return pot

    def split_corner_density(
        self,
        corner_idx: int,
        *,
        exact_data_diff: Callable[[int, np.ndarray], np.ndarray] | None = None,
        drop_constant_in_split: bool = True,
        project_rings: bool | None = None,
    ) -> tuple[float, list[tuple[_BoundaryPanel, np.ndarray]], float]:
        """Compute corner-value-split density ``rho = b_j + rho_1`` at corner ``j``.

        Subtracts the corner density constant ``b_j`` from all exterior panels
        and re-solves the local corner block for the tip-vanishing residual
        ``rho_1`` from cancellation-free boundary differences ``g(r) - g(0)``
        and closed-form kernel differences ``K~(x, y) - K~(V_j, y)``.

        Parameters:
            corner_idx: Index ``j`` of the corner to split.
            exact_data_diff: Optional callable ``(branch, r) -> g(r) - g(0)``.
                When ``None``, constructs a :class:`ShiftedChebyshevSideFit`
                on each incident side of corner ``j``.
            drop_constant_in_split: If ``True`` (default), solves the local
                power-band block for ``rho_1`` with the constant mode dropped
                so ``rho_1(0) = 0`` holds structurally. If ``False``, keeps the
                constant mode and reports the residual corner jump.
            project_rings: Override for ring projection when unwinding outer
                dyadic shells (defaults to ``self.options.project_rings``).

        Returns:
            Tuple ``(corner_const_b, shifted_panels, tip_residual)`` where
            ``u(z) = D[shifted_panels](z) - corner_const_b`` and
            ``grad u(z) = grad D[shifted_panels](z)``.
        """
        if self.kind != "dirichlet":
            return 0.0, list(self.panels), 0.0

        dom = self.domain
        h_j = float(self.corner_radii[corner_idx])
        own_panels: list[tuple[_BoundaryPanel, np.ndarray]] = []
        far_panels: list[tuple[_BoundaryPanel, np.ndarray]] = []
        for panel, vals in self.panels:
            if panel.corner == corner_idx and panel.r_hi <= h_j * (1.0 + 1e-9):
                own_panels.append((panel, vals))
            else:
                far_panels.append((panel, vals))

        # Pre-batch far panels by quadrature order for fast vectorized sums
        far_groups: list[tuple[BoundaryPoints2D, np.ndarray, np.ndarray]] = []
        far_by_order: dict[int, list[tuple[_BoundaryPanel, np.ndarray]]] = {}
        for panel, vals in far_panels:
            far_by_order.setdefault(len(vals), []).append((panel, vals))
        for n_p, grp in far_by_order.items():
            y_grp, w_grp = _panel_points(dom, [p for p, _ in grp], n_p)
            v_grp = np.concatenate([v for _, v in grp])
            far_groups.append((y_grp, w_grp, v_grp))

        # Step 1: determine corner density constant b_j from corner row
        # (I + K~) rho = -2 g => b_j = (2 g(V_j) + c0) / (-2 + c1)
        c0 = np.zeros(2, dtype=float)
        c1 = np.zeros(2, dtype=float)
        zero_r = np.array([0.0], dtype=float)
        for y_grp, w_grp, v_grp in far_groups:
            for br in (0, 1):
                tgt_side = (
                    corner_idx
                    if br == 0
                    else (corner_idx - 1) % dom.num_vertices
                )
                valid = (y_grp.side != tgt_side) & (y_grp.corner != corner_idx)
                if not np.any(valid):
                    continue
                x_tip = BoundaryPoints2D(dom, corner_idx, br, zero_r)
                k_row = _bie_kernel_matrix(x_tip, y_grp, "dirichlet")[0] * w_grp
                k_row = np.where(valid, k_row, 0.0)
                c0[br] += float(k_row @ v_grp)
                c1[br] += float(np.sum(k_row))

        x_v = BoundaryPoints2D(dom, corner_idx, 0, zero_r)
        g_corner = float(self.boundary_data(x_v)[0])
        b_const = float(np.mean((2.0 * g_corner + c0) / (-2.0 + c1)))

        # Step 2: build cancellation-free side polynomial fits if needed
        side_fits: dict[int, ShiftedChebyshevSideFit] = {}
        if exact_data_diff is None:
            r_u, _ = _gauss_unit_interval(60)
            for br in (0, 1):
                pts_fit = BoundaryPoints2D(dom, corner_idx, br, h_j * r_u)
                side_fits[br] = ShiftedChebyshevSideFit(
                    r_u, self.boundary_data(pts_fit)
                )

        def _g_diff(br: int, r_vals: np.ndarray) -> np.ndarray:
            if exact_data_diff is not None:
                return np.asarray(exact_data_diff(br, r_vals), dtype=float)
            return side_fits[br].difference_from_tip(r_vals / h_j)

        v_j = dom.vertices[corner_idx]

        def _far_diff_rhs(br: int, r_vals: np.ndarray) -> np.ndarray:
            rhs_vec = -2.0 * _g_diff(br, r_vals)
            tgt_side = (
                corner_idx if br == 0 else (corner_idx - 1) % dom.num_vertices
            )
            x_pts = BoundaryPoints2D(dom, corner_idx, br, r_vals)
            dz = x_pts.offset[:, None]
            for y_grp, w_grp, v_grp in far_groups:
                diff_side = y_grp.side != tgt_side
                if not np.any(diff_side):
                    continue
                d0 = np.where(
                    y_grp.corner == corner_idx,
                    -y_grp.offset,
                    v_j - y_grp.z,
                )[None, :]
                d = d0 + dz
                safe_d = np.where(diff_side[None, :], d, 1.0)
                safe_d0 = np.where(diff_side[None, :], d0, 1.0)
                diff_k = (
                    np.imag(
                        y_grp.tangent[None, :] * dz / (safe_d * safe_d0)
                    )
                    / math.pi
                )
                diff_k = np.where(diff_side[None, :], diff_k, 0.0)
                rhs_vec -= diff_k @ (w_grp * (v_grp - b_const))
            return rhs_vec

        # Step 3: re-solve local corner block for rho_1
        om_j = float(dom.opening_angles[corner_idx])
        proj_flag = (
            self.options.project_rings
            if project_rings is None
            else bool(project_rings)
        )
        shifted_far = [(p, v - b_const) for p, v in far_panels]
        local_panels: list[tuple[_BoundaryPanel, np.ndarray]] = []
        tip_res = 0.0

        if (
            self.options.basis == "power_band"
            and self.options.outer_shells == 0
        ):
            # Direct power-band local solve (optionally dropping the constant)
            local_opts = CornerOptions(
                basis="power_band",
                band=self.options.band,
                power_tol=self.options.power_tol,
                kind="dirichlet",
                n_coarse=self.options.n_coarse,
                outer_shells=0,
                include_constant=not drop_constant_in_split,
            )
            blk = build_power_band_corner_operator(om_j, local_opts)
            assert blk.power_basis is not None
            assert blk.inner_lu is not None
            pb = blk.power_basis
            r_nodes = h_j * pb.nodes
            rhs_s1 = _far_diff_rhs(1, r_nodes)
            rhs_s0 = _far_diff_rhs(0, r_nodes)
            y_band = lu_solve(blk.inner_lu, np.concatenate([rhs_s1, rhs_s0]))
            n_b = pb.num_nodes
            rho_s1 = pb.fine_interp @ y_band[:n_b]
            rho_s0 = pb.fine_interp @ y_band[n_b:]
            tip_res = float(max(abs(rho_s1[0]), abs(rho_s0[0])))
            nf = pb.n_fine_per_panel
            edges = pb.fine_edges
            for q in range(len(edges) - 1):
                sl = slice(q * nf, (q + 1) * nf)
                a_e = float(h_j * edges[q])
                b_e = float(h_j * edges[q + 1])
                local_panels.append(
                    (_BoundaryPanel(corner_idx, 1, a_e, b_e), rho_s1[sl][::-1])
                )
                local_panels.append(
                    (_BoundaryPanel(corner_idx, 0, a_e, b_e), rho_s0[sl])
                )
        else:
            # Hybrid (outer_shells > 0) or dyadic RCIP coarse-star local solve
            nc = self.options.n_coarse
            hc = 0.5 * h_j
            star_panels = [
                _BoundaryPanel(corner_idx, 1, hc, 2.0 * hc),
                _BoundaryPanel(corner_idx, 1, 0.0, hc),
                _BoundaryPanel(corner_idx, 0, 0.0, hc),
                _BoundaryPanel(corner_idx, 0, hc, 2.0 * hc),
            ]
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
                )
                blk = build_power_band_corner_operator(om_j, local_opts)
            else:
                blk = build_dyadic_rcip_corner_operator(
                    om_j, kind="dirichlet", n_coarse=nc
                )
            expanded = blk.expand(
                rhs_star,
                corner_radius=h_j,
                project_rings=proj_flag,
            )
            for br, r_lo, r_hi, vals in expanded:
                local_panels.append(
                    (_BoundaryPanel(corner_idx, br, r_lo, r_hi), vals)
                )
            tip_vals = [
                abs(vals[0] if p.branch == 0 else vals[-1])
                for p, vals in local_panels
                if p.r_lo == 0.0
            ]
            tip_res = float(max(tip_vals)) if tip_vals else 0.0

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
        """Evaluate ``u(z)`` and ``grad u(z)`` with optional corner value split.

        Parameters:
            targets_z: 1D complex array of interior target points.
            corner_indices: Optional integer corner index per target (``-1``
                for interior points away from corners).
            corner_offsets: Optional complex offset ``z - V_j`` per target.
            split_corner: Corner index ``j`` at which to apply the corner value
                split ``rho = b_j + rho_1`` (for Dirichlet problems), or
                ``None`` for plain evaluation.
            exact_data_diff: Optional cancellation-free ``g(r) - g(0)``
                callable for ``split_corner``.
            drop_constant_in_split: Whether to drop the constant mode from the
                local power-band basis when solving for ``rho_1``.
            project_rings: Override ring projection during dyadic unwinding.

        Returns:
            Tuple ``(u, grad_xy)`` where ``u`` has shape ``(M,)`` and
            ``grad_xy`` has shape ``(M, 2)`` containing ``(du/dx, du/dy)``.
        """
        if split_corner is not None and self.kind == "dirichlet":
            b_const, use_panels, _ = self.split_corner_density(
                split_corner,
                exact_data_diff=exact_data_diff,
                drop_constant_in_split=drop_constant_in_split,
                project_rings=project_rings,
            )
            pot, grad_xy = _evaluate_panel_potential_and_grad(
                self.domain,
                use_panels,
                self.kind,
                targets_z,
                corner_indices=corner_indices,
                corner_offsets=corner_offsets,
                compute_gradient=True,
            )
            assert grad_xy is not None
            return pot - b_const, grad_xy

        pot, grad_xy = _evaluate_panel_potential_and_grad(
            self.domain,
            self.panels,
            self.kind,
            targets_z,
            corner_indices=corner_indices,
            corner_offsets=corner_offsets,
            compute_gradient=True,
        )
        assert grad_xy is not None
        return pot, grad_xy
