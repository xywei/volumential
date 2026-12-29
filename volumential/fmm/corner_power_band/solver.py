# SPDX-License-Identifier: MIT
"""Dirichlet and Neumann 2D polygon Laplace solvers using power-band RCIP."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from volumential.fmm.corner_power_band.basis import build_power_band_basis
from volumential.fmm.corner_power_band.eval import (
    CornerBVPSolution,
    _mgs_gmres,
)
from volumential.fmm.corner_power_band.geometry import (
    BoundaryPoints2D,
    PolygonDomain2D,
    _bie_kernel_matrix,
    _BoundaryPanel,
    _coarse_polygon_mesh,
    _panel_points,
)
from volumential.fmm.corner_power_band.operator import (
    CornerBlock,
    CornerOptions,
    _DyadicShellLevel,
    _rcip_prolong_restrict_1d,
    _rcip_step_ccw,
    build_dyadic_rcip_corner_operator,
    build_power_band_corner_operator,
)


def _build_curved_corner_operator_hybrid(
    domain: PolygonDomain2D,
    corner_idx: int,
    h_corner: float,
    options: CornerOptions,
) -> CornerBlock:
    """Build hybrid power-band + curved outer dyadic RCIP shells for a corner.

    Places the straight-wedge power-band operator :math:`R_0` on the innermost
    zone :math:`[0, 2 h 2^{-m}]` and advances ``m = options.outer_shells``
    true curved dyadic shells up to :math:`[0, 2 h]`.
    """
    nc = options.n_coarse
    om = float(domain.opening_angles[corner_idx])
    base_opts = CornerOptions(
        basis="power_band",
        band=options.band,
        power_tol=options.power_tol,
        kind=options.kind,
        n_coarse=nc,
        outer_shells=0,
        include_constant=options.include_constant,
    )
    base_blk = build_power_band_corner_operator(om, base_opts)
    r_cur = base_blk.compressed_inverse
    m_shells = options.outer_shells
    if m_shells == 0:
        return base_blk

    interp_1d, restrict_1d = _rcip_prolong_restrict_1d(nc)
    levels_list: list[_DyadicShellLevel] = []
    for step_idx in range(1, m_shells + 1):
        scale = h_corner * (2.0 ** (step_idx - m_shells))
        six_panels = [
            _BoundaryPanel(corner_idx, 1, scale, 2.0 * scale),
            _BoundaryPanel(corner_idx, 1, 0.5 * scale, scale),
            _BoundaryPanel(corner_idx, 1, 0.0, 0.5 * scale),
            _BoundaryPanel(corner_idx, 0, 0.0, 0.5 * scale),
            _BoundaryPanel(corner_idx, 0, 0.5 * scale, scale),
            _BoundaryPanel(corner_idx, 0, scale, 2.0 * scale),
        ]
        pts_all, w_all = _panel_points(domain, six_panels, nc)
        k_full = (
            _bie_kernel_matrix(pts_all, pts_all, options.kind.lower())
            * w_all[None, :]
        )
        inner = np.r_[nc : 5 * nc]
        outer = np.r_[0:nc, 5 * nc : 6 * nc]
        u_mat = k_full[np.ix_(inner, outer)]
        v_mat = k_full[np.ix_(outer, inner)]
        d_oo = np.eye(2 * nc, dtype=float) + k_full[np.ix_(outer, outer)]
        r_next, x_mat = _rcip_step_ccw(
            r_cur, u_mat, v_mat, d_oo, interp_1d, restrict_1d
        )
        levels_list.append(
            _DyadicShellLevel(
                u_mat=u_mat,
                v_mat=v_mat,
                x_mat=x_mat,
                r_prev=r_cur,
                scale_factor=2.0 ** (step_idx - m_shells),
            )
        )
        r_cur = r_next

    return CornerBlock(
        opening_angle=om,
        kind=options.kind.lower(),
        basis_type="hybrid_power_band_rcip",
        n_coarse=nc,
        panel_ordering="ccw",
        aspect_ratio=1.0,
        prolongation=base_blk.prolongation,
        compressed_inverse=r_cur,
        inner_matrix=base_blk.inner_matrix,
        inner_lu=base_blk.inner_lu,
        power_basis=base_blk.power_basis,
        outer_shells=m_shells,
        coupled_star_lu=base_blk.coupled_star_lu,
        rcip_levels=tuple(levels_list),
    )


def solve_polygon_laplace_power_band(
    domain: PolygonDomain2D,
    boundary_data: Callable[[BoundaryPoints2D], np.ndarray],
    *,
    options: CornerOptions | None = None,
    panels_per_shortest_side: int = 4,
    use_compressed_coarse: bool = False,
    gmres_tol: float = 1e-15,
    deep_rcip_levels: int = 45,
) -> tuple[CornerBVPSolution, dict[str, Any]]:
    """Solve an interior 2D Laplace BVP using power-band or dyadic RCIP.

    Supports three unified modes controlled by ``options`` and
    ``use_compressed_coarse``:

    1. **Direct power-band BIE** (``basis="power_band"``, ``outer_shells=0``,
       ``use_compressed_coarse=False``): assembles the direct coupled system in
       the power-band collocation unknowns on every corner side plus middle
       Gauss-Legendre panels (with exact far-action matrix ``F``).
    2. **Compressed-coarse power-band / hybrid recursion**
       (``basis="power_band"`` with ``use_compressed_coarse=True`` or
       ``outer_shells > 0``): plugs each corner's compressed operator
       :math:`R` into the coarse RCIP system :math:`(I + K_{\\text{outer}} R) y = b`
       and unwinds ``outer_shells`` dyadic shells into the terminal power-band
       block.
    3. **Reference dyadic RCIP** (``basis="dyadic_rcip"``): solves the exact
       same coarse system using Helsing's dyadic fixed-point RCIP operator
       :math:`R^*`.

    Parameters:
        domain: 2D polygon or circular-arc domain.
        boundary_data: Callable mapping :class:`BoundaryPoints2D` to Dirichlet
            boundary values ``g`` or outward Neumann fluxes ``h``.
        options: :class:`CornerOptions` configuration.
        panels_per_shortest_side: Coarse panel subdivision factor ``p``
            (default ``4``, so corner zone is ``H = 2 * shortest_side / p``).
        use_compressed_coarse: If ``True``, solve via the coarse compressed
            ``R`` formulation even when ``outer_shells == 0``.
        gmres_tol: Relative residual tolerance for GMRES (falls back to LU if
            GMRES residual exceeds ``3e-14``).
        deep_rcip_levels: Number of downward shells unwound for pure
            fixed-point ``dyadic_rcip``.

    Returns:
        Tuple ``(solution, info)`` where ``info`` contains unknown count,
        GMRES iteration count, residual, solver mode, and basis diagnostics.
    """
    opts = CornerOptions() if options is None else options
    kind = opts.kind.lower()
    if kind not in ("dirichlet", "neumann"):
        raise ValueError(f"Unsupported kind {opts.kind!r}")
    nc = opts.n_coarse
    coarse_panels, star_starts, h_corner = _coarse_polygon_mesh(
        domain, panels_per_shortest_side
    )
    corner_radii = 2.0 * h_corner

    if (
        opts.basis == "power_band"
        and opts.outer_shells == 0
        and not use_compressed_coarse
    ):
        return _solve_direct_power_band(
            domain,
            boundary_data,
            opts,
            coarse_panels,
            star_starts,
            h_corner,
            corner_radii,
            gmres_tol=gmres_tol,
        )

    # Compressed-coarse RCIP formulation (power-band Use 1/Use 2 or dyadic RCIP)
    blocks: list[CornerBlock] = []
    memo: dict[tuple[Any, ...], CornerBlock] = {}
    for c in range(domain.num_vertices):
        om_key = round(float(domain.opening_angles[c]), 11)
        is_flat_c = (
            domain.curvatures[c] == 0.0
            and domain.curvatures[(c - 1) % domain.num_vertices] == 0.0
        )
        if opts.basis == "power_band":
            if is_flat_c:
                key: tuple[Any, ...] = ("pb", om_key, opts.outer_shells)
                if key not in memo:
                    memo[key] = build_power_band_corner_operator(
                        float(domain.opening_angles[c]), opts
                    )
                blocks.append(memo[key])
            else:
                blocks.append(
                    _build_curved_corner_operator_hybrid(
                        domain, c, float(h_corner[c]), opts
                    )
                )
        elif opts.basis == "dyadic_rcip":
            if is_flat_c:
                key = ("rcip", om_key)
                if key not in memo:
                    memo[key] = build_dyadic_rcip_corner_operator(
                        float(domain.opening_angles[c]),
                        kind=kind,
                        n_coarse=nc,
                    )
                blocks.append(memo[key])
            else:
                # Curved dyadic RCIP: start from flat fixed-point R*, run
                # outer curved shells.
                m_curved = max(opts.outer_shells, 24)
                base_r = build_dyadic_rcip_corner_operator(
                    float(domain.opening_angles[c]), kind=kind, n_coarse=nc
                ).compressed_inverse
                interp_1d, restrict_1d = _rcip_prolong_restrict_1d(nc)
                lvls: list[_DyadicShellLevel] = []
                r_cur = base_r
                hc = float(h_corner[c])
                for step_idx in range(1, m_curved + 1):
                    sc = hc * (2.0 ** (step_idx - m_curved))
                    six = [
                        _BoundaryPanel(c, 1, sc, 2.0 * sc),
                        _BoundaryPanel(c, 1, 0.5 * sc, sc),
                        _BoundaryPanel(c, 1, 0.0, 0.5 * sc),
                        _BoundaryPanel(c, 0, 0.0, 0.5 * sc),
                        _BoundaryPanel(c, 0, 0.5 * sc, sc),
                        _BoundaryPanel(c, 0, sc, 2.0 * sc),
                    ]
                    pts_s, w_s = _panel_points(domain, six, nc)
                    kf = _bie_kernel_matrix(pts_s, pts_s, kind) * w_s[None, :]
                    inn = np.r_[nc : 5 * nc]
                    out = np.r_[0:nc, 5 * nc : 6 * nc]
                    u_m = kf[np.ix_(inn, out)]
                    v_m = kf[np.ix_(out, inn)]
                    d_o = np.eye(2 * nc) + kf[np.ix_(out, out)]
                    r_next, x_m = _rcip_step_ccw(
                        r_cur, u_m, v_m, d_o, interp_1d, restrict_1d
                    )
                    lvls.append(
                        _DyadicShellLevel(
                            u_m,
                            v_m,
                            x_m,
                            r_cur,
                            2.0 ** (step_idx - m_curved),
                        )
                    )
                    r_cur = r_next
                blocks.append(
                    CornerBlock(
                        opening_angle=float(domain.opening_angles[c]),
                        kind=kind,
                        basis_type="dyadic_rcip",
                        n_coarse=nc,
                        panel_ordering="ccw",
                        aspect_ratio=1.0,
                        prolongation=None,
                        compressed_inverse=r_cur,
                        inner_matrix=None,
                        inner_lu=None,
                        power_basis=None,
                        outer_shells=m_curved,
                        rcip_levels=tuple(lvls),
                    )
                )
        else:
            raise ValueError(f"Unknown basis {opts.basis!r}")

    star_owner: dict[int, int] = {
        idx: c
        for c, start in enumerate(star_starts)
        for idx in range(start, start + 4)
    }
    pts_all, w_all = _panel_points(domain, coarse_panels, nc)
    k_outer = _bie_kernel_matrix(pts_all, pts_all, kind) * w_all[None, :]
    for _c, start in enumerate(star_starts):
        sl_c = slice(start * nc, (start + 4) * nc)
        k_outer[sl_c, sl_c] = 0.0
    if kind == "neumann":
        k_outer = k_outer + w_all[None, :]

    n_tot = len(coarse_panels) * nc
    rhs = 2.0 * boundary_data(pts_all) * (-1.0 if kind == "dirichlet" else 1.0)
    star_slices = [slice(s * nc, (s + 4) * nc) for s in star_starts]

    def _apply_r(vec: np.ndarray) -> np.ndarray:
        out = vec.copy()
        for sl_c, blk in zip(star_slices, blocks, strict=True):
            out[sl_c] = blk.compressed_inverse @ vec[sl_c]
        return out

    y_sol, n_its, res = _mgs_gmres(
        lambda v: v + k_outer @ _apply_r(v), rhs, tol=gmres_tol
    )
    how = "gmres"
    if res > 3e-14:
        r_mat = np.eye(n_tot, dtype=float)
        for sl_c, blk in zip(star_slices, blocks, strict=True):
            r_mat[sl_c, sl_c] = blk.compressed_inverse
        y_sol = np.linalg.solve(np.eye(n_tot) + k_outer @ r_mat, rhs)
        how = "lu"
        res = float(
            np.linalg.norm(y_sol + k_outer @ _apply_r(y_sol) - rhs)
            / max(np.linalg.norm(rhs), 1e-300)
        )

    sol_panels: list[tuple[_BoundaryPanel, np.ndarray]] = []
    star_rhs_list: list[np.ndarray] = []
    for c, (sl_c, blk) in enumerate(zip(star_slices, blocks, strict=True)):
        y_c = y_sol[sl_c].copy()
        star_rhs_list.append(y_c)
        expanded = blk.expand(
            y_c,
            corner_radius=float(corner_radii[c]),
            project_rings=False,
            deep_levels=deep_rcip_levels,
        )
        for br, r_lo, r_hi, vals in expanded:
            sol_panels.append((_BoundaryPanel(c, br, r_lo, r_hi), vals))
    for p_idx, panel in enumerate(coarse_panels):
        if p_idx not in star_owner:
            sol_panels.append(
                (panel, y_sol[p_idx * nc : (p_idx + 1) * nc].copy())
            )

    sol = CornerBVPSolution(
        domain=domain,
        kind=kind,
        panels=sol_panels,
        corner_radii=corner_radii,
        options=opts,
        boundary_data=boundary_data,
        corner_blocks=blocks,
        coarse_star_rhs=star_rhs_list,
    )
    info = {
        "basis": opts.basis,
        "mode": (
            "hybrid_power_band_rcip"
            if (opts.basis == "power_band" and opts.outer_shells > 0)
            else (
                "compressed_power_band"
                if opts.basis == "power_band"
                else "dyadic_rcip"
            )
        ),
        "unknowns": n_tot,
        "gmres_iters": n_its if how == "gmres" else 0,
        "solver": how,
        "residual": res,
        "outer_shells": opts.outer_shells,
    }
    return sol, info


def _solve_direct_power_band(
    domain: PolygonDomain2D,
    boundary_data: Callable[[BoundaryPoints2D], np.ndarray],
    opts: CornerOptions,
    coarse_panels: list[_BoundaryPanel],
    star_starts: list[int],
    h_corner: np.ndarray,
    corner_radii: np.ndarray,
    *,
    gmres_tol: float = 1e-15,
) -> tuple[CornerBVPSolution, dict[str, Any]]:
    """Assemble and solve the direct power-band boundary integral system."""
    kind = opts.kind.lower()
    nc = opts.n_coarse
    pb = build_power_band_basis(
        band=opts.band,
        tol=opts.power_tol,
        kind=kind,
        n_coarse=nc,
        include_constant=opts.include_constant,
    )
    n_p = pb.num_nodes
    star_set = {
        idx for s in star_starts for idx in range(s, s + 4)
    }
    mid_panels = [
        p for idx, p in enumerate(coarse_panels) if idx not in star_set
    ]
    n_mid = len(mid_panels) * nc
    n_branches = 2 * domain.num_vertices
    n_tot = n_branches * n_p + n_mid

    branch_pts = [
        BoundaryPoints2D(domain, c, br, float(corner_radii[c]) * pb.nodes)
        for c in range(domain.num_vertices)
        for br in (0, 1)
    ]
    sl_br = [slice(i * n_p, (i + 1) * n_p) for i in range(n_branches)]
    sl_mid = slice(n_branches * n_p, n_tot)
    scale_x = pb.nodes ** pb.weight_exponent

    sys_mat = np.zeros((n_tot, n_tot), dtype=float)
    rhs = np.zeros(n_tot, dtype=float)
    ones_vec = np.zeros(n_tot, dtype=float)

    if n_mid > 0:
        x_mid, w_mid = _panel_points(domain, mid_panels, nc)
        sw_mid = np.sqrt(w_mid)
        k_mm = _bie_kernel_matrix(x_mid, x_mid, kind) * w_mid[None, :]
        sys_mat[sl_mid, sl_mid] = sw_mid[:, None] * k_mm / sw_mid[None, :]
        rhs[sl_mid] = (
            2.0
            * boundary_data(x_mid)
            * (-1.0 if kind == "dirichlet" else 1.0)
            * sw_mid
        )
        ones_vec[sl_mid] = sw_mid
    else:
        x_mid = None
        sw_mid = np.empty(0, dtype=float)

    memo_self: dict[tuple[Any, ...], np.ndarray] = {}
    nf = pb.n_fine_per_panel
    edges = pb.fine_edges
    for i in range(n_branches):
        c_i, br_i = i // 2, i % 2
        h_i = float(corner_radii[c_i])
        rhs[sl_br[i]] = (
            2.0
            * boundary_data(branch_pts[i])
            * (-1.0 if kind == "dirichlet" else 1.0)
            * scale_x
        )
        yq_pts = BoundaryPoints2D(domain, c_i, br_i, h_i * pb.far_nodes)
        ones_vec[sl_br[i]] = h_i * np.sum(pb.far_matrix, axis=0)

        for j in range(n_branches):
            if j // 2 == c_i:
                side_i = int(branch_pts[i].side[0])
                is_curved = domain.curvatures[side_i] != 0.0
                if j == i and not is_curved:
                    continue
                if domain.is_straight:
                    m_key: tuple[Any, ...] = (
                        round(float(domain.opening_angles[c_i]), 11),
                    )
                else:
                    m_key = (c_i, br_i, j)
                if m_key not in memo_self:
                    fine_panels = [
                        _BoundaryPanel(
                            c_i,
                            br_i,
                            h_i * float(edges[q]),
                            h_i * float(edges[q + 1]),
                        )
                        for q in range(len(edges) - 1)
                    ]
                    y_f, w_f = _panel_points(domain, fine_panels, nf)
                    k_f = (
                        _bie_kernel_matrix(branch_pts[j], y_f, kind)
                        * w_f[None, :]
                    )
                    e_mat = (
                        pb.fine_interp
                        if br_i == 0
                        else pb.fine_interp.reshape(-1, nf, n_p)[
                            :, ::-1, :
                        ].reshape(-1, n_p)
                    )
                    memo_self[m_key] = scale_x[:, None] * (k_f @ e_mat)
                sys_mat[sl_br[j], sl_br[i]] = memo_self[m_key]
            else:
                k_far = (
                    _bie_kernel_matrix(branch_pts[j], yq_pts, kind) * h_i
                )
                sys_mat[sl_br[j], sl_br[i]] = (
                    scale_x[:, None] * (k_far @ pb.far_matrix)
                )

        if n_mid > 0:
            assert x_mid is not None
            k_mf = _bie_kernel_matrix(x_mid, yq_pts, kind) * h_i
            sys_mat[sl_mid, sl_br[i]] = (
                sw_mid[:, None] * (k_mf @ pb.far_matrix)
            )

    if n_mid > 0:
        assert x_mid is not None
        for j in range(n_branches):
            k_bm = _bie_kernel_matrix(branch_pts[j], x_mid, kind) * (
                sw_mid[None, :]
            )
            sys_mat[sl_br[j], sl_mid] = scale_x[:, None] * k_bm

    if kind == "neumann":
        row_scale = np.concatenate(
            [np.tile(scale_x, n_branches), sw_mid]
        )
        sys_mat += row_scale[:, None] * ones_vec[None, :]

    sys_mat[np.diag_indices(n_tot)] += 1.0
    y_sol, n_its, res = _mgs_gmres(
        lambda v: sys_mat @ v, rhs, tol=gmres_tol
    )
    how = "gmres"
    if res > 3e-14:
        y_sol = np.linalg.solve(sys_mat, rhs)
        how = "lu"
        res = float(
            np.linalg.norm(sys_mat @ y_sol - rhs)
            / max(np.linalg.norm(rhs), 1e-300)
        )

    sol_panels: list[tuple[_BoundaryPanel, np.ndarray]] = []
    for i in range(n_branches):
        c_i, br_i = i // 2, i % 2
        h_i = float(corner_radii[c_i])
        rho_fine = pb.fine_interp @ y_sol[sl_br[i]]
        for q in range(len(edges) - 1):
            sl = slice(q * nf, (q + 1) * nf)
            vals = rho_fine[sl] if br_i == 0 else rho_fine[sl][::-1]
            sol_panels.append(
                (
                    _BoundaryPanel(
                        c_i, br_i, h_i * float(edges[q]), h_i * float(edges[q + 1])
                    ),
                    vals,
                )
            )
    if n_mid > 0:
        y_mid = y_sol[sl_mid] / sw_mid
        for idx, panel in enumerate(mid_panels):
            sol_panels.append((panel, y_mid[idx * nc : (idx + 1) * nc]))

    sol = CornerBVPSolution(
        domain=domain,
        kind=kind,
        panels=sol_panels,
        corner_radii=corner_radii,
        options=opts,
        boundary_data=boundary_data,
    )
    info = {
        "basis": "power_band",
        "mode": "direct_power_band",
        "unknowns": n_tot,
        "nodes_per_side": n_p,
        "gmres_iters": n_its if how == "gmres" else 0,
        "solver": how,
        "residual": res,
        "lebesgue_norm": pb.lebesgue_norm,
        "outer_shells": 0,
    }
    return sol, info
