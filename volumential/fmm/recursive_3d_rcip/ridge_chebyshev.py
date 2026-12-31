# SPDX-License-Identifier: MIT
"""Chebyshev-compressed 3D curved-ridge RCIP operator and edge solver dispatch."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse.linalg import LinearOperator

from volumential.fmm.recursive_3d_rcip._lens_3d import (
    _solve_3d_lens_recursive_rcip,
)
from volumential.fmm.recursive_3d_rcip._ridge_direct import (
    _assemble_ridge_shell_block_fast,
    _eval_ridge_shells_close_batch,
    _solve_3d_ridge_recursive_rcip,
)
from volumential.fmm.recursive_3d_rcip.edge_geometry import (
    RecursiveRCIP3DEdgeResult,
    SphericalLens3D,
    VariableDihedralRidge3D,
    compute_ridge_equivalent_fine_matvecs,
    ridge_local_cross_section_params,
)
from volumential.fmm.recursive_3d_rcip.primitives import (
    _build_2side_step_ops,
    _run_gmres_rhs,
    free_space_green_3d,
    gl_panel,
)
from volumential.fmm.recursive_3d_rcip.wedge_table import (
    ChebyshevWedgeRCIPTable,
    build_chebyshev_wedge_rcip_table,
)


@dataclass(frozen=True)
class RidgeChebyshevRCIPOperator:
    """Pre-assembled hybrid Chebyshev-in-``theta`` 3D curved-ridge RCIP operator.

    Encapsulates the compressed coarse operator, block-diagonal deep RCIP
    preconditioner, and unwinding operators so multiple exterior sources or
    boundary data vectors can be solved without repeating setup.

    Parameters:
        surf: :class:`VariableDihedralRidge3D` surface geometry.
        pde: PDE name (``"laplace"``, ``"yukawa"``, or ``"helmholtz"``).
        param: PDE parameter.
        n_phi: Number of uniform periodic azimuthal stations.
        p_u: Across-edge Gauss-Legendre order per panel.
        n_sub: Total across-edge dyadic refinement depth.
        l_top: Number of outer true-3D graded levels kept explicitly in GMRES.
        u_edge: Outer boundary of the dyadically graded edge strip.
        caps_u: Outer smooth cap panel intervals.
        all_panels: Ordered list of coarse panels (2 deep + ``l_top`` + caps).
        k_circ: Coarse residual-corrected 3D operator of shape
            ``(n_coarse, n_coarse)``.
        r_phi: Block-diagonal deep RCIP matrices per station of shape
            ``(n_phi, 4*p_u, 4*p_u)``.
        r_stack_phi: Optional unwinding stack per station of shape
            ``(n_phi, n_deep, 4*p_u, 4*p_u)``.
        a_lap_phi: Optional unwinding coupling per station of shape
            ``(n_phi, 4*p_u, 2*p_u)``.
        m_theta: Chebyshev nodes in ``theta``.
        m_gamma: Chebyshev nodes in ``log(gamma)``.
        setup_time_s: Total wall-clock setup seconds.
        table_setup_time_s: Wall-clock seconds for the Chebyshev table build.
    """

    surf: VariableDihedralRidge3D
    pde: str
    param: float
    n_phi: int
    p_u: int
    n_sub: int
    l_top: int
    u_edge: float
    caps_u: tuple[tuple[float, float], ...]
    all_panels: tuple[tuple[float, float], ...]
    k_circ: np.ndarray
    r_phi: np.ndarray
    r_stack_phi: np.ndarray | None
    a_lap_phi: np.ndarray | None
    m_theta: int
    m_gamma: int
    setup_time_s: float
    table_setup_time_s: float

    def apply_r_deep(self, x_deep: np.ndarray) -> np.ndarray:
        """Apply block-diagonal deep RCIP ``R_deep`` to coarse deep DOFs.

        Parameters:
            x_deep: 1D vector of length ``4 * n_phi * p_u``.

        Returns:
            Transformed 1D vector of length ``4 * n_phi * p_u``.
        """
        n_phi = self.n_phi
        p_u = self.p_u
        st = (
            x_deep.reshape(2, 2, n_phi, p_u)
            .transpose(2, 0, 1, 3)
            .reshape(n_phi, 4 * p_u)
        )
        out_st = np.einsum("ikl,il->ik", self.r_phi, st)
        return out_st.reshape(n_phi, 2, 2, p_u).transpose(1, 2, 0, 3).reshape(-1)

    def solve_for_sources(
        self,
        x_sources: Sequence[np.ndarray],
        *,
        near_edge_distance: float = 1e-5,
        rtol: float = 1e-13,
        extra_targets: np.ndarray | None = None,
    ) -> list[RecursiveRCIP3DEdgeResult]:
        """Solve the Dirichlet BVP for multiple point sources sharing close eval.

        Reuses the assembled operator for all GMRES solves and evaluates the
        projected-Newton / ``sinh`` close-evaluation quadrature once across all
        sources simultaneously.

        Parameters:
            x_sources: Sequence of exterior 3D point-source coordinates.
            near_edge_distance: Inward distance from the ridge for the default
                near-edge target.
            rtol: GMRES relative tolerance.
            extra_targets: Optional ``(m, 3)`` array of additional interior
                targets.

        Returns:
            List of :class:`RecursiveRCIP3DEdgeResult`, one per source.
        """
        dtype = np.complex128 if self.pde == "helmholtz" else np.float64
        n_phi = self.n_phi
        p_u = self.p_u
        n_sh = 2 * n_phi * p_u
        n_coarse = len(self.all_panels) * n_sh
        phi_nodes = 2.0 * np.pi * np.arange(n_phi) / n_phi
        n_rhs = len(x_sources)
        if n_rhs == 0:
            return []

        panel_coords: list[np.ndarray] = []
        for ua, ub in self.all_panels:
            un, _ = gl_panel(p_u, ua, ub)
            pp, uu = np.meshgrid(phi_nodes, un, indexing="ij")
            p_pos, _, _ = self.surf.eval_surface(+1, pp, uu)
            p_neg, _, _ = self.surf.eval_surface(-1, pp, uu)
            panel_coords.append(
                np.vstack([p_pos.reshape(-1, 3), p_neg.reshape(-1, 3)])
            )
        all_coords = np.vstack(panel_coords)

        def _matvec(v: np.ndarray) -> np.ndarray:
            w = v.copy()
            w[: 2 * n_sh] = self.apply_r_deep(v[: 2 * n_sh])
            return v + self.k_circ @ w

        linop_cls: Any = LinearOperator
        linop = linop_cls((n_coarse, n_coarse), matvec=_matvec, dtype=dtype)

        sols = np.empty((n_rhs, n_coarse), dtype=dtype)
        iter_counts: list[int] = []
        solve_times: list[float] = []
        for ir, x_src in enumerate(x_sources):
            x_s = np.asarray(x_src, dtype=float)
            rhs = -2.0 * free_space_green_3d(all_coords, x_s, self.pde, self.param)
            t1 = time.perf_counter()
            sol, n_it = _run_gmres_rhs(
                linop, rhs, rtol, 100, "3D Chebyshev-hybrid ridge"
            )
            sols[ir] = sol
            iter_counts.append(n_it)
            solve_times.append(time.perf_counter() - t1)

        # Downward deep-shell unwinding for all RHS simultaneously
        fine_shells_batch: list[tuple[float, float, np.ndarray]] = []
        h_split = self.u_edge * (2.0 ** (-self.l_top))
        if self.r_stack_phi is not None and self.a_lap_phi is not None:
            p2, _ = _build_2side_step_ops(p_u)
            n_levels = self.r_stack_phi.shape[1] - 1
            tilde_st = (
                sols[:, : 2 * n_sh]
                .reshape(n_rhs, 2, 2, n_phi, p_u)
                .transpose(0, 3, 1, 2, 4)
                .reshape(n_rhs, n_phi, 4 * p_u)
            )
            rad = 0.25 * h_split
            for step_i in range(n_levels):
                m_rem = n_levels - step_i
                sig_o_st = np.einsum(
                    "ikl,ril->rik",
                    self.r_stack_phi[:, m_rem, 2 * p_u :, :],
                    tilde_st,
                )
                fine_shells_batch.append(
                    (
                        2.0 * rad,
                        4.0 * rad,
                        sig_o_st.reshape(n_rhs, n_phi, 2, p_u)
                        .transpose(0, 2, 1, 3)
                        .reshape(n_rhs, -1),
                    )
                )
                tilde_st = np.einsum(
                    "kl,ril->rik", p2, tilde_st[:, :, : 2 * p_u]
                ) - np.einsum("ikl,ril->rik", self.a_lap_phi, sig_o_st)
                rad *= 0.5
            sig_base_st = np.einsum(
                "ikl,ril->rik", self.r_stack_phi[:, 0, :, :], tilde_st
            )
            for idx_b, (ua_b, ub_b) in enumerate(
                [(2.0 * rad, 4.0 * rad), (0.0, 2.0 * rad)]
            ):
                off = 2 * p_u if idx_b == 0 else 0
                fine_shells_batch.append(
                    (
                        ua_b,
                        ub_b,
                        sig_base_st[:, :, off : off + 2 * p_u]
                        .reshape(n_rhs, n_phi, 2, p_u)
                        .transpose(0, 2, 1, 3)
                        .reshape(n_rhs, -1),
                    )
                )
        else:
            sig_deep = np.vstack(
                [self.apply_r_deep(sols[ir, : 2 * n_sh]) for ir in range(n_rhs)]
            )
            fine_shells_batch.append((0.0, 0.5 * h_split, sig_deep[:, :n_sh]))
            fine_shells_batch.append((0.5 * h_split, h_split, sig_deep[:, n_sh:]))

        for ipan, (ua, ub) in enumerate(self.all_panels[2:]):
            sl = slice((2 + ipan) * n_sh, (3 + ipan) * n_sh)
            fine_shells_batch.append((ua, ub, sols[:, sl]))

        x_int = np.array([0.10, -0.05, 0.02], dtype=float)
        phi0 = 0.7
        p_edge, _, _ = self.surf.eval_surface(+1, np.array([phi0]), np.array([0.0]))
        inward = np.array([-math.cos(phi0), -math.sin(phi0), 0.0], dtype=float)
        x_near = p_edge[0] + near_edge_distance * inward

        all_tgts = [x_int, x_near]
        if extra_targets is not None:
            et_arr = np.atleast_2d(np.asarray(extra_targets, dtype=float))
            all_tgts.extend(list(et_arr))
        tgt_arr = np.vstack(all_tgts)
        u_vals = _eval_ridge_shells_close_batch(
            self.surf,
            fine_shells_batch,
            n_phi,
            p_u,
            tgt_arr,
            self.pde,
            self.param,
        )

        out_results: list[RecursiveRCIP3DEdgeResult] = []
        for ir, x_src in enumerate(x_sources):
            x_s = np.asarray(x_src, dtype=float)
            u_ex = free_space_green_3d(tgt_arr, x_s, pde=self.pde, param=self.param)
            rel_errs = np.abs(u_vals[ir] - u_ex) / np.abs(u_ex)
            cost = compute_ridge_equivalent_fine_matvecs(
                mode="chebyshev_hybrid",
                n_phi=n_phi,
                p_u=p_u,
                n_sub=self.n_sub,
                gmres_iters=iter_counts[ir],
                pde=self.pde,
                n_cap=len(self.caps_u),
                l_top=self.l_top,
                m_theta=self.m_theta,
                m_gamma=self.m_gamma,
                use_doubling=True,
                include_unwind_setup=False,
            )
            comp_ratio = cost["compression_ratio"]
            out_results.append(
                RecursiveRCIP3DEdgeResult(
                    geometry=self.surf.name,
                    pde=self.pde,
                    param=float(self.param),
                    n_coarse=int(cost["n_coarse"]),
                    n_fine=int(cost["n_fine"]),
                    compression_ratio=comp_ratio,
                    flops_reduction=comp_ratio * comp_ratio,
                    gmres_iters=iter_counts[ir],
                    setup_time_s=self.setup_time_s,
                    solve_time_s=solve_times[ir],
                    err_interior=float(rel_errs[0]),
                    err_near_edge=float(rel_errs[1]),
                    near_edge_distance=float(near_edge_distance),
                    extra_target_errors=tuple(float(e) for e in rel_errs[2:]),
                    l_top=self.l_top,
                    chebyshev_nodes=(self.m_theta, self.m_gamma),
                    setup_equiv_fine_matvecs=float(cost["setup_equiv_fine_matvecs"]),
                    solve_equiv_fine_matvecs=float(cost["solve_equiv_fine_matvecs"]),
                    total_cost_in_equiv_fine_matvecs=float(
                        cost["total_cost_in_equiv_fine_matvecs"]
                    ),
                )
            )
        return out_results

    def solve_for_source(
        self,
        x_src: np.ndarray,
        *,
        near_edge_distance: float = 1e-5,
        rtol: float = 1e-13,
        extra_targets: np.ndarray | None = None,
    ) -> RecursiveRCIP3DEdgeResult:
        """Solve the Dirichlet BVP for a point source and evaluate potentials.

        Parameters:
            x_src: Exterior 3D point-source coordinate.
            near_edge_distance: Inward distance from the ridge for the default
                near-edge target.
            rtol: GMRES relative tolerance.
            extra_targets: Optional ``(m, 3)`` array of additional interior
                targets.

        Returns:
            :class:`RecursiveRCIP3DEdgeResult` with accuracy and explicit cost
            metrics.
        """
        return self.solve_for_sources(
            [x_src],
            near_edge_distance=near_edge_distance,
            rtol=rtol,
            extra_targets=extra_targets,
        )[0]


def build_3d_ridge_chebyshev_rcip_operator(
    surf: VariableDihedralRidge3D,
    pde: str = "laplace",
    param: float = 0.0,
    *,
    n_phi: int = 32,
    p_u: int = 10,
    n_sub: int = 24,
    l_top: int = 6,
    m_theta: int = 12,
    m_gamma: int | None = None,
    residual_correction: bool = True,
    include_unwind: bool = True,
    cheb_table: ChebyshevWedgeRCIPTable | None = None,
    basis: str = "dyadic_rcip",
    power_band: tuple[float, float] = (0.5, 50.0),
    power_tol: float = 1e-12,
    power_outer_shells: int = 2,
) -> RidgeChebyshevRCIPOperator:
    """Assemble the hybrid top-``l_top`` + deep Chebyshev-in-``theta`` operator.

    Keeps the top ``l_top`` true-3D curved graded panels explicitly in the
    coarse system (preserving exact 3D curvature and azimuthal coupling) while
    compressing the remaining ``n_sub - l_top`` deep dyadic shells via
    Chebyshev barycentric interpolation of Redheffer-doubled or power-band 2D
    normal-plane wedge RCIP blocks.

    Parameters:
        surf: :class:`VariableDihedralRidge3D` surface geometry.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: Screening parameter (Yukawa) or wavenumber (Helmholtz).
        n_phi: Number of uniform periodic azimuthal stations along the ridge.
        p_u: Across-edge Gauss-Legendre order per panel.
        n_sub: Total across-edge dyadic refinement depth (must satisfy
            ``n_sub - l_top >= 2``).
        l_top: Number of outer true-3D graded panels kept in the coarse system
            (default ``6``; set ``0`` for full-depth interpolation comparison).
        m_theta: Chebyshev nodes in dihedral angle ``theta`` (default ``12``).
        m_gamma: Optional Chebyshev nodes in ``log(gamma)`` (defaults to ``7``
            when arm-length ratio varies, else ``1``).
        residual_correction: If ``True`` (default), subtract ``K_2d_coarse``
            from the deep 3D coarse block so the smooth 3D remainder is
            retained in ``K_circ``.
        include_unwind: If ``True``, prepare downward unwinding stacks for
            high-order close evaluation down to :math:`10^{-8} h`.
        cheb_table: Optional precomputed :class:`ChebyshevWedgeRCIPTable` to
            reuse across PDEs or solves at identical ``(p_u, n_deep)``.
        basis: Transverse wedge basis: ``"dyadic_rcip"`` (default) or
            ``"power_band"``.
        power_band: Power range ``(beta_min, beta_max)`` for
            ``basis="power_band"``.
        power_tol: Truncation tolerance for ``basis="power_band"``.
        power_outer_shells: Outer dyadic shells around the power-band tip.

    Returns:
        :class:`RidgeChebyshevRCIPOperator` ready for single- or multi-source
        GMRES solves.
    """
    if n_sub - l_top < 2:
        raise ValueError(
            f"n_sub - l_top must be >= 2, got n_sub={n_sub}, l_top={l_top}"
        )
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    t0 = time.perf_counter()
    u_edge = 0.5
    caps_u = ((0.5, 0.75), (0.75, 1.0))
    h_split = u_edge * (2.0 ** (-l_top))
    n_deep = n_sub - l_top

    phi_nodes = 2.0 * np.pi * np.arange(n_phi) / n_phi
    th_rad, gammas = ridge_local_cross_section_params(surf, phi_nodes)

    if cheb_table is None:
        table = build_chebyshev_wedge_rcip_table(
            float(np.min(th_rad)),
            float(np.max(th_rad)),
            p_u,
            n_deep,
            m_theta=m_theta,
            gamma_min=float(np.min(gammas)),
            gamma_max=float(np.max(gammas)),
            m_gamma=m_gamma,
            include_unwind=include_unwind,
            use_doubling=True,
            basis=basis,
            power_band=power_band,
            power_tol=power_tol,
            power_outer_shells=power_outer_shells,
        )
    else:
        table = cheb_table

    r_phi, k2_phi = table.interpolate(th_rad, gammas)
    r_stack_phi: np.ndarray | None = None
    a_lap_phi: np.ndarray | None = None
    if include_unwind and table.r_stack_grid is not None:
        r_stack_phi, a_lap_phi = table.interpolate_unwind(th_rad, gammas)

    outer_panels: list[tuple[float, float]] = []
    r_cur = h_split
    for _ in range(l_top):
        outer_panels.append((r_cur, 2.0 * r_cur))
        r_cur *= 2.0
    outer_panels.extend(caps_u)
    all_panels = (
        (0.0, 0.5 * h_split),
        (0.5 * h_split, h_split),
        *outer_panels,
    )
    n_pan = len(all_panels)
    n_sh = 2 * n_phi * p_u

    k_circ = np.zeros((n_pan * n_sh, n_pan * n_sh), dtype=dtype)
    for i, (ua_t, ub_t) in enumerate(all_panels):
        for j, (ua_s, ub_s) in enumerate(all_panels):
            if not residual_correction and i < 2 and j < 2:
                continue
            k_circ[i * n_sh : (i + 1) * n_sh, j * n_sh : (j + 1) * n_sh] = (
                -2.0
                * _assemble_ridge_shell_block_fast(
                    surf,
                    ua_t,
                    ub_t,
                    ua_s,
                    ub_s,
                    p_u,
                    n_phi,
                    phi_nodes,
                    pde,
                    param,
                    same=(i == j),
                    adj=(abs(i - j) == 1),
                )
            )

    if residual_correction:
        for ip in range(n_phi):
            idx = np.concatenate(
                [
                    ip * p_u + np.arange(p_u),
                    n_phi * p_u + ip * p_u + np.arange(p_u),
                    n_sh + ip * p_u + np.arange(p_u),
                    n_sh + n_phi * p_u + ip * p_u + np.arange(p_u),
                ]
            )
            k_circ[np.ix_(idx, idx)] -= k2_phi[ip]

    return RidgeChebyshevRCIPOperator(
        surf=surf,
        pde=pde,
        param=float(param),
        n_phi=n_phi,
        p_u=p_u,
        n_sub=n_sub,
        l_top=l_top,
        u_edge=u_edge,
        caps_u=caps_u,
        all_panels=all_panels,
        k_circ=k_circ,
        r_phi=r_phi,
        r_stack_phi=r_stack_phi,
        a_lap_phi=a_lap_phi,
        m_theta=len(table.theta_nodes),
        m_gamma=len(table.log_gamma_nodes),
        setup_time_s=time.perf_counter() - t0,
        table_setup_time_s=table.setup_time_s,
    )


def solve_3d_ridge_chebyshev_rcip(
    surf: VariableDihedralRidge3D,
    pde: str = "laplace",
    param: float = 0.0,
    *,
    n_phi: int = 32,
    p_u: int = 10,
    n_sub: int = 24,
    l_top: int = 6,
    m_theta: int = 12,
    m_gamma: int | None = None,
    residual_correction: bool = True,
    near_edge_distance: float = 1e-5,
    exterior_source: np.ndarray | None = None,
    rtol: float = 1e-13,
    extra_targets: np.ndarray | None = None,
    cheb_table: ChebyshevWedgeRCIPTable | None = None,
    basis: str = "dyadic_rcip",
    power_band: tuple[float, float] = (0.5, 50.0),
    power_tol: float = 1e-12,
    power_outer_shells: int = 2,
) -> RecursiveRCIP3DEdgeResult:
    """Solve the variable-dihedral curved ridge via hybrid Chebyshev RCIP.

    Combines ``l_top`` explicit outer true-3D curved levels with deep
    Chebyshev-interpolated 2D normal-plane wedge RCIP compression and
    high-order downward-unwound close evaluation down to :math:`10^{-8} h`.

    Parameters:
        surf: :class:`VariableDihedralRidge3D` surface geometry.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: Screening parameter (Yukawa) or wavenumber (Helmholtz).
        n_phi: Azimuthal station count along the curved ridge.
        p_u: Across-edge Gauss-Legendre order per panel.
        n_sub: Total across-edge dyadic refinement depth (``n_sub - l_top >= 2``).
        l_top: Number of outer true-3D curved levels kept explicitly in GMRES
            (default ``6``).
        m_theta: Number of Chebyshev nodes in dihedral angle ``theta``.
        m_gamma: Optional Chebyshev nodes in ``log(gamma)``.
        residual_correction: Whether to subtract ``K_2d_coarse`` from the deep
            3D block (default ``True``).
        near_edge_distance: Physical inward distance from the ridge for close
            evaluation (default ``1e-5``).
        exterior_source: Optional 3D exterior point-source coordinate.
        rtol: GMRES relative tolerance.
        extra_targets: Optional ``(m, 3)`` array of additional interior targets.
        cheb_table: Optional precomputed :class:`ChebyshevWedgeRCIPTable`.
        basis: Transverse wedge basis: ``"dyadic_rcip"`` (default) or
            ``"power_band"``.
        power_band: Power range ``(beta_min, beta_max)`` for
            ``basis="power_band"``.
        power_tol: Truncation tolerance for ``basis="power_band"``.
        power_outer_shells: Outer dyadic shells around the power-band tip.

    Returns:
        :class:`RecursiveRCIP3DEdgeResult` with accuracy and explicit
        equivalent-fine-matvec cost breakdown.
    """
    x_src = (
        np.array([1.25, -0.75, 0.95], dtype=float)
        if exterior_source is None
        else np.asarray(exterior_source, dtype=float)
    )
    op = build_3d_ridge_chebyshev_rcip_operator(
        surf,
        pde=pde,
        param=param,
        n_phi=n_phi,
        p_u=p_u,
        n_sub=n_sub,
        l_top=l_top,
        m_theta=m_theta,
        m_gamma=m_gamma,
        residual_correction=residual_correction,
        include_unwind=True,
        cheb_table=cheb_table,
        basis=basis,
        power_band=power_band,
        power_tol=power_tol,
        power_outer_shells=power_outer_shells,
    )
    return op.solve_for_source(
        x_src,
        near_edge_distance=near_edge_distance,
        rtol=rtol,
        extra_targets=extra_targets,
    )


def solve_3d_curved_edge_recursive_rcip(
    geometry: SphericalLens3D | VariableDihedralRidge3D,
    pde: str = "laplace",
    param: float = 0.0,
    n_phi: int = 28,
    p_u: int = 10,
    n_sub: int = 16,
    near_edge_distance: float = 1e-5,
    exterior_source: np.ndarray | None = None,
    rtol: float = 1e-13,
    extra_targets: np.ndarray | None = None,
    setup_mode: str = "exact_coupled",
    l_top: int = 6,
    m_theta: int = 12,
    m_gamma: int | None = None,
    residual_correction: bool = True,
    cheb_table: ChebyshevWedgeRCIPTable | None = None,
    *,
    basis: str = "dyadic_rcip",
    power_band: tuple[float, float] = (0.5, 50.0),
    power_tol: float = 1e-12,
    power_outer_shells: int | None = None,
) -> RecursiveRCIP3DEdgeResult:
    """Solve a 3D curved-edge Dirichlet BIE via recursive Schur or power-band RCIP.

    Parameters:
        geometry: :class:`SphericalLens3D` or :class:`VariableDihedralRidge3D`.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: Screening parameter (Yukawa) or wavenumber (Helmholtz).
        n_phi: Number of uniform periodic nodes along the curved edge.
        p_u: Across-edge Gauss-Legendre order per panel.
        n_sub: Number of across-edge dyadic refinement levels (``>= 2``).
        near_edge_distance: Physical inward distance from the curved edge for
            close evaluation (default ``1e-5``).
        exterior_source: Optional 3D exterior point-source coordinate.
        rtol: GMRES relative tolerance.
        extra_targets: Optional ``(m, 3)`` array of additional interior targets
            to evaluate with close-to-edge quadrature.
        setup_mode: For :class:`VariableDihedralRidge3D`, either
            ``"exact_coupled"`` (default, coupled global Schur RCIP across all
            azimuthal stations) or ``"chebyshev_hybrid"`` (top-``l_top`` true
            3D curved levels plus deep Chebyshev-in-``theta`` RCIP compression).
        l_top: Outer true-3D graded levels for ``setup_mode="chebyshev_hybrid"``.
        m_theta: Chebyshev nodes in ``theta`` for ``setup_mode="chebyshev_hybrid"``.
        m_gamma: Optional Chebyshev nodes in ``log(gamma)`` for
            ``setup_mode="chebyshev_hybrid"``.
        residual_correction: Whether to retain smooth 3D remainder ``K_3d - K_2d``
            on the deep panels when ``setup_mode="chebyshev_hybrid"``.
        cheb_table: Optional precomputed :class:`ChebyshevWedgeRCIPTable`.
        basis: Across-edge terminal basis: ``"dyadic_rcip"`` (default) or
            ``"power_band"``.
        power_band: Power range ``(beta_min, beta_max)`` for
            ``basis="power_band"``.
        power_tol: Truncation tolerance for ``basis="power_band"``.
        power_outer_shells: Outer dyadic shells around the terminal power-band
            block (defaults to ``min(n_sub - 1, 10)`` for
            :class:`SphericalLens3D` and ``2`` for wedge blocks).

    Returns:
        :class:`RecursiveRCIP3DEdgeResult` with accuracy and compression data.
    """
    x_src = (
        np.array([1.25, -0.75, 0.95], dtype=float)
        if exterior_source is None
        else np.asarray(exterior_source, dtype=float)
    )
    u_edge = 0.5
    caps_u = ((0.5, 0.75), (0.75, 1.0))

    if isinstance(geometry, SphericalLens3D):
        return _solve_3d_lens_recursive_rcip(
            geometry,
            pde=pde,
            param=param,
            n_phi=n_phi,
            p_u=p_u,
            n_sub=n_sub,
            u_edge=u_edge,
            caps_u=caps_u,
            near_edge_distance=near_edge_distance,
            x_src=x_src,
            rtol=rtol,
            extra_targets=extra_targets,
            basis=basis,
            power_band=power_band,
            power_tol=power_tol,
            power_outer_shells=power_outer_shells,
        )

    if setup_mode == "chebyshev_hybrid" or basis == "power_band":
        return solve_3d_ridge_chebyshev_rcip(
            geometry,
            pde=pde,
            param=param,
            n_phi=n_phi,
            p_u=p_u,
            n_sub=n_sub,
            l_top=l_top,
            m_theta=m_theta,
            m_gamma=m_gamma,
            residual_correction=residual_correction,
            near_edge_distance=near_edge_distance,
            exterior_source=x_src,
            rtol=rtol,
            extra_targets=extra_targets,
            cheb_table=cheb_table,
            basis=basis,
            power_band=power_band,
            power_tol=power_tol,
            power_outer_shells=(
                2 if power_outer_shells is None else int(power_outer_shells)
            ),
        )
    if setup_mode != "exact_coupled":
        raise ValueError(f"Unsupported setup_mode: {setup_mode!r}")

    return _solve_3d_ridge_recursive_rcip(
        geometry,
        pde=pde,
        param=param,
        n_phi=n_phi,
        p_u=p_u,
        n_sub=n_sub,
        u_edge=u_edge,
        caps_u=caps_u,
        near_edge_distance=near_edge_distance,
        x_src=x_src,
        rtol=rtol,
        extra_targets=extra_targets,
    )
