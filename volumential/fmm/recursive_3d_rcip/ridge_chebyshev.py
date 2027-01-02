# SPDX-License-Identifier: MIT
"""Chebyshev-compressed 3D curved-ridge RCIP operator and edge solver dispatch."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse.linalg import LinearOperator

from . import (
    _lens_3d as _l3,
    _ridge_direct as _rd,
    edge_geometry as _eg,
    primitives as _pr,
    wedge_table as _wt,
)
from .edge_geometry import (
    RecursiveRCIP3DEdgeResult,
    SphericalLens3D,
    VariableDihedralRidge3D,
)
from .wedge_table import ChebyshevWedgeRCIPTable


_assemble_ridge_shell_block_fast = _rd._assemble_ridge_shell_block_fast
_eval_ridge_shells_close_batch = _rd._eval_ridge_shells_close_batch

@dataclass(frozen=True)
class RidgeChebyshevRCIPOperator:
    """Pre-assembled hybrid Chebyshev-in-``theta`` 3D curved-ridge RCIP operator."""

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
        """Apply block-diagonal deep RCIP ``R_deep`` to coarse deep DOFs."""
        n_phi, p_u = self.n_phi, self.p_u
        st = (
            x_deep.reshape(2, 2, n_phi, p_u)
            .transpose(2, 0, 1, 3)
            .reshape(n_phi, 4 * p_u)
        )
        out = np.einsum("ikl,il->ik", self.r_phi, st)
        return out.reshape(n_phi, 2, 2, p_u).transpose(1, 2, 0, 3).reshape(-1)

    def solve_for_sources(
        self, x_sources: Sequence[np.ndarray], *, near_edge_distance: float = 1e-5,
        rtol: float = 1e-13, extra_targets: np.ndarray | None = None,
    ) -> list[_eg.RecursiveRCIP3DEdgeResult]:
        """Solve the Dirichlet BVP for multiple point sources sharing close eval."""
        n_rhs = len(x_sources)
        if n_rhs == 0:
            return []
        dtype, n_phi, p_u = _pr._pde_dtype(self.pde), self.n_phi, self.p_u
        n_sh, n_coarse = 2 * n_phi * p_u, len(self.all_panels) * 2 * n_phi * p_u
        phi_n = 2.0 * np.pi * np.arange(n_phi) / n_phi
        all_c = np.vstack([
            _rd._ridge_panel_coords(self.surf, phi_n, p_u, ua, ub)
            for ua, ub in self.all_panels
        ])

        def _mv(v):
            w = v.copy()
            w[: 2 * n_sh] = self.apply_r_deep(v[: 2 * n_sh])
            return v + self.k_circ @ w

        linop: Any = LinearOperator
        op_m = linop((n_coarse, n_coarse), matvec=_mv, dtype=dtype)
        sols = np.empty((n_rhs, n_coarse), dtype=dtype)
        iters, stimes = [], []
        for ir, xs in enumerate(x_sources):
            rhs = -2.0 * _pr.free_space_green_3d(
                all_c, np.asarray(xs, dtype=float), self.pde, self.param,
            )
            t1 = time.perf_counter()
            sols[ir], nit = _pr._run_gmres_rhs(
                op_m, rhs, rtol, 100, "3D Chebyshev-hybrid ridge",
            )
            iters.append(nit)
            stimes.append(time.perf_counter() - t1)
        fsh: list[tuple[float, float, np.ndarray]] = []
        h_sp = self.u_edge * (2.0 ** (-self.l_top))
        if self.r_stack_phi is not None and self.a_lap_phi is not None:
            p2, _ = _pr._build_2side_step_ops(p_u)
            n_lvl = self.r_stack_phi.shape[1] - 1
            tst = (
                sols[:, : 2 * n_sh].reshape(n_rhs, 2, 2, n_phi, p_u)
                .transpose(0, 3, 1, 2, 4).reshape(n_rhs, n_phi, 4 * p_u)
            )
            rad = 0.25 * h_sp

            def _to_shell(arr):
                return (
                    arr.reshape(n_rhs, n_phi, 2, p_u)
                    .transpose(0, 2, 1, 3)
                    .reshape(n_rhs, -1)
                )

            for si in range(n_lvl):
                rm = self.r_stack_phi[:, n_lvl - si, 2 * p_u :, :]
                so = np.einsum("ikl,ril->rik", rm, tst)
                fsh.append((2 * rad, 4 * rad, _to_shell(so)))
                tst = (
                    np.einsum("kl,ril->rik", p2, tst[:, :, : 2 * p_u])
                    - np.einsum("ikl,ril->rik", self.a_lap_phi, so)
                )
                rad *= 0.5
            sb_st = np.einsum("ikl,ril->rik", self.r_stack_phi[:, 0, :, :], tst)
            for off, uab, ubb in ((2 * p_u, 2 * rad, 4 * rad), (0, 0.0, 2 * rad)):
                fsh.append((uab, ubb, _to_shell(sb_st[:, :, off : off + 2 * p_u])))
        else:
            sd = np.vstack([
                self.apply_r_deep(sols[ir, : 2 * n_sh]) for ir in range(n_rhs)
            ])
            fsh.extend([
                (0.0, 0.5 * h_sp, sd[:, :n_sh]), (0.5 * h_sp, h_sp, sd[:, n_sh:]),
            ])
        fsh.extend(
            (ua, ub, sols[:, (2 + i) * n_sh : (3 + i) * n_sh])
            for i, (ua, ub) in enumerate(self.all_panels[2:])
        )
        tarr = _rd._ridge_eval_targets(self.surf, near_edge_distance, extra_targets)
        u_v = _eval_ridge_shells_close_batch(
            self.surf, fsh, n_phi, p_u, tarr, self.pde, self.param,
        )
        out: list[_eg.RecursiveRCIP3DEdgeResult] = []
        for ir, xs in enumerate(x_sources):
            cost = _eg.compute_ridge_equivalent_fine_matvecs(
                mode="chebyshev_hybrid", n_phi=n_phi, p_u=p_u, n_sub=self.n_sub,
                gmres_iters=iters[ir], pde=self.pde, n_cap=len(self.caps_u),
                l_top=self.l_top, m_theta=self.m_theta, m_gamma=self.m_gamma,
                use_doubling=True, include_unwind_setup=False,
            )
            out.append(_rd._pack_ridge_result(
                self.surf, self.pde, self.param, u_v[ir], tarr,
                np.asarray(xs, dtype=float), cost, iters[ir], self.setup_time_s,
                stimes[ir], near_edge_distance, self.l_top,
                (self.m_theta, self.m_gamma),
            ))
        return out

    def solve_for_source(
        self, x_src: np.ndarray, *, near_edge_distance: float = 1e-5,
        rtol: float = 1e-13, extra_targets: np.ndarray | None = None,
    ) -> _eg.RecursiveRCIP3DEdgeResult:
        """Solve the Dirichlet BVP for a point source and evaluate potentials."""
        return self.solve_for_sources(
            [x_src], near_edge_distance=near_edge_distance,
            rtol=rtol, extra_targets=extra_targets,
        )[0]

def build_3d_ridge_chebyshev_rcip_operator(
    surf: VariableDihedralRidge3D, pde: str = "laplace", param: float = 0.0, *,
    n_phi: int = 32, p_u: int = 10, n_sub: int = 24, l_top: int = 6,
    m_theta: int = 12, m_gamma: int | None = None, residual_correction: bool = True,
    include_unwind: bool = True,
    cheb_table: ChebyshevWedgeRCIPTable | None = None,
    basis: str = "dyadic_rcip", power_band: tuple[float, float] = (0.5, 50.0),
    power_tol: float = 1e-12, power_outer_shells: int = 2,
) -> RidgeChebyshevRCIPOperator:
    """Assemble the hybrid top-``l_top`` + deep Chebyshev-in-``theta`` operator."""
    if n_sub - l_top < 2:
        raise ValueError(f"n_sub - l_top must be >= 2, got {n_sub}-{l_top}")
    dtype, t0 = _pr._pde_dtype(pde), time.perf_counter()
    u_edge, caps_u = 0.5, ((0.5, 0.75), (0.75, 1.0))
    h_sp, n_deep = u_edge * (2.0 ** (-l_top)), n_sub - l_top
    phi_n = 2.0 * np.pi * np.arange(n_phi) / n_phi
    th_r, gam = _eg.ridge_local_cross_section_params(surf, phi_n)
    tbl = (
        _wt.build_chebyshev_wedge_rcip_table(
            float(np.min(th_r)), float(np.max(th_r)), p_u, n_deep,
            m_theta=m_theta, gamma_min=float(np.min(gam)),
            gamma_max=float(np.max(gam)), m_gamma=m_gamma,
            include_unwind=include_unwind, use_doubling=True, basis=basis,
            power_band=power_band, power_tol=power_tol,
            power_outer_shells=power_outer_shells,
        )
        if cheb_table is None else cheb_table
    )
    r_phi, k2_phi = tbl.interpolate(th_r, gam)
    rs_phi, al_phi = (
        tbl.interpolate_unwind(th_r, gam)
        if (include_unwind and tbl.r_stack_grid is not None) else (None, None)
    )
    out_p = [(h_sp * 2.0**k, h_sp * 2.0 ** (k + 1)) for k in range(l_top)] + list(
        caps_u,
    )
    all_p = ((0.0, 0.5 * h_sp), (0.5 * h_sp, h_sp), *out_p)
    n_sh = 2 * n_phi * p_u
    k_circ = np.zeros((len(all_p) * n_sh, len(all_p) * n_sh), dtype=dtype)
    for i, (at, bt) in enumerate(all_p):
        for j, (as_, bs_) in enumerate(all_p):
            if residual_correction or not (i < 2 and j < 2):
                blk = _assemble_ridge_shell_block_fast(
                    surf, at, bt, as_, bs_, p_u, n_phi, phi_n, pde, param,
                    same=(i == j), adj=(abs(i - j) == 1),
                )
                sl_i = slice(i * n_sh, (i + 1) * n_sh)
                k_circ[sl_i, j * n_sh : (j + 1) * n_sh] = -2.0 * blk
    if residual_correction:
        ar = np.arange(p_u)
        for ip in range(n_phi):
            base = ip * p_u + ar
            idx = np.concatenate([
                base, n_phi * p_u + base, n_sh + base, n_sh + n_phi * p_u + base,
            ])
            k_circ[np.ix_(idx, idx)] -= k2_phi[ip]
    return RidgeChebyshevRCIPOperator(
        surf, pde, float(param), n_phi, p_u, n_sub, l_top, u_edge, caps_u, all_p,
        k_circ, r_phi, rs_phi, al_phi, len(tbl.theta_nodes),
        len(tbl.log_gamma_nodes), time.perf_counter() - t0, tbl.setup_time_s,
    )

def _ext_src(exterior_source):
    return (
        np.array([1.25, -0.75, 0.95]) if exterior_source is None
        else np.asarray(exterior_source, dtype=float)
    )

def solve_3d_ridge_chebyshev_rcip(
    surf: VariableDihedralRidge3D, pde: str = "laplace", param: float = 0.0, *,
    n_phi: int = 32, p_u: int = 10, n_sub: int = 24, l_top: int = 6,
    m_theta: int = 12, m_gamma: int | None = None, residual_correction: bool = True,
    near_edge_distance: float = 1e-5, exterior_source: np.ndarray | None = None,
    rtol: float = 1e-13, extra_targets: np.ndarray | None = None,
    cheb_table: ChebyshevWedgeRCIPTable | None = None,
    basis: str = "dyadic_rcip",
    power_band: tuple[float, float] = (0.5, 50.0), power_tol: float = 1e-12,
    power_outer_shells: int = 2,
) -> RecursiveRCIP3DEdgeResult:
    """Solve the variable-dihedral curved ridge via hybrid Chebyshev RCIP."""
    op = build_3d_ridge_chebyshev_rcip_operator(
        surf, pde=pde, param=param, n_phi=n_phi, p_u=p_u, n_sub=n_sub, l_top=l_top,
        m_theta=m_theta, m_gamma=m_gamma, residual_correction=residual_correction,
        include_unwind=True, cheb_table=cheb_table, basis=basis,
        power_band=power_band, power_tol=power_tol,
        power_outer_shells=power_outer_shells,
    )
    return op.solve_for_source(
        _ext_src(exterior_source), near_edge_distance=near_edge_distance,
        rtol=rtol, extra_targets=extra_targets,
    )

def solve_3d_curved_edge_recursive_rcip(
    geometry: SphericalLens3D | VariableDihedralRidge3D,
    pde: str = "laplace", param: float = 0.0, n_phi: int = 28, p_u: int = 10,
    n_sub: int = 16, near_edge_distance: float = 1e-5,
    exterior_source: np.ndarray | None = None, rtol: float = 1e-13,
    extra_targets: np.ndarray | None = None, setup_mode: str = "exact_coupled",
    l_top: int = 6, m_theta: int = 12, m_gamma: int | None = None,
    residual_correction: bool = True,
    cheb_table: ChebyshevWedgeRCIPTable | None = None, *,
    basis: str = "dyadic_rcip", power_band: tuple[float, float] = (0.5, 50.0),
    power_tol: float = 1e-12, power_outer_shells: int | None = None,
) -> RecursiveRCIP3DEdgeResult:
    """Solve a 3D curved-edge Dirichlet BIE via Schur or power-band RCIP."""
    xs, u_edge, caps_u = _ext_src(exterior_source), 0.5, ((0.5, 0.75), (0.75, 1.0))
    if isinstance(geometry, _eg.SphericalLens3D):
        return _l3._solve_3d_lens_recursive_rcip(
            geometry, pde=pde, param=param, n_phi=n_phi, p_u=p_u, n_sub=n_sub,
            u_edge=u_edge, caps_u=caps_u, near_edge_distance=near_edge_distance,
            x_src=xs, rtol=rtol, extra_targets=extra_targets, basis=basis,
            power_band=power_band, power_tol=power_tol,
            power_outer_shells=power_outer_shells,
        )
    if setup_mode == "chebyshev_hybrid" or basis == "power_band":
        p_out = 2 if power_outer_shells is None else int(power_outer_shells)
        return solve_3d_ridge_chebyshev_rcip(
            geometry, pde=pde, param=param, n_phi=n_phi, p_u=p_u, n_sub=n_sub,
            l_top=l_top, m_theta=m_theta, m_gamma=m_gamma,
            residual_correction=residual_correction,
            near_edge_distance=near_edge_distance, exterior_source=xs,
            rtol=rtol, extra_targets=extra_targets, cheb_table=cheb_table,
            basis=basis, power_band=power_band, power_tol=power_tol,
            power_outer_shells=p_out,
        )
    if setup_mode != "exact_coupled":
        raise ValueError(f"Unsupported setup_mode: {setup_mode!r}")
    return _rd._solve_3d_ridge_recursive_rcip(
        geometry, pde=pde, param=param, n_phi=n_phi, p_u=p_u, n_sub=n_sub,
        u_edge=u_edge, caps_u=caps_u, near_edge_distance=near_edge_distance,
        x_src=xs, rtol=rtol, extra_targets=extra_targets,
    )
