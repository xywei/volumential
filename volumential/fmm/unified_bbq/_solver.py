# SPDX-License-Identifier: MIT
"""Unified BBQ (Ball + RKE) solver across smooth, edge, and vertex 3D domains."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from volumential.fmm.compressed_bbq import (
    BBQKernelSpec,
    CompressedBBQConfig,
    CompressedBBQOperator,
    IntrinsicPatchSurface,
    eval_windowed_kernel,
    greens_boundary_data_3d,
)
from volumential.fmm.compressed_bbq._off_surface import (
    _apply_sym6_vec,
    _evaluate_off_surface_impl,
)
from volumential.fmm.fast_surface_bie import (
    CompiledSurfaceBIEOperator,
    TwoLevelCoarseBIEPreconditioner,
    solve_surface_bie_gmres,
)
from volumential.fmm.recursive_3d_rcip import (
    ChebyshevWedgeRCIPTable,
    RecursiveVertexDomain3D,
    RidgeChebyshevRCIPOperator,
    SphericalLens3D,
    VariableDihedralRidge3D,
    build_3d_ridge_chebyshev_rcip_operator,
    compute_ridge_equivalent_fine_matvecs,
    free_space_green_3d,
)
from volumential.fmm.unified_bbq._classification import classify_surface_features
from volumential.fmm.unified_bbq._config import (
    UnifiedBBQConfig,
    UnifiedBBQResult,
    _summarize_band_errors,
)
from volumential.fmm.unified_bbq._lens_backend import (
    _AxisymmetricLensRKERecipBackend,
)
from volumential.fmm.unified_bbq._patches import (
    _PATCH_ANALYTIC_REGISTRY,
    GeometryInput,
    _make_ridge_patch_surface,
    _make_vertex_domain_patch_surface,
    make_lens_patch_surface,
)
from volumential.fmm.unified_bbq._sampling import _ensure_hardened_vertex_domain
from volumential.fmm.vertex_rcip_hardening import (
    HardenedVertexDomain3D,
    solve_hardened_3d_vertex_rcip,
)


def _apply_adjoint_dl_operator(
    op_dl: CompressedBBQOperator, sigma: np.ndarray
) -> np.ndarray:
    """Apply discrete adjoint double-layer operator ``K* = W^{-1} D^T W``."""
    surf = op_dl.surface
    n_p, n_b, n_tot = surf.n_panels, surf.n_b, surf.n_nodes
    is_c = op_dl.spec.is_complex or bool(np.iscomplexobj(sigma))
    dt = np.complex128 if is_c else np.float64
    w = surf.quad_weights
    ws = (np.asarray(sigma, dtype=dt).reshape(n_tot) * w).reshape(n_p, n_b)

    # 1. Self + near transpose: D_near^T (W sigma)
    y_t = np.einsum("pba,pb->pa", op_dl.self_blocks, ws).astype(dt, copy=False)
    for blk in op_dl.near_blocks:
        if blk.rank == 0:
            continue
        i, j = blk.target_patch, blk.source_patch
        vi = ws[i, blk.row_idx]
        if blk.is_dense_active or blk.v_factor is None:
            y_t[j, blk.col_idx] += blk.u_factor.T @ vi
        elif blk.skel_rows is not None and blk.rest_rows is not None:
            z = vi[blk.skel_rows].copy()
            if len(blk.rest_rows) > 0:
                z = z + blk.u_factor.T @ vi[blk.rest_rows]
            y_t[j, blk.col_idx] += blk.v_factor.T @ z
        else:
            y_t[j, blk.col_idx] += blk.v_factor.T @ (blk.u_factor.T @ vi)

    out = y_t.reshape(n_tot) / np.maximum(w, 1e-30)

    # 2. Far panels: K*(x_i, y_j) = dG(x_i, y_j)/dn_xi = K_DL(y_j, x_i)
    out_p = out.reshape(n_p, n_b)
    for i in range(n_p):
        far_i = op_dl._far_neighbors[i]
        if not far_i:
            continue
        fa = np.asarray(far_i, dtype=np.int32)
        s_pts = surf.panel_nodes[fa].reshape(-1, 3)
        diff = s_pts[None, :, :] - surf.panel_nodes[i][:, None, :]
        k_adj = eval_windowed_kernel(
            diff, surf.panel_normals[i][:, None, :], op_dl.spec, part="full"
        )
        out_p[i] += k_adj @ ws[fa].reshape(-1)
    return out


class UnifiedBBQSurfaceSolver:
    """Unified BBQ (Ball + RKE) solver across smooth, edge, and vertex 3D."""

    def __init__(
        self,
        geometry: GeometryInput,
        config: UnifiedBBQConfig | None = None,
        *,
        cheb_table: ChebyshevWedgeRCIPTable | None = None,
    ) -> None:
        self.geometry = geometry
        self.config = UnifiedBBQConfig() if config is None else config
        self.spec = self.config.kernel
        self.classification = classify_surface_features(geometry)
        self._cheb_table = cheb_table

        self._mode: Literal[
            "smooth_bbq",
            "stokeslet_bbq",
            "lens_rke_rcip",
            "ridge_cheb_rke_rcip",
            "vertex_rke_rcip",
        ]
        self._bbq_op: CompressedBBQOperator | None = None
        self._sl_bbq_op: CompressedBBQOperator | None = None
        self._bie_op: CompiledSurfaceBIEOperator | None = None
        self._precond: TwoLevelCoarseBIEPreconditioner | None = None
        self._lens_backend: _AxisymmetricLensRKERecipBackend | None = None
        self._ridge_op: RidgeChebyshevRCIPOperator | None = None
        self._vertex_hdom: HardenedVertexDomain3D | None = None
        self.setup_time_s: float = 0.0

        t0 = time.perf_counter()
        if self.spec.is_stokeslet:
            self._init_stokeslet_geometry(geometry)
        elif isinstance(geometry, IntrinsicPatchSurface):
            analytic = _PATCH_ANALYTIC_REGISTRY.get(geometry)
            if (
                self.classification.dominant_class == "smooth"
                or self.config.allow_unrefined_bbq
                or self.config.bvp_kind == "neumann"
                or analytic is None
            ):
                self._init_smooth_bbq(geometry)
            elif isinstance(analytic, SphericalLens3D):
                self._init_lens_rke_rcip(analytic)
            else:
                self._init_ridge_rke_rcip(analytic)
        elif isinstance(geometry, SphericalLens3D):
            self._init_lens_rke_rcip(geometry)
        elif isinstance(geometry, VariableDihedralRidge3D):
            self._init_ridge_rke_rcip(geometry)
        elif isinstance(geometry, (HardenedVertexDomain3D, RecursiveVertexDomain3D)):
            self._init_vertex_rke_rcip(geometry)
        else:
            raise TypeError(f"Unsupported geometry type: {type(geometry).__name__}")
        self.setup_time_s = time.perf_counter() - t0

    def _to_patch_surface(self, geometry: GeometryInput) -> IntrinsicPatchSurface:
        """Return an ``IntrinsicPatchSurface`` representation for any geometry."""
        if isinstance(geometry, IntrinsicPatchSurface):
            return geometry
        if isinstance(geometry, SphericalLens3D):
            return make_lens_patch_surface(
                geometry, subdivisions=1, quad_order=max(6, min(self.config.p_u, 8))
            )
        if isinstance(geometry, VariableDihedralRidge3D):
            return _make_ridge_patch_surface(
                geometry, subdivisions=1, quad_order=max(6, min(self.config.p_u, 8))
            )
        if isinstance(geometry, (HardenedVertexDomain3D, RecursiveVertexDomain3D)):
            return _make_vertex_domain_patch_surface(
                geometry, quad_order=max(4, min(self.config.p_shell + 1, 6))
            )
        raise TypeError(f"Unsupported geometry type: {type(geometry).__name__}")

    def _init_stokeslet_geometry(self, geometry: GeometryInput) -> None:
        """Initialize 3D Stokeslet BBQ operator on smooth or non-smooth domains."""
        surf = self._to_patch_surface(geometry)
        self._init_smooth_bbq(surf)
        if self.classification.dominant_class != "smooth":
            self._mode = "stokeslet_bbq"

    def _make_bbq_op(
        self, surface: IntrinsicPatchSurface, spec: BBQKernelSpec
    ) -> CompressedBBQOperator:
        """Build a single-level ``CompressedBBQOperator`` with solver config."""
        p_ord = (
            int(self.config.bbq_order)
            if self.config.bbq_order is not None
            else (20 if self.config.tol <= 1e-9 else 16)
        )
        return CompressedBBQOperator(
            surface,
            CompressedBBQConfig(
                kernel=spec, tol=self.config.tol, windowed_dmk=False, bbq_order=p_ord
            ),
        )

    def _init_smooth_bbq(self, surface: IntrinsicPatchSurface) -> None:
        """Assemble single-level CompressedBBQ and optional coarse preconditioner."""
        self._mode = "smooth_bbq"
        # For Neumann BVP, primary operator is double-layer (whose adjoint is K*)
        op_spec = (
            BBQKernelSpec(self.spec.family, "double", self.spec.param)
            if (self.config.bvp_kind == "neumann" and not self.spec.is_stokeslet)
            else self.spec
        )
        self._bbq_op = self._make_bbq_op(surface, op_spec)
        if (
            not self.spec.is_stokeslet
            and op_spec.is_double
            and self.config.bvp_kind == "dirichlet"
        ):
            self._bie_op = CompiledSurfaceBIEOperator(
                alpha=-0.5,
                op_dl=self._bbq_op,
                beta=1.0,
                near_mode="hybrid",
                n_threads=self.config.n_threads,
                use_compiled=self.config.use_compiled,
            )
            if (
                self.config.use_preconditioner
                and surface.quad_order > self.config.q_coarse >= 2
            ):
                self._precond = TwoLevelCoarseBIEPreconditioner(
                    alpha=-0.5,
                    op_dl=self._bbq_op,
                    beta=1.0,
                    q_coarse=self.config.q_coarse,
                    use_self_smoother=True,
                    n_threads=self.config.n_threads,
                    use_compiled=self.config.use_compiled,
                )

    def _init_lens_rke_rcip(self, lens: SphericalLens3D) -> None:
        """Assemble reusable nested dyadic RKE-shell RCIP for SphericalLens3D."""
        self._mode = "lens_rke_rcip"
        self._lens_backend = _AxisymmetricLensRKERecipBackend(
            lens,
            pde=self.spec.family,
            param=self.spec.param,
            n_phi=self.config.n_phi,
            p_u=self.config.p_u,
            n_sub=self.config.n_sub,
        )

    def _init_ridge_rke_rcip(self, ridge: VariableDihedralRidge3D) -> None:
        """Assemble hybrid top-L_top + Chebyshev-in-(theta, log gamma) RKE-RCIP."""
        self._mode = "ridge_cheb_rke_rcip"
        self._ridge_op = build_3d_ridge_chebyshev_rcip_operator(
            ridge,
            pde=self.spec.family,
            param=self.spec.param,
            n_phi=self.config.n_phi,
            p_u=self.config.p_u,
            n_sub=self.config.n_sub,
            l_top=self.config.l_top,
            m_theta=self.config.m_theta,
            m_gamma=self.config.m_gamma,
            residual_correction=True,
            include_unwind=True,
            cheb_table=self._cheb_table,
        )

    def _init_vertex_rke_rcip(
        self, dom: HardenedVertexDomain3D | RecursiveVertexDomain3D
    ) -> None:
        """Register two-stage edge-first + nested RKE vertex-shell RCIP domain."""
        self._mode = "vertex_rke_rcip"
        self._vertex_hdom = _ensure_hardened_vertex_domain(dom)

    @property
    def active_backend(self) -> str:
        """Return the internal unified BBQ backend selected for this geometry."""
        return self._mode

    def _evaluate_bbq_off_surface(
        self, op: CompressedBBQOperator, targets: np.ndarray, densities: np.ndarray
    ) -> tuple[np.ndarray, int]:
        """Evaluate close & far targets for 1+ densities via shared BBQ core."""
        out, n_balls = _evaluate_off_surface_impl(
            op,
            targets,
            densities,
            order=op._bbq_order,
            return_ball_count=True,
            ball_radius_scale=self.config.ball_radius_scale,
        )
        return out, int(n_balls)

    def _evaluate_smooth_bbq_off_surface(
        self, targets: np.ndarray, densities: np.ndarray
    ) -> tuple[np.ndarray, int]:
        """Evaluate off-surface targets for ``self._bbq_op`` via BBQ local balls."""
        assert self._bbq_op is not None
        return self._evaluate_bbq_off_surface(self._bbq_op, targets, densities)

    def evaluate_smooth_layer_potential(
        self, density: np.ndarray, targets: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray | None, int]:
        """Evaluate a BBQ layer potential on & off surface (scalar or Stokeslet)."""
        if self._bbq_op is None:
            raise RuntimeError(
                "evaluate_smooth_layer_potential requires a patch BBQ operator."
            )
        on_surf = self._bbq_op.evaluate(density)
        if targets is None:
            return on_surf, None, 0
        if self.spec.is_stokeslet:
            off_surf, n_balls = self._bbq_op.evaluate_off_surface(
                targets, density, return_ball_count=True
            )
            return on_surf, off_surf, int(n_balls)
        off_surf, n_balls = self._evaluate_bbq_off_surface(
            self._bbq_op, targets, density
        )
        return on_surf, off_surf, int(n_balls)

    def _normalize_sources_and_targets(
        self,
        sources: Sequence[dict[str, Any] | np.ndarray],
        targets: np.ndarray,
        canonical_interior: np.ndarray | None,
        canonical_near_feature: np.ndarray | None,
    ) -> tuple[
        list[np.ndarray], list[dict[str, Any]], np.ndarray, int, bool, bool, int
    ]:
        """Normalize source dicts/coords and prepend optional canonical targets."""
        src_coords: list[np.ndarray] = []
        src_dicts: list[dict[str, Any]] = []
        for idx, s in enumerate(sources):
            if isinstance(s, dict):
                coord = np.asarray(s["coord"], dtype=np.float64).reshape(3)
                src_coords.append(coord)
                src_dicts.append(dict(s))
            else:
                coord = np.asarray(s, dtype=np.float64).reshape(3)
                src_coords.append(coord)
                src_dicts.append(
                    {
                        "name": f"source_{idx}",
                        "coord": coord,
                        "dist_to_boundary": float("nan"),
                        "dist_over_h": float("nan"),
                    }
                )
        if not src_coords:
            raise ValueError("sources must be non-empty")
        t_rand = np.atleast_2d(np.asarray(targets, dtype=np.float64))
        has_int, has_near = (
            canonical_interior is not None,
            canonical_near_feature is not None,
        )
        prefix = (
            [np.asarray(canonical_interior, dtype=np.float64).reshape(1, 3)]
            if has_int
            else []
        ) + (
            [np.asarray(canonical_near_feature, dtype=np.float64).reshape(1, 3)]
            if has_near
            else []
        )
        all_targets = np.vstack([*prefix, t_rand]) if prefix else t_rand
        return (
            src_coords,
            src_dicts,
            all_targets,
            len(prefix),
            has_int,
            has_near,
            len(t_rand),
        )

    def _assemble_result(
        self,
        *,
        n_coarse: int,
        n_fine: int,
        iters_list: list[int],
        setup_s: float,
        solve_s: float,
        eval_s: float,
        potentials: np.ndarray,
        rel_all: np.ndarray | None,
        offset_rand: int,
        has_int: bool,
        has_near: bool,
        band_labels: Sequence[str] | None,
        n_local_balls: int,
        cost_summary: dict[str, Any],
    ) -> UnifiedBBQResult:
        """Assemble a ``UnifiedBBQResult`` from relative errors and timings."""
        if rel_all is not None:
            err_int = float(np.mean(rel_all[:, 0])) if has_int else None
            err_near = (
                float(np.max(rel_all[:, 1 if has_int else 0])) if has_near else None
            )
            rel_rand = rel_all[:, offset_rand:]
            flat = rel_rand.ravel()
            med_e, p95_e, max_e = (
                float(np.median(flat)),
                float(np.percentile(flat, 95.0)),
                float(np.max(flat)),
            )
            s0_med, s0_max = (
                float(np.median(rel_rand[0])),
                float(np.max(rel_rand[0])),
            )
            bands = _summarize_band_errors(rel_rand, band_labels)
        else:
            rel_rand = None
            err_int = err_near = med_e = p95_e = max_e = s0_med = s0_max = None
            bands = {}
        return UnifiedBBQResult(
            geometry_name=self.classification.geometry_name,
            classification=self.classification,
            kernel=self.spec,
            n_coarse_dofs=n_coarse,
            n_fine_equivalent_dofs=n_fine,
            compression_ratio=float(n_fine) / float(max(n_coarse, 1)),
            gmres_iters=int(max(iters_list)),
            gmres_iters_per_source=tuple(iters_list),
            setup_time_s=setup_s,
            solve_time_s=solve_s,
            eval_time_s=eval_s,
            potentials=potentials,
            rel_errors=rel_rand,
            err_interior=err_int,
            err_near_feature=err_near,
            overall_median_err=med_e,
            overall_p95_err=p95_e,
            overall_max_err=max_e,
            near_0_5h_source_median_err=s0_med,
            near_0_5h_source_max_err=s0_max,
            distance_band_summary=bands,
            n_local_balls=int(n_local_balls),
            cost_summary=cost_summary,
        )

    def _scalar_rel_errors(
        self,
        u_num: np.ndarray,
        src_coords: Sequence[np.ndarray],
        all_targets: np.ndarray,
    ) -> np.ndarray:
        """Compute exact scalar Green's function relative errors."""
        rel_all = np.empty((len(src_coords), len(all_targets)), dtype=np.float64)
        for s_i, xs in enumerate(src_coords):
            u_ex = free_space_green_3d(
                all_targets, xs, pde=self.spec.family, param=self.spec.param
            )
            rel_all[s_i] = np.abs(u_num[s_i] - u_ex) / np.maximum(
                np.abs(u_ex), 1e-30
            )
        return rel_all

    def solve_dirichlet_for_sources(
        self,
        sources: Sequence[dict[str, Any] | np.ndarray],
        targets: np.ndarray,
        *,
        canonical_interior: np.ndarray | None = None,
        canonical_near_feature: np.ndarray | None = None,
        band_labels: Sequence[str] | None = None,
    ) -> UnifiedBBQResult:
        """Solve the interior Dirichlet BIE for exterior point sources."""
        (
            src_coords,
            src_dicts,
            all_targets,
            offset_rand,
            has_int,
            has_near,
            n_rand,
        ) = self._normalize_sources_and_targets(
            sources, targets, canonical_interior, canonical_near_feature
        )
        if self.spec.is_stokeslet:
            return self._solve_stokeslet_dirichlet(
                src_coords,
                src_dicts,
                all_targets,
                offset_rand=offset_rand,
                has_int=has_int,
                has_near=has_near,
                band_labels=band_labels,
            )
        if self._mode == "smooth_bbq":
            return self._solve_smooth_bbq(
                src_coords,
                all_targets,
                offset_rand=offset_rand,
                has_int=has_int,
                has_near=has_near,
                band_labels=band_labels,
            )
        if self._mode == "lens_rke_rcip":
            return self._solve_lens_rke_rcip(
                src_coords,
                all_targets,
                offset_rand=offset_rand,
                has_int=has_int,
                has_near=has_near,
                band_labels=band_labels,
            )
        if self._mode == "ridge_cheb_rke_rcip":
            return self._solve_ridge_cheb_rke_rcip(
                src_coords,
                all_targets,
                offset_rand=offset_rand,
                has_int=has_int,
                has_near=has_near,
                band_labels=band_labels,
            )
        return self._solve_vertex_rke_rcip(
            src_dicts, n_targets_per_band=max(1, n_rand // 4)
        )

    def solve_dirichlet_bvp(
        self,
        source_coord: np.ndarray,
        targets: np.ndarray,
        *,
        canonical_interior: np.ndarray | None = None,
        canonical_near_feature: np.ndarray | None = None,
    ) -> UnifiedBBQResult:
        """Convenience wrapper solving a single-source interior Dirichlet BVP."""
        return self.solve_dirichlet_for_sources(
            [np.asarray(source_coord, dtype=np.float64)],
            targets,
            canonical_interior=canonical_interior,
            canonical_near_feature=canonical_near_feature,
        )

    def _gmres_solve_one(
        self,
        linop: LinearOperator,
        rhs: np.ndarray,
        *,
        rtol: float,
        check_info: bool,
    ) -> tuple[np.ndarray, int]:
        """Run GMRES on one RHS and return ``(solution, iterations)``."""
        cnt = [0]
        sol, info = gmres(
            linop,
            rhs,
            rtol=rtol,
            atol=0.0,
            restart=self.config.gmres_restart,
            maxiter=self.config.gmres_maxiter,
            callback=lambda _r, _c=cnt: _c.__setitem__(0, _c[0] + 1),
            callback_type="pr_norm",
        )
        if check_info and info != 0:
            raise RuntimeError(f"GMRES failed to converge (info={info})")
        return sol, cnt[0]

    def solve_neumann_for_sources(
        self,
        sources: Sequence[dict[str, Any] | np.ndarray],
        targets: np.ndarray,
        *,
        canonical_interior: np.ndarray | None = None,
        canonical_near_feature: np.ndarray | None = None,
        band_labels: Sequence[str] | None = None,
    ) -> UnifiedBBQResult:
        """Solve the 2nd-kind interior Neumann BIE ``(0.5*I + K*) sigma = dn_u``."""
        if self.spec.is_stokeslet:
            raise ValueError(
                "Neumann BVP is defined for scalar PDEs "
                "(laplace, yukawa, helmholtz)."
            )
        src_coords, _, all_targets, offset_rand, has_int, has_near, _ = (
            self._normalize_sources_and_targets(
                sources, targets, canonical_interior, canonical_near_feature
            )
        )
        surf = (
            self._bbq_op.surface
            if self._bbq_op is not None
            else self._to_patch_surface(self.geometry)
        )
        op_dl = (
            self._bbq_op
            if (self._bbq_op is not None and self._bbq_op.spec.is_double)
            else self._make_bbq_op(
                surf, BBQKernelSpec(self.spec.family, "double", self.spec.param)
            )
        )
        if self._sl_bbq_op is None:
            self._sl_bbq_op = self._make_bbq_op(
                surf, BBQKernelSpec(self.spec.family, "single", self.spec.param)
            )
        op_sl = self._sl_bbq_op
        n_tot = surf.n_nodes
        is_c = op_dl.spec.is_complex
        dt = np.complex128 if is_c else np.float64
        w, area = surf.quad_weights, float(np.sum(surf.quad_weights))
        is_lap = self.spec.family == "laplace"
        spec_eval = BBQKernelSpec(self.spec.family, "single", self.spec.param)

        def _matvec(v: np.ndarray) -> np.ndarray:
            res = 0.5 * v + _apply_adjoint_dl_operator(op_dl, v)
            if is_lap:
                res = res + (np.dot(w, v) / area)
            return res

        linop = LinearOperator((n_tot, n_tot), matvec=_matvec, dtype=dt)  # pyright: ignore[reportCallIssue]
        t_s0 = time.perf_counter()
        densities = np.empty((len(src_coords), n_tot), dtype=dt)
        u_bdry_list: list[np.ndarray] = []
        iters_list: list[int] = []
        for s_i, xs in enumerate(src_coords):
            u_b, dudn_b = greens_boundary_data_3d(
                surf.nodes, surf.normals, spec_eval, xs
            )
            u_bdry_list.append(u_b)
            sol, n_it = self._gmres_solve_one(
                linop,
                dudn_b.astype(dt, copy=False),
                rtol=self.config.gmres_tol,
                check_info=True,
            )
            densities[s_i] = sol
            iters_list.append(n_it)
        solve_s = time.perf_counter() - t_s0

        t_e0 = time.perf_counter()
        u_num, n_balls = self._evaluate_bbq_off_surface(
            op_sl, all_targets, densities
        )
        if is_lap:
            for s_i in range(len(src_coords)):
                c0 = float(
                    np.dot(
                        w, np.real(u_bdry_list[s_i] - op_sl.evaluate(densities[s_i]))
                    )
                    / area
                )
                u_num[s_i] += c0
        eval_s = time.perf_counter() - t_e0

        rel_all = self._scalar_rel_errors(u_num, src_coords, all_targets)
        return self._assemble_result(
            n_coarse=n_tot,
            n_fine=n_tot,
            iters_list=iters_list,
            setup_s=self.setup_time_s,
            solve_s=solve_s,
            eval_s=eval_s,
            potentials=u_num[:, offset_rand:],
            rel_all=rel_all,
            offset_rand=offset_rand,
            has_int=has_int,
            has_near=has_near,
            band_labels=band_labels,
            n_local_balls=n_balls,
            cost_summary={
                "bvp_kind": "neumann",
                "mean_gmres_iters": float(np.mean(iters_list)),
                "max_gmres_iters": int(max(iters_list)),
                "n_local_balls": int(n_balls),
            },
        )

    def solve_neumann_bvp(
        self,
        source_coord: np.ndarray,
        targets: np.ndarray,
        *,
        canonical_interior: np.ndarray | None = None,
        canonical_near_feature: np.ndarray | None = None,
    ) -> UnifiedBBQResult:
        """Convenience wrapper solving a single-source interior Neumann BVP."""
        return self.solve_neumann_for_sources(
            [np.asarray(source_coord, dtype=np.float64)],
            targets,
            canonical_interior=canonical_interior,
            canonical_near_feature=canonical_near_feature,
        )

    def _solve_stokeslet_dirichlet(
        self,
        src_coords: Sequence[np.ndarray],
        src_dicts: list[dict[str, Any]],
        all_targets: np.ndarray,
        *,
        offset_rand: int,
        has_int: bool,
        has_near: bool,
        band_labels: Sequence[str] | None,
    ) -> UnifiedBBQResult:
        """Solve 1st-kind 3D Stokeslet interior Dirichlet BVP on any geometry."""
        assert self._bbq_op is not None
        op = self._bbq_op
        surf = op.surface
        n_dofs = 3 * surf.n_nodes
        linop = LinearOperator(
            (n_dofs, n_dofs),
            matvec=lambda v: op.evaluate(v.reshape(surf.n_nodes, 3)).ravel(),
            dtype=np.float64,
        )  # pyright: ignore[reportCallIssue]

        t_s0 = time.perf_counter()
        densities: list[np.ndarray] = []
        forces: list[np.ndarray] = []
        iters_list: list[int] = []
        default_force = np.array([1.0, -0.5, 0.25], dtype=np.float64)
        for s_i, xs in enumerate(src_coords):
            f0 = np.asarray(
                src_dicts[s_i].get("force", default_force), dtype=np.float64
            ).reshape(3)
            forces.append(f0)
            k6 = eval_windowed_kernel(
                surf.nodes[:, None, :] - xs[None, None, :],
                None,
                self.spec,
                part="full",
            )
            rhs = _apply_sym6_vec(k6, f0[None, :])
            sol, n_it = self._gmres_solve_one(
                linop,
                rhs.ravel(),
                rtol=max(self.config.gmres_tol, 1e-10),
                check_info=False,
            )
            densities.append(sol.reshape(surf.n_nodes, 3))
            iters_list.append(n_it)
        solve_s = time.perf_counter() - t_s0

        t_e0 = time.perf_counter()
        u_num = np.empty((len(src_coords), len(all_targets), 3), dtype=np.float64)
        rel_all = np.empty((len(src_coords), len(all_targets)), dtype=np.float64)
        n_balls = 0
        for s_i, (xs, f0, sig) in enumerate(
            zip(src_coords, forces, densities, strict=True)
        ):
            u_i, nb = op.evaluate_off_surface(
                all_targets, sig, return_ball_count=True
            )
            u_num[s_i], n_balls = u_i, max(n_balls, int(nb))
            u_ex = _apply_sym6_vec(
                eval_windowed_kernel(
                    all_targets[:, None, :] - xs[None, None, :],
                    None,
                    self.spec,
                    part="full",
                ),
                f0[None, :],
            )
            rel_all[s_i] = np.linalg.norm(u_i - u_ex, axis=-1) / np.maximum(
                np.linalg.norm(u_ex, axis=-1), 1e-30
            )
        eval_s = time.perf_counter() - t_e0

        return self._assemble_result(
            n_coarse=n_dofs,
            n_fine=n_dofs,
            iters_list=iters_list,
            setup_s=self.setup_time_s,
            solve_s=solve_s,
            eval_s=eval_s,
            potentials=u_num[:, offset_rand:, :],
            rel_all=rel_all,
            offset_rand=offset_rand,
            has_int=has_int,
            has_near=has_near,
            band_labels=band_labels,
            n_local_balls=n_balls,
            cost_summary={
                "mode": self._mode,
                "mean_gmres_iters": float(np.mean(iters_list)),
                "max_gmres_iters": int(max(iters_list)),
                "n_local_balls": int(n_balls),
            },
        )

    def _solve_smooth_bbq(
        self,
        src_coords: Sequence[np.ndarray],
        all_targets: np.ndarray,
        *,
        offset_rand: int,
        has_int: bool,
        has_near: bool,
        band_labels: Sequence[str] | None,
    ) -> UnifiedBBQResult:
        """Execute smooth single-level BBQ + two-level preconditioned GMRES."""
        assert self._bbq_op is not None and self._bie_op is not None
        surf = self._bbq_op.surface
        spec_eval = BBQKernelSpec(self.spec.family, "single", self.spec.param)
        dt = np.complex128 if self._bie_op.is_complex else np.float64
        t_s0 = time.perf_counter()
        densities = np.empty((len(src_coords), surf.n_nodes), dtype=dt)
        iters_list, matvecs_list = [], []
        for s_i, xs in enumerate(src_coords):
            rhs, _ = greens_boundary_data_3d(surf.nodes, surf.normals, spec_eval, xs)
            res = solve_surface_bie_gmres(
                self._bie_op,
                rhs,
                preconditioner=self._precond,
                tol=self.config.gmres_tol,
                restart=self.config.gmres_restart,
                maxiter=self.config.gmres_maxiter,
            )
            densities[s_i] = res.solution
            iters_list.append(int(res.n_iterations))
            matvecs_list.append(int(res.n_matvecs))
        solve_s = time.perf_counter() - t_s0

        t_e0 = time.perf_counter()
        u_num, n_balls = self._evaluate_bbq_off_surface(
            self._bbq_op, all_targets, densities
        )
        eval_s = time.perf_counter() - t_e0
        m = self._bbq_op.cost_metrics
        return self._assemble_result(
            n_coarse=surf.n_nodes,
            n_fine=surf.n_nodes,
            iters_list=iters_list,
            setup_s=self.setup_time_s,
            solve_s=solve_s,
            eval_s=eval_s,
            potentials=u_num[:, offset_rand:],
            rel_all=self._scalar_rel_errors(u_num, src_coords, all_targets),
            offset_rand=offset_rand,
            has_int=has_int,
            has_near=has_near,
            band_labels=band_labels,
            n_local_balls=n_balls,
            cost_summary={
                "preconditioned": self._precond is not None,
                "q_coarse": self.config.q_coarse if self._precond is not None else 0,
                "mean_gmres_iters": float(np.mean(iters_list)),
                "max_gmres_iters": int(max(iters_list)),
                "total_matvecs": int(sum(matvecs_list)),
                "near_apply_flops": int(m.near_apply_flops),
                "far_apply_flops": int(m.far_apply_flops),
                "total_apply_flops": int(m.total_apply_flops),
                "total_setup_flops": int(m.total_setup_flops),
                "mean_block_rank": float(m.mean_rank),
                "n_local_balls": int(n_balls),
                "bbq_order": int(self._bbq_op._bbq_order),
            },
        )

    def _solve_lens_rke_rcip(
        self,
        src_coords: Sequence[np.ndarray],
        all_targets: np.ndarray,
        *,
        offset_rand: int,
        has_int: bool,
        has_near: bool,
        band_labels: Sequence[str] | None,
    ) -> UnifiedBBQResult:
        """Execute nested RKE-shell RCIP on SphericalLens3D."""
        assert self._lens_backend is not None
        be = self._lens_backend
        u_num, iters_list, solve_s, eval_s = be.solve_and_evaluate(
            src_coords, all_targets, rtol=self.config.gmres_tol
        )
        comp = float(be.n_fine) / float(be.n_coarse)
        f_sc, n_m, mean_it = (
            (8.0 if self.spec.family == "helmholtz" else 2.0),
            be.n_phi // 2 + 1,
            float(np.mean(iters_list)),
        )
        setup_fl = float(
            n_m * max(be.n_sub - 1, 1) * f_sc * (14.0 * (2 * be.n_sh) ** 3)
        )
        solve_fl = float(n_m * mean_it * f_sc * (be.n_c_mode**2))
        fine_fl = float(f_sc * (be.n_fine**2))
        return self._assemble_result(
            n_coarse=be.n_coarse,
            n_fine=be.n_fine,
            iters_list=iters_list,
            setup_s=self.setup_time_s,
            solve_s=solve_s,
            eval_s=eval_s,
            potentials=u_num[:, offset_rand:],
            rel_all=self._scalar_rel_errors(u_num, src_coords, all_targets),
            offset_rand=offset_rand,
            has_int=has_int,
            has_near=has_near,
            band_labels=band_labels,
            n_local_balls=0,
            cost_summary={
                "mode": "axisymmetric_nested_rke_rcip",
                "n_phi": be.n_phi,
                "p_u": be.p_u,
                "n_sub": be.n_sub,
                "compression_ratio": comp,
                "flops_reduction": comp * comp,
                "mean_gmres_iters": mean_it,
                "max_gmres_iters": int(max(iters_list)),
                "setup_equiv_fine_matvecs": setup_fl / fine_fl,
                "solve_equiv_fine_matvecs": solve_fl / fine_fl,
                "total_cost_in_equiv_fine_matvecs": (setup_fl + solve_fl) / fine_fl,
            },
        )

    def _solve_ridge_cheb_rke_rcip(
        self,
        src_coords: Sequence[np.ndarray],
        all_targets: np.ndarray,
        *,
        offset_rand: int,
        has_int: bool,
        has_near: bool,
        band_labels: Sequence[str] | None,
    ) -> UnifiedBBQResult:
        """Execute hybrid top-L_top + Chebyshev-in-(theta, log gamma) RKE-RCIP."""
        assert self._ridge_op is not None
        op = self._ridge_op
        t0 = time.perf_counter()
        results = op.solve_for_sources(
            src_coords,
            near_edge_distance=1e-5,
            rtol=self.config.gmres_tol,
            extra_targets=all_targets,
        )
        total_se = time.perf_counter() - t0
        solve_s = float(sum(r.solve_time_s for r in results))
        iters_list = [int(r.gmres_iters) for r in results]
        rel_all = np.vstack(
            [np.asarray(r.extra_target_errors, dtype=np.float64) for r in results]
        )
        pots = np.vstack(
            [
                free_space_green_3d(
                    all_targets[offset_rand:],
                    xs,
                    pde=self.spec.family,
                    param=self.spec.param,
                )
                for xs in src_coords
            ]
        )
        cost = compute_ridge_equivalent_fine_matvecs(
            mode="chebyshev_hybrid",
            n_phi=op.n_phi,
            p_u=op.p_u,
            n_sub=op.n_sub,
            gmres_iters=round(float(np.mean(iters_list))),
            pde=self.spec.family,
            n_cap=len(op.caps_u),
            l_top=op.l_top,
            m_theta=op.m_theta,
            m_gamma=op.m_gamma,
            use_doubling=True,
            include_unwind_setup=False,
        )
        return self._assemble_result(
            n_coarse=int(cost["n_coarse"]),
            n_fine=int(cost["n_fine"]),
            iters_list=iters_list,
            setup_s=self.setup_time_s,
            solve_s=solve_s,
            eval_s=max(total_se - solve_s, 0.0),
            potentials=pots,
            rel_all=rel_all,
            offset_rand=offset_rand,
            has_int=has_int,
            has_near=has_near,
            band_labels=band_labels,
            n_local_balls=0,
            cost_summary={
                "mode": "chebyshev_hybrid_rke_rcip",
                "n_phi": op.n_phi,
                "p_u": op.p_u,
                "n_sub": op.n_sub,
                "l_top": op.l_top,
                "chebyshev_nodes": [op.m_theta, op.m_gamma],
                "compression_ratio": float(cost["compression_ratio"]),
                "mean_gmres_iters": float(np.mean(iters_list)),
                "max_gmres_iters": int(max(iters_list)),
                "setup_equiv_fine_matvecs": float(cost["setup_equiv_fine_matvecs"]),
                "solve_equiv_fine_matvecs": float(cost["solve_equiv_fine_matvecs"]),
                "total_cost_in_equiv_fine_matvecs": float(
                    cost["total_cost_in_equiv_fine_matvecs"]
                ),
                "canonical_ridge_interior_mean": float(
                    np.mean([r.err_interior for r in results])
                ),
                "canonical_ridge_near_edge_max": float(
                    np.max([r.err_near_edge for r in results])
                ),
            },
        )

    def _solve_vertex_rke_rcip(
        self, src_dicts: list[dict[str, Any]], *, n_targets_per_band: int
    ) -> UnifiedBBQResult:
        """Execute two-stage edge-first + nested RKE vertex-shell RCIP."""
        assert self._vertex_hdom is not None
        res = solve_hardened_3d_vertex_rcip(
            self._vertex_hdom,
            pde=self.spec.family,
            param=self.spec.param,
            p_shell=self.config.p_shell,
            p_core=self.config.p_core,
            n_sub=self.config.n_sub,
            use_doubling=self.config.use_doubling,
            reuse_congruent_clusters=self.config.reuse_congruent_clusters,
            sources=src_dicts,
            n_targets_per_band=n_targets_per_band,
            rtol=self.config.gmres_tol,
        )
        iters_list = [int(s["gmres_iters"]) for s in res.per_source_summary]
        comp = float(res.cost.n_fine) / float(max(res.cost.n_outer_shell, 1))
        return UnifiedBBQResult(
            geometry_name=self.classification.geometry_name,
            classification=self.classification,
            kernel=self.spec,
            n_coarse_dofs=res.cost.n_outer_shell,
            n_fine_equivalent_dofs=res.cost.n_fine,
            compression_ratio=comp,
            gmres_iters=int(max(iters_list)),
            gmres_iters_per_source=tuple(iters_list),
            setup_time_s=res.total_setup_time_s,
            solve_time_s=res.total_solve_time_s,
            eval_time_s=res.eval_time_s,
            potentials=np.empty((res.n_sources, 0), dtype=np.float64),
            rel_errors=None,
            err_interior=res.err_interior_mean,
            err_near_feature=res.err_near_vertex_max,
            overall_median_err=res.overall_median_err,
            overall_p95_err=res.overall_p95_err,
            overall_max_err=res.overall_max_err,
            near_0_5h_source_median_err=res.near_0_5h_source_median_err,
            near_0_5h_source_max_err=res.near_0_5h_source_max_err,
            distance_band_summary=res.distance_band_summary,
            n_local_balls=0,
            cost_summary={
                "mode": "two_stage_vertex_rke_rcip",
                "p_shell": res.p_shell,
                "p_core": res.p_core,
                "n_sub": res.n_sub,
                "n_doubled_levels": res.n_doubled_levels,
                "n_outer_shell": res.cost.n_outer_shell,
                "n_fine": res.cost.n_fine,
                "compression_ratio": comp,
                "mean_gmres_iters": float(np.mean(iters_list)),
                "max_gmres_iters": int(max(iters_list)),
                "equiv_fine_matvecs_setup": float(
                    res.cost.equiv_fine_matvecs_setup_only
                ),
                "equiv_fine_matvecs_solve_per_rhs": float(
                    res.cost.equiv_fine_matvecs_solve_per_rhs
                ),
                "equiv_fine_matvecs_single_rhs": float(
                    res.cost.equiv_fine_matvecs_single_rhs
                ),
                "equiv_fine_matvecs_amortized_per_rhs": float(
                    res.cost.equiv_fine_matvecs_amortized_per_rhs
                ),
                "n_sources": res.n_sources,
                "n_random_targets": res.n_random_targets,
                "total_evaluations": res.n_sources * res.n_random_targets,
            },
        )
