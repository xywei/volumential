# SPDX-License-Identifier: MIT
"""Unified BBQ (Ball + RKE) solver across smooth, edge, and vertex 3D domains."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from volumential.fmm.compressed_bbq import (
    BBQKernelSpec,
    CompressedBBQConfig,
    CompressedBBQOperator,
    IntrinsicPatchSurface,
    _sinh_1d_rule,
    closest_point_on_patch_batch,
    eval_bbq_outgoing_and_grad,
    eval_bbq_regular_basis,
    eval_intrinsic_patch_chart,
    eval_windowed_kernel,
    greens_boundary_data_3d,
    lagrange_1d_val_deriv,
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
from volumential.fmm.unified_bbq._classification import (
    classify_surface_features,
)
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
)
from volumential.fmm.unified_bbq._sampling import (
    _ensure_hardened_vertex_domain,
)
from volumential.fmm.vertex_rcip_hardening import (
    HardenedVertexDomain3D,
    solve_hardened_3d_vertex_rcip,
)


class UnifiedBBQSurfaceSolver:
    """Unified BBQ (Ball + RKE) solver across smooth, edge, and vertex 3D surfaces.

    Automatically classifies the input geometry via
    :func:`classify_surface_features` and dispatches to:

    - **Smooth surfaces**: single-level
      :class:`~volumential.fmm.compressed_bbq.CompressedBBQOperator` +
      :class:`~volumential.fmm.fast_surface_bie.CompiledSurfaceBIEOperator` +
      optional
      :class:`~volumential.fmm.fast_surface_bie.TwoLevelCoarseBIEPreconditioner`
      + analytic :math:`O(p^2)` local-ball off-surface evaluation.
    - **Curved sharp edges & variable-dihedral ridges**: nested dyadic RKE
      shells + recursive Schur/Redheffer RCIP (or hybrid
      top-:math:`L_{\\mathrm{top}}` + Chebyshev-in-:math:`(\\theta, \\log \\gamma)`
      RCIP) coupled into the coarse BIE system + unwound close evaluation.
    - **3D vertices & corners**: two-stage edge-first + nested RKE vertex-shell
      RCIP + Redheffer binary doubling + composite polar-``sinh`` close
      evaluation.

    Parameters
    ----------
    geometry:
        Any supported 3D surface geometry
        (:class:`~volumential.fmm.compressed_bbq.IntrinsicPatchSurface`,
        :class:`~volumential.fmm.recursive_3d_rcip.SphericalLens3D`,
        :class:`~volumential.fmm.recursive_3d_rcip.VariableDihedralRidge3D`,
        :class:`~volumential.fmm.vertex_rcip_hardening.HardenedVertexDomain3D`,
        or :class:`~volumential.fmm.recursive_3d_rcip.RecursiveVertexDomain3D`).
    config:
        Optional :class:`UnifiedBBQConfig`.
    cheb_table:
        Optional precomputed
        :class:`~volumential.fmm.recursive_3d_rcip.ChebyshevWedgeRCIPTable`
        reused across PDEs on variable-dihedral ridges.
    """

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

        # Backend slots (exactly one path populated per solver instance)
        self._mode: Literal[
            "smooth_bbq",
            "lens_rke_rcip",
            "ridge_cheb_rke_rcip",
            "vertex_rke_rcip",
        ]
        self._bbq_op: CompressedBBQOperator | None = None
        self._bie_op: CompiledSurfaceBIEOperator | None = None
        self._precond: TwoLevelCoarseBIEPreconditioner | None = None
        self._lens_backend: _AxisymmetricLensRKERecipBackend | None = None
        self._ridge_op: RidgeChebyshevRCIPOperator | None = None
        self._vertex_hdom: HardenedVertexDomain3D | None = None
        self.setup_time_s: float = 0.0

        t0 = time.perf_counter()
        if isinstance(geometry, IntrinsicPatchSurface):
            analytic = _PATCH_ANALYTIC_REGISTRY.get(id(geometry))
            if (
                self.classification.dominant_class == "smooth"
                or self.config.allow_unrefined_bbq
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
        elif isinstance(
            geometry, (HardenedVertexDomain3D, RecursiveVertexDomain3D)
        ):
            self._init_vertex_rke_rcip(geometry)
        else:
            raise TypeError(
                f"Unsupported geometry type: {type(geometry).__name__}"
            )
        self.setup_time_s = time.perf_counter() - t0

    def _init_smooth_bbq(self, surface: IntrinsicPatchSurface) -> None:
        """Assemble single-level CompressedBBQ and optional coarse preconditioner."""
        self._mode = "smooth_bbq"
        p_ord = (
            int(self.config.bbq_order)
            if self.config.bbq_order is not None
            else (20 if self.config.tol <= 1e-9 else 16)
        )
        bbq_cfg = CompressedBBQConfig(
            kernel=self.spec,
            tol=self.config.tol,
            windowed_dmk=False,
            bbq_order=p_ord,
        )
        self._bbq_op = CompressedBBQOperator(surface, bbq_cfg)

        if not self.spec.is_stokeslet and self.spec.is_double:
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
        if self.spec.is_stokeslet:
            raise ValueError(
                "Stokeslet is supported on smooth surfaces only; "
                "use laplace, yukawa, or helmholtz on sharp-edge geometries."
            )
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
        if self.spec.is_stokeslet:
            raise ValueError(
                "Stokeslet is supported on smooth surfaces only; "
                "use laplace, yukawa, or helmholtz on curved ridges."
            )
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
        if self.spec.is_stokeslet:
            raise ValueError(
                "Stokeslet is supported on smooth surfaces only; "
                "use laplace, yukawa, or helmholtz on 3D vertex domains."
            )
        self._mode = "vertex_rke_rcip"
        self._vertex_hdom = _ensure_hardened_vertex_domain(dom)

    @property
    def active_backend(self) -> str:
        """Return the internal unified BBQ backend selected for this geometry."""
        return self._mode

    def _evaluate_smooth_bbq_off_surface(
        self,
        targets: np.ndarray,
        densities: np.ndarray,
    ) -> tuple[np.ndarray, int]:
        """Evaluate close & far targets for 1 or many smooth densities via BBQ balls.

        Uses tangent analytic local-ball expansions with radius bounded by
        ``config.ball_radius_scale * h_local`` so even near-boundary ``0.5 h``
        sources converge exponentially inside every ball.
        """
        assert self._bbq_op is not None
        op = self._bbq_op
        surf = op.surface
        t_arr = np.atleast_2d(np.asarray(targets, dtype=np.float64))
        d_arr = np.asarray(densities)
        single_rhs = d_arr.ndim == 1
        if single_rhs:
            d_arr = d_arr[None, :]
        n_rhs = d_arr.shape[0]
        m_t = len(t_arr)
        is_cplx = op.spec.is_complex or bool(np.iscomplexobj(d_arr))
        dt = np.complex128 if is_cplx else np.float64
        out = np.zeros((n_rhs, m_t), dtype=dt)
        if m_t == 0:
            return (out[0] if single_rhs else out), 0

        c_dists = np.linalg.norm(
            t_arr[:, None, :] - surf.panel_centers[None, :, :], axis=-1
        )
        lb_dists = c_dists - surf.panel_radii[None, :]
        # Targets strictly beyond 0.60 * h are evaluated accurately by smooth
        # nodal quadrature (when q >= 10) or upsampled quadrature (q < 10).
        near_thresh = (
            0.55 * surf.max_panel_h
            if surf.quad_order >= 10
            else 0.75 * surf.max_panel_h
        )
        is_close = np.min(lb_dists, axis=1) <= near_thresh
        far_ids = np.flatnonzero(~is_close)
        close_ids = np.flatnonzero(is_close)

        # 1. Far targets: shared smooth nodal quadrature matrix across all RHS
        if len(far_ids) > 0:
            k_f = eval_windowed_kernel(
                t_arr[far_ids, None, :] - surf.nodes[None, :, :],
                surf.normals[None, :, :] if op.spec.is_double else None,
                op.spec,
                part="full",
            )
            sw = d_arr.astype(dt, copy=False) * surf.quad_weights[None, :]
            out[:, far_ids] = sw @ k_f.T

        # 2. Close targets: Analytic BBQ local-ball covering
        n_balls = 0
        if len(close_ids) > 0:
            n_cl = len(close_ids)
            x_star = np.empty((n_cl, 3), dtype=np.float64)
            n_star = np.empty((n_cl, 3), dtype=np.float64)
            dist_arr = np.full(n_cl, float("inf"), dtype=np.float64)
            side_arr = np.ones(n_cl, dtype=np.float64)
            h_loc_arr = np.empty(n_cl, dtype=np.float64)

            for loc_i, tid in enumerate(close_ids):
                xt = t_arr[tid : tid + 1]
                cand_p = np.argsort(lb_dists[tid])[: min(5, surf.n_panels)]
                for pid_np in cand_p:
                    pid = int(pid_np)
                    u_s, v_s, d_s, _ = closest_point_on_patch_batch(
                        xt, surf.panel_nodes[pid], surf.gl_x
                    )
                    if float(d_s[0]) < dist_arr[loc_i]:
                        pt_s, nr_s, _ = eval_intrinsic_patch_chart(
                            surf.panel_nodes[pid], surf.gl_x, u_s, v_s
                        )
                        dist_arr[loc_i] = float(d_s[0])
                        x_star[loc_i] = pt_s[0]
                        n_star[loc_i] = nr_s[0]
                        h_loc_arr[loc_i] = float(surf.panel_widths[pid])
                        dot_sn = float(np.dot(t_arr[tid] - pt_s[0], nr_s[0]))
                        side_arr[loc_i] = -1.0 if dot_sn < 0.0 else 1.0

            uncovered = np.ones(n_cl, dtype=bool)
            order_idx = np.argsort(dist_arr)
            p_ord = op._bbq_order
            rad_cap_scale = self.config.ball_radius_scale

            for seed in order_idx:
                if not uncovered[seed]:
                    continue
                x_st = x_star[seed]
                n_st = n_star[seed]
                side = float(side_arr[seed])
                safe_r = op._safe_ball_radius(
                    x_st, n_st, side, float(h_loc_arr[seed])
                )
                # Keep ball radius bounded by rad_cap_scale * h while covering seed
                d_seed = float(dist_arr[seed])
                rad_target = max(
                    rad_cap_scale * float(h_loc_arr[seed]), 0.65 * d_seed
                )
                rad = min(safe_r, rad_target)
                rad = max(rad, 0.05 * float(h_loc_arr[seed]))
                # Ensure seed itself sits strictly inside the ball
                if d_seed > 1.85 * rad:
                    rad = min(safe_r, 0.65 * d_seed)
                center = x_st + side * rad * n_st

                rem_idx = np.flatnonzero(uncovered)
                d_to_c = np.linalg.norm(
                    t_arr[close_ids[rem_idx]] - center[None, :], axis=-1
                )
                same_side = side_arr[rem_idx] == side
                in_ball = same_side & (d_to_c <= 0.9999999 * rad)
                covered_local = rem_idx[in_ball]
                if seed not in covered_local:
                    covered_local = np.append(covered_local, seed)

                t_cov = t_arr[close_ids[covered_local]]
                n_balls += 1
                out[:, close_ids[covered_local]] = self._eval_local_ball_batch(
                    center, rad, d_arr, t_cov, order=p_ord
                )
                uncovered[covered_local] = False

        return (out[0] if single_rhs else out), n_balls

    def _eval_local_ball_batch(
        self,
        center: np.ndarray,
        radius: float,
        densities: np.ndarray,
        targets: np.ndarray,
        *,
        order: int,
    ) -> np.ndarray:
        """Build one analytic local ball and evaluate all RHS densities at once."""
        assert self._bbq_op is not None
        op = self._bbq_op
        surf = op.surface
        n_p = surf.n_panels
        n_b = surf.n_b
        q = surf.quad_order
        n_rhs = densities.shape[0]
        c_pt = np.asarray(center, dtype=np.float64).reshape(3)

        c_dists = np.linalg.norm(surf.panel_centers - c_pt[None, :], axis=-1)
        # Compute accurate nodal distance from c_pt to each panel so only
        # genuinely close panels receive dense sinh quadrature.
        node_dists = np.min(
            np.linalg.norm(surf.panel_nodes - c_pt[None, None, :], axis=-1),
            axis=1,
        )
        very_near_mask = node_dists <= max(2.2 * radius, 0.55 * surf.mean_panel_h)
        mid_mask = (~very_near_mask) & (
            (node_dists <= max(4.0 * radius, 1.2 * surf.mean_panel_h))
            | (c_dists <= (1.8 * surf.panel_radii + 2.5 * radius))
        )
        very_near_ids = np.flatnonzero(very_near_mask)
        mid_ids = np.flatnonzero(mid_mask)
        far_ids = np.flatnonzero(~(very_near_mask | mid_mask))

        y_parts: list[np.ndarray] = []
        n_parts: list[np.ndarray] = []
        w_parts: list[np.ndarray] = []
        d_parts: list[np.ndarray] = []

        # 1. Closest patches: sinh-graded GL centered at closest parameter (u0, v0)
        n_sinh_b = 20 if order >= 18 else (16 if op.config.tol <= 5e-8 else 14)
        pw_b = 1.0 if order >= 18 else (1.1 if op.config.tol <= 5e-8 else 1.4)
        d_grid = densities.reshape(n_rhs, n_p, q, q)
        for pid_np in very_near_ids:
            pid = int(pid_np)
            pts_p = surf.panel_nodes[pid]
            u_c, v_c, _, delta_c = closest_point_on_patch_batch(
                c_pt[None, :], pts_p, surf.gl_x
            )
            d_ref = max(float(delta_c[0]), 0.12)
            u_q, wu_q = _sinh_1d_rule(
                float(u_c[0]), d_ref, n_pts=n_sinh_b, panel_width=pw_b
            )
            v_q, wv_q = _sinh_1d_rule(
                float(v_c[0]), d_ref, n_pts=n_sinh_b, panel_width=pw_b
            )
            lu_q, du_q = lagrange_1d_val_deriv(surf.gl_x, u_q)
            lv_q, dv_q = lagrange_1d_val_deriv(surf.gl_x, v_q)
            nu_q = len(u_q)
            y_mat_p = np.ascontiguousarray(pts_p.reshape(q, q * 3))
            tl = (lu_q @ y_mat_p).reshape(nu_q, q, 3).transpose(0, 2, 1)
            tdu = (du_q @ y_mat_p).reshape(nu_q, q, 3).transpose(0, 2, 1)
            yp_2d = (tl @ lv_q.T).transpose(0, 2, 1)
            dyu = (tdu @ lv_q.T).transpose(0, 2, 1)
            dyv = (tl @ dv_q.T).transpose(0, 2, 1)
            cr = np.cross(dyu, dyv)
            jac = np.linalg.norm(cr, axis=-1)
            nrm = cr / np.maximum(jac[..., None], 1e-30)
            y_parts.append(yp_2d.reshape(-1, 3))
            n_parts.append(nrm.reshape(-1, 3))
            w_parts.append((jac * (wu_q[:, None] * wv_q[None, :])).ravel())
            # Batched separable 2D interpolation for all n_rhs densities at once
            sp_all = d_grid[:, pid, :, :]  # (n_rhs, q, q)
            ds_all = np.matmul(np.matmul(lu_q, sp_all), lv_q.T)
            d_parts.append(ds_all.reshape(n_rhs, -1).T)

        # 2. Mid-range patches: shared smooth upsampled patch quadrature
        if len(mid_ids) > 0:
            op._ensure_off_surface_upsampling()
            assert op._bbq_up_nodes is not None
            assert op._bbq_up_normals is not None
            assert op._bbq_up_weights is not None
            y_parts.append(op._bbq_up_nodes[mid_ids].reshape(-1, 3))
            n_parts.append(op._bbq_up_normals[mid_ids].reshape(-1, 3))
            w_parts.append(op._bbq_up_weights[mid_ids].reshape(-1))
            d_up_cols = [
                op._upsample_density(densities[r_i])[mid_ids].reshape(-1)
                for r_i in range(n_rhs)
            ]
            d_parts.append(np.column_stack(d_up_cols))

        # 3. Far patches: native nodal quadrature
        if len(far_ids) > 0:
            y_parts.append(surf.panel_nodes[far_ids].reshape(-1, 3))
            n_parts.append(surf.panel_normals[far_ids].reshape(-1, 3))
            w_parts.append(surf.panel_weights[far_ids].reshape(-1))
            d_far = densities.reshape(n_rhs, n_p, n_b)[:, far_ids, :]
            d_parts.append(d_far.reshape(n_rhs, -1).T)

        y_src = np.vstack(y_parts)
        n_src = np.vstack(n_parts)
        w_src = np.concatenate(w_parts)
        d_src_mat = np.vstack(d_parts)  # (N_quad, n_rhs)

        ymc = y_src - c_pt[None, :]
        o_val, o_grad = eval_bbq_outgoing_and_grad(
            ymc,
            radius,
            order,
            family=op.spec.family,
            param=op.spec.param,
        )
        if op.spec.is_double:
            dn_o = np.sum(o_grad * n_src[:, None, :], axis=-1)
            coeffs = dn_o.T @ (d_src_mat * w_src[:, None])
        else:
            coeffs = o_val.T @ (d_src_mat * w_src[:, None])

        b_val, _ = eval_bbq_regular_basis(
            targets - c_pt[None, :],
            radius,
            order,
            family=op.spec.family,
            param=op.spec.param,
        )
        return (b_val @ coeffs).T

    def evaluate_smooth_layer_potential(
        self,
        density: np.ndarray,
        targets: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, int]:
        """Evaluate a smooth single-level BBQ layer potential on & off surface.

        Supports Laplace, Yukawa, Helmholtz, and 3D vector Stokeslet on smooth
        :class:`~volumential.fmm.compressed_bbq.IntrinsicPatchSurface` meshes.

        Parameters
        ----------
        density:
            Surface density of shape ``(n_nodes,)`` for scalar kernels or
            ``(n_nodes, 3)`` for 3D Stokeslet.
        targets:
            Optional ``(M, 3)`` array of off-surface evaluation targets.

        Returns
        -------
        tuple
            ``(on_surface_potential, off_surface_potential, n_local_balls)``.
        """
        if self._bbq_op is None:
            raise RuntimeError(
                "evaluate_smooth_layer_potential is only available on smooth "
                "IntrinsicPatchSurface solvers."
            )
        on_surf = self._bbq_op.evaluate(density)
        if targets is None:
            return on_surf, None, 0
        if self.spec.is_stokeslet:
            off_surf, n_balls = self._bbq_op.evaluate_off_surface(
                targets, density, return_ball_count=True
            )
            return on_surf, off_surf, int(n_balls)
        off_surf, n_balls = self._evaluate_smooth_bbq_off_surface(
            targets, density
        )
        return on_surf, off_surf, int(n_balls)

    def solve_dirichlet_for_sources(
        self,
        sources: Sequence[dict[str, Any] | np.ndarray],
        targets: np.ndarray,
        *,
        canonical_interior: np.ndarray | None = None,
        canonical_near_feature: np.ndarray | None = None,
        band_labels: Sequence[str] | None = None,
    ) -> UnifiedBBQResult:
        """Solve the interior Dirichlet BIE for one or more exterior point sources.

        Evaluates exact reference fields :math:`G(x, x_{\\mathrm{src}})` at all
        targets, reporting true median, 95th percentile, worst-case maximum,
        per-distance-band errors, and explicit counted work.

        Parameters
        ----------
        sources:
            Sequence of exterior 3D source coordinates or dicts containing
            ``"coord"``.
        targets:
            ``(M, 3)`` array of interior target points.
        canonical_interior:
            Optional canonical deep-interior check point ``(3,)``.
        canonical_near_feature:
            Optional canonical near-surface/edge/vertex check point ``(3,)``.
        band_labels:
            Optional sequence of length ``M`` assigning each target to a
            distance band name for per-band reporting.

        Returns
        -------
        UnifiedBBQResult
            Unified solve & off-surface evaluation result.
        """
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

        n_src = len(src_coords)
        if n_src == 0:
            raise ValueError("sources must be non-empty")

        t_rand = np.atleast_2d(np.asarray(targets, dtype=np.float64))
        n_rand = len(t_rand)
        prefix_pts: list[np.ndarray] = []
        has_int = canonical_interior is not None
        has_near = canonical_near_feature is not None
        if has_int:
            prefix_pts.append(
                np.asarray(canonical_interior, dtype=np.float64).reshape(1, 3)
            )
        if has_near:
            prefix_pts.append(
                np.asarray(canonical_near_feature, dtype=np.float64).reshape(1, 3)
            )
        all_targets = (
            np.vstack([*prefix_pts, t_rand]) if prefix_pts else t_rand
        )
        offset_rand = len(prefix_pts)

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
            src_dicts,
            n_targets_per_band=max(1, n_rand // 4),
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

    def _finalize_errors(
        self,
        u_num: np.ndarray,
        src_coords: Sequence[np.ndarray],
        all_targets: np.ndarray,
        *,
        offset_rand: int,
        has_int: bool,
        has_near: bool,
        band_labels: Sequence[str] | None,
    ) -> tuple[
        np.ndarray,
        float | None,
        float | None,
        float,
        float,
        float,
        float,
        float,
        dict[str, dict[str, float]],
    ]:
        """Compute exact relative errors and summary statistics across sources."""
        n_src = len(src_coords)
        rel_all = np.empty((n_src, len(all_targets)), dtype=np.float64)
        for s_i, xs in enumerate(src_coords):
            u_ex = free_space_green_3d(
                all_targets, xs, pde=self.spec.family, param=self.spec.param
            )
            rel_all[s_i] = np.abs(u_num[s_i] - u_ex) / np.maximum(
                np.abs(u_ex), 1e-30
            )

        err_int = float(np.mean(rel_all[:, 0])) if has_int else None
        idx_near = 1 if has_int else 0
        err_near = float(np.max(rel_all[:, idx_near])) if has_near else None

        rel_rand = rel_all[:, offset_rand:]
        flat = rel_rand.ravel()
        return (
            rel_rand,
            err_int,
            err_near,
            float(np.median(flat)),
            float(np.percentile(flat, 95.0)),
            float(np.max(flat)),
            float(np.median(rel_rand[0])),
            float(np.max(rel_rand[0])),
            _summarize_band_errors(rel_rand, band_labels),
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
        assert self._bbq_op is not None
        assert self._bie_op is not None
        surf = self._bbq_op.surface
        spec_eval = BBQKernelSpec(self.spec.family, "single", self.spec.param)
        is_cplx = self._bie_op.is_complex
        dt = np.complex128 if is_cplx else np.float64

        t_s0 = time.perf_counter()
        densities = np.empty((len(src_coords), surf.n_nodes), dtype=dt)
        iters_list: list[int] = []
        matvecs_list: list[int] = []
        for s_i, xs in enumerate(src_coords):
            rhs, _ = greens_boundary_data_3d(
                surf.nodes, surf.normals, spec_eval, xs
            )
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
        solve_time_s = time.perf_counter() - t_s0

        t_e0 = time.perf_counter()
        u_num, n_balls = self._evaluate_smooth_bbq_off_surface(
            all_targets, densities
        )
        eval_time_s = time.perf_counter() - t_e0

        (
            rel_rand,
            err_int,
            err_near,
            med_err,
            p95_err,
            max_err,
            s0_med,
            s0_max,
            bands,
        ) = self._finalize_errors(
            u_num,
            src_coords,
            all_targets,
            offset_rand=offset_rand,
            has_int=has_int,
            has_near=has_near,
            band_labels=band_labels,
        )

        metrics = self._bbq_op.cost_metrics
        cost_summary: dict[str, Any] = {
            "preconditioned": self._precond is not None,
            "q_coarse": self.config.q_coarse if self._precond is not None else 0,
            "mean_gmres_iters": float(np.mean(iters_list)),
            "max_gmres_iters": int(max(iters_list)),
            "total_matvecs": int(sum(matvecs_list)),
            "near_apply_flops": int(metrics.near_apply_flops),
            "far_apply_flops": int(metrics.far_apply_flops),
            "total_apply_flops": int(metrics.total_apply_flops),
            "total_setup_flops": int(metrics.total_setup_flops),
            "mean_block_rank": float(metrics.mean_rank),
            "n_local_balls": int(n_balls),
            "bbq_order": int(self._bbq_op._bbq_order),
        }
        return UnifiedBBQResult(
            geometry_name=self.classification.geometry_name,
            classification=self.classification,
            kernel=self.spec,
            n_coarse_dofs=surf.n_nodes,
            n_fine_equivalent_dofs=surf.n_nodes,
            compression_ratio=1.0,
            gmres_iters=int(max(iters_list)),
            gmres_iters_per_source=tuple(iters_list),
            setup_time_s=self.setup_time_s,
            solve_time_s=solve_time_s,
            eval_time_s=eval_time_s,
            potentials=u_num[:, offset_rand:],
            rel_errors=rel_rand,
            err_interior=err_int,
            err_near_feature=err_near,
            overall_median_err=med_err,
            overall_p95_err=p95_err,
            overall_max_err=max_err,
            near_0_5h_source_median_err=s0_med,
            near_0_5h_source_max_err=s0_max,
            distance_band_summary=bands,
            n_local_balls=int(n_balls),
            cost_summary=cost_summary,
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
        u_num, iters_list, solve_time_s, eval_time_s = be.solve_and_evaluate(
            src_coords, all_targets, rtol=self.config.gmres_tol
        )
        (
            rel_rand,
            err_int,
            err_near,
            med_err,
            p95_err,
            max_err,
            s0_med,
            s0_max,
            bands,
        ) = self._finalize_errors(
            u_num,
            src_coords,
            all_targets,
            offset_rand=offset_rand,
            has_int=has_int,
            has_near=has_near,
            band_labels=band_labels,
        )

        # Exact equivalent-fine-matvec cost for axisymmetric modal RKE-RCIP
        comp_ratio = float(be.n_fine) / float(be.n_coarse)
        f_scale = 8.0 if self.spec.family == "helmholtz" else 2.0
        n_modes = be.n_phi // 2 + 1
        n_sh = be.n_sh
        # Setup: (n_sub - 1) Schur steps on n_modes blocks of size 2*n_sh
        setup_flops = float(
            n_modes
            * max(be.n_sub - 1, 1)
            * f_scale
            * (14.0 * (2 * n_sh) ** 3)
        )
        mean_it = float(np.mean(iters_list))
        solve_flops_per_rhs = float(
            n_modes * mean_it * f_scale * (be.n_c_mode**2)
        )
        fine_mv_flops = float(f_scale * (be.n_fine**2))
        cost_summary: dict[str, Any] = {
            "mode": "axisymmetric_nested_rke_rcip",
            "n_phi": be.n_phi,
            "p_u": be.p_u,
            "n_sub": be.n_sub,
            "compression_ratio": comp_ratio,
            "flops_reduction": comp_ratio * comp_ratio,
            "mean_gmres_iters": mean_it,
            "max_gmres_iters": int(max(iters_list)),
            "setup_equiv_fine_matvecs": setup_flops / fine_mv_flops,
            "solve_equiv_fine_matvecs": solve_flops_per_rhs / fine_mv_flops,
            "total_cost_in_equiv_fine_matvecs": (
                setup_flops + solve_flops_per_rhs
            )
            / fine_mv_flops,
        }
        return UnifiedBBQResult(
            geometry_name=self.classification.geometry_name,
            classification=self.classification,
            kernel=self.spec,
            n_coarse_dofs=be.n_coarse,
            n_fine_equivalent_dofs=be.n_fine,
            compression_ratio=comp_ratio,
            gmres_iters=int(max(iters_list)),
            gmres_iters_per_source=tuple(iters_list),
            setup_time_s=self.setup_time_s,
            solve_time_s=solve_time_s,
            eval_time_s=eval_time_s,
            potentials=u_num[:, offset_rand:],
            rel_errors=rel_rand,
            err_interior=err_int,
            err_near_feature=err_near,
            overall_median_err=med_err,
            overall_p95_err=p95_err,
            overall_max_err=max_err,
            near_0_5h_source_median_err=s0_med,
            near_0_5h_source_max_err=s0_max,
            distance_band_summary=bands,
            n_local_balls=0,
            cost_summary=cost_summary,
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
        solve_time_s = float(sum(r.solve_time_s for r in results))
        eval_time_s = max(total_se - solve_time_s, 0.0)
        iters_list = [int(r.gmres_iters) for r in results]

        rel_all = np.vstack(
            [np.asarray(r.extra_target_errors, dtype=np.float64) for r in results]
        )
        err_int = float(np.mean(rel_all[:, 0])) if has_int else None
        idx_near = 1 if has_int else 0
        err_near = float(np.max(rel_all[:, idx_near])) if has_near else None
        rel_rand = rel_all[:, offset_rand:]
        flat = rel_rand.ravel()

        # Reconstruct exact potentials matching target count (exact * (1 + 0) not
        # stored by RidgeChebyshevRCIPOperator; compute reference values cleanly)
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
        cost_summary: dict[str, Any] = {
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
        }
        return UnifiedBBQResult(
            geometry_name=self.classification.geometry_name,
            classification=self.classification,
            kernel=self.spec,
            n_coarse_dofs=int(cost["n_coarse"]),
            n_fine_equivalent_dofs=int(cost["n_fine"]),
            compression_ratio=float(cost["compression_ratio"]),
            gmres_iters=int(max(iters_list)),
            gmres_iters_per_source=tuple(iters_list),
            setup_time_s=self.setup_time_s,
            solve_time_s=solve_time_s,
            eval_time_s=eval_time_s,
            potentials=pots,
            rel_errors=rel_rand,
            err_interior=err_int,
            err_near_feature=err_near,
            overall_median_err=float(np.median(flat)),
            overall_p95_err=float(np.percentile(flat, 95.0)),
            overall_max_err=float(np.max(flat)),
            near_0_5h_source_median_err=float(np.median(rel_rand[0])),
            near_0_5h_source_max_err=float(np.max(rel_rand[0])),
            distance_band_summary=_summarize_band_errors(rel_rand, band_labels),
            n_local_balls=0,
            cost_summary=cost_summary,
        )

    def _solve_vertex_rke_rcip(
        self,
        src_dicts: list[dict[str, Any]],
        *,
        n_targets_per_band: int,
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
        comp_ratio = float(res.cost.n_fine) / float(
            max(res.cost.n_outer_shell, 1)
        )
        cost_summary: dict[str, Any] = {
            "mode": "two_stage_vertex_rke_rcip",
            "p_shell": res.p_shell,
            "p_core": res.p_core,
            "n_sub": res.n_sub,
            "n_doubled_levels": res.n_doubled_levels,
            "n_outer_shell": res.cost.n_outer_shell,
            "n_fine": res.cost.n_fine,
            "compression_ratio": comp_ratio,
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
        }
        return UnifiedBBQResult(
            geometry_name=self.classification.geometry_name,
            classification=self.classification,
            kernel=self.spec,
            n_coarse_dofs=res.cost.n_outer_shell,
            n_fine_equivalent_dofs=res.cost.n_fine,
            compression_ratio=comp_ratio,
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
            cost_summary=cost_summary,
        )

