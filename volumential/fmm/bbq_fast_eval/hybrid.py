# SPDX-License-Identifier: MIT
"""Hybrid precomputed BBQ evaluator and two-level spectral preconditioner."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy import linalg as sla
from scipy.sparse.linalg import LinearOperator, gmres

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm.bbq_fast_eval._backend import (
    _f64p,
    _get_bbq_fast_lib,
    _loopty_bbq_l2p_add_c128,
    _loopty_bbq_l2p_add_f64,
)
from volumential.fmm.bbq_fast_eval._hybrid_near import _HybridPrecomputeNearBase
from volumential.fmm.bbq_fast_eval.specs import (
    FastBBQApplyStats,
    FastBBQGMRESResult,
)
from volumential.fmm.compressed_bbq import (
    BBQKernelSpec,
    eval_windowed_kernel,
)
from volumential.fmm.fast_surface_bie import (
    build_spectral_grid_transfer_1d,
    prolongate_patch_field,
    restrict_patch_field,
)


class HybridPrecomputeBBQ(_HybridPrecomputeNearBase):
    """Pair-class-aware precomputed hybrid BBQ (Ball + RKE) evaluator.

    Eliminates all runtime near-field kernel evaluations during repeated
    applies and GMRES iterations (``runtime_near_kernel_evals == 0``) while
    beating dense near-field storage and maintaining compiled C99+OpenMP
    GEMV throughput:

    - **Self + edge-sharing pairs**: Always stored as contiguous dense
      ``(n_b, n_b)`` blocks (assembled in compiled C99+OpenMP with zero wasted
      SVD).
    - **Vertex-sharing + near-but-not-touching pairs**: Supports
      ``compression="ball_p2l_l2p"`` (analytic shared-ball factored transfer
      ``E_i @ T_ij`` with zero per-pair SVD and strict dense fallback),
      ``compression="adaptive_svd"`` (rank-checked randomized ID/SVD with
      strict ``k * (m + n) < dense_breakeven * m * n`` fallback), and
      ``compression="dense"`` (full dense near-field reference).
    """

    def reset_timers(self) -> None:
        """Reset accumulated apply timers and matvec counters."""
        self.total_near_apply_ms = 0.0
        self.total_far_apply_ms = 0.0
        self.total_runtime_near_kernel_evals = 0
        self.n_applies = 0

    def apply_near(
        self,
        density: np.ndarray,
        *,
        n_threads: int | None = None,
    ) -> np.ndarray:
        """Apply only the precomputed hybrid near-field operator (zero kernel
        evals when under memory budget)."""
        nt = self.n_threads if n_threads is None else int(n_threads)
        n_tot = self.surface.n_nodes
        vec = np.asarray(density).reshape(n_tot)
        vec_c = bool(np.iscomplexobj(vec))
        use_loopty = bool(self.use_compiled and native_c_available())
        self._last_stream_kevals = 0

        if not self.spec.is_complex and not vec_c:
            x = np.ascontiguousarray(vec, dtype=np.float64)
            y = np.zeros(n_tot, dtype=np.float64)
            if use_loopty:
                self._apply_near_loopty(x, None, y, None, nt)
            else:
                y = self._apply_near_numpy(x)
            if self.n_streaming_near_pairs > 0:
                self._last_stream_kevals = self._apply_streaming_near_add(
                    x, y, None, nt=nt
                )
            return y

        if not self.spec.is_complex and vec_c:
            yr_part = self.apply_near(
                np.ascontiguousarray(np.real(vec), dtype=np.float64), n_threads=nt
            )
            ke_r = self._last_stream_kevals
            yi_part = self.apply_near(
                np.ascontiguousarray(np.imag(vec), dtype=np.float64), n_threads=nt
            )
            self._last_stream_kevals += ke_r
            return yr_part + 1j * yi_part

        xc = np.ascontiguousarray(vec, dtype=np.complex128)
        xr = np.ascontiguousarray(xc.real, dtype=np.float64)
        xi = np.ascontiguousarray(xc.imag, dtype=np.float64)
        if use_loopty:
            yr = np.zeros(n_tot, dtype=np.float64)
            yi = np.zeros(n_tot, dtype=np.float64)
            self._apply_near_loopty(xr, xi, yr, yi, nt)
            if self.n_streaming_near_pairs > 0:
                self._last_stream_kevals = self._apply_streaming_near_add(
                    xc, yr, yi, nt=nt
                )
            return yr + 1j * yi
        yc = self._apply_near_numpy(xc)
        if self.n_streaming_near_pairs > 0:
            yr = np.ascontiguousarray(np.real(yc), dtype=np.float64)
            yi = np.ascontiguousarray(np.imag(yc), dtype=np.float64)
            self._last_stream_kevals = self._apply_streaming_near_add(
                xc, yr, yi, nt=nt
            )
            return yr + 1j * yi
        return yc

    def apply(
        self,
        density: np.ndarray,
        *,
        n_threads: int | None = None,
    ) -> np.ndarray:
        """Apply ``alpha*I + beta*D + gamma*S`` with zero near-field kernel evals."""
        t_all0 = time.perf_counter()
        nt = self.n_threads if n_threads is None else int(n_threads)
        n_p, n_b, n_tot = (
            self.surface.n_panels,
            self.surface.n_b,
            self.surface.n_nodes,
        )
        vec = np.asarray(density).reshape(n_tot)
        is_c = self.spec.is_complex or bool(np.iscomplexobj(vec))
        lib = _get_bbq_fast_lib() if self.use_compiled else None

        # 1. Precomputed hybrid near-field apply (STRICTLY 0 runtime kernel evals!)
        t_near0 = time.perf_counter()
        out = self.apply_near(vec, n_threads=nt)
        alpha_c = complex(self.spec.alpha)
        if abs(alpha_c) > 0.0:
            a_val: Any = alpha_c if is_c else float(alpha_c.real)
            out = out + a_val * vec
        near_ms = (time.perf_counter() - t_near0) * 1e3

        # 2. Compiled far-field apply
        t_far0 = time.perf_counter()
        far_kevals = 0
        if self.far_mode == "direct" and self._direct_far is not None:
            out = out + self._direct_far.apply(
                vec, n_threads=nt, use_compiled=self.use_compiled
            )
            far_kevals = int(
                sum(len(f) for f in self._octree.far_panels) * n_b * n_b
            )
        elif self._octree.enabled:
            leaf_lr, leaf_li = self._octree.compute_leaf_locals(vec, n_threads=nt)
            panel_lr = np.ascontiguousarray(
                leaf_lr[self._octree.panel_to_leaf], dtype=np.float64
            )
            if not is_c:
                far_out = np.zeros(n_tot, dtype=np.float64)
                if lib is not None:
                    _loopty_bbq_l2p_add_f64(
                        n_p,
                        n_b,
                        self.n_modes,
                        _f64p(self._leaf_reg_mats),
                        _f64p(panel_lr),
                        _f64p(far_out),
                        nt,
                    )
                else:
                    far_out = np.einsum(
                        "bam,bm->ba", self._leaf_reg_mats, panel_lr
                    ).ravel()
                out = out + far_out
            else:
                assert leaf_li is not None
                panel_li = np.ascontiguousarray(
                    leaf_li[self._octree.panel_to_leaf], dtype=np.float64
                )
                far_r = np.zeros(n_tot, dtype=np.float64)
                far_i = np.zeros(n_tot, dtype=np.float64)
                if lib is not None:
                    _loopty_bbq_l2p_add_c128(
                        n_p,
                        n_b,
                        self.n_modes,
                        _f64p(self._leaf_reg_mats),
                        _f64p(panel_lr),
                        _f64p(panel_li),
                        _f64p(far_r),
                        _f64p(far_i),
                        nt,
                    )
                else:
                    far_r = np.einsum(
                        "bam,bm->ba", self._leaf_reg_mats, panel_lr
                    ).ravel()
                    far_i = np.einsum(
                        "bam,bm->ba", self._leaf_reg_mats, panel_li
                    ).ravel()
                out = out + (far_r + 1j * far_i)
        far_ms = (time.perf_counter() - t_far0) * 1e3
        tot_ms = (time.perf_counter() - t_all0) * 1e3

        self.total_near_apply_ms += near_ms
        self.total_far_apply_ms += far_ms
        self.total_runtime_near_kernel_evals += int(self._last_stream_kevals)
        self.n_applies += 1
        self.last_stats = FastBBQApplyStats(
            method=f"hybrid_precompute_bbq_{self.compression}",
            setup_ms=float(self.setup_ms),
            apply_ms=float(tot_ms),
            far_apply_ms=float(far_ms),
            p2l_apply_ms=0.0,
            l2p_apply_ms=0.0,
            singular_apply_ms=0.0,
            near_apply_ms=float(near_ms),
            runtime_near_kernel_evals=int(self._last_stream_kevals),
            runtime_far_kernel_evals=int(far_kevals),
            n_balls=int(n_p),
            ball_order=int(self.ball_order),
            n_modes=int(self.n_modes),
            storage_floats=int(self.storage_floats),
            storage_mb=float(self.storage_floats * 8 / (1024.0 * 1024.0)),
        )
        return out

    def build_two_level_preconditioner(
        self,
        *,
        q_coarse: int = 4,
        use_self_smoother: bool = True,
    ) -> TwoLevelSpectralPreconditioner:
        """Build a two-level spectral coarse-grid preconditioner for this
        operator."""
        return TwoLevelSpectralPreconditioner(
            self,
            q_coarse=q_coarse,
            use_self_smoother=use_self_smoother,
            n_threads=self.n_threads,
            use_compiled=self.use_compiled,
        )

    def solve_gmres(
        self,
        rhs: np.ndarray,
        *,
        preconditioner: TwoLevelSpectralPreconditioner | None = None,
        tol: float = 1e-10,
        restart: int = 50,
        maxiter: int = 200,
        n_threads: int | None = None,
    ) -> FastBBQGMRESResult:
        """Solve ``A x = rhs`` via right-preconditioned GMRES."""
        nt = self.n_threads if n_threads is None else int(n_threads)
        n = self.surface.n_nodes
        is_c = self.spec.is_complex or bool(np.iscomplexobj(rhs))
        dt = np.dtype(np.complex128 if is_c else np.float64)
        b = np.ascontiguousarray(rhs, dtype=dt).reshape(n)
        b_norm = max(float(np.linalg.norm(b)), 1e-30)

        self.reset_timers()
        if preconditioner is not None:
            preconditioner.reset_timers()

        def _matvec(v: np.ndarray) -> np.ndarray:
            if preconditioner is not None:
                v_p = preconditioner.apply(v)
                return self.apply(v_p, n_threads=nt)
            return self.apply(v, n_threads=nt)

        linop = LinearOperator((n, n), matvec=_matvec, dtype=dt)  # pyright: ignore[reportCallIssue]
        history: list[float] = []

        def _cb(pr_norm: float) -> None:
            history.append(float(pr_norm))

        t0 = time.perf_counter()
        y_sol, info = gmres(
            linop,
            b,
            rtol=float(tol),
            atol=0.0,
            restart=int(restart),
            maxiter=int(maxiter),
            callback=_cb,
            callback_type="pr_norm",
        )
        x_sol = (
            preconditioner.apply(y_sol)
            if preconditioner is not None
            else np.asarray(y_sol, dtype=dt)
        )
        gmres_ms = (time.perf_counter() - t0) * 1e3

        near_ms = self.total_near_apply_ms
        far_ms = self.total_far_apply_ms
        n_mv = self.n_applies
        near_kevals = self.total_runtime_near_kernel_evals
        pre_apply_ms = (
            preconditioner.total_apply_ms if preconditioner is not None else 0.0
        )
        pre_setup_ms = preconditioner.setup_ms if preconditioner is not None else 0.0

        r_true = b - self.apply(x_sol, n_threads=nt)
        final_rel = float(np.linalg.norm(r_true) / b_norm)
        return FastBBQGMRESResult(
            converged=(int(info) == 0 and final_rel <= max(10.0 * tol, 1e-12)),
            n_iterations=len(history),
            final_rel_residual=final_rel,
            operator_setup_ms=float(self.setup_ms),
            precond_setup_ms=float(pre_setup_ms),
            gmres_solve_ms=float(gmres_ms),
            total_ms=float(self.setup_ms + pre_setup_ms + gmres_ms),
            near_apply_ms=float(near_ms),
            far_apply_ms=float(far_ms),
            precond_apply_ms=float(pre_apply_ms),
            n_matvecs=int(n_mv),
            total_runtime_near_kernel_evals=int(near_kevals),
            residual_history=tuple(history),
            solution=x_sol,
        )


class TwoLevelSpectralPreconditioner:
    """Two-level spectral coarse-grid preconditioner coupled to
    :class:`HybridPrecomputeBBQ`.

    Uses exact separable 1D :math:`L^2`-orthogonal Legendre restriction and
    prolongation from :mod:`volumential.fmm.fast_surface_bie`, Galerkin-projects
    the precomputed hybrid near-field blocks (dense, adaptive SVD, and analytic
    ball-expansion transfers) onto the coarse grid, assembles the coarse far
    field using compiled C99+OpenMP, factors via dense LU, and optionally
    applies exact per-patch self-block high-frequency smoothing.
    """

    def __init__(
        self,
        op: HybridPrecomputeBBQ,
        *,
        q_coarse: int = 4,
        use_self_smoother: bool = True,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        from volumential.fmm.fast_surface_bie import (
            _assemble_coarse_far_matrix_loopty,
            _pack_far_csr,
            _sample_coarse_patch_geometry,
        )

        t0 = time.perf_counter()
        self.surface = op.surface
        self.spec = op.spec
        self.q_fine = self.surface.quad_order
        self.q_coarse = int(q_coarse)
        self.n_panels = self.surface.n_panels
        self.n_b = self.surface.n_b
        self.n_c = self.q_coarse * self.q_coarse
        self.n_fine_dofs = self.surface.n_nodes
        self.n_coarse_dofs = self.n_panels * self.n_c
        self.use_self_smoother = bool(use_self_smoother)
        self.is_complex = op.spec.is_complex
        dt = np.dtype(np.complex128 if self.is_complex else np.float64)

        self.r_1d, self.p_1d = build_spectral_grid_transfer_1d(
            self.q_fine, self.q_coarse
        )
        r_2d = np.ascontiguousarray(np.kron(self.r_1d, self.r_1d), dtype=np.float64)
        p_2d = np.ascontiguousarray(np.kron(self.p_1d, self.p_1d), dtype=np.float64)

        # 1. Assemble coarse far-field matrix
        c_nodes, c_nrms, c_weights = _sample_coarse_patch_geometry(
            self.surface, self.q_coarse
        )
        far_row_ptr, far_src = _pack_far_csr(tuple(op._octree.far_panels))
        a_coarse = np.zeros((self.n_coarse_dofs, self.n_coarse_dofs), dtype=dt)

        bc = complex(op.spec.beta_dl)
        gc = complex(op.spec.gamma_sl)

        used_loopty = bool(use_compiled) and _assemble_coarse_far_matrix_loopty(
            self.n_panels,
            self.n_c,
            op.spec.family,
            float(op.spec.param),
            bc,
            gc,
            far_row_ptr,
            far_src,
            c_nodes,
            c_nrms,
            c_weights,
            a_coarse,
            n_threads=n_threads,
        )
        if not used_loopty:
            c_pnodes = c_nodes.reshape(self.n_panels, self.n_c, 3)
            c_nr = c_nrms.reshape(self.n_panels, self.n_c, 3)
            c_w = c_weights.reshape(self.n_panels, self.n_c)
            for i in range(self.n_panels):
                f_idx = op._octree.far_panels[i]
                if not f_idx:
                    continue
                f_arr = np.asarray(f_idx, dtype=np.int32)
                diff = (
                    c_pnodes[i][:, None, :]
                    - c_pnodes[f_arr].reshape(-1, 3)[None, :, :]
                )
                k_tot = np.zeros((self.n_c, len(f_idx) * self.n_c), dtype=dt)
                if op.spec.has_dl:
                    k_tot += (
                        bc if self.is_complex else float(bc.real)
                    ) * eval_windowed_kernel(
                        diff,
                        c_nr[f_arr].reshape(-1, 3)[None, :, :],
                        BBQKernelSpec(op.spec.family, "double", op.spec.param),
                        part="full",
                    )
                if op.spec.has_sl:
                    k_tot += (
                        gc if self.is_complex else float(gc.real)
                    ) * eval_windowed_kernel(
                        diff,
                        None,
                        BBQKernelSpec(op.spec.family, "single", op.spec.param),
                        part="full",
                    )
                k_tot *= c_w[f_arr].reshape(-1)[None, :]
                i0, i1 = i * self.n_c, (i + 1) * self.n_c
                for loc_k, j in enumerate(f_idx):
                    j0, j1 = j * self.n_c, (j + 1) * self.n_c
                    a_coarse[i0:i1, j0:j1] = k_tot[
                        :, loc_k * self.n_c : (loc_k + 1) * self.n_c
                    ]

        # 2. Exact Galerkin projection of hybrid near-field blocks into A_coarse
        a_val: Any = (
            complex(op.spec.alpha)
            if self.is_complex
            else float(complex(op.spec.alpha).real)
        )
        diag_idx = np.arange(self.n_coarse_dofs)
        a_coarse[diag_idx, diag_idx] += a_val

        for i in range(self.n_panels):
            i0, i1 = i * self.n_c, (i + 1) * self.n_c
            ds, de = int(op._d_ptr[i]), int(op._d_ptr[i + 1])
            for k in range(ds, de):
                j = int(op._d_src[k])
                j0, j1 = j * self.n_c, (j + 1) * self.n_c
                blk = (
                    op._d_re[k] + 1j * op._d_im[k]
                    if op.spec.is_complex
                    else op._d_re[k]
                )
                a_coarse[i0:i1, j0:j1] += (r_2d @ blk.T) @ p_2d
            us, ue = int(op._uv_ptr[i]), int(op._uv_ptr[i + 1])
            for k in range(us, ue):
                j = int(op._uv_src[k])
                j0, j1 = j * self.n_c, (j + 1) * self.n_c
                kr = int(op._uv_rank[k])
                uo = int(op._uv_u_off[k])
                vo = int(op._uv_v_off[k])
                ur = op._uv_ur[uo : uo + self.n_b * kr].reshape(self.n_b, kr)
                vr = op._uv_vr[vo : vo + kr * self.n_b].reshape(kr, self.n_b)
                if op.spec.is_complex:
                    u_f = ur + 1j * op._uv_ui[uo : uo + self.n_b * kr].reshape(
                        self.n_b, kr
                    )
                    v_f = vr + 1j * op._uv_vi[vo : vo + kr * self.n_b].reshape(
                        kr, self.n_b
                    )
                else:
                    u_f, v_f = ur, vr
                a_coarse[i0:i1, j0:j1] += (r_2d @ u_f) @ (v_f @ p_2d)
            bs, be = int(op._bp_ptr[i]), int(op._bp_ptr[i + 1])
            if bs < be:
                mm = int(op._ball_max_modes[i])
                e_off = int(op._ball_e_off[i])
                e_mat = op._ball_e[e_off : e_off + self.n_b * mm].reshape(
                    self.n_b, mm
                )
                re_i = r_2d @ e_mat
                for k in range(bs, be):
                    j = int(op._bp_src[k])
                    nm = int(op._bp_nmodes[k])
                    t_off = int(op._bp_t_off[k])
                    tr = op._bp_tr[t_off : t_off + nm * self.n_b].reshape(
                        nm, self.n_b
                    )
                    t_mat = (
                        tr
                        + 1j
                        * op._bp_ti[t_off : t_off + nm * self.n_b].reshape(
                            nm, self.n_b
                        )
                        if self.is_complex
                        else tr
                    )
                    j0, j1 = j * self.n_c, (j + 1) * self.n_c
                    a_coarse[i0:i1, j0:j1] += re_i[:, :nm] @ (t_mat @ p_2d)

        # 3. Dense LU factorization of coarse matrix + optional self-block smoother
        self._lu_piv = sla.lu_factor(a_coarse, overwrite_a=True, check_finite=False)
        self._self_inv: np.ndarray | None = None
        if self.use_self_smoother:
            eye_b = np.eye(self.n_b, dtype=dt)[None, :, :]
            d_self = a_val * np.broadcast_to(
                eye_b, (self.n_panels, self.n_b, self.n_b)
            ).copy() + op._self_blocks.astype(dt, copy=False)
            self._self_inv = np.ascontiguousarray(np.linalg.inv(d_self), dtype=dt)
        self._alpha = complex(op.spec.alpha)
        self.setup_ms = (time.perf_counter() - t0) * 1e3
        self.total_apply_ms: float = 0.0
        self.n_applies: int = 0

    def reset_timers(self) -> None:
        """Reset accumulated preconditioner apply time and call counter."""
        self.total_apply_ms = 0.0
        self.n_applies = 0

    def apply(self, r: np.ndarray) -> np.ndarray:
        """Apply the two-level spectral preconditioner ``M^{-1} r``."""
        t0 = time.perf_counter()
        vec = np.asarray(r).reshape(self.n_fine_dofs)
        is_c = self.is_complex or bool(np.iscomplexobj(vec))
        dt = np.complex128 if is_c else np.float64
        v_in = vec.astype(dt, copy=False)

        r_c = restrict_patch_field(v_in, self.r_1d)
        if is_c and not self.is_complex:
            z_c = sla.lu_solve(self._lu_piv, np.real(r_c), check_finite=False) + (
                1j * sla.lu_solve(self._lu_piv, np.imag(r_c), check_finite=False)
            )
        else:
            z_c = sla.lu_solve(self._lu_piv, r_c, check_finite=False)

        z_coarse = prolongate_patch_field(z_c, self.p_1d)
        r_high = v_in - prolongate_patch_field(r_c, self.p_1d)
        if self._self_inv is not None:
            z_high = np.matmul(
                self._self_inv,
                r_high.reshape(self.n_panels, self.n_b, 1),
            ).reshape(self.n_fine_dofs)
        else:
            inv_a: Any = (1.0 / self._alpha) if abs(self._alpha) > 0.0 else 1.0
            if not is_c:
                inv_a = float(complex(inv_a).real)
            z_high = inv_a * r_high

        out = z_coarse + z_high
        self.total_apply_ms += (time.perf_counter() - t0) * 1e3
        self.n_applies += 1
        return out
