# SPDX-License-Identifier: MIT
"""Hybrid precomputed BBQ evaluator and two-level spectral preconditioner."""

from __future__ import annotations

import time

import numpy as np

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm.bbq_fast_eval._backend import _get_bbq_fast_lib, _loopty_l2p_add
from volumential.fmm.bbq_fast_eval._hybrid_near import _HybridPrecomputeNearBase
from volumential.fmm.bbq_fast_eval.specs import FastBBQApplyStats, FastBBQGMRESResult
from volumential.fmm.fast_surface_bie.benchmarks import _run_right_precond_gmres
from volumential.fmm.fast_surface_bie.preconditioner import (
    _TwoLevelCoarsePreconditionerBase,
)


class HybridPrecomputeBBQ(_HybridPrecomputeNearBase):
    """Pair-class-aware precomputed hybrid BBQ (Ball + RKE) evaluator."""

    def reset_timers(self) -> None:
        """Reset accumulated apply timers and matvec counters."""
        self.total_near_apply_ms = self.total_far_apply_ms = 0.0
        self.total_runtime_near_kernel_evals = self.n_applies = 0

    def apply_near(
        self, density: np.ndarray, *, n_threads: int | None = None
    ) -> np.ndarray:
        """Apply only the precomputed hybrid near-field operator."""
        nt = self.n_threads if n_threads is None else int(n_threads)
        n_tot = self.surface.n_nodes
        vec = np.asarray(density).reshape(n_tot)
        vec_c = bool(np.iscomplexobj(vec))
        use_loopty = bool(self.use_compiled and native_c_available())
        self._last_stream_kevals = 0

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

        if not self.spec.is_complex:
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

        xc = np.ascontiguousarray(vec, dtype=np.complex128)
        if use_loopty:
            yr, yi = (
                np.zeros(n_tot, dtype=np.float64),
                np.zeros(n_tot, dtype=np.float64),
            )
            self._apply_near_loopty(
                np.ascontiguousarray(xc.real),
                np.ascontiguousarray(xc.imag),
                yr,
                yi,
                nt,
            )
            if self.n_streaming_near_pairs > 0:
                self._last_stream_kevals = self._apply_streaming_near_add(
                    xc, yr, yi, nt=nt
                )
            return yr + 1j * yi
        yc = self._apply_near_numpy(xc)
        if self.n_streaming_near_pairs > 0:
            yr, yi = (
                np.ascontiguousarray(np.real(yc)),
                np.ascontiguousarray(np.imag(yc)),
            )
            self._last_stream_kevals = self._apply_streaming_near_add(
                xc, yr, yi, nt=nt
            )
            return yr + 1j * yi
        return yc

    def apply(
        self, density: np.ndarray, *, n_threads: int | None = None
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

        t_near0 = time.perf_counter()
        out = self.apply_near(vec, n_threads=nt)
        alpha_c = complex(self.spec.alpha)
        if abs(alpha_c) > 0.0:
            out = out + (alpha_c if is_c else float(alpha_c.real)) * vec
        near_ms = (time.perf_counter() - t_near0) * 1e3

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
            p_lr = np.ascontiguousarray(
                leaf_lr[self._octree.panel_to_leaf], dtype=np.float64
            )
            p_li = (
                np.ascontiguousarray(
                    leaf_li[self._octree.panel_to_leaf], dtype=np.float64
                )
                if (is_c and leaf_li is not None)
                else None
            )
            far_r = np.zeros(n_tot, dtype=np.float64)
            far_i = np.zeros(n_tot, dtype=np.float64) if is_c else None
            _loopty_l2p_add(
                self._leaf_reg_mats,
                p_lr,
                p_li,
                far_r,
                far_i,
                nt,
                use_compiled=(lib is not None),
            )
            out = out + (
                (far_r + 1j * far_i) if (is_c and far_i is not None) else far_r
            )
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
        self, *, q_coarse: int = 4, use_self_smoother: bool = True
    ) -> TwoLevelSpectralPreconditioner:
        """Build a two-level spectral coarse-grid preconditioner."""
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
        self.reset_timers()
        info, gmres_ms, history, x_sol, b, b_norm = _run_right_precond_gmres(
            self.surface.n_nodes,
            self.spec.is_complex,
            lambda v: self.apply(v, n_threads=nt),
            rhs,
            preconditioner=preconditioner,
            tol=tol,
            restart=restart,
            maxiter=maxiter,
        )
        near_ms, far_ms, n_mv, near_ke = (
            self.total_near_apply_ms,
            self.total_far_apply_ms,
            self.n_applies,
            self.total_runtime_near_kernel_evals,
        )
        p_app = preconditioner.total_apply_ms if preconditioner is not None else 0.0
        p_set = preconditioner.setup_ms if preconditioner is not None else 0.0
        final_rel = float(
            np.linalg.norm(b - self.apply(x_sol, n_threads=nt)) / b_norm
        )
        return FastBBQGMRESResult(
            converged=(info == 0 and final_rel <= max(10.0 * tol, 1e-12)),
            n_iterations=len(history),
            final_rel_residual=final_rel,
            operator_setup_ms=float(self.setup_ms),
            precond_setup_ms=float(p_set),
            gmres_solve_ms=float(gmres_ms),
            total_ms=float(self.setup_ms + p_set + gmres_ms),
            near_apply_ms=float(near_ms),
            far_apply_ms=float(far_ms),
            precond_apply_ms=float(p_app),
            n_matvecs=int(n_mv),
            total_runtime_near_kernel_evals=int(near_ke),
            residual_history=tuple(history),
            solution=x_sol,
        )


class TwoLevelSpectralPreconditioner(_TwoLevelCoarsePreconditionerBase):
    """Two-level spectral preconditioner for :class:`HybridPrecomputeBBQ`."""

    def __init__(
        self,
        op: HybridPrecomputeBBQ,
        *,
        q_coarse: int = 4,
        use_self_smoother: bool = True,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        t0 = time.perf_counter()
        self.spec = op.spec
        a_coarse, r_2d, p_2d, dt, a_val, _ = self._init_coarse_far(
            op.surface,
            family=op.spec.family,
            param=float(op.spec.param),
            alpha=op.spec.alpha,
            beta=op.spec.beta_dl,
            gamma=op.spec.gamma_sl,
            far_neighbors=tuple(op._octree.far_panels),
            q_coarse=q_coarse,
            use_self_smoother=use_self_smoother,
            is_complex=op.spec.is_complex,
            n_threads=n_threads,
            use_compiled=use_compiled,
        )
        n_b, n_c, is_c = self.n_b, self.n_c, self.is_complex

        def _sl(re: np.ndarray, im: np.ndarray, s: int, e: int) -> np.ndarray:
            return (re[s:e] + 1j * im[s:e]) if is_c else re[s:e]

        for i in range(self.n_panels):
            i0, i1 = i * n_c, (i + 1) * n_c
            for k in range(int(op._d_ptr[i]), int(op._d_ptr[i + 1])):
                j = int(op._d_src[k])
                blk = (op._d_re[k] + 1j * op._d_im[k]) if is_c else op._d_re[k]
                a_coarse[i0:i1, j * n_c : (j + 1) * n_c] += (r_2d @ blk.T) @ p_2d
            for k in range(int(op._uv_ptr[i]), int(op._uv_ptr[i + 1])):
                j, kr, uo, vo = (
                    int(op._uv_src[k]),
                    int(op._uv_rank[k]),
                    int(op._uv_u_off[k]),
                    int(op._uv_v_off[k]),
                )
                u_f = _sl(op._uv_ur, op._uv_ui, uo, uo + n_b * kr).reshape(n_b, kr)
                v_f = _sl(op._uv_vr, op._uv_vi, vo, vo + kr * n_b).reshape(kr, n_b)
                a_coarse[i0:i1, j * n_c : (j + 1) * n_c] += (r_2d @ u_f) @ (
                    v_f @ p_2d
                )
            bs, be = int(op._bp_ptr[i]), int(op._bp_ptr[i + 1])
            if bs < be:
                mm, e0 = int(op._ball_max_modes[i]), int(op._ball_e_off[i])
                re_i = r_2d @ op._ball_e[e0 : e0 + n_b * mm].reshape(n_b, mm)
                for k in range(bs, be):
                    j, nm, to = (
                        int(op._bp_src[k]),
                        int(op._bp_nmodes[k]),
                        int(op._bp_t_off[k]),
                    )
                    t_mat = _sl(op._bp_tr, op._bp_ti, to, to + nm * n_b).reshape(
                        nm, n_b
                    )
                    a_coarse[i0:i1, j * n_c : (j + 1) * n_c] += re_i[:, :nm] @ (
                        t_mat @ p_2d
                    )

        self._finalize_coarse_and_smoother(a_coarse, op._self_blocks, dt, a_val)
        self.setup_ms = (time.perf_counter() - t0) * 1e3
