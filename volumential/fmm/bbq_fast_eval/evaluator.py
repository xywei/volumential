# SPDX-License-Identifier: MIT
"""Unified FastBBQEvaluator front-end and compiled QBX / Polar-Duffy baselines."""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np

from volumential.fmm.bbq_fast_eval._backend import (
    _apply_smooth_rows_rc,
    _can_use_compiled,
    _get_bbq_fast_lib,
)
from volumential.fmm.bbq_fast_eval._octree_fmm import _CompiledOctreeFarField
from volumential.fmm.bbq_fast_eval._quadrature import (
    _build_panel_upsampling_geometry,
    _select_ball_order,
)
from volumential.fmm.bbq_fast_eval.ball_local import BallLocalExpansionBBQ
from volumential.fmm.bbq_fast_eval.hybrid import HybridPrecomputeBBQ
from volumential.fmm.bbq_fast_eval.specs import (
    FarFieldMode,
    FastBBQApplyStats,
    FastBBQMode,
    FastBBQOperatorSpec,
    HybridCompressionMode,
    PairClassCompressionStats,
    _estimate_hybrid_near_bytes,
    default_bbq_memory_budget_bytes,
)
from volumential.fmm.bbq_fast_eval.target_specific import (
    TargetSpecificBBQ,
    _eval_addthm_numpy_pair,
)
from volumential.fmm.compressed_bbq import (
    BBQKernelSpec,
    IntrinsicPatchSurface,
    eval_windowed_kernel,
)


def estimate_breakeven_evals(
    surface: IntrinsicPatchSurface,
    spec: FastBBQOperatorSpec,
    *,
    tol: float = 1e-9,
    compression: HybridCompressionMode = "adaptive_svd",
) -> int:
    """Estimate breakeven ``N_apply`` where ``HybridPrecomputeBBQ`` beats
    ``BallLocalExpansionBBQ``."""
    base = 4 if spec.family == "laplace" else 3
    if compression == "ball_p2l_l2p":
        base = max(2, base - 1)
    if surface.quad_order <= 6:
        base += 1
    if surface.quad_order >= 10 or tol <= 1e-9:
        base = max(2, base)
    return int(base)


class FastBBQEvaluator:
    """Unified front-end for high-performance BBQ (Ball + RKE) evaluation."""

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        spec: FastBBQOperatorSpec,
        *,
        mode: FastBBQMode = "auto",
        expected_evals: int = 1,
        tol: float = 1e-9,
        compression: HybridCompressionMode = "adaptive_svd",
        dense_breakeven: float = 0.85,
        ball_order: int | None = None,
        far_mode: FarFieldMode = "fmm",
        max_memory_bytes: int | None = None,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        if mode not in (
            "ball_local",
            "target_specific",
            "hybrid_precompute",
            "auto",
        ):
            raise ValueError(f"Unsupported mode: {mode!r}")
        if int(expected_evals) < 1:
            raise ValueError("expected_evals must be >= 1")
        if max_memory_bytes is not None and int(max_memory_bytes) < 0:
            raise ValueError("max_memory_bytes must be >= 0 or None")

        self.surface, self.spec = surface, spec
        self.requested_mode: FastBBQMode = mode
        self.expected_evals = int(expected_evals)
        self.memory_budget_bytes = (
            default_bbq_memory_budget_bytes()
            if max_memory_bytes is None
            else int(max_memory_bytes)
        )
        self.memory_fallback = False
        self.breakeven_evals = estimate_breakeven_evals(
            surface, spec, tol=tol, compression=compression
        )

        if mode == "auto":
            if self.expected_evals < self.breakeven_evals:
                resolved: Literal[
                    "ball_local", "target_specific", "hybrid_precompute"
                ] = "ball_local"
            elif (
                self.memory_budget_bytes > 0
                and _estimate_hybrid_near_bytes(
                    surface, spec, compression=compression
                )
                > self.memory_budget_bytes
            ):
                resolved = "ball_local"
                self.memory_fallback = True
            else:
                resolved = "hybrid_precompute"
        else:
            resolved = mode
        self.resolved_mode: Literal[
            "ball_local", "target_specific", "hybrid_precompute"
        ] = resolved

        if far_mode not in ("fmm", "direct"):
            raise ValueError(f"Unsupported far_mode: {far_mode!r}")
        if far_mode == "direct" and resolved != "hybrid_precompute":
            raise ValueError(
                "far_mode='direct' is only supported in mode='hybrid_precompute'"
            )

        self.backend: BallLocalExpansionBBQ | TargetSpecificBBQ | HybridPrecomputeBBQ
        if resolved == "ball_local":
            self.backend = BallLocalExpansionBBQ(
                surface,
                spec,
                tol=tol,
                ball_order=ball_order,
                n_threads=n_threads,
                use_compiled=use_compiled,
            )
        elif resolved == "target_specific":
            self.backend = TargetSpecificBBQ(
                surface,
                spec,
                tol=tol,
                ball_order=ball_order,
                n_threads=n_threads,
                use_compiled=use_compiled,
            )
        else:
            self.backend = HybridPrecomputeBBQ(
                surface,
                spec,
                tol=tol,
                compression=compression,
                dense_breakeven=dense_breakeven,
                ball_order=ball_order,
                far_mode=far_mode,
                max_memory_bytes=self.memory_budget_bytes,
                n_threads=n_threads,
                use_compiled=use_compiled,
            )

    @property
    def setup_ms(self) -> float:
        """Setup wall time in milliseconds of the selected backend."""
        return float(self.backend.setup_ms)

    @property
    def last_stats(self) -> FastBBQApplyStats | None:
        """Telemetry recorded by the most recent ``apply()`` call."""
        return self.backend.last_stats

    @property
    def pair_class_stats(self) -> tuple[PairClassCompressionStats, ...]:
        """Per-pair-class storage stats (available in ``hybrid_precompute`` mode)."""
        return (
            self.backend.pair_class_stats
            if isinstance(self.backend, HybridPrecomputeBBQ)
            else ()
        )

    def apply(
        self, density: np.ndarray, *, n_threads: int | None = None
    ) -> np.ndarray:
        """Evaluate ``alpha*I + beta*D + gamma*S`` on ``density``."""
        return self.backend.apply(density, n_threads=n_threads)


class CompiledQBXBaseline:
    """Honest compiled ``O(p)`` Target-Specific QBX (TSQBX) baseline."""

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        spec: FastBBQOperatorSpec,
        *,
        tol: float = 1e-9,
        order_qbx: int | None = None,
        q_up: int | None = None,
        radius_factor: float = 0.40,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        t0 = time.perf_counter()
        self.surface, self.spec, self.tol = surface, spec, float(tol)
        self.n_threads = int(n_threads)
        self.order_qbx = (
            _select_ball_order(tol) if order_qbx is None else int(order_qbx)
        )
        self.use_compiled = _can_use_compiled(
            surface, self.order_qbx, bool(use_compiled)
        )
        self.q_up = (
            max(2 * surface.quad_order + 10, 32 if tol <= 5e-9 else 24)
            if q_up is None
            else int(q_up)
        )
        self.m_up = self.q_up**2

        self._octree = _CompiledOctreeFarField(
            surface,
            spec,
            tol=tol,
            order_fmm=self.order_qbx,
            n_threads=self.n_threads,
            use_compiled=self.use_compiled,
        )
        n_p, n_b, n_tot = surface.n_panels, surface.n_b, surface.n_nodes
        self._up_l1d, up_nodes, up_nrms, up_wts = _build_panel_upsampling_geometry(
            surface, self.q_up
        )
        self._ux2, self._uy2, self._uz2 = (
            np.ascontiguousarray(up_nodes[:, :, a], dtype=np.float64)
            for a in range(3)
        )
        self._up_nx2, self._up_ny2, self._up_nz2 = (
            np.ascontiguousarray(up_nrms[:, :, a], dtype=np.float64)
            for a in range(3)
        )
        self._up_nodes, self._up_nrms = up_nodes, up_nrms
        self._up_weights = np.ascontiguousarray(up_wts, dtype=np.float64)

        near_ptr, sm_ptr = (
            np.zeros(n_tot + 1, dtype=np.int32),
            np.zeros(n_p + 1, dtype=np.int32),
        )
        near_panels_l: list[int] = []
        sm_tgt_l: list[int] = []
        sm_src_l: list[int] = []
        qbx_rad = np.empty(n_tot, dtype=np.float64)
        for i in range(n_p):
            touch_i = sorted({i, *surface.touching_neighbors[i]})
            touch_set = set(touch_i)
            for j in self._octree.near_panels[i]:
                if j not in touch_set:
                    sm_tgt_l.extend(range(n_b))
                    sm_src_l.extend([j] * n_b)
            sm_ptr[i + 1] = len(sm_tgt_l)
            r_cand = float(radius_factor) * float(surface.panel_widths[i])
            chk_pts = surface.panel_nodes[touch_i].reshape(-1, 3)
            for a in range(n_b):
                t_idx, xt, nt_v = (
                    i * n_b + a,
                    surface.panel_nodes[i, a],
                    surface.panel_normals[i, a],
                )
                r_use = r_cand
                for _ in range(6):
                    if (
                        float(
                            np.min(
                                np.linalg.norm(
                                    chk_pts - (xt + r_use * nt_v)[None, :], axis=-1
                                )
                            )
                        )
                        >= 0.96 * r_use
                    ):
                        break
                    r_use *= 0.72
                qbx_rad[t_idx] = max(r_use, 0.05 * float(surface.panel_widths[i]))
                near_panels_l.extend(touch_i)
                near_ptr[t_idx + 1] = len(near_panels_l)

        centers = surface.nodes + qbx_rad[:, None] * surface.normals
        self._tx, self._ty, self._tz = (
            self._octree._sx,
            self._octree._sy,
            self._octree._sz,
        )
        self._cx, self._cy, self._cz = (
            np.ascontiguousarray(centers[:, a], dtype=np.float64) for a in range(3)
        )
        self._centers, self._rad = (
            centers,
            np.ascontiguousarray(qbx_rad, dtype=np.float64),
        )
        self._near_ptr, self._near_panels = (
            near_ptr,
            np.ascontiguousarray(near_panels_l, dtype=np.int32),
        )
        self._sm_ptr, self._sm_tgt_loc, self._sm_src_pan = (
            sm_ptr,
            np.ascontiguousarray(sm_tgt_l, dtype=np.int32),
            np.ascontiguousarray(sm_src_l, dtype=np.int32),
        )
        self.setup_ms = (time.perf_counter() - t0) * 1e3
        self.last_apply_ms = 0.0

    def apply(
        self, density: np.ndarray, *, n_threads: int | None = None
    ) -> np.ndarray:
        """Apply the one-sided compiled QBX baseline."""
        t0 = time.perf_counter()
        nt = self.n_threads if n_threads is None else int(n_threads)
        surf = self.surface
        n_p, q, n_b, n_tot = surf.n_panels, surf.quad_order, surf.n_b, surf.n_nodes
        dens = np.asarray(density).reshape(n_tot)
        is_c = self.spec.is_complex or bool(np.iscomplexobj(dens))
        dt = np.complex128 if is_c else np.float64
        lib = _get_bbq_fast_lib() if self.use_compiled else None

        usw_pan = (
            np.matmul(
                np.matmul(self._up_l1d[None, :, :], dens.reshape(n_p, q, q)),
                self._up_l1d.T[None, :, :],
            ).reshape(n_p, self.m_up)
            * self._up_weights
        ).astype(dt, copy=False)
        sw = (dens * surf.quad_weights).astype(dt, copy=False)
        out_r = np.zeros(n_tot, dtype=np.float64)
        out_i = np.zeros(n_tot, dtype=np.float64) if is_c else None

        leaf_lr, leaf_li = self._octree.compute_leaf_locals(dens, n_threads=nt)
        self._octree.evaluate_leaf_locals_at_nodes(
            leaf_lr, leaf_li, out_r, out_i, n_threads=nt
        )

        bc, gc = complex(self.spec.beta_dl), complex(self.spec.gamma_sl)
        b_v: Any = bc if is_c else float(bc.real)
        g_v: Any = gc if is_c else float(gc.real)
        ke_dummy = np.zeros(1, dtype=np.int64)

        if lib is not None and (not is_c or self.spec.family == "helmholtz"):
            if self._sm_tgt_loc.size > 0:
                _apply_smooth_rows_rc(
                    n_p,
                    n_b,
                    n_b,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    bc,
                    gc,
                    self._sm_ptr,
                    self._sm_tgt_loc,
                    self._sm_src_pan,
                    self._tx,
                    self._ty,
                    self._tz,
                    self._tx,
                    self._ty,
                    self._tz,
                    self._octree._snx,
                    self._octree._sny,
                    self._octree._snz,
                    sw,
                    out_r,
                    out_i,
                    ke_dummy,
                    nt,
                )
            out_qbx = np.zeros(n_tot, dtype=dt) if is_c else out_r
            lib.target_specific_addthm(
                self.order_qbx,
                self.spec.kernel_code,
                float(self.spec.param),
                b_v,
                g_v,
                self._tx,
                self._ty,
                self._tz,
                self._cx,
                self._cy,
                self._cz,
                self._near_ptr,
                self._near_panels,
                self._ux2,
                self._uy2,
                self._uz2,
                self._up_nx2,
                self._up_ny2,
                self._up_nz2,
                usw_pan,
                out_qbx,
                ke_dummy,
                nt,
            )
            if is_c and out_i is not None:
                out_r += out_qbx.real
                out_i += out_qbx.imag
        else:
            sw_pan = sw.reshape(n_p, n_b)
            for i in range(n_p):
                s0, s1 = int(self._sm_ptr[i]), int(self._sm_ptr[i + 1])
                if s0 < s1:
                    src_pans = np.unique(self._sm_src_pan[s0:s1])
                    diff = (
                        surf.panel_nodes[i][:, None, :]
                        - surf.panel_nodes[src_pans].reshape(-1, 3)[None, :, :]
                    )
                    s_wt = sw_pan[src_pans].ravel()
                    val_sm = np.zeros(n_b, dtype=dt)
                    if self.spec.has_dl:
                        val_sm += b_v * (
                            eval_windowed_kernel(
                                diff,
                                surf.panel_normals[src_pans].reshape(-1, 3)[
                                    None, :, :
                                ],
                                BBQKernelSpec(
                                    self.spec.family, "double", self.spec.param
                                ),
                                part="full",
                            )
                            @ s_wt
                        )
                    if self.spec.has_sl:
                        val_sm += g_v * (
                            eval_windowed_kernel(
                                diff,
                                None,
                                BBQKernelSpec(
                                    self.spec.family, "single", self.spec.param
                                ),
                                part="full",
                            )
                            @ s_wt
                        )
                    out_r[i * n_b : (i + 1) * n_b] += np.real(val_sm)
                    if is_c and out_i is not None:
                        out_i[i * n_b : (i + 1) * n_b] += np.imag(val_sm)
                ps, pe = (
                    int(self._near_ptr[i * n_b]),
                    int(self._near_ptr[i * n_b + 1]),
                )
                pans = self._near_panels[ps:pe]
                val_q = _eval_addthm_numpy_pair(
                    surf.panel_nodes[i],
                    self._centers[i * n_b : (i + 1) * n_b],
                    self._up_nodes[pans].reshape(-1, 3),
                    self._up_nrms[pans].reshape(-1, 3),
                    usw_pan[pans].ravel(),
                    self.spec,
                    self.order_qbx,
                )
                out_r[i * n_b : (i + 1) * n_b] += np.real(val_q)
                if is_c and out_i is not None:
                    out_i[i * n_b : (i + 1) * n_b] += np.imag(val_q)

        corr = complex(self.spec.alpha) - 0.5 * bc
        self.last_apply_ms = (time.perf_counter() - t0) * 1e3
        if is_c and out_i is not None:
            return (out_r + 1j * out_i) + corr * dens.astype(
                np.complex128, copy=False
            )
        return out_r + float(corr.real) * dens.astype(np.float64, copy=False)


class CompiledPolarDuffyReference:
    """Honest compiled uncompressed Polar-Duffy reference evaluator."""

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        spec: FastBBQOperatorSpec,
        *,
        tol: float = 1e-9,
        precompute: bool = True,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        self.surface, self.spec, self.tol = surface, spec, float(tol)
        self.precompute, self.n_threads, self.use_compiled = (
            bool(precompute),
            int(n_threads),
            bool(use_compiled),
        )
        self._impl: HybridPrecomputeBBQ | BallLocalExpansionBBQ = (
            HybridPrecomputeBBQ(
                surface,
                spec,
                tol=tol,
                compression="dense",
                n_threads=n_threads,
                use_compiled=use_compiled,
            )
            if self.precompute
            else BallLocalExpansionBBQ(
                surface,
                spec,
                tol=tol,
                p2l_ratio_cutoff=0.0,
                n_threads=n_threads,
                use_compiled=use_compiled,
            )
        )
        self.setup_ms = float(self._impl.setup_ms)
        self.storage_floats = int(self._impl.storage_floats)
        self.last_apply_ms = 0.0

    def apply(
        self, density: np.ndarray, *, n_threads: int | None = None
    ) -> np.ndarray:
        """Apply the compiled uncompressed Polar-Duffy reference."""
        t0 = time.perf_counter()
        out = self._impl.apply(density, n_threads=n_threads)
        self.last_apply_ms = (time.perf_counter() - t0) * 1e3
        return out
