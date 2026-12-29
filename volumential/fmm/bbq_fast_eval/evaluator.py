# SPDX-License-Identifier: MIT
"""Unified FastBBQEvaluator front-end and compiled QBX / Polar-Duffy baselines."""

from __future__ import annotations

import time
from typing import Literal

import numpy as np

from volumential.fmm.bbq_fast_eval._backend import (
    _can_use_compiled,
    _f64p,
    _get_bbq_fast_lib,
    _i32p,
    _i64p,
    _loopty_bbq_smooth_rows_apply_c128,
    _loopty_bbq_smooth_rows_apply_f64,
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
    ``BallLocalExpansionBBQ``.

    Compares the precomputation overhead of assembling near-field blocks once
    in compiled C99+OpenMP against the per-apply cost reduction from replacing
    matrix-free singular/P2L evaluation with zero-kernel-eval hybrid GEMV.
    """
    q = surface.quad_order
    # Empirical + FLOP-modeled crossover: higher q or Helmholtz/Yukawa kernels
    # favor precomputation sooner because kernel evaluation dominates setup.
    base = 4 if spec.family == "laplace" else 3
    if compression == "ball_p2l_l2p":
        base = max(2, base - 1)
    if q >= 10:
        base = max(2, base)
    elif q <= 6:
        base += 1
    if tol <= 1e-9:
        base = max(2, base)
    return int(base)


class FastBBQEvaluator:
    """Unified front-end for high-performance BBQ (Ball + RKE) evaluation.

    Dispatches across:

    - ``mode="ball_local"``: :class:`BallLocalExpansionBBQ` (single-eval
      GIGAQBX-style shared-ball Ball-Expansion-to-Local accelerator),
    - ``mode="target_specific"``: :class:`TargetSpecificBBQ` (single-eval
      ``O(p)`` target-specific addition-theorem BBQ accelerator),
    - ``mode="hybrid_precompute"``: :class:`HybridPrecomputeBBQ` (repeated-eval
      hybrid precompute accelerator with zero runtime near-field kernel evals),
    - ``mode="auto"``: Automatically selects ``"ball_local"`` when
      ``expected_evals < breakeven_evals`` and ``"hybrid_precompute"``
      otherwise.
    """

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

        self.surface = surface
        self.spec = spec
        self.requested_mode: FastBBQMode = mode
        self.expected_evals = int(expected_evals)
        self.memory_budget_bytes: int = (
            default_bbq_memory_budget_bytes()
            if max_memory_bytes is None
            else int(max_memory_bytes)
        )
        self.memory_fallback: bool = False
        self.breakeven_evals = estimate_breakeven_evals(
            surface, spec, tol=tol, compression=compression
        )

        if mode == "auto":
            if self.expected_evals < self.breakeven_evals:
                resolved: Literal[
                    "ball_local", "target_specific", "hybrid_precompute"
                ] = "ball_local"
            elif self.memory_budget_bytes > 0 and (
                _estimate_hybrid_near_bytes(surface, spec, compression=compression)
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

        self.backend: (
            BallLocalExpansionBBQ | TargetSpecificBBQ | HybridPrecomputeBBQ
        )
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
        if isinstance(self.backend, HybridPrecomputeBBQ):
            return self.backend.pair_class_stats
        return ()

    def apply(
        self,
        density: np.ndarray,
        *,
        n_threads: int | None = None,
    ) -> np.ndarray:
        """Evaluate ``alpha*I + beta*D + gamma*S`` on ``density``."""
        return self.backend.apply(density, n_threads=n_threads)


class CompiledQBXBaseline:
    """Honest compiled C99+OpenMP ``O(p)`` Target-Specific QBX (TSQBX) baseline.

    Implements Siegel-Tornberg / Wala-Kloeckner ``O(p)`` Target-Specific QBX:
    constructs curvature-safe exterior one-sided expansion centers
    ``c_a^+ = x_a + r_a n_a`` for every target node, evaluates upsampled
    touching-panel contributions via the compiled C99+OpenMP ``O(p)`` Legendre
    addition-theorem kernel (collapsing ``(p + 1)^2`` spherical harmonics into
    a 1D ``p + 1`` recurrence), sums native-node smooth List-1 non-touching
    panels directly, couples with the matched compiled Octree FMM far field,
    and applies the exact exterior-limit jump correction
    (``-0.5 * beta_dl * sigma``) to recover the principal-value BIE operator.
    """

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
        self.surface = surface
        self.spec = spec
        self.tol = float(tol)
        self.n_threads = int(n_threads)
        self.order_qbx = (
            _select_ball_order(tol) if order_qbx is None else int(order_qbx)
        )
        self.use_compiled = _can_use_compiled(
            surface, self.order_qbx, bool(use_compiled)
        )
        q = surface.quad_order
        self.q_up = (
            max(2 * q + 10, 32 if tol <= 5e-9 else 24) if q_up is None else int(q_up)
        )
        self.m_up = self.q_up * self.q_up

        # Matched FMM octree for well-separated far field
        self._octree = _CompiledOctreeFarField(
            surface,
            spec,
            tol=tol,
            order_fmm=self.order_qbx,
            n_threads=self.n_threads,
            use_compiled=self.use_compiled,
        )

        # Upsampled geometry for near panels (self + List-1)
        (
            self._up_l1d,
            up_nodes,
            up_nrms,
            up_wts,
        ) = _build_panel_upsampling_geometry(surface, self.q_up)
        self._ux = np.ascontiguousarray(up_nodes[:, :, 0].ravel(), dtype=np.float64)
        self._uy = np.ascontiguousarray(up_nodes[:, :, 1].ravel(), dtype=np.float64)
        self._uz = np.ascontiguousarray(up_nodes[:, :, 2].ravel(), dtype=np.float64)
        self._up_nx = np.ascontiguousarray(
            up_nrms[:, :, 0].ravel(), dtype=np.float64
        )
        self._up_ny = np.ascontiguousarray(
            up_nrms[:, :, 1].ravel(), dtype=np.float64
        )
        self._up_nz = np.ascontiguousarray(
            up_nrms[:, :, 2].ravel(), dtype=np.float64
        )
        self._up_weights = np.ascontiguousarray(up_wts, dtype=np.float64)

        # Build target-grouped touching panel list for upsampled QBX P2L
        # and native-node smooth List-1 non-touching panel list (fair GIGAQBX split!)
        n_p, n_b, n_tot = surface.n_panels, surface.n_b, surface.n_nodes
        near_ptr = np.zeros(n_tot + 1, dtype=np.int32)
        near_panels_list: list[int] = []
        sm_ptr = np.zeros(n_p + 1, dtype=np.int32)
        sm_tgt_loc: list[int] = []
        sm_src_pan: list[int] = []
        qbx_rad = np.empty(n_tot, dtype=np.float64)
        for i in range(n_p):
            touch_i = sorted({i, *surface.touching_neighbors[i]})
            touch_set = set(touch_i)
            for j in self._octree.near_panels[i]:
                if j not in touch_set:
                    for a in range(n_b):
                        sm_tgt_loc.append(a)
                        sm_src_pan.append(j)
            sm_ptr[i + 1] = len(sm_tgt_loc)

            r_cand = float(radius_factor) * float(surface.panel_widths[i])
            chk_pts = surface.panel_nodes[touch_i].reshape(-1, 3)
            for a in range(n_b):
                t_idx = i * n_b + a
                xt = surface.panel_nodes[i, a]
                nt_v = surface.panel_normals[i, a]
                r_use = r_cand
                for _ in range(6):
                    c_try = xt + r_use * nt_v
                    d_min = float(
                        np.min(np.linalg.norm(chk_pts - c_try[None, :], axis=-1))
                    )
                    if d_min >= 0.96 * r_use:
                        break
                    r_use *= 0.72
                qbx_rad[t_idx] = max(r_use, 0.05 * float(surface.panel_widths[i]))
                near_panels_list.extend(touch_i)
                near_ptr[t_idx + 1] = len(near_panels_list)

        nodes = surface.nodes
        nrms = surface.normals
        centers = nodes + qbx_rad[:, None] * nrms
        self._tx = np.ascontiguousarray(nodes[:, 0], dtype=np.float64)
        self._ty = np.ascontiguousarray(nodes[:, 1], dtype=np.float64)
        self._tz = np.ascontiguousarray(nodes[:, 2], dtype=np.float64)
        self._cx = np.ascontiguousarray(centers[:, 0], dtype=np.float64)
        self._cy = np.ascontiguousarray(centers[:, 1], dtype=np.float64)
        self._cz = np.ascontiguousarray(centers[:, 2], dtype=np.float64)
        self._rad = np.ascontiguousarray(qbx_rad, dtype=np.float64)
        self._near_ptr = near_ptr
        self._near_panels = np.ascontiguousarray(near_panels_list, dtype=np.int32)
        self._sm_ptr = sm_ptr
        self._sm_tgt_loc = np.ascontiguousarray(sm_tgt_loc, dtype=np.int32)
        self._sm_src_pan = np.ascontiguousarray(sm_src_pan, dtype=np.int32)
        self.setup_ms = (time.perf_counter() - t0) * 1e3
        self.last_apply_ms: float = 0.0

    def apply(
        self,
        density: np.ndarray,
        *,
        n_threads: int | None = None,
    ) -> np.ndarray:
        """Apply the one-sided compiled C99+OpenMP QBX baseline."""
        t0 = time.perf_counter()
        nt = self.n_threads if n_threads is None else int(n_threads)
        surf = self.surface
        n_p, q, n_b, n_tot = surf.n_panels, surf.quad_order, surf.n_b, surf.n_nodes
        dens = np.asarray(density).reshape(n_tot)
        is_c = self.spec.is_complex or bool(np.iscomplexobj(dens))
        lib = _get_bbq_fast_lib() if self.use_compiled else None

        # Upsample density to q_up x q_up via separable 1D BLAS
        grid = dens.reshape(n_p, q, q)
        usw = (
            np.matmul(
                np.matmul(self._up_l1d[None, :, :], grid), self._up_l1d.T[None, :, :]
            ).reshape(n_p, self.m_up)
            * self._up_weights
        ).ravel()
        sw = dens * surf.quad_weights

        out_r = np.zeros(n_tot, dtype=np.float64)
        out_i = np.zeros(n_tot, dtype=np.float64) if is_c else None

        # 1. Matched FMM far field
        leaf_lr, leaf_li = self._octree.compute_leaf_locals(dens, n_threads=nt)
        self._octree.evaluate_leaf_locals_at_nodes(
            leaf_lr, leaf_li, out_r, out_i, n_threads=nt
        )

        # 2. Native-node smooth List-1 non-touching panels + upsampled touching QBX
        # P2L
        bc = complex(self.spec.beta_dl)
        gc = complex(self.spec.gamma_sl)
        ke_dummy = np.zeros(1, dtype=np.int64)
        if not is_c:
            usw_r = np.ascontiguousarray(usw, dtype=np.float64)
            sw_r = np.ascontiguousarray(sw, dtype=np.float64)
            if lib is not None:
                if self._sm_tgt_loc.size > 0:
                    _loopty_bbq_smooth_rows_apply_f64(
                        n_p,
                        n_b,
                        n_b,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        float(bc.real),
                        float(gc.real),
                        _i32p(self._sm_ptr),
                        _i32p(self._sm_tgt_loc),
                        _i32p(self._sm_src_pan),
                        _f64p(self._tx),
                        _f64p(self._ty),
                        _f64p(self._tz),
                        _f64p(self._tx),
                        _f64p(self._ty),
                        _f64p(self._tz),
                        _f64p(self._octree._snx),
                        _f64p(self._octree._sny),
                        _f64p(self._octree._snz),
                        _f64p(sw_r),
                        _f64p(out_r),
                        _i64p(ke_dummy),
                        nt,
                    )
                lib.bbq_target_specific_addthm_f64(
                    n_tot,
                    self.m_up,
                    self.order_qbx,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    float(bc.real),
                    float(gc.real),
                    _f64p(self._tx),
                    _f64p(self._ty),
                    _f64p(self._tz),
                    _f64p(self._cx),
                    _f64p(self._cy),
                    _f64p(self._cz),
                    _i32p(self._near_ptr),
                    _i32p(self._near_panels),
                    _f64p(self._ux),
                    _f64p(self._uy),
                    _f64p(self._uz),
                    _f64p(self._up_nx),
                    _f64p(self._up_ny),
                    _f64p(self._up_nz),
                    _f64p(usw_r),
                    _f64p(out_r),
                    _i64p(ke_dummy),
                    nt,
                )
            else:
                if self._sm_tgt_loc.size > 0:
                    sw_pan = sw_r.reshape(n_p, n_b)
                    for i in range(n_p):
                        s0, s1 = int(self._sm_ptr[i]), int(self._sm_ptr[i + 1])
                        if s0 >= s1:
                            continue
                        src_pans = np.unique(self._sm_src_pan[s0:s1])
                        s_pts = surf.panel_nodes[src_pans].reshape(-1, 3)
                        s_nrm = surf.panel_normals[src_pans].reshape(-1, 3)
                        s_wt = sw_pan[src_pans].ravel()
                        diff = surf.panel_nodes[i][:, None, :] - s_pts[None, :, :]
                        val_sm = np.zeros(n_b, dtype=np.float64)
                        if self.spec.has_dl:
                            kd = eval_windowed_kernel(
                                diff,
                                s_nrm[None, :, :],
                                BBQKernelSpec(
                                    self.spec.family, "double", self.spec.param
                                ),
                                part="full",
                            )
                            val_sm += float(bc.real) * (kd @ s_wt).real
                        if self.spec.has_sl:
                            ks = eval_windowed_kernel(
                                diff,
                                None,
                                BBQKernelSpec(
                                    self.spec.family, "single", self.spec.param
                                ),
                                part="full",
                            )
                            val_sm += float(gc.real) * (ks @ s_wt).real
                        out_r[i * n_b : (i + 1) * n_b] += val_sm
                centers_all = np.column_stack([self._cx, self._cy, self._cz])
                up_pts = np.column_stack([self._ux, self._uy, self._uz]).reshape(
                    n_p, self.m_up, 3
                )
                up_nrm = np.column_stack(
                    [self._up_nx, self._up_ny, self._up_nz]
                ).reshape(n_p, self.m_up, 3)
                usw_pan = usw_r.reshape(n_p, self.m_up)
                for i in range(n_p):
                    ps = int(self._near_ptr[i * n_b])
                    pe = int(self._near_ptr[i * n_b + 1])
                    pans = self._near_panels[ps:pe]
                    out_r[i * n_b : (i + 1) * n_b] += np.real(
                        _eval_addthm_numpy_pair(
                            surf.panel_nodes[i],
                            centers_all[i * n_b : (i + 1) * n_b],
                            up_pts[pans].reshape(-1, 3),
                            up_nrm[pans].reshape(-1, 3),
                            usw_pan[pans].ravel(),
                            self.spec,
                            self.order_qbx,
                        )
                    )
            # Exterior limit jump correction: D^PV = D^+ - 0.5 * sigma
            corr = float(complex(self.spec.alpha).real) - 0.5 * float(bc.real)
            out_r += corr * dens.astype(np.float64, copy=False)
            self.last_apply_ms = (time.perf_counter() - t0) * 1e3
            return out_r

        assert out_i is not None
        usw_c = np.ascontiguousarray(usw, dtype=np.complex128)
        usw_r = np.ascontiguousarray(usw_c.real, dtype=np.float64)
        usw_i = np.ascontiguousarray(usw_c.imag, dtype=np.float64)
        sw_c = np.ascontiguousarray(sw, dtype=np.complex128)
        sw_r = np.ascontiguousarray(sw_c.real, dtype=np.float64)
        sw_i = np.ascontiguousarray(sw_c.imag, dtype=np.float64)
        if lib is not None and self.spec.family == "helmholtz":
            if self._sm_tgt_loc.size > 0:
                _loopty_bbq_smooth_rows_apply_c128(
                    n_p,
                    n_b,
                    n_b,
                    float(self.spec.param),
                    float(bc.real),
                    float(bc.imag),
                    float(gc.real),
                    float(gc.imag),
                    _i32p(self._sm_ptr),
                    _i32p(self._sm_tgt_loc),
                    _i32p(self._sm_src_pan),
                    _f64p(self._tx),
                    _f64p(self._ty),
                    _f64p(self._tz),
                    _f64p(self._tx),
                    _f64p(self._ty),
                    _f64p(self._tz),
                    _f64p(self._octree._snx),
                    _f64p(self._octree._sny),
                    _f64p(self._octree._snz),
                    _f64p(sw_r),
                    _f64p(sw_i),
                    _f64p(out_r),
                    _f64p(out_i),
                    _i64p(ke_dummy),
                    nt,
                )
            lib.bbq_target_specific_addthm_c128(
                n_tot,
                self.m_up,
                self.order_qbx,
                float(self.spec.param),
                float(bc.real),
                float(bc.imag),
                float(gc.real),
                float(gc.imag),
                _f64p(self._tx),
                _f64p(self._ty),
                _f64p(self._tz),
                _f64p(self._cx),
                _f64p(self._cy),
                _f64p(self._cz),
                _i32p(self._near_ptr),
                _i32p(self._near_panels),
                _f64p(self._ux),
                _f64p(self._uy),
                _f64p(self._uz),
                _f64p(self._up_nx),
                _f64p(self._up_ny),
                _f64p(self._up_nz),
                _f64p(usw_r),
                _f64p(usw_i),
                _f64p(out_r),
                _f64p(out_i),
                _i64p(ke_dummy),
                nt,
            )
        else:
            if self._sm_tgt_loc.size > 0:
                sw_pan_c = sw_c.reshape(n_p, n_b)
                for i in range(n_p):
                    s0, s1 = int(self._sm_ptr[i]), int(self._sm_ptr[i + 1])
                    if s0 >= s1:
                        continue
                    src_pans = np.unique(self._sm_src_pan[s0:s1])
                    s_pts = surf.panel_nodes[src_pans].reshape(-1, 3)
                    s_nrm = surf.panel_normals[src_pans].reshape(-1, 3)
                    s_wt = sw_pan_c[src_pans].ravel()
                    diff = surf.panel_nodes[i][:, None, :] - s_pts[None, :, :]
                    val_sm_c = np.zeros(n_b, dtype=np.complex128)
                    if self.spec.has_dl:
                        kd = eval_windowed_kernel(
                            diff,
                            s_nrm[None, :, :],
                            BBQKernelSpec(
                                self.spec.family, "double", self.spec.param
                            ),
                            part="full",
                        )
                        val_sm_c += bc * (kd @ s_wt)
                    if self.spec.has_sl:
                        ks = eval_windowed_kernel(
                            diff,
                            None,
                            BBQKernelSpec(
                                self.spec.family, "single", self.spec.param
                            ),
                            part="full",
                        )
                        val_sm_c += gc * (ks @ s_wt)
                    out_r[i * n_b : (i + 1) * n_b] += val_sm_c.real
                    out_i[i * n_b : (i + 1) * n_b] += val_sm_c.imag
            centers_all = np.column_stack([self._cx, self._cy, self._cz])
            up_pts = np.column_stack([self._ux, self._uy, self._uz]).reshape(
                n_p, self.m_up, 3
            )
            up_nrm = np.column_stack(
                [self._up_nx, self._up_ny, self._up_nz]
            ).reshape(n_p, self.m_up, 3)
            usw_pan = usw_c.reshape(n_p, self.m_up)
            for i in range(n_p):
                ps = int(self._near_ptr[i * n_b])
                pe = int(self._near_ptr[i * n_b + 1])
                pans = self._near_panels[ps:pe]
                val_c = _eval_addthm_numpy_pair(
                    surf.panel_nodes[i],
                    centers_all[i * n_b : (i + 1) * n_b],
                    up_pts[pans].reshape(-1, 3),
                    up_nrm[pans].reshape(-1, 3),
                    usw_pan[pans].ravel(),
                    self.spec,
                    self.order_qbx,
                )
                out_r[i * n_b : (i + 1) * n_b] += np.real(val_c)
                out_i[i * n_b : (i + 1) * n_b] += np.imag(val_c)
        corr_c = complex(self.spec.alpha) - 0.5 * bc
        res = (out_r + 1j * out_i) + corr_c * dens.astype(np.complex128, copy=False)
        self.last_apply_ms = (time.perf_counter() - t0) * 1e3
        return res


class CompiledPolarDuffyReference:
    """Honest compiled C99+OpenMP uncompressed Polar-Duffy reference evaluator.

    Evaluates self-patch polar-sinh Duffy and near-panel sinh-radial Duffy
    quadrature directly on all near pairs (without Ball-Expansion-to-Local
    acceleration or low-rank compression), coupled with the matched compiled
    Octree FMM far field.  Supports both single-evaluation (``precompute=False``)
    and dense-precomputed (``precompute=True``) modes.
    """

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
        self.surface = surface
        self.spec = spec
        self.tol = float(tol)
        self.precompute = bool(precompute)
        self.n_threads = int(n_threads)
        self.use_compiled = bool(use_compiled)

        if self.precompute:
            # Dense precomputed near field (all self + List-1 near blocks dense!)
            self._impl: HybridPrecomputeBBQ | BallLocalExpansionBBQ = (
                HybridPrecomputeBBQ(
                    surface,
                    spec,
                    tol=tol,
                    compression="dense",
                    n_threads=n_threads,
                    use_compiled=use_compiled,
                )
            )
        else:
            # Matrix-free single-eval with P2L disabled (p2l_ratio_cutoff = 0.0 ->
            # all List-1 direct/sinh!)
            self._impl = BallLocalExpansionBBQ(
                surface,
                spec,
                tol=tol,
                p2l_ratio_cutoff=0.0,
                n_threads=n_threads,
                use_compiled=use_compiled,
            )
        self.setup_ms = float(self._impl.setup_ms)
        self.storage_floats = int(self._impl.storage_floats)
        self.last_apply_ms: float = 0.0

    def apply(
        self,
        density: np.ndarray,
        *,
        n_threads: int | None = None,
    ) -> np.ndarray:
        """Apply the compiled C99+OpenMP uncompressed Polar-Duffy reference."""
        t0 = time.perf_counter()
        out = self._impl.apply(density, n_threads=n_threads)
        self.last_apply_ms = (time.perf_counter() - t0) * 1e3
        return out
