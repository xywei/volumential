# SPDX-License-Identifier: MIT
"""Pair-class-aware near-field precomputation helpers for HybridPrecomputeBBQ."""

from __future__ import annotations

import math
import time
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import linalg as sla

from volumential.fmm.bbq_fast_eval._backend import (
    _can_use_compiled,
    _f64p,
    _get_bbq_fast_lib,
    _i32p,
    _i64p,
)
from volumential.fmm.bbq_fast_eval._octree_fmm import _CompiledOctreeFarField
from volumential.fmm.bbq_fast_eval._quadrature import (
    _barycentric_weights_1d,
    _build_panel_upsampling_geometry,
    _build_self_polar_sinh_table,
    _select_ball_order,
    _select_quadrature_params,
)
from volumential.fmm.bbq_fast_eval.specs import (
    FarFieldMode,
    FastBBQApplyStats,
    FastBBQOperatorSpec,
    HybridCompressionMode,
    PairClassCompressionStats,
    PairClassKind,
    default_bbq_memory_budget_bytes,
)
from volumential.fmm.compressed_bbq import (
    BBQKernelSpec,
    IntrinsicPatchSurface,
    _compute_panel_corners,
    classify_panel_pair,
    closest_point_on_patch_batch,
    eval_bbq_outgoing_and_grad,
    eval_bbq_regular_basis,
    eval_windowed_kernel,
)


def _randomized_or_exact_svd_compress(
    block: np.ndarray,
    *,
    tol: float,
    ref_norm: float,
    dense_breakeven: float = 0.85,
) -> tuple[np.ndarray, np.ndarray | None, int, bool]:
    """Compress an ``(m, n)`` block via rank-checked randomized ID/SVD.

    Enforces the strict dense-fallback guard
    ``if k * (m + n) >= dense_breakeven * m * n: store dense``, guaranteeing
    compressed storage is strictly ``<=`` dense storage on every pair.

    Returns ``(u_factor, v_factor, rank, is_dense)``.
    """
    m, n = block.shape
    frob_norm = float(np.linalg.norm(block, "fro"))
    thresh = float(tol) * max(
        float(ref_norm), frob_norm / math.sqrt(max(min(m, n), 1)), 1e-15
    )
    max_k = math.floor((float(dense_breakeven) * float(m * n)) / float(m + n))
    if max_k <= 0:
        return np.ascontiguousarray(block), None, min(m, n), True

    # Fast rank-checked randomized range finder for moderate/large blocks
    k_probe = min(max_k + 8, m, n)
    if k_probe < int(0.65 * min(m, n)) and min(m, n) >= 48:
        rng = np.random.default_rng(17)
        omega = rng.standard_normal((n, k_probe))
        y_mat = block @ omega
        q_mat, _ = np.linalg.qr(y_mat, mode="reduced")
        b_small = q_mat.conj().T @ block
        res_est = float(np.linalg.norm(block - q_mat @ b_small, "fro"))
        if res_est <= 0.5 * thresh:
            ub, sv, vh = sla.svd(b_small, full_matrices=False, check_finite=False)
            k = int(np.sum(sv > thresh))
            if k == 0:
                dt = block.dtype
                return (
                    np.empty((m, 0), dtype=dt),
                    np.empty((0, n), dtype=dt),
                    0,
                    False,
                )
            if k * (m + n) < float(dense_breakeven) * float(m * n):
                u_k = np.ascontiguousarray((q_mat @ ub[:, :k]) * sv[None, :k])
                v_k = np.ascontiguousarray(vh[:k, :])
                return u_k, v_k, k, False
            return np.ascontiguousarray(block), None, min(m, n), True

    # Exact thin SVD fallback when numerical rank approaches break-even
    u_full, sv, vh = sla.svd(block, full_matrices=False, check_finite=False)
    k = int(np.sum(sv > thresh))
    if k == 0:
        dt = block.dtype
        return np.empty((m, 0), dtype=dt), np.empty((0, n), dtype=dt), 0, False
    if k * (m + n) < float(dense_breakeven) * float(m * n):
        u_k = np.ascontiguousarray(u_full[:, :k] * sv[None, :k])
        v_k = np.ascontiguousarray(vh[:k, :])
        return u_k, v_k, k, False
    return np.ascontiguousarray(block), None, min(m, n), True


def _select_analytic_ball_order_for_pair(
    rho: float, tol: float, max_order: int
) -> int | None:
    """Return analytic ball order ``p_ij`` for separation ``rho = R_i / d_min``.

    Returns ``None`` if the pair is too close for an accurate ball transfer
    within ``max_order``.
    """
    if rho <= 0.0 or rho >= 0.40:
        return None
    # Calibrated so summed per-pair solid-harmonic/Bessel double-layer errors
    # stay safely below ``tol`` across all contributing near patches.
    est = math.ceil(0.80 * (math.log(max(0.10 * tol, 1e-16)) / math.log(rho)))
    p_ord = max(3, int(est))
    if p_ord > max_order:
        return None
    return p_ord


def _pack_csr_row_tasks(
    n_panels: int, i_arr: np.ndarray, *payloads: np.ndarray
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Pack per-panel row tasks into contiguous CSR arrays."""
    ptr = np.zeros(n_panels + 1, dtype=np.int32)
    if i_arr.size == 0:
        return ptr, [np.ascontiguousarray(p) for p in payloads]
    ord_idx = np.argsort(i_arr, kind="stable")
    cnts = np.bincount(i_arr, minlength=n_panels).astype(np.int32)
    np.cumsum(cnts, out=ptr[1:])
    return ptr, [np.ascontiguousarray(p[ord_idx]) for p in payloads]



class _HybridPrecomputeSetupBase:
    """Near-field precomputation setup for ``HybridPrecomputeBBQ``."""

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        spec: FastBBQOperatorSpec,
        *,
        tol: float = 1e-9,
        compression: HybridCompressionMode = "adaptive_svd",
        dense_breakeven: float = 0.85,
        ball_order: int | None = None,
        far_mode: FarFieldMode = "fmm",
        cache_m2l: bool = False,
        max_memory_bytes: int | None = None,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        if compression not in ("ball_p2l_l2p", "adaptive_svd", "dense"):
            raise ValueError(f"Unsupported compression mode: {compression!r}")
        if far_mode not in ("fmm", "direct"):
            raise ValueError(f"Unsupported far_mode: {far_mode!r}")
        if max_memory_bytes is not None and int(max_memory_bytes) < 0:
            raise ValueError("max_memory_bytes must be >= 0 or None")

        t_setup0 = time.perf_counter()
        self.surface = surface
        self.spec = spec
        self.tol = float(tol)
        self.compression: HybridCompressionMode = compression
        self.dense_breakeven = float(dense_breakeven)
        self.far_mode: FarFieldMode = far_mode
        self.memory_budget_bytes: int = (
            default_bbq_memory_budget_bytes()
            if max_memory_bytes is None
            else int(max_memory_bytes)
        )
        self.memory_capped: bool = False
        self.n_streaming_near_pairs: int = 0
        self.n_threads = int(n_threads)
        self.ball_order = (
            _select_ball_order(tol) if ball_order is None else int(ball_order)
        )
        self.use_compiled = _can_use_compiled(
            surface, self.ball_order, bool(use_compiled)
        )
        self.n_modes = (self.ball_order + 1) * (self.ball_order + 1)

        n_p = surface.n_panels
        q = surface.quad_order
        n_b = surface.n_b
        is_cplx = spec.is_complex
        dt = np.dtype(np.complex128 if is_cplx else np.float64)
        c_stor = 2 if is_cplx else 1
        lib = _get_bbq_fast_lib() if self.use_compiled else None

        # 1. Far-field engine (compiled FMM; on-the-fly grouped M2L avoids O(n_m^2)
        #    setup while keeping GMRES far-field apply at a few milliseconds)
        self._octree = _CompiledOctreeFarField(
            surface,
            spec,
            tol=tol,
            order_fmm=self.ball_order,
            cache_m2l=bool(cache_m2l and far_mode == "fmm"),
            n_threads=self.n_threads,
            use_compiled=self.use_compiled,
        )
        self._leaf_reg_mats = np.empty((n_p, n_b, self.n_modes), dtype=np.float64)
        if far_mode == "fmm" and self._octree.enabled:
            leaf_c_p = np.ascontiguousarray(
                self._octree.leaf_centers[self._octree.panel_to_leaf],
                dtype=np.float64,
            )
            leaf_r_p = np.full(
                n_p, float(self._octree.leaf_radius), dtype=np.float64
            )
            if lib is not None:
                lib.bbq_eval_reg_basis_balls_f64(
                    n_p,
                    n_b,
                    self.ball_order,
                    spec.kernel_code,
                    float(spec.param),
                    _f64p(leaf_c_p),
                    _f64p(leaf_r_p),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._leaf_reg_mats),
                    self.n_threads,
                )
            else:
                for b in range(n_p):
                    rv, _ = eval_bbq_regular_basis(
                        surface.panel_nodes[b] - leaf_c_p[b][None, :],
                        float(leaf_r_p[b]),
                        self.ball_order,
                        family=spec.family,
                        param=spec.param,
                    )
                    self._leaf_reg_mats[b] = rv

        # 2. Quadrature parameters + compiled self-patch dense blocks
        (
            n_rad,
            n_ang,
            psi_pw,
            n_sinh,
            sinh_pw,
            d_sinh_cut,
            d_mid_cut,
        ) = _select_quadrature_params(surface, tol)
        st = _build_self_polar_sinh_table(q, n_rad, n_ang, psi_pw)
        bary_w = _barycentric_weights_1d(surface.gl_x)
        gl_n, gw_n = leggauss(n_sinh)
        gl_n = np.ascontiguousarray(gl_n, dtype=np.float64)
        gw_n = np.ascontiguousarray(gw_n, dtype=np.float64)

        self_blocks_re = np.zeros((n_p, n_b, n_b), dtype=np.float64)
        self_blocks_im = (
            np.zeros((n_p, n_b, n_b), dtype=np.float64)
            if is_cplx
            else np.empty(0, dtype=np.float64)
        )
        bc = complex(spec.beta_dl)
        gc = complex(spec.gamma_sl)
        if lib is not None and not is_cplx:
            lib.bbq_build_self_blocks_f64(
                n_p,
                q,
                st.n_tris,
                spec.kernel_code,
                float(spec.param),
                float(bc.real),
                float(gc.real),
                _i32p(st.tri_tgt_node),
                _i32p(st.tri_is_u_perp),
                _i32p(st.tri_n_rad),
                _i32p(st.tri_n_psi),
                _i64p(st.tri_lp_off),
                _i64p(st.tri_lpar_off),
                _i64p(st.tri_w_off),
                _f64p(st.all_l_perp),
                _f64p(st.all_d_perp),
                _f64p(st.all_l_par),
                _f64p(st.all_d_par),
                _f64p(st.all_w_tri),
                _f64p(surface.panel_nodes),
                _f64p(self_blocks_re),
                self.n_threads,
            )
        elif lib is not None and spec.family == "helmholtz":
            lib.bbq_build_self_blocks_c128(
                n_p,
                q,
                st.n_tris,
                float(spec.param),
                float(bc.real),
                float(bc.imag),
                float(gc.real),
                float(gc.imag),
                _i32p(st.tri_tgt_node),
                _i32p(st.tri_is_u_perp),
                _i32p(st.tri_n_rad),
                _i32p(st.tri_n_psi),
                _i64p(st.tri_lp_off),
                _i64p(st.tri_lpar_off),
                _i64p(st.tri_w_off),
                _f64p(st.all_l_perp),
                _f64p(st.all_d_perp),
                _f64p(st.all_l_par),
                _f64p(st.all_d_par),
                _f64p(st.all_w_tri),
                _f64p(surface.panel_nodes),
                _f64p(self_blocks_re),
                _f64p(self_blocks_im),
                self.n_threads,
            )
        else:
            from volumential.fmm.compressed_bbq import _build_self_patch_blocks

            sb_tot = np.zeros((n_p, n_b, n_b), dtype=dt)
            for coeff, lk in ((bc, "double"), (gc, "single")):
                if abs(coeff) == 0.0:
                    continue
                lk_t: Literal["single", "double"] = (
                    "double" if lk == "double" else "single"
                )
                ks = BBQKernelSpec(spec.family, lk_t, spec.param)
                sb_part, _, _ = _build_self_patch_blocks(
                    surface,
                    ks,
                    part="full",
                    n_rad=n_rad,
                    n_ang=n_ang,
                    psi_panel_width=psi_pw,
                )
                sb_tot += (coeff if is_cplx else float(coeff.real)) * sb_part
            self_blocks_re = np.ascontiguousarray(sb_tot.real, dtype=np.float64)
            if is_cplx:
                self_blocks_im = np.ascontiguousarray(sb_tot.imag, dtype=np.float64)

        self._self_blocks = (
            self_blocks_re + 1j * self_blocks_im if is_cplx else self_blocks_re
        )
        op_scale_floor = (
            0.5 * abs(bc) if spec.has_dl else 0.25 * abs(gc) * surface.mean_panel_h
        )
        # Fast power-iteration spectral norm estimate (avoids O(n_p) full SVDs!)
        patch_norms = np.empty(n_p, dtype=np.float64)
        v_init = np.ones(n_b, dtype=dt) / math.sqrt(float(n_b))
        for i in range(n_p):
            sb_i = self._self_blocks[i]
            vec = v_init
            est = 0.0
            for _ in range(4):
                w_v = sb_i @ vec
                nrm = float(np.linalg.norm(w_v))
                if nrm <= 1e-30:
                    est = 0.0
                    break
                vec = sb_i.conj().T @ (w_v / nrm)
                vn = float(np.linalg.norm(vec))
                if vn <= 1e-30:
                    est = nrm
                    break
                vec = vec / vn
                est = nrm
            patch_norms[i] = max(est, op_scale_floor, 1e-15)

        # 3. Classify all List-1 near pairs by geometry class
        panel_corners = _compute_panel_corners(surface)
        all_near_pairs: list[tuple[int, int, PairClassKind]] = []
        for i in range(n_p):
            for j in self._octree.near_panels[i]:
                pk = classify_panel_pair(surface, i, j, panel_corners=panel_corners)
                all_near_pairs.append((i, j, pk))

        # 4. Separate analytic ball_p2l_l2p pairs (ZERO SVD!) vs
        # quadrature-assembled pairs
        ball_centers = np.ascontiguousarray(surface.panel_centers, dtype=np.float64)
        ball_radii = np.ascontiguousarray(
            np.maximum(surface.panel_radii, 1e-12), dtype=np.float64
        )
        max_ball_order_for_storage = int(
            math.floor(math.sqrt(max(1.0, self.dense_breakeven * float(n_b)))) - 1
        )
        max_ball_order_for_storage = min(max_ball_order_for_storage, self.ball_order)

        bp_candidates_by_i: list[list[tuple[int, int, PairClassKind]]] = [
            [] for _ in range(n_p)
        ]
        quad_pairs: list[tuple[int, int, PairClassKind]] = []

        if compression == "ball_p2l_l2p" and max_ball_order_for_storage >= 3:
            for i, j, pk in all_near_pairs:
                if pk == "edge_sharing":
                    quad_pairs.append((i, j, pk))
                    continue
                ci = ball_centers[i]
                ri = float(ball_radii[i])
                d_min = float(
                    np.min(
                        np.linalg.norm(surface.panel_nodes[j] - ci[None, :], axis=-1)
                    )
                )
                rho = ri / max(d_min, 1e-15)
                p_ij = _select_analytic_ball_order_for_pair(
                    rho, tol, max_ball_order_for_storage
                )
                if p_ij is not None:
                    bp_candidates_by_i[i].append((j, p_ij, pk))
                else:
                    quad_pairs.append((i, j, pk))

            # Enforce strict per-target-patch storage guard including shared E_i!
            # Real E_i costs (n_b * max_modes_i) floats; each T_ij costs c_stor *
            # m_ij * n_b.
            bp_accepted: list[tuple[int, int, int, PairClassKind]] = []
            for i in range(n_p):
                cands = bp_candidates_by_i[i]
                if not cands:
                    continue
                max_p_i = max(p_ij for _, p_ij, _ in cands)
                mm_i = (max_p_i + 1) * (max_p_i + 1)
                tot_bp_floats = n_b * mm_i + sum(
                    c_stor * ((p_ij + 1) * (p_ij + 1)) * n_b for _, p_ij, _ in cands
                )
                tot_dense_floats = len(cands) * c_stor * n_b * n_b
                if tot_bp_floats < self.dense_breakeven * tot_dense_floats:
                    for j, p_ij, pk in cands:
                        bp_accepted.append((i, j, p_ij, pk))
                else:
                    for j, _, pk in cands:
                        quad_pairs.append((i, j, pk))
        else:
            bp_accepted = []
            quad_pairs = list(all_near_pairs)

        # 5. Chunked assembly & compression of quadrature-built near blocks
        #    with strict peak-temporary and stored-table memory budgets.
        q_mid = q + (6 if tol <= 5e-8 else 4)
        self._q_mid = q_mid
        self._m_mid = q_mid * q_mid
        self._n_sinh = n_sinh
        self._sinh_pw = sinh_pw
        self._d_sinh_cut = d_sinh_cut
        self._d_mid_cut = d_mid_cut
        self._bary_w = bary_w
        self._gl_n = gl_n
        self._gw_n = gw_n
        mid_l1d, mid_nodes, mid_nrms, mid_wts = _build_panel_upsampling_geometry(
            surface, q_mid
        )
        self._mid_l1d = mid_l1d
        self._mid_nodes = mid_nodes
        self._mid_nrms = mid_nrms
        self._mid_weights = np.ascontiguousarray(mid_wts, dtype=np.float64)

        # 6. Pack target-grouped CSR: Dense (self + edge + dense-fallback) + UV +
        # Shared-Ball + optional on-the-fly streaming overflow pairs
        dense_by_i: list[list[tuple[int, np.ndarray]]] = [
            [(i, self._self_blocks[i])] for i in range(n_p)
        ]
        uv_by_i: list[list[tuple[int, np.ndarray, np.ndarray]]] = [
            [] for _ in range(n_p)
        ]
        bp_by_i: list[list[tuple[int, int, PairClassKind]]] = [
            [] for _ in range(n_p)
        ]

        # Per-pair-class diagnostic accumulators
        cls_records: dict[PairClassKind, list[tuple[int, int, bool]]] = {
            "self": [(n_b, c_stor * n_b * n_b, True) for _ in range(n_p)],
            "edge_sharing": [],
            "vertex_sharing": [],
            "near_non_touching": [],
        }

        budget = self.memory_budget_bytes
        pair_dense_bytes = c_stor * n_b * n_b * 8
        bp_est_bytes = sum(
            c_stor * ((p_ij + 1) * (p_ij + 1)) * n_b * 8
            for _, _, p_ij, _ in bp_accepted
        )
        stored_bytes = int(
            self._self_blocks.nbytes
            + self._leaf_reg_mats.nbytes
            + self._octree.storage_floats * 8
            + bp_est_bytes
        )

        # Bound temporary chunk allocation to <= 128 MiB (or 25% of budget)
        tmp_cap = 128 * 1024 * 1024
        if budget > 0:
            tmp_cap = min(tmp_cap, max(16 * 1024 * 1024, budget // 4))
        n_qp = len(quad_pairs)
        chunk_pairs = (
            max(1, min(n_qp, tmp_cap // max(pair_dense_bytes, 1)))
            if n_qp > 0
            else 0
        )

        stream_sm_i: list[np.ndarray] = []
        stream_sm_j: list[np.ndarray] = []
        stream_sm_a: list[np.ndarray] = []
        stream_mid_i: list[np.ndarray] = []
        stream_mid_j: list[np.ndarray] = []
        stream_mid_a: list[np.ndarray] = []
        stream_sh_i: list[np.ndarray] = []
        stream_sh_j: list[np.ndarray] = []
        stream_sh_a: list[np.ndarray] = []
        stream_sh_u: list[np.ndarray] = []
        stream_sh_v: list[np.ndarray] = []
        stream_sh_d: list[np.ndarray] = []

        max_k_c = math.floor(self.dense_breakeven * float(n_b) / 2.0)
        uv_stride = max(1, n_b * max_k_c)
        dense_thresh = self.dense_breakeven * (n_b * n_b)
        node_idx_1d = np.arange(n_b, dtype=np.int32)

        for c_start in range(0, n_qp, max(1, chunk_pairs)):
            c_stop = min(n_qp, c_start + chunk_pairs)
            c_pairs = quad_pairs[c_start:c_stop]
            nc = len(c_pairs)
            c_tgt = np.ascontiguousarray([p[0] for p in c_pairs], dtype=np.int32)
            c_src = np.ascontiguousarray([p[1] for p in c_pairs], dtype=np.int32)
            c_u0 = np.empty((nc, n_b), dtype=np.float64)
            c_v0 = np.empty((nc, n_b), dtype=np.float64)
            c_dist = np.empty((nc, n_b), dtype=np.float64)
            c_del = np.empty((nc, n_b), dtype=np.float64)

            if lib is not None:
                lib.bbq_closest_point_pairs_c(
                    nc,
                    q,
                    8,
                    _f64p(surface.gl_x),
                    _f64p(bary_w),
                    _i32p(c_tgt),
                    _i32p(c_src),
                    _f64p(surface.panel_nodes),
                    _f64p(c_u0),
                    _f64p(c_v0),
                    _f64p(c_dist),
                    _f64p(c_del),
                    self.n_threads,
                )
            else:
                for p_idx, (i, j, _) in enumerate(c_pairs):
                    us, vs, ds, dl = closest_point_on_patch_batch(
                        surface.panel_nodes[i],
                        surface.panel_nodes[j],
                        surface.gl_x,
                        n_iter=8,
                    )
                    c_u0[p_idx], c_v0[p_idx], c_dist[p_idx], c_del[p_idx] = (
                        us,
                        vs,
                        ds,
                        dl,
                    )

            # If already over memory budget, route entire chunk to matrix-free
            # streaming without allocating dense (nc, n_b, n_b) block buffers!
            if budget > 0 and stored_bytes >= budget:
                self.memory_capped = True
                self.n_streaming_near_pairs += nc
                pi_g = np.broadcast_to(c_tgt[:, None], (nc, n_b))
                pj_g = np.broadcast_to(c_src[:, None], (nc, n_b))
                na_g = np.broadcast_to(node_idx_1d[None, :], (nc, n_b))
                m_sm = c_del >= d_mid_cut
                m_mid = (~m_sm) & (c_del >= d_sinh_cut)
                m_sh = c_del < d_sinh_cut
                stream_sm_i.append(pi_g[m_sm])
                stream_sm_j.append(pj_g[m_sm])
                stream_sm_a.append(na_g[m_sm])
                stream_mid_i.append(pi_g[m_mid])
                stream_mid_j.append(pj_g[m_mid])
                stream_mid_a.append(na_g[m_mid])
                stream_sh_i.append(pi_g[m_sh])
                stream_sh_j.append(pj_g[m_sh])
                stream_sh_a.append(na_g[m_sh])
                stream_sh_u.append(c_u0[m_sh])
                stream_sh_v.append(c_v0[m_sh])
                stream_sh_d.append(np.maximum(c_del[m_sh], 1e-6))
                for _, _, pk in c_pairs:
                    cls_records[pk].append((0, 0, False))
                continue

            c_re = np.empty((nc, n_b, n_b), dtype=np.float64)
            c_im = (
                np.empty((nc, n_b, n_b), dtype=np.float64)
                if is_cplx
                else np.empty(0, dtype=np.float64)
            )
            if lib is not None:
                if not is_cplx:
                    lib.bbq_build_pair_blocks_f64(
                        nc,
                        q,
                        q_mid,
                        n_sinh,
                        sinh_pw,
                        d_sinh_cut,
                        d_mid_cut,
                        spec.kernel_code,
                        float(spec.param),
                        float(bc.real),
                        float(gc.real),
                        _f64p(surface.gl_x),
                        _f64p(bary_w),
                        _f64p(gl_n),
                        _f64p(gw_n),
                        _i32p(c_tgt),
                        _i32p(c_src),
                        _f64p(c_u0),
                        _f64p(c_v0),
                        _f64p(c_del),
                        _f64p(surface.panel_nodes),
                        _f64p(surface.panel_normals),
                        _f64p(surface.panel_weights),
                        _f64p(mid_nodes),
                        _f64p(mid_nrms),
                        _f64p(mid_wts),
                        _f64p(mid_l1d),
                        _f64p(c_re),
                        self.n_threads,
                    )
                elif spec.family == "helmholtz":
                    lib.bbq_build_pair_blocks_c128(
                        nc,
                        q,
                        q_mid,
                        n_sinh,
                        sinh_pw,
                        d_sinh_cut,
                        d_mid_cut,
                        float(spec.param),
                        float(bc.real),
                        float(bc.imag),
                        float(gc.real),
                        float(gc.imag),
                        _f64p(surface.gl_x),
                        _f64p(bary_w),
                        _f64p(gl_n),
                        _f64p(gw_n),
                        _i32p(c_tgt),
                        _i32p(c_src),
                        _f64p(c_u0),
                        _f64p(c_v0),
                        _f64p(c_del),
                        _f64p(surface.panel_nodes),
                        _f64p(surface.panel_normals),
                        _f64p(surface.panel_weights),
                        _f64p(mid_nodes),
                        _f64p(mid_nrms),
                        _f64p(mid_wts),
                        _f64p(mid_l1d),
                        _f64p(c_re),
                        _f64p(c_im),
                        self.n_threads,
                    )
                else:
                    self._build_pair_blocks_numpy(
                        c_pairs,
                        n_sinh,
                        sinh_pw,
                        d_sinh_cut,
                        d_mid_cut,
                        mid_l1d,
                        mid_nodes,
                        mid_nrms,
                        mid_wts,
                        c_u0,
                        c_v0,
                        c_del,
                        c_re,
                        c_im,
                    )
            else:
                self._build_pair_blocks_numpy(
                    c_pairs,
                    n_sinh,
                    sinh_pw,
                    d_sinh_cut,
                    d_mid_cut,
                    mid_l1d,
                    mid_nodes,
                    mid_nrms,
                    mid_wts,
                    c_u0,
                    c_v0,
                    c_del,
                    c_re,
                    c_im,
                )

            def _route_pair_to_stream(
                p_idx_loc: int,
                i_loc: int,
                j_loc: int,
                del_arr: np.ndarray = c_del,
                u0_arr: np.ndarray = c_u0,
                v0_arr: np.ndarray = c_v0,
            ) -> None:
                self.memory_capped = True
                self.n_streaming_near_pairs += 1
                del_row = del_arr[p_idx_loc]
                m_sm_r = del_row >= d_mid_cut
                m_mid_r = (~m_sm_r) & (del_row >= d_sinh_cut)
                m_sh_r = del_row < d_sinh_cut
                if np.any(m_sm_r):
                    k_n = int(np.sum(m_sm_r))
                    stream_sm_i.append(np.full(k_n, i_loc, dtype=np.int32))
                    stream_sm_j.append(np.full(k_n, j_loc, dtype=np.int32))
                    stream_sm_a.append(node_idx_1d[m_sm_r])
                if np.any(m_mid_r):
                    k_n = int(np.sum(m_mid_r))
                    stream_mid_i.append(np.full(k_n, i_loc, dtype=np.int32))
                    stream_mid_j.append(np.full(k_n, j_loc, dtype=np.int32))
                    stream_mid_a.append(node_idx_1d[m_mid_r])
                if np.any(m_sh_r):
                    k_n = int(np.sum(m_sh_r))
                    stream_sh_i.append(np.full(k_n, i_loc, dtype=np.int32))
                    stream_sh_j.append(np.full(k_n, j_loc, dtype=np.int32))
                    stream_sh_a.append(node_idx_1d[m_sh_r])
                    stream_sh_u.append(u0_arr[p_idx_loc, m_sh_r])
                    stream_sh_v.append(v0_arr[p_idx_loc, m_sh_r])
                    stream_sh_d.append(np.maximum(del_row[m_sh_r], 1e-6))

            if compression in ("adaptive_svd", "ball_p2l_l2p") and lib is not None:
                do_comp = np.ascontiguousarray(
                    [0 if pk == "edge_sharing" else 1 for _, _, pk in c_pairs],
                    dtype=np.int32,
                )
                ref_nrms = np.ascontiguousarray(
                    [float(patch_norms[i]) for i, _, _ in c_pairs],
                    dtype=np.float64,
                )
                out_ranks = np.full(nc, -1, dtype=np.int32)
                if not is_cplx:
                    out_ur = np.empty(nc * uv_stride, dtype=np.float64)
                    out_vr = np.empty(nc * uv_stride, dtype=np.float64)
                    lib.bbq_rrqr_compress_blocks_f64(
                        nc,
                        n_b,
                        max_k_c,
                        float(0.25 * tol),
                        _i32p(do_comp),
                        _f64p(ref_nrms),
                        _f64p(c_re),
                        _i32p(out_ranks),
                        _f64p(out_ur),
                        _f64p(out_vr),
                        self.n_threads,
                    )
                    for p_idx, (i, j, pk) in enumerate(c_pairs):
                        kr = int(out_ranks[p_idx])
                        if kr < 0 or kr * (2 * n_b) >= dense_thresh:
                            add_b = pair_dense_bytes
                            if budget > 0 and stored_bytes + add_b > budget:
                                _route_pair_to_stream(p_idx, i, j)
                                cls_records[pk].append((0, 0, False))
                            else:
                                dense_by_i[i].append((j, c_re[p_idx].copy()))
                                stored_bytes += add_b
                                cls_records[pk].append(
                                    (n_b, c_stor * n_b * n_b, True)
                                )
                        elif kr == 0:
                            cls_records[pk].append((0, 0, False))
                        else:
                            add_b = c_stor * kr * (2 * n_b) * 8
                            if budget > 0 and stored_bytes + add_b > budget:
                                _route_pair_to_stream(p_idx, i, j)
                                cls_records[pk].append((0, 0, False))
                            else:
                                off = p_idx * uv_stride
                                u_f = (
                                    out_ur[off : off + n_b * kr]
                                    .reshape(n_b, kr)
                                    .copy()
                                )
                                v_f = (
                                    out_vr[off : off + kr * n_b]
                                    .reshape(kr, n_b)
                                    .copy()
                                )
                                uv_by_i[i].append((j, u_f, v_f))
                                stored_bytes += add_b
                                cls_records[pk].append(
                                    (kr, c_stor * kr * (2 * n_b), False)
                                )
                else:
                    out_ur = np.empty(nc * uv_stride, dtype=np.float64)
                    out_ui = np.empty(nc * uv_stride, dtype=np.float64)
                    out_vr = np.empty(nc * uv_stride, dtype=np.float64)
                    out_vi = np.empty(nc * uv_stride, dtype=np.float64)
                    lib.bbq_rrqr_compress_blocks_c128(
                        nc,
                        n_b,
                        max_k_c,
                        float(0.25 * tol),
                        _i32p(do_comp),
                        _f64p(ref_nrms),
                        _f64p(c_re),
                        _f64p(c_im),
                        _i32p(out_ranks),
                        _f64p(out_ur),
                        _f64p(out_ui),
                        _f64p(out_vr),
                        _f64p(out_vi),
                        self.n_threads,
                    )
                    for p_idx, (i, j, pk) in enumerate(c_pairs):
                        kr = int(out_ranks[p_idx])
                        if kr < 0 or kr * (2 * n_b) >= dense_thresh:
                            add_b = pair_dense_bytes
                            if budget > 0 and stored_bytes + add_b > budget:
                                _route_pair_to_stream(p_idx, i, j)
                                cls_records[pk].append((0, 0, False))
                            else:
                                blk = c_re[p_idx] + 1j * c_im[p_idx]
                                dense_by_i[i].append((j, blk))
                                stored_bytes += add_b
                                cls_records[pk].append(
                                    (n_b, c_stor * n_b * n_b, True)
                                )
                        elif kr == 0:
                            cls_records[pk].append((0, 0, False))
                        else:
                            add_b = c_stor * kr * (2 * n_b) * 8
                            if budget > 0 and stored_bytes + add_b > budget:
                                _route_pair_to_stream(p_idx, i, j)
                                cls_records[pk].append((0, 0, False))
                            else:
                                off = p_idx * uv_stride
                                u_f = (
                                    out_ur[off : off + n_b * kr]
                                    + 1j * out_ui[off : off + n_b * kr]
                                ).reshape(n_b, kr)
                                v_f = (
                                    out_vr[off : off + kr * n_b]
                                    + 1j * out_vi[off : off + kr * n_b]
                                ).reshape(kr, n_b)
                                uv_by_i[i].append((j, u_f, v_f))
                                stored_bytes += add_b
                                cls_records[pk].append(
                                    (kr, c_stor * kr * (2 * n_b), False)
                                )
            else:
                for p_idx, (i, j, pk) in enumerate(c_pairs):
                    blk = (
                        (c_re[p_idx] + 1j * c_im[p_idx])
                        if is_cplx
                        else c_re[p_idx].copy()
                    )
                    if compression == "dense" or pk == "edge_sharing":
                        add_b = pair_dense_bytes
                        if budget > 0 and stored_bytes + add_b > budget:
                            _route_pair_to_stream(p_idx, i, j)
                            cls_records[pk].append((0, 0, False))
                        else:
                            dense_by_i[i].append((j, blk))
                            stored_bytes += add_b
                            cls_records[pk].append((n_b, c_stor * n_b * n_b, True))
                    else:
                        u_f, v_f, k_r, is_d = _randomized_or_exact_svd_compress(
                            blk,
                            tol=0.25 * tol,
                            ref_norm=float(patch_norms[i]),
                            dense_breakeven=self.dense_breakeven,
                        )
                        if is_d or v_f is None:
                            add_b = pair_dense_bytes
                            if budget > 0 and stored_bytes + add_b > budget:
                                _route_pair_to_stream(p_idx, i, j)
                                cls_records[pk].append((0, 0, False))
                            else:
                                dense_by_i[i].append((j, blk))
                                stored_bytes += add_b
                                cls_records[pk].append(
                                    (n_b, c_stor * n_b * n_b, True)
                                )
                        elif k_r == 0:
                            cls_records[pk].append((0, 0, False))
                        else:
                            add_b = c_stor * k_r * (2 * n_b) * 8
                            if budget > 0 and stored_bytes + add_b > budget:
                                _route_pair_to_stream(p_idx, i, j)
                                cls_records[pk].append((0, 0, False))
                            else:
                                uv_by_i[i].append((j, u_f, v_f))
                                stored_bytes += add_b
                                fl_uv = c_stor * k_r * (2 * n_b)
                                cls_records[pk].append((k_r, fl_uv, False))

        # Pack optional streaming overflow pairs into compact CSR task lists
        if self.n_streaming_near_pairs > 0:
            s_sh_i = (
                np.concatenate(stream_sh_i)
                if stream_sh_i
                else np.empty(0, dtype=np.int32)
            )
            s_sh_a = (
                np.concatenate(stream_sh_a)
                if stream_sh_a
                else np.empty(0, dtype=np.int32)
            )
            s_sh_j = (
                np.concatenate(stream_sh_j)
                if stream_sh_j
                else np.empty(0, dtype=np.int32)
            )
            s_sh_u = (
                np.concatenate(stream_sh_u)
                if stream_sh_u
                else np.empty(0, dtype=np.float64)
            )
            s_sh_v = (
                np.concatenate(stream_sh_v)
                if stream_sh_v
                else np.empty(0, dtype=np.float64)
            )
            s_sh_d = (
                np.concatenate(stream_sh_d)
                if stream_sh_d
                else np.empty(0, dtype=np.float64)
            )
            s_mid_i = (
                np.concatenate(stream_mid_i)
                if stream_mid_i
                else np.empty(0, dtype=np.int32)
            )
            s_mid_a = (
                np.concatenate(stream_mid_a)
                if stream_mid_a
                else np.empty(0, dtype=np.int32)
            )
            s_mid_j = (
                np.concatenate(stream_mid_j)
                if stream_mid_j
                else np.empty(0, dtype=np.int32)
            )
            s_sm_i = (
                np.concatenate(stream_sm_i)
                if stream_sm_i
                else np.empty(0, dtype=np.int32)
            )
            s_sm_a = (
                np.concatenate(stream_sm_a)
                if stream_sm_a
                else np.empty(0, dtype=np.int32)
            )
            s_sm_j = (
                np.concatenate(stream_sm_j)
                if stream_sm_j
                else np.empty(0, dtype=np.int32)
            )
            self._stream_sinh_ptr, sh_p = _pack_csr_row_tasks(
                n_p, s_sh_i, s_sh_a, s_sh_j, s_sh_u, s_sh_v, s_sh_d
            )
            (
                self._stream_sinh_tgt_loc,
                self._stream_sinh_src_pan,
                self._stream_sinh_u0,
                self._stream_sinh_v0,
                self._stream_sinh_del,
            ) = sh_p
            self._stream_mid_ptr, mid_p = _pack_csr_row_tasks(
                n_p, s_mid_i, s_mid_a, s_mid_j
            )
            self._stream_mid_tgt_loc, self._stream_mid_src_pan = mid_p
            self._stream_sm_ptr, sm_p = _pack_csr_row_tasks(
                n_p, s_sm_i, s_sm_a, s_sm_j
            )
            self._stream_sm_tgt_loc, self._stream_sm_src_pan = sm_p
            self._mid_x = np.ascontiguousarray(
                mid_nodes[:, :, 0].ravel(), dtype=np.float64
            )
            self._mid_y = np.ascontiguousarray(
                mid_nodes[:, :, 1].ravel(), dtype=np.float64
            )
            self._mid_z = np.ascontiguousarray(
                mid_nodes[:, :, 2].ravel(), dtype=np.float64
            )
            self._mid_nx = np.ascontiguousarray(
                mid_nrms[:, :, 0].ravel(), dtype=np.float64
            )
            self._mid_ny = np.ascontiguousarray(
                mid_nrms[:, :, 1].ravel(), dtype=np.float64
            )
            self._mid_nz = np.ascontiguousarray(
                mid_nrms[:, :, 2].ravel(), dtype=np.float64
            )
        else:
            empty_i32 = np.empty(0, dtype=np.int32)
            empty_f64 = np.empty(0, dtype=np.float64)
            z_ptr = np.zeros(n_p + 1, dtype=np.int32)
            self._stream_sinh_ptr = z_ptr
            self._stream_sinh_tgt_loc = empty_i32
            self._stream_sinh_src_pan = empty_i32
            self._stream_sinh_u0 = empty_f64
            self._stream_sinh_v0 = empty_f64
            self._stream_sinh_del = empty_f64
            self._stream_mid_ptr = z_ptr
            self._stream_mid_tgt_loc = empty_i32
            self._stream_mid_src_pan = empty_i32
            self._stream_sm_ptr = z_ptr
            self._stream_sm_tgt_loc = empty_i32
            self._stream_sm_src_pan = empty_i32
            self._mid_x = empty_f64
            self._mid_y = empty_f64
            self._mid_z = empty_f64
            self._mid_nx = empty_f64
            self._mid_ny = empty_f64
            self._mid_nz = empty_f64

        # Pack accepted analytic ball_p2l_l2p pairs (ZERO SVD!)
        for i, j, p_ij, pk in bp_accepted:
            bp_by_i[i].append((j, p_ij, pk))

        # Build shared real E_i matrices ONLY for patches that have ball_p2l_l2p
        # pairs
        ball_max_modes = np.zeros(n_p, dtype=np.int32)
        ball_e_off = np.zeros(n_p, dtype=np.int64)
        ball_e_chunks: list[np.ndarray] = []
        e_pos = 0
        bp_ptr = np.zeros(n_p + 1, dtype=np.int32)
        bp_tgt_flat: list[int] = []
        bp_src_flat: list[int] = []
        bp_ord_flat: list[int] = []
        bp_nmodes_flat: list[int] = []
        bp_t_off_flat: list[int] = []
        t_pos = 0

        for i in range(n_p):
            lst = bp_by_i[i]
            if lst:
                max_p_i = max(p_ij for _, p_ij, _ in lst)
                mm_i = (max_p_i + 1) * (max_p_i + 1)
                ball_max_modes[i] = mm_i
                ball_e_off[i] = e_pos
                e_i, _ = eval_bbq_regular_basis(
                    surface.panel_nodes[i] - ball_centers[i][None, :],
                    float(ball_radii[i]),
                    max_p_i,
                    family=spec.family,
                    param=spec.param,
                )
                e_flat = np.ascontiguousarray(e_i.ravel(), dtype=np.float64)
                ball_e_chunks.append(e_flat)
                e_pos += e_flat.size
                # Amortize shared E_i storage fairly across the pairs targeting
                # patch i
                share_e = math.ceil(float(e_flat.size) / float(len(lst)))
                for j, p_ij, pk in lst:
                    nm = (p_ij + 1) * (p_ij + 1)
                    bp_tgt_flat.append(i)
                    bp_src_flat.append(j)
                    bp_ord_flat.append(p_ij)
                    bp_nmodes_flat.append(nm)
                    bp_t_off_flat.append(t_pos)
                    t_pos += nm * n_b
                    cls_records[pk].append((nm, c_stor * nm * n_b + share_e, False))
            bp_ptr[i + 1] = len(bp_src_flat)

        self._ball_max_modes = ball_max_modes
        self._ball_e_off = ball_e_off
        self._ball_e = (
            np.ascontiguousarray(np.concatenate(ball_e_chunks), dtype=np.float64)
            if ball_e_chunks
            else np.empty(0, dtype=np.float64)
        )
        self._bp_ptr = bp_ptr
        self._bp_src = np.ascontiguousarray(bp_src_flat, dtype=np.int32)
        self._bp_nmodes = np.ascontiguousarray(bp_nmodes_flat, dtype=np.int32)
        self._bp_t_off = np.ascontiguousarray(bp_t_off_flat, dtype=np.int64)
        self._bp_tr = np.empty(t_pos, dtype=np.float64)
        self._bp_ti = np.empty(t_pos if is_cplx else 0, dtype=np.float64)

        if len(bp_src_flat) > 0:
            bp_tgt_arr = np.ascontiguousarray(bp_tgt_flat, dtype=np.int32)
            bp_ord_arr = np.ascontiguousarray(bp_ord_flat, dtype=np.int32)
            if lib is not None and not is_cplx:
                lib.bbq_build_p2l_transfers_f64(
                    len(bp_src_flat),
                    n_b,
                    spec.kernel_code,
                    float(spec.param),
                    float(bc.real),
                    float(gc.real),
                    _i32p(bp_tgt_arr),
                    _i32p(self._bp_src),
                    _i32p(bp_ord_arr),
                    _i64p(self._bp_t_off),
                    _f64p(ball_centers),
                    _f64p(ball_radii),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._octree._snx),
                    _f64p(self._octree._sny),
                    _f64p(self._octree._snz),
                    _f64p(surface.quad_weights),
                    _f64p(self._bp_tr),
                    self.n_threads,
                )
            elif lib is not None and spec.family == "helmholtz":
                lib.bbq_build_p2l_transfers_c128(
                    len(bp_src_flat),
                    n_b,
                    float(spec.param),
                    float(bc.real),
                    float(bc.imag),
                    float(gc.real),
                    float(gc.imag),
                    _i32p(bp_tgt_arr),
                    _i32p(self._bp_src),
                    _i32p(bp_ord_arr),
                    _i64p(self._bp_t_off),
                    _f64p(ball_centers),
                    _f64p(ball_radii),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._octree._snx),
                    _f64p(self._octree._sny),
                    _f64p(self._octree._snz),
                    _f64p(surface.quad_weights),
                    _f64p(self._bp_tr),
                    _f64p(self._bp_ti),
                    self.n_threads,
                )
            else:
                for p_idx in range(len(bp_src_flat)):
                    i = bp_tgt_flat[p_idx]
                    j = bp_src_flat[p_idx]
                    ord_p = bp_ord_flat[p_idx]
                    nm = bp_nmodes_flat[p_idx]
                    off = bp_t_off_flat[p_idx]
                    ov, og = eval_bbq_outgoing_and_grad(
                        surface.panel_nodes[j] - ball_centers[i][None, :],
                        float(ball_radii[i]),
                        ord_p,
                        family=spec.family,
                        param=spec.param,
                    )
                    t_mat = np.zeros((nm, n_b), dtype=dt)
                    if spec.has_sl:
                        t_mat += (gc if is_cplx else float(gc.real)) * (
                            ov.T * surface.panel_weights[j][None, :]
                        )
                    if spec.has_dl:
                        dn = np.sum(
                            og * surface.panel_normals[j][:, None, :], axis=-1
                        )
                        t_mat += (bc if is_cplx else float(bc.real)) * (
                            dn.T * surface.panel_weights[j][None, :]
                        )
                    self._bp_tr[off : off + nm * n_b] = t_mat.real.ravel()
                    if is_cplx:
                        self._bp_ti[off : off + nm * n_b] = t_mat.imag.ravel()

        # Pack Dense CSR arrays directly into contiguous real/imag buffers
        d_ptr = np.zeros(n_p + 1, dtype=np.int32)
        d_src_list: list[int] = []
        n_dense_tot = sum(len(lst) for lst in dense_by_i)
        d_re = np.empty((n_dense_tot, n_b, n_b), dtype=np.float64)
        d_im = (
            np.empty((n_dense_tot, n_b, n_b), dtype=np.float64)
            if is_cplx
            else np.empty(0, dtype=np.float64)
        )
        d_pos = 0
        for i in range(n_p):
            for j, blk in dense_by_i[i]:
                d_src_list.append(j)
                # Store transposed (source-col major) for unit-stride AVX AXPY
                if is_cplx:
                    d_re[d_pos] = np.real(blk).T
                    d_im[d_pos] = np.imag(blk).T
                else:
                    d_re[d_pos] = blk.T
                d_pos += 1
            d_ptr[i + 1] = d_pos
        self._d_ptr = d_ptr
        self._d_src = np.ascontiguousarray(d_src_list, dtype=np.int32)
        self._d_re = d_re
        self._d_im = d_im

        # Pack UV CSR arrays
        uv_ptr = np.zeros(n_p + 1, dtype=np.int32)
        uv_src_l: list[int] = []
        uv_rank_l: list[int] = []
        uv_u_off_l: list[int] = []
        uv_v_off_l: list[int] = []
        uv_u_chunks: list[np.ndarray] = []
        uv_v_chunks: list[np.ndarray] = []
        u_pos = 0
        v_pos = 0
        for i in range(n_p):
            for j, u_f, v_f in uv_by_i[i]:
                k_r = int(u_f.shape[1])
                uv_src_l.append(j)
                uv_rank_l.append(k_r)
                uv_u_off_l.append(u_pos)
                uv_v_off_l.append(v_pos)
                uv_u_chunks.append(np.ascontiguousarray(u_f.ravel(), dtype=dt))
                uv_v_chunks.append(np.ascontiguousarray(v_f.ravel(), dtype=dt))
                u_pos += n_b * k_r
                v_pos += k_r * n_b
            uv_ptr[i + 1] = len(uv_src_l)
        self._uv_ptr = uv_ptr
        self._uv_src = np.ascontiguousarray(uv_src_l, dtype=np.int32)
        self._uv_rank = np.ascontiguousarray(uv_rank_l, dtype=np.int32)
        self._uv_u_off = np.ascontiguousarray(uv_u_off_l, dtype=np.int64)
        self._uv_v_off = np.ascontiguousarray(uv_v_off_l, dtype=np.int64)
        uv_u_all = (
            np.concatenate(uv_u_chunks) if uv_u_chunks else np.empty(0, dtype=dt)
        )
        uv_v_all = (
            np.concatenate(uv_v_chunks) if uv_v_chunks else np.empty(0, dtype=dt)
        )
        self._uv_ur = np.ascontiguousarray(np.real(uv_u_all), dtype=np.float64)
        self._uv_ui = (
            np.ascontiguousarray(np.imag(uv_u_all), dtype=np.float64)
            if is_cplx
            else np.empty(0, dtype=np.float64)
        )
        self._uv_vr = np.ascontiguousarray(np.real(uv_v_all), dtype=np.float64)
        self._uv_vi = (
            np.ascontiguousarray(np.imag(uv_v_all), dtype=np.float64)
            if is_cplx
            else np.empty(0, dtype=np.float64)
        )

        # Release temporary dense/RRQR assembly buffers cleanly (preconditioner
        # and NumPy fallback read directly from packed CSR arrays)
        self._bp_by_i = bp_by_i
        self._build_loopty_hybrid_views()

        # Compute exact per-pair-class diagnostics
        n_nodes = max(surface.n_nodes, 1)
        dense_pair_floats = c_stor * n_b * n_b
        stats_list: list[PairClassCompressionStats] = []
        for pk in ("self", "edge_sharing", "vertex_sharing", "near_non_touching"):
            recs = cls_records[pk]
            if not recs:
                continue
            n_cls = len(recs)
            ranks = [r[0] for r in recs]
            n_fb = sum(1 for r in recs if r[2])
            n_comp = n_cls - n_fb
            stor_fl = sum(r[1] for r in recs)
            dense_eq = n_cls * dense_pair_floats
            stats_list.append(
                PairClassCompressionStats(
                    pair_kind=pk,
                    n_pairs=n_cls,
                    n_compressed_pairs=n_comp,
                    n_dense_fallback_pairs=n_fb,
                    dense_fallback_fraction=float(n_fb) / float(n_cls),
                    median_rank=float(np.median(ranks)),
                    mean_rank=float(np.mean(ranks)),
                    max_rank=int(np.max(ranks)),
                    storage_floats=int(stor_fl),
                    dense_equivalent_floats=int(dense_eq),
                    floats_per_node=float(stor_fl) / float(n_nodes),
                    storage_mb=float(stor_fl * 8 / (1024.0 * 1024.0)),
                    compression_ratio=float(stor_fl) / float(max(dense_eq, 1)),
                )
            )
        self.pair_class_stats: tuple[PairClassCompressionStats, ...] = tuple(
            stats_list
        )

        self.near_storage_floats = int(
            c_stor
            * (
                self._d_re.size
                + self._uv_ur.size
                + self._uv_vr.size
                + self._bp_tr.size
            )
            + self._ball_e.size
        )
        self.dense_near_equivalent_floats = int(
            (n_p + len(all_near_pairs)) * dense_pair_floats
        )
        self.storage_floats = int(
            self.near_storage_floats + self._octree.storage_floats
        )

        # Optional direct far-field evaluator if far_mode == "direct"
        self._direct_far: Any = None
        if far_mode == "direct":
            from volumential.fmm.fast_surface_bie import CompiledFarFieldDirect

            self._direct_far = CompiledFarFieldDirect(
                surface,
                tuple(self._octree.far_panels),
                kernel_family=spec.family,
                param=spec.param,
                beta_dl=spec.beta_dl,
                gamma_sl=spec.gamma_sl,
            )

        self.setup_ms = (time.perf_counter() - t_setup0) * 1e3
        self.last_stats: FastBBQApplyStats | None = None
        self.total_near_apply_ms: float = 0.0
        self.total_far_apply_ms: float = 0.0
        self.total_runtime_near_kernel_evals: int = 0
        self.n_applies: int = 0

    def _build_pair_blocks_numpy(
        self,
        quad_pairs: list[tuple[int, int, PairClassKind]],
        n_sinh: int,
        sinh_pw: float,
        d_sinh_cut: float,
        d_mid_cut: float,
        mid_l1d: np.ndarray,
        mid_nodes: np.ndarray,
        mid_nrms: np.ndarray,
        mid_wts: np.ndarray,
        qp_u0: np.ndarray,
        qp_v0: np.ndarray,
        qp_del: np.ndarray,
        qp_re: np.ndarray,
        qp_im: np.ndarray,
    ) -> None:
        """Pure-NumPy fallback for assembling near-neighbor pair blocks."""
        from volumential.fmm.compressed_bbq import _eval_separable_sinh_row

        surf = self.surface
        q, n_b = surf.quad_order, surf.n_b
        q_mid = mid_l1d.shape[0]
        is_c = self.spec.is_complex
        bc: Any = (
            complex(self.spec.beta_dl)
            if is_c
            else float(complex(self.spec.beta_dl).real)
        )
        gc: Any = (
            complex(self.spec.gamma_sl)
            if is_c
            else float(complex(self.spec.gamma_sl).real)
        )
        dt = np.complex128 if is_c else np.float64

        for p_idx, (i, j, _) in enumerate(quad_pairs):
            blk = np.zeros((n_b, n_b), dtype=dt)
            y_mat = np.ascontiguousarray(surf.panel_nodes[j].reshape(q, q * 3))
            for a in range(n_b):
                del_a = float(qp_del[p_idx, a])
                xa = surf.panel_nodes[i, a : a + 1]
                for coeff, lk in ((bc, "double"), (gc, "single")):
                    if abs(coeff) == 0.0:
                        continue
                    lk_t: Literal["single", "double"] = (
                        "double" if lk == "double" else "single"
                    )
                    ks = BBQKernelSpec(self.spec.family, lk_t, self.spec.param)
                    if del_a >= d_mid_cut:
                        kv = eval_windowed_kernel(
                            xa - surf.panel_nodes[j],
                            surf.panel_normals[j] if lk == "double" else None,
                            ks,
                            part="full",
                        )
                        blk[a] += coeff * (kv * surf.panel_weights[j])
                    elif del_a >= d_sinh_cut:
                        kv = eval_windowed_kernel(
                            xa - mid_nodes[j],
                            mid_nrms[j] if lk == "double" else None,
                            ks,
                            part="full",
                        )
                        kw = (kv * mid_wts[j]).reshape(q_mid, q_mid)
                        blk[a] += coeff * ((mid_l1d.T @ kw) @ mid_l1d).ravel()
                    else:
                        rv, _, _ = _eval_separable_sinh_row(
                            surf.panel_nodes[i, a],
                            y_mat,
                            surf.gl_x,
                            float(qp_u0[p_idx, a]),
                            float(qp_v0[p_idx, a]),
                            max(del_a, 1e-6),
                            ks,
                            part="full",
                            n_pts=n_sinh,
                            panel_width=sinh_pw,
                        )
                        blk[a] += coeff * rv
            qp_re[p_idx] = blk.real
            if is_c:
                qp_im[p_idx] = blk.imag

    def _build_loopty_hybrid_views(self) -> None:
        """Pack flat CSR views for Loopty hybrid apply kernels."""
        raise NotImplementedError

