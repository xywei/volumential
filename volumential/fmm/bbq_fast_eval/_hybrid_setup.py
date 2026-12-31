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
    _get_bbq_fast_lib,
)
from volumential.fmm.bbq_fast_eval._octree_fmm import _CompiledOctreeFarField
from volumential.fmm.bbq_fast_eval._quadrature import (
    _barycentric_weights_1d,
    _build_panel_upsampling_geometry,
    _build_self_polar_sinh_table,
    _select_ball_order,
    _select_quadrature_params,
)
from volumential.fmm.bbq_fast_eval.ball_local import (
    _BBQMatrixFreeBase,
    _pack_csr_rows_generic,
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
from volumential.fmm.fast_surface_bie._backend import _split_f64
from volumential.fmm.fast_surface_bie.near_field import _pack_uv_csr_lists


def _randomized_or_exact_svd_compress(
    block: np.ndarray, *, tol: float, ref_norm: float, dense_breakeven: float = 0.85
) -> tuple[np.ndarray, np.ndarray | None, int, bool]:
    """Compress an ``(m, n)`` block via rank-checked randomized ID/SVD."""
    m, n = block.shape
    frob = float(np.linalg.norm(block, "fro"))
    thresh = float(tol) * max(
        float(ref_norm), frob / math.sqrt(max(min(m, n), 1)), 1e-15
    )
    max_k = math.floor((float(dense_breakeven) * float(m * n)) / float(m + n))
    if max_k <= 0:
        return np.ascontiguousarray(block), None, min(m, n), True

    def _finish(
        u_mat: np.ndarray, sv: np.ndarray, vh: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None, int, bool]:
        k = int(np.sum(sv > thresh))
        if k == 0:
            return (
                np.empty((m, 0), dtype=block.dtype),
                np.empty((0, n), dtype=block.dtype),
                0,
                False,
            )
        if k * (m + n) < float(dense_breakeven) * float(m * n):
            return (
                np.ascontiguousarray(u_mat[:, :k] * sv[None, :k]),
                np.ascontiguousarray(vh[:k, :]),
                k,
                False,
            )
        return np.ascontiguousarray(block), None, min(m, n), True

    k_probe = min(max_k + 8, m, n)
    if k_probe < int(0.65 * min(m, n)) and min(m, n) >= 48:
        q_mat, _ = np.linalg.qr(
            block @ np.random.default_rng(17).standard_normal((n, k_probe)),
            mode="reduced",
        )
        b_small = q_mat.conj().T @ block
        if float(np.linalg.norm(block - q_mat @ b_small, "fro")) <= 0.5 * thresh:
            ub, sv, vh = sla.svd(b_small, full_matrices=False, check_finite=False)
            return _finish(q_mat @ ub, sv, vh)
    u_full, sv, vh = sla.svd(block, full_matrices=False, check_finite=False)
    return _finish(u_full, sv, vh)


def _select_analytic_ball_order_for_pair(
    rho: float, tol: float, max_order: int
) -> int | None:
    """Return analytic ball order ``p_ij`` for separation ``rho = R_i / d_min``."""
    if rho <= 0.0 or rho >= 0.40:
        return None
    p_ord = max(
        3, math.ceil(0.80 * (math.log(max(0.10 * tol, 1e-16)) / math.log(rho)))
    )
    return None if p_ord > max_order else p_ord


def _pack_csr_row_tasks(
    n_panels: int, i_arr: np.ndarray, *payloads: np.ndarray
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Pack per-panel row tasks into contiguous CSR arrays."""
    return _pack_csr_rows_generic(n_panels, i_arr, *payloads)


class _HybridPrecomputeSetupBase(_BBQMatrixFreeBase):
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
        self.surface, self.spec, self.tol = surface, spec, float(tol)
        self.compression: HybridCompressionMode = compression
        self.dense_breakeven = float(dense_breakeven)
        self.far_mode: FarFieldMode = far_mode
        self.memory_budget_bytes = (
            default_bbq_memory_budget_bytes()
            if max_memory_bytes is None
            else int(max_memory_bytes)
        )
        self.memory_capped, self.n_streaming_near_pairs = False, 0
        self.n_threads = int(n_threads)
        self.ball_order = (
            _select_ball_order(tol) if ball_order is None else int(ball_order)
        )
        self.use_compiled = _can_use_compiled(
            surface, self.ball_order, bool(use_compiled)
        )
        self.n_modes = (self.ball_order + 1) ** 2

        n_p, q, n_b = surface.n_panels, surface.quad_order, surface.n_b
        is_cplx = spec.is_complex
        dt = np.dtype(np.complex128 if is_cplx else np.float64)
        c_stor = 2 if is_cplx else 1
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        can_aot_pde = lib is not None and (not is_cplx or spec.family == "helmholtz")
        bc, gc = complex(spec.beta_dl), complex(spec.gamma_sl)
        b_v: Any = bc if is_cplx else float(bc.real)
        g_v: Any = gc if is_cplx else float(gc.real)

        # 1. Far-field octree FMM + leaf L2P matrices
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
            leaf_c = np.ascontiguousarray(
                self._octree.leaf_centers[self._octree.panel_to_leaf],
                dtype=np.float64,
            )
            leaf_r = np.full(n_p, float(self._octree.leaf_radius), dtype=np.float64)
            self._eval_reg_mats_into(lib, leaf_c, leaf_r, self._leaf_reg_mats)

        # 2. Quadrature parameters + compiled self-patch dense blocks
        n_rad, n_ang, psi_pw, n_sinh, sinh_pw, d_sinh_cut, d_mid_cut = (
            _select_quadrature_params(surface, tol)
        )
        self._n_rad, self._n_ang, self._psi_pw = n_rad, n_ang, psi_pw
        st = _build_self_polar_sinh_table(q, n_rad, n_ang, psi_pw)
        self._self_table = st
        bary_w = _barycentric_weights_1d(surface.gl_x)
        gl_n, gw_n = leggauss(n_sinh)
        gl_n, gw_n = (
            np.ascontiguousarray(gl_n, dtype=np.float64),
            np.ascontiguousarray(gw_n, dtype=np.float64),
        )

        self_blocks = np.zeros((n_p, n_b, n_b), dtype=dt)
        if can_aot_pde:
            assert lib is not None
            lib.build_self_blocks(
                q,
                spec.kernel_code,
                float(spec.param),
                b_v,
                g_v,
                st,
                surface.panel_nodes,
                self_blocks,
                self.n_threads,
            )
        else:
            from volumential.fmm.compressed_bbq import _build_self_patch_blocks

            for coeff, lk in ((b_v, "double"), (g_v, "single")):
                if abs(coeff) == 0.0:
                    continue
                lk_t: Literal["single", "double"] = (
                    "double" if lk == "double" else "single"
                )
                sb_part = _build_self_patch_blocks(
                    surface,
                    BBQKernelSpec(spec.family, lk_t, spec.param),
                    part="full",
                    n_rad=n_rad,
                    n_ang=n_ang,
                    psi_panel_width=psi_pw,
                )[0]
                self_blocks += coeff * sb_part

        self._self_blocks = self_blocks
        op_floor = (
            0.5 * abs(bc) if spec.has_dl else 0.25 * abs(gc) * surface.mean_panel_h
        )
        patch_norms = np.empty(n_p, dtype=np.float64)
        v_init = np.ones(n_b, dtype=dt) / math.sqrt(float(n_b))
        for i in range(n_p):
            sb_i, vec, est = self_blocks[i], v_init, 0.0
            for _ in range(4):
                w_v = sb_i @ vec
                nrm = float(np.linalg.norm(w_v))
                if nrm <= 1e-30:
                    est = 0.0
                    break
                vec = sb_i.conj().T @ (w_v / nrm)
                vn = float(np.linalg.norm(vec))
                est = nrm
                if vn <= 1e-30:
                    break
                vec = vec / vn
            patch_norms[i] = max(est, op_floor, 1e-15)

        # 3. Classify all List-1 near pairs by geometry class
        corners = _compute_panel_corners(surface)
        all_near_pairs: list[tuple[int, int, PairClassKind]] = [
            (i, j, classify_panel_pair(surface, i, j, panel_corners=corners))
            for i in range(n_p)
            for j in self._octree.near_panels[i]
        ]

        # 4. Separate analytic ball_p2l_l2p pairs vs quadrature-assembled pairs
        ball_centers = np.ascontiguousarray(surface.panel_centers, dtype=np.float64)
        ball_radii = np.ascontiguousarray(
            np.maximum(surface.panel_radii, 1e-12), dtype=np.float64
        )
        max_bp_ord = min(
            int(
                math.floor(math.sqrt(max(1.0, self.dense_breakeven * float(n_b))))
                - 1
            ),
            self.ball_order,
        )
        bp_accepted: list[tuple[int, int, int, PairClassKind]] = []
        quad_pairs: list[tuple[int, int, PairClassKind]] = []
        if compression == "ball_p2l_l2p" and max_bp_ord >= 3:
            bp_cands: list[list[tuple[int, int, PairClassKind]]] = [
                [] for _ in range(n_p)
            ]
            for i, j, pk in all_near_pairs:
                if pk == "edge_sharing":
                    quad_pairs.append((i, j, pk))
                    continue
                d_min = float(
                    np.min(
                        np.linalg.norm(
                            surface.panel_nodes[j] - ball_centers[i][None, :],
                            axis=-1,
                        )
                    )
                )
                p_ij = _select_analytic_ball_order_for_pair(
                    float(ball_radii[i]) / max(d_min, 1e-15), tol, max_bp_ord
                )
                if p_ij is not None:
                    bp_cands[i].append((j, p_ij, pk))
                else:
                    quad_pairs.append((i, j, pk))
            for i, cands in enumerate(bp_cands):
                if not cands:
                    continue
                mm_i = (max(p for _, p, _ in cands) + 1) ** 2
                tot_bp = n_b * mm_i + sum(
                    c_stor * ((p + 1) ** 2) * n_b for _, p, _ in cands
                )
                if tot_bp < self.dense_breakeven * len(cands) * c_stor * n_b * n_b:
                    bp_accepted.extend((i, j, p_ij, pk) for j, p_ij, pk in cands)
                else:
                    quad_pairs.extend((i, j, pk) for j, _, pk in cands)
        else:
            quad_pairs = list(all_near_pairs)

        # 5. Upsampling tables + chunked assembly & compression with memory budget
        q_mid = q + (6 if tol <= 5e-8 else 4)
        self._q_mid, self._m_mid = q_mid, q_mid * q_mid
        self._n_sinh, self._sinh_pw = n_sinh, sinh_pw
        self._d_sinh_cut, self._d_mid_cut = d_sinh_cut, d_mid_cut
        self._bary_w, self._gl_n, self._gw_n = bary_w, gl_n, gw_n
        mid_l1d, mid_nodes, mid_nrms, mid_wts = _build_panel_upsampling_geometry(
            surface, q_mid
        )
        self._mid_l1d, self._mid_nodes, self._mid_nrms = mid_l1d, mid_nodes, mid_nrms
        self._mid_weights = np.ascontiguousarray(mid_wts, dtype=np.float64)

        dense_by_i: list[list[tuple[int, np.ndarray]]] = [
            [(i, self_blocks[i])] for i in range(n_p)
        ]
        uv_by_i: list[list[tuple[int, np.ndarray, np.ndarray]]] = [
            [] for _ in range(n_p)
        ]
        bp_by_i: list[list[tuple[int, int, PairClassKind]]] = [
            [] for _ in range(n_p)
        ]
        cls_records: dict[PairClassKind, list[tuple[int, int, bool]]] = {
            "self": [(n_b, c_stor * n_b * n_b, True) for _ in range(n_p)],
            "edge_sharing": [],
            "vertex_sharing": [],
            "near_non_touching": [],
        }

        budget = self.memory_budget_bytes
        pair_dense_bytes = c_stor * n_b * n_b * 8
        bp_est_bytes = sum(
            c_stor * ((p_ij + 1) ** 2) * n_b * 8 for _, _, p_ij, _ in bp_accepted
        )
        stored_bytes = int(
            self_blocks.nbytes
            + self._leaf_reg_mats.nbytes
            + self._octree.storage_floats * 8
            + bp_est_bytes
        )
        tmp_cap = (
            min(128 * 1024 * 1024, max(16 * 1024 * 1024, budget // 4))
            if budget > 0
            else 128 * 1024 * 1024
        )
        n_qp = len(quad_pairs)
        chunk_pairs = (
            max(1, min(n_qp, tmp_cap // max(pair_dense_bytes, 1))) if n_qp > 0 else 0
        )

        st_bufs: dict[str, list[np.ndarray]] = {
            k: []
            for k in (
                "sm_i",
                "sm_j",
                "sm_a",
                "mid_i",
                "mid_j",
                "mid_a",
                "sh_i",
                "sh_j",
                "sh_a",
                "sh_u",
                "sh_v",
                "sh_d",
            )
        }
        max_k_c = math.floor(self.dense_breakeven * float(n_b) / 2.0)
        uv_stride = max(1, n_b * max_k_c)
        dense_thresh = self.dense_breakeven * (n_b * n_b)
        node_idx_1d = np.arange(n_b, dtype=np.int32)

        def _append_stream_rows(
            pi_arr: np.ndarray,
            pj_arr: np.ndarray,
            na_arr: np.ndarray,
            del_arr: np.ndarray,
            u0_arr: np.ndarray,
            v0_arr: np.ndarray,
        ) -> None:
            m_sm = del_arr >= d_mid_cut
            m_mid = (~m_sm) & (del_arr >= d_sinh_cut)
            m_sh = del_arr < d_sinh_cut
            for tag, mask in (("sm", m_sm), ("mid", m_mid), ("sh", m_sh)):
                if np.any(mask):
                    st_bufs[f"{tag}_i"].append(pi_arr[mask])
                    st_bufs[f"{tag}_j"].append(pj_arr[mask])
                    st_bufs[f"{tag}_a"].append(na_arr[mask])
            if np.any(m_sh):
                st_bufs["sh_u"].append(u0_arr[m_sh])
                st_bufs["sh_v"].append(v0_arr[m_sh])
                st_bufs["sh_d"].append(np.maximum(del_arr[m_sh], 1e-6))

        for c_start in range(0, n_qp, max(1, chunk_pairs)):
            c_pairs = quad_pairs[c_start : min(n_qp, c_start + chunk_pairs)]
            nc = len(c_pairs)
            c_tgt = np.ascontiguousarray([p[0] for p in c_pairs], dtype=np.int32)
            c_src = np.ascontiguousarray([p[1] for p in c_pairs], dtype=np.int32)
            c_u0, c_v0 = (
                np.empty((nc, n_b), dtype=np.float64),
                np.empty((nc, n_b), dtype=np.float64),
            )
            c_dist, c_del = (
                np.empty((nc, n_b), dtype=np.float64),
                np.empty((nc, n_b), dtype=np.float64),
            )
            if lib is not None:
                lib.closest_point_pairs(
                    q,
                    8,
                    surface.gl_x,
                    bary_w,
                    c_tgt,
                    c_src,
                    surface.panel_nodes,
                    c_u0,
                    c_v0,
                    c_dist,
                    c_del,
                    self.n_threads,
                )
            else:
                for p_idx, (i, j, _) in enumerate(c_pairs):
                    c_u0[p_idx], c_v0[p_idx], c_dist[p_idx], c_del[p_idx] = (
                        closest_point_on_patch_batch(
                            surface.panel_nodes[i],
                            surface.panel_nodes[j],
                            surface.gl_x,
                            n_iter=8,
                        )
                    )

            if budget > 0 and stored_bytes >= budget:
                self.memory_capped = True
                self.n_streaming_near_pairs += nc
                _append_stream_rows(
                    np.broadcast_to(c_tgt[:, None], (nc, n_b)),
                    np.broadcast_to(c_src[:, None], (nc, n_b)),
                    np.broadcast_to(node_idx_1d[None, :], (nc, n_b)),
                    c_del,
                    c_u0,
                    c_v0,
                )
                for _, _, pk in c_pairs:
                    cls_records[pk].append((0, 0, False))
                continue

            c_blks = np.empty((nc, n_b, n_b), dtype=dt)
            if can_aot_pde:
                assert lib is not None
                lib.build_pair_blocks(
                    q,
                    q_mid,
                    n_sinh,
                    sinh_pw,
                    d_sinh_cut,
                    d_mid_cut,
                    spec.kernel_code,
                    float(spec.param),
                    b_v,
                    g_v,
                    surface.gl_x,
                    bary_w,
                    gl_n,
                    gw_n,
                    c_tgt,
                    c_src,
                    c_u0,
                    c_v0,
                    c_del,
                    surface.panel_nodes,
                    surface.panel_normals,
                    surface.panel_weights,
                    mid_nodes,
                    mid_nrms,
                    mid_wts,
                    mid_l1d,
                    c_blks,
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
                    c_blks,
                )

            def _try_store_pair(
                p_idx: int,
                i: int,
                j: int,
                pk: PairClassKind,
                u_f: np.ndarray | None,
                v_f: np.ndarray | None,
                kr: int,
                *,
                del_row: np.ndarray = c_del,
                u0_row: np.ndarray = c_u0,
                v0_row: np.ndarray = c_v0,
                blks_c: np.ndarray = c_blks,
            ) -> None:
                nonlocal stored_bytes
                if kr == 0 and u_f is not None:
                    cls_records[pk].append((0, 0, False))
                    return
                is_d = u_f is None or v_f is None
                add_b = pair_dense_bytes if is_d else c_stor * kr * (2 * n_b) * 8
                if budget > 0 and stored_bytes + add_b > budget:
                    self.memory_capped = True
                    self.n_streaming_near_pairs += 1
                    _append_stream_rows(
                        np.full(n_b, i, dtype=np.int32),
                        np.full(n_b, j, dtype=np.int32),
                        node_idx_1d,
                        del_row[p_idx],
                        u0_row[p_idx],
                        v0_row[p_idx],
                    )
                    cls_records[pk].append((0, 0, False))
                elif is_d:
                    dense_by_i[i].append((j, blks_c[p_idx].copy()))
                    stored_bytes += add_b
                    cls_records[pk].append((n_b, c_stor * n_b * n_b, True))
                else:
                    assert u_f is not None and v_f is not None
                    uv_by_i[i].append((j, u_f, v_f))
                    stored_bytes += add_b
                    cls_records[pk].append((kr, c_stor * kr * (2 * n_b), False))

            if compression in ("adaptive_svd", "ball_p2l_l2p") and lib is not None:
                do_comp = np.ascontiguousarray(
                    [0 if pk == "edge_sharing" else 1 for _, _, pk in c_pairs],
                    dtype=np.int32,
                )
                ref_nrms = np.ascontiguousarray(
                    [float(patch_norms[i]) for i, _, _ in c_pairs], dtype=np.float64
                )
                out_ranks = np.full(nc, -1, dtype=np.int32)
                out_u = np.empty((nc, uv_stride), dtype=dt)
                out_v = np.empty((nc, uv_stride), dtype=dt)
                lib.rrqr_compress_blocks(
                    max_k_c,
                    float(0.25 * tol),
                    do_comp,
                    ref_nrms,
                    c_blks,
                    out_ranks,
                    out_u,
                    out_v,
                    self.n_threads,
                )
                for p_idx, (i, j, pk) in enumerate(c_pairs):
                    kr = int(out_ranks[p_idx])
                    if kr < 0 or kr * (2 * n_b) >= dense_thresh:
                        _try_store_pair(p_idx, i, j, pk, None, None, n_b)
                    elif kr == 0:
                        _try_store_pair(
                            p_idx,
                            i,
                            j,
                            pk,
                            np.empty((n_b, 0), dtype=dt),
                            np.empty((0, n_b), dtype=dt),
                            0,
                        )
                    else:
                        _try_store_pair(
                            p_idx,
                            i,
                            j,
                            pk,
                            out_u[p_idx, : n_b * kr].reshape(n_b, kr).copy(),
                            out_v[p_idx, : kr * n_b].reshape(kr, n_b).copy(),
                            kr,
                        )
            else:
                for p_idx, (i, j, pk) in enumerate(c_pairs):
                    if compression == "dense" or pk == "edge_sharing":
                        _try_store_pair(p_idx, i, j, pk, None, None, n_b)
                    else:
                        u_f, v_f, k_r, is_d = _randomized_or_exact_svd_compress(
                            c_blks[p_idx],
                            tol=0.25 * tol,
                            ref_norm=float(patch_norms[i]),
                            dense_breakeven=self.dense_breakeven,
                        )
                        _try_store_pair(
                            p_idx,
                            i,
                            j,
                            pk,
                            None if is_d else u_f,
                            None if is_d else v_f,
                            k_r,
                        )

        # Pack streaming overflow CSR buffers
        def _cat(key: str, d_type: Any) -> np.ndarray:
            return (
                np.concatenate(st_bufs[key])
                if st_bufs[key]
                else np.empty(0, dtype=d_type)
            )

        if self.n_streaming_near_pairs > 0:
            self._stream_sinh_ptr, sh_p = _pack_csr_row_tasks(
                n_p,
                _cat("sh_i", np.int32),
                _cat("sh_a", np.int32),
                _cat("sh_j", np.int32),
                _cat("sh_u", np.float64),
                _cat("sh_v", np.float64),
                _cat("sh_d", np.float64),
            )
            (
                self._stream_sinh_tgt_loc,
                self._stream_sinh_src_pan,
                self._stream_sinh_u0,
                self._stream_sinh_v0,
                self._stream_sinh_del,
            ) = sh_p
            self._stream_mid_ptr, mid_p = _pack_csr_row_tasks(
                n_p,
                _cat("mid_i", np.int32),
                _cat("mid_a", np.int32),
                _cat("mid_j", np.int32),
            )
            self._stream_mid_tgt_loc, self._stream_mid_src_pan = mid_p
            self._stream_sm_ptr, sm_p = _pack_csr_row_tasks(
                n_p,
                _cat("sm_i", np.int32),
                _cat("sm_a", np.int32),
                _cat("sm_j", np.int32),
            )
            self._stream_sm_tgt_loc, self._stream_sm_src_pan = sm_p
            self._mid_x, self._mid_y, self._mid_z = (
                np.ascontiguousarray(mid_nodes[:, :, a].ravel(), dtype=np.float64)
                for a in range(3)
            )
            self._mid_nx, self._mid_ny, self._mid_nz = (
                np.ascontiguousarray(mid_nrms[:, :, a].ravel(), dtype=np.float64)
                for a in range(3)
            )
        else:
            e32, e64, zp = (
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float64),
                np.zeros(n_p + 1, dtype=np.int32),
            )
            self._stream_sinh_ptr = self._stream_mid_ptr = self._stream_sm_ptr = zp
            self._stream_sinh_tgt_loc = self._stream_sinh_src_pan = (
                self._stream_mid_tgt_loc
            ) = self._stream_mid_src_pan = self._stream_sm_tgt_loc = (
                self._stream_sm_src_pan
            ) = e32
            self._stream_sinh_u0 = self._stream_sinh_v0 = self._stream_sinh_del = (
                self._mid_x
            ) = self._mid_y = self._mid_z = self._mid_nx = self._mid_ny = (
                self._mid_nz
            ) = e64

        # Pack accepted analytic ball_p2l_l2p pairs
        for i, j, p_ij, pk in bp_accepted:
            bp_by_i[i].append((j, p_ij, pk))
        ball_max_modes, ball_e_off = (
            np.zeros(n_p, dtype=np.int32),
            np.zeros(n_p, dtype=np.int64),
        )
        ball_e_chunks: list[np.ndarray] = []
        bp_ptr = np.zeros(n_p + 1, dtype=np.int32)
        bp_tgt_f: list[int] = []
        bp_src_f: list[int] = []
        bp_ord_f: list[int] = []
        bp_nm_f: list[int] = []
        bp_off_f: list[int] = []
        e_pos = t_pos = 0
        for i, lst in enumerate(bp_by_i):
            if lst:
                max_p_i = max(p_ij for _, p_ij, _ in lst)
                ball_max_modes[i], ball_e_off[i] = (max_p_i + 1) ** 2, e_pos
                e_flat = np.ascontiguousarray(
                    eval_bbq_regular_basis(
                        surface.panel_nodes[i] - ball_centers[i][None, :],
                        float(ball_radii[i]),
                        max_p_i,
                        family=spec.family,
                        param=spec.param,
                    )[0].ravel(),
                    dtype=np.float64,
                )
                ball_e_chunks.append(e_flat)
                e_pos += e_flat.size
                share_e = math.ceil(float(e_flat.size) / float(len(lst)))
                for j, p_ij, pk in lst:
                    nm = (p_ij + 1) ** 2
                    bp_tgt_f.append(i)
                    bp_src_f.append(j)
                    bp_ord_f.append(p_ij)
                    bp_nm_f.append(nm)
                    bp_off_f.append(t_pos)
                    t_pos += nm * n_b
                    cls_records[pk].append((nm, c_stor * nm * n_b + share_e, False))
            bp_ptr[i + 1] = len(bp_src_f)

        self._ball_max_modes, self._ball_e_off = ball_max_modes, ball_e_off
        self._ball_e = (
            np.ascontiguousarray(np.concatenate(ball_e_chunks), dtype=np.float64)
            if ball_e_chunks
            else np.empty(0, dtype=np.float64)
        )
        self._bp_ptr, self._bp_src = (
            bp_ptr,
            np.ascontiguousarray(bp_src_f, dtype=np.int32),
        )
        self._bp_nmodes, self._bp_t_off = (
            np.ascontiguousarray(bp_nm_f, dtype=np.int32),
            np.ascontiguousarray(bp_off_f, dtype=np.int64),
        )
        bp_t_buf = np.empty(t_pos, dtype=dt)
        if bp_src_f:
            if can_aot_pde:
                assert lib is not None
                lib.build_p2l_transfers(
                    spec.kernel_code,
                    float(spec.param),
                    b_v,
                    g_v,
                    np.ascontiguousarray(bp_tgt_f, dtype=np.int32),
                    self._bp_src,
                    np.ascontiguousarray(bp_ord_f, dtype=np.int32),
                    self._bp_t_off,
                    ball_centers,
                    ball_radii,
                    self._octree._sx2,
                    self._octree._sy2,
                    self._octree._sz2,
                    self._octree._snx2,
                    self._octree._sny2,
                    self._octree._snz2,
                    surface.quad_weights.reshape(n_p, n_b),
                    bp_t_buf,
                    self.n_threads,
                )
            else:
                for p_idx in range(len(bp_src_f)):
                    i, j, ord_p, nm, off = (
                        bp_tgt_f[p_idx],
                        bp_src_f[p_idx],
                        bp_ord_f[p_idx],
                        bp_nm_f[p_idx],
                        bp_off_f[p_idx],
                    )
                    ov, og = eval_bbq_outgoing_and_grad(
                        surface.panel_nodes[j] - ball_centers[i][None, :],
                        float(ball_radii[i]),
                        ord_p,
                        family=spec.family,
                        param=spec.param,
                    )
                    t_mat = np.zeros((nm, n_b), dtype=dt)
                    if spec.has_sl:
                        t_mat += g_v * (ov.T * surface.panel_weights[j][None, :])
                    if spec.has_dl:
                        t_mat += b_v * (
                            np.sum(
                                og * surface.panel_normals[j][:, None, :], axis=-1
                            ).T
                            * surface.panel_weights[j][None, :]
                        )
                    bp_t_buf[off : off + nm * n_b] = t_mat.ravel()
        self._bp_tr, self._bp_ti = _split_f64(bp_t_buf, is_cplx)

        # Pack Dense CSR (transposed for unit-stride AVX) and UV CSR
        d_ptr = np.zeros(n_p + 1, dtype=np.int32)
        n_d = sum(len(lst) for lst in dense_by_i)
        d_src_l: list[int] = []
        d_re = np.empty((n_d, n_b, n_b), dtype=np.float64)
        d_im = (
            np.empty((n_d, n_b, n_b), dtype=np.float64)
            if is_cplx
            else np.empty(0, dtype=np.float64)
        )
        d_pos = 0
        for i, lst in enumerate(dense_by_i):
            for j, blk in lst:
                d_src_l.append(j)
                d_re[d_pos] = np.real(blk).T
                if is_cplx:
                    d_im[d_pos] = np.imag(blk).T
                d_pos += 1
            d_ptr[i + 1] = d_pos
        self._d_ptr, self._d_src, self._d_re, self._d_im = (
            d_ptr,
            np.ascontiguousarray(d_src_l, dtype=np.int32),
            d_re,
            d_im,
        )

        (
            self._uv_ptr,
            self._uv_src,
            self._uv_rank,
            self._uv_v_off,
            self._uv_u_off,
            self._uv_vr,
            self._uv_vi,
            self._uv_ur,
            self._uv_ui,
        ) = _pack_uv_csr_lists(uv_by_i, n_p, dt, is_cplx, u_first=True)

        self._bp_by_i = bp_by_i
        self._build_loopty_hybrid_views()

        # Per-pair-class diagnostics
        n_nodes, dense_pf = max(surface.n_nodes, 1), c_stor * n_b * n_b
        stats_list: list[PairClassCompressionStats] = []
        for pk in ("self", "edge_sharing", "vertex_sharing", "near_non_touching"):
            recs = cls_records[pk]
            if not recs:
                continue
            n_cls, ranks = len(recs), [r[0] for r in recs]
            n_fb, stor_fl, dense_eq = (
                sum(1 for r in recs if r[2]),
                sum(r[1] for r in recs),
                n_cls * dense_pf,
            )
            stats_list.append(
                PairClassCompressionStats(
                    pair_kind=pk,
                    n_pairs=n_cls,
                    n_compressed_pairs=n_cls - n_fb,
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
        self.pair_class_stats = tuple(stats_list)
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
            (n_p + len(all_near_pairs)) * dense_pf
        )
        self.storage_floats = int(
            self.near_storage_floats + self._octree.storage_floats
        )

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
        self.total_near_apply_ms = self.total_far_apply_ms = 0.0
        self.total_runtime_near_kernel_evals = self.n_applies = 0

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
        c_blks: np.ndarray,
    ) -> None:
        """Pure-NumPy fallback for assembling near-neighbor pair blocks."""
        from volumential.fmm.compressed_bbq import _eval_separable_sinh_row

        surf = self.surface
        q, n_b, q_mid, is_c = (
            surf.quad_order,
            surf.n_b,
            mid_l1d.shape[0],
            self.spec.is_complex,
        )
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
        for p_idx, (i, j, _) in enumerate(quad_pairs):
            blk = np.zeros((n_b, n_b), dtype=c_blks.dtype)
            y_mat = np.ascontiguousarray(surf.panel_nodes[j].reshape(q, q * 3))
            for a in range(n_b):
                del_a, xa = float(qp_del[p_idx, a]), surf.panel_nodes[i, a : a + 1]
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
                        blk[a] += (
                            coeff
                            * (
                                (mid_l1d.T @ (kv * mid_wts[j]).reshape(q_mid, q_mid))
                                @ mid_l1d
                            ).ravel()
                        )
                    else:
                        rv = _eval_separable_sinh_row(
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
                        )[0]
                        blk[a] += coeff * rv
            c_blks[p_idx] = blk

    def _build_loopty_hybrid_views(self) -> None:
        """Pack flat CSR views for Loopty hybrid apply kernels."""
        raise NotImplementedError
