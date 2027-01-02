# SPDX-License-Identifier: MIT
"""Hybrid precomputed BBQ, two-level preconditioner, and FastBBQEvaluator."""

from __future__ import annotations

import math
import time
from typing import Any, Literal

import numpy as np
from scipy import linalg as sla

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm._bbq_kernels import native_c_bbq_kernel as _bbq_kernel
from volumential.fmm._bie_common.dispatch import (
    as_c128,
    as_f64,
    as_i32,
    as_i64,
    make_rows as _make_bbq_rows,
    pack_csr,
    rc_pair as _rc_pair,
    split_f64,
)
from volumential.fmm._bie_common.solvers import run_right_precond_gmres
from volumential.fmm._surface_bie_kernels import (
    native_c_surface_bie_kernel as _surface_bie_kernel,
)
from volumential.fmm.bbq_fast_eval._backend import (
    _get_bbq_fast_lib,
    _set_bbq_omp_threads,
)
from volumential.fmm.bbq_fast_eval.ball_local import (
    BallLocalExpansionBBQ,
    TargetSpecificBBQ,
    _BBQMatrixFreeBase,
    _iter_active_layers,
    _pack_csr_rows_generic,
)
from volumential.fmm.bbq_fast_eval.specs import (
    FarFieldMode,
    FastBBQApplyStats,
    FastBBQGMRESResult,
    FastBBQMode,
    FastBBQOperatorSpec,
    HybridCompressionMode,
    PairClassCompressionStats,
    PairClassKind,
    _estimate_hybrid_near_bytes,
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
from volumential.fmm.fast_surface_bie.near_field import (
    _bind_dense_csr_stage,
    _bind_uv_csr_stages,
    _pack_uv_csr_lists,
    _pack_uv_mode_csr,
)
from volumential.fmm.fast_surface_bie.preconditioner import (
    _TwoLevelCoarsePreconditionerBase,
)


_pack_csr_row_tasks = _pack_csr_rows_generic


def _rc_slice(
    re: np.ndarray, im: np.ndarray, s: int, e: int, is_c: bool
) -> np.ndarray:
    """Slice real or complex packed flat array ``[s:e]``."""
    return (re[s:e] + 1j * im[s:e]) if is_c else re[s:e]


def _unpack_uv(
    op: HybridPrecomputeBBQ, k: int, n_b: int, is_c: bool
) -> tuple[int, np.ndarray, np.ndarray]:
    """Unpack one packed UV low-rank near block ``(j, U, V)``."""
    kr, uo, vo = int(op._uv_rank[k]), int(op._uv_u_off[k]), int(op._uv_v_off[k])
    uf = _rc_slice(op._uv_ur, op._uv_ui, uo, uo + n_b * kr, is_c).reshape(n_b, kr)
    vf = _rc_slice(op._uv_vr, op._uv_vi, vo, vo + kr * n_b, is_c).reshape(kr, n_b)
    return int(op._uv_src[k]), uf, vf


def _randomized_or_exact_svd_compress(
    block: np.ndarray, *, tol: float, ref_norm: float, dense_breakeven: float = 0.85
) -> tuple[np.ndarray, np.ndarray | None, int, bool]:
    """Compress an ``(m, n)`` block via rank-checked randomized ID/SVD."""
    m, n = block.shape
    thr = float(tol) * max(
        float(ref_norm),
        float(np.linalg.norm(block, "fro")) / math.sqrt(max(min(m, n), 1)), 1e-15,
    )
    max_k = math.floor((float(dense_breakeven) * float(m * n)) / float(m + n))
    if max_k <= 0:
        return np.ascontiguousarray(block), None, min(m, n), True

    def _fin(
        um: np.ndarray, sv: np.ndarray, vh: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None, int, bool]:
        k = int(np.sum(sv > thr))
        if k == 0:
            return (
                np.empty((m, 0), block.dtype), np.empty((0, n), block.dtype),
                0, False,
            )
        if k * (m + n) < float(dense_breakeven) * float(m * n):
            return (
                np.ascontiguousarray(um[:, :k] * sv[None, :k]),
                np.ascontiguousarray(vh[:k]), k, False,
            )
        return np.ascontiguousarray(block), None, min(m, n), True

    kp = min(max_k + 8, m, n)
    if kp < int(0.65 * min(m, n)) and min(m, n) >= 48:
        om = np.random.default_rng(17).standard_normal((n, kp))
        qm, _ = np.linalg.qr(block @ om, mode="reduced")
        bs = qm.conj().T @ block
        if float(np.linalg.norm(block - qm @ bs, "fro")) <= 0.5 * thr:
            ub, sv, vh = sla.svd(bs, full_matrices=False, check_finite=False)
            return _fin(qm @ ub, sv, vh)
    return _fin(*sla.svd(block, full_matrices=False, check_finite=False))


def _select_analytic_ball_order_for_pair(
    rho: float, tol: float, max_order: int
) -> int | None:
    """Return analytic ball order ``p_ij`` for separation ``rho = R_i / d_min``."""
    if rho <= 0.0 or rho >= 0.40:
        return None
    p = max(3, math.ceil(0.80 * (math.log(max(0.10 * tol, 1e-16)) / math.log(rho))))
    return None if p > max_order else p


class HybridPrecomputeBBQ(_BBQMatrixFreeBase):
    """Pair-class-aware precomputed hybrid BBQ (Ball + RKE) evaluator."""

    def __init__(
        self, surface: IntrinsicPatchSurface, spec: FastBBQOperatorSpec, *,
        tol: float = 1e-9, compression: HybridCompressionMode = "adaptive_svd",
        dense_breakeven: float = 0.85, ball_order: int | None = None,
        far_mode: FarFieldMode = "fmm", cache_m2l: bool = False,
        max_memory_bytes: int | None = None,
        n_threads: int = 0, use_compiled: bool = True,
    ) -> None:
        if compression not in ("ball_p2l_l2p", "adaptive_svd", "dense"):
            raise ValueError(f"Unsupported compression mode: {compression!r}")
        if far_mode not in ("fmm", "direct"):
            raise ValueError(f"Unsupported far_mode: {far_mode!r}")
        if max_memory_bytes is not None and int(max_memory_bytes) < 0:
            raise ValueError("max_memory_bytes must be >= 0 or None")
        t0 = time.perf_counter()
        self.compression: HybridCompressionMode = compression
        self.dense_breakeven, self.far_mode = float(dense_breakeven), far_mode
        self.memory_budget_bytes = (
            default_bbq_memory_budget_bytes()
            if max_memory_bytes is None else int(max_memory_bytes)
        )
        self.memory_capped, self.n_streaming_near_pairs = False, 0
        lib = self._init_matrix_free_common(
            surface, spec, tol=tol, ball_order=ball_order,
            cache_m2l=bool(cache_m2l and far_mode == "fmm"),
            build_leaf_reg=(far_mode == "fmm"), build_mid_flat=False,
            n_threads=n_threads, use_compiled=use_compiled,
        )
        n_p, n_b, is_c = surface.n_panels, surface.n_b, spec.is_complex
        dt = np.dtype(np.complex128 if is_c else np.float64)
        c_st = 2 if is_c else 1
        can_aot = lib is not None and (not is_c or spec.family == "helmholtz")
        ly = spec.layer_tuple(is_c)
        sb = self._self_blocks = self._build_self_blocks(lib, can_aot, ly, dt)
        pnorms, corners = self._estimate_patch_norms(sb, dt), _compute_panel_corners(
            surface
        )
        all_near: list[tuple[int, int, PairClassKind]] = [
            (i, j, classify_panel_pair(surface, i, j, panel_corners=corners))
            for i in range(n_p) for j in self._octree.near_panels[i]
        ]
        bctrs = as_f64(surface.panel_centers)
        brads = as_f64(np.maximum(surface.panel_radii, 1e-12))
        bp_acc, qpairs = self._partition_ball_p2l(all_near, bctrs, brads, c_st)
        dense_by_i: list[list[tuple[int, np.ndarray]]] = [
            [(i, sb[i])] for i in range(n_p)
        ]
        uv_by_i: list[list[tuple[int, np.ndarray, np.ndarray]]] = [
            [] for _ in range(n_p)
        ]
        cls_recs: dict[PairClassKind, list[tuple[int, int, bool]]] = {
            "self": [(n_b, c_st * n_b * n_b, True) for _ in range(n_p)],
            "edge_sharing": [], "vertex_sharing": [], "near_non_touching": [],
        }
        self._assemble_and_compress_quad_pairs(
            qpairs, bp_acc, dense_by_i, uv_by_i, cls_recs, pnorms,
            lib, can_aot, ly, dt, c_st,
        )
        self._pack_ball_p2l(
            bp_acc, bctrs, brads, cls_recs, lib, can_aot, ly, dt, c_st
        )
        self._pack_dense_and_uv(dense_by_i, uv_by_i, dt, is_c)
        self._build_loopty_hybrid_views()
        self._finalize_stats(cls_recs, len(all_near), c_st, far_mode, t0)

    def _build_self_blocks(
        self, lib: Any, can_aot: bool, ly: tuple[int, float, Any, Any],
        dt: np.dtype[Any],
    ) -> np.ndarray:
        """Assemble dense self-interaction blocks via AOT or NumPy."""
        s = self.surface
        sb = np.zeros((s.n_panels, s.n_b, s.n_b), dtype=dt)
        if can_aot and lib is not None:
            lib.build_self_blocks(
                s.quad_order, ly, self._self_table, s.panel_nodes, sb, self.n_threads
            )
            return sb
        from volumential.fmm.compressed_bbq import _build_self_patch_blocks

        for coeff, lkt in _iter_active_layers(self.spec, self.spec.is_complex):
            ks = BBQKernelSpec(self.spec.family, lkt, self.spec.param)
            sb += coeff * _build_self_patch_blocks(
                s, ks, part="full", n_rad=self._n_rad,
                n_ang=self._n_ang, psi_panel_width=self._psi_pw,
            )[0]
        return sb

    def _estimate_patch_norms(
        self, sb: np.ndarray, dt: np.dtype[Any]
    ) -> np.ndarray:
        """Estimate spectral norm of each self block via 4 power iterations."""
        s, bc, gc = (
            self.surface, complex(self.spec.beta_dl), complex(self.spec.gamma_sl)
        )
        flr = max(
            0.5 * abs(bc) if self.spec.has_dl else 0.25 * abs(gc) * s.mean_panel_h,
            1e-15,
        )
        v = np.full((s.n_panels, s.n_b), 1.0 / math.sqrt(float(s.n_b)), dt)
        nr = np.zeros(s.n_panels)
        for _ in range(4):
            w = np.einsum("pij,pj->pi", sb, v)
            nr = np.linalg.norm(w, axis=1)
            v = np.einsum(
                "pji,pj->pi", sb.conj(), w / np.maximum(nr, 1e-30)[:, None]
            )
            v /= np.maximum(np.linalg.norm(v, axis=1), 1e-30)[:, None]
        return np.maximum(nr, flr)

    def _partition_ball_p2l(
        self, all_near: list[tuple[int, int, PairClassKind]],
        bctrs: np.ndarray, brads: np.ndarray, c_st: int,
    ) -> tuple[
        list[tuple[int, int, int, PairClassKind]],
        list[tuple[int, int, PairClassKind]],
    ]:
        """Partition near pairs into analytic ball-P2L vs quadrature pairs."""
        s, nb = self.surface, self.surface.n_b
        max_o = min(
            int(math.floor(math.sqrt(max(1.0, self.dense_breakeven * nb))) - 1),
            self.ball_order,
        )
        if self.compression != "ball_p2l_l2p" or max_o < 3:
            return [], list(all_near)
        bp_acc: list[tuple[int, int, int, PairClassKind]] = []
        qp: list[tuple[int, int, PairClassKind]] = []
        cands: list[list[tuple[int, int, PairClassKind]]] = [
            [] for _ in range(s.n_panels)
        ]
        for i, j, pk in all_near:
            if pk == "edge_sharing":
                qp.append((i, j, pk))
                continue
            dm = float(
                np.min(np.linalg.norm(s.panel_nodes[j] - bctrs[i][None], axis=-1))
            )
            pij = _select_analytic_ball_order_for_pair(
                float(brads[i]) / max(dm, 1e-15), self.tol, max_o
            )
            if pij is not None:
                cands[i].append((j, pij, pk))
            else:
                qp.append((i, j, pk))
        for i, cl in enumerate(cands):
            if not cl:
                continue
            mmi = (max(p for _, p, _ in cl) + 1) ** 2
            tot = nb * mmi + sum(c_st * ((p + 1) ** 2) * nb for _, p, _ in cl)
            if tot < self.dense_breakeven * len(cl) * c_st * nb * nb:
                bp_acc.extend((i, j, p, pk) for j, p, pk in cl)
            else:
                qp.extend((i, j, pk) for j, _, pk in cl)
        return bp_acc, qp

    def _assemble_and_compress_quad_pairs(
        self, qpairs: list[tuple[int, int, PairClassKind]],
        bp_acc: list[tuple[int, int, int, PairClassKind]],
        dense_by_i: list[list[tuple[int, np.ndarray]]],
        uv_by_i: list[list[tuple[int, np.ndarray, np.ndarray]]],
        cls_recs: dict[PairClassKind, list[tuple[int, int, bool]]],
        pnorms: np.ndarray, lib: Any, can_aot: bool,
        ly: tuple[int, float, Any, Any], dt: np.dtype[Any], c_st: int,
    ) -> None:
        """Chunked closest-point, pair-block assembly, RRQR/SVD, and streaming."""
        s = self.surface
        n_p, q, n_b = s.n_panels, s.quad_order, s.n_b
        budget, pdb = self.memory_budget_bytes, c_st * n_b * n_b * 8
        bp_b = sum(c_st * ((p + 1) ** 2) * n_b * 8 for _, _, p, _ in bp_acc)
        stored = int(
            self._self_blocks.nbytes + self._leaf_reg_mats.nbytes
            + self._octree.storage_floats * 8 + bp_b
        )
        tcap = min(128 << 20, max(16 << 20, budget // 4)) if budget > 0 else (
            128 << 20
        )
        nqp = len(qpairs)
        chp = max(1, min(nqp, tcap // max(pdb, 1))) if nqp > 0 else 0
        cols: list[list[np.ndarray]] = [[] for _ in range(12)]
        mkc = math.floor(self.dense_breakeven * float(n_b) / 2.0)
        uvs, dthr = max(1, n_b * mkc), self.dense_breakeven * n_b * n_b
        nidx = np.arange(n_b, dtype=np.int32)

        def _stream(
            pi: np.ndarray, pj: np.ndarray, na: np.ndarray,
            dl: np.ndarray, u0: np.ndarray, v0: np.ndarray,
        ) -> None:
            ms = dl >= self._d_mid_cut
            mm, mh = (~ms) & (dl >= self._d_sinh_cut), dl < self._d_sinh_cut
            for base, mk in ((0, ms), (3, mm), (6, mh)):
                if np.any(mk):
                    cols[base].append(pi[mk])
                    cols[base + 1].append(pj[mk])
                    cols[base + 2].append(na[mk])
            if np.any(mh):
                cols[9].append(u0[mh])
                cols[10].append(v0[mh])
                cols[11].append(np.maximum(dl[mh], 1e-6))

        def _put(
            i: int, j: int, pk: PairClassKind, blk: np.ndarray,
            dl_r: np.ndarray, u_r: np.ndarray, v_r: np.ndarray,
            uf: np.ndarray | None, vf: np.ndarray | None, kr: int,
        ) -> None:
            nonlocal stored
            if kr == 0 and uf is not None:
                cls_recs[pk].append((0, 0, False))
                return
            is_d = uf is None or vf is None
            ab = pdb if is_d else c_st * kr * (2 * n_b) * 8
            if budget > 0 and stored + ab > budget:
                self.memory_capped = True
                self.n_streaming_near_pairs += 1
                _stream(
                    np.full(n_b, i, np.int32), np.full(n_b, j, np.int32),
                    nidx, dl_r, u_r, v_r,
                )
                cls_recs[pk].append((0, 0, False))
            elif is_d:
                dense_by_i[i].append((j, blk.copy()))
                stored += ab
                cls_recs[pk].append((n_b, c_st * n_b * n_b, True))
            else:
                assert uf is not None and vf is not None
                uv_by_i[i].append((j, uf, vf))
                stored += ab
                cls_recs[pk].append((kr, c_st * kr * (2 * n_b), False))

        surf3 = (s.panel_nodes, s.panel_normals, s.panel_weights)
        mid4 = (self._mid_nodes, self._mid_nrms, self._mid_weights, self._mid_l1d)
        for c0 in range(0, nqp, max(1, chp)):
            cp = qpairs[c0 : min(nqp, c0 + chp)]
            nc = len(cp)
            ct, cs = as_i32([p[0] for p in cp]), as_i32([p[1] for p in cp])
            cu, cv, cd_, cdl = (np.empty((nc, n_b)) for _ in range(4))
            if lib is not None:
                lib.closest_point_pairs(
                    q, 8, s.gl_x, self._bary_w, ct, cs, s.panel_nodes,
                    (cu, cv, cd_, cdl), self.n_threads,
                )
            else:
                for pi, (i, j, _) in enumerate(cp):
                    cu[pi], cv[pi], cd_[pi], cdl[pi] = closest_point_on_patch_batch(
                        s.panel_nodes[i], s.panel_nodes[j], s.gl_x, n_iter=8
                    )
            if budget > 0 and stored >= budget:
                self.memory_capped = True
                self.n_streaming_near_pairs += nc
                _stream(
                    np.broadcast_to(ct[:, None], (nc, n_b)),
                    np.broadcast_to(cs[:, None], (nc, n_b)),
                    np.broadcast_to(nidx[None], (nc, n_b)), cdl, cu, cv,
                )
                for _, _, pk in cp:
                    cls_recs[pk].append((0, 0, False))
                continue
            cbl = np.empty((nc, n_b, n_b), dt)
            if can_aot and lib is not None:
                lib.build_pair_blocks(
                    q, self._q_mid, self._n_sinh, self._sinh_pw, self._d_sinh_cut,
                    self._d_mid_cut, ly, s.gl_x, self._bary_w, self._gl_n,
                    self._gw_n, (ct, cs, cu, cv, cdl), surf3, mid4, cbl,
                    self.n_threads,
                )
            else:
                self._build_pair_blocks_numpy(cp, cu, cv, cdl, cbl)
            use_rrqr = self.compression != "dense" and lib is not None
            rks = np.full(nc, -1, np.int32)
            ou = ov = np.empty((0, 0), dt)
            if use_rrqr and lib is not None:
                doc = as_i32([0 if pk == "edge_sharing" else 1 for _, _, pk in cp])
                rn = as_f64([float(pnorms[i]) for i, _, _ in cp])
                ou, ov = np.empty((nc, uvs), dt), np.empty((nc, uvs), dt)
                lib.rrqr_compress_blocks(
                    mkc, float(0.25 * self.tol), doc, rn, cbl, rks, ou, ov,
                    self.n_threads,
                )
            for pi, (i, j, pk) in enumerate(cp):
                if use_rrqr:
                    kr = int(rks[pi])
                    if kr < 0 or kr * (2 * n_b) >= dthr:
                        uf, vf, kr = None, None, n_b
                    elif kr == 0:
                        uf, vf = np.empty((n_b, 0), dt), np.empty((0, n_b), dt)
                    else:
                        uf = ou[pi, : n_b * kr].reshape(n_b, kr).copy()
                        vf = ov[pi, : kr * n_b].reshape(kr, n_b).copy()
                elif self.compression == "dense" or pk == "edge_sharing":
                    uf, vf, kr = None, None, n_b
                else:
                    uf, vf, kr, is_d = _randomized_or_exact_svd_compress(
                        cbl[pi], tol=0.25 * self.tol, ref_norm=float(pnorms[i]),
                        dense_breakeven=self.dense_breakeven,
                    )
                    if is_d:
                        uf = vf = None
                _put(i, j, pk, cbl[pi], cdl[pi], cu[pi], cv[pi], uf, vf, kr)

        def _cat(idx: int, t_: Any) -> np.ndarray:
            return np.concatenate(cols[idx]) if cols[idx] else np.empty(0, t_)

        if self.n_streaming_near_pairs > 0:
            sh_p, sh_v = _pack_csr_rows_generic(
                n_p, _cat(6, np.int32), _cat(8, np.int32), _cat(7, np.int32),
                _cat(9, np.float64), _cat(10, np.float64), _cat(11, np.float64),
            )
            m_p, m_v = _pack_csr_rows_generic(
                n_p, _cat(3, np.int32), _cat(5, np.int32), _cat(4, np.int32)
            )
            s_p, s_v = _pack_csr_rows_generic(
                n_p, _cat(0, np.int32), _cat(2, np.int32), _cat(1, np.int32)
            )
            self._stream_csrs: tuple[tuple[np.ndarray, ...], ...] = (
                (sh_p, *sh_v), (m_p, *m_v), (s_p, *s_v),
            )
            self._mid_src6 = (
                *(as_f64(self._mid_nodes[:, :, a].ravel()) for a in range(3)),
                *(as_f64(self._mid_nrms[:, :, a].ravel()) for a in range(3)),
            )
        else:
            e32, e64, zp = np.empty(0, np.int32), np.empty(0), np.zeros(
                n_p + 1, np.int32
            )
            self._stream_csrs = (
                (zp, e32, e32, e64, e64, e64), (zp, e32, e32), (zp, e32, e32),
            )

    def _pack_ball_p2l(
        self, bp_acc: list[tuple[int, int, int, PairClassKind]],
        bctrs: np.ndarray, brads: np.ndarray,
        cls_recs: dict[PairClassKind, list[tuple[int, int, bool]]],
        lib: Any, can_aot: bool, ly: tuple[int, float, Any, Any],
        dt: np.dtype[Any], c_st: int,
    ) -> None:
        """Assemble and pack shared-ball P2L transfers and evaluation bases."""
        s, n_p, n_b = self.surface, self.surface.n_panels, self.surface.n_b
        bp_by_i: list[list[tuple[int, int, PairClassKind]]] = [
            [] for _ in range(n_p)
        ]
        for i, j, pij, pk in bp_acc:
            bp_by_i[i].append((j, pij, pk))
        bmm, beo = np.zeros(n_p, np.int32), np.zeros(n_p, np.int64)
        bec, bp_ptr = [], np.zeros(n_p + 1, np.int32)
        bt, bs, bo, bnm, boff = [], [], [], [], []
        epos = t_pos = 0
        for i, lst in enumerate(bp_by_i):
            if lst:
                mpi = max(p for _, p, _ in lst)
                bmm[i], beo[i] = (mpi + 1) ** 2, epos
                ef = as_f64(eval_bbq_regular_basis(
                    s.panel_nodes[i] - bctrs[i][None], float(brads[i]), mpi,
                    family=self.spec.family, param=self.spec.param,
                )[0].ravel())
                bec.append(ef)
                epos += ef.size
                she = math.ceil(float(ef.size) / float(len(lst)))
                for j, pij, pk in lst:
                    nm = (pij + 1) ** 2
                    bt.append(i)
                    bs.append(j)
                    bo.append(pij)
                    bnm.append(nm)
                    boff.append(t_pos)
                    t_pos += nm * n_b
                    cls_recs[pk].append((nm, c_st * nm * n_b + she, False))
            bp_ptr[i + 1] = len(bs)
        self._ball_max_modes, self._ball_e_off = bmm, beo
        self._ball_e = as_f64(np.concatenate(bec)) if bec else np.empty(0)
        self._bp_ptr, self._bp_src = bp_ptr, as_i32(bs)
        self._bp_nmodes, self._bp_t_off = as_i32(bnm), as_i64(boff)
        tbuf = np.empty(t_pos, dt)
        if bs:
            if can_aot and lib is not None:
                lib.build_p2l_transfers(
                    ly, as_i32(bt), self._bp_src, as_i32(bo), self._bp_t_off,
                    bctrs, brads, self._octree._s_src6,
                    s.quad_weights.reshape(n_p, n_b), tbuf, self.n_threads,
                )
            else:
                bv, gv = ly[2], ly[3]
                for pi in range(len(bs)):
                    i, j, op, nm, off = bt[pi], bs[pi], bo[pi], bnm[pi], boff[pi]
                    ov, og = eval_bbq_outgoing_and_grad(
                        s.panel_nodes[j] - bctrs[i][None], float(brads[i]), op,
                        family=self.spec.family, param=self.spec.param,
                    )
                    tm, wj = np.zeros((nm, n_b), dt), s.panel_weights[j][None]
                    if self.spec.has_sl:
                        tm += gv * (ov.T * wj)
                    if self.spec.has_dl:
                        tm += bv * (
                            np.sum(og * s.panel_normals[j][:, None, :], -1).T * wj
                        )
                    tbuf[off : off + nm * n_b] = tm.ravel()
        self._bp_tr, self._bp_ti = split_f64(tbuf, self.spec.is_complex)
        self._bp_by_i = bp_by_i

    def _pack_dense_and_uv(
        self, dense_by_i: list[list[tuple[int, np.ndarray]]],
        uv_by_i: list[list[tuple[int, np.ndarray, np.ndarray]]],
        dt: np.dtype[Any], is_c: bool,
    ) -> None:
        """Pack dense and UV low-rank near blocks into contiguous CSR."""
        n_p, n_b = self.surface.n_panels, self.surface.n_b
        dptr, nd = np.zeros(n_p + 1, np.int32), sum(len(x) for x in dense_by_i)
        dsrc: list[int] = []
        dre = np.empty((nd, n_b, n_b))
        dim = np.empty((nd, n_b, n_b)) if is_c else np.empty(0)
        dp = 0
        for i, lst in enumerate(dense_by_i):
            for j, blk in lst:
                dsrc.append(j)
                dre[dp] = np.real(blk).T
                if is_c:
                    dim[dp] = np.imag(blk).T
                dp += 1
            dptr[i + 1] = dp
        self._d_ptr, self._d_src, self._d_re, self._d_im = (
            dptr, as_i32(dsrc), dre, dim
        )
        (
            self._uv_ptr, self._uv_src, self._uv_rank, self._uv_v_off,
            self._uv_u_off, self._uv_vr, self._uv_vi, self._uv_ur, self._uv_ui,
        ) = _pack_uv_csr_lists(uv_by_i, n_p, dt, is_c, u_first=True)

    def _finalize_stats(
        self, cls_recs: dict[PairClassKind, list[tuple[int, int, bool]]],
        n_near: int, c_st: int, far_mode: FarFieldMode, t0: float,
    ) -> None:
        """Compute per-class compression diagnostics and optional direct far."""
        s = self.surface
        nn, dpf = max(s.n_nodes, 1), c_st * s.n_b * s.n_b
        stl = []
        for pk in ("self", "edge_sharing", "vertex_sharing", "near_non_touching"):
            recs = cls_recs[pk]
            if not recs:
                continue
            nc, rks = len(recs), [r[0] for r in recs]
            nfb, sfl, deq = sum(1 for r in recs if r[2]), sum(r[1] for r in recs), (
                nc * dpf
            )
            stl.append(PairClassCompressionStats(
                pk, nc, nc - nfb, nfb, float(nfb) / nc, float(np.median(rks)),
                float(np.mean(rks)), int(np.max(rks)), int(sfl), int(deq),
                float(sfl) / nn, float(sfl * 8 / (1024.0 * 1024.0)),
                float(sfl) / max(deq, 1),
            ))
        self.pair_class_stats = tuple(stl)
        self.near_storage_floats = int(
            c_st * (
                self._d_re.size + self._uv_ur.size + self._uv_vr.size
                + self._bp_tr.size
            ) + self._ball_e.size
        )
        self.dense_near_equivalent_floats = int((s.n_panels + n_near) * dpf)
        self.storage_floats = int(
            self.near_storage_floats + self._octree.storage_floats
        )
        self._direct_far: Any = None
        if far_mode == "direct":
            from volumential.fmm.fast_surface_bie import CompiledFarFieldDirect

            self._direct_far = CompiledFarFieldDirect(
                s, tuple(self._octree.far_panels), kernel_family=self.spec.family,
                param=self.spec.param, beta_dl=self.spec.beta_dl,
                gamma_sl=self.spec.gamma_sl,
            )
        self.setup_ms = (time.perf_counter() - t0) * 1e3
        self.last_stats: FastBBQApplyStats | None = None
        self.total_near_apply_ms = self.total_far_apply_ms = 0.0
        self.total_runtime_near_kernel_evals = self.n_applies = 0

    def _build_pair_blocks_numpy(
        self, qpairs: list[tuple[int, int, PairClassKind]],
        u0: np.ndarray, v0: np.ndarray, dl: np.ndarray, cbl: np.ndarray,
    ) -> None:
        """Pure-NumPy fallback for assembling near-neighbor pair blocks."""
        from volumential.fmm.compressed_bbq import _eval_separable_sinh_row

        s, is_c = self.surface, self.spec.is_complex
        q, nb, qm = s.quad_order, s.n_b, self._q_mid
        layers = _iter_active_layers(self.spec, is_c)
        for pi, (i, j, _) in enumerate(qpairs):
            blk = np.zeros((nb, nb), cbl.dtype)
            ym = as_f64(s.panel_nodes[j].reshape(q, q * 3))
            for a in range(nb):
                da, xa = float(dl[pi, a]), s.panel_nodes[i, a : a + 1]
                for coeff, lkt in layers:
                    ks = BBQKernelSpec(self.spec.family, lkt, self.spec.param)
                    is_d = lkt == "double"
                    if da >= self._d_mid_cut:
                        kv = eval_windowed_kernel(
                            xa - s.panel_nodes[j],
                            s.panel_normals[j] if is_d else None, ks, part="full",
                        )
                        blk[a] += coeff * (kv * s.panel_weights[j])
                    elif da >= self._d_sinh_cut:
                        kv = eval_windowed_kernel(
                            xa - self._mid_nodes[j],
                            self._mid_nrms[j] if is_d else None, ks, part="full",
                        )
                        wm = (kv * self._mid_weights[j]).reshape(qm, qm)
                        blk[a] += coeff * (
                            self._mid_l1d.T @ wm @ self._mid_l1d
                        ).ravel()
                    else:
                        blk[a] += coeff * _eval_separable_sinh_row(
                            s.panel_nodes[i, a], ym, s.gl_x, float(u0[pi, a]),
                            float(v0[pi, a]), max(da, 1e-6), ks, part="full",
                            n_pts=self._n_sinh, panel_width=self._sinh_pw,
                        )[0]
            cbl[pi] = blk

    def reset_timers(self) -> None:
        """Reset accumulated apply timers and matvec counters."""
        self.total_near_apply_ms = self.total_far_apply_ms = 0.0
        self.total_runtime_near_kernel_evals = self.n_applies = 0

    def _apply_streaming_near_add(
        self, dens: np.ndarray, out_r: np.ndarray,
        out_i: np.ndarray | None, *, nt: int,
    ) -> int:
        """Add on-the-fly streaming overflow near pairs when memory-capped."""
        if self.n_streaming_near_pairs == 0:
            return 0
        ke = np.zeros(1, np.int64)
        self._apply_row_rules(
            dens, dens * self.surface.quad_weights, out_r, out_i, ke,
            _get_bbq_fast_lib() if self.use_compiled else None, nt,
            include_self=False, csrs=self._stream_csrs,
        )
        return int(ke[0])

    def _build_loopty_hybrid_views(self) -> None:
        """Build zero-copy Loopty CSR views for dense, UV, and ball-P2L stages."""
        n_p, n_b, is_c = (
            self.surface.n_panels, self.surface.n_b, self.spec.is_complex
        )
        self._d_src_rows = _make_bbq_rows(self._d_ptr, self._d_src)
        self._d_id_rows = _make_bbq_rows(
            self._d_ptr, np.arange(self._d_src.size, dtype=np.int32)
        )
        self._bound_near_plans: dict[tuple[bool, ...], tuple[Any, ...]] = {}
        (
            self._n_uv_modes, self._uv_mode_src, self._uv_mode_id_rows,
            self._uv_ut_r, self._uv_ut_i,
        ) = _pack_uv_mode_csr(
            n_p, n_b, is_c, self._uv_ptr, self._uv_src, self._uv_rank,
            self._uv_u_off, self._uv_ur, self._uv_ui, make_rows_fn=_make_bbq_rows,
        )
        nbp = self._n_bp_rows = (
            int(np.sum(self._bp_nmodes)) if self._bp_nmodes.size > 0 else 0
        )
        if nbp == 0:
            self._n_bp_loc = 0
            self._bp_row_src = np.empty(0, np.int32)
            self._bp_e_t_modes = np.empty((0, n_b))
            self._bp_l2p_loc_rows = self._bp_loc_row_ids_rows = None
            return
        bps = as_i32(np.repeat(self._bp_src, self._bp_nmodes))
        bps.setflags(write=False)
        self._bp_row_src = bps
        lptr = np.zeros(n_p + 1, np.int64)
        for i in range(n_p):
            lptr[i + 1] = lptr[i] + (
                int(self._ball_max_modes[i])
                if self._bp_ptr[i] < self._bp_ptr[i + 1] else 0
            )
        nloc = self._n_bp_loc = int(lptr[-1])
        etm, ll, rcur = np.empty((nloc, n_b)), [[] for _ in range(nloc)], 0
        for i in range(n_p):
            l0, l1 = int(lptr[i]), int(lptr[i + 1])
            if l1 > l0:
                e0 = int(self._ball_e_off[i])
                etm[l0:l1] = self._ball_e[e0 : e0 + n_b * (l1 - l0)].reshape(
                    n_b, l1 - l0
                ).T
            for k in range(int(self._bp_ptr[i]), int(self._bp_ptr[i + 1])):
                nm = int(self._bp_nmodes[k])
                for m in range(nm):
                    ll[l0 + m].append(rcur + m)
                rcur += nm
        lrp, lrv = pack_csr(ll, dtype=np.int32)
        self._bp_e_t_modes = etm
        self._bp_l2p_loc_rows = _make_bbq_rows(lptr, np.arange(nloc, dtype=np.int32))
        self._bp_loc_row_ids_rows = _make_bbq_rows(lrp, lrv)

    def _get_bound_near_plan(
        self, *, is_c: bool, par_p: bool, par_uv: bool, par_bp: bool, par_loc: bool
    ) -> tuple[Any, ...]:
        """Return cached zero-overhead bound Loopty near-field execution plan."""
        key = (bool(is_c), bool(par_p), bool(par_uv), bool(par_bp), bool(par_loc))
        plan = self._bound_near_plans.get(key)
        if plan is not None:
            return plan
        n_p, n_b, dt = (
            self.surface.n_panels, self.surface.n_b, ("<c16" if is_c else "<f8")
        )
        xr, yr = np.empty((n_p, n_b)), np.zeros((n_p, n_b))
        xi = np.empty((n_p, n_b)) if is_c else None
        yi = np.zeros((n_p, n_b)) if is_c else None
        st: list[Any] = []
        if self._d_src.size > 0:
            st.append(_bind_dense_csr_stage(
                self._d_src_rows, self._d_id_rows, self._d_re.reshape(-1, n_b, n_b),
                self._d_im.reshape(-1, n_b, n_b) if is_c else self._d_im,
                xr, xi, yr, yi, is_cplx=is_c, parallel=par_p,
            ))
        if self._n_uv_modes > 0:
            st.extend(_bind_uv_csr_stages(
                self._uv_mode_src, self._uv_mode_id_rows,
                self._uv_vr.reshape(self._n_uv_modes, n_b),
                self._uv_vi.reshape(self._n_uv_modes, n_b) if is_c else self._uv_vi,
                self._uv_ut_r, self._uv_ut_i, xr, xi, yr, yi,
                is_cplx=is_c, par=par_p, par_proj=par_uv,
            ))
        if self._n_bp_rows > 0:
            zr, lr = np.empty(self._n_bp_rows), np.empty(self._n_bp_loc)
            zi = np.empty(self._n_bp_rows) if is_c else None
            li = np.empty(self._n_bp_loc) if is_c else None
            btr = self._bp_tr.reshape(self._n_bp_rows, n_b)
            bti = self._bp_ti.reshape(self._n_bp_rows, n_b) if is_c else self._bp_ti
            st.append(_surface_bie_kernel("mode_v_proj", dt, parallel=par_bp).bind(
                mode_src=self._bp_row_src, **_rc_pair("v_modes", btr, bti, is_c),
                **_rc_pair("x", xr, xi, is_c), **_rc_pair("z", zr, zi, is_c),
            ))
            st.append(_bbq_kernel(
                "bbq_bp_loc_reduce_csr", dt, parallel=par_loc
            ).bind(
                row_ids=self._bp_loc_row_ids_rows,
                **_rc_pair("z_bp", zr, zi, is_c),
                **_rc_pair("loc_flat", lr, li, is_c),
            ))
            if is_c:
                st.append(_bbq_kernel(
                    "bbq_real_e_complex_l2p_csr", "<f8", parallel=par_p
                ).bind(
                    loc_id=self._bp_l2p_loc_rows, e_t_modes=self._bp_e_t_modes,
                    loc_re=lr, loc_im=li, y_re=yr, y_im=yi,
                ))
            else:
                st.append(_surface_bie_kernel(
                    "uv_modes_csr_accum", "<f8", parallel=par_p
                ).bind(
                    mode_id=self._bp_l2p_loc_rows, u_t_modes=self._bp_e_t_modes,
                    z=lr, y=yr,
                ))
        plan = (xr, xi, yr, yi, tuple(st))
        self._bound_near_plans[key] = plan
        return plan

    def _apply_near_loopty(
        self, xr: np.ndarray, xi: np.ndarray | None,
        yr: np.ndarray, yi: np.ndarray | None, nt: int,
    ) -> None:
        """Apply packed dense + UV + shared-ball near blocks via Loopty."""
        n_p, n_b = self.surface.n_panels, self.surface.n_b
        is_c, m = (xi is not None and yi is not None), (int(nt) != 1)
        pp, puv, pbp, ploc = (
            m and n_p >= 4, m and self._n_uv_modes >= 32,
            m and self._n_bp_rows >= 32, m and self._n_bp_loc >= 32,
        )
        if (pp or puv or pbp or ploc) and int(nt) > 1:
            _set_bbq_omp_threads(int(nt))
        x_r, x_i, y_r, y_i, st = self._get_bound_near_plan(
            is_c=is_c, par_p=pp, par_uv=puv, par_bp=pbp, par_loc=ploc
        )
        np.copyto(x_r, xr.reshape(n_p, n_b))
        if is_c and xi is not None:
            np.copyto(x_i, xi.reshape(n_p, n_b))
        if self._d_src.size == 0:
            y_r.fill(0.0)
            if is_c:
                y_i.fill(0.0)
        for fn in st:
            fn()
        np.copyto(yr.reshape(n_p, n_b), y_r)
        if is_c and yi is not None:
            np.copyto(yi.reshape(n_p, n_b), y_i)

    def _apply_near_numpy(self, vec: np.ndarray) -> np.ndarray:
        """Pure-NumPy fallback for hybrid precomputed near-field apply."""
        n_p, n_b, oc = self.surface.n_panels, self.surface.n_b, self.spec.is_complex
        dt = np.complex128 if (oc or bool(np.iscomplexobj(vec))) else np.float64
        xp = vec.reshape(n_p, n_b).astype(dt, copy=False)
        yp = np.zeros((n_p, n_b), dt)
        for i in range(n_p):
            for k in range(int(self._d_ptr[i]), int(self._d_ptr[i + 1])):
                blk = (self._d_re[k] + 1j * self._d_im[k]) if oc else self._d_re[k]
                yp[i] += xp[self._d_src[k]] @ blk
            for k in range(int(self._uv_ptr[i]), int(self._uv_ptr[i + 1])):
                j, uf, vf = _unpack_uv(self, k, n_b, oc)
                yp[i] += uf @ (vf @ xp[j])
            bs, be = int(self._bp_ptr[i]), int(self._bp_ptr[i + 1])
            if bs < be:
                mm = int(self._ball_max_modes[i])
                loc = np.zeros(mm, dt)
                for k in range(bs, be):
                    nm, off = int(self._bp_nmodes[k]), int(self._bp_t_off[k])
                    tm = _rc_slice(self._bp_tr, self._bp_ti, off, off + nm * n_b, oc)
                    loc[:nm] += tm.reshape(nm, n_b) @ xp[self._bp_src[k]]
                e0 = int(self._ball_e_off[i])
                yp[i] += self._ball_e[e0 : e0 + n_b * mm].reshape(n_b, mm) @ loc
        return yp.reshape(n_p * n_b)

    def apply_near(
        self, density: np.ndarray, *, n_threads: int | None = None
    ) -> np.ndarray:
        """Apply only the precomputed hybrid near-field operator."""
        nt, n_tot = (
            self.n_threads if n_threads is None else int(n_threads)
        ), self.surface.n_nodes
        vec = np.asarray(density).reshape(n_tot)
        self._last_stream_kevals = 0
        if not self.spec.is_complex and bool(np.iscomplexobj(vec)):
            yr = self.apply_near(as_f64(vec.real), n_threads=nt)
            ker = self._last_stream_kevals
            yi = self.apply_near(as_f64(vec.imag), n_threads=nt)
            self._last_stream_kevals += ker
            return yr + 1j * yi
        is_c = self.spec.is_complex
        x = as_c128(vec) if is_c else as_f64(vec)
        if self.use_compiled and native_c_available():
            yr, yi = np.zeros(n_tot), (np.zeros(n_tot) if is_c else None)
            self._apply_near_loopty(
                as_f64(x.real) if is_c else x,
                as_f64(x.imag) if is_c else None, yr, yi, nt,
            )
        else:
            yc = self._apply_near_numpy(x)
            if self.n_streaming_near_pairs == 0:
                return yc
            yr, yi = (
                (as_f64(yc.real), as_f64(yc.imag)) if is_c else (as_f64(yc), None)
            )
        if self.n_streaming_near_pairs > 0:
            self._last_stream_kevals = self._apply_streaming_near_add(
                x, yr, yi, nt=nt
            )
        return (yr + 1j * yi) if (is_c and yi is not None) else yr

    def apply(
        self, density: np.ndarray, *, n_threads: int | None = None
    ) -> np.ndarray:
        """Apply ``alpha*I + beta*D + gamma*S`` with zero near-field kernel evals."""
        t0 = time.perf_counter()
        nt = self.n_threads if n_threads is None else int(n_threads)
        n_p, n_b, n_tot = (
            self.surface.n_panels, self.surface.n_b, self.surface.n_nodes
        )
        vec = np.asarray(density).reshape(n_tot)
        is_c = self.spec.is_complex or bool(np.iscomplexobj(vec))
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        tn0 = time.perf_counter()
        out = self.apply_near(vec, n_threads=nt)
        ac = complex(self.spec.alpha)
        if abs(ac) > 0.0:
            out = out + (ac if is_c else ac.real) * vec
        near_ms, far_ke = (time.perf_counter() - tn0) * 1e3, 0
        if self.far_mode == "direct" and self._direct_far is not None:
            tf0 = time.perf_counter()
            out = out + self._direct_far.apply(
                vec, n_threads=nt, use_compiled=self.use_compiled
            )
            far_ms = (time.perf_counter() - tf0) * 1e3
            far_ke = int(sum(len(f) for f in self._octree.far_panels) * n_b * n_b)
        else:
            fr, fi = np.zeros(n_tot), (np.zeros(n_tot) if is_c else None)
            far_ms = self._apply_far_l2p(vec, fr, fi, lib, nt)
            out = out + ((fr + 1j * fi) if (is_c and fi is not None) else fr)
        self.total_near_apply_ms += near_ms
        self.total_far_apply_ms += far_ms
        self.total_runtime_near_kernel_evals += int(self._last_stream_kevals)
        self.n_applies += 1
        self.last_stats = FastBBQApplyStats(
            f"hybrid_precompute_bbq_{self.compression}", float(self.setup_ms),
            float((time.perf_counter() - t0) * 1e3), float(far_ms), 0.0, 0.0, 0.0,
            float(near_ms), int(self._last_stream_kevals), int(far_ke), int(n_p),
            int(self.ball_order), int(self.n_modes), int(self.storage_floats),
            float(self.storage_floats * 8 / (1024.0 * 1024.0)),
        )
        return out

    def build_two_level_preconditioner(
        self, *, q_coarse: int = 4, use_self_smoother: bool = True
    ) -> TwoLevelSpectralPreconditioner:
        """Build a two-level spectral coarse-grid preconditioner."""
        return TwoLevelSpectralPreconditioner(
            self, q_coarse=q_coarse, use_self_smoother=use_self_smoother,
            n_threads=self.n_threads, use_compiled=self.use_compiled,
        )

    def solve_gmres(
        self, rhs: np.ndarray, *,
        preconditioner: TwoLevelSpectralPreconditioner | None = None,
        tol: float = 1e-10, restart: int = 50, maxiter: int = 200,
        n_threads: int | None = None,
    ) -> FastBBQGMRESResult:
        """Solve ``A x = rhs`` via right-preconditioned GMRES."""
        nt = self.n_threads if n_threads is None else int(n_threads)
        self.reset_timers()
        info, gms, hist, xsol, b, bnorm, _ = run_right_precond_gmres(
            self.surface.n_nodes, self.spec.is_complex,
            lambda v: self.apply(v, n_threads=nt), rhs,
            preconditioner=preconditioner, tol=tol, restart=restart, maxiter=maxiter,
        )
        nms, fms = self.total_near_apply_ms, self.total_far_apply_ms
        nmv, nke = self.n_applies, self.total_runtime_near_kernel_evals
        papp = preconditioner.total_apply_ms if preconditioner is not None else 0.0
        pset = preconditioner.setup_ms if preconditioner is not None else 0.0
        frel = float(np.linalg.norm(b - self.apply(xsol, n_threads=nt)) / bnorm)
        return FastBBQGMRESResult(
            info == 0 and frel <= max(10.0 * tol, 1e-12), len(hist), frel,
            float(self.setup_ms), float(pset), float(gms),
            float(self.setup_ms + pset + gms), float(nms), float(fms),
            float(papp), int(nmv), int(nke), tuple(hist), xsol,
        )


class TwoLevelSpectralPreconditioner(_TwoLevelCoarsePreconditionerBase):
    """Two-level spectral preconditioner for :class:`HybridPrecomputeBBQ`."""

    def __init__(
        self, op: HybridPrecomputeBBQ, *, q_coarse: int = 4,
        use_self_smoother: bool = True, n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        t0 = time.perf_counter()
        self.spec = op.spec
        ac, r2d, p2d, dt, aval, _ = self._init_coarse_far(
            op.surface, family=op.spec.family, param=float(op.spec.param),
            alpha=op.spec.alpha, beta=op.spec.beta_dl, gamma=op.spec.gamma_sl,
            far_neighbors=tuple(op._octree.far_panels), q_coarse=q_coarse,
            use_self_smoother=use_self_smoother, is_complex=op.spec.is_complex,
            n_threads=n_threads, use_compiled=use_compiled,
        )
        n_b, n_c, is_c = self.n_b, self.n_c, self.is_complex
        for i in range(self.n_panels):
            i0, i1 = i * n_c, (i + 1) * n_c
            for k in range(int(op._d_ptr[i]), int(op._d_ptr[i + 1])):
                j = int(op._d_src[k])
                blk = (op._d_re[k] + 1j * op._d_im[k]) if is_c else op._d_re[k]
                ac[i0:i1, j * n_c : (j + 1) * n_c] += (r2d @ blk.T) @ p2d
            for k in range(int(op._uv_ptr[i]), int(op._uv_ptr[i + 1])):
                j, uf, vf = _unpack_uv(op, k, n_b, is_c)
                ac[i0:i1, j * n_c : (j + 1) * n_c] += (r2d @ uf) @ (vf @ p2d)
            bs, be = int(op._bp_ptr[i]), int(op._bp_ptr[i + 1])
            if bs < be:
                mm, e0 = int(op._ball_max_modes[i]), int(op._ball_e_off[i])
                rei = r2d @ op._ball_e[e0 : e0 + n_b * mm].reshape(n_b, mm)
                for k in range(bs, be):
                    j, nm, to = (
                        int(op._bp_src[k]), int(op._bp_nmodes[k]),
                        int(op._bp_t_off[k]),
                    )
                    tm = _rc_slice(op._bp_tr, op._bp_ti, to, to + nm * n_b, is_c)
                    ac[i0:i1, j * n_c : (j + 1) * n_c] += (
                        rei[:, :nm] @ (tm.reshape(nm, n_b) @ p2d)
                    )
        self._finalize_coarse_and_smoother(ac, op._self_blocks, dt, aval)
        self.setup_ms = (time.perf_counter() - t0) * 1e3


def estimate_breakeven_evals(
    surface: IntrinsicPatchSurface, spec: FastBBQOperatorSpec, *,
    tol: float = 1e-9, compression: HybridCompressionMode = "adaptive_svd",
) -> int:
    """Estimate breakeven ``N_apply`` for ``HybridPrecomputeBBQ``."""
    base = (4 if spec.family == "laplace" else 3) - (
        1 if compression == "ball_p2l_l2p" else 0
    ) + (1 if surface.quad_order <= 6 else 0)
    return int(max(2, base))


class FastBBQEvaluator:
    """Unified front-end for high-performance BBQ (Ball + RKE) evaluation."""

    def __init__(
        self, surface: IntrinsicPatchSurface, spec: FastBBQOperatorSpec, *,
        mode: FastBBQMode = "auto", expected_evals: int = 1, tol: float = 1e-9,
        compression: HybridCompressionMode = "adaptive_svd",
        dense_breakeven: float = 0.85, ball_order: int | None = None,
        far_mode: FarFieldMode = "fmm", max_memory_bytes: int | None = None,
        n_threads: int = 0, use_compiled: bool = True,
    ) -> None:
        if mode not in (
            "ball_local", "target_specific", "hybrid_precompute", "auto"
        ):
            raise ValueError(f"Unsupported mode: {mode!r}")
        if int(expected_evals) < 1:
            raise ValueError("expected_evals must be >= 1")
        if max_memory_bytes is not None and int(max_memory_bytes) < 0:
            raise ValueError("max_memory_bytes must be >= 0 or None")
        self.surface, self.spec = surface, spec
        self.requested_mode: FastBBQMode = mode
        self.expected_evals, self.memory_fallback = int(expected_evals), False
        self.memory_budget_bytes = (
            default_bbq_memory_budget_bytes()
            if max_memory_bytes is None else int(max_memory_bytes)
        )
        self.breakeven_evals = estimate_breakeven_evals(
            surface, spec, tol=tol, compression=compression
        )
        resolved: Literal["ball_local", "target_specific", "hybrid_precompute"]
        if mode == "auto":
            est_b = _estimate_hybrid_near_bytes(
                surface, spec, compression=compression
            )
            if self.expected_evals < self.breakeven_evals:
                resolved = "ball_local"
            elif self.memory_budget_bytes > 0 and est_b > self.memory_budget_bytes:
                resolved, self.memory_fallback = "ball_local", True
            else:
                resolved = "hybrid_precompute"
        else:
            resolved = mode
        self.resolved_mode = resolved
        if far_mode not in ("fmm", "direct"):
            raise ValueError(f"Unsupported far_mode: {far_mode!r}")
        if far_mode == "direct" and resolved != "hybrid_precompute":
            raise ValueError("far_mode='direct' requires mode='hybrid_precompute'")
        kw: dict[str, Any] = {
            "tol": tol, "ball_order": ball_order,
            "n_threads": n_threads, "use_compiled": use_compiled,
        }
        self.backend: BallLocalExpansionBBQ | TargetSpecificBBQ | HybridPrecomputeBBQ
        if resolved == "ball_local":
            self.backend = BallLocalExpansionBBQ(surface, spec, **kw)
        elif resolved == "target_specific":
            self.backend = TargetSpecificBBQ(surface, spec, **kw)
        else:
            self.backend = HybridPrecomputeBBQ(
                surface, spec, compression=compression,
                dense_breakeven=dense_breakeven, far_mode=far_mode,
                max_memory_bytes=self.memory_budget_bytes, **kw,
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
            if isinstance(self.backend, HybridPrecomputeBBQ) else ()
        )

    def apply(
        self, density: np.ndarray, *, n_threads: int | None = None
    ) -> np.ndarray:
        """Evaluate ``alpha*I + beta*D + gamma*S`` on ``density``."""
        return self.backend.apply(density, n_threads=n_threads)


class CompiledPolarDuffyReference:
    """Honest compiled uncompressed Polar-Duffy reference evaluator."""

    def __init__(
        self, surface: IntrinsicPatchSurface, spec: FastBBQOperatorSpec, *,
        tol: float = 1e-9, precompute: bool = True,
        n_threads: int = 0, use_compiled: bool = True,
    ) -> None:
        self.surface, self.spec, self.tol = surface, spec, float(tol)
        self.precompute, self.n_threads, self.use_compiled = (
            bool(precompute), int(n_threads), bool(use_compiled)
        )
        self._impl: HybridPrecomputeBBQ | BallLocalExpansionBBQ = (
            HybridPrecomputeBBQ(
                surface, spec, tol=tol, compression="dense",
                n_threads=n_threads, use_compiled=use_compiled,
            ) if self.precompute else BallLocalExpansionBBQ(
                surface, spec, tol=tol, p2l_ratio_cutoff=0.0,
                n_threads=n_threads, use_compiled=use_compiled,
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
