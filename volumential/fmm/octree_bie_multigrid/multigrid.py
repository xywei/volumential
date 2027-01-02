# SPDX-License-Identifier: MIT
"""Core OctreeBIEMultigrid preconditioner class, cycles, and smoothers."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from scipy import linalg as sla, sparse as sps

from volumential.fmm._bie_common.dispatch import as_f64, as_i32, as_i64
from volumential.fmm._omg_bie_kernels import (
    load_omg_bie_aot_helpers as _get_mg_compiled_lib,
    native_c_omg_bie_kernel as _get_mg_loopty_kernel,
    rows_view as _mg_rows_view,
    set_omg_omp_threads as _set_mg_omp_threads,
)
from volumential.fmm.octree_bie_multigrid._assembly_smoothers import (
    assemble_from_leaf_near_blocks,
)
from volumential.fmm.octree_bie_multigrid._factories import (
    build_from_compressed_bbq,
    build_from_element_operator,
    build_from_matrix,
    build_from_vector_element_operator,
)
from volumential.fmm.octree_bie_multigrid.kernels import (
    _vec_far_constants,
    eval_multigrid_vec_dl_tensor,
    eval_multigrid_vec_sl_kernel,
)
from volumential.fmm.octree_bie_multigrid.solvers import (
    _apply_csr_sym_gs,
    _recursive_cycle,
    _repeat_coarse_cycle,
    _run_bsr_matvec_k_c,
)
from volumential.fmm.octree_bie_multigrid.types import (
    MultigridKernelSpec,
    OctreeMultigridConfig,
    OctreeMultigridStats,
    OperatorOrder,
    OrthonormalBoxLevel,
    TrilinearHatLevel,
    _mg_arr_f64,
    _mg_arr_i32,
    _mg_arr_i64,
    auto_multigrid_config,
)
from volumential.tree.occupied import OccupiedBoxTree


class OctreeBIEMultigrid:
    """Mesh-generic, PDE-generic, RCIP-compatible 2D/3D octree BIE preconditioner."""

    def __init__(self, state: dict[str, Any]) -> None:
        self.nodes: np.ndarray = state["nodes"]
        self.normals: np.ndarray | None = state["normals"]
        self.weights: np.ndarray = state["weights"]
        self.spec: MultigridKernelSpec = state["spec"]
        self.config: OctreeMultigridConfig = state["config"]
        self.tree: OccupiedBoxTree = state["tree"]
        self.stats: OctreeMultigridStats = state["stats"]
        self.alpha = complex(state["alpha"])
        self.beta = complex(state["beta"])
        self.gamma = complex(state["gamma"])
        self.n_components = int(state.get("n_components", 1))
        self.n_fine_dofs = int(self.nodes.shape[0]) * self.n_components
        self.is_complex = bool(state["is_complex"])
        self.dtype = np.dtype(np.complex128 if self.is_complex else np.float64)
        self.levels: tuple[OrthonormalBoxLevel, ...] = tuple(state["levels"])
        self.hat_levels: tuple[TrilinearHatLevel, ...] = tuple(
            state.get("hat_levels", ())
        )
        self.n_pruned_coarse_modes = int(state.get("n_pruned_coarse_modes", 0))
        self.bottom_rank_deficiency = int(state.get("bottom_rank_deficiency", 0))
        self._leaf_q_list: list[np.ndarray] = state["leaf_q_list"]
        self._leaf_d0_inv: list[np.ndarray] = state["leaf_d0_inv"]
        self._leaf_d0_blocks: list[np.ndarray] | None = state.get("leaf_d0_blocks")
        self._leaf_diag_scalar_inv: np.ndarray | None = state.get(
            "leaf_diag_scalar_inv"
        )
        self._leaf_gs_lower: tuple[tuple[tuple[int, np.ndarray], ...], ...] = (
            state.get("leaf_gs_lower", ())
        )
        self._leaf_gs_upper: tuple[tuple[tuple[int, np.ndarray], ...], ...] = (
            state.get("leaf_gs_upper", ())
        )
        self._leaf_schwarz_mode: Literal["as", "ras"] = state.get(
            "leaf_schwarz_mode", "ras"
        )
        self._leaf_schwarz_patches: tuple[np.ndarray, ...] = state.get(
            "leaf_schwarz_patches", ()
        )
        self._leaf_schwarz_inv_blocks: tuple[np.ndarray, ...] = state.get(
            "leaf_schwarz_inv_blocks", ()
        )
        self._leaf_schwarz_ov_scale: np.ndarray | None = state.get(
            "leaf_schwarz_ov_scale"
        )
        self._leaf_coupled_mask: np.ndarray | None = state.get("leaf_coupled_mask")
        self._hat_p_fine_0: sps.csr_matrix | None = state.get("hat_p_fine_0")
        self._hat_r_0_fine: sps.csr_matrix | None = state.get("hat_r_0_fine")
        self._hat_bottom_pinv: np.ndarray | None = state.get("hat_bottom_pinv")
        hf_csr: sps.csr_matrix | None = state.get("hat_fine_near_csr")
        self._hat_fine_near_csr = hf_csr
        self._hat_fine_near_indptr: np.ndarray | None = None
        self._hat_fine_near_indices: np.ndarray | None = None
        self._hat_fine_near_data: np.ndarray | None = None
        self._hat_fine_diag_vals: np.ndarray | None = None
        self._hat_fine_diag_inv: np.ndarray | None = None
        if hf_csr is not None:
            cf = hf_csr.tocsr()
            cf.sort_indices()
            self._hat_fine_near_csr = cf
            self._hat_fine_near_indptr = as_i32(cf.indptr)
            self._hat_fine_near_indices = as_i32(cf.indices)
            self._hat_fine_near_data = np.ascontiguousarray(cf.data, self.dtype)
            dg = np.asarray(cf.diagonal(), dtype=self.dtype)
            td = 1e-14 * max(float(np.max(np.abs(dg))) if dg.size else 1.0, 1.0)
            self._hat_fine_diag_vals = dg
            self._hat_fine_diag_inv = np.where(
                np.abs(dg) > td, 1.0 / np.where(np.abs(dg) > td, dg, 1.0), 0.0,
            )
        self._energy_orthonormal = bool(state.get("energy_orthonormal", False))
        self._energy_leaf_coupled = bool(state.get("energy_leaf_coupled", False))
        self._energy_parent_detail: tuple[
            tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...], ...
        ] = state.get("energy_parent_detail", ())
        self._energy_cross_detail: tuple[
            tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...], ...
        ] = state.get("energy_cross_detail", ())
        self._detail_project_coarse_sym = bool(
            state.get("detail_project_coarse_sym", False)
        )
        self._rank1_stab_alpha = float(state.get("rank1_stab_alpha", 0.0))
        self._use_skel_far = bool(state.get("use_skel_far", False))
        self._bottom_lu: tuple[np.ndarray, np.ndarray] = state["bottom_lu"]
        self._bottom_pinv: np.ndarray | None = state.get("bottom_pinv")
        self._bottom_box_idx, self._bottom_mode_idx = state["bottom_active_map"]
        self._fine_matvec: Callable[[np.ndarray], np.ndarray] | None = state.get(
            "fine_matvec"
        )
        tr = self.tree
        if self.n_components == 1:
            self._dof_perm, self._dof_inv_perm = tr.perm, tr.inv_perm
            self._dof_leaf_starts, self._dof_leaf_ends = tr.leaf_starts, tr.leaf_ends
        else:
            cr = np.arange(self.n_components, dtype=np.int64)[None, :]
            self._dof_perm = as_i64(
                (self.n_components * tr.perm[:, None] + cr).ravel()
            )
            self._dof_inv_perm = as_i64(
                (self.n_components * tr.inv_perm[:, None] + cr).ravel()
            )
            self._dof_leaf_starts = as_i64(self.n_components * tr.leaf_starts)
            self._dof_leaf_ends = as_i64(self.n_components * tr.leaf_ends)
        if self.config.use_weight_scaling:
            swn = np.sqrt(np.maximum(np.asarray(self.weights, np.float64), 1e-30))
            self._sqrt_w = (
                swn if self.n_components == 1 else np.repeat(swn, self.n_components)
            )
            self._inv_sqrt_w = 1.0 / self._sqrt_w
        else:
            self._sqrt_w = np.ones(self.n_fine_dofs, np.float64)
            self._inv_sqrt_w = np.ones(self.n_fine_dofs, np.float64)
        self._sqrt_w_perm = self._sqrt_w[self._dof_perm]
        self._leaf_sym_omega = float(self.config.omega)
        self._coarse_sym_omegas = [float(self.config.omega) for _ in self.levels]
        hf, seen = [False] * len(self.levels), False
        for k in range(len(self.levels) - 1, -1, -1):
            hf[k] = seen
            seen = seen or int(self.levels[k].list2_tgt.size) > 0
        self._has_far_list2 = tuple(hf)
        self._c_lib: Any | None = (
            _get_mg_compiled_lib() if self.config.use_compiled_c else None
        )
        self._leaf_d0_inv_offsets: np.ndarray | None = None
        self._leaf_d0_inv_flat: np.ndarray | None = None
        self._leaf_ras_coupled_i32: np.ndarray | None = None
        self._leaf_ras_idx_offsets: np.ndarray | None = None
        self._leaf_ras_idx_flat: np.ndarray | None = None
        self._leaf_ras_inv_offsets: np.ndarray | None = None
        self._leaf_ras_inv_flat: np.ndarray | None = None
        self._level_bsr_c: list[tuple[
            Any, Any, np.ndarray, Any | None, Any | None, np.ndarray | None
        ]] = []
        self._level_skel_c: list[tuple[
            tuple[np.ndarray, ...] | None, Any, Any, Any
        ]] = []
        self._hat_loopty: list[tuple[np.ndarray, np.ndarray, Any]] = []
        self._vec_mf_l2_rows: dict[int, Any] = {}
        if self._c_lib is not None:
            self._pack_compiled_buffers(self.dtype)
        self.total_apply_ms, self.n_applies = 0.0, 0

    def _pack_compiled_buffers(self, dt_c: np.dtype[Any]) -> None:
        if self._leaf_d0_inv:
            nl = len(self._leaf_d0_inv)
            lns = self._dof_leaf_ends - self._dof_leaf_starts
            d0o = np.zeros(nl, np.int64)
            if nl > 1:
                np.cumsum(lns[:-1] ** 2, out=d0o[1:])
            d0f = np.empty(max(1, int(np.sum(lns ** 2))), dtype=dt_c)
            d0v: list[np.ndarray] = []
            for b, inv_b in enumerate(self._leaf_d0_inv):
                nb = int(lns[b])
                if nb > 0 and inv_b.shape == (nb, nb):
                    vb = d0f[int(d0o[b]) : int(d0o[b]) + nb * nb].reshape(nb, nb)
                    vb[...] = np.ascontiguousarray(inv_b, dtype=dt_c)
                    d0v.append(vb)
                else:
                    d0v.append(inv_b)
            self._leaf_d0_inv = d0v
            self._leaf_d0_inv_offsets, self._leaf_d0_inv_flat = d0o, d0f
            if (self.config.smoother == "list1_strong_coupling"
                    and self._leaf_schwarz_mode == "ras"
                    and self._leaf_coupled_mask is not None
                    and len(self._leaf_schwarz_patches) == nl):
                coup = as_i32(self._leaf_coupled_mask)
                pl = np.array(
                    [int(self._leaf_schwarz_patches[b].size) if coup[b] else 0
                     for b in range(nl)], np.int64,
                )
                pio = np.zeros(nl + 1, np.int64)
                np.cumsum(pl, out=pio[1:])
                pisz, pvo = lns * pl, np.zeros(nl, np.int64)
                if nl > 1:
                    np.cumsum(pisz[:-1], out=pvo[1:])
                pif = np.empty(max(1, int(pio[-1])), np.int64)
                pvf = np.empty(max(1, int(np.sum(pisz))), dtype=dt_c)
                rv: list[np.ndarray] = []
                for b in range(nl):
                    if coup[b]:
                        pif[int(pio[b]) : int(pio[b + 1])] = (
                            self._leaf_schwarz_patches[b]
                        )
                        vi = pvf[int(pvo[b]) : int(pvo[b]) + int(pisz[b])].reshape(
                            int(lns[b]), int(pl[b]),
                        )
                        vi[...] = np.ascontiguousarray(
                            self._leaf_schwarz_inv_blocks[b], dtype=dt_c,
                        )
                        rv.append(vi)
                    else:
                        rv.append(self._leaf_schwarz_inv_blocks[b])
                self._leaf_schwarz_inv_blocks = tuple(rv)
                self._leaf_ras_coupled_i32 = coup
                self._leaf_ras_idx_offsets, self._leaf_ras_idx_flat = pio, pif
                self._leaf_ras_inv_offsets, self._leaf_ras_inv_flat = pvo, pvf

        def _pbsr(
            bsr: sps.bsr_matrix | None, *, req: bool = False,
        ) -> tuple[Any, Any, np.ndarray] | None:
            if bsr is None or (req and bsr.nnz <= 0):
                return None
            ip, ix = as_i32(bsr.indptr), as_i32(bsr.indices)
            return (
                _mg_rows_view(ix, offsets=ip),
                _mg_rows_view(np.arange(ix.size, dtype=np.int32), offsets=ip),
                np.ascontiguousarray(bsr.data, dtype=dt_c),
            )

        for li, lv in enumerate(self.levels):
            l1p = _pbsr(lv.list1_bsr)
            assert l1p is not None
            l2p = _pbsr(lv.list2_bsr, req=True)
            self._level_bsr_c.append(
                (l1p[0], l1p[1], l1p[2], None, None, None)
                if l2p is None
                else (l1p[0], l1p[1], l1p[2], l2p[0], l2p[1], l2p[2])
            )
            cm = (
                tuple(np.ascontiguousarray(lv.curl_m[:, a, :, :], dt_c)
                      for a in range(self.spec.dim))
                if lv.curl_m is not None else None
            )
            self._level_skel_c.append((
                cm, _pbsr(lv.skel_restrict_bsr), _pbsr(lv.skel_prolong_bsr),
                _pbsr(lv.list2_skel_sl_bsr, req=True),
            ))
            if lv.matrix_free_vec_l2 and lv.list2_tgt.size > 0:
                o = np.lexsort((lv.list2_src, lv.list2_tgt))
                ip = np.zeros(lv.n_boxes + 1, np.int32)
                np.cumsum(
                    np.bincount(lv.list2_tgt[o], minlength=lv.n_boxes), out=ip[1:],
                )
                self._vec_mf_l2_rows[li] = _mg_rows_view(
                    as_i32(lv.list2_src[o]), offsets=ip,
                )
        for hl in self.hat_levels:
            bv = np.asarray(hl.box_vert_ids, np.int64)
            fb = bv.ravel()
            vp = np.nonzero(fb >= 0)[0]
            vi = fb[vp]
            ov = np.argsort(vi, kind="mergesort")
            vip = np.zeros(hl.n_verts + 1, np.int32)
            np.cumsum(np.bincount(vi[ov], minlength=hl.n_verts), out=vip[1:])
            self._hat_loopty.append((
                as_i32(np.where(bv >= 0, bv, 0)),
                np.ascontiguousarray((bv >= 0).astype(dt_c)),
                _mg_rows_view(as_i32(vp[ov]), offsets=vip),
            ))

    def reset_timers(self) -> None:
        """Reset accumulated preconditioner apply time and call counter."""
        self.total_apply_ms, self.n_applies = 0.0, 0

    def _restrict_fine_to_level0(self, v_tp: np.ndarray) -> np.ndarray:
        l0 = self.levels[0]
        out = np.zeros((l0.n_boxes, l0.r_pad), dtype=v_tp.dtype)
        for b, qb in enumerate(self._leaf_q_list):
            if qb.shape[1] > 0:
                out[b, : qb.shape[1]] = qb.T @ v_tp[
                    self._dof_leaf_starts[b] : self._dof_leaf_ends[b]
                ]
        return out

    def _prolongate_level0_to_fine(self, u0: np.ndarray) -> np.ndarray:
        out = np.zeros(self.n_fine_dofs, dtype=u0.dtype)
        for b, qb in enumerate(self._leaf_q_list):
            if qb.shape[1] > 0:
                out[self._dof_leaf_starts[b] : self._dof_leaf_ends[b]] = (
                    qb @ u0[b, : qb.shape[1]]
                )
        return out

    def _restrict_coarse(self, lev: int, uc: np.ndarray) -> np.ndarray:
        pl = self.levels[lev + 1]
        assert pl.restrict_bsr is not None
        return (pl.restrict_bsr @ uc.ravel()).reshape(pl.n_boxes, pl.r_pad)

    def _prolongate_coarse(self, lev: int, up: np.ndarray) -> np.ndarray:
        pl, cl = self.levels[lev + 1], self.levels[lev]
        assert pl.prolong_bsr is not None
        return (pl.prolong_bsr @ up.ravel()).reshape(cl.n_boxes, cl.r_pad)

    def _apply_box_l1_l12_c(
        self, lev: int, u_box_c: np.ndarray, y_box_c: np.ndarray,
    ) -> None:
        l1c, l1b, l1d, l2c, l2b, l2d = self._level_bsr_c[lev]
        nt = int(self.config.n_threads)
        _set_mg_omp_threads(nt)
        par, dts = nt != 1 and int(u_box_c.shape[0]) >= 32, u_box_c.dtype.str
        if l2c is not None and l2b is not None and l2d is not None:
            _get_mg_loopty_kernel("box_l12", dts, parallel=par)(
                l1_col=l1c, l1_blk=l1b, l1_data=l1d, l2_col=l2c, l2_blk=l2b,
                l2_data=l2d, u_box=u_box_c, y_box=y_box_c,
            )
        else:
            _get_mg_loopty_kernel("box_l1", dts, parallel=par)(
                l1_col=l1c, l1_blk=l1b, l1_data=l1d, u_box=u_box_c, y_box=y_box_c,
            )

    def _apply_skel_far_curl_c(
        self, lev: int, u_box_c: np.ndarray, y_box_c: np.ndarray,
    ) -> None:
        nl, lb, d, nt = (
            len(self.levels), self.levels[lev], self.spec.dim,
            int(self.config.n_threads),
        )
        _set_mg_omp_threads(nt)
        cm_c = self._level_skel_c[lev][0]
        assert cm_c is not None
        km = _get_mg_loopty_kernel(
            "modal_to_skel", "<f8", parallel=(nt != 1 and lb.n_boxes >= 64),
        )
        qc = np.empty((d, lb.n_boxes, lb.s_pad), dtype=np.float64)
        for a in range(d):
            km(m_arr=cm_c[a], u_box=u_box_c, q_skel=qc[a])
        up_q = [qc]
        for k in range(lev, nl - 1):
            lp, sr = self.levels[k + 1], self._level_skel_c[k + 1][1]
            assert sr is not None
            qn = np.empty((d, lp.n_boxes, lp.s_pad), dtype=np.float64)
            _run_bsr_matvec_k_c(
                sr, qc, qn, parallel=(nt != 1 and lp.n_boxes >= 32), add_to_y=False,
            )
            qc = qn
            up_q.append(qc)
        top, sl_top = self.levels[nl - 1], self._level_skel_c[nl - 1][3]
        lf = np.zeros((d, top.n_boxes, top.s_pad), dtype=np.float64)
        if sl_top is not None:
            _run_bsr_matvec_k_c(
                sl_top, up_q[-1], lf, parallel=(nt != 1 and top.n_boxes >= 32),
                add_to_y=False,
            )
        for k in range(nl - 2, lev, -1):
            lk, sp = self.levels[k], self._level_skel_c[k + 1][2]
            assert sp is not None
            ln = np.empty((d, lk.n_boxes, lk.s_pad), dtype=np.float64)
            pk = nt != 1 and lk.n_boxes >= 32
            _run_bsr_matvec_k_c(sp, lf, ln, parallel=pk, add_to_y=False)
            if self._level_skel_c[k][3] is not None:
                _run_bsr_matvec_k_c(
                    self._level_skel_c[k][3], up_q[k - lev], ln, parallel=pk,
                    add_to_y=True,
                )
            lf = ln
        sp0 = self._level_skel_c[lev + 1][2]
        assert sp0 is not None
        loc_b = np.empty((d, lb.n_boxes, lb.s_pad), dtype=np.float64)
        _run_bsr_matvec_k_c(
            sp0, lf, loc_b, parallel=(nt != 1 and lb.n_boxes >= 32), add_to_y=False,
        )
        ks = _get_mg_loopty_kernel(
            "skel_to_modal_add", "<f8", parallel=(nt != 1 and lb.n_boxes >= 64),
        )
        for a in range(d):
            ks(m_arr=cm_c[a], loc_skel=loc_b[a], scale=1.0, y_box=y_box_c)

    def _apply_rank1_far_add(
        self, lev: int, u_lev: np.ndarray, y_box: np.ndarray,
    ) -> np.ndarray:
        lb = self.levels[lev]
        if lb.rank1_v is None or abs(self._rank1_stab_alpha) == 0.0:
            return y_box
        nl, dt = len(self.levels), u_lev.dtype
        sc = np.einsum("bkr,br->bk", lb.rank1_v, u_lev)
        up_s = [sc]
        for k in range(lev, nl - 1):
            pof = self.tree.levels[k].parent_of
            assert pof is not None
            sn = np.zeros((self.levels[k + 1].n_boxes, sc.shape[1]), dtype=dt)
            np.add.at(sn, pof, sc)
            sc = sn
            up_s.append(sc)
        top = self.levels[nl - 1]
        lr1 = np.asarray(
            self._rank1_stab_alpha * (top.list2_adj_csr @ up_s[-1])
            if top.list2_adj_csr is not None else np.zeros_like(up_s[-1]),
            dtype=dt,
        )
        for k in range(nl - 2, lev, -1):
            pof, lk = self.tree.levels[k].parent_of, self.levels[k]
            assert pof is not None
            lr1 = lr1[pof] + (
                np.asarray(
                    self._rank1_stab_alpha * (lk.list2_adj_csr @ up_s[k - lev]),
                    dtype=dt,
                )
                if lk.list2_adj_csr is not None else 0
            )
        pof0 = self.tree.levels[lev].parent_of
        assert pof0 is not None
        y_box += np.einsum("bkr,bk->br", lb.rank1_v, lr1[pof0])
        return y_box

    def _apply_vec_list2_matrix_free(
        self, lv: OrthonormalBoxLevel, u_lev: np.ndarray,
    ) -> np.ndarray:
        if np.iscomplexobj(u_lev):
            return (
                self._apply_vec_list2_matrix_free(lv, np.real(u_lev))
                + 1j * self._apply_vec_list2_matrix_free(lv, np.imag(u_lev))
            )
        nb, rp, sp, d = lv.n_boxes, lv.r_pad, lv.s_pad, self.spec.dim
        out = np.zeros((nb, rp), dtype=np.float64)
        np_ = int(lv.list2_tgt.size)
        if np_ == 0:
            return out
        gv, bv = float(self.gamma.real), float(self.beta.real)
        usl, udl = abs(gv) > 0.0, abs(bv) > 0.0
        uvm = lv.vec_mono_m is not None and lv.vec_mono_src_m is not None
        uf = np.asarray(u_lev, dtype=np.float64)
        q_sl: np.ndarray | None = None
        if usl:
            if uvm:
                assert lv.vec_mono_src_m is not None
                q_sl = np.einsum(
                    "bcrs,br->bcs", lv.vec_mono_src_m, uf, optimize=True,
                )
            else:
                assert lv.monopole_src_m is not None
                rsc = int(lv.monopole_src_m.shape[1])
                q_sl = np.einsum(
                    "brs,brc->bcs", lv.monopole_src_m,
                    uf[:, : d * rsc].reshape(nb, rsc, d), optimize=True,
                )
        q_dl: np.ndarray | None = None
        if udl:
            rsc = int(lv.dipole_m.shape[2])
            q_dl = np.einsum(
                "bars,brc->bcas", lv.dipole_m,
                uf[:, : d * rsc].reshape(nb, rsc, d), optimize=True,
            )
        loc = np.zeros((nb, d, sp), dtype=np.float64)
        l2r = self._vec_mf_l2_rows.get(lv.level)
        if l2r is not None and self.config.use_compiled_c:
            nt = int(self.config.n_threads)
            _set_mg_omp_threads(nt)
            par, sc_c = nt != 1 and nb >= 16, as_f64(lv.skel_coords)
            c_sl, kap, c_d3, c_om2 = _vec_far_constants(self.spec, bv, gv)
            if usl and q_sl is not None:
                _get_mg_loopty_kernel("vec_list2_sl", "<f8", parallel=par, dim=d)(
                    l2_src=l2r, skel_coords=sc_c, q_sl=as_f64(q_sl),
                    c_sl=float(c_sl), kap=float(kap), loc_skel=loc,
                )
            if udl and q_dl is not None:
                _get_mg_loopty_kernel("vec_list2_dl", "<f8", parallel=par, dim=d)(
                    l2_src=l2r, skel_coords=sc_c, q_dl=as_f64(q_dl),
                    c_d3=float(c_d3), c_om2=float(c_om2), loc_skel=loc,
                )
        else:
            for c0 in range(0, np_, 256):
                c1 = min(np_, c0 + 256)
                ti, si = lv.list2_tgt[c0:c1], lv.list2_src[c0:c1]
                xt, ys = lv.skel_coords[ti], lv.skel_coords[si]
                lc = np.zeros((c1 - c0, d, sp), dtype=np.float64)
                if usl and q_sl is not None:
                    lc += gv * np.einsum(
                        "ptqij,pjq->pit",
                        eval_multigrid_vec_sl_kernel(xt, ys, self.spec), q_sl[si],
                        optimize=True,
                    )
                if udl and q_dl is not None:
                    lc += bv * np.einsum(
                        "ptqija,pjaq->pit",
                        eval_multigrid_vec_dl_tensor(xt, ys, self.spec), q_dl[si],
                        optimize=True,
                    )
                np.add.at(loc, ti, lc)
        if uvm and usl and not udl:
            assert lv.vec_mono_m is not None
            out = np.einsum("bcrs,bcs->br", lv.vec_mono_m, loc, optimize=True)
        else:
            rsc = int(lv.monopole_m.shape[1])
            out[:, : d * rsc] = np.einsum(
                "brs,bcs->brc", lv.monopole_m, loc, optimize=True,
            ).reshape(nb, d * rsc)
        if (lv.rank1_v is not None and lv.list2_adj_csr is not None
                and abs(self._rank1_stab_alpha) > 0.0):
            qr1 = np.einsum("bkr,br->bk", lv.rank1_v, uf, optimize=True)
            out += self._rank1_stab_alpha * np.einsum(
                "bkr,bk->br", lv.rank1_v, lv.list2_adj_csr @ qr1, optimize=True,
            )
        return out

    def apply_level_operator(self, lev: int, u_lev: np.ndarray) -> np.ndarray:
        """Apply the exact hierarchical :math:`O(N)` level operator."""
        nl, lb = len(self.levels), self.levels[lev]
        dt_u = np.dtype(
            np.complex128
            if (self.is_complex or np.iscomplexobj(u_lev)) else np.float64
        )
        can_c = (
            self._c_lib is not None and lev < len(self._level_bsr_c)
            and lb.list1_bsr.nnz > 0 and dt_u == self.dtype
        )
        if self._use_skel_far:
            if lb.exact_dense_op is not None:
                oe = np.zeros_like(u_lev)
                act = np.concatenate([
                    u_lev[b, : int(lb.ranks[b])] for b in range(lb.n_boxes)
                ])
                ya = lb.exact_dense_op @ act
                for b in range(lb.n_boxes):
                    rb = int(lb.ranks[b])
                    if rb > 0:
                        s0 = int(lb.dof_starts[b])
                        oe[b, :rb] = ya[s0 : s0 + rb]
                return oe
            if can_c:
                out = np.empty((lb.n_boxes, lb.r_pad), dtype=dt_u)
                self._apply_box_l1_l12_c(
                    lev, np.ascontiguousarray(u_lev, dtype=dt_u), out,
                )
                if lb.matrix_free_vec_l2:
                    out = out + self._apply_vec_list2_matrix_free(lb, u_lev)
            else:
                out = (lb.list1_bsr @ u_lev.ravel()).reshape(lb.n_boxes, lb.r_pad)
                out = out + (
                    self._apply_vec_list2_matrix_free(lb, u_lev)
                    if lb.matrix_free_vec_l2
                    else (lb.list2_bsr @ u_lev.ravel()).reshape(lb.n_boxes, lb.r_pad)
                )
            if lev == nl - 1 or not self._has_far_list2[lev]:
                return out
            d = self.spec.dim

            def _up(q0: np.ndarray) -> list[np.ndarray]:
                uq, qc = [q0], q0
                for k in range(lev, nl - 1):
                    sr = self.levels[k + 1].skel_restrict_bsr
                    assert sr is not None
                    qc = np.asarray(sr @ qc, dtype=dt_u)
                    uq.append(qc)
                return uq

            def _down(m2l: Callable[[int], np.ndarray]) -> np.ndarray:
                lf = m2l(nl - 1)
                for k in range(nl - 2, lev, -1):
                    sp = self.levels[k + 1].skel_prolong_bsr
                    assert sp is not None
                    lf = np.asarray(sp @ lf, dtype=dt_u) + m2l(k)
                sp0 = self.levels[lev + 1].skel_prolong_bsr
                assert sp0 is not None
                return np.asarray(sp0 @ lf, dtype=dt_u).reshape(lb.n_boxes, lb.s_pad)

            def _ch(
                q0: np.ndarray,
                fn: Callable[[OrthonormalBoxLevel, np.ndarray], np.ndarray],
            ) -> np.ndarray:
                uq = _up(q0)
                return _down(lambda k: fn(self.levels[k], uq[k - lev]))

            def _sl_m2l(lk: OrthonormalBoxLevel, qv: np.ndarray) -> np.ndarray:
                return (
                    np.asarray(lk.list2_skel_sl_bsr @ qv, dtype=dt_u)
                    if lk.list2_skel_sl_bsr is not None else np.zeros_like(qv)
                )

            if lb.curl_m is not None:
                if can_c and not self.is_complex and lev < len(self._level_skel_c):
                    self._apply_skel_far_curl_c(lev, as_f64(u_lev), out)
                else:
                    for a in range(d):
                        qa = np.einsum(
                            "brs,br->bs", lb.curl_m[:, a, :, :], u_lev,
                        ).ravel()
                        out = out + np.einsum(
                            "brs,bs->br", lb.curl_m[:, a, :, :], _ch(qa, _sl_m2l),
                        )
            nc = self.n_components
            if (nc > 1 and abs(self.gamma) > 0.0
                    and lb.vec_mono_m is not None and lb.vec_mono_src_m is not None):
                uqv = [
                    _up(np.einsum(
                        "brs,br->bs", lb.vec_mono_src_m[:, cj, :, :], u_lev,
                    ).ravel())
                    for cj in range(nc)
                ]
                for ci in range(nc):
                    def _vm2l(k: int, _ci: int = ci) -> np.ndarray:
                        lk, acc = self.levels[k], np.zeros_like(uqv[0][k - lev])
                        if lk.list2_skel_vec_sl_bsr is not None:
                            for cj in range(nc):
                                acc = acc + np.asarray(
                                    lk.list2_skel_vec_sl_bsr[_ci][cj]
                                    @ uqv[cj][k - lev], dtype=dt_u,
                                )
                        return acc

                    out = out + float(self.gamma.real) * np.einsum(
                        "brs,bs->br", lb.vec_mono_m[:, ci, :, :], _down(_vm2l),
                    )
            elif abs(self.gamma) > 0.0 and lb.monopole_src_m is not None:
                gv: Any = (
                    self.gamma if np.issubdtype(dt_u, np.complexfloating)
                    else float(self.gamma.real)
                )
                lm = _ch(
                    np.einsum("brs,br->bs", lb.monopole_src_m, u_lev).ravel(),
                    _sl_m2l,
                )
                out = out + gv * np.einsum("brs,bs->br", lb.monopole_m, lm)
            if abs(self.beta) > 0.0:
                bv: Any = (
                    self.beta if np.issubdtype(dt_u, np.complexfloating)
                    else float(self.beta.real)
                )
                ldl = np.zeros((lb.n_boxes, lb.s_pad), dtype=dt_u)
                for a in range(d):
                    ldl = ldl + _ch(
                        np.einsum(
                            "brs,br->bs", lb.dipole_m[:, a, :, :], u_lev,
                        ).ravel(),
                        lambda lk, qv, _a=a: (
                            np.asarray(lk.list2_skel_dl_bsr[_a] @ qv, dtype=dt_u)
                            if lk.list2_skel_dl_bsr is not None
                            else np.zeros_like(qv)
                        ),
                    )
                out = out + bv * np.einsum("brs,bs->br", lb.monopole_m, ldl)
            if lb.rank1_v is not None and abs(self._rank1_stab_alpha) > 0.0:
                out = self._apply_rank1_far_add(lev, u_lev, out)
            return out

        up, cur = [u_lev], u_lev
        for k in range(lev, nl - 1):
            cur = self._restrict_coarse(k, cur)
            up.append(cur)

        def _l2(k_lv: int, x_lv: np.ndarray) -> np.ndarray:
            lk = self.levels[k_lv]
            return (
                self._apply_vec_list2_matrix_free(lk, x_lv)
                if lk.matrix_free_vec_l2
                else (lk.list2_bsr @ x_lv.ravel()).reshape(lk.n_boxes, lk.r_pad)
            )

        if lev == nl - 1 and can_c:
            ot = np.empty((lb.n_boxes, lb.r_pad), dtype=dt_u)
            self._apply_box_l1_l12_c(
                lev, np.ascontiguousarray(u_lev, dtype=dt_u), ot,
            )
            return ot
        loc = _l2(nl - 1, up[-1])
        for k in range(nl - 2, lev, -1):
            loc = self._prolongate_coarse(k, loc) + _l2(k, up[k - lev])
        if lev < nl - 1:
            loc = self._prolongate_coarse(lev, loc)
        if can_c and not lb.matrix_free_vec_l2:
            l12 = np.empty((lb.n_boxes, lb.r_pad), dtype=dt_u)
            self._apply_box_l1_l12_c(
                lev, np.ascontiguousarray(u_lev, dtype=dt_u), l12,
            )
            return l12 + loc
        near = (lb.list1_bsr @ u_lev.ravel()).reshape(lb.n_boxes, lb.r_pad)
        return (near + loc) if lev == nl - 1 else (near + _l2(lev, u_lev) + loc)

    def apply_hat_level_operator(self, lev: int, u_vert: np.ndarray) -> np.ndarray:
        """Apply the exact :math:`O(N_\\ell)` conforming trilinear-hat operator."""
        hl, lv, ua = self.hat_levels[lev], self.levels[lev], np.asarray(u_vert)
        dt_u = np.dtype(
            np.complex128
            if (self.is_complex or np.iscomplexobj(ua)) else np.float64
        )
        can_far = (not self._has_far_list2[lev]) or (
            self._use_skel_far and lv.curl_m is not None and not self.is_complex
            and abs(self.gamma) == 0.0 and abs(self.beta) == 0.0
            and lev < len(self._level_skel_c)
        )
        if (self._c_lib is not None and dt_u == self.dtype
                and lv.exact_dense_op is None and lev < len(self._level_bsr_c)
                and lev < len(self._hat_loopty) and can_far
                and lv.list1_bsr.nnz > 0):
            sv, vm, v2b = self._hat_loopty[lev]
            uc = np.ascontiguousarray(ua, dtype=dt_u)
            ub = np.empty((hl.n_boxes, lv.r_pad), dtype=dt_u)
            yb = np.empty((hl.n_boxes, lv.r_pad), dtype=dt_u)
            yv = np.empty(hl.n_verts, dtype=dt_u)
            nt, dts = int(self.config.n_threads), dt_u.str
            _set_mg_omp_threads(nt)
            _get_mg_loopty_kernel(
                "hat_gather", dts, parallel=(nt != 1 and hl.n_boxes >= 64),
            )(safe_vid=sv, valid_mask=vm, u_vert=uc, u_box=ub)
            self._apply_box_l1_l12_c(lev, ub, yb)
            if self._has_far_list2[lev] and lev < len(self.levels) - 1:
                self._apply_skel_far_curl_c(lev, ub, yb)
                if lv.rank1_v is not None and abs(self._rank1_stab_alpha) > 0.0:
                    yb = self._apply_rank1_far_add(lev, ub, yb)
            _get_mg_loopty_kernel(
                "hat_scatter_add_csr", dts, parallel=(nt != 1 and hl.n_verts >= 256),
            )(v2b_idx=v2b, y_box_flat=yb.ravel(), y_vert=yv)
            return yv
        ub = np.asarray(hl.e_mat @ ua).reshape(hl.n_boxes, lv.r_pad)
        yb = self.apply_level_operator(lev, ub)
        return np.asarray(hl.e_mat_t @ yb.ravel(), dtype=yb.dtype)

    def _apply_leaf_bj(self, r_tp: np.ndarray, w: float) -> np.ndarray:
        if (self._c_lib is not None and r_tp.dtype == self.dtype
                and self._leaf_d0_inv_offsets is not None
                and self._leaf_d0_inv_flat is not None):
            rc = np.ascontiguousarray(r_tp, dtype=self.dtype)
            oc = np.empty_like(rc)
            self._c_lib.mg_apply_leaf_block_jacobi_f64(
                len(self._leaf_d0_inv), _mg_arr_i64(self._dof_leaf_starts),
                _mg_arr_i64(self._dof_leaf_ends),
                _mg_arr_i64(self._leaf_d0_inv_offsets), self._leaf_d0_inv_flat,
                float(w), rc, oc, int(self.config.n_threads),
            )
            return oc
        out = np.empty_like(r_tp)
        for b, inv_b in enumerate(self._leaf_d0_inv):
            s0, s1 = int(self._dof_leaf_starts[b]), int(self._dof_leaf_ends[b])
            out[s0:s1] = inv_b @ r_tp[s0:s1]
        return (w * out) if w != 1.0 else out

    def _solve_hat_bottom(self, f_bot: np.ndarray) -> np.ndarray:
        assert self._hat_bottom_pinv is not None
        return np.asarray(self._hat_bottom_pinv @ f_bot, dtype=f_bot.dtype)

    def _solve_bottom(self, f_bot: np.ndarray) -> np.ndarray:
        ra = f_bot[self._bottom_box_idx, self._bottom_mode_idx]
        if self._bottom_pinv is not None:
            sa = self._bottom_pinv @ ra
        elif np.iscomplexobj(ra) and not self.is_complex:
            sa = (
                sla.lu_solve(self._bottom_lu, np.real(ra), check_finite=False)
                + 1j * sla.lu_solve(self._bottom_lu, np.imag(ra), check_finite=False)
            )
        else:
            sa = sla.lu_solve(
                self._bottom_lu, ra.astype(self.dtype, copy=False),
                check_finite=False,
            )
        out = np.zeros_like(f_bot, dtype=sa.dtype)
        out[self._bottom_box_idx, self._bottom_mode_idx] = sa
        return out

    def _apply_hat_smoother(
        self, lev: int, r_vert: np.ndarray, *,
        direction: Literal["forward", "backward", "sym"] = "sym",
        omega: float | None = None,
    ) -> np.ndarray:
        hl = self.hat_levels[lev]
        w = self.config.omega if omega is None else float(omega)
        if self.config.smoother == "vertex_sheet_block":
            if not hl.vertex_sheet_groups:
                return w * (hl.diag_inv * r_vert)
            if (self._c_lib is not None and not np.iscomplexobj(r_vert)
                    and not self.is_complex and hl.vs_unsplit_idx_i32 is not None
                    and hl.unsplit_diag_inv is not None
                    and hl.vs_split_grp_offsets is not None
                    and hl.vs_split_grp_vids is not None
                    and hl.vs_split_inv_offsets is not None
                    and hl.vs_split_inv_data is not None):
                oc = np.empty(hl.n_verts, dtype=np.float64)
                self._c_lib.mg_apply_vertex_sheet_block_f64(
                    int(hl.n_verts), int(hl.vs_unsplit_idx_i32.size),
                    _mg_arr_i32(hl.vs_unsplit_idx_i32),
                    _mg_arr_f64(hl.unsplit_diag_inv), int(hl.n_split_verts),
                    _mg_arr_i32(hl.vs_split_grp_offsets),
                    _mg_arr_i32(hl.vs_split_grp_vids),
                    _mg_arr_i64(hl.vs_split_inv_offsets),
                    _mg_arr_f64(hl.vs_split_inv_data), float(w),
                    _mg_arr_f64(as_f64(r_vert)), _mg_arr_f64(oc),
                )
                return oc
            out = np.zeros_like(r_vert)
            if (hl.unsplit_vert_idx is not None and hl.unsplit_diag_inv is not None
                    and hl.unsplit_vert_idx.size > 0):
                out[hl.unsplit_vert_idx] = (
                    hl.unsplit_diag_inv * r_vert[hl.unsplit_vert_idx]
                )
            for grp, inv_b in zip(
                hl.vertex_sheet_groups, hl.vertex_sheet_inv_blocks, strict=True,
            ):
                out[grp] = inv_b @ r_vert[grp]
            return w * out
        if self.config.smoother == "sym_gauss_seidel":
            return _apply_csr_sym_gs(
                hl.near_indptr, hl.near_indices, hl.near_data, hl.diag_vals,
                hl.diag_inv, r_vert, direction, w, use_c=self.config.use_compiled_c,
            )
        return w * (hl.diag_inv * r_vert)

    def _apply_hat_fine_smoother(
        self, r_tilde_perm: np.ndarray, *,
        direction: Literal["forward", "backward", "sym"] = "sym",
        omega: float | None = None,
    ) -> np.ndarray:
        w = self.config.omega if omega is None else float(omega)
        sm = self.config.smoother
        if (sm == "sym_gauss_seidel" and self._hat_fine_near_indptr is not None
                and self._hat_fine_near_indices is not None
                and self._hat_fine_near_data is not None
                and self._hat_fine_diag_vals is not None
                and self._hat_fine_diag_inv is not None):
            return _apply_csr_sym_gs(
                self._hat_fine_near_indptr, self._hat_fine_near_indices,
                self._hat_fine_near_data, self._hat_fine_diag_vals,
                self._hat_fine_diag_inv, r_tilde_perm, direction, w,
                use_c=self.config.use_compiled_c,
            )
        if sm in ("block_jacobi", "vertex_sheet_block") and self._leaf_d0_inv:
            return self._apply_leaf_bj(r_tilde_perm, w)
        di = (
            self._hat_fine_diag_inv if self._hat_fine_diag_inv is not None
            else self._leaf_diag_scalar_inv
        )
        return w * (di * r_tilde_perm) if di is not None else w * r_tilde_perm

    def _coarse_gs(
        self, lev: int, r_lev: np.ndarray, omega: float, *, forward: bool,
    ) -> np.ndarray:
        lv, u = self.levels[lev], np.zeros_like(r_lev)
        offs = lv.gs_lower if forward else lv.gs_upper
        for b in range(lv.n_boxes) if forward else range(lv.n_boxes - 1, -1, -1):
            rb = int(lv.ranks[b])
            if rb == 0:
                continue
            rb_v = r_lev[b, :rb].copy()
            for bs, blk in offs[b]:
                rs = int(lv.ranks[bs])
                if rs > 0:
                    rb_v = rb_v - blk @ u[bs, :rs]
            u[b, :rb] = omega * (lv.diag_box_inv[b, :rb, :rb] @ rb_v)
        return u

    def _apply_coarse_smoother(
        self, lev: int, r_lev: np.ndarray, *,
        direction: Literal["forward", "backward", "sym"] = "sym",
        omega: float | None = None,
    ) -> np.ndarray:
        lv, sm = self.levels[lev], self.config.smoother
        w = self.config.omega if omega is None else float(omega)
        if sm == "block_jacobi":
            return w * np.einsum("bij,bj->bi", lv.diag_box_inv, r_lev, optimize=True)
        if sm == "damped_jacobi":
            return w * (lv.diag_scalar_inv * r_lev)
        if sm in ("list1_strong_coupling", "overlapping_schwarz"):
            if sm == "overlapping_schwarz" and not lv.schwarz_inv_blocks:
                return w * np.einsum(
                    "bij,bj->bi", lv.diag_box_inv, r_lev, optimize=True,
                )
            mask = lv.coupled_box_mask if sm == "list1_strong_coupling" else None
            is_as = lv.schwarz_mode == "as"
            ov = lv.schwarz_ov_scale if is_as else None
            rin = (r_lev * ov) if ov is not None else r_lev
            out = np.zeros_like(r_lev)
            if sm == "list1_strong_coupling" and mask is None:
                out = np.einsum("bij,bj->bi", lv.diag_box_inv, rin, optimize=True)
            else:
                if sm == "list1_strong_coupling" and mask is not None:
                    si = np.nonzero(~mask)[0]
                    if si.size > 0:
                        out[si] = np.einsum(
                            "bij,bj->bi", lv.diag_box_inv[si], rin[si],
                            optimize=True,
                        )
                    ci = (int(b) for b in np.nonzero(mask)[0])
                else:
                    ci = range(len(lv.schwarz_inv_blocks))
                for bi in ci:
                    bx, mx = lv.schwarz_patches[bi]
                    ip = lv.schwarz_inv_blocks[bi]
                    if ip.size == 0:
                        continue
                    if is_as:
                        out[bx, mx] += ip @ rin[bx, mx]
                    elif int(lv.ranks[bi]) > 0:
                        out[bi, : int(lv.ranks[bi])] = ip @ rin[bx, mx]
            return w * (out * ov) if ov is not None else w * out
        wg = min(max(w, 1e-4), 1.95)
        if direction == "forward":
            return self._coarse_gs(lev, r_lev, wg, forward=True)
        if direction == "backward":
            return self._coarse_gs(lev, r_lev, wg, forward=False)
        if self.config.cycle in ("symmetric_vcycle", "symmetric_wcycle"):
            z1 = self._coarse_gs(lev, r_lev, 1.0, forward=True)
            return w * self._coarse_gs(
                lev, np.einsum("bij,bj->bi", lv.diag_blocks, z1, optimize=True),
                1.0, forward=False,
            )
        z1 = self._coarse_gs(lev, r_lev, wg, forward=True)
        mid = ((2.0 - wg) / wg) * np.einsum(
            "bij,bj->bi", lv.diag_blocks, z1, optimize=True,
        )
        return self._coarse_gs(lev, mid, wg, forward=False)

    def _leaf_gs(
        self, r_tp: np.ndarray, omega: float, *, forward: bool,
    ) -> np.ndarray:
        out, st, en = np.zeros_like(r_tp), self._dof_leaf_starts, self._dof_leaf_ends
        offs = self._leaf_gs_lower if forward else self._leaf_gs_upper
        n = len(self._leaf_d0_inv)
        for b in range(n) if forward else range(n - 1, -1, -1):
            s0, s1 = int(st[b]), int(en[b])
            rb = r_tp[s0:s1].copy()
            if b < len(offs):
                for bs, blk in offs[b]:
                    rb = rb - blk @ out[int(st[bs]) : int(en[bs])]
            out[s0:s1] = omega * (self._leaf_d0_inv[b] @ rb)
        return out

    def _apply_leaf_smoother(
        self, r_tilde_perm: np.ndarray, *,
        direction: Literal["forward", "backward", "sym"] = "sym",
        omega: float | None = None,
    ) -> np.ndarray:
        sm, st, en = self.config.smoother, self._dof_leaf_starts, self._dof_leaf_ends
        w = self.config.omega if omega is None else float(omega)
        if sm == "damped_jacobi" and self._leaf_diag_scalar_inv is not None:
            return w * (self._leaf_diag_scalar_inv * r_tilde_perm)
        if sm == "list1_strong_coupling" or (
            sm == "overlapping_schwarz" and self._leaf_schwarz_inv_blocks
        ):
            is_as = self._leaf_schwarz_mode == "as"
            mf = self._leaf_coupled_mask if sm == "list1_strong_coupling" else None
            if (sm == "list1_strong_coupling" and not is_as
                    and self._c_lib is not None
                    and r_tilde_perm.dtype == self.dtype
                    and self._leaf_d0_inv_offsets is not None
                    and self._leaf_d0_inv_flat is not None
                    and self._leaf_ras_coupled_i32 is not None
                    and self._leaf_ras_idx_offsets is not None
                    and self._leaf_ras_idx_flat is not None
                    and self._leaf_ras_inv_offsets is not None
                    and self._leaf_ras_inv_flat is not None):
                rc = np.ascontiguousarray(r_tilde_perm, dtype=self.dtype)
                oc = np.empty_like(rc)
                self._c_lib.mg_apply_leaf_ras_f64(
                    len(self._leaf_d0_inv), _mg_arr_i64(st), _mg_arr_i64(en),
                    _mg_arr_i32(self._leaf_ras_coupled_i32),
                    _mg_arr_i64(self._leaf_d0_inv_offsets), self._leaf_d0_inv_flat,
                    _mg_arr_i64(self._leaf_ras_idx_offsets),
                    _mg_arr_i64(self._leaf_ras_idx_flat),
                    _mg_arr_i64(self._leaf_ras_inv_offsets), self._leaf_ras_inv_flat,
                    float(w), rc, oc, int(self.config.n_threads),
                )
                return oc
            ov = self._leaf_schwarz_ov_scale if is_as else None
            rin = (r_tilde_perm * ov) if ov is not None else r_tilde_perm
            out = np.zeros_like(r_tilde_perm)
            for b, inv_b in enumerate(self._leaf_d0_inv):
                use_p = (sm == "overlapping_schwarz") or (
                    mf is not None and bool(mf[b])
                )
                if use_p:
                    pi = self._leaf_schwarz_patches[b]
                    if pi.size > 0:
                        val = self._leaf_schwarz_inv_blocks[b] @ rin[pi]
                        if is_as:
                            out[pi] += val
                        else:
                            out[int(st[b]) : int(en[b])] = val
                else:
                    s0, s1 = int(st[b]), int(en[b])
                    val = inv_b @ rin[s0:s1]
                    if is_as:
                        out[s0:s1] += val
                    else:
                        out[s0:s1] = val
            return (
                w * (out * ov) if ov is not None else (w * out if w != 1.0 else out)
            )
        if sm == "sym_gauss_seidel" and self._leaf_d0_blocks is not None:
            wg = min(max(w, 1e-4), 1.95)
            if direction == "forward":
                return self._leaf_gs(r_tilde_perm, wg, forward=True)
            if direction == "backward":
                return self._leaf_gs(r_tilde_perm, wg, forward=False)
            z1, fac = self._leaf_gs(r_tilde_perm, wg, forward=True), (2.0 - wg) / wg
            mid = np.empty_like(z1)
            for b, db in enumerate(self._leaf_d0_blocks):
                s0, s1 = int(st[b]), int(en[b])
                mid[s0:s1] = fac * (db @ z1[s0:s1])
            return self._leaf_gs(mid, wg, forward=False)
        return self._apply_leaf_bj(r_tilde_perm, w)

    def _apply_energy_parent_detail(self, lev: int, r_lev: np.ndarray) -> np.ndarray:
        out = np.zeros_like(r_lev)
        for bi, mi, a_inv, pm in self._energy_parent_detail[lev]:
            rp = r_lev[bi, mi]
            out[bi, mi] = (a_inv @ rp) - (pm @ (pm.T @ rp))
        if lev < len(self._energy_cross_detail):
            for bi, mi, ac_inv in self._energy_cross_detail[lev]:
                out[bi, mi] += ac_inv @ r_lev[bi, mi]
        return out

    def _apply_coarse_sym_unit(self, lev: int, r_lev: np.ndarray) -> np.ndarray:
        if self._energy_orthonormal and lev < len(self._energy_parent_detail):
            return self._apply_energy_parent_detail(lev, r_lev)
        if self._detail_project_coarse_sym:
            rin = r_lev - self._prolongate_coarse(
                lev, self._restrict_coarse(lev, r_lev),
            )
            z = self._apply_coarse_smoother(lev, rin, direction="sym", omega=1.0)
            return z - self._prolongate_coarse(lev, self._restrict_coarse(lev, z))
        return self._apply_coarse_smoother(lev, r_lev, direction="sym", omega=1.0)

    def _cycle_flags(self) -> tuple[bool, int, int]:
        cyc = self.config.cycle
        is_sym = cyc in ("symmetric_vcycle", "symmetric_wcycle")
        nc = (
            2 if (cyc in ("wcycle", "symmetric_wcycle")
                  or (not is_sym and self.config.cycle_type == "W"))
            else 1
        )
        return is_sym, nc, int(self.config.n_cycles)

    def _dispatch_coarse_cycle(
        self, lev: int, f_cur: np.ndarray, *, hat: bool, sym: bool,
        n_coarse_calls: int,
    ) -> np.ndarray:
        ns = max(1, int(self.config.n_pre_smooth))
        n_post = ns if sym else int(self.config.n_post_smooth)

        def _sm(
            lv: int, r: np.ndarray, d: Literal["forward", "backward", "sym"],
        ) -> np.ndarray:
            if hat:
                om = (
                    self._coarse_sym_omegas[lv] if (sym or self.is_complex) else None
                )
                return self._apply_hat_smoother(lv, r, direction=d, omega=om)
            if sym:
                return (
                    self._coarse_sym_omegas[lv] * self._apply_coarse_sym_unit(lv, r)
                )
            om = self._coarse_sym_omegas[lv] if self.is_complex else None
            return self._apply_coarse_smoother(lv, r, direction=d, omega=om)

        def _hr(lv: int, r: np.ndarray) -> np.ndarray:
            rm = self.hat_levels[lv].restrict_v
            assert rm is not None
            return np.asarray(rm @ r, r.dtype)

        def _hp(lv: int, e: np.ndarray) -> np.ndarray:
            pm = self.hat_levels[lv].prolong_v
            assert pm is not None
            return np.asarray(pm @ e, e.dtype)

        return _recursive_cycle(
            lev, len(self.hat_levels) if hat else len(self.levels), f_cur,
            n_coarse_calls=n_coarse_calls, n_pre=ns, n_post=n_post,
            solve_bot=self._solve_hat_bottom if hat else self._solve_bottom,
            apply_op=(
                self.apply_hat_level_operator if hat else self.apply_level_operator
            ),
            pre_smooth=lambda lv, r: _sm(lv, r, "sym" if sym else "forward"),
            post_smooth=lambda lv, r: _sm(lv, r, "sym" if sym else "backward"),
            restrict=_hr if hat else self._restrict_coarse,
            prolong=_hp if hat else self._prolongate_coarse,
        )

    def _run_multiplicative_fine(
        self, r_tp: np.ndarray, *, n_pre: int, n_post: int, n_rep: int,
        pre_fn: Callable[[np.ndarray], np.ndarray],
        post_fn: Callable[[np.ndarray], np.ndarray],
        restrict_0: Callable[[np.ndarray], np.ndarray],
        prolong_0: Callable[[np.ndarray], np.ndarray],
        apply_0: Callable[[np.ndarray], np.ndarray],
        coarse_fn: Callable[[np.ndarray], np.ndarray],
    ) -> np.ndarray:
        assert self._fine_matvec is not None
        fmv = self._fine_matvec

        def _res(up: np.ndarray) -> np.ndarray:
            uo = self._inv_sqrt_w * up[self._dof_inv_perm]
            return r_tp - (self._sqrt_w * fmv(uo))[self._dof_perm]

        up = pre_fn(r_tp)
        for _ in range(n_pre - 1):
            up = up + pre_fn(_res(up))
        e0 = _repeat_coarse_cycle(restrict_0(_res(up)), n_rep, apply_0, coarse_fn)
        up = up + prolong_0(e0)
        for _ in range(n_post):
            up = up + post_fn(_res(up))
        return up

    def _apply_bpx_scaled_perm(self, r_tilde_perm: np.ndarray) -> np.ndarray:
        nl, rl = len(self.levels), [self._restrict_fine_to_level0(r_tilde_perm)]
        if self._energy_orthonormal:
            for lev in range(nl - 1):
                rl.append(self._restrict_coarse(lev, rl[lev]))
            u = self._solve_bottom(rl[-1])
            for lev in range(nl - 2, -1, -1):
                u = self._prolongate_coarse(lev, u) + (
                    self._apply_energy_parent_detail(lev, rl[lev])
                )
            st, en, r0 = self._dof_leaf_starts, self._dof_leaf_ends, rl[0]
            zh = np.empty_like(r_tilde_perm)
            for b, inv_b in enumerate(self._leaf_d0_inv):
                s0, s1, qb = int(st[b]), int(en[b]), self._leaf_q_list[b]
                zh[s0:s1] = (inv_b @ r_tilde_perm[s0:s1]) - (
                    qb @ r0[b, : qb.shape[1]]
                )
            return self._prolongate_level0_to_fine(u) + zh
        rh, rd = r_tilde_perm - self._prolongate_level0_to_fine(rl[0]), []
        for lev in range(nl - 1):
            rn = self._restrict_coarse(lev, rl[lev])
            rl.append(rn)
            rd.append(rl[lev] - self._prolongate_coarse(lev, rn))
        u = self._solve_bottom(rl[-1])
        for lev in range(nl - 2, -1, -1):
            sd = self._apply_coarse_smoother(lev, rd[lev], direction="sym")
            sd = sd - self._prolongate_coarse(lev, self._restrict_coarse(lev, sd))
            u = self._prolongate_coarse(lev, u) + sd
        zh = self._apply_leaf_smoother(rh, direction="sym")
        zh = zh - self._prolongate_level0_to_fine(self._restrict_fine_to_level0(zh))
        return self._prolongate_level0_to_fine(u) + zh

    def _apply_hat_scaled_perm(self, r_tilde_perm: np.ndarray) -> np.ndarray:
        p0f, r0f = self._hat_p_fine_0, self._hat_r_0_fine
        assert p0f is not None and r0f is not None
        dt = r_tilde_perm.dtype
        if self.config.cycle == "bpx":
            nl = len(self.hat_levels)
            rv = [np.asarray(r0f @ r_tilde_perm, dtype=dt)]
            for lev in range(nl - 1):
                rm = self.hat_levels[lev].restrict_v
                assert rm is not None
                rv.append(np.asarray(rm @ rv[lev], dt))
            u = self._solve_hat_bottom(rv[-1])
            for lev in range(nl - 2, -1, -1):
                pm = self.hat_levels[lev].prolong_v
                assert pm is not None
                u = (
                    np.asarray(pm @ u, dtype=dt)
                    + self._apply_hat_smoother(
                        lev, rv[lev], direction="sym",
                        omega=self._coarse_sym_omegas[lev],
                    )
                )
            return np.asarray(p0f @ u, dtype=dt) + (
                self._apply_hat_fine_smoother(
                    r_tilde_perm, direction="sym", omega=self._leaf_sym_omega,
                )
            )
        is_sym, nc, nr = self._cycle_flags()

        def _cfn(r: np.ndarray) -> np.ndarray:
            return self._dispatch_coarse_cycle(
                0, r, hat=True, sym=is_sym, n_coarse_calls=nc,
            )

        if (not is_sym) or self.config.top_level_mode == "additive" or (
            self._fine_matvec is None
        ):
            r0 = np.asarray(r0f @ r_tilde_perm, dtype=dt)
            z0 = _repeat_coarse_cycle(
                r0, nr, lambda x: self.apply_hat_level_operator(0, x), _cfn,
            )
            wf = self._leaf_sym_omega if (is_sym or self.is_complex) else None
            return np.asarray(p0f @ z0, dtype=dt) + (
                self._apply_hat_fine_smoother(
                    r_tilde_perm, direction="sym", omega=wf,
                )
            )
        ns = max(1, int(self.config.n_pre_smooth))

        def _sf(r: np.ndarray) -> np.ndarray:
            return self._apply_hat_fine_smoother(
                r, direction="sym", omega=self._leaf_sym_omega,
            )

        return self._run_multiplicative_fine(
            r_tilde_perm, n_pre=ns, n_post=ns, n_rep=nr, pre_fn=_sf, post_fn=_sf,
            restrict_0=lambda r: np.asarray(r0f @ r, dtype=dt),
            prolong_0=lambda e: np.asarray(p0f @ e, dtype=dt),
            apply_0=lambda x: self.apply_hat_level_operator(0, x), coarse_fn=_cfn,
        )

    def _apply_scaled_perm(self, r_tilde_perm: np.ndarray) -> np.ndarray:
        if self.config.basis == "trilinear_hat":
            return self._apply_hat_scaled_perm(r_tilde_perm)
        if self.config.cycle == "bpx":
            return self._apply_bpx_scaled_perm(r_tilde_perm)
        is_sym, nc, nr = self._cycle_flags()

        def _cfn(r: np.ndarray) -> np.ndarray:
            return self._dispatch_coarse_cycle(
                0, r, hat=False, sym=is_sym, n_coarse_calls=nc,
            )

        if self.config.top_level_mode == "additive" or self._fine_matvec is None:
            rc = self._restrict_fine_to_level0(r_tilde_perm)
            zc = self._prolongate_level0_to_fine(
                _repeat_coarse_cycle(
                    rc, nr, lambda x: self.apply_level_operator(0, x), _cfn,
                )
            )
            if is_sym and self._energy_orthonormal:
                st, en = self._dof_leaf_starts, self._dof_leaf_ends
                if (self._energy_leaf_coupled and self._leaf_coupled_mask is not None
                        and self._leaf_schwarz_ov_scale is not None):
                    ov = self._leaf_schwarz_ov_scale
                    rs, zh = r_tilde_perm * ov, np.zeros_like(r_tilde_perm)
                    for b, inv_b in enumerate(self._leaf_d0_inv):
                        if bool(self._leaf_coupled_mask[b]):
                            pi = self._leaf_schwarz_patches[b]
                            if pi.size > 0:
                                zh[pi] += self._leaf_schwarz_inv_blocks[b] @ rs[pi]
                        else:
                            s0, s1, qb = int(st[b]), int(en[b]), self._leaf_q_list[b]
                            rb_v = rs[s0:s1]
                            zh[s0:s1] += (inv_b @ rb_v) - (qb @ (qb.T @ rb_v))
                    return zc + (zh * ov)
                zh = np.empty_like(r_tilde_perm)
                for b, inv_b in enumerate(self._leaf_d0_inv):
                    s0, s1, qb = int(st[b]), int(en[b]), self._leaf_q_list[b]
                    zh[s0:s1] = (inv_b @ r_tilde_perm[s0:s1]) - (
                        qb @ rc[b, : qb.shape[1]]
                    )
                return zc + zh
            rh = r_tilde_perm - self._prolongate_level0_to_fine(rc)
            zh = self._apply_leaf_smoother(rh, direction="sym")
            if is_sym:
                zh = zh - self._prolongate_level0_to_fine(
                    self._restrict_fine_to_level0(zh)
                )
            return zc + zh
        wf = self._leaf_sym_omega if (is_sym or self.is_complex) else None
        pd_: Any = "sym" if is_sym else "forward"
        qd_: Any = "sym" if is_sym else "backward"
        np_ = max(1, int(self.config.n_pre_smooth)) if is_sym else 1
        nq_ = np_ if is_sym else (1 if self.config.n_post_smooth > 0 else 0)
        return self._run_multiplicative_fine(
            r_tilde_perm, n_pre=np_, n_post=nq_, n_rep=nr,
            pre_fn=lambda r: self._apply_leaf_smoother(r, direction=pd_, omega=wf),
            post_fn=lambda r: self._apply_leaf_smoother(r, direction=qd_, omega=wf),
            restrict_0=self._restrict_fine_to_level0,
            prolong_0=self._prolongate_level0_to_fine,
            apply_0=lambda x: self.apply_level_operator(0, x), coarse_fn=_cfn,
        )

    def _apply_timed(
        self, r: np.ndarray, pre: np.ndarray | None, post: np.ndarray | None,
    ) -> np.ndarray:
        t0 = time.perf_counter()
        vec = np.asarray(r).reshape(self.n_fine_dofs)
        dt = (
            np.complex128
            if (self.is_complex or np.iscomplexobj(vec))
            else np.float64
        )
        vin = vec.astype(dt, copy=False)
        rp = (pre * vin)[self._dof_perm] if pre is not None else vin[self._dof_perm]
        out = self._apply_scaled_perm(rp)[self._dof_inv_perm]
        if post is not None:
            out = post * out
        self.total_apply_ms += (time.perf_counter() - t0) * 1e3
        self.n_applies += 1
        return out

    def apply_scaled(self, r_tilde: np.ndarray) -> np.ndarray:
        """Apply scaled preconditioner :math:`\\tilde{M}^{-1} \\tilde{r}`."""
        return self._apply_timed(r_tilde, None, None)

    def apply_galerkin(self, r_gal: np.ndarray) -> np.ndarray:
        """Apply SPD Galerkin preconditioner :math:`W^{-1/2} M^{-1} W^{-1/2} r`."""
        return self._apply_timed(r_gal, self._inv_sqrt_w, self._inv_sqrt_w)

    def apply(self, r: np.ndarray) -> np.ndarray:
        """Apply the octree BIE multigrid preconditioner :math:`M^{-1} r`."""
        return self._apply_timed(r, self._sqrt_w, self._inv_sqrt_w)

    def verify_symmetry(self, n_probes: int = 8, seed: int = 0) -> float:
        """Estimate relative symmetry error of :math:`\\tilde{M}^{-1}`."""
        n = self.n_fine_dofs
        if n <= 256 and not self.is_complex:
            eye = np.eye(n, dtype=np.float64)
            c = np.column_stack([self.apply_scaled(eye[:, j]) for j in range(n)])
            return float(
                np.linalg.norm(c - c.T, ord="fro")
                / max(float(np.linalg.norm(c, ord="fro")), 1e-30)
            )
        rng, err = np.random.default_rng(seed), 0.0
        for _ in range(int(n_probes)):
            x, y = rng.standard_normal(n), rng.standard_normal(n)
            mx, my = self.apply_scaled(x), self.apply_scaled(y)
            sc = max(
                float(np.linalg.norm(x) * np.linalg.norm(my)),
                float(np.linalg.norm(y) * np.linalg.norm(mx)), 1e-30,
            )
            err = max(err, abs(float(np.dot(x, my)) - float(np.dot(y, mx))) / sc)
        return err

    def verify_energy_orthonormality(self) -> float:
        """Return max ``||Q_B^T S_{BB} Q_B - I||_inf`` across all leaf boxes."""
        if not self._energy_orthonormal or self._leaf_d0_blocks is None:
            return 0.0
        return max(
            (float(np.max(np.abs(qb.T @ sbb @ qb - np.eye(qb.shape[1]))))
             for qb, sbb in zip(self._leaf_q_list, self._leaf_d0_blocks, strict=True)
             if qb.shape[1] > 0),
            default=0.0,
        )

    def verify_orthonormality(self) -> float:
        """Return basis-condition error across all transfer levels."""
        if self.config.basis == "trilinear_hat":
            ms = [
                m for m in (
                    self._hat_p_fine_0, *(h.prolong_v for h in self.hat_levels[:-1]),
                )
                if m is not None and m.shape is not None
            ]
            return max(
                (float(np.max(
                    np.abs(np.asarray(m @ np.ones(int(m.shape[1]))) - 1.0)
                ))
                 for m in ms if m.shape is not None),
                default=0.0,
            )
        if self._energy_orthonormal:
            return self.verify_energy_orthonormality()
        err = max(
            (float(np.max(np.abs(qb.T @ qb - np.eye(qb.shape[1]))))
             for qb in self._leaf_q_list if qb.shape[1] > 0),
            default=0.0,
        )
        for lev in range(len(self.levels) - 1):
            pl = self.levels[lev + 1]
            tm, cp, ci = (
                pl.transfer_to_parent, self.tree.levels[lev + 1].children_ptr,
                self.tree.levels[lev + 1].children_ids,
            )
            assert tm is not None and cp is not None and ci is not None
            for p in range(pl.n_boxes):
                rp = int(pl.ranks[p])
                if rp == 0:
                    continue
                g = sum(
                    (tm[int(ci[i]), :rp, : int(self.levels[lev].ranks[int(ci[i])])]
                     @ tm[
                         int(ci[i]), :rp, : int(self.levels[lev].ranks[int(ci[i])]),
                     ].T
                     for i in range(int(cp[p]), int(cp[p + 1]))),
                    np.zeros((rp, rp), dtype=np.float64),
                )
                err = max(err, float(np.max(np.abs(g - np.eye(rp)))))
        return err

    def verify_galerkin_nesting(self, seed: int = 0) -> float:
        """Verify ``A_{l+1} u == R_l A_l P_l u`` across all coarse levels."""
        rng, mr = np.random.default_rng(seed), 0.0
        if self.config.basis == "trilinear_hat":
            for lev in range(len(self.hat_levels) - 1):
                hc, hp = self.hat_levels[lev], self.hat_levels[lev + 1]
                assert hc.prolong_v is not None and hc.restrict_v is not None
                up = rng.standard_normal(hp.n_verts) + (
                    1j * rng.standard_normal(hp.n_verts) if self.is_complex else 0.0
                )
                lhs = self.apply_hat_level_operator(lev + 1, up)
                rhs = np.asarray(
                    hc.restrict_v @ self.apply_hat_level_operator(
                        lev, np.asarray(hc.prolong_v @ up),
                    )
                )
                mr = max(mr, float(
                    np.linalg.norm(lhs - rhs)
                    / max(float(np.linalg.norm(lhs)), 1e-30)
                ))
            return mr
        for lev in range(len(self.levels) - 1):
            pl = self.levels[lev + 1]
            up = np.zeros((pl.n_boxes, pl.r_pad), dtype=self.dtype)
            for b in range(pl.n_boxes):
                rb = int(pl.ranks[b])
                if rb > 0:
                    up[b, :rb] = rng.standard_normal(rb) + (
                        1j * rng.standard_normal(rb) if self.is_complex else 0.0
                    )
            lhs = self.apply_level_operator(lev + 1, up)
            rhs = self._restrict_coarse(
                lev,
                self.apply_level_operator(lev, self._prolongate_coarse(lev, up)),
            )
            mr = max(mr, float(
                np.linalg.norm(lhs - rhs) / max(float(np.linalg.norm(lhs)), 1e-30)
            ))
        return mr

    _assemble_from_leaf_near_blocks = classmethod(assemble_from_leaf_near_blocks)
    from_compressed_bbq = classmethod(build_from_compressed_bbq)
    from_element_operator = classmethod(build_from_element_operator)
    from_matrix = classmethod(build_from_matrix)
    from_vector_element_operator = classmethod(build_from_vector_element_operator)

    @classmethod
    def auto(
        cls, op: Any, *, operator_order: OperatorOrder | None = None,
        n_threads: int = 0, use_compiled_c: bool = True, poly_degree: int = 2,
        max_leaf_nodes: int = 64, max_bottom_dofs: int = 512,
        min_coarse_levels: int = 2,
    ) -> OctreeBIEMultigrid:
        """Build :class:`OctreeBIEMultigrid` using ONE fixed zero-knob rule."""
        if operator_order is not None:
            order = operator_order
        elif bool(getattr(op, "_is_hypersingular_bie_operator", False)):
            order = 1
        elif (hasattr(op, "alpha") and hasattr(op, "beta") and hasattr(op, "gamma")
              and abs(complex(op.alpha)) == 0.0 and abs(complex(op.beta)) == 0.0
              and abs(complex(op.gamma)) > 0.0):
            order = -1
        else:
            order = 0
        nn = int(getattr(op, "n_nodes", getattr(op, "n_dofs", 1024)))
        nc = int(getattr(getattr(op, "spec", None), "n_components", 1))
        rat = (max(1, nn // max(max_leaf_nodes, 2)) * 6 * nc) / max(
            float(max_bottom_dofs), 1.0,
        )
        el = max(
            int(min_coarse_levels),
            1 + max(0, math.ceil(math.log(max(1.0, rat)) / math.log(4.0))),
        )
        fam = getattr(getattr(op, "spec", None), "family", "")
        cfg = auto_multigrid_config(
            order, n_levels_est=el,
            is_non_normal=bool(
                getattr(op, "is_complex", False)
                or fam in ("helmholtz", "stokes", "navier_elasticity")
            ),
            poly_degree=poly_degree, max_leaf_nodes=max_leaf_nodes,
            max_bottom_dofs=max_bottom_dofs, min_coarse_levels=min_coarse_levels,
            use_compiled_c=use_compiled_c, n_threads=n_threads,
        )
        if hasattr(op, "build_multigrid"):
            return op.build_multigrid(cfg)
        if hasattr(op, "op_dl") or hasattr(op, "op_sl"):
            return cls.from_compressed_bbq(
                alpha=getattr(op, "alpha", -0.5), op_dl=getattr(op, "op_dl", None),
                op_sl=getattr(op, "op_sl", None), beta=getattr(op, "beta", 1.0),
                gamma=getattr(op, "gamma", 0.0), config=cfg,
                fine_matvec=getattr(op, "matvec", None),
            )
        raise TypeError(
            f"Unsupported operator type for OctreeBIEMultigrid.auto: {type(op)!r}"
        )
