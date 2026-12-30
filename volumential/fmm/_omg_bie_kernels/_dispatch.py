# SPDX-License-Identifier: MIT
"""Unified Loopty ``StageBundle`` & ``loopty.linalg`` dispatch facade for OMG-BIE."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from loopty.runtime import set_num_threads as _loopty_set_num_threads

from volumential.fmm._omg_bie_kernels._bundle import load_omg_bie_stage_bundle
from volumential.fmm._omg_bie_kernels._linalg_kernels import (
    compiled_small_cholesky_inv,
    compiled_small_inv,
    compiled_small_lu_solve,
)
from volumential.fmm._omg_bie_kernels._special_sub import OMG_BESSEL_K_TABLE


_ZERO_AINV_9: np.ndarray = np.zeros(9, dtype=np.float64)
_CHUNK_PAIRS: int = 64
_CHUNK_SCALAR_PAIRS: int = 256
_SMALL_LINALG_MAX_K: int = 24
_SMALL_RAS_MAX_OWN: int = 12
_FACADE_LOCK = threading.Lock()
_FACADE_STATE: dict[str, Any] = {"initialized": False, "facade": None}


def _thread_scope(n_threads: int) -> Any:
    """Return a thread-count context manager when ``n_threads > 0``."""
    return (
        _loopty_set_num_threads(int(n_threads))
        if n_threads > 0
        else contextlib.nullcontext()
    )


def _stage_name(base: str, is_complex: bool) -> str:
    """Select the real or ``_c16`` complex stage name in the ``StageBundle``."""
    return f"{base}_c16" if is_complex else base


def _scalar_val(v: complex | float, is_complex: bool) -> complex | float:
    """Cast scalar *v* to ``complex`` or ``float`` matching stage dtype."""
    return complex(v) if is_complex else float(np.real(v))


def _dtype_for(is_complex: bool) -> np.dtype[Any]:
    """Return ``complex128`` or ``float64`` NumPy dtype."""
    return np.dtype(np.complex128 if is_complex else np.float64)


def _pad_ainv9(a_inv: np.ndarray | None) -> np.ndarray:
    """Return a length-9 ``float64`` buffer containing *a_inv* (zero-padded)."""
    if a_inv is None or a_inv.size == 0:
        return _ZERO_AINV_9
    af = a_inv.ravel()
    if af.size >= 9:
        return np.ascontiguousarray(af[:9], dtype=np.float64)
    out = np.zeros(9, dtype=np.float64)
    out[: af.size] = af
    return out


def _iter_cost_chunks(
    costs: np.ndarray, cap: int
) -> Iterator[tuple[int, int]]:
    """Yield ``(start, end)`` slices whose summed *costs* stay within *cap*."""
    n, b0 = int(costs.size), 0
    while b0 < n:
        b1, acc = b0, 0
        while b1 < n:
            el = int(costs[b1])
            if b1 > b0 and acc + el > cap:
                break
            acc += el
            b1 += 1
        yield b0, b1
        b0 = b1


def _chunk_ws_offsets(sizes: np.ndarray, b0: int, b1: int) -> np.ndarray:
    """Return zero-based prefix offsets for slice ``sizes[b0:b1]``."""
    offs = np.zeros(b1 - b0, dtype=np.int64)
    if b1 - b0 > 1:
        np.cumsum(sizes[b0 : b1 - 1], out=offs[1:])
    return offs


class OmgBieHelperLibrary:
    """Pure-Loopty ``StageBundle`` + ``loopty.linalg`` facade for OMG-BIE."""

    def __init__(self, bundle: Any) -> None:
        """Bind compiled Loopty :class:`~loopty.StageBundle`."""
        self._bundle = bundle

    @property
    def path(self) -> Path | None:
        """Return shared-library path of the compiled ``StageBundle`` if present."""
        p = getattr(self._bundle, "path", None)
        return Path(p) if p is not None else None

    @property
    def manifest(self) -> Any:
        """Return ``None`` (no external C module; all kernels are Loopty LIR)."""
        return None

    @property
    def stage_bundle(self) -> Any:
        """Return the compiled Loopty ``StageBundle`` handle."""
        return self._bundle

    def mg_set_omp_threads(self, n_threads: int) -> None:
        """Configure OpenMP threads via :func:`loopty.runtime.set_num_threads`."""
        if n_threads > 0:
            _loopty_set_num_threads(int(n_threads))

    def _run_pair_chunks(
        self, stage: str, n_pairs: int, chunk: int, n_threads: int,
        start_key: str, **kw: Any,
    ) -> None:
        """Run chunked pair/leaf stage across ``0..n_pairs`` under thread scope."""
        fn = self._bundle[stage]
        with _thread_scope(int(n_threads)):
            for p0 in range(0, n_pairs, chunk):
                fn(**{start_key: p0, "n_chunk": min(chunk, n_pairs - p0)}, **kw)

    def mg_batched_leaf_topo_bfs_i32(
        self, n_leaves: int, n_ent: int, has_node_elem: int, has_comp_ids: int,
        has_straddling: int, leaf_starts: np.ndarray, leaf_ends: np.ndarray,
        perm: np.ndarray, nbr_indptr: np.ndarray, nbr_indices: np.ndarray,
        node_elem: np.ndarray, comp_ids: np.ndarray, straddling_flags: np.ndarray,
        out_sheet_id: np.ndarray, out_leaf_n_sheets: np.ndarray,
        out_is_boundary: np.ndarray,
    ) -> None:
        """Run batched leaf topological BFS sheet partitioner via Loopty LIR."""
        nl, ne = int(n_leaves), int(n_ent)
        if nl <= 0 or ne <= 0:
            return
        n_nodes = perm.size
        self._bundle["batched_leaf_topo_bfs"](
            has_node_elem=int(has_node_elem), has_comp_ids=int(has_comp_ids),
            has_straddling=int(has_straddling), leaf_starts=leaf_starts[:nl],
            leaf_ends=leaf_ends[:nl], perm=perm, nbr_indptr=nbr_indptr[: ne + 1],
            nbr_indices=nbr_indices,
            node_elem=node_elem[:n_nodes] if int(has_node_elem) != 0 else perm,
            comp_ids=comp_ids[:n_nodes] if int(has_comp_ids) != 0 else perm,
            straddling_flags=(
                straddling_flags[:ne] if int(has_straddling) != 0 else np.zeros(ne,
                dtype=np.int32)
            ),
            stamp=np.zeros(ne, dtype=np.int32),
            ent_label=np.empty(ne, dtype=np.int32),
            ent_comp=np.empty(ne, dtype=np.int32),
            bfs_queue=np.empty(ne, dtype=np.int32),
            loc_ents=np.empty(ne, dtype=np.int32),
            out_sheet_id=out_sheet_id[:n_nodes],
            out_leaf_n_sheets=out_leaf_n_sheets[:nl],
            out_is_boundary=out_is_boundary[:n_nodes],
        )

    def mg_extract_leaf_curl_csr_f64(
        self, phase: int, same_pattern: int, n_leaves: int, leaf_starts: np.ndarray,
        leaf_ends: np.ndarray, perm: np.ndarray, c0_ip: np.ndarray,
        c0_ix: np.ndarray,
        c0_dt: np.ndarray, c1_ip: np.ndarray, c1_ix: np.ndarray, c1_dt: np.ndarray,
        c2_ip: np.ndarray, c2_ix: np.ndarray, c2_dt: np.ndarray,
        aq_starts: np.ndarray,
        aq_ends: np.ndarray, nnz_starts: np.ndarray, nnz_ends: np.ndarray,
        out_aq_idx: np.ndarray, out_row_counts: np.ndarray, out_col_idx: np.ndarray,
        out_v0: np.ndarray, out_v1: np.ndarray, out_v2: np.ndarray, n_threads: int,
    ) -> None:
        """Run 2-phase heapsort-merge leaf curl CSR extractor via Loopty LIR."""
        del aq_ends, nnz_ends
        nl = int(n_leaves)
        if nl <= 0:
            return
        ls, le = leaf_starts[:nl], leaf_ends[:nl]
        deg = (c0_ip[perm + 1] - c0_ip[perm]).astype(np.int64, copy=False)
        if int(same_pattern) == 0:
            deg = (
                deg
                + (c1_ip[perm + 1] - c1_ip[perm]).astype(np.int64, copy=False)
                + (c2_ip[perm + 1] - c2_ip[perm]).astype(np.int64, copy=False)
            )
        csum = np.zeros(perm.size + 1, dtype=np.int64)
        np.cumsum(deg, out=csum[1:])
        raw_cnt = csum[le] - csum[ls]
        raw_ends = np.cumsum(raw_cnt, dtype=np.int64)
        tot_raw, p_i = max(1, int(raw_ends[-1])), int(phase)
        with _thread_scope(int(n_threads)):
            self._bundle["extract_leaf_curl_csr"](
                phase=p_i, same_pattern=int(same_pattern), leaf_starts=ls,
                leaf_ends=le,
                perm=perm, c0_ip=c0_ip, c0_ix=c0_ix, c0_dt=c0_dt, c1_ip=c1_ip,
                c1_ix=c1_ix, c1_dt=c1_dt, c2_ip=c2_ip, c2_ix=c2_ix, c2_dt=c2_dt,
                raw_offsets=raw_ends - raw_cnt,
                ws_row=np.empty(tot_raw, dtype=np.int64),
                ws_col=np.empty(tot_raw, dtype=np.int32),
                ws_v0=np.empty(tot_raw, dtype=np.float64),
                ws_v1=np.empty(tot_raw, dtype=np.float64),
                ws_v2=np.empty(tot_raw, dtype=np.float64),
                aq_starts=aq_starts[:nl], nnz_starts=nnz_starts[:nl],
                out_aq_idx=out_aq_idx if p_i == 1 else np.zeros(1, dtype=np.int64),
                out_row_counts=out_row_counts if p_i == 1 else np.zeros(1,
                dtype=np.int64),
                out_col_idx=out_col_idx if p_i == 1 else np.zeros(1, dtype=np.int32),
                out_v0=out_v0 if p_i == 1 else np.zeros(1, dtype=np.float64),
                out_v1=out_v1 if p_i == 1 else np.zeros(1, dtype=np.float64),
                out_v2=out_v2 if p_i == 1 else np.zeros(1, dtype=np.float64),
            )

    def mg_csr_gs_sweep_f64(
        self, n: int, indptr: np.ndarray, indices: np.ndarray, data: np.ndarray,
        diag_inv: np.ndarray, omega: float, direction: int, rhs: np.ndarray,
        u: np.ndarray,
    ) -> None:
        """Apply real or complex sequential CSR Gauss--Seidel sweep via LIR."""
        n_i = int(n)
        if n_i <= 0:
            return
        is_c = bool(
            np.iscomplexobj(data) or np.iscomplexobj(diag_inv)
            or np.iscomplexobj(rhs) or np.iscomplexobj(u)
        )
        dt = _dtype_for(is_c)
        ip = np.ascontiguousarray(indptr[: n_i + 1], dtype=np.int32)
        nnz = max(int(ip[-1]), 0)
        self._bundle[_stage_name("csr_gs_sweep", is_c)](
            indptr=ip, indices=np.ascontiguousarray(indices[:nnz], dtype=np.int32),
            data=np.ascontiguousarray(data[:nnz], dtype=dt),
            diag_inv=np.ascontiguousarray(diag_inv[:n_i], dtype=dt),
            omega=float(omega), direction=int(direction),
            rhs=np.ascontiguousarray(rhs[:n_i], dtype=dt), u=u[:n_i],
        )

    def mg_apply_vertex_sheet_block_f64(
        self, n_verts: int, n_unsplit: int, unsplit_idx: np.ndarray,
        unsplit_diag_inv: np.ndarray, n_split: int, split_grp_offsets: np.ndarray,
        split_grp_vids: np.ndarray, split_inv_offsets: np.ndarray,
        split_inv_data: np.ndarray, omega: float, rhs: np.ndarray, out: np.ndarray,
    ) -> None:
        """Apply damped vertex-sheet block smoother via checked Loopty LIR."""
        nv, nu, ns = int(n_verts), int(n_unsplit), int(n_split)
        if nv <= 0:
            return
        self._bundle["vertex_sheet_block"](
            unsplit_idx=unsplit_idx[:nu] if nu > 0 else np.zeros(0, dtype=np.int32),
            unsplit_diag_inv=unsplit_diag_inv[:nu] if nu > 0 else np.zeros(0,
            dtype=np.float64),
            split_grp_offsets=split_grp_offsets[: ns + 1] if ns > 0 else np.zeros(1,
            dtype=np.int32),
            split_grp_vids=split_grp_vids,
            split_inv_offsets=split_inv_offsets[:ns] if ns > 0 else np.zeros(0,
            dtype=np.int64),
            split_inv_data=split_inv_data, omega=float(omega), rhs=rhs[:nv],
            out=out[:nv],
        )

    def mg_apply_leaf_block_jacobi_f64(
        self, n_leaves: int, starts: np.ndarray, ends: np.ndarray,
        inv_offsets: np.ndarray, inv_data: np.ndarray, omega: float,
        rhs: np.ndarray, out: np.ndarray, n_threads: int,
    ) -> None:
        """Apply real or complex leaf block-Jacobi smoother via Loopty LIR."""
        nl = int(n_leaves)
        if nl <= 0:
            return
        is_c = bool(np.iscomplexobj(inv_data) or np.iscomplexobj(out))
        with _thread_scope(int(n_threads)):
            self._bundle[_stage_name("leaf_block_jacobi", is_c)](
                starts=starts[:nl], ends=ends[:nl], inv_offsets=inv_offsets[:nl],
                inv_data=inv_data, omega=float(omega), rhs=rhs, out=out,
            )

    def mg_apply_leaf_ras_f64(
        self, n_leaves: int, starts: np.ndarray, ends: np.ndarray,
        is_coupled: np.ndarray, d0_inv_offsets: np.ndarray, d0_inv_data: np.ndarray,
        patch_idx_offsets: np.ndarray, patch_idx_data: np.ndarray,
        patch_inv_offsets: np.ndarray, patch_inv_data: np.ndarray, omega: float,
        rhs: np.ndarray, out: np.ndarray, n_threads: int,
    ) -> None:
        """Apply real or complex leaf RAS smoother via checked Loopty LIR."""
        nl = int(n_leaves)
        if nl <= 0:
            return
        is_c = bool(np.iscomplexobj(d0_inv_data) or np.iscomplexobj(out))
        with _thread_scope(int(n_threads)):
            self._bundle[_stage_name("leaf_ras", is_c)](
                starts=starts[:nl], ends=ends[:nl], is_coupled=is_coupled[:nl],
                d0_inv_offsets=d0_inv_offsets[:nl], d0_inv_data=d0_inv_data,
                patch_idx_offsets=patch_idx_offsets[: nl + 1],
                patch_idx_data=patch_idx_data,
                patch_inv_offsets=patch_inv_offsets[:nl],
                patch_inv_data=patch_inv_data,
                omega=float(omega), rhs=rhs, out=out,
            )

    def mg_leaf_curl_spmm_f64(
        self, n_leaves: int, aq_starts: np.ndarray, aq_ends: np.ndarray,
        c_row_ptr: np.ndarray, c_col_idx: np.ndarray, c_v0: np.ndarray,
        c_v1: np.ndarray, c_v2: np.ndarray, leaf_ranks: np.ndarray,
        q_offsets: np.ndarray, q_flat: np.ndarray, cproj_offsets: np.ndarray,
        cp0_out: np.ndarray, cp1_out: np.ndarray, cp2_out: np.ndarray,
        n_threads: int,
    ) -> None:
        """Apply batched leaf curl SpMM via checked Loopty LIR."""
        nl = int(n_leaves)
        if nl <= 0:
            return
        with _thread_scope(int(n_threads)):
            self._bundle["leaf_curl_spmm_batched"](
                aq_starts=aq_starts[:nl], aq_ends=aq_ends[:nl], c_row_ptr=c_row_ptr,
                c_col_idx=c_col_idx, c_v0=c_v0, c_v1=c_v1, c_v2=c_v2,
                leaf_ranks=leaf_ranks[:nl], q_offsets=q_offsets[:nl], q_flat=q_flat,
                cproj_offsets=cproj_offsets[:nl], cp0_out=cp0_out,
                cp1_out=cp1_out, cp2_out=cp2_out,
            )

    def mg_compute_block_norms_f64(
        self, n_blocks: int, nrows: np.ndarray, ncols: np.ndarray,
        offsets: np.ndarray, data: np.ndarray, norm_mode: int,
        out_norms: np.ndarray, n_threads: int,
    ) -> None:
        """Compute real or complex Frobenius/spectral block norms via LIR."""
        nb = int(n_blocks)
        if nb <= 0:
            return
        is_c = bool(np.iscomplexobj(data))
        dt = _dtype_for(is_c)
        nr, nc = nrows[:nb], ncols[:nb]
        v_offs, w_offs = np.zeros(nb, dtype=np.int64), np.zeros(nb, dtype=np.int64)
        if int(norm_mode) == 0:
            work_v, work_w = np.zeros(1, dtype=dt), np.zeros(1, dtype=dt)
        else:
            nr_p, nc_p = np.maximum(nr, 0), np.maximum(nc, 0)
            if nb > 1:
                np.cumsum(nc_p[:-1], out=v_offs[1:])
                np.cumsum(nr_p[:-1], out=w_offs[1:])
            work_v = np.empty(max(1, int(np.sum(nc_p))), dtype=dt)
            work_w = np.empty(max(1, int(np.sum(nr_p))), dtype=dt)
        with _thread_scope(int(n_threads)):
            self._bundle[_stage_name("compute_block_norms", is_c)](
                nrows=nr, ncols=nc, offsets=offsets[:nb], data=data,
                norm_mode=int(norm_mode), v_offsets=v_offs, w_offsets=w_offs,
                work_v=work_v, work_w=work_w, out_norms=out_norms[:nb],
            )

    def mg_eval_tri_near_pairs_f64(
        self, family_code: int, param: float, beta: complex | float,
        gamma: complex | float, n_pairs: int, n_q: int, n_hi: int,
        pair_t: np.ndarray, pair_s: np.ndarray, tgt_xyz: np.ndarray,
        hi_xyz: np.ndarray, hi_nrm: np.ndarray, hi_wts: np.ndarray,
        l_hi: np.ndarray, out_blocks: np.ndarray, n_threads: int,
        *, a_inv: np.ndarray | None = None, aniso_pref: float = 0.0,
    ) -> None:
        """Evaluate 3D real or complex scalar near-singular triangle pairs."""
        np_i, nq, nh = int(n_pairs), int(n_q), int(n_hi)
        if np_i <= 0 or nq <= 0 or nh <= 0:
            return
        is_c = bool(np.iscomplexobj(out_blocks))
        with _thread_scope(int(n_threads)):
            self._bundle[_stage_name("eval_tri_near_pairs", is_c)](
                family_code=int(family_code), param=float(param),
                a_inv=_pad_ainv9(a_inv), aniso_pref=float(aniso_pref),
                k_tbl=OMG_BESSEL_K_TABLE, beta=_scalar_val(beta, is_c),
                gamma=_scalar_val(gamma, is_c), pair_t=pair_t[:np_i],
                pair_s=pair_s[:np_i],
                tgt_xyz=tgt_xyz.reshape(tgt_xyz.size // (nq * 3), nq, 3),
                hi_xyz=hi_xyz.reshape(hi_xyz.size // (nh * 3), nh, 3),
                hi_nrm=hi_nrm.reshape(hi_nrm.size // (nh * 3), nh, 3),
                hi_wts=hi_wts.reshape(hi_wts.size // nh, nh),
                l_hi=l_hi.reshape(nh, nq),
                out_blocks=out_blocks.reshape(np_i, nq, nq),
            )

    def mg_eval_maue_pairs_f64(
        self, n_pairs: int, n_loc: int, n_qt: int, n_qs: int,
        pair_t: np.ndarray, pair_s: np.ndarray, t_xyz: np.ndarray,
        t_curl: np.ndarray, s_xyz: np.ndarray, s_curl: np.ndarray,
        out_blocks: np.ndarray, n_threads: int,
    ) -> None:
        """Evaluate hypersingular Maue triangle pairs via checked Loopty LIR."""
        np_i, nl, nqt, nqs = int(n_pairs), int(n_loc), int(n_qt), int(n_qs)
        if np_i <= 0 or nl <= 0 or nqt <= 0 or nqs <= 0:
            return
        with _thread_scope(int(n_threads)):
            self._bundle["eval_maue_pairs"](
                pair_t=pair_t[:np_i], pair_s=pair_s[:np_i],
                t_xyz=t_xyz.reshape(t_xyz.size // (nqt * 3), nqt, 3),
                t_curl=t_curl.reshape(t_curl.size // (nqt * nl * 3), nqt, nl, 3),
                s_xyz=s_xyz.reshape(s_xyz.size // (nqs * 3), nqs, 3),
                s_curl=s_curl.reshape(s_curl.size // (nqs * nl * 3), nqs, nl, 3),
                out_blocks=out_blocks.reshape(np_i, nl, nl),
            )

    def mg_eval_vec_tri_near_pairs_f64(
        self, vec_family: int, mu: float, nu: float, beta: float, gamma: float,
        n_pairs: int, n_q: int, n_hi: int, pair_t: np.ndarray, pair_s: np.ndarray,
        tgt_xyz: np.ndarray, hi_xyz: np.ndarray, hi_nrm: np.ndarray,
        hi_wts: np.ndarray, l_hi: np.ndarray, out_blocks: np.ndarray,
        n_threads: int,
    ) -> None:
        """Evaluate 3D Stokes/Navier vector triangle pairs via Loopty LIR."""
        np_i, nq, nh = int(n_pairs), int(n_q), int(n_hi)
        if np_i <= 0 or nq <= 0 or nh <= 0:
            return
        with _thread_scope(int(n_threads)):
            self._bundle["eval_vec_tri_near_pairs"](
                vec_family=int(vec_family), mu=float(mu), nu=float(nu),
                beta=float(beta), gamma=float(gamma), pair_t=pair_t[:np_i],
                pair_s=pair_s[:np_i],
                tgt_xyz=tgt_xyz.reshape(tgt_xyz.size // (nq * 3), nq, 3),
                hi_xyz=hi_xyz.reshape(hi_xyz.size // (nh * 3), nh, 3),
                hi_nrm=hi_nrm.reshape(hi_nrm.size // (nh * 3), nh, 3),
                hi_wts=hi_wts.reshape(hi_wts.size // nh, nh),
                l_hi=l_hi.reshape(nh, nq),
                out_blocks=out_blocks.reshape(np_i, nq, 3, nq, 3),
            )

    def mg_eval_vec_leaf_pairs_f64(
        self, vec_family: int, mu: float, nu: float, beta: float, gamma: float,
        use_weight_scaling: int, r1_n_comp: int, r1_alpha: float, n_pairs: int,
        pair_tgt: np.ndarray, pair_src: np.ndarray, leaf_starts: np.ndarray,
        leaf_ends: np.ndarray, xyz_p: np.ndarray, nrm_p: np.ndarray,
        w_p: np.ndarray, sw_p: np.ndarray, isw_p: np.ndarray,
        r1_vecs_p: np.ndarray, n_fine_dofs: int, out_offsets: np.ndarray,
        out_flat: np.ndarray, n_threads: int, *, dim: int = 3,
    ) -> None:
        """Evaluate 2D/3D Stokes/Navier vector leaf pairs via Loopty LIR."""
        np_i, d = int(n_pairs), int(dim)
        if np_i <= 0:
            return
        n_nodes = w_p.size
        with _thread_scope(int(n_threads)):
            self._bundle["eval_vec_leaf_pairs"](
                dim=d, vec_family=int(vec_family), mu=float(mu), nu=float(nu),
                beta=float(beta), gamma=float(gamma),
                use_weight_scaling=int(use_weight_scaling), r1_n_comp=int(r1_n_comp),
                r1_alpha=float(r1_alpha), pair_tgt=pair_tgt[:np_i],
                pair_src=pair_src[:np_i], leaf_starts=leaf_starts,
                leaf_ends=leaf_ends,
                xyz_p=xyz_p.reshape(n_nodes, d), nrm_p=nrm_p.reshape(n_nodes, d),
                w_p=w_p, sw_p=sw_p if sw_p.size == n_nodes else w_p,
                isw_p=isw_p if isw_p.size == n_nodes else w_p,
                r1_vecs_p=r1_vecs_p.ravel(), n_fine_dofs=int(n_fine_dofs),
                out_offsets=out_offsets[:np_i], out_flat=out_flat.ravel(),
            )

    def mg_eval_list2_scalar_f64(
        self, dim: int, family_code: int, param: float, a_inv: np.ndarray,
        aniso_pref: float, beta: complex | float, gamma: complex | float,
        use_hyper: int, r1_n_comp: int, r1_alpha: float, n_pairs: int,
        r_pad: int, s_pad: int, tgt_idx: np.ndarray, src_idx: np.ndarray,
        has_rev_pair: int, rev_pair_idx: np.ndarray, skel_coords: np.ndarray,
        mono_tgt: np.ndarray, mono_src: np.ndarray, dip_src: np.ndarray,
        curl_m: np.ndarray, r1_vecs: np.ndarray, out_blocks: np.ndarray,
        n_threads: int,
    ) -> None:
        """Evaluate 2D/3D real or complex scalar List-2 skeleton blocks."""
        np_i, rp, sp, d = int(n_pairs), int(r_pad), int(s_pad), int(dim)
        if np_i <= 0 or rp <= 0 or sp <= 0:
            return
        is_c = bool(np.iscomplexobj(out_blocks))
        dt, n_box, chunk = _dtype_for(is_c), skel_coords.size // (sp * d), min(np_i,
            _CHUNK_PAIRS)
        use_sl = (abs(gamma) > 0.0) or (int(use_hyper) != 0)
        self._run_pair_chunks(
            _stage_name("eval_list2_scalar", is_c), np_i, chunk, n_threads,
            "pair_start",
            dim=d, family_code=int(family_code), param=float(param),
            a_inv=_pad_ainv9(a_inv),
            aniso_pref=float(aniso_pref), k_tbl=OMG_BESSEL_K_TABLE,
            beta=_scalar_val(beta, is_c), gamma=_scalar_val(gamma, is_c),
            use_hyper=int(use_hyper), r1_n_comp=int(r1_n_comp),
            r1_alpha=float(r1_alpha),
            has_rev_pair=int(has_rev_pair), tgt_idx=tgt_idx[:np_i],
            src_idx=src_idx[:np_i],
            rev_pair_idx=(
                rev_pair_idx[:np_i]
                if (int(has_rev_pair) != 0 and rev_pair_idx.size >= np_i)
                else tgt_idx[:np_i]
            ),
            skel_coords=skel_coords.reshape(n_box, sp, d),
            mono_tgt=mono_tgt.reshape(n_box, rp, sp),
            mono_src=np.ascontiguousarray(mono_src, dtype=dt).reshape(n_box, rp, sp),
            dip_src=np.ascontiguousarray(dip_src.ravel(), dtype=dt),
            curl_m=np.ascontiguousarray(curl_m.ravel(), dtype=dt),
            r1_vecs=r1_vecs.ravel(),
            k_sl_ws=np.empty(max(1, chunk * sp * sp if use_sl else 1), dtype=dt),
            dl_f_ws=np.empty(max(1, chunk * sp * sp if abs(beta) > 0.0 else 1),
            dtype=dt),
            tr_ws=np.empty(max(1, chunk * sp), dtype=dt),
            out_blocks=out_blocks.reshape(np_i, rp, rp),
        )

    def mg_eval_list2_vec_f64(
        self, vec_family: int, mu: float, nu: float, beta: float, gamma: float,
        use_vec_m: int, r1_n_comp: int, r1_alpha: float, n_pairs: int,
        r_vec: int, r_sc: int, s_pad: int, tgt_idx: np.ndarray, src_idx: np.ndarray,
        skel_coords: np.ndarray, mono_sc_tgt: np.ndarray, mono_sc_src: np.ndarray,
        dip_sc_src: np.ndarray, vec_mono_tgt: np.ndarray, vec_mono_src: np.ndarray,
        r1_vecs: np.ndarray, out_blocks: np.ndarray, n_threads: int, *, dim: int = 3,
    ) -> None:
        """Evaluate 2D/3D vector List-2 skeleton interaction blocks via LIR."""
        np_i, rv, rs, sp, d = int(n_pairs), int(r_vec), int(r_sc), int(s_pad), int(
            dim)
        if np_i <= 0 or rv <= 0 or sp <= 0:
            return
        n_box, chunk = skel_coords.size // (sp * d), min(np_i, _CHUNK_PAIRS)
        use_sl, use_dl = gamma != 0.0, beta != 0.0
        tmp_sz = chunk * sp * rv if (use_sl and int(use_vec_m) != 0) else (chunk
            * sp if use_sl else 1)
        self._run_pair_chunks(
            "eval_list2_vec", np_i, chunk, n_threads, "pair_start",
            dim=d, vec_family=int(vec_family), mu=float(mu), nu=float(nu),
            beta=float(beta), gamma=float(gamma), use_vec_m=int(use_vec_m),
            r1_n_comp=int(r1_n_comp), r1_alpha=float(r1_alpha),
            tgt_idx=tgt_idx[:np_i],
            src_idx=src_idx[:np_i], skel_coords=skel_coords.reshape(n_box, sp, d),
            mono_sc_tgt=mono_sc_tgt.reshape(n_box, rs, sp),
            mono_sc_src=mono_sc_src.reshape(n_box, rs, sp),
            dip_sc_src=dip_sc_src.ravel(),
            vec_mono_tgt=vec_mono_tgt.ravel(), vec_mono_src=vec_mono_src.ravel(),
            r1_vecs=r1_vecs.ravel(),
            k_sl_ws=np.empty(max(1, chunk * sp * sp * d * d if use_sl else 1)),
            tmp_ws=np.empty(max(1, tmp_sz)),
            g_dl_ws=np.empty(max(1, chunk * d * d * sp * rs if use_dl else 1)),
            out_blocks=out_blocks.reshape(np_i, rv, rv),
        )

    def mg_project_leaf_list1(
        self, dim: int, family_code: int, param: float, alpha: complex | float,
        beta: complex | float, gamma: complex | float, use_weight_scaling: int,
        a_inv: np.ndarray, aniso_pref: float, n_pairs: int, r_pad: int,
        list1_tgt: np.ndarray, list1_src: np.ndarray, leaf_starts: np.ndarray,
        leaf_ends: np.ndarray, xyz_p: np.ndarray, has_nrm: int, nrm_p: np.ndarray,
        w_p: np.ndarray, sw_p: np.ndarray, isw_p: np.ndarray, q_flat: np.ndarray,
        q_offsets: np.ndarray, leaf_ranks: np.ndarray, has_delta_csr: int,
        d_indptr: np.ndarray, d_indices: np.ndarray, d_data: np.ndarray,
        has_diag_out: int, diag_offsets: np.ndarray, diag_out: np.ndarray,
        store_fine_l1: int, fine_l1_offsets: np.ndarray, fine_l1_out: np.ndarray,
        list1_out: np.ndarray, n_threads: int,
    ) -> int:
        """Assemble & project 2D/3D real or complex scalar leaf List-1 blocks."""
        np_i, rp, d = int(n_pairs), int(r_pad), int(dim)
        if np_i <= 0 or rp <= 0:
            return 0
        is_c = bool(np.iscomplexobj(list1_out))
        dt, n_nodes = _dtype_for(is_c), w_p.size
        xyz_2d = np.ascontiguousarray(xyz_p, dtype=np.float64).reshape(n_nodes, d)
        max_ns, chunk = max(1, int(np.max(leaf_ends - leaf_starts))), min(np_i,
            _CHUNK_SCALAR_PAIRS)
        self._run_pair_chunks(
            _stage_name("project_leaf_list1", is_c), np_i, chunk, n_threads,
            "pair_start",
            dim=d, family_code=int(family_code), param=float(param),
            alpha=_scalar_val(alpha, is_c), beta=_scalar_val(beta, is_c),
            gamma=_scalar_val(gamma, is_c),
            use_weight_scaling=int(use_weight_scaling),
            a_inv=_pad_ainv9(a_inv), aniso_pref=float(aniso_pref),
            k_tbl=OMG_BESSEL_K_TABLE,
            has_nrm=int(has_nrm), has_delta_csr=int(has_delta_csr),
            has_diag_out=int(has_diag_out), store_fine_l1=int(store_fine_l1),
            max_ns=max_ns, list1_tgt=list1_tgt[:np_i], list1_src=list1_src[:np_i],
            leaf_starts=leaf_starts, leaf_ends=leaf_ends, xyz_p=xyz_2d,
            nrm_p=(
                np.ascontiguousarray(nrm_p, dtype=np.float64).reshape(n_nodes, d)
                if (int(has_nrm) != 0 and nrm_p.size == n_nodes * d)
                else xyz_2d
            ),
            w_p=w_p, sw_p=sw_p if sw_p.size == n_nodes else w_p,
            isw_p=isw_p if isw_p.size == n_nodes else w_p,
            q_flat=q_flat.ravel(), q_offsets=q_offsets, leaf_ranks=leaf_ranks,
            d_indptr=d_indptr,
            d_indices=d_indices if d_indices.size > 0 else np.zeros(1,
            dtype=np.int32),
            d_data=np.ascontiguousarray(d_data,
            dtype=dt) if d_data.size > 0 else np.zeros(1, dtype=dt),
            diag_offsets=diag_offsets
            if (int(has_diag_out) != 0 and diag_offsets.size >= leaf_starts.size)
            else leaf_starts,
            diag_out=diag_out.ravel() if int(has_diag_out) != 0 else np.zeros(1,
            dtype=dt),
            fine_l1_offsets=fine_l1_offsets[:np_i]
            if (int(store_fine_l1) != 0 and fine_l1_offsets.size >= np_i)
            else list1_tgt[:np_i],
            fine_l1_out=fine_l1_out.ravel() if int(store_fine_l1) != 0
            else np.zeros(1, dtype=dt),
            mrow_ws=np.empty(chunk * max_ns, dtype=dt),
            trow_ws=np.empty(chunk * rp, dtype=dt),
            list1_out=list1_out.reshape(np_i, rp, rp),
        )
        return 0

    def mg_project_vec_leaf_list1_f64(
        self, vec_family: int, mu: float, nu: float, alpha: float, beta: float,
        gamma: float, rank1_alpha: float, use_weight_scaling: int, n_pairs: int,
        r_pad: int, list1_tgt: np.ndarray, list1_src: np.ndarray,
        leaf_starts: np.ndarray, leaf_ends: np.ndarray, xyz_p: np.ndarray,
        nrm_p: np.ndarray, w_p: np.ndarray, sw_p: np.ndarray, isw_p: np.ndarray,
        q_flat: np.ndarray, q_offsets: np.ndarray, leaf_ranks: np.ndarray,
        has_delta_csr: int, d_indptr: np.ndarray, d_indices: np.ndarray,
        d_data: np.ndarray, has_diag_out: int, diag_offsets: np.ndarray,
        diag_out: np.ndarray, store_fine_l1: int, fine_l1_offsets: np.ndarray,
        fine_l1_out: np.ndarray, list1_out: np.ndarray, n_threads: int,
        *, dim: int = 3,
    ) -> int:
        """Assemble & project 2D/3D vector leaf List-1 blocks via Loopty LIR."""
        np_i, rp, d = int(n_pairs), int(r_pad), int(dim)
        if np_i <= 0 or rp <= 0:
            return 0
        n_nodes = w_p.size
        max_nsd, chunk = max(d, d * int(np.max(leaf_ends - leaf_starts))), min(np_i,
            _CHUNK_PAIRS)
        self._run_pair_chunks(
            "project_vec_leaf_list1", np_i, chunk, n_threads, "pair_start",
            dim=d, vec_family=int(vec_family), mu=float(mu), nu=float(nu),
            alpha=float(alpha), beta=float(beta), gamma=float(gamma),
            rank1_alpha=float(rank1_alpha),
            use_weight_scaling=int(use_weight_scaling),
            has_delta_csr=int(has_delta_csr), has_diag_out=int(has_diag_out),
            store_fine_l1=int(store_fine_l1), max_nsd=max_nsd,
            list1_tgt=list1_tgt[:np_i], list1_src=list1_src[:np_i],
            leaf_starts=leaf_starts, leaf_ends=leaf_ends,
            xyz_p=xyz_p.reshape(n_nodes, d), nrm_p=nrm_p.reshape(n_nodes, d),
            w_p=w_p, sw_p=sw_p if sw_p.size == n_nodes else w_p,
            isw_p=isw_p if isw_p.size == n_nodes else w_p,
            q_flat=q_flat.ravel(), q_offsets=q_offsets, leaf_ranks=leaf_ranks,
            d_indptr=d_indptr,
            d_indices=d_indices if d_indices.size > 0 else np.zeros(1,
            dtype=np.int32),
            d_data=d_data if d_data.size > 0 else np.zeros(1, dtype=np.float64),
            diag_offsets=diag_offsets
            if (int(has_diag_out) != 0 and diag_offsets.size >= leaf_starts.size)
            else leaf_starts,
            diag_out=diag_out.ravel() if int(has_diag_out) != 0 else np.zeros(1),
            fine_l1_offsets=fine_l1_offsets[:np_i]
            if (int(store_fine_l1) != 0 and fine_l1_offsets.size >= np_i)
            else list1_tgt[:np_i],
            fine_l1_out=fine_l1_out.ravel() if int(store_fine_l1) != 0
            else np.zeros(1),
            mrow_ws=np.empty(chunk * d * max_nsd), trow_ws=np.empty(chunk * d * rp),
            list1_out=list1_out.reshape(np_i, rp, rp),
        )
        return 0

    def mg_project_maue_leaf_list1_f64(
        self, n_pairs: int, r_pad: int, list1_tgt: np.ndarray, list1_src: np.ndarray,
        has_rev_pair: int, rev_pair_idx: np.ndarray, leaf_ranks: np.ndarray,
        leaf_starts: np.ndarray, leaf_ends: np.ndarray, aq_starts: np.ndarray,
        aq_ends: np.ndarray, aq_xyz: np.ndarray, cproj_offsets: np.ndarray,
        cproj0: np.ndarray, cproj1: np.ndarray, cproj2: np.ndarray,
        has_delta_csr: int, d_indptr: np.ndarray, d_indices: np.ndarray,
        d_data: np.ndarray, q_flat: np.ndarray, q_offsets: np.ndarray,
        r1_n_comp: int, stab_alpha: float, sv_proj_flat: np.ndarray,
        sv_proj_offsets: np.ndarray, list1_out: np.ndarray, n_threads: int,
    ) -> None:
        """Assemble & project hypersingular Maue leaf List-1 blocks via LIR."""
        np_i, rp = int(n_pairs), int(r_pad)
        if np_i <= 0 or rp <= 0:
            return
        chunk = min(np_i, _CHUNK_SCALAR_PAIRS)
        self._run_pair_chunks(
            "project_maue_leaf_list1", np_i, chunk, n_threads, "pair_start",
            has_rev_pair=int(has_rev_pair), has_delta_csr=int(has_delta_csr),
            r1_n_comp=int(r1_n_comp), stab_alpha=float(stab_alpha),
            list1_tgt=list1_tgt[:np_i], list1_src=list1_src[:np_i],
            rev_pair_idx=rev_pair_idx[:np_i]
            if (int(has_rev_pair) != 0 and rev_pair_idx.size >= np_i)
            else list1_tgt[:np_i],
            leaf_ranks=leaf_ranks, leaf_starts=leaf_starts, leaf_ends=leaf_ends,
            aq_starts=aq_starts, aq_ends=aq_ends,
            aq_xyz=aq_xyz.reshape(aq_xyz.size // 3, 3),
            cproj_offsets=cproj_offsets, cproj0=cproj0.ravel(),
            cproj1=cproj1.ravel(),
            cproj2=cproj2.ravel(), d_indptr=d_indptr, d_indices=d_indices,
            d_data=d_data,
            q_flat=q_flat.ravel(), q_offsets=q_offsets,
            sv_proj_flat=sv_proj_flat.ravel(),
            sv_proj_offsets=sv_proj_offsets
            if (int(r1_n_comp) > 0 and sv_proj_offsets.size >= leaf_starts.size)
            else leaf_starts,
            tr_ws=np.empty(max(1, chunk * 3 * rp)),
            list1_out=list1_out.reshape(np_i, rp, rp),
        )

    def mg_project_maue_leaf_diag_sparse_f64(
        self, n_leaves: int, leaf_starts: np.ndarray, leaf_ends: np.ndarray,
        aq_starts: np.ndarray, aq_ends: np.ndarray, aq_xyz: np.ndarray,
        c_row_ptr: np.ndarray, c_col_idx: np.ndarray, c_v0: np.ndarray,
        c_v1: np.ndarray, c_v2: np.ndarray, has_delta_csr: int,
        d_indptr: np.ndarray, d_indices: np.ndarray, d_data: np.ndarray,
        r1_n_comp: int, stab_alpha: float, sv_leaf_flat: np.ndarray,
        sv_leaf_offsets: np.ndarray, diag_offsets: np.ndarray,
        diag_out: np.ndarray, n_threads: int,
    ) -> None:
        """Assemble symmetric sparse-curl Maue leaf diagonal blocks via LIR."""
        nl = int(n_leaves)
        if nl <= 0:
            return
        max_nb, chunk = max(1,
            int(np.max(leaf_ends[:nl] - leaf_starts[:nl]))), min(nl, _CHUNK_PAIRS)
        self._run_pair_chunks(
            "project_maue_leaf_diag_sparse", nl, chunk, n_threads, "leaf_start",
            has_delta_csr=int(has_delta_csr), r1_n_comp=int(r1_n_comp),
            stab_alpha=float(stab_alpha), max_nb=max_nb,
            leaf_starts=leaf_starts[:nl],
            leaf_ends=leaf_ends[:nl], aq_starts=aq_starts[:nl], aq_ends=aq_ends[:nl],
            aq_xyz=aq_xyz.reshape(aq_xyz.size // 3, 3), c_row_ptr=c_row_ptr,
            c_col_idx=c_col_idx, c_v0=c_v0, c_v1=c_v1, c_v2=c_v2, d_indptr=d_indptr,
            d_indices=d_indices, d_data=d_data, sv_leaf_flat=sv_leaf_flat.ravel(),
            sv_leaf_offsets=sv_leaf_offsets[:nl]
            if (int(r1_n_comp) > 0 and sv_leaf_offsets.size >= nl)
            else leaf_starts[:nl],
            diag_offsets=diag_offsets[:nl], acc_ws=np.empty(chunk * 3 * max_nb),
            diag_out=diag_out.ravel(),
        )

    def mg_batch_invert_blocks_f64(
        self, n_blocks: int, sizes: np.ndarray, offsets: np.ndarray,
        in_blocks: np.ndarray, out_inv: np.ndarray, status_flags: np.ndarray,
        symmetrize: int, n_threads: int,
    ) -> None:
        """Invert dense real or complex blocks via ``loopty.linalg`` or LIR."""
        nb = int(n_blocks)
        if nb <= 0:
            return
        is_c = bool(np.iscomplexobj(in_blocks) or np.iscomplexobj(out_inv))
        dt, sz_v, sym = _dtype_for(is_c), sizes[:nb], int(symmetrize) != 0
        min_k, max_k = int(np.min(sz_v)), int(np.max(sz_v))
        if (
            min_k == max_k and 1 <= min_k <= _SMALL_LINALG_MAX_K
            and np.array_equal(offsets[:nb],
            np.arange(nb, dtype=np.int64) * (min_k * min_k))
        ):
            k = min_k
            a_3d = in_blocks[: nb * k * k].reshape(nb, k, k)
            a_work = np.ascontiguousarray(
                0.5 * (a_3d + np.swapaxes(a_3d, 1, 2)) if sym else a_3d, dtype=dt
            )
            out_3d, info = out_inv[: nb * k * k].reshape(nb, k, k), np.zeros(nb,
                dtype=np.int64)
            with _thread_scope(int(n_threads)):
                if sym and not is_c:
                    compiled_small_cholesky_inv(k)(
                        A=a_work, b=np.broadcast_to(np.eye(k), (nb, k, k)).copy(),
                        out=out_3d, info=info,
                    )
                    bad = np.nonzero(info != 0)[0]
                    if bad.size > 0:
                        sub_a = np.ascontiguousarray(a_work[bad])
                        sub_o, sub_i = np.empty_like(sub_a), np.zeros(bad.size,
                            dtype=np.int64)
                        compiled_small_inv(k, dt.str)(A=sub_a, out=sub_o, info=sub_i)
                        out_3d[bad], info[bad] = sub_o, sub_i
                else:
                    compiled_small_inv(k, dt.str)(A=a_work, out=out_3d, info=info)
            if sym:
                out_3d[:] = 0.5 * (out_3d + np.swapaxes(out_3d, 1, 2))
            status_flags[:nb] = np.where(
                (info == 0) & np.all(np.isfinite(out_3d), axis=(1, 2)), 0, 1
            ).astype(np.int32)
            return

        sz_p = np.maximum(sz_v, 0)
        nn_p = sz_p * sz_p
        fn = self._bundle[_stage_name("batch_invert_blocks", is_c)]
        with _thread_scope(int(n_threads)):
            for b0, b1 in _iter_cost_chunks(nn_p, 1024 * 1024):
                fn(
                    blk_start=b0, n_chunk=b1 - b0, blk_sizes=sz_v,
                    offsets=offsets[:nb],
                    ws_offsets=_chunk_ws_offsets(nn_p, b0, b1),
                    ws_piv_offsets=_chunk_ws_offsets(sz_p, b0, b1),
                    in_blocks=in_blocks.ravel(),
                    lu_work=np.empty(max(1, int(np.sum(nn_p[b0:b1]))), dtype=dt),
                    piv_work=np.empty(max(1, int(np.sum(sz_p[b0:b1]))),
                    dtype=np.int64),
                    out_inv=out_inv.ravel(), status_flags=status_flags[:nb],
                    symmetrize=int(symmetrize),
                )

    def mg_batch_ras_own_rows_f64(
        self, n_patches: int, sizes: np.ndarray, own_starts: np.ndarray,
        own_ends: np.ndarray, in_offsets: np.ndarray, out_offsets: np.ndarray,
        in_mats: np.ndarray, out_rows: np.ndarray, status_flags: np.ndarray,
        n_threads: int,
    ) -> None:
        """Compute real/complex ``inv(A)[o0:o1, :]`` via ``small_lu_solve``/LIR."""
        np_i = int(n_patches)
        if np_i <= 0:
            return
        is_c = bool(np.iscomplexobj(in_mats) or np.iscomplexobj(out_rows))
        dt, sz_v, os_v, oe_v = _dtype_for(is_c), sizes[:np_i], own_starts[
            :np_i], own_ends[:np_i]
        n_owns = oe_v - os_v
        min_n, max_n, min_o, max_o = (
            int(np.min(sz_v)), int(np.max(sz_v)), int(np.min(n_owns)),
            int(np.max(n_owns))
        )
        if (
            min_n == max_n and min_o == max_o
            and 1 <= min_n <= _SMALL_LINALG_MAX_K
            and 1 <= min_o <= _SMALL_RAS_MAX_OWN
            and np.array_equal(in_offsets[:np_i],
            np.arange(np_i, dtype=np.int64) * (min_n * min_n))
            and np.array_equal(out_offsets[:np_i],
            np.arange(np_i, dtype=np.int64) * (min_o * min_n))
        ):
            n, no = min_n, min_o
            a_t = np.ascontiguousarray(
                np.swapaxes(in_mats[: np_i * n * n].reshape(np_i, n, n), 1, 2),
                dtype=dt
            )
            rhs = np.zeros((np_i, n, no), dtype=dt)
            rhs[np.arange(np_i)[:, None], os_v[:, None] + np.arange(no)[None, :],
                np.arange(no)[None, :]] = 1.0
            sol, info = np.empty_like(rhs), np.zeros(np_i, dtype=np.int64)
            with _thread_scope(int(n_threads)):
                if no == 1:
                    compiled_small_lu_solve(n, 1, dt.str)(
                        A=a_t, b=rhs[:, :, 0].copy(), out=sol[:, :, 0], info=info
                    )
                else:
                    compiled_small_lu_solve(n, no, dt.str)(A=a_t, b=rhs, out=sol,
                        info=info)
            out_3d = out_rows[: np_i * no * n].reshape(np_i, no, n)
            out_3d[:] = np.swapaxes(sol, 1, 2)
            status_flags[:np_i] = np.where(
                (info == 0) & np.all(np.isfinite(out_3d), axis=(1, 2)), 0, 1
            ).astype(np.int32)
            return

        sz_p, no_p = np.maximum(sz_v, 0), np.maximum(n_owns, 0)
        nn_p, nr_p = sz_p * sz_p, sz_p * no_p
        fn = self._bundle[_stage_name("batch_ras_own_rows", is_c)]
        with _thread_scope(int(n_threads)):
            for p0, p1 in _iter_cost_chunks(nn_p + nr_p, 1024 * 1024):
                fn(
                    blk_start=p0, n_chunk=p1 - p0, blk_sizes=sz_v, own_starts=os_v,
                    own_ends=oe_v, in_offsets=in_offsets[:np_i],
                    out_offsets=out_offsets[:np_i],
                    ws_in_offsets=_chunk_ws_offsets(nn_p, p0, p1),
                    ws_out_offsets=_chunk_ws_offsets(nr_p, p0, p1),
                    ws_piv_offsets=_chunk_ws_offsets(sz_p, p0, p1),
                    in_mats=in_mats.ravel(),
                    lu_work=np.empty(max(1, int(np.sum(nn_p[p0:p1]))), dtype=dt),
                    rhs_work=np.empty(max(1, int(np.sum(nr_p[p0:p1]))), dtype=dt),
                    piv_work=np.empty(max(1, int(np.sum(sz_p[p0:p1]))),
                    dtype=np.int64),
                    out_rows=out_rows.ravel(), status_flags=status_flags[:np_i],
                )

    def mg_batched_bounded_skel_id_f64(
        self, n_boxes: int, dim: int, s_deg: int, n_poly: int, multi_idx: np.ndarray,
        pts_starts: np.ndarray, pts_ends: np.ndarray, pts_xyz: np.ndarray,
        tol: float, max_entry: float, max_rank: int, s_pad_cap: int,
        out_ranks: np.ndarray, out_skel_idx: np.ndarray, interp_offsets: np.ndarray,
        out_interp: np.ndarray, out_max_entry: np.ndarray, n_threads: int,
    ) -> None:
        """Compute bounded-entry Strong-RRQR skeleton ID across boxes via LIR."""
        nb = int(n_boxes)
        if nb <= 0:
            if out_max_entry.size > 0:
                out_max_entry[0] = 0.0
            return
        dim_i, m = int(dim), max(1, int(n_poly))
        starts_all, ends_all = pts_starts[:nb], pts_ends[:nb]
        cnts = np.maximum(ends_all - starts_all, 0)
        mn_sizes = cnts * m
        pts_flat, mi_flat = pts_xyz.ravel(), multi_idx.ravel()
        out_skel_2d, out_box_max = out_skel_idx.reshape(nb,
            int(s_pad_cap)), np.zeros(nb)
        with _thread_scope(int(n_threads)):
            for b0, b1 in _iter_cost_chunks(32 * mn_sizes + 40 * cnts,
                8 * 1024 * 1024):
                c_s, c_e = starts_all[b0:b1], ends_all[b0:b1]
                ne = c_e > c_s
                has_p = bool(np.any(ne))
                base_p = int(np.min(c_s[ne])) if has_p else 0
                p_hi = int(np.max(c_e[ne])) if has_p else 0
                c_pts, c_mn = max(1, p_hi - base_p), max(1,
                    int(np.sum(mn_sizes[b0:b1])))
                self._bundle["batched_bounded_skel_id"](
                    dim=dim_i, s_deg=int(s_deg), n_poly=int(n_poly), tol=float(tol),
                    max_entry=float(max_entry), max_rank=int(max_rank),
                    multi_idx=mi_flat,
                    pts_starts=np.where(ne, c_s - base_p, 0).astype(starts_all.dtype,
                    copy=False),
                    pts_ends=np.where(ne, c_e - base_p, 0).astype(ends_all.dtype,
                    copy=False),
                    pts_xyz=(
                        pts_flat[base_p * dim_i : p_hi * dim_i]
                        if has_p and p_hi > base_p
                        else np.zeros(max(1, dim_i))
                    ),
                    mn_offsets=_chunk_ws_offsets(mn_sizes, b0, b1),
                    a0_ws=np.empty(c_mn), work_ws=np.empty(c_mn),
                    t_mat_ws=np.empty(c_mn), t_cand_ws=np.empty(c_mn),
                    cn2_ws=np.empty(c_pts), cn2_orig_ws=np.empty(c_pts),
                    piv_ws=np.empty(c_pts, dtype=np.int64),
                    piv_init_ws=np.empty(c_pts, dtype=np.int64),
                    cand_piv_ws=np.empty(c_pts, dtype=np.int64),
                    out_ranks=out_ranks[b0:b1], out_skel_idx=out_skel_2d[b0:b1],
                    interp_offsets=interp_offsets[b0:b1],
                    out_interp=out_interp.ravel(),
                    out_box_max=out_box_max[b0:b1],
                )
        if out_max_entry.size > 0:
            out_max_entry[0] = float(np.max(out_box_max))


def load_omg_bie_aot_helpers() -> OmgBieHelperLibrary | None:
    """Compile (once, disk-cached) and return the pure-Loopty OMG facade."""
    if _FACADE_STATE["initialized"]:
        return _FACADE_STATE["facade"]
    with _FACADE_LOCK:
        if _FACADE_STATE["initialized"]:
            return _FACADE_STATE["facade"]
        bundle = load_omg_bie_stage_bundle()
        _FACADE_STATE["facade"] = OmgBieHelperLibrary(
            bundle) if bundle is not None else None
        _FACADE_STATE["initialized"] = True
        return _FACADE_STATE["facade"]


def omg_bie_aot_helpers_available() -> bool:
    """Return ``True`` when the Loopty ``StageBundle`` OMG helpers load."""
    return load_omg_bie_aot_helpers() is not None
