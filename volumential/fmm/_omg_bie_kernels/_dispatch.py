# SPDX-License-Identifier: MIT
"""Single-``cc`` :class:`~loopty.StageBundle` compiler & OMG helper facade.

Compiles all 13 non-polyhedral Loopty ``v0.20.0`` kernels (CSR smoothers,
quadrature pair evaluators, List-2 skeleton projections, row-streaming leaf
List-1 / Maue projections, and variable-size batched LU / RAS / Strong-RRQR ID)
in **1 ``cc`` invocation** via :class:`~loopty.StageBundle`, dispatches uniform
small linear-algebra batches directly onto :mod:`loopty.linalg`
(``small_inv``, ``small_cholesky_solve``, ``small_lu_solve``), routes OpenMP
thread control to :func:`loopty.runtime.set_num_threads`, and delegates ONLY
the 2 irreducible data-structure builders (``mg_extract_leaf_curl_csr_f64``
and ``mg_batched_leaf_topo_bfs_i32``) to the bounded SHA-256 verified
:class:`~loopty.backends.aot.AOTExternalCModule`.
"""

from __future__ import annotations

import contextlib
import threading
from pathlib import Path
from typing import Any

import numpy as np
from loopty.runtime import set_num_threads as _loopty_set_num_threads

from volumential.fmm._omg_bie_kernels._bundle import (
    load_omg_bie_stage_bundle,
)
from volumential.fmm._omg_bie_kernels._ext_builders import (
    _load_omg_ext_c_lib,
)
from volumential.fmm._omg_bie_kernels._linalg_kernels import (
    compiled_small_cholesky_inv,
    compiled_small_inv,
    compiled_small_lu_solve,
)


_ZERO_AINV_9: np.ndarray = np.zeros(9, dtype=np.float64)
_CHUNK_PAIRS: int = 64
_CHUNK_SCALAR_PAIRS: int = 256
_SMALL_LINALG_MAX_K: int = 24
_SMALL_RAS_MAX_OWN: int = 12

_FACADE_LOCK = threading.Lock()
_FACADE_STATE: dict[str, Any] = {"initialized": False, "facade": None}


def _thread_scope(n_threads: int) -> Any:
    """Return a thread-count context manager when ``n_threads > 0``."""
    if n_threads > 0:
        return _loopty_set_num_threads(int(n_threads))
    return contextlib.nullcontext()


class OmgBieHelperLibrary:
    """Unified Loopty ``v0.20.0`` + bounded-AOT dispatch facade for OMG-BIE.

    Preserves 100% method-name and positional-argument compatibility with the
    former 22-function external C library while routing 20 functions to checked
    Loopty ``v0.20.0`` kernels, :mod:`loopty.linalg`, and
    :func:`loopty.runtime.set_num_threads`, leaving only the 2 irreducible
    data-structure builders in the SHA-256 verified ``AOTExternalCModule``.
    """

    def __init__(self, bundle: Any, ext_lib: Any) -> None:
        """Bind compiled Loopty ``StageBundle`` and bounded external C library."""
        self._bundle = bundle
        self._ext_lib = ext_lib

    @property
    def path(self) -> Path:
        """Return shared-library path of the bounded AOT external C module."""
        return Path(self._ext_lib.path)

    @property
    def manifest(self) -> Any:
        """Return SHA-256 verified manifest of the bounded AOT external C module."""
        return self._ext_lib.manifest

    @property
    def stage_bundle(self) -> Any:
        """Return the compiled Loopty ``StageBundle`` handle."""
        return self._bundle

    # -- OpenMP thread control (loopty.runtime.set_num_threads) ---------------

    def mg_set_omp_threads(self, n_threads: int) -> None:
        """Configure OpenMP threads via :func:`loopty.runtime.set_num_threads`."""
        if n_threads > 0:
            _loopty_set_num_threads(int(n_threads))

    # -- Irreducible data-structure builders (bounded AOTExternalCModule) -----

    def mg_extract_leaf_curl_csr_f64(self, *args: Any) -> Any:
        """Invoke bounded AOT heapsort-merge leaf curl CSR builder."""
        n_threads = int(args[-1]) if args else 0
        with _thread_scope(n_threads):
            return self._ext_lib.mg_extract_leaf_curl_csr_f64(*args)

    def mg_batched_leaf_topo_bfs_i32(self, *args: Any) -> Any:
        """Invoke bounded AOT batched leaf topological BFS sheet partitioner."""
        return self._ext_lib.mg_batched_leaf_topo_bfs_i32(*args)

    # -- CSR sweeps, smoothers, SpMM, and block norms -------------------------

    def mg_csr_gs_sweep_f64(
        self,
        n: int,
        indptr: np.ndarray,
        indices: np.ndarray,
        data: np.ndarray,
        diag_inv: np.ndarray,
        omega: float,
        direction: int,
        rhs: np.ndarray,
        u: np.ndarray,
    ) -> None:
        """Apply sequential CSR Gauss--Seidel sweep via checked Loopty LIR."""
        n_i = int(n)
        if n_i <= 0:
            return
        ip = np.ascontiguousarray(indptr[: n_i + 1], dtype=np.int32)
        nnz = int(ip[-1])
        ix = np.ascontiguousarray(indices[: max(nnz, 0)], dtype=np.int32)
        dt = np.ascontiguousarray(data[: max(nnz, 0)], dtype=np.float64)
        self._bundle["csr_gs_sweep"](
            indptr=ip,
            indices=ix,
            data=dt,
            diag_inv=diag_inv[:n_i],
            omega=float(omega),
            direction=int(direction),
            rhs=rhs[:n_i],
            u=u[:n_i],
        )

    def mg_apply_vertex_sheet_block_f64(
        self,
        n_verts: int,
        n_unsplit: int,
        unsplit_idx: np.ndarray,
        unsplit_diag_inv: np.ndarray,
        n_split: int,
        split_grp_offsets: np.ndarray,
        split_grp_vids: np.ndarray,
        split_inv_offsets: np.ndarray,
        split_inv_data: np.ndarray,
        omega: float,
        rhs: np.ndarray,
        out: np.ndarray,
    ) -> None:
        """Apply damped vertex-sheet block smoother via checked Loopty LIR."""
        nv = int(n_verts)
        if nv <= 0:
            return
        nu = int(n_unsplit)
        ns = int(n_split)
        u_idx = (
            unsplit_idx[:nu] if nu > 0 else np.zeros(0, dtype=np.int32)
        )
        u_inv = (
            unsplit_diag_inv[:nu] if nu > 0 else np.zeros(0, dtype=np.float64)
        )
        sg_off = (
            split_grp_offsets[: ns + 1]
            if ns > 0
            else np.zeros(1, dtype=np.int32)
        )
        si_off = (
            split_inv_offsets[:ns] if ns > 0 else np.zeros(0, dtype=np.int64)
        )
        self._bundle["vertex_sheet_block"](
            unsplit_idx=u_idx,
            unsplit_diag_inv=u_inv,
            split_grp_offsets=sg_off,
            split_grp_vids=split_grp_vids,
            split_inv_offsets=si_off,
            split_inv_data=split_inv_data,
            omega=float(omega),
            rhs=rhs[:nv],
            out=out[:nv],
        )

    def mg_apply_leaf_block_jacobi_f64(
        self,
        n_leaves: int,
        starts: np.ndarray,
        ends: np.ndarray,
        inv_offsets: np.ndarray,
        inv_data: np.ndarray,
        omega: float,
        rhs: np.ndarray,
        out: np.ndarray,
        n_threads: int,
    ) -> None:
        """Apply variable-size leaf block-Jacobi smoother via Loopty LIR."""
        nl = int(n_leaves)
        if nl <= 0:
            return
        with _thread_scope(int(n_threads)):
            self._bundle["leaf_block_jacobi"](
                starts=starts[:nl],
                ends=ends[:nl],
                inv_offsets=inv_offsets[:nl],
                inv_data=inv_data,
                omega=float(omega),
                rhs=rhs,
                out=out,
            )

    def mg_apply_leaf_ras_f64(
        self,
        n_leaves: int,
        starts: np.ndarray,
        ends: np.ndarray,
        is_coupled: np.ndarray,
        d0_inv_offsets: np.ndarray,
        d0_inv_data: np.ndarray,
        patch_idx_offsets: np.ndarray,
        patch_idx_data: np.ndarray,
        patch_inv_offsets: np.ndarray,
        patch_inv_data: np.ndarray,
        omega: float,
        rhs: np.ndarray,
        out: np.ndarray,
        n_threads: int,
    ) -> None:
        """Apply variable-size leaf RAS smoother via checked Loopty LIR."""
        nl = int(n_leaves)
        if nl <= 0:
            return
        with _thread_scope(int(n_threads)):
            self._bundle["leaf_ras"](
                starts=starts[:nl],
                ends=ends[:nl],
                is_coupled=is_coupled[:nl],
                d0_inv_offsets=d0_inv_offsets[:nl],
                d0_inv_data=d0_inv_data,
                patch_idx_offsets=patch_idx_offsets[: nl + 1],
                patch_idx_data=patch_idx_data,
                patch_inv_offsets=patch_inv_offsets[:nl],
                patch_inv_data=patch_inv_data,
                omega=float(omega),
                rhs=rhs,
                out=out,
            )

    def mg_leaf_curl_spmm_f64(
        self,
        n_leaves: int,
        aq_starts: np.ndarray,
        aq_ends: np.ndarray,
        c_row_ptr: np.ndarray,
        c_col_idx: np.ndarray,
        c_v0: np.ndarray,
        c_v1: np.ndarray,
        c_v2: np.ndarray,
        leaf_ranks: np.ndarray,
        q_offsets: np.ndarray,
        q_flat: np.ndarray,
        cproj_offsets: np.ndarray,
        cp0_out: np.ndarray,
        cp1_out: np.ndarray,
        cp2_out: np.ndarray,
        n_threads: int,
    ) -> None:
        """Apply batched leaf curl SpMM via checked Loopty LIR."""
        nl = int(n_leaves)
        if nl <= 0:
            return
        with _thread_scope(int(n_threads)):
            self._bundle["leaf_curl_spmm_batched"](
                aq_starts=aq_starts[:nl],
                aq_ends=aq_ends[:nl],
                c_row_ptr=c_row_ptr,
                c_col_idx=c_col_idx,
                c_v0=c_v0,
                c_v1=c_v1,
                c_v2=c_v2,
                leaf_ranks=leaf_ranks[:nl],
                q_offsets=q_offsets[:nl],
                q_flat=q_flat,
                cproj_offsets=cproj_offsets[:nl],
                cp0_out=cp0_out,
                cp1_out=cp1_out,
                cp2_out=cp2_out,
            )

    def mg_compute_block_norms_f64(
        self,
        n_blocks: int,
        nrows: np.ndarray,
        ncols: np.ndarray,
        offsets: np.ndarray,
        data: np.ndarray,
        norm_mode: int,
        out_norms: np.ndarray,
        n_threads: int,
    ) -> None:
        """Compute Frobenius or power-iteration spectral block norms via LIR."""
        nb = int(n_blocks)
        if nb <= 0:
            return
        nr = nrows[:nb]
        nc = ncols[:nb]
        if int(norm_mode) == 0:
            v_offs = np.zeros(nb, dtype=np.int64)
            w_offs = np.zeros(nb, dtype=np.int64)
            work_v = np.zeros(1, dtype=np.float64)
            work_w = np.zeros(1, dtype=np.float64)
        else:
            nr_p = np.maximum(nr, 0)
            nc_p = np.maximum(nc, 0)
            v_offs = np.zeros(nb, dtype=np.int64)
            w_offs = np.zeros(nb, dtype=np.int64)
            if nb > 1:
                np.cumsum(nc_p[:-1], out=v_offs[1:])
                np.cumsum(nr_p[:-1], out=w_offs[1:])
            work_v = np.empty(max(1, int(np.sum(nc_p))), dtype=np.float64)
            work_w = np.empty(max(1, int(np.sum(nr_p))), dtype=np.float64)
        with _thread_scope(int(n_threads)):
            self._bundle["compute_block_norms"](
                nrows=nr,
                ncols=nc,
                offsets=offsets[:nb],
                data=data,
                norm_mode=int(norm_mode),
                v_offsets=v_offs,
                w_offsets=w_offs,
                work_v=work_v,
                work_w=work_w,
                out_norms=out_norms[:nb],
            )

    # -- Quadrature pair evaluators & List-2 skeleton projections -------------

    def mg_eval_tri_near_pairs_f64(
        self,
        family_code: int,
        param: float,
        beta: float,
        gamma: float,
        n_pairs: int,
        n_q: int,
        n_hi: int,
        pair_t: np.ndarray,
        pair_s: np.ndarray,
        tgt_xyz: np.ndarray,
        hi_xyz: np.ndarray,
        hi_nrm: np.ndarray,
        hi_wts: np.ndarray,
        l_hi: np.ndarray,
        out_blocks: np.ndarray,
        n_threads: int,
    ) -> None:
        """Evaluate scalar near-singular triangle pairs via checked Loopty LIR."""
        np_i = int(n_pairs)
        nq = int(n_q)
        nh = int(n_hi)
        if np_i <= 0 or nq <= 0 or nh <= 0:
            return
        n_tri_t = tgt_xyz.size // (nq * 3)
        n_tri_s = hi_xyz.size // (nh * 3)
        with _thread_scope(int(n_threads)):
            self._bundle["eval_tri_near_pairs"](
                family_code=int(family_code),
                param=float(param),
                beta=float(beta),
                gamma=float(gamma),
                pair_t=pair_t[:np_i],
                pair_s=pair_s[:np_i],
                tgt_xyz=tgt_xyz.reshape(n_tri_t, nq, 3),
                hi_xyz=hi_xyz.reshape(n_tri_s, nh, 3),
                hi_nrm=hi_nrm.reshape(n_tri_s, nh, 3),
                hi_wts=hi_wts.reshape(n_tri_s, nh),
                l_hi=l_hi.reshape(nh, nq),
                out_blocks=out_blocks.reshape(np_i, nq, nq),
            )

    def mg_eval_maue_pairs_f64(
        self,
        n_pairs: int,
        n_loc: int,
        n_qt: int,
        n_qs: int,
        pair_t: np.ndarray,
        pair_s: np.ndarray,
        t_xyz: np.ndarray,
        t_curl: np.ndarray,
        s_xyz: np.ndarray,
        s_curl: np.ndarray,
        out_blocks: np.ndarray,
        n_threads: int,
    ) -> None:
        """Evaluate hypersingular Maue triangle pairs via checked Loopty LIR."""
        np_i = int(n_pairs)
        nl = int(n_loc)
        nqt = int(n_qt)
        nqs = int(n_qs)
        if np_i <= 0 or nl <= 0 or nqt <= 0 or nqs <= 0:
            return
        nt_t = t_xyz.size // (nqt * 3)
        nt_s = s_xyz.size // (nqs * 3)
        with _thread_scope(int(n_threads)):
            self._bundle["eval_maue_pairs"](
                pair_t=pair_t[:np_i],
                pair_s=pair_s[:np_i],
                t_xyz=t_xyz.reshape(nt_t, nqt, 3),
                t_curl=t_curl.reshape(nt_t, nqt, nl, 3),
                s_xyz=s_xyz.reshape(nt_s, nqs, 3),
                s_curl=s_curl.reshape(nt_s, nqs, nl, 3),
                out_blocks=out_blocks.reshape(np_i, nl, nl),
            )

    def mg_eval_vec_tri_near_pairs_f64(
        self,
        vec_family: int,
        mu: float,
        nu: float,
        beta: float,
        gamma: float,
        n_pairs: int,
        n_q: int,
        n_hi: int,
        pair_t: np.ndarray,
        pair_s: np.ndarray,
        tgt_xyz: np.ndarray,
        hi_xyz: np.ndarray,
        hi_nrm: np.ndarray,
        hi_wts: np.ndarray,
        l_hi: np.ndarray,
        out_blocks: np.ndarray,
        n_threads: int,
    ) -> None:
        """Evaluate 3D Stokes/Navier vector triangle pairs via Loopty LIR."""
        np_i = int(n_pairs)
        nq = int(n_q)
        nh = int(n_hi)
        if np_i <= 0 or nq <= 0 or nh <= 0:
            return
        n_tri_t = tgt_xyz.size // (nq * 3)
        n_tri_s = hi_xyz.size // (nh * 3)
        with _thread_scope(int(n_threads)):
            self._bundle["eval_vec_tri_near_pairs"](
                vec_family=int(vec_family),
                mu=float(mu),
                nu=float(nu),
                beta=float(beta),
                gamma=float(gamma),
                pair_t=pair_t[:np_i],
                pair_s=pair_s[:np_i],
                tgt_xyz=tgt_xyz.reshape(n_tri_t, nq, 3),
                hi_xyz=hi_xyz.reshape(n_tri_s, nh, 3),
                hi_nrm=hi_nrm.reshape(n_tri_s, nh, 3),
                hi_wts=hi_wts.reshape(n_tri_s, nh),
                l_hi=l_hi.reshape(nh, nq),
                out_blocks=out_blocks.reshape(np_i, nq, 3, nq, 3),
            )

    def mg_eval_vec_leaf_pairs_f64(
        self,
        vec_family: int,
        mu: float,
        nu: float,
        beta: float,
        gamma: float,
        use_weight_scaling: int,
        r1_n_comp: int,
        r1_alpha: float,
        n_pairs: int,
        pair_tgt: np.ndarray,
        pair_src: np.ndarray,
        leaf_starts: np.ndarray,
        leaf_ends: np.ndarray,
        xyz_p: np.ndarray,
        nrm_p: np.ndarray,
        w_p: np.ndarray,
        sw_p: np.ndarray,
        isw_p: np.ndarray,
        r1_vecs_p: np.ndarray,
        n_fine_dofs: int,
        out_offsets: np.ndarray,
        out_flat: np.ndarray,
        n_threads: int,
    ) -> None:
        """Evaluate 3D Stokes/Navier vector leaf pairs via checked Loopty LIR."""
        np_i = int(n_pairs)
        if np_i <= 0:
            return
        n_nodes = w_p.size
        sw_use = sw_p if sw_p.size == n_nodes else w_p
        isw_use = isw_p if isw_p.size == n_nodes else w_p
        with _thread_scope(int(n_threads)):
            self._bundle["eval_vec_leaf_pairs"](
                vec_family=int(vec_family),
                mu=float(mu),
                nu=float(nu),
                beta=float(beta),
                gamma=float(gamma),
                use_weight_scaling=int(use_weight_scaling),
                r1_n_comp=int(r1_n_comp),
                r1_alpha=float(r1_alpha),
                pair_tgt=pair_tgt[:np_i],
                pair_src=pair_src[:np_i],
                leaf_starts=leaf_starts,
                leaf_ends=leaf_ends,
                xyz_p=xyz_p.reshape(n_nodes, 3),
                nrm_p=nrm_p.reshape(n_nodes, 3),
                w_p=w_p,
                sw_p=sw_use,
                isw_p=isw_use,
                r1_vecs_p=r1_vecs_p.ravel(),
                n_fine_dofs=int(n_fine_dofs),
                out_offsets=out_offsets[:np_i],
                out_flat=out_flat.ravel(),
            )

    def mg_eval_list2_scalar_f64(
        self,
        dim: int,
        family_code: int,
        param: float,
        a_inv: np.ndarray,
        aniso_pref: float,
        beta: float,
        gamma: float,
        use_hyper: int,
        r1_n_comp: int,
        r1_alpha: float,
        n_pairs: int,
        r_pad: int,
        s_pad: int,
        tgt_idx: np.ndarray,
        src_idx: np.ndarray,
        has_rev_pair: int,
        rev_pair_idx: np.ndarray,
        skel_coords: np.ndarray,
        mono_tgt: np.ndarray,
        mono_src: np.ndarray,
        dip_src: np.ndarray,
        curl_m: np.ndarray,
        r1_vecs: np.ndarray,
        out_blocks: np.ndarray,
        n_threads: int,
    ) -> None:
        """Evaluate scalar List-2 skeleton interaction blocks via Loopty LIR."""
        np_i = int(n_pairs)
        rp = int(r_pad)
        sp = int(s_pad)
        d = int(dim)
        if np_i <= 0 or rp <= 0 or sp <= 0:
            return
        n_box = skel_coords.size // (sp * d)
        a_inv_use = a_inv.ravel()[:9] if a_inv.size >= 9 else _ZERO_AINV_9
        rev_use = (
            rev_pair_idx[:np_i]
            if (int(has_rev_pair) != 0 and rev_pair_idx.size >= np_i)
            else tgt_idx[:np_i]
        )
        chunk = min(np_i, _CHUNK_PAIRS)
        use_sl = (gamma != 0.0) or (int(use_hyper) != 0)
        use_dl = beta != 0.0
        k_sl_ws = np.empty(
            max(1, chunk * sp * sp if use_sl else 1), dtype=np.float64
        )
        dl_f_ws = np.empty(
            max(1, chunk * sp * sp if use_dl else 1), dtype=np.float64
        )
        tr_ws = np.empty(max(1, chunk * sp), dtype=np.float64)
        sc_3d = skel_coords.reshape(n_box, sp, d)
        mt_3d = mono_tgt.reshape(n_box, rp, sp)
        ms_3d = mono_src.reshape(n_box, rp, sp)
        out_3d = out_blocks.reshape(np_i, rp, rp)
        dip_1d = dip_src.ravel()
        curl_1d = curl_m.ravel()
        r1_1d = r1_vecs.ravel()
        with _thread_scope(int(n_threads)):
            fn = self._bundle["eval_list2_scalar"]
            for p0 in range(0, np_i, chunk):
                nc = min(chunk, np_i - p0)
                fn(
                    dim=d,
                    family_code=int(family_code),
                    param=float(param),
                    a_inv=a_inv_use,
                    aniso_pref=float(aniso_pref),
                    beta=float(beta),
                    gamma=float(gamma),
                    use_hyper=int(use_hyper),
                    r1_n_comp=int(r1_n_comp),
                    r1_alpha=float(r1_alpha),
                    has_rev_pair=int(has_rev_pair),
                    pair_start=p0,
                    n_chunk=nc,
                    tgt_idx=tgt_idx[:np_i],
                    src_idx=src_idx[:np_i],
                    rev_pair_idx=rev_use,
                    skel_coords=sc_3d,
                    mono_tgt=mt_3d,
                    mono_src=ms_3d,
                    dip_src=dip_1d,
                    curl_m=curl_1d,
                    r1_vecs=r1_1d,
                    k_sl_ws=k_sl_ws,
                    dl_f_ws=dl_f_ws,
                    tr_ws=tr_ws,
                    out_blocks=out_3d,
                )

    def mg_eval_list2_vec_f64(
        self,
        vec_family: int,
        mu: float,
        nu: float,
        beta: float,
        gamma: float,
        use_vec_m: int,
        r1_n_comp: int,
        r1_alpha: float,
        n_pairs: int,
        r_vec: int,
        r_sc: int,
        s_pad: int,
        tgt_idx: np.ndarray,
        src_idx: np.ndarray,
        skel_coords: np.ndarray,
        mono_sc_tgt: np.ndarray,
        mono_sc_src: np.ndarray,
        dip_sc_src: np.ndarray,
        vec_mono_tgt: np.ndarray,
        vec_mono_src: np.ndarray,
        r1_vecs: np.ndarray,
        out_blocks: np.ndarray,
        n_threads: int,
    ) -> None:
        """Evaluate 3D vector List-2 skeleton interaction blocks via Loopty LIR."""
        np_i = int(n_pairs)
        rv = int(r_vec)
        rs = int(r_sc)
        sp = int(s_pad)
        if np_i <= 0 or rv <= 0 or sp <= 0:
            return
        n_box = skel_coords.size // (sp * 3)
        chunk = min(np_i, _CHUNK_PAIRS)
        use_sl = gamma != 0.0
        use_dl = beta != 0.0
        k_sl_ws = np.empty(
            max(1, chunk * sp * sp * 9 if use_sl else 1), dtype=np.float64
        )
        tmp_sz = (
            chunk * sp * rv
            if (use_sl and int(use_vec_m) != 0)
            else (chunk * sp if use_sl else 1)
        )
        tmp_ws = np.empty(max(1, tmp_sz), dtype=np.float64)
        g_dl_ws = np.empty(
            max(1, chunk * 9 * sp * rs if use_dl else 1), dtype=np.float64
        )
        sc_3d = skel_coords.reshape(n_box, sp, 3)
        mt_3d = mono_sc_tgt.reshape(n_box, rs, sp)
        ms_3d = mono_sc_src.reshape(n_box, rs, sp)
        out_3d = out_blocks.reshape(np_i, rv, rv)
        with _thread_scope(int(n_threads)):
            fn = self._bundle["eval_list2_vec"]
            for p0 in range(0, np_i, chunk):
                nc = min(chunk, np_i - p0)
                fn(
                    vec_family=int(vec_family),
                    mu=float(mu),
                    nu=float(nu),
                    beta=float(beta),
                    gamma=float(gamma),
                    use_vec_m=int(use_vec_m),
                    r1_n_comp=int(r1_n_comp),
                    r1_alpha=float(r1_alpha),
                    pair_start=p0,
                    n_chunk=nc,
                    tgt_idx=tgt_idx[:np_i],
                    src_idx=src_idx[:np_i],
                    skel_coords=sc_3d,
                    mono_sc_tgt=mt_3d,
                    mono_sc_src=ms_3d,
                    dip_sc_src=dip_sc_src.ravel(),
                    vec_mono_tgt=vec_mono_tgt.ravel(),
                    vec_mono_src=vec_mono_src.ravel(),
                    r1_vecs=r1_vecs.ravel(),
                    k_sl_ws=k_sl_ws,
                    tmp_ws=tmp_ws,
                    g_dl_ws=g_dl_ws,
                    out_blocks=out_3d,
                )

    # -- Row-streaming leaf List-1 & Maue Galerkin projections ----------------

    def mg_project_leaf_list1_f64(
        self,
        family_code: int,
        param: float,
        alpha: float,
        beta: float,
        gamma: float,
        use_weight_scaling: int,
        a_inv: np.ndarray,
        aniso_pref: float,
        n_pairs: int,
        r_pad: int,
        list1_tgt: np.ndarray,
        list1_src: np.ndarray,
        leaf_starts: np.ndarray,
        leaf_ends: np.ndarray,
        x_p: np.ndarray,
        y_p: np.ndarray,
        z_p: np.ndarray,
        has_nrm: int,
        nx_p: np.ndarray,
        ny_p: np.ndarray,
        nz_p: np.ndarray,
        w_p: np.ndarray,
        sw_p: np.ndarray,
        isw_p: np.ndarray,
        q_flat: np.ndarray,
        q_offsets: np.ndarray,
        leaf_ranks: np.ndarray,
        has_delta_csr: int,
        d_indptr: np.ndarray,
        d_indices: np.ndarray,
        d_data: np.ndarray,
        has_diag_out: int,
        diag_offsets: np.ndarray,
        diag_out: np.ndarray,
        store_fine_l1: int,
        fine_l1_offsets: np.ndarray,
        fine_l1_out: np.ndarray,
        list1_out: np.ndarray,
        n_threads: int,
    ) -> int:
        """Assemble & Galerkin-project scalar leaf List-1 blocks via LIR."""
        np_i = int(n_pairs)
        rp = int(r_pad)
        if np_i <= 0 or rp <= 0:
            return 0
        n_nodes = x_p.size
        a_inv_use = a_inv.ravel()[:9] if a_inv.size >= 9 else _ZERO_AINV_9
        nx_use = nx_p if (int(has_nrm) != 0 and nx_p.size == n_nodes) else x_p
        ny_use = ny_p if (int(has_nrm) != 0 and ny_p.size == n_nodes) else y_p
        nz_use = nz_p if (int(has_nrm) != 0 and nz_p.size == n_nodes) else z_p
        sw_use = sw_p if sw_p.size == n_nodes else w_p
        isw_use = isw_p if isw_p.size == n_nodes else w_p
        d_off_use = (
            diag_offsets
            if (int(has_diag_out) != 0 and diag_offsets.size >= leaf_starts.size)
            else leaf_starts
        )
        d_out_use = (
            diag_out.ravel()
            if int(has_diag_out) != 0
            else np.zeros(1, dtype=np.float64)
        )
        f_off_use = (
            fine_l1_offsets[:np_i]
            if (int(store_fine_l1) != 0 and fine_l1_offsets.size >= np_i)
            else list1_tgt[:np_i]
        )
        f_out_use = (
            fine_l1_out.ravel()
            if int(store_fine_l1) != 0
            else np.zeros(1, dtype=np.float64)
        )
        max_ns = max(1, int(np.max(leaf_ends - leaf_starts)))
        chunk = min(np_i, _CHUNK_SCALAR_PAIRS)
        mrow_ws = np.empty(chunk * max_ns, dtype=np.float64)
        trow_ws = np.empty(chunk * rp, dtype=np.float64)
        out_3d = list1_out.reshape(np_i, rp, rp)
        with _thread_scope(int(n_threads)):
            fn = self._bundle["project_leaf_list1"]
            for p0 in range(0, np_i, chunk):
                nc = min(chunk, np_i - p0)
                fn(
                    family_code=int(family_code),
                    param=float(param),
                    alpha=float(alpha),
                    beta=float(beta),
                    gamma=float(gamma),
                    use_weight_scaling=int(use_weight_scaling),
                    a_inv=a_inv_use,
                    aniso_pref=float(aniso_pref),
                    has_nrm=int(has_nrm),
                    has_delta_csr=int(has_delta_csr),
                    has_diag_out=int(has_diag_out),
                    store_fine_l1=int(store_fine_l1),
                    pair_start=p0,
                    n_chunk=nc,
                    max_ns=max_ns,
                    list1_tgt=list1_tgt[:np_i],
                    list1_src=list1_src[:np_i],
                    leaf_starts=leaf_starts,
                    leaf_ends=leaf_ends,
                    x_p=x_p,
                    y_p=y_p,
                    z_p=z_p,
                    nx_p=nx_use,
                    ny_p=ny_use,
                    nz_p=nz_use,
                    w_p=w_p,
                    sw_p=sw_use,
                    isw_p=isw_use,
                    q_flat=q_flat.ravel(),
                    q_offsets=q_offsets,
                    leaf_ranks=leaf_ranks,
                    d_indptr=d_indptr,
                    d_indices=d_indices,
                    d_data=d_data,
                    diag_offsets=d_off_use,
                    diag_out=d_out_use,
                    fine_l1_offsets=f_off_use,
                    fine_l1_out=f_out_use,
                    mrow_ws=mrow_ws,
                    trow_ws=trow_ws,
                    list1_out=out_3d,
                )
        return 0

    def mg_project_vec_leaf_list1_f64(
        self,
        vec_family: int,
        mu: float,
        nu: float,
        alpha: float,
        beta: float,
        gamma: float,
        rank1_alpha: float,
        use_weight_scaling: int,
        n_pairs: int,
        r_pad: int,
        list1_tgt: np.ndarray,
        list1_src: np.ndarray,
        leaf_starts: np.ndarray,
        leaf_ends: np.ndarray,
        xyz_p: np.ndarray,
        nrm_p: np.ndarray,
        w_p: np.ndarray,
        sw_p: np.ndarray,
        isw_p: np.ndarray,
        q_flat: np.ndarray,
        q_offsets: np.ndarray,
        leaf_ranks: np.ndarray,
        has_delta_csr: int,
        d_indptr: np.ndarray,
        d_indices: np.ndarray,
        d_data: np.ndarray,
        has_diag_out: int,
        diag_offsets: np.ndarray,
        diag_out: np.ndarray,
        store_fine_l1: int,
        fine_l1_offsets: np.ndarray,
        fine_l1_out: np.ndarray,
        list1_out: np.ndarray,
        n_threads: int,
    ) -> int:
        """Assemble & Galerkin-project 3D vector leaf List-1 blocks via LIR."""
        np_i = int(n_pairs)
        rp = int(r_pad)
        if np_i <= 0 or rp <= 0:
            return 0
        n_nodes = w_p.size
        sw_use = sw_p if sw_p.size == n_nodes else w_p
        isw_use = isw_p if isw_p.size == n_nodes else w_p
        d_off_use = (
            diag_offsets
            if (int(has_diag_out) != 0 and diag_offsets.size >= leaf_starts.size)
            else leaf_starts
        )
        d_out_use = (
            diag_out.ravel()
            if int(has_diag_out) != 0
            else np.zeros(1, dtype=np.float64)
        )
        f_off_use = (
            fine_l1_offsets[:np_i]
            if (int(store_fine_l1) != 0 and fine_l1_offsets.size >= np_i)
            else list1_tgt[:np_i]
        )
        f_out_use = (
            fine_l1_out.ravel()
            if int(store_fine_l1) != 0
            else np.zeros(1, dtype=np.float64)
        )
        max_ns3 = max(3, 3 * int(np.max(leaf_ends - leaf_starts)))
        chunk = min(np_i, _CHUNK_PAIRS)
        mrow_ws = np.empty(chunk * 3 * max_ns3, dtype=np.float64)
        trow_ws = np.empty(chunk * 3 * rp, dtype=np.float64)
        out_3d = list1_out.reshape(np_i, rp, rp)
        with _thread_scope(int(n_threads)):
            fn = self._bundle["project_vec_leaf_list1"]
            for p0 in range(0, np_i, chunk):
                nc = min(chunk, np_i - p0)
                fn(
                    vec_family=int(vec_family),
                    mu=float(mu),
                    nu=float(nu),
                    alpha=float(alpha),
                    beta=float(beta),
                    gamma=float(gamma),
                    rank1_alpha=float(rank1_alpha),
                    use_weight_scaling=int(use_weight_scaling),
                    has_delta_csr=int(has_delta_csr),
                    has_diag_out=int(has_diag_out),
                    store_fine_l1=int(store_fine_l1),
                    pair_start=p0,
                    n_chunk=nc,
                    max_ns3=max_ns3,
                    list1_tgt=list1_tgt[:np_i],
                    list1_src=list1_src[:np_i],
                    leaf_starts=leaf_starts,
                    leaf_ends=leaf_ends,
                    xyz_p=xyz_p.reshape(n_nodes, 3),
                    nrm_p=nrm_p.reshape(n_nodes, 3),
                    w_p=w_p,
                    sw_p=sw_use,
                    isw_p=isw_use,
                    q_flat=q_flat.ravel(),
                    q_offsets=q_offsets,
                    leaf_ranks=leaf_ranks,
                    d_indptr=d_indptr,
                    d_indices=d_indices,
                    d_data=d_data,
                    diag_offsets=d_off_use,
                    diag_out=d_out_use,
                    fine_l1_offsets=f_off_use,
                    fine_l1_out=f_out_use,
                    mrow_ws=mrow_ws,
                    trow_ws=trow_ws,
                    list1_out=out_3d,
                )
        return 0

    def mg_project_maue_leaf_list1_f64(
        self,
        n_pairs: int,
        r_pad: int,
        list1_tgt: np.ndarray,
        list1_src: np.ndarray,
        has_rev_pair: int,
        rev_pair_idx: np.ndarray,
        leaf_ranks: np.ndarray,
        leaf_starts: np.ndarray,
        leaf_ends: np.ndarray,
        aq_starts: np.ndarray,
        aq_ends: np.ndarray,
        aq_xyz: np.ndarray,
        cproj_offsets: np.ndarray,
        cproj0: np.ndarray,
        cproj1: np.ndarray,
        cproj2: np.ndarray,
        has_delta_csr: int,
        d_indptr: np.ndarray,
        d_indices: np.ndarray,
        d_data: np.ndarray,
        q_flat: np.ndarray,
        q_offsets: np.ndarray,
        r1_n_comp: int,
        stab_alpha: float,
        sv_proj_flat: np.ndarray,
        sv_proj_offsets: np.ndarray,
        list1_out: np.ndarray,
        n_threads: int,
    ) -> None:
        """Assemble & Galerkin-project hypersingular Maue leaf List-1 blocks."""
        np_i = int(n_pairs)
        rp = int(r_pad)
        if np_i <= 0 or rp <= 0:
            return
        n_aq = aq_xyz.size // 3
        rev_use = (
            rev_pair_idx[:np_i]
            if (int(has_rev_pair) != 0 and rev_pair_idx.size >= np_i)
            else list1_tgt[:np_i]
        )
        sv_off_use = (
            sv_proj_offsets
            if (int(r1_n_comp) > 0 and sv_proj_offsets.size >= leaf_starts.size)
            else leaf_starts
        )
        chunk = np_i if rp <= 16 else min(np_i, _CHUNK_SCALAR_PAIRS)
        tr_ws = np.empty(
            max(1, 1 if rp <= 16 else chunk * 3 * rp), dtype=np.float64
        )
        out_3d = list1_out.reshape(np_i, rp, rp)
        with _thread_scope(int(n_threads)):
            fn = self._bundle["project_maue_leaf_list1"]
            for p0 in range(0, np_i, chunk):
                nc = min(chunk, np_i - p0)
                fn(
                    has_rev_pair=int(has_rev_pair),
                    has_delta_csr=int(has_delta_csr),
                    r1_n_comp=int(r1_n_comp),
                    stab_alpha=float(stab_alpha),
                    pair_start=p0,
                    n_chunk=nc,
                    list1_tgt=list1_tgt[:np_i],
                    list1_src=list1_src[:np_i],
                    rev_pair_idx=rev_use,
                    leaf_ranks=leaf_ranks,
                    leaf_starts=leaf_starts,
                    leaf_ends=leaf_ends,
                    aq_starts=aq_starts,
                    aq_ends=aq_ends,
                    aq_xyz=aq_xyz.reshape(n_aq, 3),
                    cproj_offsets=cproj_offsets,
                    cproj0=cproj0.ravel(),
                    cproj1=cproj1.ravel(),
                    cproj2=cproj2.ravel(),
                    d_indptr=d_indptr,
                    d_indices=d_indices,
                    d_data=d_data,
                    q_flat=q_flat.ravel(),
                    q_offsets=q_offsets,
                    sv_proj_flat=sv_proj_flat.ravel(),
                    sv_proj_offsets=sv_off_use,
                    tr_ws=tr_ws,
                    list1_out=out_3d,
                )

    def mg_project_maue_leaf_diag_sparse_f64(
        self,
        n_leaves: int,
        leaf_starts: np.ndarray,
        leaf_ends: np.ndarray,
        aq_starts: np.ndarray,
        aq_ends: np.ndarray,
        aq_xyz: np.ndarray,
        c_row_ptr: np.ndarray,
        c_col_idx: np.ndarray,
        c_v0: np.ndarray,
        c_v1: np.ndarray,
        c_v2: np.ndarray,
        has_delta_csr: int,
        d_indptr: np.ndarray,
        d_indices: np.ndarray,
        d_data: np.ndarray,
        r1_n_comp: int,
        stab_alpha: float,
        sv_leaf_flat: np.ndarray,
        sv_leaf_offsets: np.ndarray,
        diag_offsets: np.ndarray,
        diag_out: np.ndarray,
        n_threads: int,
    ) -> None:
        """Assemble symmetric sparse-curl Maue leaf diagonal blocks via LIR."""
        nl = int(n_leaves)
        if nl <= 0:
            return
        n_aq = aq_xyz.size // 3
        max_nb = max(1, int(np.max(leaf_ends[:nl] - leaf_starts[:nl])))
        chunk = min(nl, _CHUNK_PAIRS)
        acc_ws = np.empty(chunk * 3 * max_nb, dtype=np.float64)
        sv_off_use = (
            sv_leaf_offsets[:nl]
            if (int(r1_n_comp) > 0 and sv_leaf_offsets.size >= nl)
            else leaf_starts[:nl]
        )
        with _thread_scope(int(n_threads)):
            fn = self._bundle["project_maue_leaf_diag_sparse"]
            for b0 in range(0, nl, chunk):
                nc = min(chunk, nl - b0)
                fn(
                    has_delta_csr=int(has_delta_csr),
                    r1_n_comp=int(r1_n_comp),
                    stab_alpha=float(stab_alpha),
                    leaf_start=b0,
                    n_chunk=nc,
                    max_nb=max_nb,
                    leaf_starts=leaf_starts[:nl],
                    leaf_ends=leaf_ends[:nl],
                    aq_starts=aq_starts[:nl],
                    aq_ends=aq_ends[:nl],
                    aq_xyz=aq_xyz.reshape(n_aq, 3),
                    c_row_ptr=c_row_ptr,
                    c_col_idx=c_col_idx,
                    c_v0=c_v0,
                    c_v1=c_v1,
                    c_v2=c_v2,
                    d_indptr=d_indptr,
                    d_indices=d_indices,
                    d_data=d_data,
                    sv_leaf_flat=sv_leaf_flat.ravel(),
                    sv_leaf_offsets=sv_off_use,
                    diag_offsets=diag_offsets[:nl],
                    acc_ws=acc_ws,
                    diag_out=diag_out.ravel(),
                )

    # -- Batched linear algebra (loopty.linalg + checked Loopty LIR) ----------

    def mg_batch_invert_blocks_f64(
        self,
        n_blocks: int,
        sizes: np.ndarray,
        offsets: np.ndarray,
        in_blocks: np.ndarray,
        out_inv: np.ndarray,
        status_flags: np.ndarray,
        symmetrize: int,
        n_threads: int,
    ) -> None:
        """Invert dense square blocks via ``loopty.linalg`` or checked LIR LU."""
        nb = int(n_blocks)
        if nb <= 0:
            return
        sz_v = sizes[:nb]
        sym = int(symmetrize) != 0
        min_k = int(np.min(sz_v))
        max_k = int(np.max(sz_v))
        # Fast path: uniform small blocks -> loopty.linalg.small_cholesky_solve/inv
        if min_k == max_k and 1 <= min_k <= _SMALL_LINALG_MAX_K:
            k = min_k
            expected_offs = np.arange(nb, dtype=np.int64) * (k * k)
            if np.array_equal(offsets[:nb], expected_offs):
                a_3d = in_blocks[: nb * k * k].reshape(nb, k, k)
                if sym:
                    a_work = np.ascontiguousarray(
                        0.5 * (a_3d + np.swapaxes(a_3d, 1, 2))
                    )
                else:
                    a_work = np.ascontiguousarray(a_3d)
                out_3d = out_inv[: nb * k * k].reshape(nb, k, k)
                info = np.zeros(nb, dtype=np.int64)
                with _thread_scope(int(n_threads)):
                    if sym:
                        eye_b = np.broadcast_to(
                            np.eye(k, dtype=np.float64), (nb, k, k)
                        ).copy()
                        compiled_small_cholesky_inv(k)(
                            A=a_work, b=eye_b, out=out_3d, info=info
                        )
                        bad = np.nonzero(info != 0)[0]
                        if bad.size > 0:
                            sub_a = np.ascontiguousarray(a_work[bad])
                            sub_o = np.empty_like(sub_a)
                            sub_info = np.zeros(bad.size, dtype=np.int64)
                            compiled_small_inv(k)(
                                A=sub_a, out=sub_o, info=sub_info
                            )
                            out_3d[bad] = sub_o
                            info[bad] = sub_info
                    else:
                        compiled_small_inv(k)(
                            A=a_work, out=out_3d, info=info
                        )
                # Guard near-singular pivots (small_inv checks exact 0.0)
                if sym:
                    out_3d[:] = 0.5 * (out_3d + np.swapaxes(out_3d, 1, 2))
                finite_ok = np.all(np.isfinite(out_3d), axis=(1, 2))
                status_flags[:nb] = np.where(
                    (info == 0) & finite_ok, 0, 1
                ).astype(np.int32)
                return

        sz_p = np.maximum(sz_v, 0)
        nn_p = sz_p * sz_p
        in_flat = in_blocks.ravel()
        out_flat = out_inv.ravel()
        offs_nb = offsets[:nb]
        flags_nb = status_flags[:nb]
        max_chunk_elems = 1024 * 1024  # <= 8 MiB LU workspace
        with _thread_scope(int(n_threads)):
            fn = self._bundle["batch_invert_blocks"]
            b0 = 0
            while b0 < nb:
                b1 = b0
                acc_nn = 0
                while b1 < nb:
                    el = int(nn_p[b1])
                    if b1 > b0 and acc_nn + el > max_chunk_elems:
                        break
                    acc_nn += el
                    b1 += 1
                nc = b1 - b0
                ch_sz = sz_p[b0:b1]
                ch_nn = nn_p[b0:b1]
                ws_offs = np.zeros(nc, dtype=np.int64)
                ws_piv_offs = np.zeros(nc, dtype=np.int64)
                if nc > 1:
                    np.cumsum(ch_nn[:-1], out=ws_offs[1:])
                    np.cumsum(ch_sz[:-1], out=ws_piv_offs[1:])
                lu_work = np.empty(max(1, acc_nn), dtype=np.float64)
                piv_work = np.empty(max(1, int(np.sum(ch_sz))), dtype=np.int64)
                fn(
                    blk_start=b0,
                    n_chunk=nc,
                    blk_sizes=sz_v,
                    offsets=offs_nb,
                    ws_offsets=ws_offs,
                    ws_piv_offsets=ws_piv_offs,
                    in_blocks=in_flat,
                    lu_work=lu_work,
                    piv_work=piv_work,
                    out_inv=out_flat,
                    status_flags=flags_nb,
                    symmetrize=int(symmetrize),
                )
                b0 = b1

    def mg_batch_ras_own_rows_f64(
        self,
        n_patches: int,
        sizes: np.ndarray,
        own_starts: np.ndarray,
        own_ends: np.ndarray,
        in_offsets: np.ndarray,
        out_offsets: np.ndarray,
        in_mats: np.ndarray,
        out_rows: np.ndarray,
        status_flags: np.ndarray,
        n_threads: int,
    ) -> None:
        """Compute ``inv(A)[o0:o1, :]`` via ``small_lu_solve`` or LIR."""
        np_i = int(n_patches)
        if np_i <= 0:
            return
        sz_v = sizes[:np_i]
        os_v = own_starts[:np_i]
        oe_v = own_ends[:np_i]
        n_owns = oe_v - os_v
        min_n = int(np.min(sz_v))
        max_n = int(np.max(sz_v))
        min_o = int(np.min(n_owns))
        max_o = int(np.max(n_owns))
        # Fast path: uniform small patches -> loopty.linalg.small_lu_solve
        if (
            min_n == max_n
            and min_o == max_o
            and 1 <= min_n <= _SMALL_LINALG_MAX_K
            and 1 <= min_o <= _SMALL_RAS_MAX_OWN
            and np.array_equal(
                in_offsets[:np_i],
                np.arange(np_i, dtype=np.int64) * (min_n * min_n),
            )
            and np.array_equal(
                out_offsets[:np_i],
                np.arange(np_i, dtype=np.int64) * (min_o * min_n),
            )
        ):
            n = min_n
            no = min_o
            a_t = np.ascontiguousarray(
                np.swapaxes(
                    in_mats[: np_i * n * n].reshape(np_i, n, n), 1, 2
                )
            )
            rhs = np.zeros((np_i, n, no), dtype=np.float64)
            for p in range(np_i):
                o0 = int(os_v[p])
                for c in range(no):
                    rhs[p, o0 + c, c] = 1.0
            sol = np.empty_like(rhs)
            info = np.zeros(np_i, dtype=np.int64)
            with _thread_scope(int(n_threads)):
                if no == 1:
                    compiled_small_lu_solve(n, 1)(
                        A=a_t,
                        b=rhs[:, :, 0].copy(),
                        out=sol[:, :, 0],
                        info=info,
                    )
                else:
                    compiled_small_lu_solve(n, no)(
                        A=a_t, b=rhs, out=sol, info=info
                    )
            out_3d = out_rows[: np_i * no * n].reshape(np_i, no, n)
            out_3d[:] = np.swapaxes(sol, 1, 2)
            finite_ok = np.all(np.isfinite(out_3d), axis=(1, 2))
            status_flags[:np_i] = np.where(
                (info == 0) & finite_ok, 0, 1
            ).astype(np.int32)
            return

        sz_p = np.maximum(sz_v, 0)
        no_p = np.maximum(n_owns, 0)
        nn_p = sz_p * sz_p
        nr_p = sz_p * no_p
        in_flat = in_mats.ravel()
        out_flat = out_rows.ravel()
        in_offs_np = in_offsets[:np_i]
        out_offs_np = out_offsets[:np_i]
        flags_np = status_flags[:np_i]
        max_chunk_elems = 1024 * 1024  # <= 8 MiB LU+RHS workspace
        with _thread_scope(int(n_threads)):
            fn = self._bundle["batch_ras_own_rows"]
            p0 = 0
            while p0 < np_i:
                p1 = p0
                acc_nn = 0
                acc_nr = 0
                while p1 < np_i:
                    el_in = int(nn_p[p1])
                    el_out = int(nr_p[p1])
                    if (
                        p1 > p0
                        and (acc_nn + acc_nr + el_in + el_out) > max_chunk_elems
                    ):
                        break
                    acc_nn += el_in
                    acc_nr += el_out
                    p1 += 1
                nc = p1 - p0
                ch_sz = sz_p[p0:p1]
                ch_nn = nn_p[p0:p1]
                ch_nr = nr_p[p0:p1]
                ws_in_offs = np.zeros(nc, dtype=np.int64)
                ws_out_offs = np.zeros(nc, dtype=np.int64)
                ws_piv_offs = np.zeros(nc, dtype=np.int64)
                if nc > 1:
                    np.cumsum(ch_nn[:-1], out=ws_in_offs[1:])
                    np.cumsum(ch_nr[:-1], out=ws_out_offs[1:])
                    np.cumsum(ch_sz[:-1], out=ws_piv_offs[1:])
                lu_work = np.empty(max(1, acc_nn), dtype=np.float64)
                rhs_work = np.empty(max(1, acc_nr), dtype=np.float64)
                piv_work = np.empty(max(1, int(np.sum(ch_sz))), dtype=np.int64)
                fn(
                    blk_start=p0,
                    n_chunk=nc,
                    blk_sizes=sz_v,
                    own_starts=os_v,
                    own_ends=oe_v,
                    in_offsets=in_offs_np,
                    out_offsets=out_offs_np,
                    ws_in_offsets=ws_in_offs,
                    ws_out_offsets=ws_out_offs,
                    ws_piv_offsets=ws_piv_offs,
                    in_mats=in_flat,
                    lu_work=lu_work,
                    rhs_work=rhs_work,
                    piv_work=piv_work,
                    out_rows=out_flat,
                    status_flags=flags_np,
                )
                p0 = p1

    def mg_batched_bounded_skel_id_f64(
        self,
        n_boxes: int,
        dim: int,
        s_deg: int,
        n_poly: int,
        multi_idx: np.ndarray,
        pts_starts: np.ndarray,
        pts_ends: np.ndarray,
        pts_xyz: np.ndarray,
        tol: float,
        max_entry: float,
        max_rank: int,
        s_pad_cap: int,
        out_ranks: np.ndarray,
        out_skel_idx: np.ndarray,
        interp_offsets: np.ndarray,
        out_interp: np.ndarray,
        out_max_entry: np.ndarray,
        n_threads: int,
    ) -> None:
        """Compute bounded-entry Strong-RRQR skeleton ID across boxes via LIR."""
        nb = int(n_boxes)
        if nb <= 0:
            if out_max_entry.size > 0:
                out_max_entry[0] = 0.0
            return
        dim_i = int(dim)
        m = max(1, int(n_poly))
        starts_all = pts_starts[:nb]
        ends_all = pts_ends[:nb]
        counts = np.maximum(ends_all - starts_all, 0)
        mn_sizes = counts * m
        pts_xyz_flat = pts_xyz.ravel()
        multi_idx_flat = multi_idx.ravel()
        out_skel_2d = out_skel_idx.reshape(nb, int(s_pad_cap))
        out_interp_flat = out_interp.ravel()
        out_box_max = np.zeros(nb, dtype=np.float64)
        max_scratch_bytes = 8 * 1024 * 1024

        with _thread_scope(int(n_threads)):
            b0 = 0
            while b0 < nb:
                b1 = b0
                chunk_mn = 0
                p_lo = -1
                p_hi = 0
                while b1 < nb:
                    s_b = int(starts_all[b1])
                    e_b = int(ends_all[b1])
                    next_mn = chunk_mn + int(mn_sizes[b1])
                    if e_b > s_b:
                        cand_lo = s_b if p_lo < 0 else min(p_lo, s_b)
                        cand_hi = max(p_hi, e_b)
                    else:
                        cand_lo = p_lo
                        cand_hi = p_hi
                    cand_pts = 0 if cand_lo < 0 else (cand_hi - cand_lo)
                    cand_bytes = 32 * next_mn + 40 * cand_pts
                    if b1 > b0 and cand_bytes > max_scratch_bytes:
                        break
                    chunk_mn = next_mn
                    p_lo = cand_lo
                    p_hi = cand_hi
                    b1 += 1

                c_nb = b1 - b0
                base_p = 0 if p_lo < 0 else p_lo
                c_pts = max(1, 0 if p_lo < 0 else (p_hi - p_lo))
                c_mn = max(1, chunk_mn)
                c_s_raw = starts_all[b0:b1]
                c_e_raw = ends_all[b0:b1]
                non_empty = c_e_raw > c_s_raw
                c_starts = np.where(non_empty, c_s_raw - base_p, 0).astype(
                    starts_all.dtype, copy=False
                )
                c_ends = np.where(non_empty, c_e_raw - base_p, 0).astype(
                    ends_all.dtype, copy=False
                )
                c_mn_offs = np.zeros(c_nb, dtype=np.int64)
                if c_nb > 1:
                    np.cumsum(mn_sizes[b0 : b1 - 1], out=c_mn_offs[1:])
                c_xyz = (
                    pts_xyz_flat[base_p * dim_i : p_hi * dim_i]
                    if p_lo >= 0 and p_hi > base_p
                    else np.zeros(max(1, dim_i), dtype=np.float64)
                )
                self._bundle["batched_bounded_skel_id"](
                    dim=dim_i,
                    s_deg=int(s_deg),
                    n_poly=int(n_poly),
                    tol=float(tol),
                    max_entry=float(max_entry),
                    max_rank=int(max_rank),
                    multi_idx=multi_idx_flat,
                    pts_starts=c_starts,
                    pts_ends=c_ends,
                    pts_xyz=c_xyz,
                    mn_offsets=c_mn_offs,
                    a0_ws=np.empty(c_mn, dtype=np.float64),
                    work_ws=np.empty(c_mn, dtype=np.float64),
                    t_mat_ws=np.empty(c_mn, dtype=np.float64),
                    t_cand_ws=np.empty(c_mn, dtype=np.float64),
                    cn2_ws=np.empty(c_pts, dtype=np.float64),
                    cn2_orig_ws=np.empty(c_pts, dtype=np.float64),
                    piv_ws=np.empty(c_pts, dtype=np.int64),
                    piv_init_ws=np.empty(c_pts, dtype=np.int64),
                    cand_piv_ws=np.empty(c_pts, dtype=np.int64),
                    out_ranks=out_ranks[b0:b1],
                    out_skel_idx=out_skel_2d[b0:b1],
                    interp_offsets=interp_offsets[b0:b1],
                    out_interp=out_interp_flat,
                    out_box_max=out_box_max[b0:b1],
                )
                b0 = b1
        if out_max_entry.size > 0:
            out_max_entry[0] = float(np.max(out_box_max))


def load_omg_bie_aot_helpers() -> OmgBieHelperLibrary | None:
    """Compile (once, disk-cached) and return the unified OMG helper facade."""
    if _FACADE_STATE["initialized"]:
        return _FACADE_STATE["facade"]
    with _FACADE_LOCK:
        if _FACADE_STATE["initialized"]:
            return _FACADE_STATE["facade"]
        bundle = load_omg_bie_stage_bundle()
        ext_lib = _load_omg_ext_c_lib()
        facade = (
            OmgBieHelperLibrary(bundle, ext_lib)
            if (bundle is not None and ext_lib is not None)
            else None
        )
        _FACADE_STATE["facade"] = facade
        _FACADE_STATE["initialized"] = True
        return _FACADE_STATE["facade"]


def omg_bie_aot_helpers_available() -> bool:
    """Return ``True`` when the Loopty ``StageBundle`` + bounded AOT helpers load."""
    return load_omg_bie_aot_helpers() is not None
