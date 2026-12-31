# SPDX-License-Identifier: MIT
"""Stages 2-3 of octree multigrid assembly: Galerkin projection and List-2 M2L."""

from __future__ import annotations

import time

import numpy as np
from scipy import linalg as sla

from volumential.fmm._omg_bie_kernels import (
    load_omg_bie_aot_helpers as _get_mg_compiled_lib,
    native_c_omg_bie_kernel as _get_mg_loopty_kernel,
    rows_view as _mg_rows_view,
    set_omg_omp_threads as _set_mg_omp_threads,
)
from volumential.fmm.octree_bie_multigrid._assembly_leaf_basis import _AssemblyState
from volumential.fmm.octree_bie_multigrid.kernels import (
    _eval_list2_blocks_batched,
    _eval_vec_list2_blocks_batched,
    _symmetrize_box_pair_blocks,
)
from volumential.fmm.octree_bie_multigrid.linalg import _safe_spd_cholesky_factor


def _eval_vec_l2_at_level(
    st: _AssemblyState, lev: int, tgts: np.ndarray, srcs: np.ndarray
) -> np.ndarray:
    """Evaluate batched 2D/3D vector List-2 blocks at *lev*."""
    return _eval_vec_list2_blocks_batched(
        st.skel_coords_levels[lev], st.mono_levels[lev], st.mono_src_levels[lev],
        st.dip_levels[lev], tgts, srcs, st.spec,
        float(complex(st.beta).real), float(complex(st.gamma).real),
        vec_mono_tgt=None if st.vec_mono_levels is None else st.vec_mono_levels[lev],
        vec_mono_src=None if st.vec_mono_src_levels is None
        else st.vec_mono_src_levels[lev],
        rank1_vec_levels=None if st.r1_levels is None else st.r1_levels[lev],
        rank1_alpha=st.rank1_stab_alpha,
        use_compiled_c=st.config.use_compiled_c, n_threads=st.config.n_threads,
    )


def _energy_orthonormalize_level(
    st: _AssemblyState, lev: int, l1_blocks: np.ndarray
) -> np.ndarray:
    """Apply per-box Cholesky energy-orthonormalization at *lev* in place."""
    t_lev, ranks = st.tree.levels[lev], st.ranks_list[lev]
    n_b = t_lev.n_boxes
    diag_idx = {
        int(t_lev.list1_tgt[k]): k
        for k in range(t_lev.n_list1_pairs)
        if int(t_lev.list1_tgt[k]) == int(t_lev.list1_src[k])
    }
    l_list: list[np.ndarray] = []
    c_list: list[np.ndarray] = []
    t_cur = st.transfer_levels[lev].copy() if lev > 0 else None
    c_ptr, c_ids = (t_lev.children_ptr, t_lev.children_ids) if lev > 0 else (None,
        None)

    for b in range(n_b):
        rb = int(ranks[b])
        if rb <= 0:
            l_list.append(np.zeros((0, 0), dtype=np.float64))
            c_list.append(np.zeros((0, 0), dtype=np.float64))
            continue
        l_b = _safe_spd_cholesky_factor(l1_blocks[diag_idx[b], :rb, :rb])
        c_b = sla.solve_triangular(l_b, np.eye(rb, dtype=np.float64), lower=True,
            check_finite=False)
        l_list.append(l_b)
        c_list.append(c_b)
        if lev == 0:
            st.leaf_q_list[b] = np.ascontiguousarray(st.leaf_q_list[b] @ c_b.T,
                dtype=np.float64)
        else:
            assert t_cur is not None and c_ptr is not None and c_ids is not None
            for idx_ch in range(int(c_ptr[b]), int(c_ptr[b + 1])):
                cid = int(c_ids[idx_ch])
                rc_id = int(st.ranks_list[lev - 1][cid])
                if rc_id > 0:
                    t_cur[cid, :rb, :rc_id] = c_b @ t_cur[cid, :rb, :rc_id]
        sb = int(st.skel_counts_list[lev][b])
        if st.is_vec:
            assert st.vec_mono_levels is not None
            assert st.vec_mono_src_levels is not None
            for ci in range(st.n_comp):
                st.vec_mono_levels[lev][b, ci, :rb,
                    :sb] = c_b @ st.vec_mono_levels[lev][b, ci, :rb, :sb]
                st.vec_mono_src_levels[lev][b, ci, :rb,
                    :sb] = c_b @ st.vec_mono_src_levels[lev][b, ci, :rb, :sb]
        else:
            st.mono_levels[lev][b, :rb, :sb] = c_b @ st.mono_levels[lev][b, :rb, :sb]
            st.mono_src_levels[lev][b, :rb, :sb] = c_b @ st.mono_src_levels[lev][b,
                :rb, :sb]
            for a in range(st.dim):
                st.dip_levels[lev][b, a, :rb, :sb] = c_b @ st.dip_levels[lev][b, a,
                    :rb, :sb]
                if st.curl_levels is not None:
                    st.curl_levels[lev][b, a, :rb,
                        :sb] = c_b @ st.curl_levels[lev][b, a, :rb, :sb]
        if st.r1_levels is not None:
            st.r1_levels[lev][b, :, :rb] = st.r1_levels[lev][b, :, :rb] @ c_b.T

    if lev > 0 and t_cur is not None:
        st.transfer_levels[lev] = t_cur
    for kp in range(t_lev.n_list1_pairs):
        bt, bs = int(t_lev.list1_tgt[kp]), int(t_lev.list1_src[kp])
        rt, rs = int(ranks[bt]), int(ranks[bs])
        if rt > 0 and rs > 0:
            blk_e = c_list[bt] @ l1_blocks[kp, :rt, :rs] @ c_list[bs].T
            l1_blocks[kp, :rt, :rs] = 0.5 * (blk_e + blk_e.T) if bt == bs else blk_e
    if st.sym_enforce:
        l1_blocks = _symmetrize_box_pair_blocks(
            t_lev.list1_tgt, t_lev.list1_src, l1_blocks, in_place=True,
            use_compiled_c=st.config.use_compiled_c, n_threads=st.config.n_threads,
        )
    if lev + 1 < st.n_eff_levels and st.transfer_levels[lev + 1] is not None:
        t_nxt, p_of = st.transfer_levels[lev + 1].copy(), t_lev.parent_of
        assert p_of is not None
        for b in range(n_b):
            rb, r_gp = int(ranks[b]), int(st.ranks_list[lev + 1][int(p_of[b])])
            if rb > 0 and r_gp > 0:
                t_nxt[b, :r_gp, :rb] = t_nxt[b, :r_gp, :rb] @ l_list[b]
        st.transfer_levels[lev + 1] = t_nxt
    return l1_blocks


def _galerkin_upward_compiled(
    c_tgts: np.ndarray,
    c_srcs: np.ndarray,
    c_blks: np.ndarray,
    pidx_arr: np.ndarray,
    t_mat: np.ndarray,
    p_l1: np.ndarray,
    n_p_l1: int,
    n_threads: int,
) -> None:
    """Accumulate ``T[ct] @ B[k] @ T[cs]^T`` into ``p_l1`` via Loopty C99+OMP."""
    ord_g = np.argsort(pidx_arr, kind="mergesort")
    g_ptr = np.zeros(n_p_l1 + 1, dtype=np.int32)
    np.cumsum(np.bincount(pidx_arr[ord_g], minlength=n_p_l1), out=g_ptr[1:])
    ct_g = np.ascontiguousarray(c_tgts[ord_g], dtype=np.int32)
    cs_g = np.ascontiguousarray(c_srcs[ord_g], dtype=np.int32)
    bk_g = np.ascontiguousarray(ord_g, dtype=np.int32)
    t_mat_c = np.ascontiguousarray(t_mat, dtype=np.float64)
    n_g, r_p, r_c = int(ct_g.size), int(t_mat_c.shape[1]), int(t_mat_c.shape[2])
    _set_mg_omp_threads(n_threads)
    k_g1 = _get_mg_loopty_kernel("galerkin_upward_stage1", "<f8",
        parallel=(n_threads != 1 and n_g >= 32))
    k_g2 = _get_mg_loopty_kernel("galerkin_upward_stage2", "<f8",
        parallel=(n_threads != 1 and n_p_l1 >= 16))
    cs_rows = _mg_rows_view(cs_g, offsets=g_ptr)
    g_rows = _mg_rows_view(np.arange(n_g, dtype=np.int32), offsets=g_ptr)
    tmp_g = np.empty((n_g, r_p, r_c), dtype=np.float64)

    def _run_real(blks_r: np.ndarray, out_r: np.ndarray) -> None:
        k_g1(ct_idx=ct_g, bk_idx=bk_g, t_mat=t_mat_c, c_blks=blks_r, tmp_out=tmp_g)
        k_g2(cs_idx=cs_rows, g_idx=g_rows, tmp_in=tmp_g, t_mat=t_mat_c, p_l1=out_r)

    if np.iscomplexobj(p_l1):
        out_re = np.ascontiguousarray(p_l1.real, dtype=np.float64)
        out_im = np.ascontiguousarray(p_l1.imag, dtype=np.float64)
        _run_real(np.ascontiguousarray(c_blks.real, dtype=np.float64), out_re)
        _run_real(np.ascontiguousarray(c_blks.imag, dtype=np.float64), out_im)
        p_l1[...] = out_re + 1j * out_im
    else:
        _run_real(np.ascontiguousarray(c_blks, dtype=np.float64), p_l1)


def run_stage2_and_3_galerkin(st: _AssemblyState) -> None:
    """Run Stage 2 (Level-0 Galerkin near) and Stage 3 (List-2 + upward)."""
    cfg, tree, dt = st.config, st.tree, st.dt
    t_near0 = time.perf_counter()
    (
        list1_blocks_0, leaf_d0_blocks, leaf_l1_fine, compiled_c_used,
    ) = st.leaf_near_builder(
        tree, st.leaf_q_list, st.sqrt_w_p, st.inv_sqrt_w_p, st.r_pad_list[0], dt
    )
    if st.sym_enforce:
        list1_blocks_0 = _symmetrize_box_pair_blocks(
            tree.levels[0].list1_tgt, tree.levels[0].list1_src, list1_blocks_0,
            in_place=True, use_compiled_c=cfg.use_compiled_c,
            n_threads=cfg.n_threads,
        )
        leaf_d0_blocks = [0.5 * (blk + blk.T) for blk in leaf_d0_blocks]
        if leaf_l1_fine is not None:
            sym_fine: dict[tuple[int, int], np.ndarray] = {}
            for (bt, bs), blk in leaf_l1_fine.items():
                if bt == bs:
                    sym_fine[(bt, bs)] = 0.5 * (blk + blk.T)
                elif (bs, bt) in leaf_l1_fine:
                    if bt < bs:
                        avg = 0.5 * (blk + leaf_l1_fine[(bs, bt)].T)
                        sym_fine[(bt, bs)], sym_fine[(bs, bt)] = avg, avg.T
                else:
                    sym_fine[(bt, bs)] = blk
            leaf_l1_fine = sym_fine

    if st.use_energy_ortho:
        list1_blocks_0 = _energy_orthonormalize_level(st, 0, list1_blocks_0)
    near_ms = (time.perf_counter() - t_near0) * 1e3

    t_l2_0 = time.perf_counter()
    list1_blocks_levels: list[np.ndarray] = [list1_blocks_0]
    list2_blocks_levels: list[np.ndarray] = []
    mf_vec_l2_flags: list[bool] = []

    a_tilde_perm: np.ndarray | None = None
    nc = st.n_comp
    if st.exact_galerkin_matrix is not None and cfg.list2_mode == "exact_galerkin":
        dof_p = (
            tree.perm
            if nc == 1
            else (
                nc * tree.perm[:, None] + np.arange(nc, dtype=np.int64)[None, :]
            ).ravel()
        )
        a_p = st.exact_galerkin_matrix[np.ix_(dof_p, dof_p)].astype(dt, copy=False)
        sw_d = st.sqrt_w_p if nc == 1 else np.repeat(st.sqrt_w_p, nc)
        isw_d = st.inv_sqrt_w_p if nc == 1 else np.repeat(st.inv_sqrt_w_p, nc)
        a_mat = (
            (sw_d[:, None] * a_p) * isw_d[None, :]
            if cfg.use_weight_scaling
            else a_p
        )
        a_tilde_perm = 0.5 * (a_mat + a_mat.T) if st.sym_enforce else a_mat

    fine_to_lev_q: list[list[np.ndarray]] | None = None
    box_node_idx: list[list[np.ndarray]] = st.box_node_idx
    if a_tilde_perm is not None:
        fine_to_lev_q = [st.leaf_q_list]
        box_node_idx = [[
            np.arange(nc * int(tree.leaf_starts[b]), nc * int(tree.leaf_ends[b]))
            for b in range(st.n_leaves)
        ]]

    lib_c_up = _get_mg_compiled_lib() if cfg.use_compiled_c else None

    for lev in range(st.n_eff_levels):
        t_lev = tree.levels[lev]
        if lev > 0:
            c_lev, p_of, t_mat = tree.levels[lev - 1], tree.levels[lev
                - 1].parent_of, st.transfer_levels[lev]
            assert p_of is not None and t_mat is not None
            r_p, n_p_boxes = st.r_pad_list[lev], int(t_lev.n_boxes)
            p_l1 = np.zeros((t_lev.n_list1_pairs, r_p, r_p), dtype=dt)
            p_pair_keys = t_lev.list1_tgt.astype(
                np.int64) * n_p_boxes + t_lev.list1_src.astype(np.int64)
            p_pair_ord = np.argsort(p_pair_keys)
            p_pair_sorted = p_pair_keys[p_pair_ord]

            def _accum_child(
                c_tgts_in: np.ndarray,
                c_srcs_in: np.ndarray,
                c_blks_in: np.ndarray,
                *,
                _p_of: np.ndarray = p_of,
                _nb: int = n_p_boxes,
                _ord: np.ndarray = p_pair_ord,
                _srt: np.ndarray = p_pair_sorted,
                _nl1: int = int(t_lev.n_list1_pairs),
                _tm: np.ndarray = t_mat,
                _pl1: np.ndarray = p_l1,
            ) -> None:
                if c_tgts_in.size == 0:
                    return
                c_pkeys = _p_of[c_tgts_in].astype(np.int64) * _nb + _p_of[
                    c_srcs_in].astype(np.int64)
                pidx_arr = _ord[np.searchsorted(_srt, c_pkeys)]
                if lib_c_up is not None:
                    _galerkin_upward_compiled(
                        c_tgts_in, c_srcs_in, c_blks_in, pidx_arr, _tm, _pl1, _nl1,
                        int(cfg.n_threads)
                    )
                else:
                    np.add.at(_pl1, pidx_arr,
                        np.matmul(np.matmul(_tm[c_tgts_in], c_blks_in),
                        np.swapaxes(_tm[c_srcs_in], -1, -2)))

            _accum_child(c_lev.list1_tgt, c_lev.list1_src,
                list1_blocks_levels[lev - 1])
            if mf_vec_l2_flags[lev - 1]:
                r_c_mf = int(st.r_pad_list[lev - 1])
                ch_pairs = max(1, 8_000_000 // max(1, r_c_mf * r_c_mf * 8))
                for k0_c in range(0, int(c_lev.list2_tgt.size), ch_pairs):
                    ct_ch = c_lev.list2_tgt[k0_c : k0_c + ch_pairs]
                    cs_ch = c_lev.list2_src[k0_c : k0_c + ch_pairs]
                    _accum_child(ct_ch, cs_ch,
                        _eval_vec_l2_at_level(st, lev - 1, ct_ch, cs_ch))
            else:
                _accum_child(c_lev.list2_tgt, c_lev.list2_src,
                    list2_blocks_levels[lev - 1])
            if st.sym_enforce:
                p_l1 = _symmetrize_box_pair_blocks(
                    t_lev.list1_tgt, t_lev.list1_src, p_l1, in_place=True,
                    use_compiled_c=cfg.use_compiled_c, n_threads=cfg.n_threads,
                )
            if st.use_energy_ortho:
                p_l1 = _energy_orthonormalize_level(st, lev, p_l1)
                t_mat = st.transfer_levels[lev]
                assert t_mat is not None
            list1_blocks_levels.append(p_l1)

            if fine_to_lev_q is not None:
                prev_q, prev_idx = fine_to_lev_q[lev - 1], box_node_idx[lev - 1]
                c_ptr, c_ids = t_lev.children_ptr, t_lev.children_ids
                assert c_ptr is not None and c_ids is not None
                cur_q_l, cur_i_l = [], []
                for p in range(t_lev.n_boxes):
                    kids = c_ids[int(c_ptr[p]) : int(c_ptr[p + 1])]
                    rp = int(st.ranks_list[lev][p])
                    cur_i_l.append(np.concatenate([prev_idx[int(c)] for c in kids]))
                    cur_q_l.append(
                        np.vstack([
                            prev_q[int(c)] @ t_mat[int(c), :rp,
                            : int(st.ranks_list[lev - 1][int(c)])].T
                            for c in kids
                        ])
                    )
                fine_to_lev_q.append(cur_q_l)
                box_node_idx.append(cur_i_l)

        mf_flag = False
        if a_tilde_perm is not None and fine_to_lev_q is not None:
            r_cur = st.r_pad_list[lev]
            l2_blks = np.zeros((t_lev.n_list2_pairs, r_cur, r_cur), dtype=dt)
            cur_q, cur_idx = fine_to_lev_q[lev], box_node_idx[lev]
            for k_p in range(t_lev.n_list2_pairs):
                bt, bs = int(t_lev.list2_tgt[k_p]), int(t_lev.list2_src[k_p])
                qt, qs = cur_q[bt], cur_q[bs]
                l2_blks[k_p, : qt.shape[1], : qs.shape[1]] = (
                    qt.T @ a_tilde_perm[np.ix_(cur_idx[bt], cur_idx[bs])] @ qs
                )
        elif st.is_vec:
            r_cur_v = st.r_pad_list[lev]
            if (
                lev < st.n_eff_levels - 1 and int(t_lev.n_list2_pairs) * r_cur_v
                * r_cur_v * 8 > 8_000_000 and t_lev.n_list2_pairs > 0
            ):
                l2_blks, mf_flag = np.zeros((0, r_cur_v, r_cur_v), dtype=dt), True
            else:
                l2_blks = _eval_vec_l2_at_level(st, lev, t_lev.list2_tgt,
                    t_lev.list2_src)
        else:
            l2_blks = _eval_list2_blocks_batched(
                st.skel_coords_levels[lev], st.mono_levels[lev],
                st.mono_src_levels[lev],
                st.dip_levels[lev], t_lev.list2_tgt, t_lev.list2_src, st.spec,
                complex(st.beta), complex(st.gamma), dt,
                hypersingular_curl_m=None if st.curl_levels is None
                else st.curl_levels[lev],
                rank1_vec_levels=None if st.r1_levels is None else st.r1_levels[lev],
                rank1_alpha=st.rank1_stab_alpha,
                use_compiled_c=cfg.use_compiled_c, n_threads=cfg.n_threads,
            )

        if st.sym_enforce and not mf_flag:
            l2_blks = _symmetrize_box_pair_blocks(
                t_lev.list2_tgt, t_lev.list2_src, l2_blks, in_place=True,
                use_compiled_c=cfg.use_compiled_c, n_threads=cfg.n_threads,
            )
        list2_blocks_levels.append(l2_blks)
        mf_vec_l2_flags.append(mf_flag)

    st.a_tilde_perm = a_tilde_perm
    st.box_node_idx = box_node_idx
    st.compiled_c_used = compiled_c_used
    st.fine_to_lev_q = fine_to_lev_q
    st.leaf_d0_blocks = leaf_d0_blocks
    st.leaf_l1_fine = leaf_l1_fine
    st.list1_blocks_0 = list1_blocks_0
    st.list1_blocks_levels = list1_blocks_levels
    st.list2_blocks_levels = list2_blocks_levels
    st.list2_ms = (time.perf_counter() - t_l2_0) * 1e3
    st.mf_vec_l2_flags = mf_vec_l2_flags
    st.near_ms = near_ms
    st.t_sm0 = time.perf_counter()
