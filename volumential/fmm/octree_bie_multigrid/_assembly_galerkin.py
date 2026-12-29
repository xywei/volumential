# SPDX-License-Identifier: MIT
"""Stages 2-3 of octree multigrid assembly: Galerkin projection and List-2 M2L."""

from __future__ import annotations

import time
from typing import Any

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


def run_stage2_and_3_galerkin(st: _AssemblyState) -> None:
    """Run Stage 2 (Level-0 Galerkin near) and Stage 3 (List-2 + upward)."""
    beta = st.beta
    box_node_idx = st.box_node_idx
    config = st.config
    curl_levels = st.curl_levels
    dim = st.dim
    dip_levels = st.dip_levels
    dt = st.dt
    exact_galerkin_matrix = st.exact_galerkin_matrix
    gamma = st.gamma
    inv_sqrt_w_p = st.inv_sqrt_w_p
    is_complex = st.is_complex
    is_vec = st.is_vec
    leaf_near_builder = st.leaf_near_builder
    leaf_q_list = st.leaf_q_list
    mono_levels = st.mono_levels
    mono_src_levels = st.mono_src_levels
    n_comp = st.n_comp
    n_eff_levels = st.n_eff_levels
    n_leaves = st.n_leaves
    r1_levels = st.r1_levels
    r_pad_list = st.r_pad_list
    rank1_stab_alpha = st.rank1_stab_alpha
    ranks_list = st.ranks_list
    skel_coords_levels = st.skel_coords_levels
    skel_counts_list = st.skel_counts_list
    spec = st.spec
    sqrt_w_p = st.sqrt_w_p
    sym_enforce = st.sym_enforce
    transfer_levels = st.transfer_levels
    tree = st.tree
    use_energy_ortho = st.use_energy_ortho
    vec_mono_levels = st.vec_mono_levels
    vec_mono_src_levels = st.vec_mono_src_levels
    # ------------------------------------------------------------------
    # Stage 2: Exact Galerkin projection of Level-0 near blocks + D_box_0
    # ------------------------------------------------------------------
    t_near0 = time.perf_counter()
    list1_blocks_0, leaf_d0_blocks, leaf_l1_fine, compiled_c_used = (
        leaf_near_builder(
            tree, leaf_q_list, sqrt_w_p, inv_sqrt_w_p, r_pad_list[0], dt
        )
    )
    if sym_enforce:
        list1_blocks_0 = _symmetrize_box_pair_blocks(
            tree.levels[0].list1_tgt,
            tree.levels[0].list1_src,
            list1_blocks_0,
            in_place=True,
            use_compiled_c=config.use_compiled_c,
            n_threads=config.n_threads,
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
                        sym_fine[(bt, bs)] = avg
                        sym_fine[(bs, bt)] = avg.T
                else:
                    sym_fine[(bt, bs)] = blk
            leaf_l1_fine = sym_fine

    # Optional S_{BB}-energy-orthonormalization of leaf box bases via Cholesky:
    # Q_B^{(E)} = Q_B^{(L2)} L_B^{-T} so (Q_B^{(E)})^T S_{BB} Q_B^{(E)} = I
    if use_energy_ortho:
        lev0_t_e = tree.levels[0]
        l_leaf_list: list[np.ndarray] = []
        c_leaf_list: list[np.ndarray] = []
        diag_idx_0: dict[int, int] = {}
        for kp_d in range(lev0_t_e.n_list1_pairs):
            bt_d = int(lev0_t_e.list1_tgt[kp_d])
            bs_d = int(lev0_t_e.list1_src[kp_d])
            if bt_d == bs_d:
                diag_idx_0[bt_d] = kp_d
        for b in range(n_leaves):
            rb = int(ranks_list[0][b])
            if rb <= 0:
                l_leaf_list.append(np.zeros((0, 0), dtype=np.float64))
                c_leaf_list.append(np.zeros((0, 0), dtype=np.float64))
                continue
            g_b = list1_blocks_0[diag_idx_0[b], :rb, :rb]
            l_b = _safe_spd_cholesky_factor(g_b)
            c_b = sla.solve_triangular(
                l_b, np.eye(rb, dtype=np.float64), lower=True, check_finite=False
            )
            l_leaf_list.append(l_b)
            c_leaf_list.append(c_b)
            leaf_q_list[b] = np.ascontiguousarray(
                leaf_q_list[b] @ c_b.T, dtype=np.float64
            )
            sb = int(skel_counts_list[0][b])
            if is_vec:
                assert (
                    vec_mono_levels is not None
                    and vec_mono_src_levels is not None
                )
                for ci in range(n_comp):
                    vec_mono_levels[0][b, ci, :rb, :sb] = (
                        c_b @ vec_mono_levels[0][b, ci, :rb, :sb]
                    )
                    vec_mono_src_levels[0][b, ci, :rb, :sb] = (
                        c_b @ vec_mono_src_levels[0][b, ci, :rb, :sb]
                    )
            else:
                mono_levels[0][b, :rb, :sb] = (
                    c_b @ mono_levels[0][b, :rb, :sb]
                )
                mono_src_levels[0][b, :rb, :sb] = (
                    c_b @ mono_src_levels[0][b, :rb, :sb]
                )
                for a in range(dim):
                    dip_levels[0][b, a, :rb, :sb] = (
                        c_b @ dip_levels[0][b, a, :rb, :sb]
                    )
                    if curl_levels is not None:
                        curl_levels[0][b, a, :rb, :sb] = (
                            c_b @ curl_levels[0][b, a, :rb, :sb]
                        )
            if r1_levels is not None:
                r1_levels[0][b, :, :rb] = r1_levels[0][b, :, :rb] @ c_b.T
        for kp_d in range(lev0_t_e.n_list1_pairs):
            bt_d = int(lev0_t_e.list1_tgt[kp_d])
            bs_d = int(lev0_t_e.list1_src[kp_d])
            rt_d = int(ranks_list[0][bt_d])
            rs_d = int(ranks_list[0][bs_d])
            if rt_d > 0 and rs_d > 0:
                blk_e = (
                    c_leaf_list[bt_d]
                    @ list1_blocks_0[kp_d, :rt_d, :rs_d]
                    @ c_leaf_list[bs_d].T
                )
                if bt_d == bs_d:
                    blk_e = 0.5 * (blk_e + blk_e.T)
                list1_blocks_0[kp_d, :rt_d, :rs_d] = blk_e
        if sym_enforce:
            list1_blocks_0 = _symmetrize_box_pair_blocks(
                lev0_t_e.list1_tgt,
                lev0_t_e.list1_src,
                list1_blocks_0,
                in_place=True,
                use_compiled_c=config.use_compiled_c,
                n_threads=config.n_threads,
            )
        if n_eff_levels > 1 and transfer_levels[1] is not None:
            t1 = transfer_levels[1].copy()
            p_of_0 = tree.levels[0].parent_of
            assert p_of_0 is not None
            for c in range(n_leaves):
                rc = int(ranks_list[0][c])
                rp = int(ranks_list[1][int(p_of_0[c])])
                if rc > 0 and rp > 0:
                    t1[c, :rp, :rc] = t1[c, :rp, :rc] @ l_leaf_list[c]
            transfer_levels[1] = t1
    near_ms = (time.perf_counter() - t_near0) * 1e3

    # ------------------------------------------------------------------
    # Stage 3: List-2 M2L blocks + upward exact Galerkin near assembly
    # ------------------------------------------------------------------
    t_l2_0 = time.perf_counter()
    list1_blocks_levels: list[np.ndarray] = [list1_blocks_0]
    list2_blocks_levels: list[np.ndarray] = []
    mf_vec_l2_flags: list[bool] = []

    a_tilde_perm: np.ndarray | None = None
    if (
        exact_galerkin_matrix is not None
        and config.list2_mode == "exact_galerkin"
    ):
        a_p = exact_galerkin_matrix[np.ix_(tree.perm, tree.perm)].astype(
            dt, copy=False
        )
        if config.use_weight_scaling:
            a_mat = (sqrt_w_p[:, None] * a_p) * inv_sqrt_w_p[None, :]
        else:
            a_mat = a_p
        if sym_enforce:
            a_mat = 0.5 * (a_mat + a_mat.T)
        a_tilde_perm = a_mat

    fine_to_lev_q: list[list[np.ndarray]] | None = None
    if a_tilde_perm is not None:
        fine_to_lev_q = [leaf_q_list]
        box_node_idx: list[list[np.ndarray]] = [
            [
                np.arange(int(tree.leaf_starts[b]), int(tree.leaf_ends[b]))
                for b in range(n_leaves)
            ]
        ]

    for lev in range(n_eff_levels):
        t_lev = tree.levels[lev]
        if lev > 0:
            c_lev = tree.levels[lev - 1]
            p_of = c_lev.parent_of
            assert p_of is not None
            t_mat = transfer_levels[lev]
            assert t_mat is not None
            r_p = r_pad_list[lev]

            pair_to_idx: dict[tuple[int, int], int] = {
                (int(ti), int(si)): idx
                for idx, (ti, si) in enumerate(
                    zip(t_lev.list1_tgt, t_lev.list1_src, strict=True)
                )
            }
            p_l1 = np.zeros((t_lev.n_list1_pairs, r_p, r_p), dtype=dt)
            lib_c_up = (
                _get_mg_compiled_lib()
                if (config.use_compiled_c and not is_complex)
                else None
            )
            n_p_boxes = int(t_lev.n_boxes)
            p_pair_keys = (
                t_lev.list1_tgt.astype(np.int64) * n_p_boxes
                + t_lev.list1_src.astype(np.int64)
            )
            p_pair_ord = np.argsort(p_pair_keys)
            p_pair_sorted = p_pair_keys[p_pair_ord]

            assert p_of is not None and t_mat is not None

            def _accum_child_pairs_into_p_l1(
                c_tgts_in: np.ndarray,
                c_srcs_in: np.ndarray,
                c_blks_in: np.ndarray,
                *,
                _p_of: np.ndarray = p_of,
                _n_p_boxes: int = n_p_boxes,
                _p_pair_ord: np.ndarray = p_pair_ord,
                _p_pair_sorted: np.ndarray = p_pair_sorted,
                _lib_c_up: Any = lib_c_up,
                _n_p_l1: int = int(t_lev.n_list1_pairs),
                _t_mat: np.ndarray = t_mat,
                _r_c_cur: int = int(r_pad_list[lev - 1]),
                _r_p_cur: int = int(r_p),
                _p_l1: np.ndarray = p_l1,
            ) -> None:
                if c_tgts_in.size == 0:
                    return
                pt = _p_of[c_tgts_in]
                ps = _p_of[c_srcs_in]
                c_pkeys = pt.astype(np.int64) * _n_p_boxes + ps.astype(
                    np.int64
                )
                pidx_arr = _p_pair_ord[
                    np.searchsorted(_p_pair_sorted, c_pkeys)
                ]
                if _lib_c_up is not None:
                    ord_g = np.argsort(pidx_arr, kind="mergesort")
                    pidx_s = pidx_arr[ord_g]
                    counts_g = np.bincount(pidx_s, minlength=_n_p_l1)
                    g_ptr = np.zeros(_n_p_l1 + 1, dtype=np.int32)
                    np.cumsum(counts_g, out=g_ptr[1:])
                    ct_g = np.ascontiguousarray(
                        c_tgts_in[ord_g], dtype=np.int32
                    )
                    cs_g = np.ascontiguousarray(
                        c_srcs_in[ord_g], dtype=np.int32
                    )
                    bk_g = np.ascontiguousarray(ord_g, dtype=np.int32)
                    t_mat_c = np.ascontiguousarray(
                        _t_mat, dtype=np.float64
                    )
                    c_blks_c = np.ascontiguousarray(
                        c_blks_in, dtype=np.float64
                    )
                    n_g = int(ct_g.size)
                    _set_mg_omp_threads(int(config.n_threads))
                    par_g = int(config.n_threads) != 1 and n_g >= 32
                    tmp_g = np.empty(
                        (n_g, _r_p_cur, _r_c_cur), dtype=np.float64
                    )
                    k_g1 = _get_mg_loopty_kernel(
                        "galerkin_upward_stage1", "<f8", parallel=par_g
                    )
                    k_g1(
                        ct_idx=ct_g,
                        bk_idx=bk_g,
                        t_mat=t_mat_c,
                        c_blks=c_blks_c,
                        tmp_out=tmp_g,
                    )
                    g_seq = np.arange(n_g, dtype=np.int32)
                    k_g2 = _get_mg_loopty_kernel(
                        "galerkin_upward_stage2",
                        "<f8",
                        parallel=(
                            int(config.n_threads) != 1 and _n_p_l1 >= 16
                        ),
                    )
                    k_g2(
                        cs_idx=_mg_rows_view(cs_g, offsets=g_ptr),
                        g_idx=_mg_rows_view(g_seq, offsets=g_ptr),
                        tmp_in=tmp_g,
                        t_mat=t_mat_c,
                        p_l1=_p_l1,
                    )
                else:
                    proj = np.matmul(
                        np.matmul(_t_mat[c_tgts_in], c_blks_in),
                        np.swapaxes(_t_mat[c_srcs_in], -1, -2),
                    )
                    np.add.at(_p_l1, pidx_arr, proj)

            _accum_child_pairs_into_p_l1(
                c_lev.list1_tgt,
                c_lev.list1_src,
                list1_blocks_levels[lev - 1],
            )
            if mf_vec_l2_flags[lev - 1]:
                # Stream matrix-free child vector List-2 in <= 8 MiB chunks
                r_c_mf = int(r_pad_list[lev - 1])
                ch_pairs = max(1, 8_000_000 // max(1, r_c_mf * r_c_mf * 8))
                n_c_l2 = int(c_lev.list2_tgt.size)
                for k0_c in range(0, n_c_l2, ch_pairs):
                    k1_c = min(n_c_l2, k0_c + ch_pairs)
                    ct_ch = c_lev.list2_tgt[k0_c:k1_c]
                    cs_ch = c_lev.list2_src[k0_c:k1_c]
                    cb_ch = _eval_vec_list2_blocks_batched(
                        skel_coords_levels[lev - 1],
                        mono_levels[lev - 1],
                        mono_src_levels[lev - 1],
                        dip_levels[lev - 1],
                        ct_ch,
                        cs_ch,
                        spec,
                        float(complex(beta).real),
                        float(complex(gamma).real),
                        vec_mono_tgt=(
                            None
                            if vec_mono_levels is None
                            else vec_mono_levels[lev - 1]
                        ),
                        vec_mono_src=(
                            None
                            if vec_mono_src_levels is None
                            else vec_mono_src_levels[lev - 1]
                        ),
                        rank1_vec_levels=(
                            None if r1_levels is None else r1_levels[lev - 1]
                        ),
                        rank1_alpha=rank1_stab_alpha,
                        use_compiled_c=config.use_compiled_c,
                        n_threads=config.n_threads,
                    )
                    _accum_child_pairs_into_p_l1(ct_ch, cs_ch, cb_ch)
            else:
                _accum_child_pairs_into_p_l1(
                    c_lev.list2_tgt,
                    c_lev.list2_src,
                    list2_blocks_levels[lev - 1],
                )
            if sym_enforce:
                p_l1 = _symmetrize_box_pair_blocks(
                    t_lev.list1_tgt,
                    t_lev.list1_src,
                    p_l1,
                    in_place=True,
                    use_compiled_c=config.use_compiled_c,
                    n_threads=config.n_threads,
                )
            if use_energy_ortho:
                # Energy-orthonormalize parent box bases at level lev via
                # Cholesky of diagonal block p_l1[(p, p)] so T_p A T_p^T = I
                n_p_e = t_lev.n_boxes
                l_p_list: list[np.ndarray] = []
                c_p_list: list[np.ndarray] = []
                t_cur = t_mat.copy()
                c_ptr_e = t_lev.children_ptr
                c_ids_e = t_lev.children_ids
                assert c_ptr_e is not None and c_ids_e is not None
                for p_b in range(n_p_e):
                    rp_b = int(ranks_list[lev][p_b])
                    if rp_b <= 0:
                        l_p_list.append(np.zeros((0, 0), dtype=np.float64))
                        c_p_list.append(np.zeros((0, 0), dtype=np.float64))
                        continue
                    g_p = p_l1[pair_to_idx[(p_b, p_b)], :rp_b, :rp_b]
                    l_p = _safe_spd_cholesky_factor(g_p)
                    c_p = sla.solve_triangular(
                        l_p,
                        np.eye(rp_b, dtype=np.float64),
                        lower=True,
                        check_finite=False,
                    )
                    l_p_list.append(l_p)
                    c_p_list.append(c_p)
                    for idx_ch in range(
                        int(c_ptr_e[p_b]), int(c_ptr_e[p_b + 1])
                    ):
                        cid = int(c_ids_e[idx_ch])
                        rc_id = int(ranks_list[lev - 1][cid])
                        if rc_id > 0:
                            t_cur[cid, :rp_b, :rc_id] = (
                                c_p @ t_cur[cid, :rp_b, :rc_id]
                            )
                    sp_b = int(skel_counts_list[lev][p_b])
                    if is_vec:
                        assert (
                            vec_mono_levels is not None
                            and vec_mono_src_levels is not None
                        )
                        for ci in range(n_comp):
                            vec_mono_levels[lev][p_b, ci, :rp_b, :sp_b] = (
                                c_p
                                @ vec_mono_levels[lev][
                                    p_b, ci, :rp_b, :sp_b
                                ]
                            )
                            vec_mono_src_levels[lev][
                                p_b, ci, :rp_b, :sp_b
                            ] = (
                                c_p
                                @ vec_mono_src_levels[lev][
                                    p_b, ci, :rp_b, :sp_b
                                ]
                            )
                    else:
                        mono_levels[lev][p_b, :rp_b, :sp_b] = (
                            c_p @ mono_levels[lev][p_b, :rp_b, :sp_b]
                        )
                        mono_src_levels[lev][p_b, :rp_b, :sp_b] = (
                            c_p @ mono_src_levels[lev][p_b, :rp_b, :sp_b]
                        )
                        for a in range(dim):
                            dip_levels[lev][p_b, a, :rp_b, :sp_b] = (
                                c_p @ dip_levels[lev][p_b, a, :rp_b, :sp_b]
                            )
                            if curl_levels is not None:
                                curl_levels[lev][p_b, a, :rp_b, :sp_b] = (
                                    c_p
                                    @ curl_levels[lev][
                                        p_b, a, :rp_b, :sp_b
                                    ]
                                )
                    if r1_levels is not None:
                        r1_levels[lev][p_b, :, :rp_b] = (
                            r1_levels[lev][p_b, :, :rp_b] @ c_p.T
                        )
                transfer_levels[lev] = t_cur
                t_mat = t_cur
                for kp_e in range(t_lev.n_list1_pairs):
                    bt_e = int(t_lev.list1_tgt[kp_e])
                    bs_e = int(t_lev.list1_src[kp_e])
                    rt_e = int(ranks_list[lev][bt_e])
                    rs_e = int(ranks_list[lev][bs_e])
                    if rt_e > 0 and rs_e > 0:
                        blk_pe = (
                            c_p_list[bt_e]
                            @ p_l1[kp_e, :rt_e, :rs_e]
                            @ c_p_list[bs_e].T
                        )
                        if bt_e == bs_e:
                            blk_pe = 0.5 * (blk_pe + blk_pe.T)
                        p_l1[kp_e, :rt_e, :rs_e] = blk_pe
                if sym_enforce:
                    p_l1 = _symmetrize_box_pair_blocks(
                        t_lev.list1_tgt,
                        t_lev.list1_src,
                        p_l1,
                        in_place=True,
                        use_compiled_c=config.use_compiled_c,
                        n_threads=config.n_threads,
                    )
                t_nxt_raw = (
                    transfer_levels[lev + 1]
                    if lev + 1 < n_eff_levels
                    else None
                )
                if t_nxt_raw is not None:
                    t_nxt = t_nxt_raw.copy()
                    p_of_cur = t_lev.parent_of
                    assert p_of_cur is not None
                    for p_b in range(n_p_e):
                        rp_b = int(ranks_list[lev][p_b])
                        r_gp = int(ranks_list[lev + 1][int(p_of_cur[p_b])])
                        if rp_b > 0 and r_gp > 0:
                            t_nxt[p_b, :r_gp, :rp_b] = (
                                t_nxt[p_b, :r_gp, :rp_b] @ l_p_list[p_b]
                            )
                    transfer_levels[lev + 1] = t_nxt
            list1_blocks_levels.append(p_l1)

            if fine_to_lev_q is not None:
                prev_q = fine_to_lev_q[lev - 1]
                prev_idx = box_node_idx[lev - 1]
                c_ptr = t_lev.children_ptr
                c_ids = t_lev.children_ids
                assert c_ptr is not None and c_ids is not None
                cur_q_list: list[np.ndarray] = []
                cur_idx_list: list[np.ndarray] = []
                for p in range(t_lev.n_boxes):
                    kids = c_ids[int(c_ptr[p]) : int(c_ptr[p + 1])]
                    rp = int(ranks_list[lev][p])
                    idx_cat = np.concatenate([prev_idx[int(c)] for c in kids])
                    q_pieces = [
                        prev_q[int(c)]
                        @ t_mat[
                            int(c), :rp, : int(ranks_list[lev - 1][int(c)])
                        ].T
                        for c in kids
                    ]
                    cur_idx_list.append(idx_cat)
                    cur_q_list.append(np.vstack(q_pieces))
                fine_to_lev_q.append(cur_q_list)
                box_node_idx.append(cur_idx_list)

        # Build List-2 blocks at this level
        if a_tilde_perm is not None and fine_to_lev_q is not None:
            r_cur = r_pad_list[lev]
            l2_blks = np.zeros((t_lev.n_list2_pairs, r_cur, r_cur), dtype=dt)
            cur_q = fine_to_lev_q[lev]
            cur_idx = box_node_idx[lev]
            for k_p in range(t_lev.n_list2_pairs):
                bt = int(t_lev.list2_tgt[k_p])
                bs = int(t_lev.list2_src[k_p])
                qt = cur_q[bt]
                qs = cur_q[bs]
                rt = qt.shape[1]
                rs = qs.shape[1]
                sub = a_tilde_perm[np.ix_(cur_idx[bt], cur_idx[bs])]
                l2_blks[k_p, :rt, :rs] = qt.T @ sub @ qs
            if sym_enforce:
                l2_blks = _symmetrize_box_pair_blocks(
                    t_lev.list2_tgt,
                    t_lev.list2_src,
                    l2_blks,
                    in_place=True,
                    use_compiled_c=config.use_compiled_c,
                    n_threads=config.n_threads,
                )
            list2_blocks_levels.append(l2_blks)
            mf_vec_l2_flags.append(False)
        elif is_vec:
            r_cur_v = r_pad_list[lev]
            est_l2_bytes = int(t_lev.n_list2_pairs) * r_cur_v * r_cur_v * 8
            if (
                lev < n_eff_levels - 1
                and est_l2_bytes > 8_000_000
                and t_lev.n_list2_pairs > 0
            ):
                list2_blocks_levels.append(
                    np.zeros((0, r_cur_v, r_cur_v), dtype=dt)
                )
                mf_vec_l2_flags.append(True)
            else:
                l2_blks = _eval_vec_list2_blocks_batched(
                    skel_coords_levels[lev],
                    mono_levels[lev],
                    mono_src_levels[lev],
                    dip_levels[lev],
                    t_lev.list2_tgt,
                    t_lev.list2_src,
                    spec,
                    float(complex(beta).real),
                    float(complex(gamma).real),
                    vec_mono_tgt=(
                        None
                        if vec_mono_levels is None
                        else vec_mono_levels[lev]
                    ),
                    vec_mono_src=(
                        None
                        if vec_mono_src_levels is None
                        else vec_mono_src_levels[lev]
                    ),
                    rank1_vec_levels=(
                        None if r1_levels is None else r1_levels[lev]
                    ),
                    rank1_alpha=rank1_stab_alpha,
                    use_compiled_c=config.use_compiled_c,
                    n_threads=config.n_threads,
                )
                if sym_enforce:
                    l2_blks = _symmetrize_box_pair_blocks(
                        t_lev.list2_tgt,
                        t_lev.list2_src,
                        l2_blks,
                        in_place=True,
                        use_compiled_c=config.use_compiled_c,
                        n_threads=config.n_threads,
                    )
                list2_blocks_levels.append(l2_blks)
                mf_vec_l2_flags.append(False)
        else:
            l2_blks = _eval_list2_blocks_batched(
                skel_coords_levels[lev],
                mono_levels[lev],
                mono_src_levels[lev],
                dip_levels[lev],
                t_lev.list2_tgt,
                t_lev.list2_src,
                spec,
                complex(beta),
                complex(gamma),
                dt,
                hypersingular_curl_m=(
                    None if curl_levels is None else curl_levels[lev]
                ),
                rank1_vec_levels=(
                    None if r1_levels is None else r1_levels[lev]
                ),
                rank1_alpha=rank1_stab_alpha,
                use_compiled_c=config.use_compiled_c,
                n_threads=config.n_threads,
            )
            if sym_enforce:
                l2_blks = _symmetrize_box_pair_blocks(
                    t_lev.list2_tgt,
                    t_lev.list2_src,
                    l2_blks,
                    in_place=True,
                    use_compiled_c=config.use_compiled_c,
                    n_threads=config.n_threads,
                )
            list2_blocks_levels.append(l2_blks)
            mf_vec_l2_flags.append(False)

    list2_ms = (time.perf_counter() - t_l2_0) * 1e3

    # ------------------------------------------------------------------
    # Stage 4: Local smoothers (Jacobi / Schwarz / List-1 Strong / SGS / Hat)
    # ------------------------------------------------------------------
    t_sm0 = time.perf_counter()
    st.a_tilde_perm = a_tilde_perm
    st.box_node_idx = box_node_idx
    st.compiled_c_used = compiled_c_used
    st.fine_to_lev_q = fine_to_lev_q
    st.leaf_d0_blocks = leaf_d0_blocks
    st.leaf_l1_fine = leaf_l1_fine
    st.list1_blocks_0 = list1_blocks_0
    st.list1_blocks_levels = list1_blocks_levels
    st.list2_blocks_levels = list2_blocks_levels
    st.list2_ms = list2_ms
    st.mf_vec_l2_flags = mf_vec_l2_flags
    st.near_ms = near_ms
    st.t_sm0 = t_sm0
