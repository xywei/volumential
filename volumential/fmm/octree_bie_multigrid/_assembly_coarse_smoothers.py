# SPDX-License-Identifier: MIT
"""Stage 4B of octree multigrid assembly: coarse smoothers and hat levels."""

from __future__ import annotations

import time

import numpy as np
from scipy import sparse as sps

from volumential.fmm._omg_bie_kernels import (
    load_omg_bie_aot_helpers as _get_mg_compiled_lib,
)
from volumential.fmm.octree_bie_multigrid._assembly_leaf_basis import _AssemblyState
from volumential.fmm.octree_bie_multigrid.kernels import (
    _build_bsr_from_box_pairs,
    _eval_list2_blocks_batched,
    _eval_list2_skel_kernels,
    _eval_vec_list2_blocks_batched,
    _eval_vec_list2_skel_kernels,
)
from volumential.fmm.octree_bie_multigrid.linalg import (
    _batch_ras_own_rows,
    _compute_block_norm,
    _safe_invert_small_block,
    _safe_invert_spd_block,
    _safe_invert_spd_pinv_block,
)
from volumential.fmm.octree_bie_multigrid.types import (
    OrthonormalBoxLevel,
    TrilinearHatLevel,
    _mg_arr_f64,
    _mg_arr_i64,
)


def run_stage4b_coarse_smoothers(st: _AssemblyState) -> None:
    """Run Stage 4B: coarse smoothers, hat levels, and energy parent detail."""
    a_tilde_perm = st.a_tilde_perm
    beta = st.beta
    box_node_idx = st.box_node_idx
    config = st.config
    curl_levels = st.curl_levels
    dim = st.dim
    dip_levels = st.dip_levels
    dt = st.dt
    exclude_r1_in_smoother = st.exclude_r1_in_smoother
    fine_to_lev_q = st.fine_to_lev_q
    gamma = st.gamma
    hat_box_vids = st.hat_box_vids
    hat_e_mats = st.hat_e_mats
    hat_e_mats_t = st.hat_e_mats_t
    hat_levels_out = st.hat_levels_out
    hat_prolong_v = st.hat_prolong_v
    hat_restrict_v = st.hat_restrict_v
    hat_vert_coords = st.hat_vert_coords
    is_complex = st.is_complex
    is_vec = st.is_vec
    list1_blocks_levels = st.list1_blocks_levels
    list2_blocks_levels = st.list2_blocks_levels
    mf_vec_l2_flags = st.mf_vec_l2_flags
    mono_levels = st.mono_levels
    mono_src_levels = st.mono_src_levels
    n_corners = st.n_corners
    n_eff_levels = st.n_eff_levels
    ortho_levels = st.ortho_levels
    r1_levels = st.r1_levels
    r_pad_list = st.r_pad_list
    rank1_stab_alpha = st.rank1_stab_alpha
    ranks_list = st.ranks_list
    s_pad_list = st.s_pad_list
    schwarz_mode = st.schwarz_mode
    skel_coords_levels = st.skel_coords_levels
    skel_counts_list = st.skel_counts_list
    skel_j_levels = st.skel_j_levels
    spec = st.spec
    strong_norm = st.strong_norm
    strong_tol = st.strong_tol
    sym_enforce = st.sym_enforce
    t_sm0 = st.t_sm0
    transfer_levels = st.transfer_levels
    tree = st.tree
    use_energy_ortho = st.use_energy_ortho
    use_hat = st.use_hat
    vec_mono_levels = st.vec_mono_levels
    vec_mono_src_levels = st.vec_mono_src_levels
    want_schwarz = st.want_schwarz
    want_sgs = st.want_sgs
    want_strong_l1 = st.want_strong_l1
    n_pruned_hat_modes = 0
    level_coupled_fracs: list[float] = []
    energy_parent_detail_levels: list[
        tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...]
    ] = []
    energy_cross_detail_levels: list[
        tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...]
    ] = []

    for lev in range(n_eff_levels):
        t_lev = tree.levels[lev]
        n_b = t_lev.n_boxes
        r_p = r_pad_list[lev]
        ranks = ranks_list[lev]
        ends = np.cumsum(ranks, dtype=np.int64)
        starts = ends - ranks
        l1_blks = list1_blocks_levels[lev]

        d_inv = np.zeros((n_b, r_p, r_p), dtype=dt)
        d_blks = np.zeros((n_b, r_p, r_p), dtype=dt)
        d_scal_inv = np.zeros((n_b, r_p), dtype=dt)
        l1_map: dict[tuple[int, int], np.ndarray] = {}
        gs_lo: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(n_b)]
        gs_hi: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(n_b)]
        neigh_c: list[list[int]] = [[] for _ in range(n_b)]

        for k_p in range(t_lev.n_list1_pairs):
            bt = int(t_lev.list1_tgt[k_p])
            bs = int(t_lev.list1_src[k_p])
            rt = int(ranks[bt])
            rs = int(ranks[bs])
            blk_act = l1_blks[k_p, :rt, :rs]
            l1_map[(bt, bs)] = blk_act
            neigh_c[bt].append(bs)
            if bt == bs:
                if rt > 0:
                    d_blks[bt, :rt, :rt] = blk_act
                    if not use_hat:
                        blk_sm = blk_act
                        if (
                            exclude_r1_in_smoother
                            and r1_levels is not None
                            and lev < n_eff_levels - 1
                        ):
                            r1_b_c = r1_levels[lev][bt, :, :rt]
                            blk_sm = blk_act - rank1_stab_alpha * (
                                r1_b_c.T @ r1_b_c
                            )
                        d_inv[bt, :rt, :rt] = _safe_invert_small_block(
                            blk_sm, symmetrize=sym_enforce
                        )
                    dg = np.diag(blk_act)
                    d_scal_inv[bt, :rt] = 1.0 / np.where(
                        np.abs(dg) > 1e-14, dg, 1.0
                    )
            elif want_sgs and not use_hat:
                if bs < bt:
                    gs_lo[bt].append((bs, blk_act))
                else:
                    gs_hi[bt].append((bs, blk_act))

        # Build coarse overlapping Schwarz OR selective List-1 strong-coupling
        c_sw_patches: list[tuple[np.ndarray, np.ndarray]] = []
        c_sw_invs: list[np.ndarray] = []
        c_sw_ov: np.ndarray | None = None
        c_coupled_mask: np.ndarray | None = None
        if (want_schwarz or want_strong_l1) and lev < n_eff_levels - 1:
            l2_blks_lev = list2_blocks_levels[lev]
            l2_map: dict[tuple[int, int], np.ndarray] = {}
            for k_p2 in range(int(l2_blks_lev.shape[0])):
                bt2 = int(t_lev.list2_tgt[k_p2])
                bs2 = int(t_lev.list2_src[k_p2])
                l2_map[(bt2, bs2)] = l2_blks_lev[
                    k_p2, : int(ranks[bt2]), : int(ranks[bs2])
                ]

            strong_c: list[list[int]] = [[] for _ in range(n_b)]
            if want_strong_l1:
                n_l1_c = int(t_lev.n_list1_pairs)
                c_pair_norms = np.zeros(n_l1_c, dtype=np.float64)
                has_c_r1_sub = (
                    r1_levels is not None and abs(rank1_stab_alpha) > 0.0
                )
                r1_lev_cur = (
                    r1_levels[lev]
                    if (has_c_r1_sub and r1_levels is not None)
                    else None
                )
                lib_c_cn = (
                    _get_mg_compiled_lib()
                    if (config.use_compiled_c and not is_complex)
                    else None
                )
                if lib_c_cn is not None and n_l1_c > 0:
                    cn_rows = np.empty(n_l1_c, dtype=np.int64)
                    cn_cols = np.empty(n_l1_c, dtype=np.int64)
                    cn_offs = np.zeros(n_l1_c, dtype=np.int64)
                    cn_parts: list[np.ndarray] = []
                    cn_cur = 0
                    for k_p in range(n_l1_c):
                        bt_c = int(t_lev.list1_tgt[k_p])
                        bs_c = int(t_lev.list1_src[k_p])
                        blk_raw = l1_map[(bt_c, bs_c)]
                        if r1_lev_cur is not None:
                            rt_c, rs_c = blk_raw.shape
                            blk_raw = blk_raw - rank1_stab_alpha * (
                                r1_lev_cur[bt_c, :, :rt_c].T
                                @ r1_lev_cur[bs_c, :, :rs_c]
                            )
                        blk_c = np.ascontiguousarray(
                            blk_raw, dtype=np.float64
                        )
                        cn_rows[k_p] = blk_c.shape[0]
                        cn_cols[k_p] = blk_c.shape[1]
                        cn_offs[k_p] = cn_cur
                        cn_parts.append(blk_c.ravel())
                        cn_cur += int(blk_c.size)
                    cn_data = (
                        np.concatenate(cn_parts)
                        if cn_parts
                        else np.zeros(1, dtype=np.float64)
                    )
                    lib_c_cn.mg_compute_block_norms_f64(
                        int(n_l1_c),
                        _mg_arr_i64(cn_rows),
                        _mg_arr_i64(cn_cols),
                        _mg_arr_i64(cn_offs),
                        _mg_arr_f64(cn_data),
                        0 if strong_norm == "frobenius" else 1,
                        _mg_arr_f64(c_pair_norms),
                        int(config.n_threads),
                    )
                else:
                    for k_p in range(n_l1_c):
                        bt_c = int(t_lev.list1_tgt[k_p])
                        bs_c = int(t_lev.list1_src[k_p])
                        blk_raw = l1_map[(bt_c, bs_c)]
                        if r1_lev_cur is not None:
                            rt_c, rs_c = blk_raw.shape
                            blk_raw = blk_raw - rank1_stab_alpha * (
                                r1_lev_cur[bt_c, :, :rt_c].T
                                @ r1_lev_cur[bs_c, :, :rs_c]
                            )
                        c_pair_norms[k_p] = _compute_block_norm(
                            blk_raw, strong_norm
                        )
                diag_nrm_c = np.zeros(n_b, dtype=np.float64)
                c_nrm_map: dict[tuple[int, int], float] = {}
                for k_p in range(n_l1_c):
                    bt_c = int(t_lev.list1_tgt[k_p])
                    bs_c = int(t_lev.list1_src[k_p])
                    if bt_c == bs_c:
                        diag_nrm_c[bt_c] = float(c_pair_norms[k_p])
                    else:
                        c_nrm_map[(bt_c, bs_c)] = float(c_pair_norms[k_p])
                for (bt_c, bs_c), nrm_off in c_nrm_map.items():
                    r_fwd = nrm_off / max(diag_nrm_c[bt_c], 1e-30)
                    r_rev = c_nrm_map.get((bs_c, bt_c), 0.0) / max(
                        diag_nrm_c[bs_c], 1e-30
                    )
                    if max(r_fwd, r_rev) > strong_tol:
                        strong_c[bt_c].append(bs_c)
                c_coupled_mask = np.zeros(n_b, dtype=bool)

            ov_c = np.zeros((n_b, r_p), dtype=np.float64)
            c_ras_chunk_limit = 32 * 1024 * 1024
            c_ras_b_ids: list[int] = []
            c_ras_mats: list[np.ndarray] = []
            c_ras_owns: list[tuple[int, int]] = []
            c_ras_bytes = 0

            def _flush_coarse_ras_chunk(
                _b_ids: list[int] = c_ras_b_ids,
                _mats: list[np.ndarray] = c_ras_mats,
                _owns: list[tuple[int, int]] = c_ras_owns,
                _out_invs: list[np.ndarray] = c_sw_invs,
            ) -> None:
                nonlocal c_ras_bytes
                if not _mats:
                    return
                c_ras_sols = _batch_ras_own_rows(
                    _mats,
                    _owns,
                    use_compiled_c=config.use_compiled_c,
                    n_threads=config.n_threads,
                )
                for b_id, sol_r in zip(_b_ids, c_ras_sols, strict=True):
                    _out_invs[b_id] = sol_r
                _b_ids.clear()
                _mats.clear()
                _owns.clear()
                c_ras_bytes = 0
            for b in range(n_b):
                if want_strong_l1:
                    assert c_coupled_mask is not None
                    if not strong_c[b]:
                        # Smooth coarse box: reuse diag_box_inv[b]!
                        c_sw_patches.append(
                            (
                                np.empty(0, dtype=np.int64),
                                np.empty(0, dtype=np.int64),
                            )
                        )
                        c_sw_invs.append(np.empty((0, 0), dtype=dt))
                        if schwarz_mode == "as":
                            ov_c[b, : int(ranks[b])] += 1.0
                        continue
                    c_coupled_mask[b] = True
                    cands = [b, *sorted(set(strong_c[b]))]
                else:
                    cands = sorted(set(neigh_c[b]))
                    if b not in cands:
                        cands.insert(0, b)

                b_ids_l: list[int] = []
                m_ids_l: list[int] = []
                box_sl: list[tuple[int, int, int]] = []
                p_off = 0
                own_sl = (0, 0)
                for nb in cands:
                    rn = int(ranks[nb])
                    if rn == 0:
                        continue
                    b_ids_l.extend([nb] * rn)
                    m_ids_l.extend(range(rn))
                    box_sl.append((nb, p_off, p_off + rn))
                    if nb == b:
                        own_sl = (p_off, p_off + rn)
                    p_off += rn
                b_arr = np.asarray(b_ids_l, dtype=np.int64)
                m_arr = np.asarray(m_ids_l, dtype=np.int64)
                a_p = np.zeros((p_off, p_off), dtype=dt)
                for bt_n, r0_n, r1_n in box_sl:
                    for bs_n, c0_n, c1_n in box_sl:
                        blk_pair = l1_map.get((bt_n, bs_n))
                        if blk_pair is None:
                            blk_pair = l2_map.get((bt_n, bs_n))
                        if blk_pair is not None:
                            a_p[r0_n:r1_n, c0_n:c1_n] = blk_pair
                        elif (
                            a_tilde_perm is not None
                            and fine_to_lev_q is not None
                        ):
                            qt_n = fine_to_lev_q[lev][bt_n]
                            qs_n = fine_to_lev_q[lev][bs_n]
                            sub_n = a_tilde_perm[
                                np.ix_(
                                    box_node_idx[lev][bt_n],
                                    box_node_idx[lev][bs_n],
                                )
                            ]
                            a_p[r0_n:r1_n, c0_n:c1_n] = qt_n.T @ sub_n @ qs_n
                        elif is_vec:
                            blk_far = _eval_vec_list2_blocks_batched(
                                skel_coords_levels[lev],
                                mono_levels[lev],
                                mono_src_levels[lev],
                                dip_levels[lev],
                                np.array([bt_n], dtype=np.int64),
                                np.array([bs_n], dtype=np.int64),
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
                                    None
                                    if r1_levels is None
                                    else r1_levels[lev]
                                ),
                                rank1_alpha=rank1_stab_alpha,
                            )
                            a_p[r0_n:r1_n, c0_n:c1_n] = blk_far[
                                0, : (r1_n - r0_n), : (c1_n - c0_n)
                            ]
                        else:
                            blk_far = _eval_list2_blocks_batched(
                                skel_coords_levels[lev],
                                mono_levels[lev],
                                mono_src_levels[lev],
                                dip_levels[lev],
                                np.array([bt_n], dtype=np.int64),
                                np.array([bs_n], dtype=np.int64),
                                spec,
                                complex(beta),
                                complex(gamma),
                                dt,
                                hypersingular_curl_m=(
                                    None
                                    if curl_levels is None
                                    else curl_levels[lev]
                                ),
                                rank1_vec_levels=(
                                    None
                                    if r1_levels is None
                                    else r1_levels[lev]
                                ),
                                rank1_alpha=rank1_stab_alpha,
                            )
                            a_p[r0_n:r1_n, c0_n:c1_n] = blk_far[
                                0, : (r1_n - r0_n), : (c1_n - c0_n)
                            ]
                if exclude_r1_in_smoother and r1_levels is not None:
                    r1_p_parts = [
                        r1_levels[lev][nb_p, :, : (r1_p_e - r0_p_e)]
                        for nb_p, r0_p_e, r1_p_e in box_sl
                    ]
                    if r1_p_parts:
                        r1_p_cat = np.concatenate(r1_p_parts, axis=1)
                        a_p = a_p - rank1_stab_alpha * (
                            r1_p_cat.T @ r1_p_cat
                        )
                c_sw_patches.append((b_arr, m_arr))
                if schwarz_mode == "as":
                    inv_p = (
                        _safe_invert_spd_block(a_p)
                        if not is_complex
                        else _safe_invert_small_block(a_p, symmetrize=False)
                    )
                    c_sw_invs.append(inv_p)
                    ov_c[b_arr, m_arr] += 1.0
                else:
                    c_sw_invs.append(np.empty((0, 0), dtype=dt))
                    c_ras_b_ids.append(b)
                    c_ras_mats.append(a_p)
                    c_ras_owns.append(own_sl)
                    c_ras_bytes += int(a_p.nbytes)
                    if c_ras_bytes >= c_ras_chunk_limit:
                        _flush_coarse_ras_chunk()
            _flush_coarse_ras_chunk()
            if schwarz_mode == "as":
                c_sw_ov = 1.0 / np.sqrt(np.maximum(ov_c, 1.0))
            if want_strong_l1 and c_coupled_mask is not None:
                level_coupled_fracs.append(
                    float(np.mean(c_coupled_mask)) if n_b > 0 else 0.0
                )
            elif want_schwarz:
                level_coupled_fracs.append(1.0 if n_b > 0 else 0.0)
        elif lev < n_eff_levels - 1:
            level_coupled_fracs.append(0.0)

        # Build parent-block energy-orthogonal detail smoothers
        if use_energy_ortho and lev < n_eff_levels - 1:
            p_tree_lev = tree.levels[lev + 1]
            c_ptr_p = p_tree_lev.children_ptr
            c_ids_p = p_tree_lev.children_ids
            t_nxt_e = transfer_levels[lev + 1]
            assert (
                c_ptr_p is not None
                and c_ids_p is not None
                and t_nxt_e is not None
            )
            p_det_list: list[
                tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
            ] = []
            for p_i in range(p_tree_lev.n_boxes):
                kids_p = c_ids_p[int(c_ptr_p[p_i]) : int(c_ptr_p[p_i + 1])]
                rp_i = int(ranks_list[lev + 1][p_i])
                b_l_p: list[int] = []
                m_l_p: list[int] = []
                c_sl_p: list[tuple[int, int, int]] = []
                off_p = 0
                for cid in kids_p:
                    c_int = int(cid)
                    rc_i = int(ranks[c_int])
                    if rc_i <= 0:
                        continue
                    b_l_p.extend([c_int] * rc_i)
                    m_l_p.extend(range(rc_i))
                    c_sl_p.append((c_int, off_p, off_p + rc_i))
                    off_p += rc_i
                if off_p == 0:
                    continue
                a_ch = np.zeros((off_p, off_p), dtype=np.float64)
                p_mat = np.zeros((off_p, rp_i), dtype=np.float64)
                for ct, r0_c, r1_c in c_sl_p:
                    p_mat[r0_c:r1_c, :] = t_nxt_e[
                        ct, :rp_i, : (r1_c - r0_c)
                    ].T
                    for cs, c0_c, c1_c in c_sl_p:
                        a_ch[r0_c:r1_c, c0_c:c1_c] = l1_map[(ct, cs)]
                a_ch = 0.5 * (a_ch + a_ch.T)
                a_ch_inv = _safe_invert_spd_block(a_ch)
                p_det_list.append(
                    (
                        np.asarray(b_l_p, dtype=np.int64),
                        np.asarray(m_l_p, dtype=np.int64),
                        a_ch_inv,
                        p_mat,
                    )
                )
            energy_parent_detail_levels.append(tuple(p_det_list))
            # Also add strictly SPD cross-parent coupled 2-box blocks when
            # non-sibling coarse boxes straddle a thin gap (||A_{bt,bs}|| > 0.68)
            p_of_e = t_lev.parent_of
            cross_list_e: list[
                tuple[np.ndarray, np.ndarray, np.ndarray]
            ] = []
            if p_of_e is not None:
                for kp_c in range(t_lev.n_list1_pairs):
                    bt_c = int(t_lev.list1_tgt[kp_c])
                    bs_c = int(t_lev.list1_src[kp_c])
                    if bt_c >= bs_c or int(p_of_e[bt_c]) == int(
                        p_of_e[bs_c]
                    ):
                        continue
                    rt_c = int(ranks[bt_c])
                    rs_c = int(ranks[bs_c])
                    if rt_c <= 0 or rs_c <= 0:
                        continue
                    blk_off = l1_map[(bt_c, bs_c)]
                    if float(np.linalg.norm(blk_off, ord=2)) <= 0.68:
                        continue
                    tot_c = rt_c + rs_c
                    a_cr = np.zeros((tot_c, tot_c), dtype=np.float64)
                    a_cr[:rt_c, :rt_c] = l1_map[(bt_c, bt_c)]
                    a_cr[:rt_c, rt_c:] = blk_off
                    a_cr[rt_c:, :rt_c] = blk_off.T
                    a_cr[rt_c:, rt_c:] = l1_map[(bs_c, bs_c)]
                    a_cr = 0.5 * (a_cr + a_cr.T)
                    a_cr_inv = _safe_invert_spd_block(a_cr)
                    b_cr = np.concatenate(
                        [
                            np.full(rt_c, bt_c, dtype=np.int64),
                            np.full(rs_c, bs_c, dtype=np.int64),
                        ]
                    )
                    m_cr = np.concatenate(
                        [
                            np.arange(rt_c, dtype=np.int64),
                            np.arange(rs_c, dtype=np.int64),
                        ]
                    )
                    cross_list_e.append((b_cr, m_cr, a_cr_inv))
            energy_cross_detail_levels.append(tuple(cross_list_e))

        l1_bsr = _build_bsr_from_box_pairs(
            l1_blks, t_lev.list1_tgt, t_lev.list1_src, n_b, n_b, r_p, r_p
        )
        l2_bsr = (
            _build_bsr_from_box_pairs(
                list2_blocks_levels[lev],
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.int64),
                n_b,
                n_b,
                r_p,
                r_p,
            )
            if mf_vec_l2_flags[lev]
            else _build_bsr_from_box_pairs(
                list2_blocks_levels[lev],
                t_lev.list2_tgt,
                t_lev.list2_src,
                n_b,
                n_b,
                r_p,
                r_p,
            )
        )
        r_bsr: sps.bsr_matrix | None = None
        p_bsr: sps.bsr_matrix | None = None
        if lev > 0:
            t_mat = transfer_levels[lev]
            assert t_mat is not None
            c_lev_t = tree.levels[lev - 1]
            p_of_c = c_lev_t.parent_of
            assert p_of_c is not None
            n_c = c_lev_t.n_boxes
            r_c = r_pad_list[lev - 1]
            c_idx = np.arange(n_c, dtype=np.int64)
            r_bsr = _build_bsr_from_box_pairs(
                t_mat, p_of_c, c_idx, n_b, n_c, r_p, r_c
            )
            p_bsr = _build_bsr_from_box_pairs(
                np.swapaxes(t_mat, -1, -2), c_idx, p_of_c, n_c, n_b, r_c, r_p
            )

        if use_hat:
            e_l = hat_e_mats[lev]
            et_l = hat_e_mats_t[lev]
            near_hat = (et_l @ l1_bsr.tocsr() @ e_l).tocsr()
            if sym_enforce:
                near_hat = (0.5 * (near_hat + near_hat.T)).tocsr()
            near_hat.sort_indices()
            dg_v = np.asarray(near_hat.diagonal(), dtype=np.float64)
            max_dg_v = float(np.max(np.abs(dg_v))) if dg_v.size > 0 else 1.0
            # Grazing/cut-hole vertex stability cutoff: prune zero-mass or
            # near-dependent cut coarse hat vertices on perforated surfaces.
            e_col_nrm = np.sqrt(
                np.asarray(e_l.power(2).sum(axis=0), dtype=np.float64).ravel()
            )
            max_col_nrm = (
                float(np.max(e_col_nrm)) if e_col_nrm.size > 0 else 1.0
            )
            safe_mask_v = (np.abs(dg_v) > 1e-9 * max(max_dg_v, 1.0)) & (
                e_col_nrm > 1e-8 * max(max_col_nrm, 1.0)
            )
            n_pruned_hat_modes += int(np.sum(~safe_mask_v))
            dg_inv_v = np.where(
                safe_mask_v,
                1.0 / np.where(safe_mask_v, dg_v, 1.0),
                0.0,
            )

            # Group sheet-tagged vertices sharing each geometric corner v
            # via vectorized integer-key sorting and direct CSR extraction
            vc_l = hat_vert_coords[lev]
            n_v_l = int(vc_l.shape[0])
            vs_groups: list[np.ndarray] = []
            vs_invs: list[np.ndarray] = []
            max_kv = 1
            nh_ip = np.ascontiguousarray(near_hat.indptr, dtype=np.int32)
            nh_ix = np.ascontiguousarray(near_hat.indices, dtype=np.int32)
            nh_dt = np.ascontiguousarray(near_hat.data, dtype=np.float64)
            if n_v_l > 0:
                vc_min = np.min(vc_l, axis=0)
                vc_sh = vc_l - vc_min[None, :]
                base_g = int(np.max(vc_sh)) + 2
                if dim == 2:
                    v_keys = vc_sh[:, 0] * base_g + vc_sh[:, 1]
                else:
                    v_keys = (
                        vc_sh[:, 0] * base_g + vc_sh[:, 1]
                    ) * base_g + vc_sh[:, 2]
                ord_v = np.argsort(v_keys, kind="mergesort")
                sk_v = v_keys[ord_v]
                splits = np.nonzero(np.diff(sk_v) != 0)[0] + 1
                starts_g = np.concatenate(([0], splits))
                ends_g = np.concatenate((splits, [n_v_l]))
                sizes_g = ends_g - starts_g
                singles = np.nonzero(sizes_g == 1)[0]
                if singles.size > 0:
                    unsplit_arr = np.sort(
                        ord_v[starts_g[singles]].astype(np.int64)
                    )
                else:
                    unsplit_arr = np.zeros(0, dtype=np.int64)
                multis = np.nonzero(sizes_g > 1)[0]
                for m_i in multis:
                    grp_arr = np.sort(
                        ord_v[int(starts_g[m_i]) : int(ends_g[m_i])].astype(
                            np.int64
                        )
                    )
                    kv = int(grp_arr.size)
                    max_kv = max(max_kv, kv)
                    blk_v = np.zeros((kv, kv), dtype=np.float64)
                    for ri_v in range(kv):
                        row_id = int(grp_arr[ri_v])
                        p0_v = int(nh_ip[row_id])
                        p1_v = int(nh_ip[row_id + 1])
                        row_cols = nh_ix[p0_v:p1_v]
                        pos_v = np.searchsorted(row_cols, grp_arr)
                        n_rc = p1_v - p0_v
                        if n_rc > 0:
                            ok_v = (pos_v < n_rc) & (
                                row_cols[np.minimum(pos_v, n_rc - 1)]
                                == grp_arr
                            )
                            blk_v[ri_v, ok_v] = nh_dt[p0_v + pos_v[ok_v]]
                    blk_v = 0.5 * (blk_v + blk_v.T)
                    inv_v = _safe_invert_spd_pinv_block(blk_v, rtol=1e-8)
                    vs_groups.append(grp_arr)
                    vs_invs.append(inv_v)
            else:
                unsplit_arr = np.zeros(0, dtype=np.int64)
            unsplit_inv = (
                np.ascontiguousarray(dg_inv_v[unsplit_arr], dtype=np.float64)
                if unsplit_arr.size > 0
                else np.zeros(0, dtype=np.float64)
            )
            # Pack contiguous arrays for compiled C99 vertex_sheet_block smoother
            vs_unsplit_i32 = np.ascontiguousarray(unsplit_arr, dtype=np.int32)
            n_sp_v = len(vs_groups)
            if n_sp_v > 0:
                sp_lens = np.array(
                    [int(g.size) for g in vs_groups], dtype=np.int32
                )
                sp_grp_offs = np.zeros(n_sp_v + 1, dtype=np.int32)
                np.cumsum(sp_lens, out=sp_grp_offs[1:])
                sp_grp_vids = np.ascontiguousarray(
                    np.concatenate(vs_groups), dtype=np.int32
                )
                sp_inv_offs = np.zeros(n_sp_v, dtype=np.int64)
                if n_sp_v > 1:
                    np.cumsum(
                        sp_lens[:-1].astype(np.int64) ** 2,
                        out=sp_inv_offs[1:],
                    )
                sp_inv_data = np.ascontiguousarray(
                    np.concatenate([inv.ravel() for inv in vs_invs]),
                    dtype=np.float64,
                )
            else:
                sp_grp_offs = np.zeros(1, dtype=np.int32)
                sp_grp_vids = np.zeros(0, dtype=np.int32)
                sp_inv_offs = np.zeros(0, dtype=np.int64)
                sp_inv_data = np.zeros(0, dtype=np.float64)

            hat_levels_out.append(
                TrilinearHatLevel(
                    level=lev,
                    n_boxes=n_b,
                    n_verts=n_v_l,
                    n_corners=n_corners,
                    vert_coords=vc_l,
                    box_vert_ids=hat_box_vids[lev],
                    e_mat=e_l,
                    e_mat_t=et_l,
                    prolong_v=hat_prolong_v[lev],
                    restrict_v=hat_restrict_v[lev],
                    near_csr=near_hat,
                    diag_vals=dg_v,
                    diag_inv=dg_inv_v,
                    near_indptr=nh_ip,
                    near_indices=nh_ix,
                    near_data=nh_dt,
                    r_pad=r_p,
                    vertex_sheet_groups=tuple(vs_groups),
                    vertex_sheet_inv_blocks=tuple(vs_invs),
                    unsplit_vert_idx=unsplit_arr,
                    unsplit_diag_inv=unsplit_inv,
                    n_split_verts=n_sp_v,
                    max_sheets_per_vert=max_kv,
                    vs_unsplit_idx_i32=vs_unsplit_i32,
                    vs_split_grp_offsets=sp_grp_offs,
                    vs_split_grp_vids=sp_grp_vids,
                    vs_split_inv_offsets=sp_inv_offs,
                    vs_split_inv_data=sp_inv_data,
                )
            )

        is_mf_vec_l2 = bool(mf_vec_l2_flags[lev])
        use_skel_far = use_hat or use_energy_ortho
        sr_bsr: sps.bsr_matrix | None = None
        sp_bsr: sps.bsr_matrix | None = None
        l2_sk_sl: sps.bsr_matrix | None = None
        l2_sk_dl: tuple[sps.bsr_matrix, ...] | None = None
        l2_sk_vec_sl: tuple[tuple[sps.bsr_matrix, ...], ...] | None = None
        l2_adj: sps.csr_matrix | None = None
        exact_op_l: np.ndarray | None = None
        if (
            is_mf_vec_l2
            and r1_levels is not None
            and abs(rank1_stab_alpha) > 0.0
            and t_lev.n_list2_pairs > 0
        ):
            l2_adj = sps.csr_matrix(
                (
                    np.ones(t_lev.n_list2_pairs, dtype=np.float64),
                    (
                        t_lev.list2_tgt.astype(np.int32),
                        t_lev.list2_src.astype(np.int32),
                    ),
                ),
                shape=(n_b, n_b),
            )
        if use_skel_far:
            if a_tilde_perm is not None and fine_to_lev_q is not None:
                n_d_l = int(ends[-1]) if n_b > 0 else 0
                cur_q_l = fine_to_lev_q[lev]
                cur_i_l = box_node_idx[lev]
                ex_mat = np.zeros((n_d_l, n_d_l), dtype=dt)
                for bt_e in range(n_b):
                    r0_e, r1_e = int(starts[bt_e]), int(ends[bt_e])
                    qt_e = cur_q_l[bt_e]
                    for bs_e in range(n_b):
                        c0_e, c1_e = int(starts[bs_e]), int(ends[bs_e])
                        qs_e = cur_q_l[bs_e]
                        sub_e = a_tilde_perm[
                            np.ix_(cur_i_l[bt_e], cur_i_l[bs_e])
                        ]
                        ex_mat[r0_e:r1_e, c0_e:c1_e] = qt_e.T @ sub_e @ qs_e
                if sym_enforce:
                    ex_mat = 0.5 * (ex_mat + ex_mat.T)
                exact_op_l = ex_mat
            else:
                if lev > 0:
                    j_mat_l = skel_j_levels[lev]
                    assert j_mat_l is not None
                    c_lev_t2 = tree.levels[lev - 1]
                    p_of_c2 = c_lev_t2.parent_of
                    assert p_of_c2 is not None
                    n_c2 = c_lev_t2.n_boxes
                    s_c2 = s_pad_list[lev - 1]
                    s_p2 = s_pad_list[lev]
                    c_idx2 = np.arange(n_c2, dtype=np.int64)
                    sr_bsr = _build_bsr_from_box_pairs(
                        j_mat_l, p_of_c2, c_idx2, n_b, n_c2, s_p2, s_c2
                    )
                    sp_bsr = _build_bsr_from_box_pairs(
                        np.swapaxes(j_mat_l, -1, -2),
                        c_idx2,
                        p_of_c2,
                        n_c2,
                        n_b,
                        s_c2,
                        s_p2,
                    )
                need_sk_sl = (abs(gamma) > 0.0) or (curl_levels is not None)
                need_sk_dl = abs(beta) > 0.0
                if lev > 0 and is_vec and need_sk_sl:
                    l2_sk_vec_sl = _eval_vec_list2_skel_kernels(
                        skel_coords_levels[lev],
                        t_lev.list2_tgt,
                        t_lev.list2_src,
                        n_b,
                        spec,
                    )
                elif lev > 0 and (need_sk_sl or need_sk_dl):
                    l2_sk_sl, l2_sk_dl = _eval_list2_skel_kernels(
                        skel_coords_levels[lev],
                        t_lev.list2_tgt,
                        t_lev.list2_src,
                        n_b,
                        spec,
                        need_sl=need_sk_sl,
                        need_dl=need_sk_dl,
                        dt=dt,
                    )
                if (
                    lev > 0
                    and r1_levels is not None
                    and abs(rank1_stab_alpha) > 0.0
                ):
                    l2_adj = sps.csr_matrix(
                        (
                            np.ones(t_lev.n_list2_pairs, dtype=np.float64),
                            (
                                t_lev.list2_tgt.astype(np.int32),
                                t_lev.list2_src.astype(np.int32),
                            ),
                        ),
                        shape=(n_b, n_b),
                    )

        ortho_levels.append(
            OrthonormalBoxLevel(
                level=lev,
                n_boxes=n_b,
                r_pad=r_p,
                ranks=ranks,
                dof_starts=starts,
                dof_ends=ends,
                total_dofs=int(ends[-1]) if n_b > 0 else 0,
                transfer_to_parent=transfer_levels[lev],
                s_pad=s_pad_list[lev],
                skel_counts=skel_counts_list[lev],
                skel_coords=skel_coords_levels[lev],
                monopole_m=mono_levels[lev],
                dipole_m=dip_levels[lev],
                list1_tgt=t_lev.list1_tgt,
                list1_src=t_lev.list1_src,
                list1_blocks=l1_blks,
                list2_tgt=t_lev.list2_tgt,
                list2_src=t_lev.list2_src,
                list2_blocks=list2_blocks_levels[lev],
                list1_bsr=l1_bsr,
                list2_bsr=l2_bsr,
                restrict_bsr=r_bsr,
                prolong_bsr=p_bsr,
                diag_box_inv=d_inv,
                diag_scalar_inv=d_scal_inv,
                diag_blocks=d_blks,
                gs_lower=(
                    tuple(tuple(row) for row in gs_lo)
                    if (want_sgs and not use_hat)
                    else ()
                ),
                gs_upper=(
                    tuple(tuple(row) for row in gs_hi)
                    if (want_sgs and not use_hat)
                    else ()
                ),
                schwarz_mode=schwarz_mode,
                schwarz_patches=tuple(c_sw_patches),
                schwarz_inv_blocks=tuple(c_sw_invs),
                schwarz_ov_scale=c_sw_ov,
                coupled_box_mask=c_coupled_mask,
                monopole_src_m=(
                    mono_src_levels[lev]
                    if (use_skel_far or is_mf_vec_l2)
                    else None
                ),
                curl_m=(
                    None
                    if (curl_levels is None or not use_skel_far)
                    else curl_levels[lev]
                ),
                rank1_v=(
                    None
                    if (
                        r1_levels is None
                        or not (use_skel_far or is_mf_vec_l2)
                    )
                    else r1_levels[lev]
                ),
                skel_restrict_bsr=sr_bsr,
                skel_prolong_bsr=sp_bsr,
                list2_skel_sl_bsr=l2_sk_sl,
                list2_skel_dl_bsr=l2_sk_dl,
                vec_mono_m=(
                    None
                    if (
                        vec_mono_levels is None
                        or not (use_skel_far or is_mf_vec_l2)
                    )
                    else vec_mono_levels[lev]
                ),
                vec_mono_src_m=(
                    None
                    if (
                        vec_mono_src_levels is None
                        or not (use_skel_far or is_mf_vec_l2)
                    )
                    else vec_mono_src_levels[lev]
                ),
                list2_skel_vec_sl_bsr=l2_sk_vec_sl,
                list2_adj_csr=l2_adj,
                exact_dense_op=exact_op_l,
                matrix_free_vec_l2=is_mf_vec_l2,
            )
        )
    smoother_ms = (time.perf_counter() - t_sm0) * 1e3

    # ------------------------------------------------------------------
    # Stage 5: Dense LU / SPD pseudoinverse at coarsest bottom level
    # ------------------------------------------------------------------
    t_lu0 = time.perf_counter()
    st.energy_cross_detail_levels = energy_cross_detail_levels
    st.energy_parent_detail_levels = energy_parent_detail_levels
    st.level_coupled_fracs = level_coupled_fracs
    st.n_pruned_hat_modes = n_pruned_hat_modes
    st.smoother_ms = smoother_ms
    st.t_lu0 = t_lu0
