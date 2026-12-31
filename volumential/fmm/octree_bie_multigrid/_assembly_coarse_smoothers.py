# SPDX-License-Identifier: MIT
"""Stage 4B of octree multigrid assembly: coarse smoothers and hat levels."""

from __future__ import annotations

import time

import numpy as np
from scipy import sparse as sps

from volumential.fmm.octree_bie_multigrid._assembly_leaf_basis import _AssemblyState
from volumential.fmm.octree_bie_multigrid._assembly_leaf_smoothers import (
    _ChunkedRasInverter,
    _compute_list1_pair_norms_chunked,
    _invert_as_patch,
    _strong_coupling_neighbors,
)
from volumential.fmm.octree_bie_multigrid.kernels import (
    _build_bsr_from_box_pairs,
    _eval_list2_blocks_batched,
    _eval_list2_skel_kernels,
    _eval_vec_list2_blocks_batched,
    _eval_vec_list2_skel_kernels,
)
from volumential.fmm.octree_bie_multigrid.linalg import (
    _safe_invert_small_block,
    _safe_invert_spd_block,
    _safe_invert_spd_pinv_block,
)
from volumential.fmm.octree_bie_multigrid.types import (
    OrthonormalBoxLevel,
    TrilinearHatLevel,
)


def _build_hat_level(
    st: _AssemblyState, lev: int, n_b: int, r_p: int, l1_bsr: sps.bsr_matrix
) -> tuple[TrilinearHatLevel, int]:
    """Assemble one :class:`TrilinearHatLevel` and return ``(hat_lev, n_pruned)``."""
    e_l, et_l = st.hat_e_mats[lev], st.hat_e_mats_t[lev]
    near_hat = (et_l @ l1_bsr.tocsr() @ e_l).tocsr()
    if st.sym_enforce:
        near_hat = (0.5 * (near_hat + near_hat.T)).tocsr()
    near_hat.sort_indices()
    dg_v = np.asarray(near_hat.diagonal(), dtype=st.dt)
    max_dg_v = float(np.max(np.abs(dg_v))) if dg_v.size > 0 else 1.0
    e_col_nrm = np.sqrt(np.asarray(e_l.power(2).sum(axis=0),
        dtype=np.float64).ravel())
    max_col_nrm = float(np.max(e_col_nrm)) if e_col_nrm.size > 0 else 1.0
    safe_mask = (np.abs(dg_v) > 1e-9 * max(max_dg_v, 1.0)) & (
        e_col_nrm > 1e-8 * max(max_col_nrm, 1.0)
    )
    dg_inv_v = np.where(safe_mask, 1.0 / np.where(safe_mask, dg_v, 1.0), 0.0)

    vc_l = st.hat_vert_coords[lev]
    n_v_l = int(vc_l.shape[0])
    nh_ip = np.ascontiguousarray(near_hat.indptr, dtype=np.int32)
    nh_ix = np.ascontiguousarray(near_hat.indices, dtype=np.int32)
    nh_dt = np.ascontiguousarray(near_hat.data, dtype=st.dt)

    vs_groups: list[np.ndarray] = []
    vs_invs: list[np.ndarray] = []
    max_kv = 1
    if n_v_l > 0:
        vc_sh = vc_l - np.min(vc_l, axis=0)[None, :]
        base_g = int(np.max(vc_sh)) + 2
        v_keys = (
            vc_sh[:, 0] * base_g + vc_sh[:, 1]
            if st.dim == 2
            else (vc_sh[:, 0] * base_g + vc_sh[:, 1]) * base_g + vc_sh[:, 2]
        )
        ord_v = np.argsort(v_keys, kind="mergesort")
        splits = np.nonzero(np.diff(v_keys[ord_v]) != 0)[0] + 1
        starts_g, ends_g = np.concatenate(([0], splits)), np.concatenate((splits,
            [n_v_l]))
        sizes_g = ends_g - starts_g
        singles = np.nonzero(sizes_g == 1)[0]
        unsplit_arr = (
            np.sort(ord_v[starts_g[singles]].astype(np.int64))
            if singles.size > 0
            else np.zeros(0, dtype=np.int64)
        )
        for m_i in np.nonzero(sizes_g > 1)[0]:
            grp = np.sort(
                ord_v[int(starts_g[m_i]) : int(ends_g[m_i])].astype(np.int64))
            kv = int(grp.size)
            max_kv = max(max_kv, kv)
            blk_v = np.zeros((kv, kv), dtype=st.dt)
            for ri_v, row_id in enumerate(grp):
                p0_v, p1_v = int(nh_ip[int(row_id)]), int(nh_ip[int(row_id) + 1])
                if p1_v > p0_v:
                    r_cols = nh_ix[p0_v:p1_v]
                    pos_v = np.searchsorted(r_cols, grp)
                    ok_v = (pos_v < (p1_v - p0_v)) & (
                        r_cols[np.minimum(pos_v, p1_v - p0_v - 1)] == grp
                    )
                    blk_v[ri_v, ok_v] = nh_dt[p0_v + pos_v[ok_v]]
            vs_groups.append(grp)
            vs_invs.append(
                _safe_invert_small_block(blk_v, symmetrize=False)
                if st.is_complex
                else _safe_invert_spd_pinv_block(0.5 * (blk_v + blk_v.T), rtol=1e-8)
            )
    else:
        unsplit_arr = np.zeros(0, dtype=np.int64)

    unsplit_inv = (
        np.ascontiguousarray(dg_inv_v[unsplit_arr], dtype=st.dt)
        if unsplit_arr.size > 0
        else np.zeros(0, dtype=st.dt)
    )
    n_sp_v = len(vs_groups)
    if n_sp_v > 0:
        sp_lens = np.array([int(g.size) for g in vs_groups], dtype=np.int32)
        sp_grp_offs = np.zeros(n_sp_v + 1, dtype=np.int32)
        np.cumsum(sp_lens, out=sp_grp_offs[1:])
        sp_grp_vids = np.ascontiguousarray(np.concatenate(vs_groups), dtype=np.int32)
        sp_inv_offs = np.zeros(n_sp_v, dtype=np.int64)
        if n_sp_v > 1:
            np.cumsum(sp_lens[:-1].astype(np.int64) ** 2, out=sp_inv_offs[1:])
        sp_inv_data = np.ascontiguousarray(
            np.concatenate([inv.ravel() for inv in vs_invs]), dtype=st.dt
        )
    else:
        sp_grp_offs = np.zeros(1, dtype=np.int32)
        sp_grp_vids = np.zeros(0, dtype=np.int32)
        sp_inv_offs = np.zeros(0, dtype=np.int64)
        sp_inv_data = np.zeros(0, dtype=st.dt)

    return (
        TrilinearHatLevel(
            level=lev, n_boxes=n_b, n_verts=n_v_l, n_corners=st.n_corners,
            vert_coords=vc_l, box_vert_ids=st.hat_box_vids[lev],
            e_mat=e_l, e_mat_t=et_l,
            prolong_v=st.hat_prolong_v[lev], restrict_v=st.hat_restrict_v[lev],
            near_csr=near_hat, diag_vals=dg_v, diag_inv=dg_inv_v,
            near_indptr=nh_ip, near_indices=nh_ix, near_data=nh_dt, r_pad=r_p,
            vertex_sheet_groups=tuple(vs_groups),
            vertex_sheet_inv_blocks=tuple(vs_invs),
            unsplit_vert_idx=unsplit_arr, unsplit_diag_inv=unsplit_inv,
            n_split_verts=n_sp_v, max_sheets_per_vert=max_kv,
            vs_unsplit_idx_i32=np.ascontiguousarray(unsplit_arr, dtype=np.int32),
            vs_split_grp_offsets=sp_grp_offs, vs_split_grp_vids=sp_grp_vids,
            vs_split_inv_offsets=sp_inv_offs, vs_split_inv_data=sp_inv_data,
        ),
        int(np.sum(~safe_mask)),
    )


def _eval_coarse_pair_fallback(
    st: _AssemblyState, lev: int, bt_n: int, bs_n: int, rt_n: int, rs_n: int
) -> np.ndarray:
    """Evaluate a single missing coarse box pair for Schwarz patch assembly."""
    if st.a_tilde_perm is not None and st.fine_to_lev_q is not None:
        sub_n = st.a_tilde_perm[
            np.ix_(st.box_node_idx[lev][bt_n], st.box_node_idx[lev][bs_n])
        ]
        return st.fine_to_lev_q[lev][bt_n].T @ sub_n @ st.fine_to_lev_q[lev][bs_n]
    t_arr, s_arr = np.array([bt_n], dtype=np.int64), np.array([bs_n], dtype=np.int64)
    r1_l = None if st.r1_levels is None else st.r1_levels[lev]
    if st.is_vec:
        blk_f = _eval_vec_list2_blocks_batched(
            st.skel_coords_levels[lev], st.mono_levels[lev], st.mono_src_levels[lev],
            st.dip_levels[lev], t_arr, s_arr, st.spec,
            float(complex(st.beta).real), float(complex(st.gamma).real),
            vec_mono_tgt=None if st.vec_mono_levels is None
            else st.vec_mono_levels[lev],
            vec_mono_src=None if st.vec_mono_src_levels is None
            else st.vec_mono_src_levels[lev],
            rank1_vec_levels=r1_l, rank1_alpha=st.rank1_stab_alpha,
        )
    else:
        blk_f = _eval_list2_blocks_batched(
            st.skel_coords_levels[lev], st.mono_levels[lev], st.mono_src_levels[lev],
            st.dip_levels[lev], t_arr, s_arr, st.spec,
            complex(st.beta), complex(st.gamma), st.dt,
            hypersingular_curl_m=None if st.curl_levels is None
            else st.curl_levels[lev],
            rank1_vec_levels=r1_l, rank1_alpha=st.rank1_stab_alpha,
        )
    return blk_f[0, :rt_n, :rs_n]


def _build_energy_detail(
    st: _AssemblyState, lev: int, l1_map: dict[tuple[int, int], np.ndarray]
) -> tuple[
    tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...],
    tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...],
]:
    """Build parent-block and cross-parent energy-orthogonal detail smoothers."""
    t_lev, p_tree, ranks = st.tree.levels[lev], st.tree.levels[lev
        + 1], st.ranks_list[lev]
    c_ptr_p, c_ids_p, t_nxt_e = (
        p_tree.children_ptr, p_tree.children_ids, st.transfer_levels[lev + 1]
    )
    assert c_ptr_p is not None and c_ids_p is not None and t_nxt_e is not None
    p_det: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for p_i in range(p_tree.n_boxes):
        kids_p = c_ids_p[int(c_ptr_p[p_i]) : int(c_ptr_p[p_i + 1])]
        rp_i = int(st.ranks_list[lev + 1][p_i])
        b_l_p, m_l_p, c_sl_p, off_p = [], [], [], 0
        for cid in kids_p:
            c_int, rc_i = int(cid), int(ranks[int(cid)])
            if rc_i > 0:
                b_l_p.extend([c_int] * rc_i)
                m_l_p.extend(range(rc_i))
                c_sl_p.append((c_int, off_p, off_p + rc_i))
                off_p += rc_i
        if off_p == 0:
            continue
        a_ch = np.zeros((off_p, off_p), dtype=np.float64)
        p_mat = np.zeros((off_p, rp_i), dtype=np.float64)
        for ct, r0_c, r1_c in c_sl_p:
            p_mat[r0_c:r1_c, :] = t_nxt_e[ct, :rp_i, : (r1_c - r0_c)].T
            for cs, c0_c, c1_c in c_sl_p:
                a_ch[r0_c:r1_c, c0_c:c1_c] = l1_map[(ct, cs)]
        p_det.append((
            np.asarray(b_l_p, dtype=np.int64),
            np.asarray(m_l_p, dtype=np.int64),
            _safe_invert_spd_block(0.5 * (a_ch + a_ch.T)),
            p_mat,
        ))
    cross_l: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    p_of_e = t_lev.parent_of
    if p_of_e is not None:
        for kp_c in range(t_lev.n_list1_pairs):
            bt_c, bs_c = int(t_lev.list1_tgt[kp_c]), int(t_lev.list1_src[kp_c])
            if bt_c >= bs_c or int(p_of_e[bt_c]) == int(p_of_e[bs_c]):
                continue
            rt_c, rs_c = int(ranks[bt_c]), int(ranks[bs_c])
            if rt_c <= 0 or rs_c <= 0:
                continue
            blk_off = l1_map[(bt_c, bs_c)]
            if float(np.linalg.norm(blk_off, ord=2)) <= 0.68:
                continue
            a_cr = np.block([[l1_map[(bt_c, bt_c)], blk_off],
                [blk_off.T, l1_map[(bs_c, bs_c)]]])
            cross_l.append((
                np.concatenate([np.full(rt_c, bt_c, dtype=np.int64),
                np.full(rs_c, bs_c, dtype=np.int64)]),
                np.concatenate([np.arange(rt_c, dtype=np.int64),
                np.arange(rs_c, dtype=np.int64)]),
                _safe_invert_spd_block(0.5 * (a_cr + a_cr.T)),
            ))
    return tuple(p_det), tuple(cross_l)


def run_stage4b_coarse_smoothers(st: _AssemblyState) -> None:
    """Run Stage 4B: coarse smoothers, hat levels, and energy parent detail."""
    cfg, tree, dt, n_eff = st.config, st.tree, st.dt, st.n_eff_levels
    n_pruned_hat = 0
    level_coupled_fracs: list[float] = []
    energy_parent_detail: list[tuple[tuple[np.ndarray, np.ndarray, np.ndarray,
        np.ndarray], ...]] = []
    energy_cross_detail: list[tuple[tuple[np.ndarray, np.ndarray, np.ndarray],
        ...]] = []

    for lev in range(n_eff):
        t_lev = tree.levels[lev]
        n_b, r_p, ranks = t_lev.n_boxes, st.r_pad_list[lev], st.ranks_list[lev]
        ends = np.cumsum(ranks, dtype=np.int64)
        starts = ends - ranks
        l1_blks = st.list1_blocks_levels[lev]

        d_inv = np.zeros((n_b, r_p, r_p), dtype=dt)
        d_blks = np.zeros((n_b, r_p, r_p), dtype=dt)
        d_scal_inv = np.zeros((n_b, r_p), dtype=dt)
        l1_map: dict[tuple[int, int], np.ndarray] = {}
        gs_lo: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(n_b)]
        gs_hi: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(n_b)]
        neigh_c: list[list[int]] = [[] for _ in range(n_b)]

        for k_p in range(t_lev.n_list1_pairs):
            bt, bs = int(t_lev.list1_tgt[k_p]), int(t_lev.list1_src[k_p])
            rt, rs = int(ranks[bt]), int(ranks[bs])
            blk_act = l1_blks[k_p, :rt, :rs]
            l1_map[(bt, bs)] = blk_act
            neigh_c[bt].append(bs)
            if bt == bs and rt > 0:
                d_blks[bt, :rt, :rt] = blk_act
                if not st.use_hat:
                    blk_sm = blk_act
                    if (
                        st.exclude_r1_in_smoother and st.r1_levels is not None
                        and lev < n_eff - 1
                    ):
                        r1_b = st.r1_levels[lev][bt, :, :rt]
                        blk_sm = blk_act - st.rank1_stab_alpha * (r1_b.T @ r1_b)
                    d_inv[bt, :rt, :rt] = _safe_invert_small_block(blk_sm,
                        symmetrize=st.sym_enforce)
                dg = np.diag(blk_act)
                d_scal_inv[bt, :rt] = 1.0 / np.where(np.abs(dg) > 1e-14, dg, 1.0)
            elif bt != bs and st.want_sgs and not st.use_hat:
                (gs_lo if bs < bt else gs_hi)[bt].append((bs, blk_act))

        c_sw_patches: list[tuple[np.ndarray, np.ndarray]] = []
        c_sw_invs: list[np.ndarray] = []
        c_sw_ov: np.ndarray | None = None
        c_coupled_mask: np.ndarray | None = None
        if (st.want_schwarz or st.want_strong_l1) and lev < n_eff - 1:
            l2_blks_lev = st.list2_blocks_levels[lev]
            l2_map = {
                (int(t_lev.list2_tgt[k]), int(t_lev.list2_src[k])): l2_blks_lev[
                    k, : int(ranks[int(t_lev.list2_tgt[k])]),
                    : int(ranks[int(t_lev.list2_src[k])])
                ]
                for k in range(int(l2_blks_lev.shape[0]))
            }
            strong_c: list[list[int]] = [[] for _ in range(n_b)]
            if st.want_strong_l1:
                r1_lev_cur = (
                    st.r1_levels[lev]
                    if (st.r1_levels is not None and abs(st.rank1_stab_alpha) > 0.0)
                    else None
                )

                def _get_c_blk(
                    kp: int,
                    _l1m: dict[tuple[int, int], np.ndarray] = l1_map,
                    _r1c: np.ndarray | None = r1_lev_cur,
                    _t_tgt: np.ndarray = t_lev.list1_tgt,
                    _t_src: np.ndarray = t_lev.list1_src,
                ) -> np.ndarray:
                    bt_c, bs_c = int(_t_tgt[kp]), int(_t_src[kp])
                    blk_raw = _l1m[(bt_c, bs_c)]
                    if _r1c is not None:
                        rt_c, rs_c = blk_raw.shape
                        return blk_raw - st.rank1_stab_alpha * (
                            _r1c[bt_c, :, :rt_c].T @ _r1c[bs_c, :, :rs_c]
                        )
                    return blk_raw

                c_norms = _compute_list1_pair_norms_chunked(
                    int(t_lev.n_list1_pairs), _get_c_blk, st.strong_norm, dt,
                    use_compiled_c=cfg.use_compiled_c, n_threads=cfg.n_threads,
                )
                sc_pairs = _strong_coupling_neighbors(
                    n_b, t_lev.list1_tgt, t_lev.list1_src, c_norms, st.strong_tol
                )
                strong_c = [[bs_c for _, bs_c in row] for row in sc_pairs]
                c_coupled_mask = np.zeros(n_b, dtype=bool)

            ov_c = np.zeros((n_b, r_p), dtype=np.float64)
            ras_inv = _ChunkedRasInverter(
                c_sw_invs, use_compiled_c=cfg.use_compiled_c, n_threads=cfg.n_threads
            )
            for b in range(n_b):
                if st.want_strong_l1:
                    assert c_coupled_mask is not None
                    if not strong_c[b]:
                        c_sw_patches.append((np.empty(0, dtype=np.int64),
                            np.empty(0, dtype=np.int64)))
                        c_sw_invs.append(np.empty((0, 0), dtype=dt))
                        if st.schwarz_mode == "as":
                            ov_c[b, : int(ranks[b])] += 1.0
                        continue
                    c_coupled_mask[b] = True
                    cands = [b, *sorted(set(strong_c[b]))]
                else:
                    cands = sorted(set(neigh_c[b]) - {b})
                    cands.insert(0, b)

                b_ids_l, m_ids_l, box_sl, p_off, own_sl = [], [], [], 0, (0, 0)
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
                b_arr, m_arr = np.asarray(b_ids_l,
                    dtype=np.int64), np.asarray(m_ids_l, dtype=np.int64)
                a_p = np.zeros((p_off, p_off), dtype=dt)
                for bt_n, r0_n, r1_n in box_sl:
                    for bs_n, c0_n, c1_n in box_sl:
                        blk_pair = l1_map.get((bt_n, bs_n), l2_map.get((bt_n, bs_n)))
                        a_p[r0_n:r1_n, c0_n:c1_n] = (
                            blk_pair
                            if blk_pair is not None
                            else _eval_coarse_pair_fallback(st, lev, bt_n, bs_n,
                            r1_n - r0_n, c1_n - c0_n)
                        )
                if st.exclude_r1_in_smoother and st.r1_levels is not None and box_sl:
                    r1_cat = np.concatenate(
                        [st.r1_levels[lev][nb_p, :, : (r1_e - r0_e)] for nb_p, r0_e,
                        r1_e in box_sl],
                        axis=1,
                    )
                    a_p = a_p - st.rank1_stab_alpha * (r1_cat.T @ r1_cat)
                c_sw_patches.append((b_arr, m_arr))
                if st.schwarz_mode == "as":
                    c_sw_invs.append(_invert_as_patch(a_p, st.is_complex))
                    ov_c[b_arr, m_arr] += 1.0
                else:
                    c_sw_invs.append(np.empty((0, 0), dtype=dt))
                    ras_inv.push(b, a_p, own_sl)
            ras_inv.flush()
            if st.schwarz_mode == "as":
                c_sw_ov = 1.0 / np.sqrt(np.maximum(ov_c, 1.0))
            level_coupled_fracs.append(
                (float(np.mean(c_coupled_mask)) if n_b > 0 else 0.0)
                if (st.want_strong_l1 and c_coupled_mask is not None)
                else (1.0 if (st.want_schwarz and n_b > 0) else 0.0)
            )
        elif lev < n_eff - 1:
            level_coupled_fracs.append(0.0)

        if st.use_energy_ortho and lev < n_eff - 1:
            pd_l, cr_l = _build_energy_detail(st, lev, l1_map)
            energy_parent_detail.append(pd_l)
            energy_cross_detail.append(cr_l)

        l1_bsr = _build_bsr_from_box_pairs(
            l1_blks, t_lev.list1_tgt, t_lev.list1_src, n_b, n_b, r_p, r_p
        )
        is_mf_vec = bool(st.mf_vec_l2_flags[lev])
        l2_bsr = _build_bsr_from_box_pairs(
            st.list2_blocks_levels[lev],
            np.zeros(0, dtype=np.int64) if is_mf_vec else t_lev.list2_tgt,
            np.zeros(0, dtype=np.int64) if is_mf_vec else t_lev.list2_src,
            n_b, n_b, r_p, r_p,
        )
        r_bsr = p_bsr = None
        if lev > 0:
            t_mat, c_lev_t = st.transfer_levels[lev], tree.levels[lev - 1]
            p_of_c = c_lev_t.parent_of
            assert t_mat is not None and p_of_c is not None
            n_c, r_c = c_lev_t.n_boxes, st.r_pad_list[lev - 1]
            c_idx = np.arange(n_c, dtype=np.int64)
            r_bsr = _build_bsr_from_box_pairs(t_mat, p_of_c, c_idx, n_b, n_c, r_p,
                r_c)
            p_bsr = _build_bsr_from_box_pairs(
                np.swapaxes(t_mat, -1, -2), c_idx, p_of_c, n_c, n_b, r_c, r_p
            )

        if st.use_hat:
            hl_lev, n_pr = _build_hat_level(st, lev, n_b, r_p, l1_bsr)
            n_pruned_hat += n_pr
            st.hat_levels_out.append(hl_lev)

        use_skel_far = st.use_hat or st.use_energy_ortho
        sr_bsr = sp_bsr = l2_sk_sl = l2_sk_dl = l2_sk_vec_sl = None
        l2_adj = exact_op_l = None
        if (is_mf_vec
            or (use_skel_far and lev > 0 and st.a_tilde_perm is None)) and (
            st.r1_levels is not None and abs(st.rank1_stab_alpha) > 0.0
            and t_lev.n_list2_pairs > 0
        ):
            l2_adj = sps.csr_matrix(
                (
                    np.ones(t_lev.n_list2_pairs, dtype=np.float64),
                    (t_lev.list2_tgt.astype(np.int32),
                    t_lev.list2_src.astype(np.int32)),
                ),
                shape=(n_b, n_b),
            )
        if use_skel_far:
            if st.a_tilde_perm is not None and st.fine_to_lev_q is not None:
                n_d_l = int(ends[-1]) if n_b > 0 else 0
                ex_mat = np.zeros((n_d_l, n_d_l), dtype=dt)
                for bt_e in range(n_b):
                    r0_e, r1_e = int(starts[bt_e]), int(ends[bt_e])
                    for bs_e in range(n_b):
                        c0_e, c1_e = int(starts[bs_e]), int(ends[bs_e])
                        sub_e = st.a_tilde_perm[
                            np.ix_(st.box_node_idx[lev][bt_e],
                            st.box_node_idx[lev][bs_e])
                        ]
                        ex_mat[r0_e:r1_e, c0_e:c1_e] = (
                            st.fine_to_lev_q[lev][
                                bt_e].T @ sub_e @ st.fine_to_lev_q[lev][bs_e]
                        )
                exact_op_l = 0.5 * (ex_mat + ex_mat.T) if st.sym_enforce else ex_mat
            elif lev > 0:
                j_mat_l, c_lev_t2 = st.skel_j_levels[lev], tree.levels[lev - 1]
                p_of_c2 = c_lev_t2.parent_of
                assert j_mat_l is not None and p_of_c2 is not None
                n_c2, s_c2, s_p2 = c_lev_t2.n_boxes, st.s_pad_list[lev
                    - 1], st.s_pad_list[lev]
                c_idx2 = np.arange(n_c2, dtype=np.int64)
                sr_bsr = _build_bsr_from_box_pairs(j_mat_l, p_of_c2, c_idx2, n_b,
                    n_c2, s_p2, s_c2)
                sp_bsr = _build_bsr_from_box_pairs(
                    np.swapaxes(j_mat_l, -1, -2), c_idx2, p_of_c2, n_c2, n_b, s_c2,
                    s_p2
                )
                need_sl, need_dl = (abs(st.gamma) > 0.0) or (
                    st.curl_levels is not None), abs(st.beta) > 0.0
                if st.is_vec and need_sl:
                    l2_sk_vec_sl = _eval_vec_list2_skel_kernels(
                        st.skel_coords_levels[lev], t_lev.list2_tgt, t_lev.list2_src,
                        n_b, st.spec
                    )
                elif need_sl or need_dl:
                    l2_sk_sl, l2_sk_dl = _eval_list2_skel_kernels(
                        st.skel_coords_levels[lev], t_lev.list2_tgt, t_lev.list2_src,
                        n_b, st.spec, need_sl=need_sl, need_dl=need_dl, dt=dt,
                    )

        st.ortho_levels.append(
            OrthonormalBoxLevel(
                level=lev, n_boxes=n_b, r_pad=r_p, ranks=ranks,
                dof_starts=starts, dof_ends=ends,
                total_dofs=int(ends[-1]) if n_b > 0 else 0,
                transfer_to_parent=st.transfer_levels[lev],
                s_pad=st.s_pad_list[lev], skel_counts=st.skel_counts_list[lev],
                skel_coords=st.skel_coords_levels[lev],
                monopole_m=st.mono_levels[lev], dipole_m=st.dip_levels[lev],
                list1_tgt=t_lev.list1_tgt, list1_src=t_lev.list1_src,
                list1_blocks=l1_blks,
                list2_tgt=t_lev.list2_tgt, list2_src=t_lev.list2_src,
                list2_blocks=st.list2_blocks_levels[lev],
                list1_bsr=l1_bsr, list2_bsr=l2_bsr, restrict_bsr=r_bsr,
                prolong_bsr=p_bsr,
                diag_box_inv=d_inv, diag_scalar_inv=d_scal_inv, diag_blocks=d_blks,
                gs_lower=tuple(tuple(row) for row in gs_lo),
                gs_upper=tuple(tuple(row) for row in gs_hi),
                schwarz_mode=st.schwarz_mode,
                schwarz_patches=tuple(c_sw_patches),
                schwarz_inv_blocks=tuple(c_sw_invs),
                schwarz_ov_scale=c_sw_ov, coupled_box_mask=c_coupled_mask,
                monopole_src_m=st.mono_src_levels[lev],
                curl_m=None if st.curl_levels is None else st.curl_levels[lev],
                rank1_v=None if st.r1_levels is None else st.r1_levels[lev],
                skel_restrict_bsr=sr_bsr, skel_prolong_bsr=sp_bsr,
                list2_skel_sl_bsr=l2_sk_sl, list2_skel_dl_bsr=l2_sk_dl,
                vec_mono_m=None if st.vec_mono_levels is None
                else st.vec_mono_levels[lev],
                vec_mono_src_m=None if st.vec_mono_src_levels is None
                else st.vec_mono_src_levels[lev],
                list2_skel_vec_sl_bsr=l2_sk_vec_sl, list2_adj_csr=l2_adj,
                exact_dense_op=exact_op_l, matrix_free_vec_l2=is_mf_vec,
            )
        )

    st.energy_cross_detail_levels = energy_cross_detail
    st.energy_parent_detail_levels = energy_parent_detail
    st.level_coupled_fracs = level_coupled_fracs
    st.n_pruned_hat_modes = n_pruned_hat
    st.smoother_ms = (time.perf_counter() - st.t_sm0) * 1e3
    st.t_lu0 = time.perf_counter()
