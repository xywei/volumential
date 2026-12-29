# SPDX-License-Identifier: MIT
"""Stage 1B of octree multigrid assembly: coarse nested bases and hat topology."""

from __future__ import annotations

import math
import time

import numpy as np
from scipy import sparse as sps

from volumential.fmm.octree_bie_multigrid._assembly_leaf_basis import _AssemblyState
from volumential.fmm.octree_bie_multigrid.hat_topology import (
    _build_sheet_split_trilinear_hat_topology,
    _build_trilinear_hat_topology,
    _trilinear_corner_offsets,
)
from volumential.fmm.octree_bie_multigrid.sheets import (
    _group_child_sheets_topology,
    _LocalSheetMeta,
    _partition_normal_sheets,
)
from volumential.fmm.octree_bie_multigrid.tree import (
    _batched_bounded_skeleton_id,
    _rank_revealing_orthonormal_basis,
)
from volumential.tree.occupied import (
    BoxTreeLevel,
    OccupiedBoxTree,
)


def run_stage1b_coarse_basis(st: _AssemblyState) -> None:
    """Run Stage 1B: nested coarse bases and parent sheet grouping."""
    all_level_sheets = st.all_level_sheets
    child_to_parent_sheet = st.child_to_parent_sheet
    config = st.config
    cur_sheets = st.cur_sheets
    curl_levels = st.curl_levels
    dim = st.dim
    dip_levels = st.dip_levels
    do_sheet_split = st.do_sheet_split
    dt = st.dt
    eff_bot_cap = st.eff_bot_cap
    entity_neighbors = st.entity_neighbors
    entity_normals = st.entity_normals
    eye_comp = st.eye_comp
    has_comp_ids = st.has_comp_ids
    has_mesh_adj = st.has_mesh_adj
    leaf_q_list = st.leaf_q_list
    max_sheets_per_level = st.max_sheets_per_level
    max_skel_interp_entry = st.max_skel_interp_entry
    mono_levels = st.mono_levels
    mono_src_levels = st.mono_src_levels
    n_comp = st.n_comp
    n_corners = st.n_corners
    n_leaves = st.n_leaves
    n_poly = st.n_poly
    n_skel_poly = st.n_skel_poly
    n_split_per_level = st.n_split_per_level
    nrms_p = st.nrms_p
    pts = st.pts
    pts_p = st.pts_p
    r1_levels = st.r1_levels
    r1_n_comp = st.r1_n_comp
    r_pad_list = st.r_pad_list
    r_sc_pad_list = st.r_sc_pad_list
    ranks_list = st.ranks_list
    s_deg = st.s_deg
    s_idx = st.s_idx
    s_pad_list = st.s_pad_list
    sc_ranks_list = st.sc_ranks_list
    sheet_counts_per_level = st.sheet_counts_per_level
    sheet_mode = st.sheet_mode
    shifts = st.shifts
    skel_coords_levels = st.skel_coords_levels
    skel_counts_list = st.skel_counts_list
    skel_j_levels = st.skel_j_levels
    skel_tol_eff = st.skel_tol_eff
    straddling_entities = st.straddling_entities
    t_basis0 = st.t_basis0
    transfer_levels = st.transfer_levels
    tree = st.tree
    use_hat = st.use_hat
    vec_mono_levels = st.vec_mono_levels
    vec_mono_src_levels = st.vec_mono_src_levels
    # Propagate orthonormal bases (sheet-aware!) & skeleton moments upward
    for lev in range(1, tree.n_levels):
        t_lev = tree.levels[lev]
        c_lev = tree.levels[lev - 1]
        n_p = t_lev.n_boxes
        n_c = c_lev.n_boxes
        c_ptr = t_lev.children_ptr
        c_ids = t_lev.children_ids
        c_orth = c_lev.child_orthants
        assert c_ptr is not None and c_ids is not None and c_orth is not None

        c_ranks = ranks_list[lev - 1]
        c_sc_ranks = sc_ranks_list[lev - 1]
        r_pad_c = r_pad_list[lev - 1]

        p_ranks = np.zeros(n_p, dtype=np.int64)
        p_sc_ranks = np.zeros(n_p, dtype=np.int64)
        p_skel_counts = np.zeros(n_p, dtype=np.int64)
        next_sheets: list[list[_LocalSheetMeta]] = []
        c2p_sheet_lev: dict[tuple[int, int], int] = {}
        p_q_blocks: list[tuple[np.ndarray, np.ndarray]] = []
        p_j_blocks: list[list[tuple[int, np.ndarray]]] = []
        p_skel_coords_l: list[np.ndarray] = []
        p_mono_l: list[np.ndarray] = []
        p_mono_src_l: list[np.ndarray] = []
        p_dip_l: list[np.ndarray] = []
        p_vec_mono_l: list[np.ndarray] = []
        p_vec_mono_src_l: list[np.ndarray] = []
        p_curl_l: list[np.ndarray] = []
        p_r1_l: list[np.ndarray] = []

        prev_sc = skel_coords_levels[lev - 1]
        prev_skc = skel_counts_list[lev - 1]
        prev_mono = mono_levels[lev - 1]
        prev_mono_src = mono_src_levels[lev - 1]
        prev_dip = dip_levels[lev - 1]
        prev_vm = (
            None if vec_mono_levels is None else vec_mono_levels[lev - 1]
        )
        prev_vms = (
            None
            if vec_mono_src_levels is None
            else vec_mono_src_levels[lev - 1]
        )
        prev_curl = None if curl_levels is None else curl_levels[lev - 1]
        prev_r1 = None if r1_levels is None else r1_levels[lev - 1]

        # Pre-batch all parent skeleton IDs at level lev via C99+OpenMP
        p_all_c_pts_l: list[np.ndarray] = []
        for p_s in range(n_p):
            kids_s = c_ids[int(c_ptr[p_s]) : int(c_ptr[p_s + 1])]
            k_pts_s = [
                prev_sc[int(c_i), : int(prev_skc[c_i]), :]
                for c_i in kids_s
                if int(prev_skc[c_i]) > 0
            ]
            p_all_c_pts_l.append(
                np.vstack(k_pts_s)
                if k_pts_s
                else np.zeros((0, dim), dtype=np.float64)
            )
        p_sk_idx_batch, p_j_all_batch, p_max_e_lev = (
            _batched_bounded_skeleton_id(
                p_all_c_pts_l,
                s_idx,
                s_deg,
                tol=skel_tol_eff,
                max_entry=2.0,
                max_rank=n_skel_poly,
                use_compiled_c=config.use_compiled_c,
                n_threads=config.n_threads,
            )
        )
        max_skel_interp_entry = max(max_skel_interp_entry, p_max_e_lev)

        n_p_split = 0
        p_max_k = 0
        p_k_counts: dict[int, int] = {}
        for p in range(n_p):
            kids = c_ids[int(c_ptr[p]) : int(c_ptr[p + 1])]
            kid_offsets_sc: list[tuple[int, int, int]] = []
            # Collect child sheet entries:
            # (child_id, child_sheet_idx, row0_sc, row1_sc, m_shift, meta)
            child_sheet_entries: list[
                tuple[int, int, int, int, np.ndarray, _LocalSheetMeta]
            ] = []
            off_sc = 0
            for c in kids:
                ci = int(c)
                rc_sc = int(c_sc_ranks[ci])
                orth_key = tuple(int(v) for v in c_orth[ci])
                s_mat = shifts[orth_key]
                for s_ci, sh in enumerate(cur_sheets[ci]):
                    m_sh = (
                        s_mat.T if use_hat else (sh.m_poly @ s_mat)
                    )
                    child_sheet_entries.append(
                        (
                            ci,
                            s_ci,
                            off_sc + sh.col_start,
                            off_sc + sh.col_end,
                            m_sh,
                            sh,
                        )
                    )
                kid_offsets_sc.append((ci, off_sc, off_sc + rc_sc))
                off_sc += rc_sc
            tot_child_rows_sc = off_sc

            if do_sheet_split and len(child_sheet_entries) >= 2:
                if sheet_mode == "normal":
                    cs_nrms = np.vstack(
                        [e[5].mean_nrm for e in child_sheet_entries]
                    )
                    p_groups = _partition_normal_sheets(
                        cs_nrms,
                        threshold=config.sheet_normal_threshold,
                        max_splits=config.max_sheet_splits,
                    )
                else:
                    p_groups = _group_child_sheets_topology(
                        [(e[0], e[5]) for e in child_sheet_entries],
                        child_grid_coords=c_lev.grid_coords,
                        child_centers=c_lev.centers,
                        child_box_extent=float(c_lev.box_extent),
                        pts_p=pts_p,
                        nrms_p=nrms_p,
                        has_mesh_adj=has_mesh_adj,
                        entity_neighbors=entity_neighbors,
                        entity_normals=entity_normals,
                        has_comp_ids=has_comp_ids,
                        crease_cos=config.sheet_crease_cos,
                        normal_threshold=config.sheet_normal_threshold,
                        max_splits=config.max_sheet_splits,
                    )
            else:
                p_groups = [
                    np.arange(len(child_sheet_entries), dtype=np.int64)
                ]

            def _merge_sheet_meta(
                grp_idx: np.ndarray,
                c0_m: int,
                c1_m: int,
                m_poly_m: np.ndarray,
                mean_n_m: np.ndarray,
                w_m: float,
                entries: list[
                    tuple[int, int, int, int, np.ndarray, _LocalSheetMeta]
                ] = child_sheet_entries,
            ) -> _LocalSheetMeta:
                elem_u: set[int] = set()
                bnd_cand: set[int] = set()
                node_parts: list[np.ndarray] = []
                sp_max = 0.0
                cap_min = math.inf
                cid_m = (
                    entries[int(grp_idx[0])][5].comp_id
                    if grp_idx.size > 0
                    else -1
                )
                for ei_m in grp_idx:
                    sh_m = entries[int(ei_m)][5]
                    if sh_m.elem_ids:
                        elem_u.update(sh_m.elem_ids)
                    if sh_m.boundary_elem_ids:
                        bnd_cand.update(sh_m.boundary_elem_ids)
                    elif sh_m.elem_ids:
                        bnd_cand.update(sh_m.elem_ids)
                    if sh_m.node_idx is not None:
                        node_parts.append(sh_m.node_idx)
                    sp_max = max(sp_max, sh_m.spacing)
                    cap_min = min(cap_min, sh_m.dn_cap)
                elem_f = frozenset(elem_u)
                if entity_neighbors is not None and bnd_cand:
                    bnd_keep: list[int] = []
                    for e_id in bnd_cand:
                        if e_id in straddling_entities:
                            bnd_keep.append(e_id)
                            continue
                        for nb in entity_neighbors[e_id]:
                            if nb not in elem_f:
                                bnd_keep.append(e_id)
                                break
                    bnd_f = frozenset(bnd_keep)
                else:
                    bnd_f = frozenset(bnd_cand)
                merged_nodes = (
                    np.concatenate(node_parts) if node_parts else None
                )
                return _LocalSheetMeta(
                    col_start=c0_m,
                    col_end=c1_m,
                    m_poly=m_poly_m,
                    mean_nrm=mean_n_m,
                    w_sum=w_m,
                    elem_ids=elem_f,
                    boundary_elem_ids=bnd_f,
                    comp_id=cid_m,
                    node_idx=merged_nodes,
                    spacing=sp_max,
                    dn_cap=cap_min,
                )

            if use_hat:
                k_p_box = len(p_groups)
                if k_p_box > 1:
                    n_p_split += 1
                q_p_sc = np.zeros(
                    (tot_child_rows_sc, k_p_box * n_corners),
                    dtype=np.float64,
                )
                p_sheet_list_h: list[_LocalSheetMeta] = []
                for s_pi, grp in enumerate(p_groups):
                    c0_p = s_pi * n_corners
                    c1_p = c0_p + n_corners
                    n_acc = np.zeros(dim, dtype=np.float64)
                    w_acc = 0.0
                    for ei in grp:
                        ci_e, sci_e, r0_e, r1_e, m_e, sh_e = (
                            child_sheet_entries[int(ei)]
                        )
                        q_p_sc[r0_e:r1_e, c0_p:c1_p] = m_e
                        c2p_sheet_lev[(ci_e, sci_e)] = s_pi
                        n_acc += sh_e.w_sum * sh_e.mean_nrm
                        w_acc += sh_e.w_sum
                    n_norm = float(np.linalg.norm(n_acc))
                    mean_n = (
                        n_acc / n_norm
                        if n_norm > 1e-14
                        else child_sheet_entries[int(grp[0])][
                            5
                        ].mean_nrm.copy()
                    )
                    p_sheet_list_h.append(
                        _merge_sheet_meta(
                            grp,
                            c0_p,
                            c1_p,
                            np.zeros((0, 0), dtype=np.float64),
                            mean_n,
                            w_acc,
                        )
                    )
                next_sheets.append(p_sheet_list_h)
            elif len(p_groups) > 1:
                n_p_split += 1
                p_sheet_list: list[_LocalSheetMeta] = []
                qp_parts: list[tuple[list[int], np.ndarray]] = []
                col_cur = 0
                for s_pi, grp in enumerate(p_groups):
                    row_list: list[int] = []
                    h_blocks: list[np.ndarray] = []
                    n_acc = np.zeros(dim, dtype=np.float64)
                    w_acc = 0.0
                    for ei in grp:
                        ci_e, sci_e, r0_e, r1_e, m_e, sh_e = (
                            child_sheet_entries[int(ei)]
                        )
                        c2p_sheet_lev[(ci_e, sci_e)] = s_pi
                        row_list.extend(range(r0_e, r1_e))
                        h_blocks.append(m_e)
                        n_acc += sh_e.w_sum * sh_e.mean_nrm
                        w_acc += sh_e.w_sum
                    h_g = (
                        np.vstack(h_blocks)
                        if h_blocks
                        else np.zeros((0, n_poly))
                    )
                    q_g = _rank_revealing_orthonormal_basis(
                        h_g, tol=config.basis_tol
                    )
                    rg = int(q_g.shape[1])
                    if rg == 0:
                        continue
                    n_norm = float(np.linalg.norm(n_acc))
                    mean_n = (
                        n_acc / n_norm
                        if n_norm > 1e-14
                        else child_sheet_entries[int(grp[0])][
                            5
                        ].mean_nrm.copy()
                    )
                    qp_parts.append((row_list, q_g))
                    p_sheet_list.append(
                        _merge_sheet_meta(
                            grp,
                            col_cur,
                            col_cur + rg,
                            q_g.T @ h_g,
                            mean_n,
                            w_acc,
                        )
                    )
                    col_cur += rg
                q_p_sc = np.zeros(
                    (tot_child_rows_sc, col_cur), dtype=np.float64
                )
                c0_q = 0
                for row_list, q_g in qp_parts:
                    rg = int(q_g.shape[1])
                    rows_g = np.asarray(row_list, dtype=np.int64)
                    q_p_sc[rows_g, c0_q : c0_q + rg] = q_g
                    c0_q += rg
                next_sheets.append(p_sheet_list)
                k_p_box = len(p_sheet_list)
            else:
                grp0 = p_groups[0]
                for ei in grp0:
                    ci_e, sci_e = (
                        child_sheet_entries[int(ei)][0],
                        child_sheet_entries[int(ei)][1],
                    )
                    c2p_sheet_lev[(ci_e, sci_e)] = 0
                h_mat = (
                    np.vstack([e[4] for e in child_sheet_entries])
                    if child_sheet_entries
                    else np.zeros((0, n_poly))
                )
                q_p_sc = _rank_revealing_orthonormal_basis(
                    h_mat, tol=config.basis_tol
                )
                rp_loc = int(q_p_sc.shape[1])
                n_acc = np.zeros(dim, dtype=np.float64)
                w_acc = 0.0
                for _, _, _, _, _, sh_e in child_sheet_entries:
                    n_acc += sh_e.w_sum * sh_e.mean_nrm
                    w_acc += sh_e.w_sum
                n_norm = float(np.linalg.norm(n_acc))
                mean_n = (
                    n_acc / n_norm
                    if n_norm > 1e-14
                    else (
                        child_sheet_entries[0][5].mean_nrm.copy()
                        if child_sheet_entries
                        else np.zeros(dim, dtype=np.float64)
                    )
                )
                next_sheets.append(
                    [
                        _merge_sheet_meta(
                            grp0,
                            0,
                            rp_loc,
                            q_p_sc.T @ h_mat,
                            mean_n,
                            w_acc,
                        )
                    ]
                )
                k_p_box = 1

            p_max_k = max(p_max_k, k_p_box)
            p_k_counts[k_p_box] = p_k_counts.get(k_p_box, 0) + 1
            rp_sc = int(q_p_sc.shape[1])
            rp = rp_sc * n_comp
            p_sc_ranks[p] = rp_sc
            p_ranks[p] = rp
            p_q_blocks.append((kids, q_p_sc))

            # Retrieve batched parent skeleton ID for box p
            all_c_pts = p_all_c_pts_l[p]
            sk_idx = p_sk_idx_batch[p]
            j_all = p_j_all_batch[p]
            sp = int(sk_idx.size)
            if sp > 0:
                p_skel_coords_l.append(all_c_pts[sk_idx])
            else:
                p_skel_coords_l.append(np.zeros((0, dim), dtype=np.float64))
            p_skel_counts[p] = sp

            mono_p = np.zeros((rp_sc, sp), dtype=np.float64)
            mono_src_p = np.zeros((rp_sc, sp), dtype=dt)
            dip_p = np.zeros((dim, rp_sc, sp), dtype=dt)
            vm_p = (
                np.zeros((n_comp, rp, sp), dtype=np.float64)
                if prev_vm is not None
                else None
            )
            vms_p = (
                np.zeros((n_comp, rp, sp), dtype=np.float64)
                if prev_vms is not None
                else None
            )
            curl_p = (
                np.zeros((dim, rp, sp), dtype=dt)
                if prev_curl is not None
                else None
            )
            r1_p = (
                np.zeros((r1_n_comp, rp), dtype=np.float64)
                if prev_r1 is not None
                else None
            )
            s_off = 0
            kid_j_list: list[tuple[int, np.ndarray]] = []
            for c, r0_sc, r1_sc in kid_offsets_sc:
                sc = int(prev_skc[c])
                rc_sc = r1_sc - r0_sc
                q_pc_sc = q_p_sc[r0_sc:r1_sc, :]  # (rc_sc, rp_sc)
                j_c = j_all[s_off : s_off + sc, :]  # (sc, sp)
                kid_j_list.append((c, j_c))
                mono_p += q_pc_sc.T @ prev_mono[c, :rc_sc, :sc] @ j_c
                mono_src_p += q_pc_sc.T @ prev_mono_src[c, :rc_sc, :sc] @ j_c
                for a in range(dim):
                    dip_p[a] += q_pc_sc.T @ prev_dip[c, a, :rc_sc, :sc] @ j_c
                    if curl_p is not None and prev_curl is not None:
                        curl_p[a] += (
                            q_pc_sc.T @ prev_curl[c, a, :rc_sc, :sc] @ j_c
                        )
                if (
                    vm_p is not None
                    and vms_p is not None
                    and prev_vm is not None
                    and prev_vms is not None
                ):
                    q_pc_v = np.kron(q_pc_sc, eye_comp)
                    rc_v = rc_sc * n_comp
                    for ci in range(n_comp):
                        vm_p[ci] += (
                            q_pc_v.T @ prev_vm[c, ci, :rc_v, :sc] @ j_c
                        )
                        vms_p[ci] += (
                            q_pc_v.T @ prev_vms[c, ci, :rc_v, :sc] @ j_c
                        )
                if r1_p is not None and prev_r1 is not None:
                    q_pc_r1 = (
                        q_pc_sc
                        if n_comp == 1
                        else np.kron(q_pc_sc, eye_comp)
                    )
                    rc_v = rc_sc * n_comp
                    r1_p += prev_r1[c, :, :rc_v] @ q_pc_r1
                s_off += sc
            p_j_blocks.append(kid_j_list)
            p_mono_l.append(mono_p)
            p_mono_src_l.append(mono_src_p)
            p_dip_l.append(dip_p)
            if vm_p is not None and vms_p is not None:
                p_vec_mono_l.append(vm_p)
                p_vec_mono_src_l.append(vms_p)
            if curl_p is not None:
                p_curl_l.append(curl_p)
            if r1_p is not None:
                p_r1_l.append(r1_p)

        all_level_sheets.append(next_sheets)
        child_to_parent_sheet.append(c2p_sheet_lev)
        n_split_per_level.append(n_p_split)
        max_sheets_per_level.append(p_max_k)
        sheet_counts_per_level.append(dict(sorted(p_k_counts.items())))
        r_pad_p = max(1, int(np.max(p_ranks)))
        r_sc_pad_p = max(1, int(np.max(p_sc_ranks)))
        s_pad_p = max(1, int(np.max(p_skel_counts)))
        s_pad_c = s_pad_list[lev - 1]
        t_mat = np.zeros((n_c, r_pad_p, r_pad_c), dtype=np.float64)
        j_mat = np.zeros((n_c, s_pad_p, s_pad_c), dtype=np.float64)
        for p in range(n_p):
            kids, q_p_sc = p_q_blocks[p]
            rp = int(p_ranks[p])
            sp = int(p_skel_counts[p])
            off_sc = 0
            for c in kids:
                rc_sc = int(c_sc_ranks[c])
                rc = int(c_ranks[c])
                q_blk_sc = q_p_sc[off_sc : off_sc + rc_sc, :]
                t_mat[int(c), :rp, :rc] = (
                    q_blk_sc.T
                    if n_comp == 1
                    else np.kron(q_blk_sc.T, eye_comp)
                )
                off_sc += rc_sc
            for c_id, j_c in p_j_blocks[p]:
                sc_id = int(j_c.shape[0])
                j_mat[c_id, :sp, :sc_id] = j_c.T

        sc_p = np.zeros((n_p, s_pad_p, dim), dtype=np.float64)
        mp_arr = np.zeros((n_p, r_sc_pad_p, s_pad_p), dtype=np.float64)
        mps_arr = np.zeros((n_p, r_sc_pad_p, s_pad_p), dtype=dt)
        dp_arr = np.zeros((n_p, dim, r_sc_pad_p, s_pad_p), dtype=dt)
        vmp_arr = (
            np.zeros((n_p, n_comp, r_pad_p, s_pad_p), dtype=np.float64)
            if vec_mono_levels is not None
            else None
        )
        vmsp_arr = (
            np.zeros((n_p, n_comp, r_pad_p, s_pad_p), dtype=np.float64)
            if vec_mono_src_levels is not None
            else None
        )
        cp_arr = (
            np.zeros((n_p, dim, r_pad_p, s_pad_p), dtype=dt)
            if curl_levels is not None
            else None
        )
        r1p_arr = (
            np.zeros((n_p, r1_n_comp, r_pad_p), dtype=np.float64)
            if r1_levels is not None
            else None
        )
        for p in range(n_p):
            rp = int(p_ranks[p])
            rp_sc = int(p_sc_ranks[p])
            sp = int(p_skel_counts[p])
            sc_p[p, :sp, :] = p_skel_coords_l[p]
            mp_arr[p, :rp_sc, :sp] = p_mono_l[p]
            mps_arr[p, :rp_sc, :sp] = p_mono_src_l[p]
            dp_arr[p, :, :rp_sc, :sp] = p_dip_l[p]
            if vmp_arr is not None and vmsp_arr is not None:
                vmp_arr[p, :, :rp, :sp] = p_vec_mono_l[p]
                vmsp_arr[p, :, :rp, :sp] = p_vec_mono_src_l[p]
            if cp_arr is not None:
                cp_arr[p, :, :rp, :sp] = p_curl_l[p]
            if r1p_arr is not None:
                r1p_arr[p, :, :rp] = p_r1_l[p]

        r_pad_list.append(r_pad_p)
        r_sc_pad_list.append(r_sc_pad_p)
        s_pad_list.append(s_pad_p)
        ranks_list.append(p_ranks)
        sc_ranks_list.append(p_sc_ranks)
        skel_counts_list.append(p_skel_counts)
        skel_coords_levels.append(sc_p)
        mono_levels.append(mp_arr)
        mono_src_levels.append(mps_arr)
        dip_levels.append(dp_arr)
        if vec_mono_levels is not None and vmp_arr is not None:
            vec_mono_levels.append(vmp_arr)
        if vec_mono_src_levels is not None and vmsp_arr is not None:
            vec_mono_src_levels.append(vmsp_arr)
        if curl_levels is not None and cp_arr is not None:
            curl_levels.append(cp_arr)
        if r1_levels is not None and r1p_arr is not None:
            r1_levels.append(r1p_arr)
        transfer_levels.append(t_mat)
        skel_j_levels.append(j_mat)
        cur_sheets = next_sheets

    # Determine effective top level where total DOFs <= eff_bot_cap
    n_eff_levels = tree.n_levels
    if use_hat:
        corners_d = _trilinear_corner_offsets(dim)
        for lev in range(tree.n_levels):
            t_lv = tree.levels[lev]
            v_all = (
                t_lv.grid_coords[:, None, :] + corners_d[None, :, :]
            ).reshape(-1, dim)
            base_k = int(1 << (t_lv.tree_depth + 1)) + 2
            if dim == 2:
                vk = v_all[:, 0] * base_k + v_all[:, 1]
            else:
                vk = (v_all[:, 0] * base_k + v_all[:, 1]) * base_k + v_all[:, 2]
            n_v_l = int(np.unique(vk).size)
            if (
                n_v_l <= eff_bot_cap
                and (lev + 1) >= config.min_coarse_levels
            ):
                n_eff_levels = lev + 1
                break
    else:
        for lev in range(tree.n_levels):
            dofs_l = int(np.sum(ranks_list[lev]))
            if (
                dofs_l <= eff_bot_cap
                and (lev + 1) >= config.min_coarse_levels
            ):
                n_eff_levels = lev + 1
                break

    # If we stopped early, recompute bottom level's List-2 to include all
    # non-List-1 pairs at n_eff_levels - 1
    eff_tree_levels = list(tree.levels[:n_eff_levels])
    if n_eff_levels < tree.n_levels:
        last = eff_tree_levels[-1]
        near_map: dict[int, set[int]] = {b: set() for b in range(last.n_boxes)}
        for ti, si in zip(last.list1_tgt, last.list1_src, strict=True):
            near_map[int(ti)].add(int(si))
        l2_t_all: list[int] = []
        l2_s_all: list[int] = []
        for b in range(last.n_boxes):
            nb_set = near_map[b]
            for nb in range(last.n_boxes):
                if nb not in nb_set:
                    l2_t_all.append(b)
                    l2_s_all.append(nb)
        eff_tree_levels[-1] = BoxTreeLevel(
            level=last.level,
            tree_depth=last.tree_depth,
            box_extent=last.box_extent,
            grid_coords=last.grid_coords,
            centers=last.centers,
            parent_of=None,
            child_orthants=None,
            children_ptr=last.children_ptr,
            children_ids=last.children_ids,
            list1_tgt=last.list1_tgt,
            list1_src=last.list1_src,
            list2_tgt=np.asarray(l2_t_all, dtype=np.int64),
            list2_src=np.asarray(l2_s_all, dtype=np.int64),
        )
        tree = OccupiedBoxTree(
            dim=tree.dim,
            root_center=tree.root_center,
            root_extent=tree.root_extent,
            n_nodes=tree.n_nodes,
            leaf_depth=tree.leaf_depth,
            perm=tree.perm,
            inv_perm=tree.inv_perm,
            leaf_starts=tree.leaf_starts,
            leaf_ends=tree.leaf_ends,
            levels=tuple(eff_tree_levels),
        )

    hat_vert_coords: list[np.ndarray] = []
    hat_box_vids: list[np.ndarray] = []
    hat_e_mats: list[sps.csr_matrix] = []
    hat_e_mats_t: list[sps.csr_matrix] = []
    hat_prolong_v: list[sps.csr_matrix | None] = []
    hat_restrict_v: list[sps.csr_matrix | None] = []
    hat_p_fine_0: sps.csr_matrix | None = None
    hat_r_0_fine: sps.csr_matrix | None = None
    if use_hat:
        if do_sheet_split:
            (
                hat_vert_coords,
                hat_box_vids,
                hat_e_mats,
                hat_e_mats_t,
                hat_prolong_v,
                hat_restrict_v,
                hat_vid0_map,
            ) = _build_sheet_split_trilinear_hat_topology(
                tree,
                n_eff_levels,
                level_sheets=all_level_sheets[:n_eff_levels],
                child_to_parent_sheet=child_to_parent_sheet[
                    : max(n_eff_levels - 1, 0)
                ],
                r_pad_list=r_pad_list[:n_eff_levels],
                sheet_mode=sheet_mode,
                pts_p=pts_p,
                nrms_p=nrms_p,
                has_mesh_adj=has_mesh_adj,
                entity_neighbors=entity_neighbors,
                entity_normals=entity_normals,
                has_comp_ids=has_comp_ids,
                crease_cos=config.sheet_crease_cos,
                normal_threshold=config.sheet_normal_threshold,
            )
            # Build sparse P_fine_0 (N_fine x n_verts_0) strictly per sheet
            pf_rows_s: list[np.ndarray] = []
            pf_cols_s: list[np.ndarray] = []
            pf_vals_s: list[np.ndarray] = []
            sheets_0 = all_level_sheets[0]
            for b in range(n_leaves):
                s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
                n_loc = s1 - s0
                if n_loc <= 0:
                    continue
                qb = leaf_q_list[b]
                k_b = len(sheets_0[b])
                for s_i in range(k_b):
                    c0_s = s_i * n_corners
                    sub_q = qb[:, c0_s : c0_s + n_corners]
                    nz_rows = np.nonzero(np.any(sub_q != 0.0, axis=1))[0]
                    if nz_rows.size == 0:
                        continue
                    vids_s = np.array(
                        [
                            hat_vid0_map[(b, s_i, c_i)]
                            for c_i in range(n_corners)
                        ],
                        dtype=np.int32,
                    )
                    rr_b = np.repeat(
                        (s0 + nz_rows).astype(np.int32), n_corners
                    )
                    cc_b = np.tile(vids_s, int(nz_rows.size))
                    pf_rows_s.append(rr_b)
                    pf_cols_s.append(cc_b)
                    pf_vals_s.append(sub_q[nz_rows].ravel())
            hat_p_fine_0 = sps.csr_matrix(
                (
                    np.concatenate(pf_vals_s),
                    (np.concatenate(pf_rows_s), np.concatenate(pf_cols_s)),
                ),
                shape=(int(pts.shape[0]), int(hat_vert_coords[0].shape[0])),
            )
            hat_r_0_fine = hat_p_fine_0.T.tocsr()
        else:
            (
                hat_vert_coords,
                hat_box_vids,
                hat_e_mats,
                hat_e_mats_t,
                hat_prolong_v,
                hat_restrict_v,
            ) = _build_trilinear_hat_topology(tree, n_eff_levels)
            # Build sparse P_fine_0 (N_fine x n_verts_0) in leaf-permuted order
            pf_rows: list[np.ndarray] = []
            pf_cols: list[np.ndarray] = []
            pf_vals: list[np.ndarray] = []
            b_vids0 = hat_box_vids[0]
            for b in range(n_leaves):
                s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
                n_loc = s1 - s0
                if n_loc <= 0:
                    continue
                qb = leaf_q_list[b]
                rr_b = np.repeat(np.arange(s0, s1, dtype=np.int32), n_corners)
                cc_b = np.tile(b_vids0[b].astype(np.int32), n_loc)
                pf_rows.append(rr_b)
                pf_cols.append(cc_b)
                pf_vals.append(qb.ravel())
            hat_p_fine_0 = sps.csr_matrix(
                (
                    np.concatenate(pf_vals),
                    (np.concatenate(pf_rows), np.concatenate(pf_cols)),
                ),
                shape=(int(pts.shape[0]), int(hat_vert_coords[0].shape[0])),
            )
            hat_r_0_fine = hat_p_fine_0.T.tocsr()

    basis_ms = (time.perf_counter() - t_basis0) * 1e3
    st.basis_ms = basis_ms
    st.hat_box_vids = hat_box_vids
    st.hat_e_mats = hat_e_mats
    st.hat_e_mats_t = hat_e_mats_t
    st.hat_p_fine_0 = hat_p_fine_0
    st.hat_r_0_fine = hat_r_0_fine
    st.hat_prolong_v = hat_prolong_v
    st.hat_restrict_v = hat_restrict_v
    st.hat_vert_coords = hat_vert_coords
    st.max_skel_interp_entry = max_skel_interp_entry
    st.n_eff_levels = n_eff_levels
    st.tree = tree
