# SPDX-License-Identifier: MIT
"""Stage 1B of octree multigrid assembly: coarse nested bases and hat topology."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy import sparse as sps

from volumential.fmm.octree_bie_multigrid._assembly_leaf_basis import _AssemblyState
from volumential.fmm.octree_bie_multigrid.hat_topology import (
    _build_sheet_split_trilinear_hat_topology,
    _build_trilinear_hat_topology,
    _trilinear_corner_offsets,
)
from volumential.fmm.octree_bie_multigrid.sheets import (
    _compute_boundary_entities,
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


def _merge_child_sheet_meta(
    entries: list[tuple[int, int, int, int, np.ndarray, _LocalSheetMeta]],
    grp_idx: np.ndarray,
    c0: int,
    c1: int,
    m_poly: np.ndarray,
    dim: int,
    entity_neighbors: Any,
    straddling_entities: frozenset[int],
) -> _LocalSheetMeta:
    """Merge child-sheet metadata into one parent :class:`_LocalSheetMeta`."""
    elem_u: set[int] = set()
    bnd_cand: set[int] = set()
    node_parts: list[np.ndarray] = []
    n_acc, w_acc, sp_max, cap_min = np.zeros(dim,
        dtype=np.float64), 0.0, 0.0, math.inf
    cid_m = entries[int(grp_idx[0])][5].comp_id if grp_idx.size > 0 else -1
    for ei in grp_idx:
        sh = entries[int(ei)][5]
        n_acc += sh.w_sum * sh.mean_nrm
        w_acc += sh.w_sum
        elem_u.update(sh.elem_ids)
        bnd_cand.update(sh.boundary_elem_ids or sh.elem_ids)
        if sh.node_idx is not None:
            node_parts.append(sh.node_idx)
        sp_max, cap_min = max(sp_max, sh.spacing), min(cap_min, sh.dn_cap)
    n_norm = float(np.linalg.norm(n_acc))
    mean_n = (
        n_acc / n_norm if n_norm > 1e-14
        else (entries[int(grp_idx[0])][5].mean_nrm.copy() if grp_idx.size > 0
        else np.zeros(dim))
    )
    elem_f = frozenset(elem_u)
    if entity_neighbors is not None and bnd_cand:
        bnd_f = (
            _compute_boundary_entities(frozenset(bnd_cand), entity_neighbors,
            straddling_entities)  # type: ignore[arg-type]
            if len(bnd_cand) == len(elem_f)
            else frozenset(
                eid for eid in bnd_cand
                if eid in straddling_entities
                or any(nb not in elem_f for nb in entity_neighbors[eid])
            )  # type: ignore[index]
        )
    else:
        bnd_f = frozenset(bnd_cand)
    return _LocalSheetMeta(
        col_start=c0, col_end=c1, m_poly=m_poly, mean_nrm=mean_n, w_sum=w_acc,
        elem_ids=elem_f, boundary_elem_ids=bnd_f, comp_id=cid_m,
        node_idx=np.concatenate(node_parts) if node_parts else None,
        spacing=sp_max, dn_cap=cap_min,
    )


def run_stage1b_coarse_basis(st: _AssemblyState) -> None:
    """Run Stage 1B: nested coarse bases and parent sheet grouping."""
    cfg, tree, dim, dt = st.config, st.tree, st.dim, st.dt
    n_comp, n_corners, use_hat, cur_sheets = (
        st.n_comp, st.n_corners, st.use_hat, st.cur_sheets
    )

    for lev in range(1, tree.n_levels):
        t_lev, c_lev = tree.levels[lev], tree.levels[lev - 1]
        n_p, n_c = t_lev.n_boxes, c_lev.n_boxes
        c_ptr, c_ids, c_orth = (
            t_lev.children_ptr, t_lev.children_ids, c_lev.child_orthants
        )
        assert c_ptr is not None and c_ids is not None and c_orth is not None
        c_ranks, c_sc_ranks = st.ranks_list[lev - 1], st.sc_ranks_list[lev - 1]
        prev_sc, prev_skc = st.skel_coords_levels[lev - 1], st.skel_counts_list[lev
            - 1]
        prev_mono, prev_mono_src, prev_dip = st.mono_levels[lev
            - 1], st.mono_src_levels[lev - 1], st.dip_levels[lev - 1]
        prev_vm = None if st.vec_mono_levels is None else st.vec_mono_levels[lev - 1]
        prev_vms = (
            None if st.vec_mono_src_levels is None
            else st.vec_mono_src_levels[lev - 1]
        )
        prev_curl = None if st.curl_levels is None else st.curl_levels[lev - 1]
        prev_r1 = None if st.r1_levels is None else st.r1_levels[lev - 1]

        p_all_c_pts = [
            np.vstack(k_pts) if k_pts else np.zeros((0, dim), dtype=np.float64)
            for p_s in range(n_p)
            for k_pts in [[prev_sc[int(ci), : int(prev_skc[ci]),
            :] for ci in c_ids[int(c_ptr[p_s]) : int(c_ptr[p_s + 1])]
            if int(prev_skc[ci]) > 0]]
        ]
        p_sk_idx, p_j_all, p_max_e = _batched_bounded_skeleton_id(
            p_all_c_pts, st.s_idx, st.s_deg, tol=st.skel_tol_eff, max_entry=2.0,
            max_rank=st.n_skel_poly, use_compiled_c=cfg.use_compiled_c,
            n_threads=cfg.n_threads,
        )
        st.max_skel_interp_entry = max(st.max_skel_interp_entry, p_max_e)

        p_ranks = np.zeros(n_p, dtype=np.int64)
        p_sc_ranks = np.zeros(n_p, dtype=np.int64)
        p_skel_counts = np.zeros(n_p, dtype=np.int64)
        next_sheets: list[list[_LocalSheetMeta]] = []
        c2p_sheet: dict[tuple[int, int], int] = {}
        p_q_blocks, p_j_blocks, p_sc_l, p_mono_l, p_mono_src_l, p_dip_l = [], [], [
            ], [], [], []
        p_vm_l, p_vms_l, p_curl_l, p_r1_l = [], [], [], []
        n_p_split = p_max_k = 0
        p_k_counts: dict[int, int] = {}

        for p in range(n_p):
            kids = c_ids[int(c_ptr[p]) : int(c_ptr[p + 1])]
            kid_offs_sc, entries, off_sc = [], [], 0
            for c in kids:
                ci, rc_sc = int(c), int(c_sc_ranks[int(c)])
                s_mat = st.shifts[tuple(int(v) for v in c_orth[ci])]
                for s_ci, sh in enumerate(cur_sheets[ci]):
                    entries.append((ci, s_ci, off_sc + sh.col_start,
                        off_sc + sh.col_end,
                        s_mat.T if use_hat else (sh.m_poly @ s_mat), sh))
                kid_offs_sc.append((ci, off_sc, off_sc + rc_sc))
                off_sc += rc_sc
            tot_rows_sc = off_sc

            if st.do_sheet_split and len(entries) >= 2:
                if st.sheet_mode == "normal":
                    p_groups = _partition_normal_sheets(
                        np.vstack([e[5].mean_nrm for e in entries]),
                        threshold=cfg.sheet_normal_threshold,
                        max_splits=cfg.max_sheet_splits,
                    )
                else:
                    p_groups = _group_child_sheets_topology(
                        [(e[0], e[5]) for e in entries],
                        child_grid_coords=c_lev.grid_coords,
                        child_centers=c_lev.centers,
                        child_box_extent=float(c_lev.box_extent), pts_p=st.pts_p,
                        nrms_p=st.nrms_p,
                        has_mesh_adj=st.has_mesh_adj,
                        entity_neighbors=st.entity_neighbors,
                        entity_normals=st.entity_normals,
                        has_comp_ids=st.has_comp_ids,
                        crease_cos=cfg.sheet_crease_cos,
                        normal_threshold=cfg.sheet_normal_threshold,
                        max_splits=cfg.max_sheet_splits,
                    )
            else:
                p_groups = [np.arange(len(entries), dtype=np.int64)]

            if use_hat:
                k_p = len(p_groups)
                n_p_split += int(k_p > 1)
                q_p_sc = np.zeros((tot_rows_sc, k_p * n_corners), dtype=np.float64)
                p_sh_l: list[_LocalSheetMeta] = []
                for s_pi, grp in enumerate(p_groups):
                    c0_p, c1_p = s_pi * n_corners, (s_pi + 1) * n_corners
                    for ei in grp:
                        ci_e, sci_e, r0_e, r1_e, m_e, _ = entries[int(ei)]
                        q_p_sc[r0_e:r1_e, c0_p:c1_p] = m_e
                        c2p_sheet[(ci_e, sci_e)] = s_pi
                    p_sh_l.append(_merge_child_sheet_meta(entries, grp, c0_p, c1_p,
                        np.zeros((0, 0)), dim, st.entity_neighbors,
                        st.straddling_entities))
                next_sheets.append(p_sh_l)
            else:
                multi = len(p_groups) > 1
                n_p_split += int(multi)
                p_sh_l, qp_parts, col_cur = [], [], 0
                for s_pi, grp in enumerate(p_groups):
                    row_l, h_blks = [], []
                    for ei in grp:
                        ci_e, sci_e, r0_e, r1_e, m_e, _ = entries[int(ei)]
                        c2p_sheet[(ci_e, sci_e)] = s_pi
                        row_l.extend(range(r0_e, r1_e))
                        h_blks.append(m_e)
                    h_g = np.vstack(h_blks) if h_blks else np.zeros((0, st.n_poly))
                    q_g = _rank_revealing_orthonormal_basis(h_g, tol=cfg.basis_tol)
                    rg = int(q_g.shape[1])
                    if multi and rg == 0:
                        continue
                    qp_parts.append((row_l, q_g))
                    p_sh_l.append(_merge_child_sheet_meta(entries, grp, col_cur,
                        col_cur + rg, q_g.T @ h_g, dim, st.entity_neighbors,
                        st.straddling_entities))
                    col_cur += rg
                if multi:
                    q_p_sc, c0_q = np.zeros((tot_rows_sc, col_cur),
                        dtype=np.float64), 0
                    for row_l, q_g in qp_parts:
                        rg = int(q_g.shape[1])
                        q_p_sc[np.asarray(row_l, dtype=np.int64),
                            c0_q : c0_q + rg] = q_g
                        c0_q += rg
                else:
                    q_p_sc = qp_parts[0][1]
                next_sheets.append(p_sh_l)
                k_p = len(p_sh_l)

            p_max_k = max(p_max_k, k_p)
            p_k_counts[k_p] = p_k_counts.get(k_p, 0) + 1
            rp_sc = int(q_p_sc.shape[1])
            rp = rp_sc * n_comp
            p_sc_ranks[p], p_ranks[p] = rp_sc, rp
            p_q_blocks.append((kids, q_p_sc))

            sk_i, j_all = p_sk_idx[p], p_j_all[p]
            sp = int(sk_i.size)
            p_skel_counts[p] = sp
            p_sc_l.append(p_all_c_pts[p][sk_i] if sp > 0 else np.zeros((0, dim),
                dtype=np.float64))
            mono_p, mono_src_p = np.zeros((rp_sc, sp)), np.zeros((rp_sc, sp),
                dtype=dt)
            dip_p = np.zeros((dim, rp_sc, sp), dtype=dt)
            vm_p = np.zeros((n_comp, rp, sp)) if prev_vm is not None else None
            vms_p = np.zeros((n_comp, rp, sp)) if prev_vms is not None else None
            curl_p = np.zeros((dim, rp, sp),
                dtype=dt) if prev_curl is not None else None
            r1_p = np.zeros((st.r1_n_comp, rp)) if prev_r1 is not None else None
            s_off, kid_j_l = 0, []
            for c, r0_sc, r1_sc in kid_offs_sc:
                sc, rc_sc = int(prev_skc[c]), r1_sc - r0_sc
                q_pc, j_c = q_p_sc[r0_sc:r1_sc, :], j_all[s_off : s_off + sc, :]
                kid_j_l.append((c, j_c))
                mono_p += q_pc.T @ prev_mono[c, :rc_sc, :sc] @ j_c
                mono_src_p += q_pc.T @ prev_mono_src[c, :rc_sc, :sc] @ j_c
                for a in range(dim):
                    dip_p[a] += q_pc.T @ prev_dip[c, a, :rc_sc, :sc] @ j_c
                    if curl_p is not None and prev_curl is not None:
                        curl_p[a] += q_pc.T @ prev_curl[c, a, :rc_sc, :sc] @ j_c
                if (
                    vm_p is not None and vms_p is not None and prev_vm is not None
                    and prev_vms is not None
                ):
                    q_pc_v, rc_v = np.kron(q_pc, st.eye_comp), rc_sc * n_comp
                    for ci in range(n_comp):
                        vm_p[ci] += q_pc_v.T @ prev_vm[c, ci, :rc_v, :sc] @ j_c
                        vms_p[ci] += q_pc_v.T @ prev_vms[c, ci, :rc_v, :sc] @ j_c
                if r1_p is not None and prev_r1 is not None:
                    r1_p += prev_r1[c, :,
                        : rc_sc * n_comp] @ (q_pc if n_comp == 1 else np.kron(q_pc,
                        st.eye_comp))
                s_off += sc
            p_j_blocks.append(kid_j_l)
            p_mono_l.append(mono_p)
            p_mono_src_l.append(mono_src_p)
            p_dip_l.append(dip_p)
            if vm_p is not None and vms_p is not None:
                p_vm_l.append(vm_p)
                p_vms_l.append(vms_p)
            if curl_p is not None:
                p_curl_l.append(curl_p)
            if r1_p is not None:
                p_r1_l.append(r1_p)

        st.all_level_sheets.append(next_sheets)
        st.child_to_parent_sheet.append(c2p_sheet)
        st.n_split_per_level.append(n_p_split)
        st.max_sheets_per_level.append(p_max_k)
        st.sheet_counts_per_level.append(dict(sorted(p_k_counts.items())))
        r_pad_p, r_sc_pad_p, s_pad_p = max(1, int(np.max(p_ranks))), max(1,
            int(np.max(p_sc_ranks))), max(1, int(np.max(p_skel_counts)))

        t_mat = np.zeros((n_c, r_pad_p, st.r_pad_list[lev - 1]))
        j_mat = np.zeros((n_c, s_pad_p, st.s_pad_list[lev - 1]))
        sc_p, mp_arr = np.zeros((n_p, s_pad_p, dim)), np.zeros((n_p, r_sc_pad_p,
            s_pad_p))
        mps_arr, dp_arr = np.zeros((n_p, r_sc_pad_p, s_pad_p),
            dtype=dt), np.zeros((n_p, dim, r_sc_pad_p, s_pad_p), dtype=dt)
        vmp = np.zeros((n_p, n_comp, r_pad_p,
            s_pad_p)) if st.vec_mono_levels is not None else None
        vmsp = np.zeros((n_p, n_comp, r_pad_p,
            s_pad_p)) if st.vec_mono_src_levels is not None else None
        cp_arr = np.zeros((n_p, dim, r_pad_p, s_pad_p),
            dtype=dt) if st.curl_levels is not None else None
        r1p = np.zeros((n_p, st.r1_n_comp,
            r_pad_p)) if st.r1_levels is not None else None
        for p in range(n_p):
            kids, q_p_sc = p_q_blocks[p]
            rp, rp_sc, sp, off_sc = int(p_ranks[p]), int(p_sc_ranks[p]), int(
                p_skel_counts[p]), 0
            for c in kids:
                ci, rc_sc, rc = int(c), int(c_sc_ranks[int(c)]), int(c_ranks[int(c)])
                q_blk = q_p_sc[off_sc : off_sc + rc_sc, :]
                t_mat[ci, :rp, :rc] = q_blk.T if n_comp == 1 else np.kron(q_blk.T,
                    st.eye_comp)
                off_sc += rc_sc
            for cid, j_c in p_j_blocks[p]:
                j_mat[cid, :sp, : int(j_c.shape[0])] = j_c.T
            sc_p[p, :sp, :], mp_arr[p, :rp_sc, :sp], mps_arr[p, :rp_sc,
                :sp], dp_arr[p, :, :rp_sc, :sp] = (
                p_sc_l[p], p_mono_l[p], p_mono_src_l[p], p_dip_l[p]
            )
            if vmp is not None and vmsp is not None:
                vmp[p, :, :rp, :sp], vmsp[p, :, :rp, :sp] = p_vm_l[p], p_vms_l[p]
            if cp_arr is not None:
                cp_arr[p, :, :rp, :sp] = p_curl_l[p]
            if r1p is not None:
                r1p[p, :, :rp] = p_r1_l[p]

        for lst, val in (
            (st.r_pad_list, r_pad_p), (st.r_sc_pad_list, r_sc_pad_p),
            (st.s_pad_list, s_pad_p),
            (st.ranks_list, p_ranks), (st.sc_ranks_list, p_sc_ranks),
            (st.skel_counts_list, p_skel_counts),
            (st.skel_coords_levels, sc_p), (st.mono_levels, mp_arr),
            (st.mono_src_levels, mps_arr),
            (st.dip_levels, dp_arr), (st.transfer_levels, t_mat),
            (st.skel_j_levels, j_mat),
        ):
            lst.append(val)
        for lst, val in (
            (st.vec_mono_levels, vmp), (st.vec_mono_src_levels, vmsp),
            (st.curl_levels, cp_arr), (st.r1_levels, r1p),
        ):
            if lst is not None and val is not None:
                lst.append(val)
        cur_sheets = next_sheets

    n_eff = tree.n_levels
    corners_d = _trilinear_corner_offsets(dim) if use_hat else None
    for lev in range(tree.n_levels):
        if use_hat:
            assert corners_d is not None
            t_lv = tree.levels[lev]
            v_all = (t_lv.grid_coords[:, None, :] + corners_d[None, :,
                :]).reshape(-1, dim)
            base_k = int(1 << (t_lv.tree_depth + 1)) + 2
            vk = v_all[:, 0].copy()
            for a in range(1, dim):
                vk = vk * base_k + v_all[:, a]
            dofs_l = int(np.unique(vk).size)
        else:
            dofs_l = int(np.sum(st.ranks_list[lev]))
        if dofs_l <= st.eff_bot_cap and (lev + 1) >= cfg.min_coarse_levels:
            n_eff = lev + 1
            break

    if n_eff < tree.n_levels:
        eff_lvls = list(tree.levels[:n_eff])
        last = eff_lvls[-1]
        near_map: dict[int, set[int]] = {b: set() for b in range(last.n_boxes)}
        for ti, si in zip(last.list1_tgt, last.list1_src, strict=True):
            near_map[int(ti)].add(int(si))
        l2_t = [b for b in range(last.n_boxes) for nb in range(last.n_boxes)
            if nb not in near_map[b]]
        l2_s = [nb for b in range(last.n_boxes) for nb in range(last.n_boxes)
            if nb not in near_map[b]]
        eff_lvls[-1] = BoxTreeLevel(
            level=last.level, tree_depth=last.tree_depth, box_extent=last.box_extent,
            grid_coords=last.grid_coords, centers=last.centers, parent_of=None,
            child_orthants=None,
            children_ptr=last.children_ptr, children_ids=last.children_ids,
            list1_tgt=last.list1_tgt, list1_src=last.list1_src,
            list2_tgt=np.asarray(l2_t, dtype=np.int64),
            list2_src=np.asarray(l2_s, dtype=np.int64),
        )
        tree = OccupiedBoxTree(
            dim=tree.dim, root_center=tree.root_center, root_extent=tree.root_extent,
            n_nodes=tree.n_nodes, leaf_depth=tree.leaf_depth, perm=tree.perm,
            inv_perm=tree.inv_perm,
            leaf_starts=tree.leaf_starts, leaf_ends=tree.leaf_ends,
            levels=tuple(eff_lvls),
        )

    hat_vert_coords, hat_box_vids, hat_e_mats = [], [], []
    hat_e_mats_t, hat_prolong_v, hat_restrict_v = [], [], []
    hat_p_fine_0 = hat_r_0_fine = None
    if use_hat:
        pf_rows, pf_cols, pf_vals = [], [], []
        if st.do_sheet_split:
            (
                hat_vert_coords, hat_box_vids, hat_e_mats,
                hat_e_mats_t, hat_prolong_v, hat_restrict_v, hat_vid0_map,
            ) = (
                _build_sheet_split_trilinear_hat_topology(
                    tree, n_eff, level_sheets=st.all_level_sheets[:n_eff],
                    child_to_parent_sheet=st.child_to_parent_sheet[: max(n_eff - 1,
                    0)],
                    r_pad_list=st.r_pad_list[:n_eff], sheet_mode=st.sheet_mode,
                    pts_p=st.pts_p, nrms_p=st.nrms_p, has_mesh_adj=st.has_mesh_adj,
                    entity_neighbors=st.entity_neighbors,
                    entity_normals=st.entity_normals,
                    has_comp_ids=st.has_comp_ids, crease_cos=cfg.sheet_crease_cos,
                    normal_threshold=cfg.sheet_normal_threshold,
                )
            )
            for b in range(st.n_leaves):
                s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
                if s1 <= s0:
                    continue
                for s_i in range(len(st.all_level_sheets[0][b])):
                    sub_q = st.leaf_q_list[b][:,
                        s_i * n_corners : (s_i + 1) * n_corners]
                    nz = np.nonzero(np.any(sub_q != 0.0, axis=1))[0]
                    if nz.size == 0:
                        continue
                    vids = np.array([hat_vid0_map[(b, s_i,
                        ci)] for ci in range(n_corners)], dtype=np.int32)
                    pf_rows.append(np.repeat((s0 + nz).astype(np.int32), n_corners))
                    pf_cols.append(np.tile(vids, int(nz.size)))
                    pf_vals.append(sub_q[nz].ravel())
        else:
            (
                hat_vert_coords, hat_box_vids, hat_e_mats,
                hat_e_mats_t, hat_prolong_v, hat_restrict_v,
            ) = (
                _build_trilinear_hat_topology(tree, n_eff)
            )
            for b in range(st.n_leaves):
                s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
                if s1 > s0:
                    pf_rows.append(np.repeat(np.arange(s0, s1, dtype=np.int32),
                        n_corners))
                    pf_cols.append(np.tile(hat_box_vids[0][b].astype(np.int32),
                        s1 - s0))
                    pf_vals.append(st.leaf_q_list[b].ravel())
        hat_p_fine_0 = sps.csr_matrix(
            (np.concatenate(pf_vals),
            (np.concatenate(pf_rows), np.concatenate(pf_cols))),
            shape=(int(st.pts.shape[0]), int(hat_vert_coords[0].shape[0])),
        )
        hat_r_0_fine = hat_p_fine_0.T.tocsr()

    st.__dict__.update(
        basis_ms=(time.perf_counter() - st.t_basis0) * 1e3, cur_sheets=cur_sheets,
        hat_box_vids=hat_box_vids, hat_e_mats=hat_e_mats, hat_e_mats_t=hat_e_mats_t,
        hat_p_fine_0=hat_p_fine_0, hat_prolong_v=hat_prolong_v,
        hat_r_0_fine=hat_r_0_fine,
        hat_restrict_v=hat_restrict_v, hat_vert_coords=hat_vert_coords,
        n_eff_levels=n_eff, tree=tree,
    )
