# SPDX-License-Identifier: MIT
"""Assembly state container, prelude, and Level-0 leaf basis construction."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from volumential.fmm._omg_bie_kernels import (
    load_omg_bie_aot_helpers as _get_mg_compiled_lib,
)
from volumential.fmm.octree_bie_multigrid.hat_topology import (
    _build_trilinear_child_to_parent_shifts,
    _eval_trilinear_local_basis,
)
from volumential.fmm.octree_bie_multigrid.sheets import (
    _compute_boundary_entities,
    _compute_element_normals,
    _LocalSheetMeta,
    _partition_mesh_topology_sheets,
    _partition_normal_sheets,
    _partition_point_cloud_6d_sheets,
    _prefilter_entity_neighbors_csr,
    _refine_component_normal_wrap,
    _unit_normals,
)
from volumential.fmm.octree_bie_multigrid.tree import (
    _batched_bounded_skeleton_id,
    _rank_revealing_orthonormal_basis,
)
from volumential.fmm.octree_bie_multigrid.types import (
    _mg_arr_i32,
    _mg_arr_i64,
)
from volumential.kernels.special_functions import (
    build_legendre_child_to_parent_shifts as _build_child_to_parent_shifts,
    eval_orthonormal_legendre_basis as _eval_legendre_poly_basis,
    total_degree_multi_indices as _total_degree_multi_indices,
)


class _AssemblyState:
    """Mutable cross-stage state bag for octree multigrid hierarchy assembly."""

    def __init__(self, **kwargs: Any) -> None:
        """Store initial assembly fields from keyword arguments."""
        self.__dict__.update(kwargs)

    def __getattr__(self, name: str) -> Any:
        """Provide typed dynamic attribute access across assembly stages."""
        raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:
        """Allow dynamic typed attribute assignment across assembly stages."""
        super().__setattr__(name, value)


def _weighted_mean_normal(
    nb_loc: np.ndarray | None, wb: np.ndarray, g_idx: np.ndarray, dim: int
) -> np.ndarray:
    """Compute area-weighted unit mean normal on subset *g_idx*."""
    if nb_loc is None or g_idx.size == 0:
        return np.zeros(dim, dtype=np.float64)
    mn = np.sum(nb_loc[g_idx] * wb[g_idx, None], axis=0)
    mn_norm = float(np.linalg.norm(mn))
    return mn / mn_norm if mn_norm > 1e-14 else nb_loc[int(g_idx[0])].copy()


def run_stage0_and_leaf_basis(st: _AssemblyState) -> None:
    """Run Stage 0 (prelude & sheet splitting) and Stage 1A (leaf basis)."""
    st.t_all0 = time.perf_counter()
    cfg, spec, tree = st.config, st.spec, st.tree
    dt = np.dtype(np.complex128 if st.is_complex else np.float64)
    dim, n_comp = spec.dim, spec.n_components
    is_vec, use_hat = n_comp > 1, cfg.basis == "trilinear_hat"
    if use_hat and is_vec:
        raise ValueError(
            "basis='trilinear_hat' is currently supported for scalar PDEs only")
    use_energy_ortho = bool(cfg.energy_orthonormal and not st.is_complex
        and not use_hat)
    deg = cfg.poly_degree
    s_deg = max(3, deg) if cfg.skel_degree is None else max(deg,
        int(cfg.skel_degree))
    skel_tol_eff = 1e-4 if cfg.skel_tol is None else float(cfg.skel_tol)
    m_idx = _total_degree_multi_indices(dim, deg)
    s_idx = _total_degree_multi_indices(dim, s_deg)
    n_poly, n_skel_poly = len(m_idx), len(s_idx)
    shifts = (
        _build_trilinear_child_to_parent_shifts(dim)
        if use_hat
        else _build_child_to_parent_shifts(dim, deg, m_idx)
    )
    sheet_mode = cfg.resolved_sheet_split_mode
    has_elem_adj = st.node_elem is not None and st.element_neighbors is not None
    has_node_adj = (not has_elem_adj) and (st.node_neighbors is not None)
    has_mesh_adj = has_elem_adj or has_node_adj
    has_comp_ids = st.surface_component_ids is not None
    do_sheet_split, sheet_mode_used = False, "off"
    if sheet_mode == "normal" and st.normals is not None:
        do_sheet_split, sheet_mode_used = True, "normal"
    elif sheet_mode == "topology":
        if has_mesh_adj or has_comp_ids:
            do_sheet_split, sheet_mode_used = True, "topology_mesh"
        elif st.normals is not None:
            do_sheet_split, sheet_mode_used = True, "topology_point_cloud"

    pts = np.ascontiguousarray(st.nodes, dtype=np.float64)
    n_nodes_tot = int(pts.shape[0])
    nrms = None if st.normals is None else np.ascontiguousarray(st.normals,
        dtype=np.float64)
    wts = np.ascontiguousarray(st.weights, dtype=np.float64)
    sqrt_w = np.sqrt(np.maximum(wts,
        1e-30)) if cfg.use_weight_scaling else np.ones_like(wts)
    pts_p, wts_p = pts[tree.perm], wts[tree.perm]
    nrms_p = None if nrms is None else nrms[tree.perm]
    sqrt_w_p, inv_sqrt_w_p = sqrt_w[tree.perm], (1.0 / sqrt_w)[tree.perm]
    if n_comp == 1:
        dof_perm, dof_leaf_starts, dof_leaf_ends, dof_sqrt_w_p = (
            tree.perm, tree.leaf_starts, tree.leaf_ends, sqrt_w_p
        )
    else:
        c_rng = np.arange(n_comp, dtype=np.int64)
        dof_perm = np.ascontiguousarray((n_comp * tree.perm[:, None] + c_rng[None,
            :]).ravel(), dtype=np.int64)
        dof_leaf_starts = np.ascontiguousarray(n_comp * tree.leaf_starts,
            dtype=np.int64)
        dof_leaf_ends = np.ascontiguousarray(n_comp * tree.leaf_ends, dtype=np.int64)
        dof_sqrt_w_p = np.repeat(sqrt_w_p, n_comp)

    entity_neighbors: Sequence[Sequence[int]] | None = None
    ent_nbr_ip = ent_nbr_ix = straddling_flags = None
    straddling_entities: frozenset[int] = frozenset()
    if do_sheet_split and sheet_mode == "topology":
        if has_elem_adj:
            assert st.node_elem is not None and st.element_neighbors is not None
            raw_nrms = (
                _compute_element_normals(st.node_elem, nrms, wts,
                len(st.element_neighbors))
                if nrms is not None
                else None
            )
            entity_neighbors, ent_nbr_ip, ent_nbr_ix = (
                _prefilter_entity_neighbors_csr(
                    st.element_neighbors, raw_nrms, cfg.sheet_crease_cos
                )
            )
            box_of_node = np.empty(n_nodes_tot, dtype=np.int64)
            for b_id in range(tree.levels[0].n_boxes):
                box_of_node[
                    tree.perm[
                        int(tree.leaf_starts[b_id]) : int(
                            tree.leaf_ends[b_id])]] = b_id
            n_el = len(st.element_neighbors)
            min_b, max_b = np.full(n_el, n_nodes_tot + 1,
                dtype=np.int64), np.full(n_el, -1, dtype=np.int64)
            np.minimum.at(min_b, st.node_elem, box_of_node)
            np.maximum.at(max_b, st.node_elem, box_of_node)
            strad_mask = max_b > min_b
            straddling_flags = np.ascontiguousarray(strad_mask, dtype=np.int8)
            straddling_entities = frozenset(np.nonzero(strad_mask)[0].tolist())
        elif has_node_adj:
            assert st.node_neighbors is not None
            entity_neighbors, ent_nbr_ip, ent_nbr_ix = (
                _prefilter_entity_neighbors_csr(
                    st.node_neighbors,
                    None if nrms is None else _unit_normals(nrms),
                    cfg.sheet_crease_cos,
                )
            )

    c_bfs_sheet_id = c_bfs_n_sheets = c_bfs_is_bnd = None
    if (
        do_sheet_split and sheet_mode == "topology" and has_mesh_adj
        and ent_nbr_ip is not None and ent_nbr_ix is not None and cfg.use_compiled_c
    ):
        lib_bfs = _get_mg_compiled_lib()
        if lib_bfs is not None:
            c_bfs_sheet_id = np.empty(n_nodes_tot, dtype=np.int32)
            c_bfs_n_sheets = np.empty(tree.levels[0].n_boxes, dtype=np.int32)
            c_bfs_is_bnd = np.empty(n_nodes_tot, dtype=np.int32)
            ne_c = np.ascontiguousarray(st.node_elem,
                dtype=np.int64) if (has_elem_adj
                and st.node_elem is not None) else None
            cid_c = np.ascontiguousarray(st.surface_component_ids,
                dtype=np.int64) if (has_comp_ids
                and st.surface_component_ids is not None) else None
            strad_i32 = np.ascontiguousarray(straddling_flags,
                dtype=np.int32) if straddling_flags is not None else None
            lib_bfs.mg_batched_leaf_topo_bfs_i32(
                int(tree.levels[0].n_boxes), int(ent_nbr_ip.size) - 1,
                int(ne_c is not None), int(cid_c is not None),
                int(strad_i32 is not None),
                _mg_arr_i64(tree.leaf_starts), _mg_arr_i64(tree.leaf_ends),
                _mg_arr_i64(tree.perm),
                _mg_arr_i32(ent_nbr_ip), _mg_arr_i32(ent_nbr_ix), _mg_arr_i64(ne_c),
                _mg_arr_i64(cid_c),
                _mg_arr_i32(strad_i32), _mg_arr_i32(c_bfs_sheet_id),
                _mg_arr_i32(c_bfs_n_sheets), _mg_arr_i32(c_bfs_is_bnd),
            )

    t_basis0 = time.perf_counter()
    lev0_tree = tree.levels[0]
    n_leaves = lev0_tree.n_boxes
    h0_full = float(lev0_tree.box_extent)
    h0_half = 0.5 * h0_full
    tree_origin = tree.root_center - 0.5 * tree.root_extent
    n_corners = 1 << dim
    need_pc_nodes = do_sheet_split and sheet_mode == "topology" and (
        not has_mesh_adj)

    leaf_q_list: list[np.ndarray] = []
    leaf_q_sc_list: list[np.ndarray] = []
    cur_sheets: list[list[_LocalSheetMeta]] = []
    leaf_ranks = np.zeros(n_leaves, dtype=np.int64)
    leaf_sc_ranks = np.zeros(n_leaves, dtype=np.int64)
    eye_comp = np.eye(n_comp, dtype=np.float64)
    n_leaf_split = leaf_max_k = 0
    leaf_k_counts: dict[int, int] = {}

    def _make_sheet_meta(
        c0: int, c1: int, m_poly: np.ndarray, g_idx: np.ndarray,
        ent_g: frozenset[int], bnd_g: frozenset[int] | None, cid_g: int,
        sp_g: float, cap_g: float, s0: int, wb: np.ndarray,
        nb_loc: np.ndarray | None,
    ) -> _LocalSheetMeta:
        return _LocalSheetMeta(
            col_start=c0, col_end=c1, m_poly=m_poly,
            mean_nrm=_weighted_mean_normal(nb_loc, wb, g_idx, dim),
            w_sum=float(np.sum(wb[g_idx])), elem_ids=ent_g,
            boundary_elem_ids=(
                bnd_g if bnd_g is not None
                else _compute_boundary_entities(ent_g, entity_neighbors,
                straddling_entities)
            ),
            comp_id=cid_g,
            node_idx=(s0 + g_idx).astype(np.int64) if need_pc_nodes else None,
            spacing=sp_g, dn_cap=cap_g,
        )

    for b in range(n_leaves):
        s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
        n_loc = s1 - s0
        xb, swb, wb = pts_p[s0:s1], sqrt_w_p[s0:s1], wts_p[s0:s1]
        nb_loc = None if nrms_p is None else nrms_p[s0:s1]
        orig_b = tree.perm[s0:s1]

        sheet_specs: list[tuple[np.ndarray, frozenset[int], frozenset[int] | None,
            int, float, float]] = []
        if do_sheet_split and n_loc >= 2:
            if sheet_mode == "normal":
                assert nb_loc is not None
                sheet_specs = [
                    (g, frozenset(), None, -1, 0.0, math.inf)
                    for g in _partition_normal_sheets(
                        nb_loc, threshold=cfg.sheet_normal_threshold,
                        max_splits=cfg.max_sheet_splits
                    )
                ]
            elif (
                has_mesh_adj and c_bfs_sheet_id is not None
                and c_bfs_n_sheets is not None and c_bfs_is_bnd is not None
            ):
                sh_ids_b, bnd_b, n_sh_b = c_bfs_sheet_id[s0:s1], c_bfs_is_bnd[
                    s0:s1], int(c_bfs_n_sheets[b])
                u_nrm_b = None if nb_loc is None else _unit_normals(nb_loc)
                ent_of = st.node_elem[orig_b] if (has_elem_adj
                    and st.node_elem is not None) else orig_b
                for sid in range(n_sh_b):
                    pos_arr = np.arange(n_loc,
                        dtype=np.int64) if n_sh_b == 1 else np.nonzero(sh_ids_b
                        == sid)[0].astype(np.int64)
                    if pos_arr.size == 0:
                        continue
                    cid_s = int(
                        st.surface_component_ids[orig_b[int(pos_arr[0])]]) if (
                            has_comp_ids
                            and st.surface_component_ids is not None) else -1
                    sub_g = _refine_component_normal_wrap(
                        pos_arr, u_nrm_b,
                        normal_threshold=cfg.sheet_normal_threshold,
                        max_splits=cfg.max_sheet_splits
                    )
                    if len(sub_g) == 1:
                        sheet_specs.append((
                            pos_arr, frozenset(ent_of[pos_arr].tolist()),
                            frozenset(ent_of[pos_arr[bnd_b[pos_arr] != 0]].tolist()),
                            cid_s, 0.0, math.inf,
                        ))
                    else:
                        sheet_specs.extend((sg, frozenset(ent_of[sg].tolist()), None,
                            cid_s, 0.0, math.inf) for sg in sub_g)
                if len(sheet_specs) > 1:
                    sheet_specs.sort(key=lambda it: int(it[0][0]) if it[0].size > 0
                        else -1)
            elif has_mesh_adj or has_comp_ids:
                topo_grps = _partition_mesh_topology_sheets(
                    orig_b, nb_loc, node_elem=st.node_elem,
                    element_neighbors=entity_neighbors if has_elem_adj else None,
                    elem_normals=None,
                    node_neighbors=entity_neighbors if has_node_adj else None,
                    surface_component_ids=st.surface_component_ids,
                    crease_cos=cfg.sheet_crease_cos,
                    normal_threshold=cfg.sheet_normal_threshold,
                    max_splits=cfg.max_sheet_splits,
                )
                if (not has_mesh_adj) and (nb_loc is not None):
                    for g_c, ent_c, cid_c in topo_grps:
                        sub_g, sp_c, cap_c = _partition_point_cloud_6d_sheets(
                            xb[g_c], nb_loc[g_c], h0_full,
                            cos_tol=cfg.sheet_crease_cos,
                            normal_threshold=cfg.sheet_normal_threshold,
                            max_splits=cfg.max_sheet_splits,
                        )
                        sheet_specs.extend((g_c[sg], ent_c, None, cid_c, sp_c,
                            cap_c) for sg in sub_g)
                else:
                    sheet_specs = [(g_c, ent_c, None, cid_c, 0.0, math.inf) for g_c,
                        ent_c, cid_c in topo_grps]
            else:
                assert nb_loc is not None
                pc_grps, sp_b, cap_b = _partition_point_cloud_6d_sheets(
                    xb, nb_loc, h0_full, cos_tol=cfg.sheet_crease_cos,
                    normal_threshold=cfg.sheet_normal_threshold,
                    max_splits=cfg.max_sheet_splits,
                )
                sheet_specs = [(g, frozenset(), None, -1, sp_b,
                    cap_b) for g in pc_grps]
        else:
            ent_all = (
                frozenset(int(st.node_elem[i]) for i in orig_b)
                if (has_elem_adj and st.node_elem is not None)
                else (frozenset(int(i) for i in orig_b) if has_node_adj
                else frozenset())
            )
            cid_all = int(st.surface_component_ids[orig_b[0]]) if (has_comp_ids
                and st.surface_component_ids is not None and n_loc > 0) else -1
            sheet_specs = [(np.arange(n_loc, dtype=np.int64), ent_all, None, cid_all,
                0.25 * h0_full, math.inf)]

        if use_hat:
            box_lo = tree_origin + lev0_tree.grid_coords[b].astype(
                np.float64) * h0_full
            q_tri = _eval_trilinear_local_basis((xb - box_lo[None, :]) / h0_full,
                dim)
            if cfg.use_weight_scaling:
                q_tri = swb[:, None] * q_tri
            k_b = len(sheet_specs)
            n_leaf_split += int(k_b > 1)
            q_b_sc = np.zeros((n_loc, k_b * n_corners), dtype=np.float64)
            box_sheets = []
            for s_i, (g_idx, ent_g, bnd_g, cid_g, sp_g,
                cap_g) in enumerate(sheet_specs):
                c0, c1 = s_i * n_corners, (s_i + 1) * n_corners
                q_b_sc[g_idx, c0:c1] = q_tri[g_idx]
                box_sheets.append(_make_sheet_meta(c0, c1, np.zeros((0, 0)), g_idx,
                    ent_g, bnd_g, cid_g, sp_g, cap_g, s0, wb, nb_loc))
            cur_sheets.append(box_sheets)
        else:
            wv_b = swb[:,
                None] * _eval_legendre_poly_basis((xb - lev0_tree.centers[b][None,
                :]) / h0_half, m_idx, deg)
            multi = len(sheet_specs) > 1
            n_leaf_split += int(multi)
            q_parts, box_sheets, col_cur = [], [], 0
            for g_idx, ent_g, bnd_g, cid_g, sp_g, cap_g in sheet_specs:
                wv_g = wv_b[g_idx] if multi else wv_b
                q_g = _rank_revealing_orthonormal_basis(wv_g, tol=cfg.basis_tol)
                r_g = int(q_g.shape[1])
                if multi and r_g == 0:
                    continue
                q_parts.append((g_idx, q_g))
                box_sheets.append(_make_sheet_meta(col_cur, col_cur + r_g,
                    q_g.T @ wv_g, g_idx, ent_g, bnd_g, cid_g, sp_g, cap_g, s0, wb,
                    nb_loc))
                col_cur += r_g
            if multi:
                q_b_sc, c0_q = np.zeros((n_loc, col_cur), dtype=np.float64), 0
                for g_idx, q_g in q_parts:
                    rg = int(q_g.shape[1])
                    q_b_sc[g_idx, c0_q : c0_q + rg] = q_g
                    c0_q += rg
            else:
                q_b_sc = q_parts[0][1]
            cur_sheets.append(box_sheets)
            k_b = len(box_sheets)

        q_b = q_b_sc if n_comp == 1 else np.ascontiguousarray(np.kron(q_b_sc,
            eye_comp), dtype=np.float64)
        leaf_max_k = max(leaf_max_k, k_b)
        leaf_k_counts[k_b] = leaf_k_counts.get(k_b, 0) + 1
        leaf_q_list.append(q_b)
        leaf_q_sc_list.append(q_b_sc)
        leaf_ranks[b], leaf_sc_ranks[b] = int(q_b.shape[1]), int(q_b_sc.shape[1])

    max_skel_interp_entry = 0.0
    leaf_skel_counts = np.zeros(n_leaves, dtype=np.int64)
    leaf_skel_coords_list, leaf_mono_list, leaf_mono_src_list, leaf_dip_list = [], [
        ], [], []
    if st.leaf_hypersingular_curl_builder is None:
        leaf_pts_batch = [
            pts_p[int(tree.leaf_starts[b]) : int(tree.leaf_ends[b])] for b in range(
                n_leaves)]
        sk_l0, ip_l0, max_e_l0 = _batched_bounded_skeleton_id(
            leaf_pts_batch, s_idx, s_deg, tol=skel_tol_eff, max_entry=2.0,
            max_rank=n_skel_poly, use_compiled_c=cfg.use_compiled_c,
            n_threads=cfg.n_threads,
        )
        max_skel_interp_entry = max(max_skel_interp_entry, max_e_l0)
        for b in range(n_leaves):
            s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
            swb, wb, q_b_sc, interp_b = sqrt_w_p[s0:s1], wts_p[
                s0:s1], leaf_q_sc_list[b], ip_l0[b]
            s_b = int(sk_l0[b].size)
            leaf_skel_counts[b] = s_b
            leaf_skel_coords_list.append(leaf_pts_batch[b][sk_l0[b]])
            q_wt = (q_b_sc.T * swb[None, :]) if cfg.use_weight_scaling else q_b_sc.T
            mono_b = q_wt @ interp_b
            leaf_mono_list.append(mono_b)
            if st.r_rcip_leaf_blocks is not None:
                q_src_w = (st.r_rcip_leaf_blocks[b] @ (inv_sqrt_w_p[s0:s1,
                    None] * q_b_sc)).T * wb[None, :]
                mono_src_b = q_src_w @ interp_b
            else:
                q_src_w = q_wt if cfg.use_weight_scaling else (q_b_sc.T * wb[None,
                    :])
                mono_src_b = (mono_b if cfg.use_weight_scaling
                    else (q_src_w @ interp_b)).astype(dt, copy=False)
            leaf_mono_src_list.append(mono_src_b)
            dip_b = np.zeros((dim, int(q_b_sc.shape[1]), s_b), dtype=dt)
            if nrms_p is not None:
                nb = nrms_p[s0:s1]
                for a in range(dim):
                    dip_b[a] = (q_src_w * nb[:, a][None, :]) @ interp_b
            leaf_dip_list.append(dip_b)

    r_pad_0, r_sc_pad_0 = max(1, int(np.max(leaf_ranks))), max(1,
        int(np.max(leaf_sc_ranks)))
    s_pad_0 = max(1,
        int(np.max(leaf_skel_counts))) if leaf_skel_counts.size > 0 else 1
    skel_coords_0 = np.zeros((n_leaves, s_pad_0, dim), dtype=np.float64)
    mono_0 = np.zeros((n_leaves, r_sc_pad_0, s_pad_0), dtype=np.float64)
    mono_src_0 = np.zeros((n_leaves, r_sc_pad_0, s_pad_0), dtype=dt)
    dip_0 = np.zeros((n_leaves, dim, r_sc_pad_0, s_pad_0), dtype=dt)
    vec_mono_levels = vec_mono_src_levels = curl_levels = None

    if st.leaf_hypersingular_curl_builder is None:
        if is_vec and use_energy_ortho:
            vm_0, vms_0 = np.zeros((n_leaves, n_comp, r_pad_0,
                s_pad_0)), np.zeros((n_leaves, n_comp, r_pad_0, s_pad_0))
            for b in range(n_leaves):
                rb_sc, sb = int(leaf_sc_ranks[b]), int(leaf_skel_counts[b])
                for ci in range(n_comp):
                    vm_0[b, ci, ci : n_comp * rb_sc : n_comp,
                        :sb] = leaf_mono_list[b]
                    vms_0[b, ci, ci : n_comp * rb_sc : n_comp,
                        :sb] = leaf_mono_src_list[b]
            vec_mono_levels, vec_mono_src_levels = [vm_0], [vms_0]
        for b in range(n_leaves):
            rb_sc, sb = int(leaf_sc_ranks[b]), int(leaf_skel_counts[b])
            skel_coords_0[b, :sb, :] = leaf_skel_coords_list[b]
            mono_0[b, :rb_sc, :sb] = leaf_mono_list[b]
            mono_src_0[b, :rb_sc, :sb] = leaf_mono_src_list[b]
            dip_0[b, :, :rb_sc, :sb] = leaf_dip_list[b]
    else:
        curl_0, curl_sc_l, max_curl_ip = st.leaf_hypersingular_curl_builder(
            tree, leaf_q_list, s_idx, s_deg, skel_tol_eff
        )
        curl_levels = [curl_0]
        leaf_skel_counts = np.array([int(sc.shape[0]) for sc in curl_sc_l],
            dtype=np.int64)
        s_pad_0 = max(1, int(np.max(leaf_skel_counts)))
        skel_coords_0 = np.zeros((n_leaves, s_pad_0, dim), dtype=np.float64)
        for b in range(n_leaves):
            sb = int(leaf_skel_counts[b])
            if sb > 0:
                skel_coords_0[b, :sb, :] = curl_sc_l[b]
        mono_0 = np.zeros((n_leaves, r_sc_pad_0, s_pad_0), dtype=np.float64)
        mono_src_0 = np.zeros((n_leaves, r_sc_pad_0, s_pad_0), dtype=dt)
        dip_0 = np.zeros((n_leaves, dim, r_sc_pad_0, s_pad_0), dtype=dt)
        max_skel_interp_entry = float(max_curl_ip)

    r1_levels, r1_n_comp, r1_vecs_p = None, 0, None
    if st.rank1_stab_vec is not None and abs(st.rank1_stab_alpha) > 0.0:
        v_arr = np.atleast_2d(np.asarray(st.rank1_stab_vec, dtype=np.float64))
        r1_n_comp, r1_vecs_p = int(v_arr.shape[0]), v_arr[:, dof_perm]
        r1_0 = np.zeros((n_leaves, r1_n_comp, r_pad_0), dtype=np.float64)
        for b in range(n_leaves):
            ds0, ds1, rb = int(dof_leaf_starts[b]), int(dof_leaf_ends[b]), int(
                leaf_ranks[b])
            if rb > 0:
                vb = r1_vecs_p[:, ds0:ds1] * dof_sqrt_w_p[None,
                    ds0:ds1] if cfg.use_weight_scaling else r1_vecs_p[:, ds0:ds1]
                r1_0[b, :, :rb] = vb @ leaf_q_list[b]
        r1_levels = [r1_0]

    st.__dict__.update(
        all_level_sheets=[cur_sheets], child_to_parent_sheet=[],
        cur_sheets=cur_sheets,
        curl_levels=curl_levels, dim=dim, dip_levels=[dip_0],
        do_sheet_split=do_sheet_split,
        dof_leaf_ends=dof_leaf_ends, dof_leaf_starts=dof_leaf_starts,
        dof_sqrt_w_p=dof_sqrt_w_p,
        dt=dt,
        eff_bot_cap=int(cfg.max_bottom_dofs if st.eff_max_bottom_dofs is None
        else st.eff_max_bottom_dofs),
        entity_neighbors=entity_neighbors, entity_normals=None, eye_comp=eye_comp,
        has_comp_ids=has_comp_ids, has_mesh_adj=has_mesh_adj,
        inv_sqrt_w_p=inv_sqrt_w_p,
        is_vec=is_vec, leaf_q_list=leaf_q_list, max_sheets_per_level=[leaf_max_k],
        max_skel_interp_entry=max_skel_interp_entry, mono_levels=[mono_0],
        mono_src_levels=[mono_src_0], n_comp=n_comp, n_corners=n_corners,
        n_fine_dofs_tot=n_nodes_tot * n_comp, n_leaves=n_leaves, n_poly=n_poly,
        n_skel_poly=n_skel_poly, n_split_per_level=[n_leaf_split], nrms=nrms,
        nrms_p=nrms_p,
        pts=pts, pts_p=pts_p, r1_levels=r1_levels, r1_n_comp=r1_n_comp,
        r1_vecs_p=r1_vecs_p,
        r_pad_list=[r_pad_0], r_sc_pad_list=[r_sc_pad_0], ranks_list=[leaf_ranks],
        s_deg=s_deg, s_idx=s_idx, s_pad_list=[s_pad_0],
        sc_ranks_list=[leaf_sc_ranks],
        sheet_counts_per_level=[dict(sorted(leaf_k_counts.items()))],
        sheet_mode=sheet_mode, sheet_mode_used=sheet_mode_used, shifts=shifts,
        skel_coords_levels=[skel_coords_0], skel_counts_list=[leaf_skel_counts],
        skel_j_levels=[None], skel_tol_eff=skel_tol_eff, sqrt_w_p=sqrt_w_p,
        straddling_entities=straddling_entities,
        sym_enforce=bool((cfg.symmetrize_operator or use_energy_ortho)
        and not st.is_complex),
        t_basis0=t_basis0, transfer_levels=[None], use_energy_ortho=use_energy_ortho,
        use_hat=use_hat, vec_mono_levels=vec_mono_levels,
        vec_mono_src_levels=vec_mono_src_levels, wts=wts, wts_p=wts_p,
    )
