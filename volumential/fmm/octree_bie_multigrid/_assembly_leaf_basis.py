# SPDX-License-Identifier: MIT
"""Assembly state container, prelude, and Level-0 leaf basis construction."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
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


@dataclass
class _AssemblyState:
    """Mutable cross-stage state for octree multigrid hierarchy assembly."""

    a_tilde_perm: Any = None
    all_level_sheets: Any = None
    alpha: Any = None
    basis_ms: Any = None
    beta: Any = None
    box_node_idx: Any = None
    child_to_parent_sheet: Any = None
    cls: Any = None
    compiled_c_used: Any = None
    config: Any = None
    cur_sheets: Any = None
    curl_levels: Any = None
    dim: Any = None
    dip_levels: Any = None
    do_sheet_split: Any = None
    dof_leaf_ends: Any = None
    dof_leaf_starts: Any = None
    dof_sqrt_w_p: Any = None
    dt: Any = None
    eff_bot_cap: Any = None
    eff_max_bottom_dofs: Any = None
    element_neighbors: Any = None
    energy_cross_detail_levels: Any = None
    energy_leaf_coupled: Any = None
    energy_parent_detail_levels: Any = None
    entity_neighbors: Any = None
    entity_normals: Any = None
    exact_galerkin_matrix: Any = None
    exclude_r1_in_smoother: Any = None
    eye_comp: Any = None
    fine_matvec: Any = None
    fine_near_csr: Any = None
    fine_to_lev_q: Any = None
    gamma: Any = None
    has_comp_ids: Any = None
    has_mesh_adj: Any = None
    hat_box_vids: Any = None
    hat_e_mats: Any = None
    hat_e_mats_t: Any = None
    hat_levels_out: Any = None
    hat_p_fine_0: Any = None
    hat_prolong_v: Any = None
    hat_r_0_fine: Any = None
    hat_restrict_v: Any = None
    hat_vert_coords: Any = None
    inv_sqrt_w_p: Any = None
    is_complex: Any = None
    is_vec: Any = None
    leaf_coupled_frac: Any = None
    leaf_coupled_mask: Any = None
    leaf_d0_blocks: Any = None
    leaf_d0_inv: Any = None
    leaf_diag_scalar_inv: Any = None
    leaf_far_pair_eval: Any = None
    leaf_gs_lower_list: Any = None
    leaf_gs_upper_list: Any = None
    leaf_hypersingular_curl_builder: Any = None
    leaf_l1_fine: Any = None
    leaf_near_builder: Any = None
    leaf_pair_norms_getter: Any = None
    leaf_q_list: Any = None
    leaf_schwarz_invs: Any = None
    leaf_schwarz_ov_scale: Any = None
    leaf_schwarz_patches: Any = None
    level_coupled_fracs: Any = None
    list1_blocks_0: Any = None
    list1_blocks_levels: Any = None
    list2_blocks_levels: Any = None
    list2_ms: Any = None
    max_sheets_per_level: Any = None
    max_skel_interp_entry: Any = None
    mf_vec_l2_flags: Any = None
    mono_levels: Any = None
    mono_src_levels: Any = None
    n_comp: Any = None
    n_corners: Any = None
    n_eff_levels: Any = None
    n_fine_dofs_tot: Any = None
    n_leaves: Any = None
    n_poly: Any = None
    n_pruned_hat_modes: Any = None
    n_skel_poly: Any = None
    n_split_per_level: Any = None
    near_ms: Any = None
    node_elem: Any = None
    node_neighbors: Any = None
    nodes: Any = None
    normals: Any = None
    nrms: Any = None
    nrms_p: Any = None
    ortho_levels: Any = None
    pts: Any = None
    pts_p: Any = None
    r1_levels: Any = None
    r1_n_comp: Any = None
    r1_vecs_p: Any = None
    r_pad_list: Any = None
    r_rcip_leaf_blocks: Any = None
    r_sc_pad_list: Any = None
    rank1_stab_alpha: Any = None
    rank1_stab_vec: Any = None
    ranks_list: Any = None
    s_deg: Any = None
    s_idx: Any = None
    s_pad_list: Any = None
    sc_ranks_list: Any = None
    schwarz_mode: Any = None
    sheet_counts_per_level: Any = None
    sheet_mode: Any = None
    sheet_mode_used: Any = None
    shifts: Any = None
    skel_coords_levels: Any = None
    skel_counts_list: Any = None
    skel_j_levels: Any = None
    skel_tol_eff: Any = None
    smoother_ms: Any = None
    spec: Any = None
    sqrt_w_p: Any = None
    straddling_entities: Any = None
    strong_norm: Any = None
    strong_tol: Any = None
    surface_component_ids: Any = None
    sym_enforce: Any = None
    t_all0: Any = None
    t_basis0: Any = None
    t_lu0: Any = None
    t_sm0: Any = None
    t_tree_ms: Any = None
    transfer_levels: Any = None
    tree: Any = None
    use_energy_ortho: Any = None
    use_hat: Any = None
    vec_mono_levels: Any = None
    vec_mono_src_levels: Any = None
    want_schwarz: Any = None
    want_sgs: Any = None
    want_strong_l1: Any = None
    weights: Any = None
    wts: Any = None
    wts_p: Any = None


def run_stage0_and_leaf_basis(st: _AssemblyState) -> None:
    """Run Stage 0 (prelude & sheet splitting) and Stage 1A (leaf basis)."""
    config = st.config
    eff_max_bottom_dofs = st.eff_max_bottom_dofs
    element_neighbors = st.element_neighbors
    is_complex = st.is_complex
    leaf_hypersingular_curl_builder = st.leaf_hypersingular_curl_builder
    node_elem = st.node_elem
    node_neighbors = st.node_neighbors
    nodes = st.nodes
    normals = st.normals
    r_rcip_leaf_blocks = st.r_rcip_leaf_blocks
    rank1_stab_alpha = st.rank1_stab_alpha
    rank1_stab_vec = st.rank1_stab_vec
    spec = st.spec
    surface_component_ids = st.surface_component_ids
    tree = st.tree
    weights = st.weights
    """Build the complete multilevel orthonormal or trilinear-hat hierarchy."""
    t_all0 = time.perf_counter()
    dt = np.dtype(np.complex128 if is_complex else np.float64)
    dim = spec.dim
    n_comp = spec.n_components
    is_vec = n_comp > 1
    use_hat = config.basis == "trilinear_hat"
    if use_hat and is_vec:
        raise ValueError(
            "basis='trilinear_hat' is currently supported for scalar PDEs only"
        )
    use_energy_ortho = bool(
        config.energy_orthonormal and not is_complex and not use_hat
    )
    eff_bot_cap = (
        int(config.max_bottom_dofs)
        if eff_max_bottom_dofs is None
        else int(eff_max_bottom_dofs)
    )
    deg = config.poly_degree
    s_deg = (
        max(3, deg)
        if config.skel_degree is None
        else max(deg, int(config.skel_degree))
    )
    skel_tol_eff = (
        1e-4 if config.skel_tol is None else float(config.skel_tol)
    )
    max_skel_interp_entry = 0.0
    m_idx = _total_degree_multi_indices(dim, deg)
    s_idx = _total_degree_multi_indices(dim, s_deg)
    n_poly = len(m_idx)
    n_skel_poly = len(s_idx)
    shifts = (
        _build_trilinear_child_to_parent_shifts(dim)
        if use_hat
        else _build_child_to_parent_shifts(dim, deg, m_idx)
    )
    sheet_mode = config.resolved_sheet_split_mode
    has_elem_adj = node_elem is not None and element_neighbors is not None
    has_node_adj = (not has_elem_adj) and (node_neighbors is not None)
    has_mesh_adj = has_elem_adj or has_node_adj
    has_comp_ids = surface_component_ids is not None
    do_sheet_split = False
    sheet_mode_used = "off"
    if sheet_mode == "normal" and normals is not None:
        do_sheet_split = True
        sheet_mode_used = "normal"
    elif sheet_mode == "topology":
        if has_mesh_adj or has_comp_ids:
            do_sheet_split = True
            sheet_mode_used = "topology_mesh"
        elif normals is not None:
            do_sheet_split = True
            sheet_mode_used = "topology_point_cloud"
    sym_enforce = bool(
        (config.symmetrize_operator or use_energy_ortho)
        and not is_complex
    )

    pts = np.ascontiguousarray(nodes, dtype=np.float64)
    n_nodes_tot = int(pts.shape[0])
    n_fine_dofs_tot = n_nodes_tot * n_comp
    nrms = (
        None
        if normals is None
        else np.ascontiguousarray(normals, dtype=np.float64)
    )
    wts = np.ascontiguousarray(weights, dtype=np.float64)
    sqrt_w = (
        np.sqrt(np.maximum(wts, 1e-30))
        if config.use_weight_scaling
        else np.ones_like(wts)
    )
    inv_sqrt_w = 1.0 / sqrt_w

    pts_p = pts[tree.perm]
    nrms_p = None if nrms is None else nrms[tree.perm]
    wts_p = wts[tree.perm]
    sqrt_w_p = sqrt_w[tree.perm]
    inv_sqrt_w_p = inv_sqrt_w[tree.perm]
    if n_comp == 1:
        dof_perm = tree.perm
        dof_leaf_starts = tree.leaf_starts
        dof_leaf_ends = tree.leaf_ends
        dof_sqrt_w_p = sqrt_w_p
    else:
        c_rng_a = np.arange(n_comp, dtype=np.int64)
        dof_perm = np.ascontiguousarray(
            (n_comp * tree.perm[:, None] + c_rng_a[None, :]).ravel(),
            dtype=np.int64,
        )
        dof_leaf_starts = np.ascontiguousarray(
            n_comp * tree.leaf_starts, dtype=np.int64
        )
        dof_leaf_ends = np.ascontiguousarray(
            n_comp * tree.leaf_ends, dtype=np.int64
        )
        dof_sqrt_w_p = np.repeat(sqrt_w_p, n_comp)

    entity_neighbors: Sequence[Sequence[int]] | None = None
    entity_normals: np.ndarray | None = None
    ent_nbr_ip: np.ndarray | None = None
    ent_nbr_ix: np.ndarray | None = None
    straddling_entities: frozenset[int] = frozenset()
    straddling_flags: np.ndarray | None = None
    if do_sheet_split and sheet_mode == "topology":
        if has_elem_adj:
            assert node_elem is not None and element_neighbors is not None
            raw_ent_nbrs: Sequence[Sequence[int]] = element_neighbors
            raw_ent_nrms = (
                _compute_element_normals(
                    node_elem, nrms, wts, len(element_neighbors)
                )
                if nrms is not None
                else None
            )
            entity_neighbors, ent_nbr_ip, ent_nbr_ix = (
                _prefilter_entity_neighbors_csr(
                    raw_ent_nbrs, raw_ent_nrms, config.sheet_crease_cos
                )
            )
            entity_normals = None
            # Identify elements whose nodes span >1 leaf box (straddling)
            box_of_node = np.empty(n_nodes_tot, dtype=np.int64)
            for b_id in range(tree.levels[0].n_boxes):
                box_of_node[
                    tree.perm[
                        int(tree.leaf_starts[b_id]) : int(tree.leaf_ends[b_id])
                    ]
                ] = b_id
            n_el_tot = len(element_neighbors)
            min_b = np.full(n_el_tot, n_nodes_tot + 1, dtype=np.int64)
            max_b = np.full(n_el_tot, -1, dtype=np.int64)
            np.minimum.at(min_b, node_elem, box_of_node)
            np.maximum.at(max_b, node_elem, box_of_node)
            strad_mask = max_b > min_b
            straddling_flags = np.ascontiguousarray(strad_mask, dtype=np.int8)
            straddling_entities = frozenset(np.nonzero(strad_mask)[0].tolist())
        elif has_node_adj:
            assert node_neighbors is not None
            raw_ent_nrms_n: np.ndarray | None = None
            if nrms is not None:
                n_len = np.maximum(
                    np.linalg.norm(nrms, axis=1, keepdims=True), 1e-30
                )
                raw_ent_nrms_n = nrms / n_len
            entity_neighbors, ent_nbr_ip, ent_nbr_ix = (
                _prefilter_entity_neighbors_csr(
                    node_neighbors, raw_ent_nrms_n, config.sheet_crease_cos
                )
            )
            entity_normals = None

    # Pre-run batched C99 leaf topology BFS once for all leaves
    c_bfs_sheet_id: np.ndarray | None = None
    c_bfs_n_sheets: np.ndarray | None = None
    c_bfs_is_bnd: np.ndarray | None = None
    if (
        do_sheet_split
        and sheet_mode == "topology"
        and has_mesh_adj
        and ent_nbr_ip is not None
        and ent_nbr_ix is not None
        and config.use_compiled_c
    ):
        lib_c_bfs = _get_mg_compiled_lib()
        if lib_c_bfs is not None:
            n_ent_bfs = int(ent_nbr_ip.size) - 1
            c_bfs_sheet_id = np.empty(n_nodes_tot, dtype=np.int32)
            c_bfs_n_sheets = np.empty(tree.levels[0].n_boxes, dtype=np.int32)
            c_bfs_is_bnd = np.empty(n_nodes_tot, dtype=np.int32)
            ne_c = (
                np.ascontiguousarray(node_elem, dtype=np.int64)
                if (has_elem_adj and node_elem is not None)
                else None
            )
            cid_c = (
                np.ascontiguousarray(surface_component_ids, dtype=np.int64)
                if (has_comp_ids and surface_component_ids is not None)
                else None
            )
            strad_i32 = (
                np.ascontiguousarray(straddling_flags, dtype=np.int32)
                if straddling_flags is not None
                else None
            )
            lib_c_bfs.mg_batched_leaf_topo_bfs_i32(
                int(tree.levels[0].n_boxes),
                n_ent_bfs,
                1 if ne_c is not None else 0,
                1 if cid_c is not None else 0,
                1 if strad_i32 is not None else 0,
                _mg_arr_i64(tree.leaf_starts),
                _mg_arr_i64(tree.leaf_ends),
                _mg_arr_i64(tree.perm),
                _mg_arr_i32(ent_nbr_ip),
                _mg_arr_i32(ent_nbr_ix),
                _mg_arr_i64(ne_c),
                _mg_arr_i64(cid_c),
                _mg_arr_i32(strad_i32),
                _mg_arr_i32(c_bfs_sheet_id),
                _mg_arr_i32(c_bfs_n_sheets),
                _mg_arr_i32(c_bfs_is_bnd),
            )

    # ------------------------------------------------------------------
    # Stage 1: Exact nested bases (orthonormal box or C^0 trilinear-hat)
    # ------------------------------------------------------------------
    t_basis0 = time.perf_counter()
    lev0_tree = tree.levels[0]
    n_leaves = lev0_tree.n_boxes
    h0_half = 0.5 * lev0_tree.box_extent
    h0_full = float(lev0_tree.box_extent)
    tree_origin = tree.root_center - 0.5 * tree.root_extent
    n_corners = 1 << dim

    leaf_q_list: list[np.ndarray] = []
    leaf_q_sc_list: list[np.ndarray] = []
    # Per-box local sheet descriptors (arbitrary k >= 1 sheets per box)
    cur_sheets: list[list[_LocalSheetMeta]] = []
    all_level_sheets: list[list[list[_LocalSheetMeta]]] = []
    child_to_parent_sheet: list[dict[tuple[int, int], int]] = []
    leaf_ranks = np.zeros(n_leaves, dtype=np.int64)
    leaf_sc_ranks = np.zeros(n_leaves, dtype=np.int64)
    n_split_per_level: list[int] = []
    max_sheets_per_level: list[int] = []
    sheet_counts_per_level: list[dict[int, int]] = []

    leaf_skel_coords_list: list[np.ndarray] = []
    leaf_interp_list: list[np.ndarray] = []
    leaf_mono_list: list[np.ndarray] = []
    leaf_mono_src_list: list[np.ndarray] = []
    leaf_dip_list: list[np.ndarray] = []
    leaf_skel_counts = np.zeros(n_leaves, dtype=np.int64)

    eye_comp = np.eye(n_comp, dtype=np.float64)
    n_leaf_split = 0
    leaf_max_k = 0
    leaf_k_counts: dict[int, int] = {}
    for b in range(n_leaves):
        s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
        n_loc = s1 - s0
        xb = pts_p[s0:s1]
        swb = sqrt_w_p[s0:s1]
        wb = wts_p[s0:s1]
        v_b = (
            np.empty((0, 0), dtype=np.float64)
            if use_hat
            else _eval_legendre_poly_basis(
                (xb - lev0_tree.centers[b][None, :]) / h0_half, m_idx, deg
            )
        )
        nb_loc = None if nrms_p is None else nrms_p[s0:s1]
        orig_b = tree.perm[s0:s1]

        # Partition leaf nodes into k_B >= 1 local surface sheets
        # (shared by BOTH box_legendre and C^0 trilinear_hat bases!)
        sheet_specs: list[
            tuple[
                np.ndarray,
                frozenset[int],
                frozenset[int] | None,
                int,
                float,
                float,
            ]
        ] = []
        if do_sheet_split and n_loc >= 2:
            if sheet_mode == "normal":
                assert nb_loc is not None
                n_grps = _partition_normal_sheets(
                    nb_loc,
                    threshold=config.sheet_normal_threshold,
                    max_splits=config.max_sheet_splits,
                )
                sheet_specs = [
                    (g, frozenset(), None, -1, 0.0, math.inf) for g in n_grps
                ]
            elif (
                has_mesh_adj
                and c_bfs_sheet_id is not None
                and c_bfs_n_sheets is not None
                and c_bfs_is_bnd is not None
            ):
                sh_ids_b = c_bfs_sheet_id[s0:s1]
                bnd_b = c_bfs_is_bnd[s0:s1]
                n_sh_b = int(c_bfs_n_sheets[b])
                u_nrm_b: np.ndarray | None = None
                if nb_loc is not None:
                    nrm_len = np.linalg.norm(nb_loc, axis=1, keepdims=True)
                    u_nrm_b = nb_loc / np.maximum(nrm_len, 1e-30)
                ent_of_pos = (
                    node_elem[orig_b]
                    if (has_elem_adj and node_elem is not None)
                    else orig_b
                )
                for sid in range(n_sh_b):
                    pos_arr = (
                        np.arange(n_loc, dtype=np.int64)
                        if n_sh_b == 1
                        else np.nonzero(sh_ids_b == sid)[0].astype(np.int64)
                    )
                    if pos_arr.size == 0:
                        continue
                    cid_s = (
                        int(surface_component_ids[orig_b[int(pos_arr[0])]])
                        if (has_comp_ids and surface_component_ids is not None)
                        else -1
                    )
                    sub_g = _refine_component_normal_wrap(
                        pos_arr,
                        u_nrm_b,
                        normal_threshold=config.sheet_normal_threshold,
                        max_splits=config.max_sheet_splits,
                    )
                    if len(sub_g) == 1:
                        ent_s = frozenset(ent_of_pos[pos_arr].tolist())
                        bnd_s = frozenset(
                            ent_of_pos[pos_arr[bnd_b[pos_arr] != 0]].tolist()
                        )
                        sheet_specs.append(
                            (pos_arr, ent_s, bnd_s, cid_s, 0.0, math.inf)
                        )
                    else:
                        for sg in sub_g:
                            sg_ent = frozenset(ent_of_pos[sg].tolist())
                            sheet_specs.append(
                                (sg, sg_ent, None, cid_s, 0.0, math.inf)
                            )
                if len(sheet_specs) > 1:
                    sheet_specs.sort(
                        key=lambda it: int(it[0][0]) if it[0].size > 0 else -1
                    )
            elif has_mesh_adj or has_comp_ids:
                topo_grps = _partition_mesh_topology_sheets(
                    orig_b,
                    nb_loc,
                    node_elem=node_elem,
                    element_neighbors=(
                        entity_neighbors if has_elem_adj else None
                    ),
                    elem_normals=None,
                    node_neighbors=(
                        entity_neighbors if has_node_adj else None
                    ),
                    surface_component_ids=surface_component_ids,
                    crease_cos=config.sheet_crease_cos,
                    normal_threshold=config.sheet_normal_threshold,
                    max_splits=config.max_sheet_splits,
                )
                if (not has_mesh_adj) and (nb_loc is not None):
                    # Component IDs only + normals: refine each component
                    # with 6D point-cloud graph for intra-component folds
                    for g_c, ent_c, cid_c in topo_grps:
                        (
                            sub_g,
                            sp_c,
                            cap_c,
                        ) = _partition_point_cloud_6d_sheets(
                            xb[g_c],
                            nb_loc[g_c],
                            h0_full,
                            cos_tol=config.sheet_crease_cos,
                            normal_threshold=config.sheet_normal_threshold,
                            max_splits=config.max_sheet_splits,
                        )
                        for sg in sub_g:
                            sheet_specs.append(
                                (g_c[sg], ent_c, None, cid_c, sp_c, cap_c)
                            )
                else:
                    sheet_specs = [
                        (g_c, ent_c, None, cid_c, 0.0, math.inf)
                        for g_c, ent_c, cid_c in topo_grps
                    ]
            else:
                assert nb_loc is not None
                pc_grps, sp_b, cap_b = _partition_point_cloud_6d_sheets(
                    xb,
                    nb_loc,
                    h0_full,
                    cos_tol=config.sheet_crease_cos,
                    normal_threshold=config.sheet_normal_threshold,
                    max_splits=config.max_sheet_splits,
                )
                sheet_specs = [
                    (g, frozenset(), None, -1, sp_b, cap_b) for g in pc_grps
                ]
        else:
            ent_all = (
                frozenset(int(node_elem[i]) for i in orig_b)
                if has_elem_adj and node_elem is not None
                else (
                    frozenset(int(i) for i in orig_b)
                    if has_node_adj
                    else frozenset()
                )
            )
            cid_all = (
                int(surface_component_ids[orig_b[0]])
                if has_comp_ids
                and surface_component_ids is not None
                and n_loc > 0
                else -1
            )
            sheet_specs = [
                (
                    np.arange(n_loc, dtype=np.int64),
                    ent_all,
                    None,
                    cid_all,
                    0.25 * h0_full,
                    math.inf,
                )
            ]

        need_pc_nodes = (
            do_sheet_split
            and sheet_mode == "topology"
            and (not has_mesh_adj)
        )
        if use_hat:
            box_lo = (
                tree_origin
                + lev0_tree.grid_coords[b].astype(np.float64) * h0_full
            )
            xi_01 = (xb - box_lo[None, :]) / h0_full
            q_tri_all = _eval_trilinear_local_basis(xi_01, dim)
            if config.use_weight_scaling:
                q_tri_all = swb[:, None] * q_tri_all
            k_b = len(sheet_specs)
            if k_b > 1:
                n_leaf_split += 1
            q_b_sc = np.zeros((n_loc, k_b * n_corners), dtype=np.float64)
            box_sheets_h: list[_LocalSheetMeta] = []
            for s_idx_b, (
                g_idx,
                ent_g,
                bnd_g,
                cid_g,
                sp_g,
                cap_g,
            ) in enumerate(sheet_specs):
                c0_s = s_idx_b * n_corners
                c1_s = c0_s + n_corners
                q_b_sc[g_idx, c0_s:c1_s] = q_tri_all[g_idx]
                w_g = float(np.sum(wb[g_idx]))
                if nb_loc is not None and g_idx.size > 0:
                    mn = np.sum(nb_loc[g_idx] * wb[g_idx, None], axis=0)
                    mn_norm = float(np.linalg.norm(mn))
                    mean_n = (
                        mn / mn_norm
                        if mn_norm > 1e-14
                        else nb_loc[int(g_idx[0])].copy()
                    )
                else:
                    mean_n = np.zeros(dim, dtype=np.float64)
                box_sheets_h.append(
                    _LocalSheetMeta(
                        col_start=c0_s,
                        col_end=c1_s,
                        m_poly=np.zeros((0, 0), dtype=np.float64),
                        mean_nrm=mean_n,
                        w_sum=w_g,
                        elem_ids=ent_g,
                        boundary_elem_ids=(
                            bnd_g
                            if bnd_g is not None
                            else _compute_boundary_entities(
                                ent_g, entity_neighbors, straddling_entities
                            )
                        ),
                        comp_id=cid_g,
                        node_idx=(
                            (s0 + g_idx).astype(np.int64)
                            if need_pc_nodes
                            else None
                        ),
                        spacing=sp_g,
                        dn_cap=cap_g,
                    )
                )
            cur_sheets.append(box_sheets_h)
            r_b_sc = int(q_b_sc.shape[1])
        else:
            wv_b = swb[:, None] * v_b
            if len(sheet_specs) > 1:
                n_leaf_split += 1
                q_parts: list[tuple[np.ndarray, np.ndarray]] = []
                box_sheets: list[_LocalSheetMeta] = []
                col_cur = 0
                for g_idx, ent_g, bnd_g, cid_g, sp_g, cap_g in sheet_specs:
                    q_g = _rank_revealing_orthonormal_basis(
                        wv_b[g_idx], tol=config.basis_tol
                    )
                    r_g = int(q_g.shape[1])
                    if r_g == 0:
                        continue
                    m_g = q_g.T @ wv_b[g_idx]
                    w_g = float(np.sum(wb[g_idx]))
                    if nb_loc is not None:
                        mn = np.sum(
                            nb_loc[g_idx] * wb[g_idx, None], axis=0
                        )
                        mn_norm = float(np.linalg.norm(mn))
                        mean_n = (
                            mn / mn_norm
                            if mn_norm > 1e-14
                            else nb_loc[int(g_idx[0])].copy()
                        )
                    else:
                        mean_n = np.zeros(dim, dtype=np.float64)
                    q_parts.append((g_idx, q_g))
                    box_sheets.append(
                        _LocalSheetMeta(
                            col_start=col_cur,
                            col_end=col_cur + r_g,
                            m_poly=m_g,
                            mean_nrm=mean_n,
                            w_sum=w_g,
                            elem_ids=ent_g,
                            boundary_elem_ids=(
                                bnd_g
                                if bnd_g is not None
                                else _compute_boundary_entities(
                                    ent_g,
                                    entity_neighbors,
                                    straddling_entities,
                                )
                            ),
                            comp_id=cid_g,
                            node_idx=(
                                (s0 + g_idx).astype(np.int64)
                                if need_pc_nodes
                                else None
                            ),
                            spacing=sp_g,
                            dn_cap=cap_g,
                        )
                    )
                    col_cur += r_g
                q_b_sc = np.zeros((n_loc, col_cur), dtype=np.float64)
                c0_q = 0
                for g_idx, q_g in q_parts:
                    rg = int(q_g.shape[1])
                    q_b_sc[g_idx, c0_q : c0_q + rg] = q_g
                    c0_q += rg
                cur_sheets.append(box_sheets)
                k_b = len(box_sheets)
            else:
                (
                    g_only,
                    ent_only,
                    bnd_only,
                    cid_only,
                    sp_only,
                    cap_only,
                ) = sheet_specs[0]
                q_b_sc = _rank_revealing_orthonormal_basis(
                    wv_b, tol=config.basis_tol
                )
                r_b_sc = int(q_b_sc.shape[1])
                m_b = q_b_sc.T @ wv_b
                w_b = float(np.sum(wb))
                if nb_loc is not None and n_loc > 0:
                    mn = np.sum(nb_loc * wb[:, None], axis=0)
                    mn_norm = float(np.linalg.norm(mn))
                    mean_n = (
                        mn / mn_norm if mn_norm > 1e-14 else nb_loc[0].copy()
                    )
                else:
                    mean_n = np.zeros(dim, dtype=np.float64)
                cur_sheets.append(
                    [
                        _LocalSheetMeta(
                            col_start=0,
                            col_end=r_b_sc,
                            m_poly=m_b,
                            mean_nrm=mean_n,
                            w_sum=w_b,
                            elem_ids=ent_only,
                            boundary_elem_ids=(
                                bnd_only
                                if bnd_only is not None
                                else _compute_boundary_entities(
                                    ent_only,
                                    entity_neighbors,
                                    straddling_entities,
                                )
                            ),
                            comp_id=cid_only,
                            node_idx=(
                                (s0 + g_only).astype(np.int64)
                                if need_pc_nodes
                                else None
                            ),
                            spacing=sp_only,
                            dn_cap=cap_only,
                        )
                    ]
                )
                k_b = 1
            r_b_sc = int(q_b_sc.shape[1])

        q_b = (
            q_b_sc
            if n_comp == 1
            else np.ascontiguousarray(
                np.kron(q_b_sc, eye_comp), dtype=np.float64
            )
        )
        r_b = int(q_b.shape[1])
        leaf_max_k = max(leaf_max_k, k_b)
        leaf_k_counts[k_b] = leaf_k_counts.get(k_b, 0) + 1
        leaf_q_list.append(q_b)
        leaf_q_sc_list.append(q_b_sc)
        leaf_ranks[b] = r_b
        leaf_sc_ranks[b] = r_b_sc

    # Batched skeleton quadrature basis for List-2 far interactions
    # (skip unused DOF-node ID when leaf_hypersingular_curl_builder overrides)
    if leaf_hypersingular_curl_builder is None:
        leaf_pts_batch = [
            pts_p[int(tree.leaf_starts[b]) : int(tree.leaf_ends[b])]
            for b in range(n_leaves)
        ]
        sk_l0_list, ip_l0_list, max_e_l0 = _batched_bounded_skeleton_id(
            leaf_pts_batch,
            s_idx,
            s_deg,
            tol=skel_tol_eff,
            max_entry=2.0,
            max_rank=n_skel_poly,
            use_compiled_c=config.use_compiled_c,
            n_threads=config.n_threads,
        )
        max_skel_interp_entry = max(max_skel_interp_entry, max_e_l0)
        for b in range(n_leaves):
            s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
            xb = leaf_pts_batch[b]
            swb = sqrt_w_p[s0:s1]
            wb = wts_p[s0:s1]
            q_b_sc = leaf_q_sc_list[b]
            r_b_sc = int(q_b_sc.shape[1])
            skel_idx = sk_l0_list[b]
            interp_b = ip_l0_list[b]
            s_b = int(skel_idx.size)
            leaf_skel_counts[b] = s_b
            leaf_skel_coords_list.append(xb[skel_idx])
            leaf_interp_list.append(interp_b)

            q_w_tgt = (
                (q_b_sc.T * swb[None, :])
                if config.use_weight_scaling
                else q_b_sc.T
            )
            mono_b = q_w_tgt @ interp_b  # (r_b_sc, s_b)
            leaf_mono_list.append(mono_b)

            if r_rcip_leaf_blocks is not None:
                r_blk = r_rcip_leaf_blocks[b]
                p_unscaled = inv_sqrt_w_p[s0:s1, None] * q_b_sc
                rp = r_blk @ p_unscaled  # (n_b, r_b_sc)
                mono_src_b = (rp.T * wb[None, :]) @ interp_b
            elif config.use_weight_scaling:
                mono_src_b = mono_b.astype(dt, copy=False)
            else:
                mono_src_b = ((q_b_sc.T * wb[None, :]) @ interp_b).astype(
                    dt, copy=False
                )
            leaf_mono_src_list.append(mono_src_b)

            dip_b = np.zeros((dim, r_b_sc, s_b), dtype=dt)
            if nrms_p is not None:
                nb = nrms_p[s0:s1]
                if r_rcip_leaf_blocks is not None:
                    r_blk = r_rcip_leaf_blocks[b]
                    p_unscaled = inv_sqrt_w_p[s0:s1, None] * q_b_sc
                    rp = r_blk @ p_unscaled  # (n_b, r_b_sc)
                    for a in range(dim):
                        dip_b[a] = (
                            rp.T * (wb * nb[:, a])[None, :]
                        ) @ interp_b
                else:
                    for a in range(dim):
                        q_wa = (
                            q_b_sc.T * (swb * nb[:, a])[None, :]
                            if config.use_weight_scaling
                            else q_b_sc.T * (wb * nb[:, a])[None, :]
                        )
                        dip_b[a] = q_wa @ interp_b
            leaf_dip_list.append(dip_b)

    all_level_sheets.append(cur_sheets)
    n_split_per_level.append(n_leaf_split)
    max_sheets_per_level.append(leaf_max_k)
    sheet_counts_per_level.append(dict(sorted(leaf_k_counts.items())))

    # Pack level-0 padded skeleton & moment arrays
    r_pad_list: list[int] = [max(1, int(np.max(leaf_ranks)))]
    r_sc_pad_list: list[int] = [max(1, int(np.max(leaf_sc_ranks)))]
    s_pad_list: list[int] = [
        max(1, int(np.max(leaf_skel_counts))) if leaf_skel_counts.size > 0 else 1
    ]
    ranks_list: list[np.ndarray] = [leaf_ranks]
    sc_ranks_list: list[np.ndarray] = [leaf_sc_ranks]
    skel_counts_list: list[np.ndarray] = [leaf_skel_counts]

    skel_coords_0 = np.zeros((n_leaves, s_pad_list[0], dim), dtype=np.float64)
    mono_0 = np.zeros(
        (n_leaves, r_sc_pad_list[0], s_pad_list[0]), dtype=np.float64
    )
    mono_src_0 = np.zeros(
        (n_leaves, r_sc_pad_list[0], s_pad_list[0]), dtype=dt
    )
    dip_0 = np.zeros(
        (n_leaves, dim, r_sc_pad_list[0], s_pad_list[0]), dtype=dt
    )
    vec_mono_levels: list[np.ndarray] | None = None
    vec_mono_src_levels: list[np.ndarray] | None = None
    if leaf_hypersingular_curl_builder is None:
        if is_vec and use_energy_ortho:
            vm_0 = np.zeros(
                (n_leaves, n_comp, r_pad_list[0], s_pad_list[0]),
                dtype=np.float64,
            )
            vms_0 = np.zeros(
                (n_leaves, n_comp, r_pad_list[0], s_pad_list[0]),
                dtype=np.float64,
            )
            for b in range(n_leaves):
                rb_sc = int(leaf_sc_ranks[b])
                sb = int(leaf_skel_counts[b])
                for ci in range(n_comp):
                    vm_0[b, ci, ci : n_comp * rb_sc : n_comp, :sb] = (
                        leaf_mono_list[b]
                    )
                    vms_0[b, ci, ci : n_comp * rb_sc : n_comp, :sb] = (
                        leaf_mono_src_list[b]
                    )
            vec_mono_levels = [vm_0]
            vec_mono_src_levels = [vms_0]
        for b in range(n_leaves):
            rb_sc = int(leaf_sc_ranks[b])
            sb = int(leaf_skel_counts[b])
            skel_coords_0[b, :sb, :] = leaf_skel_coords_list[b]
            mono_0[b, :rb_sc, :sb] = leaf_mono_list[b]
            mono_src_0[b, :rb_sc, :sb] = leaf_mono_src_list[b]
            dip_0[b, :, :rb_sc, :sb] = leaf_dip_list[b]

    skel_coords_levels: list[np.ndarray] = [skel_coords_0]
    mono_levels: list[np.ndarray] = [mono_0]
    mono_src_levels: list[np.ndarray] = [mono_src_0]
    dip_levels: list[np.ndarray] = [dip_0]
    transfer_levels: list[np.ndarray | None] = [None]
    skel_j_levels: list[np.ndarray | None] = [None]

    # Optional Maue hypersingular curl moments & rank-1 stabilization vector
    curl_levels: list[np.ndarray] | None = None
    if leaf_hypersingular_curl_builder is not None:
        curl_0, curl_skel_coords_l, max_curl_interp = (
            leaf_hypersingular_curl_builder(
                tree, leaf_q_list, s_idx, s_deg, skel_tol_eff
            )
        )
        curl_levels = [curl_0]
        # Replace leaf skeleton coords with exact quadrature-node skeletons
        # from curl_0 (zero exterior vertex-to-quadrature extrapolation!)
        leaf_skel_coords_list = curl_skel_coords_l
        leaf_skel_counts = np.array(
            [int(sc.shape[0]) for sc in curl_skel_coords_l], dtype=np.int64
        )
        s_pad_0_curl = max(1, int(np.max(leaf_skel_counts)))
        skel_coords_0 = np.zeros(
            (n_leaves, s_pad_0_curl, dim), dtype=np.float64
        )
        for b in range(n_leaves):
            sb = int(leaf_skel_counts[b])
            if sb > 0:
                skel_coords_0[b, :sb, :] = curl_skel_coords_l[b]
        s_pad_list[0] = s_pad_0_curl
        skel_counts_list[0] = leaf_skel_counts
        skel_coords_levels[0] = skel_coords_0
        mono_levels[0] = np.zeros(
            (n_leaves, r_sc_pad_list[0], s_pad_0_curl), dtype=np.float64
        )
        mono_src_levels[0] = np.zeros(
            (n_leaves, r_sc_pad_list[0], s_pad_0_curl), dtype=dt
        )
        dip_levels[0] = np.zeros(
            (n_leaves, dim, r_sc_pad_list[0], s_pad_0_curl), dtype=dt
        )
        max_skel_interp_entry = float(max_curl_interp)

    r1_levels: list[np.ndarray] | None = None
    r1_n_comp = 0
    r1_vecs_p: np.ndarray | None = None
    if rank1_stab_vec is not None and abs(rank1_stab_alpha) > 0.0:
        v_arr = np.asarray(rank1_stab_vec, dtype=np.float64)
        if v_arr.ndim == 1:
            v_arr = v_arr[None, :]
        r1_n_comp = int(v_arr.shape[0])
        r1_vecs_p = v_arr[:, dof_perm]
        r1_0 = np.zeros((n_leaves, r1_n_comp, r_pad_list[0]), dtype=np.float64)
        for b in range(n_leaves):
            ds0, ds1 = int(dof_leaf_starts[b]), int(dof_leaf_ends[b])
            rb = int(leaf_ranks[b])
            if rb > 0:
                vb = (
                    r1_vecs_p[:, ds0:ds1] * dof_sqrt_w_p[None, ds0:ds1]
                    if config.use_weight_scaling
                    else r1_vecs_p[:, ds0:ds1]
                )
                r1_0[b, :, :rb] = vb @ leaf_q_list[b]
        r1_levels = [r1_0]
    st.all_level_sheets = all_level_sheets
    st.child_to_parent_sheet = child_to_parent_sheet
    st.cur_sheets = cur_sheets
    st.curl_levels = curl_levels
    st.dim = dim
    st.dip_levels = dip_levels
    st.do_sheet_split = do_sheet_split
    st.dof_leaf_ends = dof_leaf_ends
    st.dof_leaf_starts = dof_leaf_starts
    st.dof_sqrt_w_p = dof_sqrt_w_p
    st.dt = dt
    st.eff_bot_cap = eff_bot_cap
    st.entity_neighbors = entity_neighbors
    st.entity_normals = entity_normals
    st.eye_comp = eye_comp
    st.has_comp_ids = has_comp_ids
    st.has_mesh_adj = has_mesh_adj
    st.inv_sqrt_w_p = inv_sqrt_w_p
    st.is_vec = is_vec
    st.leaf_q_list = leaf_q_list
    st.max_sheets_per_level = max_sheets_per_level
    st.max_skel_interp_entry = max_skel_interp_entry
    st.mono_levels = mono_levels
    st.mono_src_levels = mono_src_levels
    st.n_comp = n_comp
    st.n_corners = n_corners
    st.n_fine_dofs_tot = n_fine_dofs_tot
    st.n_leaves = n_leaves
    st.n_poly = n_poly
    st.n_skel_poly = n_skel_poly
    st.n_split_per_level = n_split_per_level
    st.nrms = nrms
    st.nrms_p = nrms_p
    st.pts = pts
    st.pts_p = pts_p
    st.r1_levels = r1_levels
    st.r1_n_comp = r1_n_comp
    st.r1_vecs_p = r1_vecs_p
    st.r_pad_list = r_pad_list
    st.r_sc_pad_list = r_sc_pad_list
    st.ranks_list = ranks_list
    st.s_deg = s_deg
    st.s_idx = s_idx
    st.s_pad_list = s_pad_list
    st.sc_ranks_list = sc_ranks_list
    st.sheet_counts_per_level = sheet_counts_per_level
    st.sheet_mode = sheet_mode
    st.sheet_mode_used = sheet_mode_used
    st.shifts = shifts
    st.skel_coords_levels = skel_coords_levels
    st.skel_counts_list = skel_counts_list
    st.skel_j_levels = skel_j_levels
    st.skel_tol_eff = skel_tol_eff
    st.sqrt_w_p = sqrt_w_p
    st.straddling_entities = straddling_entities
    st.sym_enforce = sym_enforce
    st.t_all0 = t_all0
    st.t_basis0 = t_basis0
    st.transfer_levels = transfer_levels
    st.use_energy_ortho = use_energy_ortho
    st.use_hat = use_hat
    st.vec_mono_levels = vec_mono_levels
    st.vec_mono_src_levels = vec_mono_src_levels
    st.wts = wts
    st.wts_p = wts_p
