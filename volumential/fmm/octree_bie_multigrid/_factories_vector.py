# SPDX-License-Identifier: MIT
"""3D vector PDE operator factory builder for OctreeBIEMultigrid."""

from __future__ import annotations

import time
from collections.abc import (
    Callable,
    Sequence,
)
from typing import Any

import numpy as np
from scipy import sparse as sps

from volumential.fmm._omg_bie_kernels import (
    load_omg_bie_aot_helpers as _get_mg_compiled_lib,
)
from volumential.fmm.octree_bie_multigrid.kernels import (
    eval_multigrid_vec_dl_kernel,
    eval_multigrid_vec_sl_kernel,
)
from volumential.fmm.octree_bie_multigrid.tree import build_occupied_box_tree
from volumential.fmm.octree_bie_multigrid.types import (
    _VECTOR_MG_FAMILIES,
    MultigridKernelSpec,
    OctreeMultigridConfig,
    _mg_arr_f64,
    _mg_arr_i32,
    _mg_arr_i64,
    _slender_bottom_box_guard,
)
from volumential.kernels.special_functions import (
    total_degree_multi_indices as _total_degree_multi_indices,
)
from volumential.tree.occupied import OccupiedBoxTree


def build_from_vector_element_operator(
    cls: Any,
    *,
    nodes: np.ndarray,
    normals: np.ndarray,
    weights: np.ndarray,
    spec: MultigridKernelSpec,
    alpha: float,
    beta: float,
    gamma: float,
    element_offsets: np.ndarray,
    self_blocks: Sequence[np.ndarray],
    near_blocks: dict[tuple[int, int], np.ndarray],
    config: OctreeMultigridConfig | None = None,
    fine_matvec: Callable[[np.ndarray], np.ndarray] | None = None,
    delta_near_bsr: sps.bsr_matrix | None = None,
    element_neighbors: Sequence[Sequence[int]] | None = None,
    surface_component_ids: np.ndarray | None = None,
    rank1_normal_alpha: float = 0.0,
    rank1_normal_vecs: np.ndarray | None = None,
) -> Any:
    """Build :class:`OctreeBIEMultigrid` for a 3D coupled vector PDE system.

    Supports 3D Stokes (Stokeslet SLP and Stresslet DLP with optional
    rank-1 normal stabilization/completion) and 3D Navier linear elasticity
    (Kelvinlet SLP and Traction DLP) using block-``3x3`` coupled DOFs per
    node and component-replicated orthonormal bases :math:`I_3 \\otimes Q_B`
    (or coupled :math:`S_{BB}`-Cholesky energy-orthonormal bases when
    ``energy_orthonormal=True``).
    """
    if not spec.is_vector:
        raise ValueError(
            "from_vector_element_operator requires spec.family in "
            f"{sorted(_VECTOR_MG_FAMILIES)}, got {spec.family!r}"
        )
    cfg = OctreeMultigridConfig() if config is None else config
    pts = np.ascontiguousarray(nodes, dtype=np.float64)
    nrms = np.ascontiguousarray(normals, dtype=np.float64)
    wts = np.ascontiguousarray(weights, dtype=np.float64)
    n_nodes = int(pts.shape[0])
    elem_off = np.asarray(element_offsets, dtype=np.int64)
    n_elems = int(elem_off.size - 1)
    node_elem = np.empty(n_nodes, dtype=np.int64)
    node_loc = np.empty(n_nodes, dtype=np.int64)
    for e in range(n_elems):
        e0, e1 = int(elem_off[e]), int(elem_off[e + 1])
        node_elem[e0:e1] = e
        node_loc[e0:e1] = np.arange(e1 - e0, dtype=np.int64)

    m_poly = len(_total_degree_multi_indices(3, cfg.poly_degree))
    est_r_vec = 3 * max(
        3, min(m_poly, (cfg.poly_degree + 1) * (cfg.poly_degree + 2) // 2)
    )
    max_bot_boxes, eff_bot_dofs = _slender_bottom_box_guard(
        pts, cfg, max(4, (cfg.max_bottom_dofs * 3) // est_r_vec)
    )
    eff_bot_dofs = max(eff_bot_dofs, 3 * cfg.max_bottom_dofs)

    t_tr0 = time.perf_counter()
    tree = build_occupied_box_tree(
        pts,
        spec,
        max_leaf_nodes=cfg.max_leaf_nodes,
        max_bottom_boxes=max_bot_boxes,
        max_tree_depth=cfg.max_tree_depth,
        leaf_depth=cfg.leaf_depth,
        min_coarse_levels=cfg.min_coarse_levels,
    )
    t_tree_ms = (time.perf_counter() - t_tr0) * 1e3

    need_fine_l1 = cfg.smoother in (
        "overlapping_schwarz",
        "list1_strong_coupling",
        "sym_gauss_seidel",
    )
    vec_fam_code = 0 if spec.family == "stokes" else 1
    mu_val = (
        float(spec.viscosity)
        if spec.family == "stokes"
        else float(spec.shear_modulus)
    )
    nu_val = float(spec.poisson_ratio)
    r1_alpha = float(rank1_normal_alpha)
    # Normal rank-1 vector: n_i * w_i in unscaled or n_i * sqrt(w_i) in scaled
    # Pass unscaled n_i * w_i (or per-component normal vectors) so
    # _assemble_from_leaf_near_blocks handles List-2 rank-1 identically.
    if rank1_normal_vecs is not None and abs(r1_alpha) > 0.0:
        r1_vecs_use: np.ndarray | None = np.asarray(
            rank1_normal_vecs, dtype=np.float64
        )
        if r1_vecs_use.ndim == 1:
            r1_vecs_use = r1_vecs_use[None, :]
    elif abs(r1_alpha) > 0.0:
        r1_vecs_use = (nrms * wts[:, None]).reshape(1, 3 * n_nodes)
    else:
        r1_vecs_use = None
    use_c_r1 = (
        r1_vecs_use is not None
        and r1_vecs_use.shape[0] == 1
        and rank1_normal_vecs is None
    )
    r1_unweighted: np.ndarray | None = None
    if r1_vecs_use is not None and abs(r1_alpha) > 0.0:
        w_rep_all = np.repeat(np.maximum(wts, 1e-30), 3)
        r1_unweighted = r1_vecs_use / w_rep_all[None, :]

    vec_pair_state: dict[str, Any] = {}

    def _eval_vec_leaf_pair(bt: int, bs: int) -> np.ndarray:
        s0_t, s1_t = int(tree.leaf_starts[bt]), int(tree.leaf_ends[bt])
        s0_s, s1_s = int(tree.leaf_starts[bs]), int(tree.leaf_ends[bs])
        orig_t = tree.perm[s0_t:s1_t]
        orig_s = tree.perm[s0_s:s1_s]
        nt_b, ns_b = int(orig_t.size), int(orig_s.size)
        sub_t = np.zeros((nt_b, ns_b, 3, 3), dtype=np.float64)
        if abs(beta) > 0.0:
            sub_t += float(beta) * (
                eval_multigrid_vec_dl_kernel(
                    pts[orig_t], pts[orig_s], nrms[orig_s], spec
                )
                * wts[None, orig_s, None, None]
            )
        if abs(gamma) > 0.0:
            sub_t += float(gamma) * (
                eval_multigrid_vec_sl_kernel(
                    pts[orig_t], pts[orig_s], spec
                )
                * wts[None, orig_s, None, None]
            )
        mat = sub_t.transpose(0, 2, 1, 3).reshape(3 * nt_b, 3 * ns_b)
        d_csr_v = vec_pair_state.get("delta_perm_csr")
        if d_csr_v is not None:
            mat += d_csr_v[3 * s0_t : 3 * s1_t, 3 * s0_s : 3 * s1_s].toarray()
        r1_p_v = vec_pair_state.get("r1_p")
        if r1_p_v is not None and abs(r1_alpha) > 0.0:
            wt_rep = np.repeat(wts[orig_t], 3)
            vt = r1_p_v[:, 3 * s0_t : 3 * s1_t] / np.maximum(
                wt_rep[None, :], 1e-30
            )
            vs = r1_p_v[:, 3 * s0_s : 3 * s1_s]
            mat += r1_alpha * (vt.T @ vs)
        if bt == bs:
            np.fill_diagonal(mat, mat.diagonal() + float(alpha))
        if cfg.use_weight_scaling:
            sw_loc = vec_pair_state["sw_p"]
            isw_loc = vec_pair_state["isw_p"]
            sw_t_v = np.repeat(sw_loc[s0_t:s1_t], 3)
            isw_s_v = np.repeat(isw_loc[s0_s:s1_s], 3)
            mat = sw_t_v[:, None] * mat * isw_s_v[None, :]
        return mat

    def _build_leaf_near(
        tr: OccupiedBoxTree,
        q_list: list[np.ndarray],
        sw_p: np.ndarray,
        isw_p: np.ndarray,
        r_pad: int,
        dt_use: np.dtype[Any],
    ) -> tuple[
        np.ndarray,
        list[np.ndarray],
        dict[tuple[int, int], np.ndarray] | None,
        bool,
    ]:
        lev0 = tr.levels[0]
        n_leaves = lev0.n_boxes
        c_rng = np.arange(3, dtype=np.int64)
        dof_perm = np.ascontiguousarray(
            (3 * tr.perm[:, None] + c_rng[None, :]).ravel(),
            dtype=np.int64,
        )

        delta_perm_csr: sps.csr_matrix | None = None
        if delta_near_bsr is not None:
            d_csr = delta_near_bsr.tocsr()
            d_perm = d_csr[dof_perm][:, dof_perm].tocsr()
            d_perm.sort_indices()
            delta_perm_csr = d_perm

        vec_pair_state["delta_perm_csr"] = delta_perm_csr
        vec_pair_state["sw_p"] = sw_p
        vec_pair_state["isw_p"] = isw_p
        vec_pair_state["r1_p"] = (
            None if r1_vecs_use is None else r1_vecs_use[:, dof_perm]
        )
        vec_pair_state["pair_norms"] = None

        lib_c = (
            _get_mg_compiled_lib()
            if (cfg.use_compiled_c and delta_perm_csr is not None)
            else None
        )
        if lib_c is not None:
            pts_p_c = np.ascontiguousarray(pts[tr.perm], dtype=np.float64)
            nrms_p_c = np.ascontiguousarray(nrms[tr.perm], dtype=np.float64)
            wts_p_c = np.ascontiguousarray(wts[tr.perm], dtype=np.float64)
            sw_c = np.ascontiguousarray(sw_p, dtype=np.float64)
            isw_c = np.ascontiguousarray(isw_p, dtype=np.float64)

            # Extract scalar Q_sc (n_loc, r_sc) from Q_vec = Q_sc kron I_3
            q_offsets = np.zeros(n_leaves, dtype=np.int64)
            l_ranks = np.zeros(n_leaves, dtype=np.int64)
            q_parts: list[np.ndarray] = []
            q_pos = 0
            for b in range(n_leaves):
                qb_vec = q_list[b]
                qb_sc = np.ascontiguousarray(
                    qb_vec[0::3, 0::3], dtype=np.float64
                )
                q_offsets[b] = q_pos
                l_ranks[b] = int(qb_vec.shape[1])
                q_parts.append(qb_sc.ravel())
                q_pos += int(qb_sc.size)
            q_flat = (
                np.concatenate(q_parts)
                if q_parts
                else np.zeros(1, dtype=np.float64)
            )

            leaf_ns3 = 3 * (tr.leaf_ends - tr.leaf_starts)
            diag_offsets = np.zeros(n_leaves, dtype=np.int64)
            if n_leaves > 1:
                np.cumsum(
                    leaf_ns3[:-1] * leaf_ns3[:-1], out=diag_offsets[1:]
                )
            diag_total = int(np.sum(leaf_ns3 * leaf_ns3))
            diag_flat = np.zeros(max(1, diag_total), dtype=np.float64)

            fine_l1_offsets: np.ndarray | None = None
            fine_l1_flat: np.ndarray | None = None
            stream_fine_l1 = False
            pair_sizes = (
                leaf_ns3[lev0.list1_tgt] * leaf_ns3[lev0.list1_src]
            ).astype(np.int64)
            if need_fine_l1:
                tot_fine_bytes = int(np.sum(pair_sizes)) * 8
                if (
                    cfg.smoother == "list1_strong_coupling"
                    and tot_fine_bytes > 16 * 1024 * 1024
                ):
                    # Stream List-1 norms in <= 16 MiB chunks without
                    # materializing the full dense fine List-1 array
                    stream_fine_l1 = True
                else:
                    fine_l1_offsets = np.zeros(
                        lev0.n_list1_pairs, dtype=np.int64
                    )
                    if lev0.n_list1_pairs > 1:
                        np.cumsum(pair_sizes[:-1], out=fine_l1_offsets[1:])
                    fine_l1_flat = np.zeros(
                        max(1, int(np.sum(pair_sizes))), dtype=np.float64
                    )

            assert delta_perm_csr is not None
            d_indptr = np.ascontiguousarray(
                delta_perm_csr.indptr, dtype=np.int32
            )
            d_indices = np.ascontiguousarray(
                delta_perm_csr.indices, dtype=np.int32
            )
            d_data = np.ascontiguousarray(
                delta_perm_csr.data, dtype=np.float64
            )

            l1_out = np.zeros(
                (lev0.n_list1_pairs, r_pad, r_pad), dtype=np.float64
            )
            l1_t_c = np.ascontiguousarray(lev0.list1_tgt, dtype=np.int64)
            l1_s_c = np.ascontiguousarray(lev0.list1_src, dtype=np.int64)
            rc = lib_c.mg_project_vec_leaf_list1_f64(
                int(vec_fam_code),
                float(mu_val),
                float(nu_val),
                float(alpha),
                float(beta),
                float(gamma),
                float(r1_alpha if use_c_r1 else 0.0),
                1 if cfg.use_weight_scaling else 0,
                int(lev0.n_list1_pairs),
                int(r_pad),
                _mg_arr_i64(l1_t_c),
                _mg_arr_i64(l1_s_c),
                _mg_arr_i64(tr.leaf_starts),
                _mg_arr_i64(tr.leaf_ends),
                _mg_arr_f64(pts_p_c),
                _mg_arr_f64(nrms_p_c),
                _mg_arr_f64(wts_p_c),
                _mg_arr_f64(sw_c),
                _mg_arr_f64(isw_c),
                _mg_arr_f64(q_flat),
                _mg_arr_i64(q_offsets),
                _mg_arr_i64(l_ranks),
                1,
                _mg_arr_i32(d_indptr),
                _mg_arr_i32(d_indices),
                _mg_arr_f64(d_data),
                1,
                _mg_arr_i64(diag_offsets),
                _mg_arr_f64(diag_flat),
                1 if (need_fine_l1 and not stream_fine_l1) else 0,
                _mg_arr_i64(fine_l1_offsets),
                _mg_arr_f64(fine_l1_flat),
                _mg_arr_f64(l1_out),
                int(cfg.n_threads),
            )
            if rc == 0:
                d0_list_c: list[np.ndarray] = []
                for b in range(n_leaves):
                    nb3 = int(leaf_ns3[b])
                    o0 = int(diag_offsets[b])
                    d0_list_c.append(
                        diag_flat[o0 : o0 + nb3 * nb3]
                        .reshape(nb3, nb3)
                        .copy()
                    )
                if stream_fine_l1:
                    # Compute fine List-1 pair norms (without global rank-1
                    # completion) in <= 16 MiB chunks so peak RAM stays tiny
                    n_l1_v = lev0.n_list1_pairs
                    p_norms = np.zeros(n_l1_v, dtype=np.float64)
                    norm_mode_i = (
                        0 if cfg.strong_coupling_norm == "frobenius" else 1
                    )
                    chunk_bytes_lim = 16 * 1024 * 1024
                    sw_dof_v = np.repeat(sw_p, 3)
                    isw_dof_v = np.repeat(isw_p, 3)
                    k_s = 0
                    while k_s < n_l1_v:
                        k_e = k_s
                        acc_el = 0
                        while k_e < n_l1_v:
                            sz_k = int(pair_sizes[k_e])
                            if (
                                acc_el > 0
                                and (acc_el + sz_k) * 8 > chunk_bytes_lim
                            ):
                                break
                            acc_el += sz_k
                            k_e += 1
                        n_ch = k_e - k_s
                        ch_t = np.ascontiguousarray(
                            lev0.list1_tgt[k_s:k_e], dtype=np.int64
                        )
                        ch_s = np.ascontiguousarray(
                            lev0.list1_src[k_s:k_e], dtype=np.int64
                        )
                        ch_sz = pair_sizes[k_s:k_e]
                        ch_offs = np.zeros(n_ch, dtype=np.int64)
                        if n_ch > 1:
                            np.cumsum(ch_sz[:-1], out=ch_offs[1:])
                        ch_flat = np.empty(
                            max(1, int(np.sum(ch_sz))), dtype=np.float64
                        )
                        lib_c.mg_eval_vec_leaf_pairs_f64(
                            int(vec_fam_code),
                            float(mu_val),
                            float(nu_val),
                            float(beta),
                            float(gamma),
                            1 if cfg.use_weight_scaling else 0,
                            0,
                            0.0,
                            int(n_ch),
                            _mg_arr_i64(ch_t),
                            _mg_arr_i64(ch_s),
                            _mg_arr_i64(tr.leaf_starts),
                            _mg_arr_i64(tr.leaf_ends),
                            _mg_arr_f64(pts_p_c),
                            _mg_arr_f64(nrms_p_c),
                            _mg_arr_f64(wts_p_c),
                            _mg_arr_f64(sw_c),
                            _mg_arr_f64(isw_c),
                            _mg_arr_f64(None),
                            int(3 * n_nodes),
                            _mg_arr_i64(ch_offs),
                            _mg_arr_f64(ch_flat),
                            int(cfg.n_threads),
                        )
                        for ci_k in range(n_ch):
                            bt_k = int(ch_t[ci_k])
                            bs_k = int(ch_s[ci_k])
                            nt3_k = int(leaf_ns3[bt_k])
                            ns3_k = int(leaf_ns3[bs_k])
                            o0_k = int(ch_offs[ci_k])
                            blk_v = ch_flat[
                                o0_k : o0_k + nt3_k * ns3_k
                            ].reshape(nt3_k, ns3_k)
                            ds0_t = int(3 * tr.leaf_starts[bt_k])
                            ds1_t = int(3 * tr.leaf_ends[bt_k])
                            ds0_s = int(3 * tr.leaf_starts[bs_k])
                            ds1_s = int(3 * tr.leaf_ends[bs_k])
                            d_sub = delta_perm_csr[ds0_t:ds1_t, ds0_s:ds1_s]
                            if d_sub.nnz > 0:
                                d_arr = d_sub.toarray()
                                if cfg.use_weight_scaling:
                                    d_arr = (
                                        sw_dof_v[ds0_t:ds1_t, None]
                                        * d_arr
                                        * isw_dof_v[None, ds0_s:ds1_s]
                                    )
                                blk_v += d_arr
                            if bt_k == bs_k and abs(alpha) > 0.0:
                                np.fill_diagonal(
                                    blk_v, blk_v.diagonal() + float(alpha)
                                )
                        ch_nr = np.ascontiguousarray(
                            leaf_ns3[ch_t], dtype=np.int64
                        )
                        ch_nc = np.ascontiguousarray(
                            leaf_ns3[ch_s], dtype=np.int64
                        )
                        ch_nrms = np.zeros(n_ch, dtype=np.float64)
                        lib_c.mg_compute_block_norms_f64(
                            int(n_ch),
                            _mg_arr_i64(ch_nr),
                            _mg_arr_i64(ch_nc),
                            _mg_arr_i64(ch_offs),
                            _mg_arr_f64(ch_flat),
                            int(norm_mode_i),
                            _mg_arr_f64(ch_nrms),
                            int(cfg.n_threads),
                        )
                        p_norms[k_s:k_e] = ch_nrms
                        k_s = k_e
                    vec_pair_state["pair_norms"] = p_norms
                fine_l1_c: dict[tuple[int, int], np.ndarray] | None = None
                if (
                    need_fine_l1
                    and fine_l1_offsets is not None
                    and fine_l1_flat is not None
                ):
                    fine_l1_c = {}
                    for k_p in range(lev0.n_list1_pairs):
                        bt = int(lev0.list1_tgt[k_p])
                        bs = int(lev0.list1_src[k_p])
                        nt3 = int(leaf_ns3[bt])
                        ns3 = int(leaf_ns3[bs])
                        o0 = int(fine_l1_offsets[k_p])
                        fine_l1_c[(bt, bs)] = fine_l1_flat[
                            o0 : o0 + nt3 * ns3
                        ].reshape(nt3, ns3)
                # Add multi-component rank-1 normal completion when not inline
                if (
                    r1_unweighted is not None
                    and not use_c_r1
                    and abs(r1_alpha) > 0.0
                ):
                    sw_dof_p = np.repeat(sw_p, 3)
                    w_dof_p = np.repeat(wts[tr.perm], 3)
                    r1_u_p = r1_unweighted[:, dof_perm]
                    r1_t_l: list[np.ndarray] = []
                    r1_s_l: list[np.ndarray] = []
                    r1_qt_l: list[np.ndarray] = []
                    r1_qs_l: list[np.ndarray] = []
                    for b in range(n_leaves):
                        ds0 = int(3 * tr.leaf_starts[b])
                        ds1 = int(3 * tr.leaf_ends[b])
                        if cfg.use_weight_scaling:
                            vt_b = r1_u_p[:, ds0:ds1] * sw_dof_p[None, ds0:ds1]
                            vs_b = vt_b
                        else:
                            vt_b = r1_u_p[:, ds0:ds1]
                            vs_b = r1_u_p[:, ds0:ds1] * w_dof_p[None, ds0:ds1]
                        r1_t_l.append(vt_b)
                        r1_s_l.append(vs_b)
                        r1_qt_l.append(vt_b @ q_list[b])
                        r1_qs_l.append(vs_b @ q_list[b])
                        d0_list_c[b] = d0_list_c[b] + r1_alpha * (
                            vt_b.T @ vs_b
                        )
                    for k_p in range(lev0.n_list1_pairs):
                        bt = int(lev0.list1_tgt[k_p])
                        bs = int(lev0.list1_src[k_p])
                        rt_b = int(q_list[bt].shape[1])
                        rs_b = int(q_list[bs].shape[1])
                        l1_out[k_p, :rt_b, :rs_b] += r1_alpha * (
                            r1_qt_l[bt].T @ r1_qs_l[bs]
                        )
                        if fine_l1_c is not None:
                            fine_l1_c[(bt, bs)] = fine_l1_c[
                                (bt, bs)
                            ] + r1_alpha * (r1_t_l[bt].T @ r1_s_l[bs])
                return l1_out, d0_list_c, fine_l1_c, True

        # Pure-NumPy fallback path
        l1_out = np.zeros((lev0.n_list1_pairs, r_pad, r_pad), dtype=dt_use)
        d0_list: list[np.ndarray] = [
            np.zeros((0, 0), dtype=dt_use) for _ in range(n_leaves)
        ]
        fine_l1: dict[tuple[int, int], np.ndarray] | None = (
            {} if need_fine_l1 else None
        )
        r1_p = None if r1_vecs_use is None else r1_vecs_use[:, dof_perm]
        for k_p in range(lev0.n_list1_pairs):
            bt = int(lev0.list1_tgt[k_p])
            bs = int(lev0.list1_src[k_p])
            s0_t, s1_t = int(tr.leaf_starts[bt]), int(tr.leaf_ends[bt])
            s0_s, s1_s = int(tr.leaf_starts[bs]), int(tr.leaf_ends[bs])
            orig_t = tr.perm[s0_t:s1_t]
            orig_s = tr.perm[s0_s:s1_s]
            nt_b, ns_b = int(orig_t.size), int(orig_s.size)

            sub_t = np.zeros((nt_b, ns_b, 3, 3), dtype=np.float64)
            if abs(beta) > 0.0:
                sub_t += float(beta) * (
                    eval_multigrid_vec_dl_kernel(
                        pts[orig_t], pts[orig_s], nrms[orig_s], spec
                    )
                    * wts[None, orig_s, None, None]
                )
            if abs(gamma) > 0.0:
                sub_t += float(gamma) * (
                    eval_multigrid_vec_sl_kernel(
                        pts[orig_t], pts[orig_s], spec
                    )
                    * wts[None, orig_s, None, None]
                )
            mat = sub_t.transpose(0, 2, 1, 3).reshape(3 * nt_b, 3 * ns_b)
            if delta_perm_csr is not None:
                mat += delta_perm_csr[
                    3 * s0_t : 3 * s1_t, 3 * s0_s : 3 * s1_s
                ].toarray()
            if r1_p is not None and abs(r1_alpha) > 0.0:
                # r1_p stores n_i*w_i; divide target by w_t for n_t*(n_s w_s)^T
                wt_rep = np.repeat(wts[orig_t], 3)
                vt = r1_p[:, 3 * s0_t : 3 * s1_t] / np.maximum(
                    wt_rep[None, :], 1e-30
                )
                vs = r1_p[:, 3 * s0_s : 3 * s1_s]
                mat += r1_alpha * (vt.T @ vs)
            if bt == bs:
                np.fill_diagonal(mat, mat.diagonal() + float(alpha))
            if cfg.use_weight_scaling:
                sw_t_v = np.repeat(sw_p[s0_t:s1_t], 3)
                isw_s_v = np.repeat(isw_p[s0_s:s1_s], 3)
                mat_s = sw_t_v[:, None] * mat * isw_s_v[None, :]
            else:
                mat_s = mat
            if bt == bs:
                d0_list[bt] = mat_s
            if fine_l1 is not None:
                fine_l1[(bt, bs)] = mat_s
            qt = q_list[bt]
            qs = q_list[bs]
            l1_out[k_p, : qt.shape[1], : qs.shape[1]] = qt.T @ mat_s @ qs
        return l1_out, d0_list, fine_l1, False

    # r1_unweighted was already computed above
    return cls._assemble_from_leaf_near_blocks(
        nodes=pts,
        normals=nrms,
        weights=wts,
        spec=spec,
        alpha=float(alpha),
        beta=float(beta),
        gamma=float(gamma),
        config=cfg,
        tree=tree,
        t_tree_ms=t_tree_ms,
        leaf_near_builder=_build_leaf_near,
        is_complex=False,
        fine_matvec=fine_matvec,
        rank1_stab_vec=r1_unweighted,
        rank1_stab_alpha=r1_alpha,
        leaf_far_pair_eval=_eval_vec_leaf_pair,
        leaf_pair_norms_getter=lambda: vec_pair_state.get("pair_norms"),
        eff_max_bottom_dofs=eff_bot_dofs,
        node_elem=node_elem if element_neighbors is not None else None,
        element_neighbors=element_neighbors,
        surface_component_ids=surface_component_ids,
    )
