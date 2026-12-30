# SPDX-License-Identifier: MIT
"""Multigrid assembly driver for TriangularHypersingularBIEOperator."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy import sparse as sps

from volumential.fmm._omg_bie_kernels import (
    load_omg_bie_aot_helpers as _get_mg_compiled_lib,
)
from volumential.fmm.octree_bie_multigrid.kernels import (
    _build_reverse_pair_map,
    eval_multigrid_sl_kernel,
)
from volumential.fmm.octree_bie_multigrid.multigrid import OctreeBIEMultigrid
from volumential.fmm.octree_bie_multigrid.tree import (
    _batched_bounded_skeleton_id,
    build_occupied_box_tree,
)
from volumential.fmm.octree_bie_multigrid.types import (
    OctreeMultigridConfig,
    _mg_arr_f64,
    _mg_arr_i32,
    _mg_arr_i64,
)
from volumential.kernels.special_functions import (
    total_degree_multi_indices as _total_degree_multi_indices,
)
from volumential.tree.occupied import OccupiedBoxTree


def build_hypersingular_multigrid(
    self: Any, config: OctreeMultigridConfig | None = None
) -> OctreeBIEMultigrid:
    """Build an :class:`OctreeBIEMultigrid` preconditioner for :math:`N`."""
    base_cfg = OctreeMultigridConfig() if config is None else config
    # Galerkin N is Euclidean SPD in nodal basis (use_weight_scaling=False)
    cfg = OctreeMultigridConfig(
        **{
            **base_cfg.__dict__,
            "use_weight_scaling": False,
            "symmetrize_operator": True,
        }
    )
    m_poly = len(_total_degree_multi_indices(3, cfg.poly_degree))
    est_r = (
        8
        if cfg.basis == "trilinear_hat"
        else max(
            3, min(m_poly, (cfg.poly_degree + 1) * (cfg.poly_degree + 2) // 2)
        )
    )
    max_bot_boxes = max(4, cfg.max_bottom_dofs // est_r)
    t_tr0 = time.perf_counter()
    tree = build_occupied_box_tree(
        self.dof_nodes,
        self.spec,
        max_leaf_nodes=cfg.max_leaf_nodes,
        max_bottom_boxes=max_bot_boxes,
        max_tree_depth=cfg.max_tree_depth,
        leaf_depth=cfg.leaf_depth,
        min_coarse_levels=cfg.min_coarse_levels,
    )
    t_tree_ms = (time.perf_counter() - t_tr0) * 1e3

    c_csc = self._curl_csc
    q_nodes = self.quad_nodes
    delta_csr = self.delta_near_csr
    s_vecs = self.stab_vecs
    stab_a = self.stab_alpha
    need_fine_l1 = (cfg.basis != "trilinear_hat") and cfg.smoother in (
        "overlapping_schwarz",
        "list1_strong_coupling",
        "sym_gauss_seidel",
    )

    # Cache per-leaf incident quadrature indices & curl submatrices.
    # Fast path: C99+OpenMP compact CSR extraction (zero dense n_aq x nb!)
    lev0_t = tree.levels[0]
    n_lf_t = int(lev0_t.n_boxes)
    c0_ip = np.ascontiguousarray(c_csc[0].indptr, dtype=np.int32)
    c0_ix = np.ascontiguousarray(c_csc[0].indices, dtype=np.int32)
    c0_dt = np.ascontiguousarray(c_csc[0].data, dtype=np.float64)
    c1_ip = np.ascontiguousarray(c_csc[1].indptr, dtype=np.int32)
    c1_ix = np.ascontiguousarray(c_csc[1].indices, dtype=np.int32)
    c1_dt = np.ascontiguousarray(c_csc[1].data, dtype=np.float64)
    c2_ip = np.ascontiguousarray(c_csc[2].indptr, dtype=np.int32)
    c2_ix = np.ascontiguousarray(c_csc[2].indices, dtype=np.int32)
    c2_dt = np.ascontiguousarray(c_csc[2].data, dtype=np.float64)
    lib_c_hyp = (
        _get_mg_compiled_lib()
        if (cfg.use_compiled_c and not need_fine_l1 and n_lf_t > 0)
        else None
    )
    leaf_q_idx: list[np.ndarray] = []
    leaf_c_sub: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    c_csr_pack: (
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ]
        | None
    ) = None
    if lib_c_hyp is not None:
        same_pat = int(
            np.array_equal(c0_ip, c1_ip)
            and np.array_equal(c0_ip, c2_ip)
            and np.array_equal(c0_ix, c1_ix)
            and np.array_equal(c0_ix, c2_ix)
        )
        aq_counts = np.zeros(n_lf_t, dtype=np.int64)
        nnz_counts = np.zeros(n_lf_t, dtype=np.int64)
        dummy_i64 = np.zeros(1, dtype=np.int64)
        dummy_i32 = np.zeros(1, dtype=np.int32)
        dummy_f64 = np.zeros(1, dtype=np.float64)
        lib_c_hyp.mg_extract_leaf_curl_csr_f64(
            0,
            same_pat,
            n_lf_t,
            _mg_arr_i64(tree.leaf_starts),
            _mg_arr_i64(tree.leaf_ends),
            _mg_arr_i64(tree.perm),
            _mg_arr_i32(c0_ip),
            _mg_arr_i32(c0_ix),
            _mg_arr_f64(c0_dt),
            _mg_arr_i32(c1_ip),
            _mg_arr_i32(c1_ix),
            _mg_arr_f64(c1_dt),
            _mg_arr_i32(c2_ip),
            _mg_arr_i32(c2_ix),
            _mg_arr_f64(c2_dt),
            _mg_arr_i64(aq_counts),
            _mg_arr_i64(dummy_i64),
            _mg_arr_i64(nnz_counts),
            _mg_arr_i64(dummy_i64),
            _mg_arr_i64(dummy_i64),
            _mg_arr_i64(dummy_i64),
            _mg_arr_i32(dummy_i32),
            _mg_arr_f64(dummy_f64),
            _mg_arr_f64(dummy_f64),
            _mg_arr_f64(dummy_f64),
            int(cfg.n_threads),
        )
        aq_ends_c = np.cumsum(aq_counts, dtype=np.int64)
        aq_starts_c = aq_ends_c - aq_counts
        nnz_ends_c = np.cumsum(nnz_counts, dtype=np.int64)
        nnz_starts_c = nnz_ends_c - nnz_counts
        tot_aq_c = int(aq_ends_c[-1])
        tot_nnz_c = int(nnz_ends_c[-1])
        aq_gidx_c = np.empty(max(1, tot_aq_c), dtype=np.int64)
        c_rcnt_c = np.zeros(max(1, tot_aq_c), dtype=np.int64)
        c_cidx_c = np.empty(max(1, tot_nnz_c), dtype=np.int32)
        c_v0_c = np.empty(max(1, tot_nnz_c), dtype=np.float64)
        c_v1_c = np.empty(max(1, tot_nnz_c), dtype=np.float64)
        c_v2_c = np.empty(max(1, tot_nnz_c), dtype=np.float64)
        if tot_nnz_c > 0:
            lib_c_hyp.mg_extract_leaf_curl_csr_f64(
                1,
                same_pat,
                n_lf_t,
                _mg_arr_i64(tree.leaf_starts),
                _mg_arr_i64(tree.leaf_ends),
                _mg_arr_i64(tree.perm),
                _mg_arr_i32(c0_ip),
                _mg_arr_i32(c0_ix),
                _mg_arr_f64(c0_dt),
                _mg_arr_i32(c1_ip),
                _mg_arr_i32(c1_ix),
                _mg_arr_f64(c1_dt),
                _mg_arr_i32(c2_ip),
                _mg_arr_i32(c2_ix),
                _mg_arr_f64(c2_dt),
                _mg_arr_i64(aq_starts_c),
                _mg_arr_i64(aq_ends_c),
                _mg_arr_i64(nnz_starts_c),
                _mg_arr_i64(nnz_ends_c),
                _mg_arr_i64(aq_gidx_c),
                _mg_arr_i64(c_rcnt_c),
                _mg_arr_i32(c_cidx_c),
                _mg_arr_f64(c_v0_c),
                _mg_arr_f64(c_v1_c),
                _mg_arr_f64(c_v2_c),
                int(cfg.n_threads),
            )
        c_rptr_c = np.zeros(tot_aq_c + 1, dtype=np.int64)
        if tot_aq_c > 0:
            np.cumsum(c_rcnt_c[:tot_aq_c], out=c_rptr_c[1:])
            aq_xyz_c = np.ascontiguousarray(
                q_nodes[aq_gidx_c[:tot_aq_c]], dtype=np.float64
            )
        else:
            aq_xyz_c = np.zeros((1, 3), dtype=np.float64)
        c_csr_pack = (
            aq_starts_c,
            aq_ends_c,
            aq_xyz_c,
            c_rptr_c,
            c_cidx_c,
            c_v0_c,
            c_v1_c,
            c_v2_c,
        )
        leaf_q_idx = [
            aq_gidx_c[int(aq_starts_c[b]) : int(aq_ends_c[b])]
            for b in range(n_lf_t)
        ]
    else:
        for b in range(n_lf_t):
            s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
            nb = s1 - s0
            orig_b = tree.perm[s0:s1]
            rows0_l: list[np.ndarray] = []
            vals0_l: list[np.ndarray] = []
            cnt0 = np.empty(nb, dtype=np.int64)
            rows1_l: list[np.ndarray] = []
            vals1_l: list[np.ndarray] = []
            cnt1 = np.empty(nb, dtype=np.int64)
            rows2_l: list[np.ndarray] = []
            vals2_l: list[np.ndarray] = []
            cnt2 = np.empty(nb, dtype=np.int64)
            for loc_j, g_col in enumerate(orig_b.tolist()):
                p0_0, p1_0 = int(c0_ip[g_col]), int(c0_ip[g_col + 1])
                cnt0[loc_j] = p1_0 - p0_0
                if p1_0 > p0_0:
                    rows0_l.append(c0_ix[p0_0:p1_0])
                    vals0_l.append(c0_dt[p0_0:p1_0])
                p0_1, p1_1 = int(c1_ip[g_col]), int(c1_ip[g_col + 1])
                cnt1[loc_j] = p1_1 - p0_1
                if p1_1 > p0_1:
                    rows1_l.append(c1_ix[p0_1:p1_1])
                    vals1_l.append(c1_dt[p0_1:p1_1])
                p0_2, p1_2 = int(c2_ip[g_col]), int(c2_ip[g_col + 1])
                cnt2[loc_j] = p1_2 - p0_2
                if p1_2 > p0_2:
                    rows2_l.append(c2_ix[p0_2:p1_2])
                    vals2_l.append(c2_dt[p0_2:p1_2])
            r0_cat = (
                np.concatenate(rows0_l)
                if rows0_l
                else np.zeros(0, dtype=np.int64)
            )
            r1_cat = (
                np.concatenate(rows1_l)
                if rows1_l
                else np.zeros(0, dtype=np.int64)
            )
            r2_cat = (
                np.concatenate(rows2_l)
                if rows2_l
                else np.zeros(0, dtype=np.int64)
            )
            active_q = np.unique(np.concatenate([r0_cat, r1_cat, r2_cat]))
            n_aq = int(active_q.size)
            leaf_q_idx.append(active_q)
            m0 = np.zeros((n_aq, nb), dtype=np.float64)
            m1 = np.zeros((n_aq, nb), dtype=np.float64)
            m2 = np.zeros((n_aq, nb), dtype=np.float64)
            loc_rng = np.arange(nb, dtype=np.int64)
            if r0_cat.size > 0:
                m0[
                    np.searchsorted(active_q, r0_cat),
                    np.repeat(loc_rng, cnt0),
                ] = np.concatenate(vals0_l)
            if r1_cat.size > 0:
                m1[
                    np.searchsorted(active_q, r1_cat),
                    np.repeat(loc_rng, cnt1),
                ] = np.concatenate(vals1_l)
            if r2_cat.size > 0:
                m2[
                    np.searchsorted(active_q, r2_cat),
                    np.repeat(loc_rng, cnt2),
                ] = np.concatenate(vals2_l)
            leaf_c_sub.append((m0, m1, m2))

    cproj_cache: dict[
        str,
        tuple[
            tuple[np.ndarray, ...],
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ],
    ] = {}

    def _compute_leaf_cproj_c(
        q_list: list[np.ndarray],
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        assert lib_c_hyp is not None and c_csr_pack is not None
        q_tuple = tuple(q_list)
        cached = cproj_cache.get("cur")
        if (
            cached is not None
            and len(cached[0]) == len(q_tuple)
            and all(a is b for a, b in zip(cached[0], q_tuple, strict=True))
        ):
            return (
                cached[1],
                cached[2],
                cached[3],
                cached[4],
                cached[5],
                cached[6],
                cached[7],
            )
        (
            aq_st,
            aq_en,
            _aq_xyz,
            c_rp,
            c_ci,
            c_v0,
            c_v1,
            c_v2,
        ) = c_csr_pack
        n_b = len(q_list)
        l_ranks = np.array(
            [int(q.shape[1]) for q in q_list], dtype=np.int64
        )
        q_sizes = np.array([int(q.size) for q in q_list], dtype=np.int64)
        q_offs = np.zeros(n_b, dtype=np.int64)
        if n_b > 1:
            np.cumsum(q_sizes[:-1], out=q_offs[1:])
        q_flat = (
            np.concatenate(
                [
                    np.ascontiguousarray(q, dtype=np.float64).ravel()
                    for q in q_list
                ]
            )
            if n_b > 0
            else np.zeros(1, dtype=np.float64)
        )
        aq_lens = aq_en - aq_st
        cp_sizes = aq_lens * l_ranks
        cp_offs = np.zeros(n_b, dtype=np.int64)
        if n_b > 1:
            np.cumsum(cp_sizes[:-1], out=cp_offs[1:])
        tot_cp = max(1, int(np.sum(cp_sizes)))
        cp0_flat = np.empty(tot_cp, dtype=np.float64)
        cp1_flat = np.empty(tot_cp, dtype=np.float64)
        cp2_flat = np.empty(tot_cp, dtype=np.float64)
        lib_c_hyp.mg_leaf_curl_spmm_f64(
            n_b,
            _mg_arr_i64(aq_st),
            _mg_arr_i64(aq_en),
            _mg_arr_i64(c_rp),
            _mg_arr_i32(c_ci),
            _mg_arr_f64(c_v0),
            _mg_arr_f64(c_v1),
            _mg_arr_f64(c_v2),
            _mg_arr_i64(l_ranks),
            _mg_arr_i64(q_offs),
            _mg_arr_f64(q_flat),
            _mg_arr_i64(cp_offs),
            _mg_arr_f64(cp0_flat),
            _mg_arr_f64(cp1_flat),
            _mg_arr_f64(cp2_flat),
            int(cfg.n_threads),
        )
        cproj_cache["cur"] = (
            q_tuple,
            l_ranks,
            q_offs,
            q_flat,
            cp_offs,
            cp0_flat,
            cp1_flat,
            cp2_flat,
        )
        return (
            l_ranks,
            q_offs,
            q_flat,
            cp_offs,
            cp0_flat,
            cp1_flat,
            cp2_flat,
        )

    def _build_leaf_curl_moments(
        tr: OccupiedBoxTree,
        q_list: list[np.ndarray],
        s_idx_in: tuple[tuple[int, ...], ...],
        s_deg_in: int,
        skel_tol_in: float,
    ) -> tuple[np.ndarray, list[np.ndarray], float]:
        lv0 = tr.levels[0]
        n_b = lv0.n_boxes
        r_pad = max(1, max((int(q.shape[1]) for q in q_list), default=1))
        n_skel_max = len(s_idx_in)
        if c_csr_pack is not None:
            aq_st, aq_en, aq_xyz_all = (
                c_csr_pack[0],
                c_csr_pack[1],
                c_csr_pack[2],
            )
            xq_batch = [
                aq_xyz_all[int(aq_st[b]) : int(aq_en[b])]
                if int(aq_en[b]) > int(aq_st[b])
                else np.zeros((0, 3), dtype=np.float64)
                for b in range(n_b)
            ]
        else:
            xq_batch = [
                q_nodes[leaf_q_idx[b]]
                if leaf_q_idx[b].size > 0
                else np.zeros((0, 3), dtype=np.float64)
                for b in range(n_b)
            ]
        sk_q_list, curl_j_l, max_j_entry = _batched_bounded_skeleton_id(
            xq_batch,
            s_idx_in,
            s_deg_in,
            tol=skel_tol_in,
            max_entry=2.0,
            max_rank=n_skel_max,
            use_compiled_c=cfg.use_compiled_c,
            n_threads=cfg.n_threads,
        )
        curl_skel_coords_l = [
            np.ascontiguousarray(xq_batch[b][sk_q_list[b]])
            if sk_q_list[b].size > 0
            else np.zeros((0, 3), dtype=np.float64)
            for b in range(n_b)
        ]
        s_pad = max(
            1,
            max((int(sc.shape[0]) for sc in curl_skel_coords_l), default=1),
        )
        curl_0 = np.zeros((n_b, 3, r_pad, s_pad), dtype=np.float64)
        if c_csr_pack is not None and lib_c_hyp is not None:
            (
                l_ranks,
                _q_offs,
                _q_flat,
                cp_offs,
                cp0_f,
                cp1_f,
                cp2_f,
            ) = _compute_leaf_cproj_c(q_list)
            aq_st, aq_en = c_csr_pack[0], c_csr_pack[1]
            for b in range(n_b):
                j_q = curl_j_l[b]
                sb = int(j_q.shape[1])
                rb = int(l_ranks[b])
                n_aq_b = int(aq_en[b] - aq_st[b])
                if sb == 0 or rb == 0 or n_aq_b == 0:
                    continue
                o0 = int(cp_offs[b])
                o1 = o0 + n_aq_b * rb
                curl_0[b, 0, :rb, :sb] = (
                    cp0_f[o0:o1].reshape(n_aq_b, rb).T @ j_q
                )
                curl_0[b, 1, :rb, :sb] = (
                    cp1_f[o0:o1].reshape(n_aq_b, rb).T @ j_q
                )
                curl_0[b, 2, :rb, :sb] = (
                    cp2_f[o0:o1].reshape(n_aq_b, rb).T @ j_q
                )
        else:
            for b in range(n_b):
                j_q = curl_j_l[b]
                sb = int(j_q.shape[1])
                if sb == 0:
                    continue
                qb = q_list[b]
                rb = int(qb.shape[1])
                c0_s, c1_s, c2_s = leaf_c_sub[b]
                for a, ca_s in enumerate((c0_s, c1_s, c2_s)):
                    curl_0[b, a, :rb, :sb] = (ca_s @ qb).T @ j_q
        return curl_0, curl_skel_coords_l, max_j_entry

    def _build_leaf_near(
        tr: OccupiedBoxTree,
        q_list: list[np.ndarray],
        _sw_p: np.ndarray,
        _isw_p: np.ndarray,
        r_pad: int,
        dt_use: np.dtype[Any],
    ) -> tuple[
        np.ndarray,
        list[np.ndarray],
        dict[tuple[int, int], np.ndarray] | None,
        bool,
    ]:
        lv0 = tr.levels[0]
        n_leaves = lv0.n_boxes
        delta_perm = delta_csr[tr.perm][:, tr.perm].tocsr()
        delta_perm.sort_indices()
        if lib_c_hyp is not None and c_csr_pack is not None and n_leaves > 0:
            # Compiled C99+OpenMP fast path: zero dense leaf_c_sub,
            # cached C_a @ Q_b, 2x pair symmetry, sparse CSR diag
            (
                aq_starts,
                aq_ends,
                aq_xyz,
                c_row_ptr,
                c_col_idx,
                c_v0_f,
                c_v1_f,
                c_v2_f,
            ) = c_csr_pack
            (
                l_ranks,
                q_offs,
                q_flat,
                cp_offs,
                cp0_flat,
                cp1_flat,
                cp2_flat,
            ) = _compute_leaf_cproj_c(q_list)
            r1_nc = int(s_vecs.shape[0]) if stab_a != 0.0 else 0
            sv_proj_offs = np.zeros(n_leaves, dtype=np.int64)
            sv_proj_parts: list[np.ndarray] = []
            svp_pos = 0
            if r1_nc > 0:
                for b in range(n_leaves):
                    sv_proj_offs[b] = svp_pos
                    s0_b, s1_b = (
                        int(tr.leaf_starts[b]),
                        int(tr.leaf_ends[b]),
                    )
                    svp = np.ascontiguousarray(
                        s_vecs[:, tr.perm[s0_b:s1_b]] @ q_list[b],
                        dtype=np.float64,
                    )
                    sv_proj_parts.append(svp.ravel())
                    svp_pos += int(svp.size)
            sv_proj_flat = (
                np.concatenate(sv_proj_parts) if sv_proj_parts else None
            )
            d_indptr = np.ascontiguousarray(delta_perm.indptr, dtype=np.int32)
            d_indices = np.ascontiguousarray(
                delta_perm.indices, dtype=np.int32
            )
            d_data = np.ascontiguousarray(delta_perm.data, dtype=np.float64)
            l1_out = np.zeros(
                (lv0.n_list1_pairs, r_pad, r_pad), dtype=np.float64
            )
            l1_t_c = np.ascontiguousarray(lv0.list1_tgt, dtype=np.int64)
            l1_s_c = np.ascontiguousarray(lv0.list1_src, dtype=np.int64)
            rev_l1 = _build_reverse_pair_map(l1_t_c, l1_s_c)
            lib_c_hyp.mg_project_maue_leaf_list1_f64(
                int(lv0.n_list1_pairs),
                int(r_pad),
                _mg_arr_i64(l1_t_c),
                _mg_arr_i64(l1_s_c),
                1 if rev_l1 is not None else 0,
                _mg_arr_i64(rev_l1),
                _mg_arr_i64(l_ranks),
                _mg_arr_i64(tr.leaf_starts),
                _mg_arr_i64(tr.leaf_ends),
                _mg_arr_i64(aq_starts),
                _mg_arr_i64(aq_ends),
                _mg_arr_f64(aq_xyz),
                _mg_arr_i64(cp_offs),
                _mg_arr_f64(cp0_flat),
                _mg_arr_f64(cp1_flat),
                _mg_arr_f64(cp2_flat),
                1 if delta_perm.nnz > 0 else 0,
                _mg_arr_i32(d_indptr),
                _mg_arr_i32(d_indices),
                _mg_arr_f64(d_data),
                _mg_arr_f64(q_flat),
                _mg_arr_i64(q_offs),
                int(r1_nc),
                float(stab_a),
                _mg_arr_f64(sv_proj_flat),
                _mg_arr_i64(sv_proj_offs),
                _mg_arr_f64(l1_out),
                int(cfg.n_threads),
            )

            # Build diagonal leaf blocks via 2-step sparse+symmetric C99
            # (skip dense when hat + Jacobi/SGS)
            d0_list_c: list[np.ndarray] = []
            if cfg.basis == "trilinear_hat" and cfg.smoother in (
                "damped_jacobi",
                "sym_gauss_seidel",
            ):
                d0_list_c = [
                    np.zeros((0, 0), dtype=np.float64)
                    for _ in range(n_leaves)
                ]
            else:
                leaf_ns = tr.leaf_ends - tr.leaf_starts
                diag_offs = np.zeros(n_leaves, dtype=np.int64)
                if n_leaves > 1:
                    np.cumsum(leaf_ns[:-1] * leaf_ns[:-1], out=diag_offs[1:])
                diag_flat = np.zeros(
                    max(1, int(np.sum(leaf_ns * leaf_ns))), dtype=np.float64
                )
                sv_lf_offs = np.zeros(n_leaves, dtype=np.int64)
                sv_lf_parts: list[np.ndarray] = []
                svl_pos = 0
                if r1_nc > 0:
                    for b in range(n_leaves):
                        sv_lf_offs[b] = svl_pos
                        s0_b, s1_b = (
                            int(tr.leaf_starts[b]),
                            int(tr.leaf_ends[b]),
                        )
                        svb = np.ascontiguousarray(
                            s_vecs[:, tr.perm[s0_b:s1_b]], dtype=np.float64
                        )
                        sv_lf_parts.append(svb.ravel())
                        svl_pos += int(svb.size)
                sv_lf_flat = (
                    np.concatenate(sv_lf_parts) if sv_lf_parts else None
                )
                lib_c_hyp.mg_project_maue_leaf_diag_sparse_f64(
                    int(n_leaves),
                    _mg_arr_i64(tr.leaf_starts),
                    _mg_arr_i64(tr.leaf_ends),
                    _mg_arr_i64(aq_starts),
                    _mg_arr_i64(aq_ends),
                    _mg_arr_f64(aq_xyz),
                    _mg_arr_i64(c_row_ptr),
                    _mg_arr_i32(c_col_idx),
                    _mg_arr_f64(c_v0_f),
                    _mg_arr_f64(c_v1_f),
                    _mg_arr_f64(c_v2_f),
                    1 if delta_perm.nnz > 0 else 0,
                    _mg_arr_i32(d_indptr),
                    _mg_arr_i32(d_indices),
                    _mg_arr_f64(d_data),
                    int(r1_nc),
                    float(stab_a),
                    _mg_arr_f64(sv_lf_flat),
                    _mg_arr_i64(sv_lf_offs),
                    _mg_arr_i64(diag_offs),
                    _mg_arr_f64(diag_flat),
                    int(cfg.n_threads),
                )
                for b in range(n_leaves):
                    nb = int(leaf_ns[b])
                    o0 = int(diag_offs[b])
                    d0_list_c.append(
                        diag_flat[o0 : o0 + nb * nb].reshape(nb, nb).copy()
                    )
            return l1_out, d0_list_c, None, True

        l1_out = np.zeros((lv0.n_list1_pairs, r_pad, r_pad), dtype=dt_use)
        d0_list: list[np.ndarray] = [
            np.zeros((0, 0), dtype=dt_use) for _ in range(n_leaves)
        ]
        fine_l1: dict[tuple[int, int], np.ndarray] | None = (
            {} if need_fine_l1 else None
        )
        for k_p in range(lv0.n_list1_pairs):
            bt = int(lv0.list1_tgt[k_p])
            bs = int(lv0.list1_src[k_p])
            s0_t, s1_t = int(tr.leaf_starts[bt]), int(tr.leaf_ends[bt])
            s0_s, s1_s = int(tr.leaf_starts[bs]), int(tr.leaf_ends[bs])
            orig_t = tr.perm[s0_t:s1_t]
            orig_s = tr.perm[s0_s:s1_s]
            aq_t = leaf_q_idx[bt]
            aq_s = leaf_q_idx[bs]
            mat = delta_perm[s0_t:s1_t, s0_s:s1_s].toarray()
            if aq_t.size > 0 and aq_s.size > 0:
                g_ts = eval_multigrid_sl_kernel(
                    q_nodes[aq_t], q_nodes[aq_s], self.spec
                )
                ct0, ct1, ct2 = leaf_c_sub[bt]
                cs0, cs1, cs2 = leaf_c_sub[bs]
                mat += ct0.T @ g_ts @ cs0
                mat += ct1.T @ g_ts @ cs1
                mat += ct2.T @ g_ts @ cs2
            if stab_a != 0.0:
                mat += stab_a * (s_vecs[:, orig_t].T @ s_vecs[:, orig_s])
            if bt == bs:
                mat = 0.5 * (mat + mat.T)
                d0_list[bt] = mat
            if fine_l1 is not None:
                fine_l1[(bt, bs)] = mat
            qt = q_list[bt]
            qs = q_list[bs]
            l1_out[k_p, : qt.shape[1], : qs.shape[1]] = qt.T @ mat @ qs
        return l1_out, d0_list, fine_l1, False

    def _get_leaf_c_csr_pair(
        b: int,
    ) -> tuple[sps.csr_matrix, sps.csr_matrix, sps.csr_matrix]:
        assert c_csr_pack is not None
        aq_st, aq_en, _xyz, c_rp, c_ci, c_v0, c_v1, c_v2 = c_csr_pack
        q0, q1 = int(aq_st[b]), int(aq_en[b])
        nb = int(tree.leaf_ends[b] - tree.leaf_starts[b])
        p0, p1 = int(c_rp[q0]), int(c_rp[q1])
        ip_loc = (c_rp[q0 : q1 + 1] - p0).astype(np.int32)
        ix_loc = c_ci[p0:p1]
        sh = (q1 - q0, nb)
        return (
            sps.csr_matrix((c_v0[p0:p1], ix_loc, ip_loc), shape=sh),
            sps.csr_matrix((c_v1[p0:p1], ix_loc, ip_loc), shape=sh),
            sps.csr_matrix((c_v2[p0:p1], ix_loc, ip_loc), shape=sh),
        )

    def _eval_leaf_far_pair(bt: int, bs: int) -> np.ndarray:
        s0_t, s1_t = int(tree.leaf_starts[bt]), int(tree.leaf_ends[bt])
        s0_s, s1_s = int(tree.leaf_starts[bs]), int(tree.leaf_ends[bs])
        orig_t = tree.perm[s0_t:s1_t]
        orig_s = tree.perm[s0_s:s1_s]
        mat = np.zeros((s1_t - s0_t, s1_s - s0_s), dtype=np.float64)
        aq_t = leaf_q_idx[bt]
        aq_s = leaf_q_idx[bs]
        if aq_t.size > 0 and aq_s.size > 0:
            g_ts = eval_multigrid_sl_kernel(
                q_nodes[aq_t], q_nodes[aq_s], self.spec
            )
            if leaf_c_sub:
                ct0, ct1, ct2 = leaf_c_sub[bt]
                cs0, cs1, cs2 = leaf_c_sub[bs]
                mat += ct0.T @ g_ts @ cs0
                mat += ct1.T @ g_ts @ cs1
                mat += ct2.T @ g_ts @ cs2
            else:
                ct0_s, ct1_s, ct2_s = _get_leaf_c_csr_pair(bt)
                cs0_s, cs1_s, cs2_s = _get_leaf_c_csr_pair(bs)
                mat += ct0_s.T @ (g_ts @ cs0_s.toarray())
                mat += ct1_s.T @ (g_ts @ cs1_s.toarray())
                mat += ct2_s.T @ (g_ts @ cs2_s.toarray())
        if stab_a != 0.0:
            mat += stab_a * (s_vecs[:, orig_t].T @ s_vecs[:, orig_s])
        return mat

    near_perm_csr = (
        self.near_exact_csr[tree.perm][:, tree.perm].tocsr()
        if (
            cfg.basis == "trilinear_hat"
            and cfg.smoother in ("sym_gauss_seidel", "damped_jacobi")
        )
        else None
    )
    # Vectorized DOF adjacency graph from elem_dofs (zero Python double loop)
    rr_adj = np.repeat(self.elem_dofs, self.n_loc, axis=1).ravel()
    cc_adj = np.tile(self.elem_dofs, (1, self.n_loc)).ravel()
    off_d = rr_adj != cc_adj
    adj_csr = sps.csr_matrix(
        (
            np.ones(int(np.count_nonzero(off_d)), dtype=np.int8),
            (rr_adj[off_d], cc_adj[off_d]),
        ),
        shape=(self.n_dofs, self.n_dofs),
    )
    adj_csr.sum_duplicates()
    adj_csr.sort_indices()
    adj_ip = adj_csr.indptr
    adj_ix = adj_csr.indices
    dof_neighbors = tuple(
        tuple(adj_ix[int(adj_ip[i]) : int(adj_ip[i + 1])].tolist())
        for i in range(self.n_dofs)
    )
    return OctreeBIEMultigrid._assemble_from_leaf_near_blocks(
        nodes=self.dof_nodes,
        normals=self.dof_normals,
        weights=np.maximum(self.mass_vec, 1e-30),
        spec=self.spec,
        alpha=0.0,
        beta=0.0,
        gamma=0.0,
        config=cfg,
        tree=tree,
        t_tree_ms=t_tree_ms,
        leaf_near_builder=_build_leaf_near,
        is_complex=False,
        fine_matvec=self.matvec,
        leaf_hypersingular_curl_builder=_build_leaf_curl_moments,
        rank1_stab_vec=self.stab_vecs,
        rank1_stab_alpha=self.stab_alpha,
        leaf_far_pair_eval=_eval_leaf_far_pair,
        fine_near_csr=near_perm_csr,
        node_neighbors=dof_neighbors,
        surface_component_ids=self.component_labels,
    )
