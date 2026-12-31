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
from volumential.fmm.octree_bie_multigrid._factories_scalar import (
    _pack_leaf_q_flat,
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


def _pack_stab_blocks(
    n_leaves: int,
    s_vecs: np.ndarray,
    tr: OccupiedBoxTree,
    q_list: list[np.ndarray] | None,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Pack per-leaf stabilization vectors (or their modal projections)."""
    offs = np.zeros(n_leaves, dtype=np.int64)
    parts: list[np.ndarray] = []
    pos = 0
    for b in range(n_leaves):
        offs[b] = pos
        sl = tr.perm[int(tr.leaf_starts[b]) : int(tr.leaf_ends[b])]
        arr = s_vecs[:, sl] if q_list is None else (s_vecs[:, sl] @ q_list[b])
        arr_c = np.ascontiguousarray(arr, dtype=np.float64)
        parts.append(arr_c.ravel())
        pos += int(arr_c.size)
    return (np.concatenate(parts) if parts else None), offs


def build_hypersingular_multigrid(
    self: Any, config: OctreeMultigridConfig | None = None
) -> OctreeBIEMultigrid:
    """Build an :class:`OctreeBIEMultigrid` preconditioner for :math:`N`."""
    base_cfg = OctreeMultigridConfig() if config is None else config
    cfg = OctreeMultigridConfig(
        **{**base_cfg.__dict__, "use_weight_scaling": False,
        "symmetrize_operator": True}
    )
    m_poly = len(_total_degree_multi_indices(3, cfg.poly_degree))
    est_r = (
        8
        if cfg.basis == "trilinear_hat"
        else max(3, min(m_poly, (cfg.poly_degree + 1) * (cfg.poly_degree + 2) // 2))
    )
    t_tr0 = time.perf_counter()
    tree = build_occupied_box_tree(
        self.dof_nodes,
        self.spec,
        max_leaf_nodes=cfg.max_leaf_nodes,
        max_bottom_boxes=max(4, cfg.max_bottom_dofs // est_r),
        max_tree_depth=cfg.max_tree_depth,
        leaf_depth=cfg.leaf_depth,
        min_coarse_levels=cfg.min_coarse_levels,
    )
    t_tree_ms = (time.perf_counter() - t_tr0) * 1e3

    c_csc = self._curl_csc
    q_nodes, delta_csr, s_vecs, stab_a = (
        self.quad_nodes,
        self.delta_near_csr,
        self.stab_vecs,
        self.stab_alpha,
    )
    need_fine_l1 = (cfg.basis != "trilinear_hat") and cfg.smoother in (
        "overlapping_schwarz",
        "list1_strong_coupling",
        "sym_gauss_seidel",
    )

    n_lf_t = int(tree.levels[0].n_boxes)
    c_ips = [np.ascontiguousarray(c_csc[a].indptr, dtype=np.int32) for a in range(3)]
    c_ixs = [np.ascontiguousarray(c_csc[a].indices,
        dtype=np.int32) for a in range(3)]
    c_dts = [np.ascontiguousarray(c_csc[a].data, dtype=np.float64) for a in range(3)]
    lib_c_hyp = (
        _get_mg_compiled_lib()
        if (cfg.use_compiled_c and not need_fine_l1 and n_lf_t > 0)
        else None
    )
    leaf_q_idx: list[np.ndarray] = []
    leaf_c_sub: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    c_csr_pack: tuple[np.ndarray, ...] | None = None

    if lib_c_hyp is not None:
        same_pat = int(
            np.array_equal(c_ips[0], c_ips[1])
            and np.array_equal(c_ips[0], c_ips[2])
            and np.array_equal(c_ixs[0], c_ixs[1])
            and np.array_equal(c_ixs[0], c_ixs[2])
        )
        aq_counts = np.zeros(n_lf_t, dtype=np.int64)
        nnz_counts = np.zeros(n_lf_t, dtype=np.int64)
        d64, d32, df64 = (
            np.zeros(1, dtype=np.int64),
            np.zeros(1, dtype=np.int32),
            np.zeros(1, dtype=np.float64),
        )
        c_args = (
            same_pat,
            n_lf_t,
            _mg_arr_i64(tree.leaf_starts),
            _mg_arr_i64(tree.leaf_ends),
            _mg_arr_i64(tree.perm),
            _mg_arr_i32(c_ips[0]),
            _mg_arr_i32(c_ixs[0]),
            _mg_arr_f64(c_dts[0]),
            _mg_arr_i32(c_ips[1]),
            _mg_arr_i32(c_ixs[1]),
            _mg_arr_f64(c_dts[1]),
            _mg_arr_i32(c_ips[2]),
            _mg_arr_i32(c_ixs[2]),
            _mg_arr_f64(c_dts[2]),
        )
        lib_c_hyp.mg_extract_leaf_curl_csr_f64(
            0, *c_args, _mg_arr_i64(aq_counts), _mg_arr_i64(d64),
            _mg_arr_i64(nnz_counts), _mg_arr_i64(d64), _mg_arr_i64(d64),
            _mg_arr_i64(d64), _mg_arr_i32(d32), _mg_arr_f64(df64),
            _mg_arr_f64(df64), _mg_arr_f64(df64), int(cfg.n_threads),
        )
        aq_ends_c = np.cumsum(aq_counts, dtype=np.int64)
        aq_starts_c = aq_ends_c - aq_counts
        nnz_ends_c = np.cumsum(nnz_counts, dtype=np.int64)
        nnz_starts_c = nnz_ends_c - nnz_counts
        tot_aq_c, tot_nnz_c = int(aq_ends_c[-1]), int(nnz_ends_c[-1])
        aq_gidx_c = np.empty(max(1, tot_aq_c), dtype=np.int64)
        c_rcnt_c = np.zeros(max(1, tot_aq_c), dtype=np.int64)
        c_cidx_c = np.empty(max(1, tot_nnz_c), dtype=np.int32)
        c_vs = [np.empty(max(1, tot_nnz_c), dtype=np.float64) for _ in range(3)]
        if tot_nnz_c > 0:
            lib_c_hyp.mg_extract_leaf_curl_csr_f64(
                1, *c_args, _mg_arr_i64(aq_starts_c), _mg_arr_i64(aq_ends_c),
                _mg_arr_i64(nnz_starts_c), _mg_arr_i64(nnz_ends_c),
                _mg_arr_i64(aq_gidx_c), _mg_arr_i64(c_rcnt_c),
                _mg_arr_i32(c_cidx_c), _mg_arr_f64(c_vs[0]),
                _mg_arr_f64(c_vs[1]), _mg_arr_f64(c_vs[2]), int(cfg.n_threads),
            )
        c_rptr_c = np.zeros(tot_aq_c + 1, dtype=np.int64)
        if tot_aq_c > 0:
            np.cumsum(c_rcnt_c[:tot_aq_c], out=c_rptr_c[1:])
            aq_xyz_c = np.ascontiguousarray(q_nodes[aq_gidx_c[:tot_aq_c]])
        else:
            aq_xyz_c = np.zeros((1, 3), dtype=np.float64)
        c_csr_pack = (
            aq_starts_c, aq_ends_c, aq_xyz_c, c_rptr_c, c_cidx_c,
            c_vs[0], c_vs[1], c_vs[2],
        )
        leaf_q_idx = [
            aq_gidx_c[int(aq_starts_c[b]) : int(aq_ends_c[b])]
            for b in range(n_lf_t)
        ]
    else:
        for b in range(n_lf_t):
            s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
            nb, orig_b = s1 - s0, tree.perm[s0:s1]
            rows_a: list[list[np.ndarray]] = [[], [], []]
            vals_a: list[list[np.ndarray]] = [[], [], []]
            cnts_a = [np.empty(nb, dtype=np.int64) for _ in range(3)]
            for loc_j, g_col in enumerate(orig_b.tolist()):
                for a in range(3):
                    p0, p1 = int(c_ips[a][g_col]), int(c_ips[a][g_col + 1])
                    cnts_a[a][loc_j] = p1 - p0
                    if p1 > p0:
                        rows_a[a].append(c_ixs[a][p0:p1])
                        vals_a[a].append(c_dts[a][p0:p1])
            r_cats = [
                np.concatenate(rows_a[a]) if rows_a[a] else np.zeros(0,
                dtype=np.int64)
                for a in range(3)
            ]
            active_q = np.unique(np.concatenate(r_cats))
            leaf_q_idx.append(active_q)
            n_aq, loc_rng = int(active_q.size), np.arange(nb, dtype=np.int64)
            mats = [np.zeros((n_aq, nb), dtype=np.float64) for _ in range(3)]
            for a in range(3):
                if r_cats[a].size > 0:
                    mats[a][
                        np.searchsorted(active_q, r_cats[a]),
                        np.repeat(loc_rng, cnts_a[a]),
                    ] = np.concatenate(vals_a[a])
            leaf_c_sub.append((mats[0], mats[1], mats[2]))

    cproj_cache: dict[str, tuple[Any, ...]] = {}

    def _compute_leaf_cproj_c(q_list: list[np.ndarray]) -> tuple[np.ndarray, ...]:
        assert lib_c_hyp is not None and c_csr_pack is not None
        q_tuple = tuple(q_list)
        cached = cproj_cache.get("cur")
        if (
            cached is not None
            and len(cached[0]) == len(q_tuple)
            and all(a is b for a, b in zip(cached[0], q_tuple, strict=True))
        ):
            return cached[1:]
        aq_st, aq_en, _, c_rp, c_ci, c_v0, c_v1, c_v2 = c_csr_pack
        n_b = len(q_list)
        q_flat, q_offs, l_ranks = _pack_leaf_q_flat(q_list)
        cp_sizes = (aq_en - aq_st) * l_ranks
        cp_offs = np.zeros(n_b, dtype=np.int64)
        if n_b > 1:
            np.cumsum(cp_sizes[:-1], out=cp_offs[1:])
        tot_cp = max(1, int(np.sum(cp_sizes)))
        cp0 = np.empty(tot_cp, dtype=np.float64)
        cp1 = np.empty(tot_cp, dtype=np.float64)
        cp2 = np.empty(tot_cp, dtype=np.float64)
        lib_c_hyp.mg_leaf_curl_spmm_f64(
            n_b, _mg_arr_i64(aq_st), _mg_arr_i64(aq_en), _mg_arr_i64(c_rp),
            _mg_arr_i32(c_ci), _mg_arr_f64(c_v0), _mg_arr_f64(c_v1),
            _mg_arr_f64(c_v2), _mg_arr_i64(l_ranks), _mg_arr_i64(q_offs),
            _mg_arr_f64(q_flat), _mg_arr_i64(cp_offs), _mg_arr_f64(cp0),
            _mg_arr_f64(cp1), _mg_arr_f64(cp2), int(cfg.n_threads),
        )
        res = (l_ranks, q_offs, q_flat, cp_offs, cp0, cp1, cp2)
        cproj_cache["cur"] = (q_tuple, *res)
        return res

    def _build_leaf_curl_moments(
        tr: OccupiedBoxTree,
        q_list: list[np.ndarray],
        s_idx_in: tuple[tuple[int, ...], ...],
        s_deg_in: int,
        skel_tol_in: float,
    ) -> tuple[np.ndarray, list[np.ndarray], float]:
        n_b = tr.levels[0].n_boxes
        r_pad = max(1, max((int(q.shape[1]) for q in q_list), default=1))
        if c_csr_pack is not None:
            aq_st, aq_en, aq_xyz_all = c_csr_pack[:3]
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
        sk_q_l, curl_j_l, max_j = _batched_bounded_skeleton_id(
            xq_batch, s_idx_in, s_deg_in, tol=skel_tol_in, max_entry=2.0,
            max_rank=len(s_idx_in), use_compiled_c=cfg.use_compiled_c,
            n_threads=cfg.n_threads,
        )
        curl_sc = [
            np.ascontiguousarray(xq_batch[b][sk_q_l[b]])
            if sk_q_l[b].size > 0
            else np.zeros((0, 3), dtype=np.float64)
            for b in range(n_b)
        ]
        s_pad = max(1, max((int(sc.shape[0]) for sc in curl_sc), default=1))
        curl_0 = np.zeros((n_b, 3, r_pad, s_pad), dtype=np.float64)
        if c_csr_pack is not None and lib_c_hyp is not None:
            l_ranks, _, _, cp_offs, cp0, cp1, cp2 = _compute_leaf_cproj_c(q_list)
            aq_st, aq_en = c_csr_pack[0], c_csr_pack[1]
            for b in range(n_b):
                j_q = curl_j_l[b]
                sb, rb, n_aq_b = int(j_q.shape[1]), int(l_ranks[b]), int(aq_en[b]
                    - aq_st[b])
                if sb == 0 or rb == 0 or n_aq_b == 0:
                    continue
                o0, o1 = int(cp_offs[b]), int(cp_offs[b]) + n_aq_b * rb
                for a, cpf in enumerate((cp0, cp1, cp2)):
                    curl_0[b, a, :rb, :sb] = cpf[o0:o1].reshape(n_aq_b, rb).T @ j_q
        else:
            for b in range(n_b):
                j_q = curl_j_l[b]
                sb = int(j_q.shape[1])
                if sb == 0:
                    continue
                qb = q_list[b]
                for a, ca_s in enumerate(leaf_c_sub[b]):
                    curl_0[b, a, : qb.shape[1], :sb] = (ca_s @ qb).T @ j_q
        return curl_0, curl_sc, max_j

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
            aq_st, aq_en, aq_xyz, c_rp, c_ci, c_v0, c_v1, c_v2 = c_csr_pack
            l_ranks, q_offs, q_flat, cp_offs, cp0, cp1, cp2 = _compute_leaf_cproj_c(
                q_list
            )
            r1_nc = int(s_vecs.shape[0]) if stab_a != 0.0 else 0
            sv_proj_flat, sv_proj_offs = (
                _pack_stab_blocks(n_leaves, s_vecs, tr, q_list)
                if r1_nc > 0
                else (None, np.zeros(n_leaves, dtype=np.int64))
            )
            d_ip = np.ascontiguousarray(delta_perm.indptr, dtype=np.int32)
            d_ix = np.ascontiguousarray(delta_perm.indices, dtype=np.int32)
            d_dt = np.ascontiguousarray(delta_perm.data, dtype=np.float64)
            l1_out = np.zeros((lv0.n_list1_pairs, r_pad, r_pad), dtype=np.float64)
            l1_t = np.ascontiguousarray(lv0.list1_tgt, dtype=np.int64)
            l1_s = np.ascontiguousarray(lv0.list1_src, dtype=np.int64)
            rev_l1 = _build_reverse_pair_map(l1_t, l1_s)
            lib_c_hyp.mg_project_maue_leaf_list1_f64(
                int(lv0.n_list1_pairs), int(r_pad), _mg_arr_i64(l1_t),
                _mg_arr_i64(l1_s), int(rev_l1 is not None), _mg_arr_i64(rev_l1),
                _mg_arr_i64(l_ranks), _mg_arr_i64(tr.leaf_starts),
                _mg_arr_i64(tr.leaf_ends), _mg_arr_i64(aq_st), _mg_arr_i64(aq_en),
                _mg_arr_f64(aq_xyz), _mg_arr_i64(cp_offs), _mg_arr_f64(cp0),
                _mg_arr_f64(cp1), _mg_arr_f64(cp2), int(delta_perm.nnz > 0),
                _mg_arr_i32(d_ip), _mg_arr_i32(d_ix), _mg_arr_f64(d_dt),
                _mg_arr_f64(q_flat), _mg_arr_i64(q_offs), r1_nc, float(stab_a),
                _mg_arr_f64(sv_proj_flat), _mg_arr_i64(sv_proj_offs),
                _mg_arr_f64(l1_out), int(cfg.n_threads),
            )
            if cfg.basis == "trilinear_hat" and cfg.smoother in (
                "damped_jacobi",
                "sym_gauss_seidel",
            ):
                d0_c = [np.zeros((0, 0), dtype=np.float64) for _ in range(n_leaves)]
            else:
                leaf_ns = tr.leaf_ends - tr.leaf_starts
                diag_offs = np.zeros(n_leaves, dtype=np.int64)
                if n_leaves > 1:
                    np.cumsum(leaf_ns[:-1] * leaf_ns[:-1], out=diag_offs[1:])
                diag_flat = np.zeros(max(1, int(np.sum(leaf_ns * leaf_ns))))
                sv_lf_flat, sv_lf_offs = (
                    _pack_stab_blocks(n_leaves, s_vecs, tr, None)
                    if r1_nc > 0
                    else (None, np.zeros(n_leaves, dtype=np.int64))
                )
                lib_c_hyp.mg_project_maue_leaf_diag_sparse_f64(
                    n_leaves, _mg_arr_i64(tr.leaf_starts), _mg_arr_i64(tr.leaf_ends),
                    _mg_arr_i64(aq_st), _mg_arr_i64(aq_en), _mg_arr_f64(aq_xyz),
                    _mg_arr_i64(c_rp), _mg_arr_i32(c_ci), _mg_arr_f64(c_v0),
                    _mg_arr_f64(c_v1), _mg_arr_f64(c_v2), int(delta_perm.nnz > 0),
                    _mg_arr_i32(d_ip), _mg_arr_i32(d_ix), _mg_arr_f64(d_dt),
                    r1_nc, float(stab_a), _mg_arr_f64(sv_lf_flat),
                    _mg_arr_i64(sv_lf_offs), _mg_arr_i64(diag_offs),
                    _mg_arr_f64(diag_flat), int(cfg.n_threads),
                )
                d0_c = [
                    diag_flat[int(diag_offs[b]) : int(diag_offs[b])
                    + int(leaf_ns[b]) ** 2]
                    .reshape(int(leaf_ns[b]), int(leaf_ns[b]))
                    .copy()
                    for b in range(n_leaves)
                ]
            return l1_out, d0_c, None, True

        l1_out = np.zeros((lv0.n_list1_pairs, r_pad, r_pad), dtype=dt_use)
        d0_list = [np.zeros((0, 0), dtype=dt_use) for _ in range(n_leaves)]
        fine_l1: dict[tuple[int, int],
            np.ndarray] | None = {} if need_fine_l1 else None
        for k_p in range(lv0.n_list1_pairs):
            bt, bs = int(lv0.list1_tgt[k_p]), int(lv0.list1_src[k_p])
            s0_t, s1_t = int(tr.leaf_starts[bt]), int(tr.leaf_ends[bt])
            s0_s, s1_s = int(tr.leaf_starts[bs]), int(tr.leaf_ends[bs])
            mat = delta_perm[s0_t:s1_t, s0_s:s1_s].toarray()
            aq_t, aq_s = leaf_q_idx[bt], leaf_q_idx[bs]
            if aq_t.size > 0 and aq_s.size > 0:
                g_ts = eval_multigrid_sl_kernel(q_nodes[aq_t], q_nodes[aq_s],
                    self.spec)
                for a in range(3):
                    mat += leaf_c_sub[bt][a].T @ g_ts @ leaf_c_sub[bs][a]
            if stab_a != 0.0:
                mat += stab_a * (
                    s_vecs[:, tr.perm[s0_t:s1_t]].T @ s_vecs[:, tr.perm[s0_s:s1_s]]
                )
            if bt == bs:
                mat = 0.5 * (mat + mat.T)
                d0_list[bt] = mat
            if fine_l1 is not None:
                fine_l1[(bt, bs)] = mat
            qt, qs = q_list[bt], q_list[bs]
            l1_out[k_p, : qt.shape[1], : qs.shape[1]] = qt.T @ mat @ qs
        return l1_out, d0_list, fine_l1, False

    def _leaf_c_csr(b: int) -> tuple[sps.csr_matrix, ...]:
        assert c_csr_pack is not None
        aq_st, aq_en, _, c_rp, c_ci, c_v0, c_v1, c_v2 = c_csr_pack
        q0, q1 = int(aq_st[b]), int(aq_en[b])
        p0, p1 = int(c_rp[q0]), int(c_rp[q1])
        ip_loc = (c_rp[q0 : q1 + 1] - p0).astype(np.int32)
        sh = (q1 - q0, int(tree.leaf_ends[b] - tree.leaf_starts[b]))
        return tuple(
            sps.csr_matrix((cv[p0:p1], c_ci[p0:p1], ip_loc), shape=sh)
            for cv in (c_v0, c_v1, c_v2)
        )

    def _eval_leaf_far_pair(bt: int, bs: int) -> np.ndarray:
        s0_t, s1_t = int(tree.leaf_starts[bt]), int(tree.leaf_ends[bt])
        s0_s, s1_s = int(tree.leaf_starts[bs]), int(tree.leaf_ends[bs])
        mat = np.zeros((s1_t - s0_t, s1_s - s0_s), dtype=np.float64)
        aq_t, aq_s = leaf_q_idx[bt], leaf_q_idx[bs]
        if aq_t.size > 0 and aq_s.size > 0:
            g_ts = eval_multigrid_sl_kernel(q_nodes[aq_t], q_nodes[aq_s], self.spec)
            if leaf_c_sub:
                for a in range(3):
                    mat += leaf_c_sub[bt][a].T @ g_ts @ leaf_c_sub[bs][a]
            else:
                ct_s, cs_s = _leaf_c_csr(bt), _leaf_c_csr(bs)
                for a in range(3):
                    mat += ct_s[a].T @ (g_ts @ cs_s[a].toarray())
        if stab_a != 0.0:
            mat += stab_a * (
                s_vecs[:, tree.perm[s0_t:s1_t]].T @ s_vecs[:, tree.perm[s0_s:s1_s]]
            )
        return mat

    near_perm_csr = (
        self.near_exact_csr[tree.perm][:, tree.perm].tocsr()
        if (
            cfg.basis == "trilinear_hat"
            and cfg.smoother in ("sym_gauss_seidel", "damped_jacobi")
        )
        else None
    )
    rr_adj = np.repeat(self.elem_dofs, self.n_loc, axis=1).ravel()
    cc_adj = np.tile(self.elem_dofs, (1, self.n_loc)).ravel()
    off_d = rr_adj != cc_adj
    adj_csr = sps.csr_matrix(
        (np.ones(int(np.count_nonzero(off_d)), dtype=np.int8),
        (rr_adj[off_d], cc_adj[off_d])),
        shape=(self.n_dofs, self.n_dofs),
    )
    adj_csr.sum_duplicates()
    adj_csr.sort_indices()
    dof_neighbors = tuple(
        tuple(adj_csr.indices[int(adj_csr.indptr[i]) : int(adj_csr.indptr[i
        + 1])].tolist())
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
