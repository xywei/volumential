# SPDX-License-Identifier: MIT
"""2D/3D vector PDE operator factory builder for OctreeBIEMultigrid."""

from __future__ import annotations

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
from volumential.fmm.octree_bie_multigrid._factories_scalar import (
    _build_sized_tree,
    _elem_node_maps,
    _need_fine_l1,
    _pack_leaf_q_flat,
    _unpack_leaf_diag_and_fine,
)
from volumential.fmm.octree_bie_multigrid.kernels import (
    eval_multigrid_vec_dl_kernel,
    eval_multigrid_vec_sl_kernel,
)
from volumential.fmm.octree_bie_multigrid.types import (
    _VECTOR_MG_FAMILIES,
    MultigridKernelSpec,
    OctreeMultigridConfig,
    _mg_arr_f64,
    _mg_arr_i32,
    _mg_arr_i64,
)
from volumential.tree.occupied import OccupiedBoxTree


def _stream_vec_pair_norms(
    lib_c: Any,
    tr: OccupiedBoxTree,
    delta_perm_csr: sps.csr_matrix,
    pts_p: np.ndarray,
    nrms_p: np.ndarray,
    wts_p: np.ndarray,
    sw_p: np.ndarray,
    isw_p: np.ndarray,
    leaf_ns_d: np.ndarray,
    pair_sizes: np.ndarray,
    *,
    d: int,
    vec_fam_code: int,
    mu_val: float,
    nu_val: float,
    alpha: float,
    beta: float,
    gamma: float,
    cfg: OctreeMultigridConfig,
) -> np.ndarray:
    """Stream List-1 vector leaf-pair norms under a 16 MB chunk cap."""
    lev0 = tr.levels[0]
    n_l1_v = lev0.n_list1_pairs
    p_norms = np.zeros(n_l1_v, dtype=np.float64)
    norm_mode_i = 0 if cfg.strong_coupling_norm == "frobenius" else 1
    sw_dof, isw_dof = np.repeat(sw_p, d), np.repeat(isw_p, d)
    k_s = 0
    while k_s < n_l1_v:
        k_e, acc_el = k_s, 0
        while k_e < n_l1_v:
            sz_k = int(pair_sizes[k_e])
            if acc_el > 0 and (acc_el + sz_k) * 8 > 16 * 1024 * 1024:
                break
            acc_el += sz_k
            k_e += 1
        n_ch = k_e - k_s
        ch_t = np.ascontiguousarray(lev0.list1_tgt[k_s:k_e], dtype=np.int64)
        ch_s = np.ascontiguousarray(lev0.list1_src[k_s:k_e], dtype=np.int64)
        ch_sz = pair_sizes[k_s:k_e]
        ch_offs = np.zeros(n_ch, dtype=np.int64)
        if n_ch > 1:
            np.cumsum(ch_sz[:-1], out=ch_offs[1:])
        ch_flat = np.empty(max(1, int(np.sum(ch_sz))), dtype=np.float64)
        lib_c.mg_eval_vec_leaf_pairs_f64(
            vec_fam_code, mu_val, nu_val, float(beta), float(gamma),
            1 if cfg.use_weight_scaling else 0, 0, 0.0, n_ch, ch_t, ch_s,
            _mg_arr_i64(tr.leaf_starts), _mg_arr_i64(tr.leaf_ends),
            pts_p, nrms_p, wts_p, _mg_arr_f64(sw_p), _mg_arr_f64(isw_p),
            _mg_arr_f64(None),
            d * int(pts_p.shape[0]), ch_offs, ch_flat, int(cfg.n_threads), dim=d,
        )
        for ci_k in range(n_ch):
            bt_k, bs_k = int(ch_t[ci_k]), int(ch_s[ci_k])
            nt_k, ns_k, o0_k = int(leaf_ns_d[bt_k]), int(leaf_ns_d[bs_k]), int(
                ch_offs[ci_k])
            blk_v = ch_flat[o0_k : o0_k + nt_k * ns_k].reshape(nt_k, ns_k)
            ds0_t, ds1_t = d * int(tr.leaf_starts[bt_k]), d * int(tr.leaf_ends[bt_k])
            ds0_s, ds1_s = d * int(tr.leaf_starts[bs_k]), d * int(tr.leaf_ends[bs_k])
            d_sub = delta_perm_csr[ds0_t:ds1_t, ds0_s:ds1_s]
            if d_sub.nnz > 0:
                d_arr = d_sub.toarray()
                if cfg.use_weight_scaling:
                    d_arr = sw_dof[ds0_t:ds1_t, None] * d_arr * isw_dof[None,
                        ds0_s:ds1_s]
                blk_v += d_arr
            if bt_k == bs_k and abs(alpha) > 0.0:
                np.fill_diagonal(blk_v, blk_v.diagonal() + float(alpha))
        ch_nrms = np.zeros(n_ch, dtype=np.float64)
        lib_c.mg_compute_block_norms_f64(
            n_ch, np.ascontiguousarray(leaf_ns_d[ch_t], dtype=np.int64),
            np.ascontiguousarray(leaf_ns_d[ch_s], dtype=np.int64),
            ch_offs, ch_flat, norm_mode_i, ch_nrms, int(cfg.n_threads),
        )
        p_norms[k_s:k_e] = ch_nrms
        k_s = k_e
    return p_norms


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
    """Build :class:`OctreeBIEMultigrid` for a 2D or 3D coupled vector PDE."""
    if not spec.is_vector:
        raise ValueError(
            f"from_vector_element_operator requires spec.family in "
            f"{sorted(_VECTOR_MG_FAMILIES)}, got {spec.family!r}"
        )
    del self_blocks, near_blocks
    cfg = OctreeMultigridConfig() if config is None else config
    pts = np.ascontiguousarray(nodes, dtype=np.float64)
    nrms = np.ascontiguousarray(normals, dtype=np.float64)
    wts = np.ascontiguousarray(weights, dtype=np.float64)
    n_nodes, d = int(pts.shape[0]), spec.dim
    node_elem, _ = _elem_node_maps(element_offsets, n_nodes)
    tree, t_tree_ms, eff_bot_dofs = _build_sized_tree(pts, spec, cfg, n_comp=d)

    need_fl1 = _need_fine_l1(cfg, is_vec=True)
    vec_fam_code = 0 if spec.family == "stokes" else 1
    mu_val = float(spec.viscosity if spec.family == "stokes" else spec.shear_modulus)
    nu_val, r1_alpha = float(spec.poisson_ratio), float(rank1_normal_alpha)
    if rank1_normal_vecs is not None and abs(r1_alpha) > 0.0:
        r1_vecs_use: np.ndarray | None = np.atleast_2d(np.asarray(rank1_normal_vecs,
            dtype=np.float64))
    elif abs(r1_alpha) > 0.0:
        r1_vecs_use = (nrms * wts[:, None]).reshape(1, d * n_nodes)
    else:
        r1_vecs_use = None
    use_c_r1 = r1_vecs_use is not None and r1_vecs_use.shape[
        0] == 1 and rank1_normal_vecs is None
    r1_unweighted = (
        r1_vecs_use / np.repeat(np.maximum(wts, 1e-30), d)[None, :]
        if (r1_vecs_use is not None and abs(r1_alpha) > 0.0)
        else None
    )
    vec_pair_state: dict[str, Any] = {}

    def _eval_vec_leaf_pair(bt: int, bs: int) -> np.ndarray:
        s0_t, s1_t = int(tree.leaf_starts[bt]), int(tree.leaf_ends[bt])
        s0_s, s1_s = int(tree.leaf_starts[bs]), int(tree.leaf_ends[bs])
        orig_t, orig_s = tree.perm[s0_t:s1_t], tree.perm[s0_s:s1_s]
        sub_t = np.zeros((orig_t.size, orig_s.size, d, d), dtype=np.float64)
        if abs(beta) > 0.0:
            sub_t += float(beta) * eval_multigrid_vec_dl_kernel(pts[orig_t],
                pts[orig_s], nrms[orig_s], spec) * wts[None, orig_s, None, None]
        if abs(gamma) > 0.0:
            sub_t += float(gamma) * eval_multigrid_vec_sl_kernel(pts[orig_t],
                pts[orig_s], spec) * wts[None, orig_s, None, None]
        mat = sub_t.transpose(0, 2, 1, 3).reshape(d * orig_t.size, d * orig_s.size)
        d_csr_v = vec_pair_state.get("delta_perm_csr")
        if d_csr_v is not None:
            mat += d_csr_v[d * s0_t : d * s1_t, d * s0_s : d * s1_s].toarray()
        r1_p_v = vec_pair_state.get("r1_p")
        if r1_p_v is not None and abs(r1_alpha) > 0.0:
            vt = r1_p_v[:,
                d * s0_t : d * s1_t] / np.maximum(np.repeat(wts[orig_t], d)[None, :],
                1e-30)
            mat += r1_alpha * (vt.T @ r1_p_v[:, d * s0_s : d * s1_s])
        if bt == bs:
            np.fill_diagonal(mat, mat.diagonal() + float(alpha))
        if cfg.use_weight_scaling:
            mat = np.repeat(vec_pair_state["sw_p"][s0_t:s1_t], d)[:,
                None] * mat * np.repeat(vec_pair_state["isw_p"][s0_s:s1_s], d)[None,
                :]
        return mat

    def _build_leaf_near(
        tr: OccupiedBoxTree, q_list: list[np.ndarray], sw_p: np.ndarray,
        isw_p: np.ndarray, r_pad: int, dt_use: np.dtype[Any],
    ) -> tuple[np.ndarray, list[np.ndarray],
    dict[tuple[int, int], np.ndarray] | None, bool]:
        lev0 = tr.levels[0]
        n_leaves = lev0.n_boxes
        dof_perm = np.ascontiguousarray(
            (d * tr.perm[:, None] + np.arange(d, dtype=np.int64)[None, :]).ravel(),
            dtype=np.int64
        )
        delta_perm_csr: sps.csr_matrix | None = None
        if delta_near_bsr is not None:
            d_perm: Any = delta_near_bsr.tocsr()[dof_perm][:, dof_perm].tocsr()
            d_perm.sort_indices()
            delta_perm_csr = d_perm
        vec_pair_state.update(
            delta_perm_csr=delta_perm_csr, sw_p=sw_p, isw_p=isw_p,
            r1_p=None if r1_vecs_use is None else r1_vecs_use[:, dof_perm],
            pair_norms=None,
        )

        lib_c = _get_mg_compiled_lib() if (cfg.use_compiled_c
            and delta_perm_csr is not None) else None
        if lib_c is not None:
            assert delta_perm_csr is not None
            pts_p_c = np.ascontiguousarray(pts[tr.perm], dtype=np.float64)
            nrms_p_c = np.ascontiguousarray(nrms[tr.perm], dtype=np.float64)
            wts_p_c = np.ascontiguousarray(wts[tr.perm], dtype=np.float64)
            q_flat, q_offsets, l_ranks = _pack_leaf_q_flat(q_list, stride=d)
            leaf_ns_d = d * (tr.leaf_ends - tr.leaf_starts)
            diag_offsets = np.zeros(n_leaves, dtype=np.int64)
            if n_leaves > 1:
                np.cumsum(leaf_ns_d[:-1] * leaf_ns_d[:-1], out=diag_offsets[1:])
            diag_flat = np.zeros(max(1, int(np.sum(leaf_ns_d * leaf_ns_d))),
                dtype=np.float64)
            fine_l1_offsets = fine_l1_flat = None
            stream_fine_l1 = False
            pair_sizes = (leaf_ns_d[lev0.list1_tgt]
                * leaf_ns_d[lev0.list1_src]).astype(np.int64)
            if need_fl1:
                if cfg.smoother == "list1_strong_coupling" and int(
                    np.sum(pair_sizes)) * 8 > 16 * 1024 * 1024:
                    stream_fine_l1 = True
                else:
                    fine_l1_offsets = np.zeros(lev0.n_list1_pairs, dtype=np.int64)
                    if lev0.n_list1_pairs > 1:
                        np.cumsum(pair_sizes[:-1], out=fine_l1_offsets[1:])
                    fine_l1_flat = np.zeros(max(1, int(np.sum(pair_sizes))),
                        dtype=np.float64)

            l1_out = np.zeros((lev0.n_list1_pairs, r_pad, r_pad), dtype=np.float64)
            rc = lib_c.mg_project_vec_leaf_list1_f64(
                vec_fam_code, mu_val, nu_val, float(alpha), float(beta),
                float(gamma),
                float(r1_alpha if use_c_r1 else 0.0),
                1 if cfg.use_weight_scaling else 0,
                int(lev0.n_list1_pairs), int(r_pad),
                _mg_arr_i64(lev0.list1_tgt), _mg_arr_i64(lev0.list1_src),
                _mg_arr_i64(tr.leaf_starts), _mg_arr_i64(tr.leaf_ends),
                pts_p_c, nrms_p_c, wts_p_c, _mg_arr_f64(sw_p), _mg_arr_f64(isw_p),
                q_flat, q_offsets, l_ranks, 1,
                _mg_arr_i32(delta_perm_csr.indptr),
                _mg_arr_i32(delta_perm_csr.indices),
                _mg_arr_f64(delta_perm_csr.data), 1, diag_offsets, diag_flat,
                1 if (need_fl1 and not stream_fine_l1) else 0,
                _mg_arr_i64(fine_l1_offsets), _mg_arr_f64(fine_l1_flat),
                l1_out, int(cfg.n_threads), dim=d,
            )
            if rc == 0:
                d0_c, fl1_c = _unpack_leaf_diag_and_fine(
                    diag_flat, diag_offsets, leaf_ns_d,
                    fine_l1_flat, fine_l1_offsets, lev0.list1_tgt, lev0.list1_src,
                )
                if stream_fine_l1:
                    vec_pair_state["pair_norms"] = _stream_vec_pair_norms(
                        lib_c, tr, delta_perm_csr, pts_p_c, nrms_p_c, wts_p_c,
                        sw_p, isw_p, leaf_ns_d, pair_sizes,
                        d=d, vec_fam_code=vec_fam_code, mu_val=mu_val, nu_val=nu_val,
                        alpha=alpha, beta=beta, gamma=gamma, cfg=cfg,
                    )
                if r1_unweighted is not None and not use_c_r1 and abs(
                    r1_alpha) > 0.0:
                    sw_dof_p, w_dof_p = np.repeat(sw_p, d), np.repeat(wts[tr.perm],
                        d)
                    r1_u_p = r1_unweighted[:, dof_perm]
                    r1_t_l, r1_s_l, r1_qt_l, r1_qs_l = [], [], [], []
                    for b in range(n_leaves):
                        ds0, ds1 = d * int(tr.leaf_starts[b]), d * int(
                            tr.leaf_ends[b])
                        vt_b = r1_u_p[:, ds0:ds1] * sw_dof_p[None,
                            ds0:ds1] if cfg.use_weight_scaling else r1_u_p[:,
                            ds0:ds1]
                        vs_b = vt_b if cfg.use_weight_scaling else r1_u_p[:,
                            ds0:ds1] * w_dof_p[None, ds0:ds1]
                        r1_t_l.append(vt_b)
                        r1_s_l.append(vs_b)
                        r1_qt_l.append(vt_b @ q_list[b])
                        r1_qs_l.append(vs_b @ q_list[b])
                        d0_c[b] = d0_c[b] + r1_alpha * (vt_b.T @ vs_b)
                    for k_p in range(lev0.n_list1_pairs):
                        bt, bs = int(lev0.list1_tgt[k_p]), int(lev0.list1_src[k_p])
                        l1_out[k_p, : q_list[bt].shape[1],
                            : q_list[bs].shape[1]] += r1_alpha * (
                                r1_qt_l[bt].T @ r1_qs_l[bs])
                        if fl1_c is not None:
                            fl1_c[(bt, bs)] = fl1_c[(bt,
                                bs)] + r1_alpha * (r1_t_l[bt].T @ r1_s_l[bs])
                return l1_out, d0_c, fl1_c, True

        l1_out = np.zeros((lev0.n_list1_pairs, r_pad, r_pad), dtype=dt_use)
        d0_list: list[np.ndarray] = [np.zeros((0, 0),
            dtype=dt_use) for _ in range(n_leaves)]
        fine_l1: dict[tuple[int, int], np.ndarray] | None = {} if need_fl1 else None
        for k_p in range(lev0.n_list1_pairs):
            bt, bs = int(lev0.list1_tgt[k_p]), int(lev0.list1_src[k_p])
            mat_s = _eval_vec_leaf_pair(bt, bs)
            if bt == bs:
                d0_list[bt] = mat_s
            if fine_l1 is not None:
                fine_l1[(bt, bs)] = mat_s
            l1_out[k_p, : q_list[bt].shape[1],
                : q_list[bs].shape[1]] = q_list[bt].T @ mat_s @ q_list[bs]
        return l1_out, d0_list, fine_l1, False

    return cls._assemble_from_leaf_near_blocks(
        nodes=pts, normals=nrms, weights=wts, spec=spec,
        alpha=float(alpha), beta=float(beta), gamma=float(gamma),
        config=cfg, tree=tree, t_tree_ms=t_tree_ms,
        leaf_near_builder=_build_leaf_near,
        is_complex=False, fine_matvec=fine_matvec, rank1_stab_vec=r1_unweighted,
        rank1_stab_alpha=r1_alpha, leaf_far_pair_eval=_eval_vec_leaf_pair,
        leaf_pair_norms_getter=lambda: vec_pair_state.get("pair_norms"),
        eff_max_bottom_dofs=eff_bot_dofs,
        node_elem=node_elem if element_neighbors is not None else None,
        element_neighbors=element_neighbors,
        surface_component_ids=surface_component_ids,
    )
