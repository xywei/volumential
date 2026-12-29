# SPDX-License-Identifier: MIT
"""Scalar operator factory builders for OctreeBIEMultigrid."""

from __future__ import annotations

import time
from collections.abc import (
    Callable,
    Sequence,
)
from typing import (
    Any,
    Literal,
)

import numpy as np
from scipy import sparse as sps

from volumential.fmm._omg_bie_kernels import (
    load_omg_bie_aot_helpers as _get_mg_compiled_lib,
)
from volumential.fmm.compressed_bbq import (
    CompressedBBQOperator,
    CompressedBlock,
)
from volumential.fmm.octree_bie_multigrid.kernels import (
    _aniso_inv_and_pref,
    eval_multigrid_dl_kernel,
    eval_multigrid_sl_kernel,
)
from volumential.fmm.octree_bie_multigrid.tree import build_occupied_box_tree
from volumential.fmm.octree_bie_multigrid.types import (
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


def build_from_compressed_bbq(
    cls: Any,
    *,
    alpha: complex | float = -0.5,
    op_dl: CompressedBBQOperator | None = None,
    beta: complex | float = 1.0,
    op_sl: CompressedBBQOperator | None = None,
    gamma: complex | float = 0.0,
    config: OctreeMultigridConfig | None = None,
    fine_matvec: Callable[[np.ndarray], np.ndarray] | None = None,
    surface_component_ids: np.ndarray | None = None,
) -> Any:
    """Build :class:`OctreeBIEMultigrid` from a compressed BBQ operator.

    Requires zero coarse surface remeshing: operates solely on the fine
    quadrature nodes, normals, weights, and local near-field blocks of
    :class:`~volumential.fmm.compressed_bbq.CompressedBBQOperator`.
    """
    ref_op = op_dl if op_dl is not None else op_sl
    if ref_op is None:
        raise ValueError("At least one of op_dl or op_sl must be provided")
    if ref_op.config.windowed_dmk:
        raise ValueError(
            "OctreeBIEMultigrid requires direct-G_full mode (windowed_dmk=False)"
        )
    if ref_op.spec.is_stokeslet:
        raise ValueError(
            "OctreeBIEMultigrid supports scalar kernels (laplace, yukawa, "
            "helmholtz, anisotropic_diffusion) only"
        )

    cfg = OctreeMultigridConfig() if config is None else config
    surf = ref_op.surface
    spec = MultigridKernelSpec(
        family=ref_op.spec.family,  # type: ignore[arg-type]
        dim=3,
        param=float(ref_op.spec.param),
    )
    alpha_c = complex(alpha)
    beta_c = complex(beta) if op_dl is not None else 0.0j
    gamma_c = complex(gamma) if op_sl is not None else 0.0j
    is_cplx = bool(
        spec.is_complex
        or alpha_c.imag != 0.0
        or beta_c.imag != 0.0
        or gamma_c.imag != 0.0
    )

    # Estimate box cap from max_bottom_dofs (+ slender-body guard)
    m_poly = len(_total_degree_multi_indices(3, cfg.poly_degree))
    est_r = (
        8
        if cfg.basis == "trilinear_hat"
        else max(
            3, min(m_poly, (cfg.poly_degree + 1) * (cfg.poly_degree + 2) // 2)
        )
    )
    max_bot_boxes, eff_bot_dofs = _slender_bottom_box_guard(
        surf.nodes, cfg, max(4, cfg.max_bottom_dofs // est_r)
    )

    t_tr0 = time.perf_counter()
    tree = build_occupied_box_tree(
        surf.nodes,
        spec,
        max_leaf_nodes=cfg.max_leaf_nodes,
        max_bottom_boxes=max_bot_boxes,
        max_tree_depth=cfg.max_tree_depth,
        leaf_depth=cfg.leaf_depth,
        min_coarse_levels=cfg.min_coarse_levels,
    )
    t_tree_ms = (time.perf_counter() - t_tr0) * 1e3

    ops_with_coeff: list[tuple[CompressedBBQOperator, complex]] = []
    if op_dl is not None and abs(beta_c) > 0.0:
        ops_with_coeff.append((op_dl, beta_c))
    if op_sl is not None and abs(gamma_c) > 0.0:
        ops_with_coeff.append((op_sl, gamma_c))

    # Group ALL near blocks by (target_patch, source_patch) per operator
    # so multi-strip split pairs (seam_strip_split=True) accumulate cleanly.
    near_maps: list[dict[tuple[int, int], list[CompressedBlock]]] = []
    for op_cur, _ in ops_with_coeff:
        grouped: dict[tuple[int, int], list[CompressedBlock]] = {}
        for blk in op_cur.near_blocks:
            if blk.rank > 0:
                grouped.setdefault(
                    (int(blk.target_patch), int(blk.source_patch)), []
                ).append(blk)
        near_maps.append(grouped)

    n_b = surf.n_b
    nodes_all = surf.nodes
    nrms_all = surf.normals
    wts_all = surf.quad_weights

    need_fine_l1 = (cfg.basis != "trilinear_hat") and cfg.smoother in (
        "overlapping_schwarz",
        "list1_strong_coupling",
        "sym_gauss_seidel",
    )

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
        a_val: Any = (
            alpha_c
            if np.issubdtype(dt_use, np.complexfloating)
            else float(alpha_c.real)
        )
        b_val: Any = (
            beta_c
            if np.issubdtype(dt_use, np.complexfloating)
            else float(beta_c.real)
        )
        g_val: Any = (
            gamma_c
            if np.issubdtype(dt_use, np.complexfloating)
            else float(gamma_c.real)
        )

        # Group each leaf box's nodes by fine patch id
        box_patch_groups: list[
            list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]
        ] = []
        for b in range(n_leaves):
            s0, s1 = int(tr.leaf_starts[b]), int(tr.leaf_ends[b])
            orig_idx = tr.perm[s0:s1]
            p_ids = orig_idx // n_b
            loc_ids = orig_idx - p_ids * n_b
            uniq_p = np.unique(p_ids)
            groups: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
            for p in uniq_p:
                mask = p_ids == p
                b_pos = np.nonzero(mask)[0]
                groups.append((int(p), b_pos, loc_ids[mask], orig_idx[mask]))
            box_patch_groups.append(groups)

        # Cache materialized full patch blocks once per (op_idx, pt, ps)
        blk_cache: dict[tuple[int, int, int], np.ndarray] = {}

        def _get_cached_near(
            op_idx: int, blks: Sequence[CompressedBlock], pt: int, ps: int
        ) -> np.ndarray:
            key = (op_idx, pt, ps)
            arr = blk_cache.get(key)
            if arr is None:
                full = np.zeros((n_b, n_b), dtype=dt_use)
                for blk in blks:
                    if blk.is_dense_active or blk.v_factor is None:
                        full[np.ix_(blk.row_idx, blk.col_idx)] += (
                            blk.u_factor.astype(dt_use, copy=False)
                        )
                    else:
                        v = blk.v_factor.astype(dt_use, copy=False)
                        if (
                            blk.skel_rows is not None
                            and blk.rest_rows is not None
                        ):
                            full[np.ix_(blk.skel_rows, blk.col_idx)] += v
                            if len(blk.rest_rows) > 0:
                                full[np.ix_(blk.rest_rows, blk.col_idx)] += (
                                    blk.u_factor.astype(dt_use, copy=False) @ v
                                )
                        else:
                            full[np.ix_(blk.row_idx, blk.col_idx)] += (
                                blk.u_factor.astype(dt_use, copy=False) @ v
                            )
                blk_cache[key] = full
                arr = full
            return arr

        l1_out = np.zeros((lev0.n_list1_pairs, r_pad, r_pad), dtype=dt_use)
        d0_list: list[np.ndarray] = [
            np.zeros(
                (
                    int(tr.leaf_ends[b] - tr.leaf_starts[b]),
                    int(tr.leaf_ends[b] - tr.leaf_starts[b]),
                ),
                dtype=dt_use,
            )
            for b in range(n_leaves)
        ]
        fine_l1: dict[tuple[int, int], np.ndarray] | None = (
            {} if need_fine_l1 else None
        )

        for k_p in range(lev0.n_list1_pairs):
            bt = int(lev0.list1_tgt[k_p])
            bs = int(lev0.list1_src[k_p])
            s0_t, s1_t = int(tr.leaf_starts[bt]), int(tr.leaf_ends[bt])
            s0_s, s1_s = int(tr.leaf_starts[bs]), int(tr.leaf_ends[bs])
            orig_t = tr.perm[s0_t:s1_t]
            orig_s = tr.perm[s0_s:s1_s]

            # Check if any patch pair inside (bt, bs) needs smooth far-field eval
            grp_t = box_patch_groups[bt]
            grp_s = box_patch_groups[bs]
            has_smooth = False
            for pt, _, _, _ in grp_t:
                for ps, _, _, _ in grp_s:
                    if pt != ps and all((pt, ps) not in nm for nm in near_maps):
                        has_smooth = True
                        break
                if has_smooth:
                    break

            if has_smooth:
                mat = np.zeros((orig_t.size, orig_s.size), dtype=dt_use)
                if abs(beta_c) > 0.0:
                    mat += b_val * (
                        eval_multigrid_dl_kernel(
                            nodes_all[orig_t],
                            nodes_all[orig_s],
                            nrms_all[orig_s],
                            spec,
                        )
                        * wts_all[orig_s][None, :]
                    )
                if abs(gamma_c) > 0.0:
                    mat += g_val * (
                        eval_multigrid_sl_kernel(
                            nodes_all[orig_t], nodes_all[orig_s], spec
                        )
                        * wts_all[orig_s][None, :]
                    )
            else:
                mat = np.zeros((orig_t.size, orig_s.size), dtype=dt_use)

            # Overwrite exact self-patch and compressed near-patch blocks
            for pt, bt_pos, pt_loc, _ in grp_t:
                for ps, bs_pos, ps_loc, _ in grp_s:
                    if pt == ps:
                        sub = np.zeros((bt_pos.size, bs_pos.size), dtype=dt_use)
                        for op_cur, coeff in ops_with_coeff:
                            c_v: Any = (
                                coeff
                                if np.issubdtype(dt_use, np.complexfloating)
                                else float(coeff.real)
                            )
                            sub += c_v * op_cur.self_blocks[pt][
                                np.ix_(pt_loc, ps_loc)
                            ].astype(dt_use, copy=False)
                        mat[np.ix_(bt_pos, bs_pos)] = sub
                    else:
                        is_near = False
                        sub = np.zeros((bt_pos.size, bs_pos.size), dtype=dt_use)
                        for op_idx, ((_, coeff), nmap) in enumerate(
                            zip(ops_with_coeff, near_maps, strict=True)
                        ):
                            blks_pair = nmap.get((pt, ps))
                            if blks_pair:
                                is_near = True
                                c_v = (
                                    coeff
                                    if np.issubdtype(dt_use, np.complexfloating)
                                    else float(coeff.real)
                                )
                                full_b = _get_cached_near(
                                    op_idx, blks_pair, pt, ps
                                )
                                sub += c_v * full_b[np.ix_(pt_loc, ps_loc)]
                        if is_near:
                            mat[np.ix_(bt_pos, bs_pos)] = sub

            if bt == bs:
                np.fill_diagonal(mat, mat.diagonal() + a_val)

            # Similarity scale W_t^{1/2} @ mat @ W_s^{-1/2}
            if cfg.use_weight_scaling:
                mat_s = (sw_p[s0_t:s1_t, None] * mat) * isw_p[None, s0_s:s1_s]
            else:
                mat_s = mat
            if bt == bs:
                d0_list[bt] = mat_s
            if fine_l1 is not None:
                fine_l1[(bt, bs)] = mat_s
            qt = q_list[bt]
            qs = q_list[bs]
            rt = qt.shape[1]
            rs = qs.shape[1]
            l1_out[k_p, :rt, :rs] = qt.T @ mat_s @ qs

        return l1_out, d0_list, fine_l1, False

    bbq_node_elem = np.arange(nodes_all.shape[0], dtype=np.int64) // n_b
    return cls._assemble_from_leaf_near_blocks(
        nodes=nodes_all,
        normals=nrms_all,
        weights=wts_all,
        spec=spec,
        alpha=alpha_c,
        beta=beta_c,
        gamma=gamma_c,
        config=cfg,
        tree=tree,
        t_tree_ms=t_tree_ms,
        leaf_near_builder=_build_leaf_near,
        is_complex=is_cplx,
        fine_matvec=fine_matvec,
        eff_max_bottom_dofs=eff_bot_dofs,
        node_elem=bbq_node_elem,
        element_neighbors=surf.touching_neighbors,
        surface_component_ids=surface_component_ids,
    )


def build_from_element_operator(
    cls: Any,
    *,
    nodes: np.ndarray,
    normals: np.ndarray,
    weights: np.ndarray,
    spec: MultigridKernelSpec,
    alpha: complex | float,
    beta: complex | float,
    gamma: complex | float,
    element_offsets: np.ndarray,
    self_blocks: Sequence[np.ndarray],
    near_blocks: dict[tuple[int, int], np.ndarray],
    config: OctreeMultigridConfig | None = None,
    fine_matvec: Callable[[np.ndarray], np.ndarray] | None = None,
    delta_near_bsr: sps.bsr_matrix | None = None,
    element_neighbors: Sequence[Sequence[int]] | None = None,
    surface_component_ids: np.ndarray | None = None,
) -> Any:
    """Build :class:`OctreeBIEMultigrid` from any element-based BIE operator.

    Works identically for unstructured triangular meshes, anisotropic
    quad-patch operators, or arbitrary element discretizations without any
    surface remeshing.
    """
    cfg = OctreeMultigridConfig() if config is None else config
    alpha_c = complex(alpha)
    beta_c = complex(beta)
    gamma_c = complex(gamma)
    is_cplx = bool(
        spec.is_complex
        or alpha_c.imag != 0.0
        or beta_c.imag != 0.0
        or gamma_c.imag != 0.0
    )
    pts = np.ascontiguousarray(nodes, dtype=np.float64)
    nrms = np.ascontiguousarray(normals, dtype=np.float64)
    wts = np.ascontiguousarray(weights, dtype=np.float64)
    elem_off = np.asarray(element_offsets, dtype=np.int64)
    n_elems = int(elem_off.size - 1)
    node_elem = np.empty(pts.shape[0], dtype=np.int64)
    node_loc = np.empty(pts.shape[0], dtype=np.int64)
    for e in range(n_elems):
        e0, e1 = int(elem_off[e]), int(elem_off[e + 1])
        node_elem[e0:e1] = e
        node_loc[e0:e1] = np.arange(e1 - e0, dtype=np.int64)

    m_poly = len(_total_degree_multi_indices(spec.dim, cfg.poly_degree))
    est_r = (
        (1 << spec.dim)
        if cfg.basis == "trilinear_hat"
        else max(
            3, min(m_poly, (cfg.poly_degree + 1) * (cfg.poly_degree + 2) // 2)
        )
    )
    max_bot_boxes, eff_bot_dofs = _slender_bottom_box_guard(
        pts, cfg, max(4, cfg.max_bottom_dofs // est_r)
    )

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

    need_fine_l1 = (cfg.basis != "trilinear_hat") and cfg.smoother in (
        "overlapping_schwarz",
        "list1_strong_coupling",
        "sym_gauss_seidel",
    )

    elem_pair_state: dict[str, Any] = {}

    def _eval_scalar_leaf_pair(bt: int, bs: int) -> np.ndarray:
        s0_t, s1_t = int(tree.leaf_starts[bt]), int(tree.leaf_ends[bt])
        s0_s, s1_s = int(tree.leaf_starts[bs]), int(tree.leaf_ends[bs])
        orig_t = tree.perm[s0_t:s1_t]
        orig_s = tree.perm[s0_s:s1_s]
        dt_u = elem_pair_state["dt"]
        a_v: Any = (
            alpha_c
            if np.issubdtype(dt_u, np.complexfloating)
            else float(alpha_c.real)
        )
        b_v: Any = (
            beta_c
            if np.issubdtype(dt_u, np.complexfloating)
            else float(beta_c.real)
        )
        g_v: Any = (
            gamma_c
            if np.issubdtype(dt_u, np.complexfloating)
            else float(gamma_c.real)
        )
        mat = np.zeros((orig_t.size, orig_s.size), dtype=dt_u)
        if abs(beta_c) > 0.0:
            mat += b_v * (
                eval_multigrid_dl_kernel(
                    pts[orig_t], pts[orig_s], nrms[orig_s], spec
                )
                * wts[orig_s][None, :]
            )
        if abs(gamma_c) > 0.0:
            mat += g_v * (
                eval_multigrid_sl_kernel(pts[orig_t], pts[orig_s], spec)
                * wts[orig_s][None, :]
            )
        d_csr_p = elem_pair_state.get("delta_perm_csr")
        if d_csr_p is not None:
            mat += (
                d_csr_p[s0_t:s1_t, s0_s:s1_s]
                .toarray()
                .astype(dt_u, copy=False)
            )
        if bt == bs:
            np.fill_diagonal(mat, mat.diagonal() + a_v)
        if cfg.use_weight_scaling:
            sw_loc = elem_pair_state["sw_p"]
            isw_loc = elem_pair_state["isw_p"]
            mat = (sw_loc[s0_t:s1_t, None] * mat) * isw_loc[None, s0_s:s1_s]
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
        a_val: Any = (
            alpha_c
            if np.issubdtype(dt_use, np.complexfloating)
            else float(alpha_c.real)
        )
        b_val: Any = (
            beta_c
            if np.issubdtype(dt_use, np.complexfloating)
            else float(beta_c.real)
        )
        g_val: Any = (
            gamma_c
            if np.issubdtype(dt_use, np.complexfloating)
            else float(gamma_c.real)
        )

        delta_perm_csr: sps.csr_matrix | None = None
        if delta_near_bsr is not None:
            d_csr = delta_near_bsr.tocsr()
            d_perm = d_csr[tr.perm][:, tr.perm].tocsr()
            d_perm.sort_indices()
            delta_perm_csr = d_perm

        elem_pair_state["delta_perm_csr"] = delta_perm_csr
        elem_pair_state["sw_p"] = sw_p
        elem_pair_state["isw_p"] = isw_p
        elem_pair_state["dt"] = dt_use

        # Compiled C99+OpenMP fast path for real 3D Laplace/Yukawa/Anisotropic
        c_fam_map = {"laplace": 0, "yukawa": 1, "anisotropic_diffusion": 3}
        lib_c = (
            _get_mg_compiled_lib()
            if (
                cfg.use_compiled_c
                and not np.issubdtype(dt_use, np.complexfloating)
                and spec.dim == 3
                and spec.family in c_fam_map
            )
            else None
        )
        if lib_c is not None:
            # Build delta_perm_csr on demand from self/near blocks if absent
            if delta_perm_csr is None and n_elems > 0:
                rows_d: list[np.ndarray] = []
                cols_d: list[np.ndarray] = []
                vals_d: list[np.ndarray] = []
                for et in range(n_elems):
                    e0_t, e1_t = int(elem_off[et]), int(elem_off[et + 1])
                    xt_e = pts[e0_t:e1_t]
                    k_sm = np.zeros((e1_t - e0_t, e1_t - e0_t), dtype=np.float64)
                    if abs(beta_c) > 0.0:
                        k_sm += float(beta_c.real) * eval_multigrid_dl_kernel(
                            xt_e, xt_e, nrms[e0_t:e1_t], spec
                        )
                    if abs(gamma_c) > 0.0:
                        k_sm += float(gamma_c.real) * eval_multigrid_sl_kernel(
                            xt_e, xt_e, spec
                        )
                    diff_e = (
                        np.asarray(self_blocks[et], dtype=np.float64)
                        - k_sm * wts[e0_t:e1_t][None, :]
                    )
                    rr, cc = np.meshgrid(
                        np.arange(e0_t, e1_t, dtype=np.int32),
                        np.arange(e0_t, e1_t, dtype=np.int32),
                        indexing="ij",
                    )
                    rows_d.append(rr.ravel())
                    cols_d.append(cc.ravel())
                    vals_d.append(diff_e.ravel())
                for (et, es), nb_blk in near_blocks.items():
                    e0_t, e1_t = int(elem_off[et]), int(elem_off[et + 1])
                    e0_s, e1_s = int(elem_off[es]), int(elem_off[es + 1])
                    xt_e = pts[e0_t:e1_t]
                    xs_e = pts[e0_s:e1_s]
                    k_sm = np.zeros((e1_t - e0_t, e1_s - e0_s), dtype=np.float64)
                    if abs(beta_c) > 0.0:
                        k_sm += float(beta_c.real) * eval_multigrid_dl_kernel(
                            xt_e, xs_e, nrms[e0_s:e1_s], spec
                        )
                    if abs(gamma_c) > 0.0:
                        k_sm += float(gamma_c.real) * eval_multigrid_sl_kernel(
                            xt_e, xs_e, spec
                        )
                    diff_e = (
                        np.asarray(nb_blk, dtype=np.float64)
                        - k_sm * wts[e0_s:e1_s][None, :]
                    )
                    rr, cc = np.meshgrid(
                        np.arange(e0_t, e1_t, dtype=np.int32),
                        np.arange(e0_s, e1_s, dtype=np.int32),
                        indexing="ij",
                    )
                    rows_d.append(rr.ravel())
                    cols_d.append(cc.ravel())
                    vals_d.append(diff_e.ravel())
                if rows_d:
                    d_coo = sps.coo_matrix(
                        (
                            np.concatenate(vals_d),
                            (np.concatenate(rows_d), np.concatenate(cols_d)),
                        ),
                        shape=(pts.shape[0], pts.shape[0]),
                        dtype=np.float64,
                    ).tocsr()
                    d_perm2 = d_coo[tr.perm][:, tr.perm].tocsr()
                    d_perm2.sort_indices()
                    delta_perm_csr = d_perm2
                    elem_pair_state["delta_perm_csr"] = delta_perm_csr

            pts_p_c = pts[tr.perm]
            nrms_p_c = nrms[tr.perm]
            wts_p_c = np.ascontiguousarray(wts[tr.perm], dtype=np.float64)
            xp_c = np.ascontiguousarray(pts_p_c[:, 0], dtype=np.float64)
            yp_c = np.ascontiguousarray(pts_p_c[:, 1], dtype=np.float64)
            zp_c = np.ascontiguousarray(pts_p_c[:, 2], dtype=np.float64)
            nxp_c = np.ascontiguousarray(nrms_p_c[:, 0], dtype=np.float64)
            nyp_c = np.ascontiguousarray(nrms_p_c[:, 1], dtype=np.float64)
            nzp_c = np.ascontiguousarray(nrms_p_c[:, 2], dtype=np.float64)
            sw_c = np.ascontiguousarray(sw_p, dtype=np.float64)
            isw_c = np.ascontiguousarray(isw_p, dtype=np.float64)

            # Pack leaf Q bases flat
            q_offsets = np.zeros(n_leaves, dtype=np.int64)
            l_ranks = np.zeros(n_leaves, dtype=np.int64)
            q_parts: list[np.ndarray] = []
            q_pos = 0
            for b in range(n_leaves):
                qb = np.ascontiguousarray(q_list[b], dtype=np.float64)
                q_offsets[b] = q_pos
                l_ranks[b] = int(qb.shape[1])
                q_parts.append(qb.ravel())
                q_pos += int(qb.size)
            q_flat = (
                np.concatenate(q_parts)
                if q_parts
                else np.zeros(1, dtype=np.float64)
            )

            # Pack diagonal leaf output offsets
            leaf_ns = tr.leaf_ends - tr.leaf_starts
            diag_offsets = np.zeros(n_leaves, dtype=np.int64)
            if n_leaves > 1:
                np.cumsum(leaf_ns[:-1] * leaf_ns[:-1], out=diag_offsets[1:])
            diag_total = int(np.sum(leaf_ns * leaf_ns))
            diag_flat = np.zeros(max(1, diag_total), dtype=np.float64)

            # Optional fine L1 output buffer for Schwarz / SGS
            fine_l1_offsets: np.ndarray | None = None
            fine_l1_flat: np.ndarray | None = None
            if need_fine_l1:
                pair_sizes = (
                    leaf_ns[lev0.list1_tgt] * leaf_ns[lev0.list1_src]
                ).astype(np.int64)
                fine_l1_offsets = np.zeros(lev0.n_list1_pairs, dtype=np.int64)
                if lev0.n_list1_pairs > 1:
                    np.cumsum(pair_sizes[:-1], out=fine_l1_offsets[1:])
                fine_l1_flat = np.zeros(
                    max(1, int(np.sum(pair_sizes))), dtype=np.float64
                )

            a_inv_c: np.ndarray | None = None
            aniso_pref = 0.0
            if spec.family == "anisotropic_diffusion":
                a_inv_mat, aniso_pref = _aniso_inv_and_pref(spec)
                a_inv_c = np.ascontiguousarray(
                    a_inv_mat.ravel(), dtype=np.float64
                )

            has_d = 1 if delta_perm_csr is not None else 0
            d_indptr = (
                np.ascontiguousarray(delta_perm_csr.indptr, dtype=np.int32)
                if delta_perm_csr is not None
                else None
            )
            d_indices = (
                np.ascontiguousarray(delta_perm_csr.indices, dtype=np.int32)
                if delta_perm_csr is not None
                else None
            )
            d_data = (
                np.ascontiguousarray(delta_perm_csr.data, dtype=np.float64)
                if delta_perm_csr is not None
                else None
            )

            l1_out = np.zeros(
                (lev0.n_list1_pairs, r_pad, r_pad), dtype=np.float64
            )
            l1_t_c = np.ascontiguousarray(lev0.list1_tgt, dtype=np.int64)
            l1_s_c = np.ascontiguousarray(lev0.list1_src, dtype=np.int64)
            rc = lib_c.mg_project_leaf_list1_f64(
                int(c_fam_map[spec.family]),
                float(spec.param),
                float(alpha_c.real),
                float(beta_c.real),
                float(gamma_c.real),
                1 if cfg.use_weight_scaling else 0,
                _mg_arr_f64(a_inv_c),
                float(aniso_pref),
                int(lev0.n_list1_pairs),
                int(r_pad),
                _mg_arr_i64(l1_t_c),
                _mg_arr_i64(l1_s_c),
                _mg_arr_i64(tr.leaf_starts),
                _mg_arr_i64(tr.leaf_ends),
                _mg_arr_f64(xp_c),
                _mg_arr_f64(yp_c),
                _mg_arr_f64(zp_c),
                1
                if (
                    nxp_c is not None
                    and nyp_c is not None
                    and nzp_c is not None
                )
                else 0,
                _mg_arr_f64(nxp_c),
                _mg_arr_f64(nyp_c),
                _mg_arr_f64(nzp_c),
                _mg_arr_f64(wts_p_c),
                _mg_arr_f64(sw_c),
                _mg_arr_f64(isw_c),
                _mg_arr_f64(q_flat),
                _mg_arr_i64(q_offsets),
                _mg_arr_i64(l_ranks),
                has_d,
                _mg_arr_i32(d_indptr),
                _mg_arr_i32(d_indices),
                _mg_arr_f64(d_data),
                1,
                _mg_arr_i64(diag_offsets),
                _mg_arr_f64(diag_flat),
                1 if need_fine_l1 else 0,
                _mg_arr_i64(fine_l1_offsets),
                _mg_arr_f64(fine_l1_flat),
                _mg_arr_f64(l1_out),
                int(cfg.n_threads),
            )
            if rc == 0:
                d0_list_c: list[np.ndarray] = []
                for b in range(n_leaves):
                    nb = int(leaf_ns[b])
                    o0 = int(diag_offsets[b])
                    d0_list_c.append(
                        diag_flat[o0 : o0 + nb * nb].reshape(nb, nb).copy()
                    )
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
                        nt_k = int(leaf_ns[bt])
                        ns_k = int(leaf_ns[bs])
                        o0 = int(fine_l1_offsets[k_p])
                        fine_l1_c[(bt, bs)] = fine_l1_flat[
                            o0 : o0 + nt_k * ns_k
                        ].reshape(nt_k, ns_k)
                return l1_out, d0_list_c, fine_l1_c, True

        # Pure-NumPy fallback path
        box_groups: list[
            list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]
        ] = []
        if delta_perm_csr is None:
            for b in range(n_leaves):
                s0, s1 = int(tr.leaf_starts[b]), int(tr.leaf_ends[b])
                orig_idx = tr.perm[s0:s1]
                e_ids = node_elem[orig_idx]
                l_ids = node_loc[orig_idx]
                uniq_e = np.unique(e_ids)
                grp: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
                for e in uniq_e:
                    mask = e_ids == e
                    grp.append(
                        (
                            int(e),
                            np.nonzero(mask)[0],
                            l_ids[mask],
                            orig_idx[mask],
                        )
                    )
                box_groups.append(grp)

        l1_out = np.zeros((lev0.n_list1_pairs, r_pad, r_pad), dtype=dt_use)
        d0_list: list[np.ndarray] = [
            np.zeros((0, 0), dtype=dt_use) for _ in range(n_leaves)
        ]
        fine_l1: dict[tuple[int, int], np.ndarray] | None = (
            {} if need_fine_l1 else None
        )

        for k_p in range(lev0.n_list1_pairs):
            bt = int(lev0.list1_tgt[k_p])
            bs = int(lev0.list1_src[k_p])
            s0_t, s1_t = int(tr.leaf_starts[bt]), int(tr.leaf_ends[bt])
            s0_s, s1_s = int(tr.leaf_starts[bs]), int(tr.leaf_ends[bs])
            orig_t = tr.perm[s0_t:s1_t]
            orig_s = tr.perm[s0_s:s1_s]

            # Vectorized smooth baseline for the entire leaf-box pair
            mat = np.zeros((orig_t.size, orig_s.size), dtype=dt_use)
            if abs(beta_c) > 0.0:
                mat += b_val * (
                    eval_multigrid_dl_kernel(
                        pts[orig_t], pts[orig_s], nrms[orig_s], spec
                    )
                    * wts[orig_s][None, :]
                )
            if abs(gamma_c) > 0.0:
                mat += g_val * (
                    eval_multigrid_sl_kernel(pts[orig_t], pts[orig_s], spec)
                    * wts[orig_s][None, :]
                )

            if delta_perm_csr is not None:
                mat += (
                    delta_perm_csr[s0_t:s1_t, s0_s:s1_s]
                    .toarray()
                    .astype(dt_use, copy=False)
                )
            else:
                # Overwrite exact self-element & touching-element blocks
                for et, bt_pos, et_loc, _ in box_groups[bt]:
                    for es, bs_pos, es_loc, _ in box_groups[bs]:
                        if et == es:
                            mat[np.ix_(bt_pos, bs_pos)] = self_blocks[et][
                                np.ix_(et_loc, es_loc)
                            ].astype(dt_use, copy=False)
                        else:
                            nb = near_blocks.get((et, es))
                            if nb is not None:
                                mat[np.ix_(bt_pos, bs_pos)] = nb[
                                    np.ix_(et_loc, es_loc)
                                ].astype(dt_use, copy=False)

            if bt == bs:
                np.fill_diagonal(mat, mat.diagonal() + a_val)

            if cfg.use_weight_scaling:
                mat_s = (sw_p[s0_t:s1_t, None] * mat) * isw_p[None, s0_s:s1_s]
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

    return cls._assemble_from_leaf_near_blocks(
        nodes=pts,
        normals=nrms,
        weights=wts,
        spec=spec,
        alpha=alpha_c,
        beta=beta_c,
        gamma=gamma_c,
        config=cfg,
        tree=tree,
        t_tree_ms=t_tree_ms,
        leaf_near_builder=_build_leaf_near,
        is_complex=is_cplx,
        fine_matvec=fine_matvec,
        leaf_far_pair_eval=_eval_scalar_leaf_pair,
        eff_max_bottom_dofs=eff_bot_dofs,
        node_elem=node_elem if element_neighbors is not None else None,
        element_neighbors=element_neighbors,
        surface_component_ids=surface_component_ids,
    )


def build_from_matrix(
    cls: Any,
    matrix: np.ndarray,
    *,
    nodes: np.ndarray,
    normals: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    spec: MultigridKernelSpec | None = None,
    alpha: complex | float = 1.0,
    beta: complex | float = 1.0,
    gamma: complex | float = 0.0,
    config: OctreeMultigridConfig | None = None,
    r_rcip_blocks: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
    element_offsets: np.ndarray | None = None,
    element_neighbors: Sequence[Sequence[int]] | None = None,
    node_neighbors: Sequence[Sequence[int]] | None = None,
    surface_component_ids: np.ndarray | None = None,
) -> Any:
    """Build :class:`OctreeBIEMultigrid` from an explicit BIE matrix.

    Supports both uncompressed graded BIE matrices and RCIP-compressed
    operators :math:`I + K_{\\circ} R_{\\mathrm{RCIP}}` in 2D and 3D.
    """
    mat = np.asarray(matrix)
    pts = np.ascontiguousarray(nodes, dtype=np.float64)
    n = int(pts.shape[0])
    if mat.shape != (n, n):
        raise ValueError(f"matrix shape {mat.shape} != ({n}, {n})")
    dim: Literal[2, 3] = 2 if pts.shape[1] == 2 else 3
    k_spec = (
        MultigridKernelSpec(family="laplace", dim=dim, param=0.0)
        if spec is None
        else spec
    )
    wts = (
        np.ones(n, dtype=np.float64)
        if weights is None
        else np.ascontiguousarray(weights, dtype=np.float64)
    )
    cfg = OctreeMultigridConfig() if config is None else config
    is_cplx = bool(np.iscomplexobj(mat) or k_spec.is_complex)

    m_poly = len(_total_degree_multi_indices(dim, cfg.poly_degree))
    est_r = max(
        2,
        min(
            m_poly,
            cfg.poly_degree + 1
            if dim == 2
            else (cfg.poly_degree + 1) * (cfg.poly_degree + 2) // 2,
        ),
    )
    max_bot_boxes = max(4, cfg.max_bottom_dofs // est_r)

    t_tr0 = time.perf_counter()
    tree = build_occupied_box_tree(
        pts,
        k_spec,
        max_leaf_nodes=cfg.max_leaf_nodes,
        max_bottom_boxes=max_bot_boxes,
        max_tree_depth=cfg.max_tree_depth,
        leaf_depth=cfg.leaf_depth,
        min_coarse_levels=cfg.min_coarse_levels,
    )
    t_tree_ms = (time.perf_counter() - t_tr0) * 1e3

    # Map optional RCIP block-diagonal operator into leaf-box slices if provided.
    # If any RCIP block spans multiple leaf boxes, preserve cross-leaf couplings
    # exactly via exact_galerkin List-2 projection of `mat`.
    r_leaf_blocks: list[np.ndarray] | None = None
    rcip_crosses_leaves = False
    if r_rcip_blocks is not None:
        node_to_leaf = np.empty(n, dtype=np.int64)
        for b in range(tree.levels[0].n_boxes):
            s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
            node_to_leaf[tree.perm[s0:s1]] = b
        for idx_arr, _ in r_rcip_blocks:
            if np.unique(node_to_leaf[idx_arr]).size > 1:
                rcip_crosses_leaves = True
                break
        if not rcip_crosses_leaves:
            dt_r = np.complex128 if is_cplx else np.float64
            r_full = np.eye(n, dtype=dt_r)
            for idx_arr, blk_r in r_rcip_blocks:
                r_full[np.ix_(idx_arr, idx_arr)] = blk_r
            r_leaf_blocks = []
            for b in range(tree.levels[0].n_boxes):
                s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
                idx_b = tree.perm[s0:s1]
                r_leaf_blocks.append(r_full[np.ix_(idx_b, idx_b)])

    use_exact_l2 = cfg.list2_mode == "exact_galerkin" or rcip_crosses_leaves

    need_fine_l1 = (cfg.basis != "trilinear_hat") and cfg.smoother in (
        "overlapping_schwarz",
        "list1_strong_coupling",
        "sym_gauss_seidel",
    )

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
        l1_out = np.zeros((lev0.n_list1_pairs, r_pad, r_pad), dtype=dt_use)
        d0_list: list[np.ndarray] = [
            np.zeros((0, 0), dtype=dt_use) for _ in range(n_leaves)
        ]
        fine_l1: dict[tuple[int, int], np.ndarray] | None = (
            {} if need_fine_l1 else None
        )
        for k_p in range(lev0.n_list1_pairs):
            bt = int(lev0.list1_tgt[k_p])
            bs = int(lev0.list1_src[k_p])
            s0_t, s1_t = int(tr.leaf_starts[bt]), int(tr.leaf_ends[bt])
            s0_s, s1_s = int(tr.leaf_starts[bs]), int(tr.leaf_ends[bs])
            idx_t = tr.perm[s0_t:s1_t]
            idx_s = tr.perm[s0_s:s1_s]
            sub = mat[np.ix_(idx_t, idx_s)].astype(dt_use, copy=False)
            if cfg.use_weight_scaling:
                sub_s = (sw_p[s0_t:s1_t, None] * sub) * isw_p[None, s0_s:s1_s]
            else:
                sub_s = sub
            if bt == bs:
                d0_list[bt] = sub_s
            if fine_l1 is not None:
                fine_l1[(bt, bs)] = sub_s
            qt = q_list[bt]
            qs = q_list[bs]
            l1_out[k_p, : qt.shape[1], : qs.shape[1]] = qt.T @ sub_s @ qs
        return l1_out, d0_list, fine_l1, False

    mat_node_elem: np.ndarray | None = None
    if element_offsets is not None and element_neighbors is not None:
        e_off_m = np.asarray(element_offsets, dtype=np.int64)
        mat_node_elem = np.empty(n, dtype=np.int64)
        for e_m in range(int(e_off_m.size - 1)):
            mat_node_elem[int(e_off_m[e_m]) : int(e_off_m[e_m + 1])] = e_m

    return cls._assemble_from_leaf_near_blocks(
        nodes=pts,
        normals=normals,
        weights=wts,
        spec=k_spec,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        config=cfg,
        tree=tree,
        t_tree_ms=t_tree_ms,
        leaf_near_builder=_build_leaf_near,
        is_complex=is_cplx,
        r_rcip_leaf_blocks=r_leaf_blocks,
        exact_galerkin_matrix=mat if use_exact_l2 else None,
        fine_matvec=lambda v: mat @ v,
        node_elem=mat_node_elem,
        element_neighbors=element_neighbors,
        node_neighbors=node_neighbors,
        surface_component_ids=surface_component_ids,
    )
