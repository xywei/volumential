# SPDX-License-Identifier: MIT
"""Scalar and matrix operator factory builders for OctreeBIEMultigrid."""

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
    _SCALAR_FAMILY_CODES,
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


def _build_sized_tree(
    pts: np.ndarray,
    spec: MultigridKernelSpec,
    cfg: OctreeMultigridConfig,
    *,
    n_comp: int = 1,
    slender_guard: bool = True,
) -> tuple[OccupiedBoxTree, float, int]:
    """Estimate bottom box cap and build the occupied quadtree/octree."""
    dim = spec.dim
    m_poly = len(_total_degree_multi_indices(dim, cfg.poly_degree))
    if cfg.basis == "trilinear_hat" and n_comp == 1:
        est_r = 1 << dim
    else:
        surf_est = cfg.poly_degree + 1 if dim == 2 else (cfg.poly_degree
            + 1) * (cfg.poly_degree + 2) // 2
        est_r = n_comp * max(2 if dim == 2 else 3, min(m_poly, surf_est))
    base_cap = max(4, (cfg.max_bottom_dofs * n_comp) // est_r)
    max_bot, eff_bot = _slender_bottom_box_guard(pts, cfg,
        base_cap) if slender_guard else (base_cap, int(cfg.max_bottom_dofs))
    if n_comp > 1:
        eff_bot = max(eff_bot, n_comp * int(cfg.max_bottom_dofs))
    t0 = time.perf_counter()
    tree = build_occupied_box_tree(
        pts, spec, max_leaf_nodes=cfg.max_leaf_nodes, max_bottom_boxes=max_bot,
        max_tree_depth=cfg.max_tree_depth, leaf_depth=cfg.leaf_depth,
        min_coarse_levels=cfg.min_coarse_levels,
    )
    return tree, (time.perf_counter() - t0) * 1e3, eff_bot


def _elem_node_maps(element_offsets: np.ndarray, n_nodes: int) -> tuple[np.ndarray,
    np.ndarray]:
    """Return ``(node_elem, node_loc)`` index arrays from ``element_offsets``."""
    elem_off = np.asarray(element_offsets, dtype=np.int64)
    node_elem, node_loc = np.empty(n_nodes, dtype=np.int64), np.empty(n_nodes,
        dtype=np.int64)
    for e in range(int(elem_off.size - 1)):
        e0, e1 = int(elem_off[e]), int(elem_off[e + 1])
        node_elem[e0:e1], node_loc[e0:e1] = e, np.arange(e1 - e0, dtype=np.int64)
    return node_elem, node_loc


def _pack_leaf_q_flat(
    q_list: Sequence[np.ndarray], *, stride: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack leaf basis matrices ``Q_b`` into flat ``(q_flat, offsets, ranks)``."""
    n_lf = len(q_list)
    q_offs, l_ranks = np.zeros(n_lf, dtype=np.int64), np.zeros(n_lf, dtype=np.int64)
    parts, pos = [], 0
    for b, qb in enumerate(q_list):
        qs = np.ascontiguousarray(qb[0::stride, 0::stride] if stride > 1 else qb,
            dtype=np.float64)
        q_offs[b], l_ranks[b] = pos, int(qb.shape[1])
        parts.append(qs.ravel())
        pos += int(qs.size)
    return (np.concatenate(parts) if parts else np.zeros(1)), q_offs, l_ranks


def _unpack_leaf_diag_and_fine(
    diag_flat: np.ndarray,
    diag_offsets: np.ndarray,
    leaf_ns: np.ndarray,
    fine_l1_flat: np.ndarray | None,
    fine_l1_offsets: np.ndarray | None,
    l1_tgt: np.ndarray,
    l1_src: np.ndarray,
) -> tuple[list[np.ndarray], dict[tuple[int, int], np.ndarray] | None]:
    """Unpack flat compiled leaf diagonal and optional fine List-1 buffers."""
    d0_list = [
        diag_flat[int(diag_offsets[b]) : int(diag_offsets[b])
        + int(leaf_ns[b]) ** 2].reshape(int(leaf_ns[b]), int(leaf_ns[b])).copy()
        for b in range(int(leaf_ns.size))
    ]
    if fine_l1_flat is None or fine_l1_offsets is None:
        return d0_list, None
    fine_l1 = {
        (int(l1_tgt[k]), int(l1_src[k])): fine_l1_flat[
            int(fine_l1_offsets[k]) : int(fine_l1_offsets[k])
            + int(leaf_ns[int(l1_tgt[k])]) * int(leaf_ns[int(l1_src[k])])
        ].reshape(int(leaf_ns[int(l1_tgt[k])]), int(leaf_ns[int(l1_src[k])]))
        for k in range(int(l1_tgt.size))
    }
    return d0_list, fine_l1


def _need_fine_l1(cfg: OctreeMultigridConfig, *, is_vec: bool = False) -> bool:
    """Return whether fine List-1 blocks are needed for leaf smoothers."""
    return (is_vec or cfg.basis != "trilinear_hat") and cfg.smoother in (
        "overlapping_schwarz", "list1_strong_coupling", "sym_gauss_seidel",
    )


def _cast_coeff(c: complex, dt: np.dtype[Any]) -> Any:
    """Cast complex coefficient *c* to match real or complex *dt*."""
    return c if np.issubdtype(dt, np.complexfloating) else float(c.real)


def _eval_smooth_scalar_pair(
    xt: np.ndarray, xs: np.ndarray, ns: np.ndarray, ws: np.ndarray,
    spec: MultigridKernelSpec, beta_c: complex, gamma_c: complex,
    dt_use: np.dtype[Any],
) -> np.ndarray:
    """Evaluate smooth scalar block ``(beta D + gamma S) W``."""
    mat = np.zeros((xt.shape[0], xs.shape[0]), dtype=dt_use)
    if abs(beta_c) > 0.0:
        mat += _cast_coeff(beta_c,
            dt_use) * (eval_multigrid_dl_kernel(xt, xs, ns, spec) * ws[None, :])
    if abs(gamma_c) > 0.0:
        mat += _cast_coeff(gamma_c,
            dt_use) * (eval_multigrid_sl_kernel(xt, xs, spec) * ws[None, :])
    return mat


def _project_leaf_list1_python(
    tr: OccupiedBoxTree, q_list: list[np.ndarray], r_pad: int,
    dt_use: np.dtype[Any], need_fl1: bool,
    eval_pair: Callable[[int, int], np.ndarray],
) -> tuple[np.ndarray, list[np.ndarray], dict[tuple[int, int], np.ndarray] | None,
bool]:
    """Run generic Python leaf List-1 projection over all List-1 pairs."""
    lev0 = tr.levels[0]
    l1_out = np.zeros((lev0.n_list1_pairs, r_pad, r_pad), dtype=dt_use)
    d0_list = [np.zeros((0, 0), dtype=dt_use) for _ in range(lev0.n_boxes)]
    fine_l1: dict[tuple[int, int], np.ndarray] | None = {} if need_fl1 else None
    for k_p in range(lev0.n_list1_pairs):
        bt, bs = int(lev0.list1_tgt[k_p]), int(lev0.list1_src[k_p])
        mat_s = eval_pair(bt, bs)
        if bt == bs:
            d0_list[bt] = mat_s
        if fine_l1 is not None:
            fine_l1[(bt, bs)] = mat_s
        qt, qs = q_list[bt], q_list[bs]
        l1_out[k_p, : qt.shape[1], : qs.shape[1]] = qt.T @ mat_s @ qs
    return l1_out, d0_list, fine_l1, False


def _build_delta_csr_from_elements(
    pts: np.ndarray, nrms: np.ndarray, wts: np.ndarray, spec: MultigridKernelSpec,
    beta_c: complex, gamma_c: complex, elem_off: np.ndarray,
    self_blocks: Sequence[np.ndarray],
    near_blocks: dict[tuple[int, int], np.ndarray],
    perm: np.ndarray, dt_use: np.dtype[Any],
) -> sps.csr_matrix | None:
    """Assemble permuted near correction CSR ``delta_near = exact - smooth``."""
    n_elems = int(elem_off.size - 1)
    if n_elems <= 0:
        return None
    rows_d, cols_d, vals_d = [], [], []

    def _push(et: int, es: int, blk: np.ndarray) -> None:
        e0_t, e1_t = int(elem_off[et]), int(elem_off[et + 1])
        e0_s, e1_s = int(elem_off[es]), int(elem_off[es + 1])
        diff = np.asarray(blk, dtype=dt_use) - _eval_smooth_scalar_pair(
            pts[e0_t:e1_t], pts[e0_s:e1_s], nrms[e0_s:e1_s], wts[e0_s:e1_s], spec,
            beta_c, gamma_c, dt_use
        )
        rr, cc = np.meshgrid(np.arange(e0_t, e1_t, dtype=np.int32),
            np.arange(e0_s, e1_s, dtype=np.int32), indexing="ij")
        rows_d.append(rr.ravel())
        cols_d.append(cc.ravel())
        vals_d.append(diff.ravel())

    for et in range(n_elems):
        _push(et, et, self_blocks[et])
    for (et, es), blk in near_blocks.items():
        _push(et, es, blk)
    if not rows_d:
        return None
    d_perm = sps.coo_matrix(
        (np.concatenate(vals_d), (np.concatenate(rows_d), np.concatenate(cols_d))),
        shape=(pts.shape[0], pts.shape[0]), dtype=dt_use,
    ).tocsr()[perm][:, perm].tocsr()
    d_perm.sort_indices()
    return d_perm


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
    """Build :class:`OctreeBIEMultigrid` from a compressed BBQ operator."""
    ref_op = op_dl if op_dl is not None else op_sl
    if ref_op is None:
        raise ValueError("At least one of op_dl or op_sl must be provided")
    if ref_op.config.windowed_dmk:
        raise ValueError(
            "OctreeBIEMultigrid requires direct-G_full mode (windowed_dmk=False)")
    if ref_op.spec.is_stokeslet:
        raise ValueError("OctreeBIEMultigrid supports scalar kernels only for BBQ")

    cfg, surf = (OctreeMultigridConfig() if config is None
        else config), ref_op.surface
    fam_bbq: Any = ref_op.spec.family
    spec = MultigridKernelSpec(family=fam_bbq, dim=3,
        param=float(ref_op.spec.param))
    alpha_c, beta_c, gamma_c = complex(alpha), (complex(beta) if op_dl is not None
        else 0.0j), (complex(gamma) if op_sl is not None else 0.0j)
    is_cplx = bool(spec.is_complex or alpha_c.imag or beta_c.imag or gamma_c.imag)
    tree, t_tree_ms, eff_bot = _build_sized_tree(surf.nodes, spec, cfg)
    ops_c: list[tuple[Any, complex]] = [
        p for p in ((op_dl, beta_c), (op_sl, gamma_c))
        if p[0] is not None and abs(p[1]) > 0.0
    ]
    near_maps: list[dict[tuple[int, int], list[CompressedBlock]]] = []
    for op_cur, _ in ops_c:
        grp: dict[tuple[int, int], list[CompressedBlock]] = {}
        for blk in op_cur.near_blocks:
            if blk.rank > 0:
                grp.setdefault((int(blk.target_patch), int(blk.source_patch)),
                    []).append(blk)
        near_maps.append(grp)

    n_b, nodes_all, nrms_all, wts_all, need_fl1 = (
        surf.n_b, surf.nodes, surf.normals, surf.quad_weights, _need_fine_l1(cfg)
    )

    def _build_leaf_near(
        tr: OccupiedBoxTree, q_list: list[np.ndarray], sw_p: np.ndarray,
        isw_p: np.ndarray, r_pad: int, dt_use: np.dtype[Any],
    ) -> tuple[np.ndarray, list[np.ndarray],
    dict[tuple[int, int], np.ndarray] | None, bool]:
        box_groups = [
            [(int(p), np.nonzero(p_ids == p)[0],
            loc_ids[p_ids == p]) for p in np.unique(p_ids)]
            for b in range(tr.levels[0].n_boxes)
            for orig_idx in [tr.perm[int(tr.leaf_starts[b]) : int(tr.leaf_ends[b])]]
            for p_ids, loc_ids in [(orig_idx // n_b, orig_idx % n_b)]
        ]
        blk_cache: dict[tuple[int, int, int], np.ndarray] = {}

        def _get_near(oi: int, blks: Sequence[CompressedBlock], pt: int,
            ps: int) -> np.ndarray:
            if (oi, pt, ps) not in blk_cache:
                arr = np.zeros((n_b, n_b), dtype=dt_use)
                for blk in blks:
                    if blk.is_dense_active or blk.v_factor is None:
                        arr[np.ix_(blk.row_idx,
                            blk.col_idx)] += blk.u_factor.astype(dt_use, copy=False)
                    else:
                        v = blk.v_factor.astype(dt_use, copy=False)
                        if blk.skel_rows is not None and blk.rest_rows is not None:
                            arr[np.ix_(blk.skel_rows, blk.col_idx)] += v
                            if len(blk.rest_rows) > 0:
                                arr[np.ix_(blk.rest_rows,
                                    blk.col_idx)] += blk.u_factor.astype(dt_use,
                                    copy=False) @ v
                        else:
                            arr[np.ix_(blk.row_idx,
                                blk.col_idx)] += blk.u_factor.astype(dt_use,
                                copy=False) @ v
                blk_cache[(oi, pt, ps)] = arr
            return blk_cache[(oi, pt, ps)]

        def _eval_pair(bt: int, bs: int) -> np.ndarray:
            s0_t, s1_t = int(tr.leaf_starts[bt]), int(tr.leaf_ends[bt])
            s0_s, s1_s = int(tr.leaf_starts[bs]), int(tr.leaf_ends[bs])
            orig_t, orig_s = tr.perm[s0_t:s1_t], tr.perm[s0_s:s1_s]
            grp_t, grp_s = box_groups[bt], box_groups[bs]
            has_sm = any(pt != ps and all((pt,
                ps) not in nm for nm in near_maps) for pt, _, _ in grp_t for ps, _,
                _ in grp_s)
            mat = (
                _eval_smooth_scalar_pair(nodes_all[orig_t], nodes_all[orig_s],
                nrms_all[orig_s], wts_all[orig_s], spec, beta_c, gamma_c, dt_use)
                if has_sm
                else np.zeros((orig_t.size, orig_s.size), dtype=dt_use)
            )
            for pt, bt_pos, pt_loc in grp_t:
                for ps, bs_pos, ps_loc in grp_s:
                    if pt == ps:
                        mat[np.ix_(bt_pos, bs_pos)] = sum(
                            (_cast_coeff(coeff,
                            dt_use) * op_cur.self_blocks[pt][np.ix_(pt_loc,
                            ps_loc)].astype(dt_use, copy=False) for op_cur,
                            coeff in ops_c),
                            np.zeros((bt_pos.size, bs_pos.size), dtype=dt_use),
                        )
                    else:
                        is_n, sub = False, np.zeros((bt_pos.size, bs_pos.size),
                            dtype=dt_use)
                        for oi, ((_, coeff),
                            nmap) in enumerate(zip(ops_c, near_maps, strict=True)):
                            bp = nmap.get((pt, ps))
                            if bp:
                                is_n = True
                                sub += _cast_coeff(coeff, dt_use) * _get_near(oi, bp,
                                    pt, ps)[np.ix_(pt_loc, ps_loc)]
                        if is_n:
                            mat[np.ix_(bt_pos, bs_pos)] = sub
            if bt == bs:
                np.fill_diagonal(mat, mat.diagonal() + _cast_coeff(alpha_c, dt_use))
            return (sw_p[s0_t:s1_t, None] * mat) * isw_p[None,
                s0_s:s1_s] if cfg.use_weight_scaling else mat

        return _project_leaf_list1_python(tr, q_list, r_pad, dt_use, need_fl1,
            _eval_pair)

    return cls._assemble_from_leaf_near_blocks(
        nodes=nodes_all, normals=nrms_all, weights=wts_all, spec=spec,
        alpha=alpha_c, beta=beta_c, gamma=gamma_c, config=cfg, tree=tree,
        t_tree_ms=t_tree_ms,
        leaf_near_builder=_build_leaf_near, is_complex=is_cplx,
        fine_matvec=fine_matvec,
        eff_max_bottom_dofs=eff_bot,
        node_elem=np.arange(nodes_all.shape[0], dtype=np.int64) // n_b,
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
    """Build :class:`OctreeBIEMultigrid` from any 2D/3D real/complex element BIE."""
    cfg = OctreeMultigridConfig() if config is None else config
    alpha_c, beta_c, gamma_c = complex(alpha), complex(beta), complex(gamma)
    is_cplx = bool(spec.is_complex or alpha_c.imag or beta_c.imag or gamma_c.imag)
    pts = np.ascontiguousarray(nodes, dtype=np.float64)
    nrms = np.ascontiguousarray(normals, dtype=np.float64)
    wts = np.ascontiguousarray(weights, dtype=np.float64)
    elem_off = np.asarray(element_offsets, dtype=np.int64)
    node_elem, node_loc = _elem_node_maps(elem_off, pts.shape[0])
    tree, t_tree_ms, eff_bot = _build_sized_tree(pts, spec, cfg)
    need_fl1, state = _need_fine_l1(cfg), {}

    def _eval_scalar_leaf_pair(bt: int, bs: int) -> np.ndarray:
        s0_t, s1_t = int(tree.leaf_starts[bt]), int(tree.leaf_ends[bt])
        s0_s, s1_s = int(tree.leaf_starts[bs]), int(tree.leaf_ends[bs])
        orig_t, orig_s, dt_u = tree.perm[s0_t:s1_t], tree.perm[s0_s:s1_s], state[
            "dt"]
        mat = _eval_smooth_scalar_pair(pts[orig_t], pts[orig_s], nrms[orig_s],
            wts[orig_s], spec, beta_c, gamma_c, dt_u)
        d_csr_p = state.get("delta_perm_csr")
        if d_csr_p is not None:
            mat += d_csr_p[s0_t:s1_t, s0_s:s1_s].toarray().astype(dt_u, copy=False)
        else:
            for et, bt_pos, et_loc in state["box_groups"][bt]:
                for es, bs_pos, es_loc in state["box_groups"][bs]:
                    blk_e = self_blocks[et] if et == es else near_blocks.get((et,
                        es))
                    if blk_e is not None:
                        mat[np.ix_(bt_pos, bs_pos)] = blk_e[np.ix_(et_loc,
                            es_loc)].astype(dt_u, copy=False)
        if bt == bs:
            np.fill_diagonal(mat, mat.diagonal() + _cast_coeff(alpha_c, dt_u))
        return (state["sw_p"][s0_t:s1_t, None] * mat) * state["isw_p"][None,
            s0_s:s1_s] if cfg.use_weight_scaling else mat

    def _build_leaf_near(
        tr: OccupiedBoxTree, q_list: list[np.ndarray], sw_p: np.ndarray,
        isw_p: np.ndarray, r_pad: int, dt_use: np.dtype[Any],
    ) -> tuple[np.ndarray, list[np.ndarray],
    dict[tuple[int, int], np.ndarray] | None, bool]:
        lev0 = tr.levels[0]
        n_leaves = lev0.n_boxes
        delta_perm_csr: sps.csr_matrix | None = None
        if delta_near_bsr is not None:
            d_perm: Any = delta_near_bsr.tocsr()[tr.perm][:, tr.perm].tocsr()
            d_perm.sort_indices()
            delta_perm_csr = d_perm
        state.update(delta_perm_csr=delta_perm_csr, sw_p=sw_p, isw_p=isw_p,
            dt=dt_use)

        lib_c = _get_mg_compiled_lib() if (cfg.use_compiled_c
            and spec.family in _SCALAR_FAMILY_CODES) else None
        if lib_c is not None:
            if delta_perm_csr is None:
                delta_perm_csr = _build_delta_csr_from_elements(
                    pts, nrms, wts, spec, beta_c, gamma_c, elem_off, self_blocks,
                    near_blocks, tr.perm, dt_use
                )
                state["delta_perm_csr"] = delta_perm_csr
            q_flat, q_offs, l_ranks = _pack_leaf_q_flat(q_list)
            leaf_ns = tr.leaf_ends - tr.leaf_starts
            diag_offs = np.zeros(n_leaves, dtype=np.int64)
            if n_leaves > 1:
                np.cumsum(leaf_ns[:-1] * leaf_ns[:-1], out=diag_offs[1:])
            diag_flat = np.zeros(max(1, int(np.sum(leaf_ns * leaf_ns))),
                dtype=dt_use)
            fl1_offs = fl1_flat = None
            if need_fl1:
                psz = (leaf_ns[lev0.list1_tgt]
                    * leaf_ns[lev0.list1_src]).astype(np.int64)
                fl1_offs = np.zeros(lev0.n_list1_pairs, dtype=np.int64)
                if lev0.n_list1_pairs > 1:
                    np.cumsum(psz[:-1], out=fl1_offs[1:])
                fl1_flat = np.zeros(max(1, int(np.sum(psz))), dtype=dt_use)
            a_inv_c, aniso_pref = _aniso_inv_and_pref(
                spec) if spec.family == "anisotropic_diffusion" else (None, 0.0)
            l1_out = np.zeros((lev0.n_list1_pairs, r_pad, r_pad), dtype=dt_use)
            rc = lib_c.mg_project_leaf_list1(
                int(spec.dim), int(_SCALAR_FAMILY_CODES[spec.family]),
                float(spec.param),
                _cast_coeff(alpha_c, dt_use), _cast_coeff(beta_c, dt_use),
                _cast_coeff(gamma_c, dt_use),
                int(cfg.use_weight_scaling),
                _mg_arr_f64(None if a_inv_c is None else a_inv_c.ravel()),
                float(aniso_pref), int(lev0.n_list1_pairs), int(r_pad),
                _mg_arr_i64(lev0.list1_tgt), _mg_arr_i64(lev0.list1_src),
                _mg_arr_i64(tr.leaf_starts), _mg_arr_i64(tr.leaf_ends),
                np.ascontiguousarray(pts[tr.perm], dtype=np.float64), 1,
                np.ascontiguousarray(nrms[tr.perm], dtype=np.float64),
                _mg_arr_f64(wts[tr.perm]), _mg_arr_f64(sw_p), _mg_arr_f64(isw_p),
                q_flat, q_offs, l_ranks, int(delta_perm_csr is not None),
                _mg_arr_i32(None if delta_perm_csr is None
                else delta_perm_csr.indptr),
                _mg_arr_i32(None if delta_perm_csr is None
                else delta_perm_csr.indices),
                np.ascontiguousarray(delta_perm_csr.data,
                dtype=dt_use) if delta_perm_csr is not None else np.zeros(1,
                dtype=dt_use),
                1, diag_offs, diag_flat, int(need_fl1), _mg_arr_i64(fl1_offs),
                fl1_flat if fl1_flat is not None else np.zeros(1, dtype=dt_use),
                l1_out, int(cfg.n_threads),
            )
            if rc == 0:
                d0_c, fl1_c = _unpack_leaf_diag_and_fine(diag_flat, diag_offs,
                    leaf_ns, fl1_flat, fl1_offs, lev0.list1_tgt, lev0.list1_src)
                return l1_out, d0_c, fl1_c, True

        if delta_perm_csr is None:
            state["box_groups"] = [
                [(int(e), np.nonzero(e_ids == e)[0],
                l_ids[e_ids == e]) for e in np.unique(e_ids)]
                for b in range(n_leaves)
                for orig_i in [
                    tr.perm[int(tr.leaf_starts[b]) : int(tr.leaf_ends[b])]]
                for e_ids, l_ids in [(node_elem[orig_i], node_loc[orig_i])]
            ]
        return _project_leaf_list1_python(tr, q_list, r_pad, dt_use, need_fl1,
            _eval_scalar_leaf_pair)

    return cls._assemble_from_leaf_near_blocks(
        nodes=pts, normals=nrms, weights=wts, spec=spec, alpha=alpha_c, beta=beta_c,
        gamma=gamma_c,
        config=cfg, tree=tree, t_tree_ms=t_tree_ms,
        leaf_near_builder=_build_leaf_near,
        is_complex=is_cplx, fine_matvec=fine_matvec,
        leaf_far_pair_eval=_eval_scalar_leaf_pair,
        eff_max_bottom_dofs=eff_bot,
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
    """Build :class:`OctreeBIEMultigrid` from an explicit 2D/3D BIE matrix."""
    mat, pts = np.asarray(matrix), np.ascontiguousarray(nodes, dtype=np.float64)
    n = int(pts.shape[0])
    dim: Literal[2, 3] = 2 if pts.shape[1] == 2 else 3
    k_spec = MultigridKernelSpec(family="laplace", dim=dim) if spec is None else spec
    nc = k_spec.n_components
    if mat.shape != (nc * n, nc * n):
        raise ValueError(f"matrix shape {mat.shape} != ({nc * n}, {nc * n})")
    wts = np.ones(n) if weights is None else np.ascontiguousarray(weights,
        dtype=np.float64)
    cfg = OctreeMultigridConfig() if config is None else config
    is_cplx = bool(np.iscomplexobj(mat) or k_spec.is_complex)
    tree, t_tree_ms, eff_bot = _build_sized_tree(pts, k_spec, cfg, n_comp=nc,
        slender_guard=False)

    r_leaf_blocks: list[np.ndarray] | None = None
    rcip_crosses = False
    if r_rcip_blocks is not None and nc > 1:
        raise ValueError("r_rcip_blocks is supported for scalar PDEs only")
    if r_rcip_blocks is not None and nc == 1:
        node_to_leaf = np.empty(n, dtype=np.int64)
        for b in range(tree.levels[0].n_boxes):
            node_to_leaf[
                tree.perm[int(tree.leaf_starts[b]) : int(tree.leaf_ends[b])]] = b
        rcip_crosses = any(np.unique(node_to_leaf[idx_arr]).size > 1 for idx_arr,
            _ in r_rcip_blocks)
        if not rcip_crosses:
            r_full = np.eye(n, dtype=np.complex128 if is_cplx else np.float64)
            for idx_arr, blk_r in r_rcip_blocks:
                r_full[np.ix_(idx_arr, idx_arr)] = blk_r
            r_leaf_blocks = [
                r_full[np.ix_(idx_b, idx_b)]
                for b in range(tree.levels[0].n_boxes)
                for idx_b in [
                    tree.perm[int(tree.leaf_starts[b]) : int(tree.leaf_ends[b])]]
            ]

    use_exact_l2, need_fl1 = (cfg.list2_mode == "exact_galerkin"
        or rcip_crosses), _need_fine_l1(cfg, is_vec=(nc > 1))

    def _build_leaf_near(
        tr: OccupiedBoxTree, q_list: list[np.ndarray], sw_p: np.ndarray,
        isw_p: np.ndarray, r_pad: int, dt_use: np.dtype[Any],
    ) -> tuple[np.ndarray, list[np.ndarray],
    dict[tuple[int, int], np.ndarray] | None, bool]:
        dof_perm = tr.perm if nc == 1 else (nc * tr.perm[:, None] + np.arange(nc,
            dtype=np.int64)[None, :]).ravel()
        sw_d, isw_d = (sw_p, isw_p) if nc == 1 else (np.repeat(sw_p, nc),
            np.repeat(isw_p, nc))

        def _eval_pair(bt: int, bs: int) -> np.ndarray:
            d0_t, d1_t = nc * int(tr.leaf_starts[bt]), nc * int(tr.leaf_ends[bt])
            d0_s, d1_s = nc * int(tr.leaf_starts[bs]), nc * int(tr.leaf_ends[bs])
            sub = mat[np.ix_(dof_perm[d0_t:d1_t],
                dof_perm[d0_s:d1_s])].astype(dt_use, copy=False)
            return (sw_d[d0_t:d1_t, None] * sub) * isw_d[None,
                d0_s:d1_s] if cfg.use_weight_scaling else sub

        return _project_leaf_list1_python(tr, q_list, r_pad, dt_use, need_fl1,
            _eval_pair)

    return cls._assemble_from_leaf_near_blocks(
        nodes=pts, normals=normals, weights=wts, spec=k_spec, alpha=alpha, beta=beta,
        gamma=gamma,
        config=cfg, tree=tree, t_tree_ms=t_tree_ms,
        leaf_near_builder=_build_leaf_near,
        is_complex=is_cplx, r_rcip_leaf_blocks=r_leaf_blocks,
        exact_galerkin_matrix=mat if use_exact_l2 else None,
        fine_matvec=lambda v: mat @ v,
        eff_max_bottom_dofs=eff_bot if nc > 1 else None,
        node_elem=_elem_node_maps(element_offsets,
        n)[0] if (element_offsets is not None and element_neighbors is not None)
        else None,
        element_neighbors=element_neighbors, node_neighbors=node_neighbors,
        surface_component_ids=surface_component_ids,
    )
