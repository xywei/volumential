# SPDX-License-Identifier: MIT
"""Stages 0-3 of octree multigrid assembly: basis, sheet split, Galerkin, List-2."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy import linalg as sla, sparse as sps

from volumential.fmm._bie_common.dispatch import as_f64, as_i32, as_i64
from volumential.fmm._omg_bie_kernels import (
    load_omg_bie_aot_helpers as _get_mg_compiled_lib,
    native_c_omg_bie_kernel as _get_mg_loopty_kernel,
    rows_view as _mg_rows_view,
    set_omg_omp_threads as _set_mg_omp_threads,
)
from volumential.fmm.octree_bie_multigrid.kernels import (
    _batched_bounded_skeleton_id,
    _eval_list2_blocks_batched,
    _eval_vec_list2_blocks_batched,
    _rank_revealing_orthonormal_basis,
    _safe_spd_cholesky_factor,
    _symmetrize_box_pair_blocks,
)
from volumential.fmm.octree_bie_multigrid.topology import (
    _build_sheet_split_trilinear_hat_topology,
    _build_trilinear_child_to_parent_shifts,
    _build_trilinear_hat_topology,
    _compute_boundary_entities,
    _compute_element_normals,
    _eval_trilinear_local_basis,
    _group_child_sheets_topology,
    _LocalSheetMeta,
    _partition_mesh_topology_sheets,
    _partition_normal_sheets,
    _partition_point_cloud_6d_sheets,
    _prefilter_entity_neighbors_csr,
    _refine_component_normal_wrap,
    _trilinear_corner_offsets,
    _unique_grid_vertex_keys,
    _unit_normals,
)
from volumential.fmm.octree_bie_multigrid.types import _mg_arr_i32, _mg_arr_i64
from volumential.kernels.special_functions import (
    build_legendre_child_to_parent_shifts as _build_child_to_parent_shifts,
    eval_orthonormal_legendre_basis as _eval_legendre_poly_basis,
    total_degree_multi_indices as _total_degree_multi_indices,
)
from volumential.tree.occupied import BoxTreeLevel, OccupiedBoxTree


def _dof_perm(tree: OccupiedBoxTree, nc: int) -> np.ndarray:
    if nc == 1:
        return tree.perm
    return as_i64(
        (nc * tree.perm[:, None] + np.arange(nc, dtype=np.int64)).ravel()
    )


def _weighted_mean_normal(
    nb_loc: np.ndarray | None, wb: np.ndarray, g_idx: np.ndarray, dim: int,
) -> np.ndarray:
    if nb_loc is None or g_idx.size == 0:
        return np.zeros(dim)
    mn = np.sum(nb_loc[g_idx] * wb[g_idx, None], axis=0)
    nrm = float(np.linalg.norm(mn))
    return mn / nrm if nrm > 1e-14 else nb_loc[int(g_idx[0])].copy()


def _merge_child_sheet_meta(
    entries: list[tuple[int, int, int, int, np.ndarray, _LocalSheetMeta]],
    grp: np.ndarray, c0: int, c1: int, mp_: np.ndarray, dim: int,
    enbrs: Any, strad: frozenset[int],
) -> _LocalSheetMeta:
    eu, bc, np_l = set(), set(), []
    na, wa, spm, capm = np.zeros(dim), 0.0, 0.0, math.inf
    cm = entries[int(grp[0])][5].comp_id if grp.size > 0 else -1
    for ei in grp:
        sh = entries[int(ei)][5]
        na += sh.w_sum * sh.mean_nrm
        wa += sh.w_sum
        eu.update(sh.elem_ids)
        bc.update(sh.boundary_elem_ids or sh.elem_ids)
        if sh.node_idx is not None:
            np_l.append(sh.node_idx)
        spm, capm = max(spm, sh.spacing), min(capm, sh.dn_cap)
    nn = float(np.linalg.norm(na))
    mn = na / nn if nn > 1e-14 else (
        entries[int(grp[0])][5].mean_nrm.copy() if grp.size > 0 else np.zeros(dim)
    )
    ef = frozenset(eu)
    if enbrs is not None and bc:
        bf = (
            _compute_boundary_entities(frozenset(bc), enbrs, strad)
            if len(bc) == len(ef)
            else frozenset(
                eid for eid in bc
                if eid in strad or any(nb not in ef for nb in enbrs[eid])
            )
        )
    else:
        bf = frozenset(bc)
    return _LocalSheetMeta(
        col_start=c0, col_end=c1, m_poly=mp_, mean_nrm=mn, w_sum=wa, elem_ids=ef,
        boundary_elem_ids=bf, comp_id=cm,
        node_idx=np.concatenate(np_l) if np_l else None, spacing=spm, dn_cap=capm,
    )


def _assemble_block_q(
    n_rows: int, pairs: list[tuple[np.ndarray | list[int], np.ndarray]],
    mul: bool, n_cols: int,
) -> np.ndarray:
    if not mul:
        return pairs[0][1]
    out, c0 = np.zeros((n_rows, n_cols)), 0
    for ridx, qg in pairs:
        rg = int(qg.shape[1])
        out[np.asarray(ridx, np.int64), c0 : c0 + rg] = qg
        c0 += rg
    return out


def _eval_vec_l2_at_level(
    st: SimpleNamespace, lev: int, tgts: np.ndarray, srcs: np.ndarray,
) -> np.ndarray:
    return _eval_vec_list2_blocks_batched(
        st.skel_coords_levels[lev], st.mono_levels[lev], st.mono_src_levels[lev],
        st.dip_levels[lev], tgts, srcs, st.spec,
        float(complex(st.beta).real), float(complex(st.gamma).real),
        vec_mono_tgt=None if st.vec_mono_levels is None else st.vec_mono_levels[lev],
        vec_mono_src=(
            None if st.vec_mono_src_levels is None else st.vec_mono_src_levels[lev]
        ),
        rank1_vec_levels=None if st.r1_levels is None else st.r1_levels[lev],
        rank1_alpha=st.rank1_stab_alpha,
        use_compiled_c=st.config.use_compiled_c, n_threads=st.config.n_threads,
    )


def _energy_orthonormalize_level(
    st: SimpleNamespace, lev: int, l1_blks: np.ndarray,
) -> np.ndarray:
    tl, rks = st.tree.levels[lev], st.ranks_list[lev]
    nb = tl.n_boxes
    didx = {
        int(tl.list1_tgt[k]): k
        for k in range(tl.n_list1_pairs)
        if int(tl.list1_tgt[k]) == int(tl.list1_src[k])
    }
    ll, cl = [], []
    tc = st.transfer_levels[lev].copy() if lev > 0 else None
    cptr, cids = (tl.children_ptr, tl.children_ids) if lev > 0 else (None, None)
    for b in range(nb):
        rb = int(rks[b])
        if rb <= 0:
            ll.append(np.zeros((0, 0)))
            cl.append(np.zeros((0, 0)))
            continue
        lb = _safe_spd_cholesky_factor(l1_blks[didx[b], :rb, :rb])
        cb = sla.solve_triangular(lb, np.eye(rb), lower=True, check_finite=False)
        ll.append(lb)
        cl.append(cb)
        if lev == 0:
            st.leaf_q_list[b] = as_f64(st.leaf_q_list[b] @ cb.T)
        else:
            assert tc is not None and cptr is not None and cids is not None
            for i in range(int(cptr[b]), int(cptr[b + 1])):
                cid = int(cids[i])
                rc = int(st.ranks_list[lev - 1][cid])
                if rc > 0:
                    tc[cid, :rb, :rc] = cb @ tc[cid, :rb, :rc]
        sb = int(st.skel_counts_list[lev][b])
        if st.is_vec:
            for ci in range(st.n_comp):
                st.vec_mono_levels[lev][b, ci, :rb, :sb] = (
                    cb @ st.vec_mono_levels[lev][b, ci, :rb, :sb]
                )
                st.vec_mono_src_levels[lev][b, ci, :rb, :sb] = (
                    cb @ st.vec_mono_src_levels[lev][b, ci, :rb, :sb]
                )
        else:
            st.mono_levels[lev][b, :rb, :sb] = cb @ st.mono_levels[lev][b, :rb, :sb]
            st.mono_src_levels[lev][b, :rb, :sb] = (
                cb @ st.mono_src_levels[lev][b, :rb, :sb]
            )
            for a in range(st.dim):
                st.dip_levels[lev][b, a, :rb, :sb] = (
                    cb @ st.dip_levels[lev][b, a, :rb, :sb]
                )
                if st.curl_levels is not None:
                    st.curl_levels[lev][b, a, :rb, :sb] = (
                        cb @ st.curl_levels[lev][b, a, :rb, :sb]
                    )
        if st.r1_levels is not None:
            st.r1_levels[lev][b, :, :rb] = st.r1_levels[lev][b, :, :rb] @ cb.T
    if lev > 0 and tc is not None:
        st.transfer_levels[lev] = tc
    for kp in range(tl.n_list1_pairs):
        bt, bs = int(tl.list1_tgt[kp]), int(tl.list1_src[kp])
        rt, rs = int(rks[bt]), int(rks[bs])
        if rt > 0 and rs > 0:
            be = cl[bt] @ l1_blks[kp, :rt, :rs] @ cl[bs].T
            l1_blks[kp, :rt, :rs] = 0.5 * (be + be.T) if bt == bs else be
    if st.sym_enforce:
        l1_blks = _symmetrize_box_pair_blocks(
            tl.list1_tgt, tl.list1_src, l1_blks, in_place=True,
            use_compiled_c=st.config.use_compiled_c, n_threads=st.config.n_threads,
        )
    if lev + 1 < st.n_eff_levels and st.transfer_levels[lev + 1] is not None:
        tn, pof = st.transfer_levels[lev + 1].copy(), tl.parent_of
        assert pof is not None
        for b in range(nb):
            rb, rgp = int(rks[b]), int(st.ranks_list[lev + 1][int(pof[b])])
            if rb > 0 and rgp > 0:
                tn[b, :rgp, :rb] = tn[b, :rgp, :rb] @ ll[b]
        st.transfer_levels[lev + 1] = tn
    return l1_blks


def _galerkin_upward_compiled(
    ct: np.ndarray, cs: np.ndarray, cb: np.ndarray, pidx: np.ndarray,
    tm: np.ndarray, pl1: np.ndarray, npl1: int, nt: int,
) -> None:
    og = np.argsort(pidx, kind="mergesort")
    gp = np.zeros(npl1 + 1, np.int32)
    np.cumsum(np.bincount(pidx[og], minlength=npl1), out=gp[1:])
    ctg, csg, bkg, tmc = as_i32(ct[og]), as_i32(cs[og]), as_i32(og), as_f64(tm)
    ng, rp, rc = int(ctg.size), int(tmc.shape[1]), int(tmc.shape[2])
    _set_mg_omp_threads(nt)
    k1 = _get_mg_loopty_kernel(
        "galerkin_upward_stage1", "<f8", parallel=(nt != 1 and ng >= 32),
    )
    k2 = _get_mg_loopty_kernel(
        "galerkin_upward_stage2", "<f8", parallel=(nt != 1 and npl1 >= 16),
    )
    csr = _mg_rows_view(csg, offsets=gp)
    gr = _mg_rows_view(np.arange(ng, dtype=np.int32), offsets=gp)
    tmp = np.empty((ng, rp, rc))

    def _run(br: np.ndarray, or_: np.ndarray) -> None:
        k1(ct_idx=ctg, bk_idx=bkg, t_mat=tmc, c_blks=br, tmp_out=tmp)
        k2(cs_idx=csr, g_idx=gr, tmp_in=tmp, t_mat=tmc, p_l1=or_)

    if np.iscomplexobj(pl1):
        ore, oim = as_f64(pl1.real), as_f64(pl1.imag)
        _run(as_f64(cb.real), ore)
        _run(as_f64(cb.imag), oim)
        pl1[...] = ore + 1j * oim
    else:
        _run(as_f64(cb), pl1)


def _stage0_and_1a(st: SimpleNamespace) -> None:
    st.t_all0 = time.perf_counter()
    cfg, spec, tree = st.config, st.spec, st.tree
    dt = np.dtype(np.complex128 if st.is_complex else np.float64)
    dim, nc = spec.dim, spec.n_components
    is_vec, use_hat = nc > 1, cfg.basis == "trilinear_hat"
    if use_hat and is_vec:
        raise ValueError(
            "basis='trilinear_hat' is currently supported for scalar PDEs only"
        )
    use_eo = bool(cfg.energy_orthonormal and not st.is_complex and not use_hat)
    deg = cfg.poly_degree
    s_deg = (
        max(3, deg) if cfg.skel_degree is None else max(deg, int(cfg.skel_degree))
    )
    sk_tol = 1e-4 if cfg.skel_tol is None else float(cfg.skel_tol)
    m_idx = _total_degree_multi_indices(dim, deg)
    s_idx = _total_degree_multi_indices(dim, s_deg)
    n_poly, n_sp = len(m_idx), len(s_idx)
    shifts = (
        _build_trilinear_child_to_parent_shifts(dim)
        if use_hat else _build_child_to_parent_shifts(dim, deg, m_idx)
    )
    sh_mode = cfg.resolved_sheet_split_mode
    has_ea = st.node_elem is not None and st.element_neighbors is not None
    has_na = (not has_ea) and (st.node_neighbors is not None)
    has_ma, has_cid = has_ea or has_na, st.surface_component_ids is not None
    do_ss, ss_used = False, "off"
    if sh_mode == "normal" and st.normals is not None:
        do_ss, ss_used = True, "normal"
    elif sh_mode == "topology":
        if has_ma or has_cid:
            do_ss, ss_used = True, "topology_mesh"
        elif st.normals is not None:
            do_ss, ss_used = True, "topology_point_cloud"

    pts, wts = as_f64(st.nodes), as_f64(st.weights)
    nn = int(pts.shape[0])
    nrms = None if st.normals is None else as_f64(st.normals)
    sw = np.sqrt(np.maximum(wts, 1e-30)) if cfg.use_weight_scaling else np.ones(nn)
    pts_p, wts_p = pts[tree.perm], wts[tree.perm]
    nrms_p = None if nrms is None else nrms[tree.perm]
    sw_p, isw_p = sw[tree.perm], (1.0 / sw)[tree.perm]
    dp = _dof_perm(tree, nc)
    dls = tree.leaf_starts if nc == 1 else as_i64(nc * tree.leaf_starts)
    dle = tree.leaf_ends if nc == 1 else as_i64(nc * tree.leaf_ends)
    dsw = sw_p if nc == 1 else np.repeat(sw_p, nc)

    enbrs: Sequence[Sequence[int]] | None = None
    en_ip = en_ix = sflags = None
    strad: frozenset[int] = frozenset()
    if do_ss and sh_mode == "topology":
        if has_ea:
            assert st.node_elem is not None and st.element_neighbors is not None
            rn = (
                _compute_element_normals(
                    st.node_elem, nrms, wts, len(st.element_neighbors),
                )
                if nrms is not None else None
            )
            enbrs, en_ip, en_ix = _prefilter_entity_neighbors_csr(
                st.element_neighbors, rn, cfg.sheet_crease_cos,
            )
            bon = np.empty(nn, np.int64)
            for bi in range(tree.levels[0].n_boxes):
                sl_b = slice(int(tree.leaf_starts[bi]), int(tree.leaf_ends[bi]))
                bon[tree.perm[sl_b]] = bi
            nel = len(st.element_neighbors)
            mb, xb = np.full(nel, nn + 1, np.int64), np.full(nel, -1, np.int64)
            np.minimum.at(mb, st.node_elem, bon)
            np.maximum.at(xb, st.node_elem, bon)
            sm = xb > mb
            sflags = np.ascontiguousarray(sm, np.int8)
            strad = frozenset(np.nonzero(sm)[0].tolist())
        elif has_na:
            assert st.node_neighbors is not None
            enbrs, en_ip, en_ix = _prefilter_entity_neighbors_csr(
                st.node_neighbors, None if nrms is None else _unit_normals(nrms),
                cfg.sheet_crease_cos,
            )

    bfs_sh = bfs_ns = bfs_bd = None
    if (do_ss and sh_mode == "topology" and has_ma
            and en_ip is not None and en_ix is not None and cfg.use_compiled_c):
        lib_b = _get_mg_compiled_lib()
        if lib_b is not None:
            bfs_sh = np.empty(nn, np.int32)
            bfs_ns = np.empty(tree.levels[0].n_boxes, np.int32)
            bfs_bd = np.empty(nn, np.int32)
            nec = as_i64(st.node_elem) if has_ea else None
            cidc = as_i64(st.surface_component_ids) if has_cid else None
            sf32 = as_i32(sflags) if sflags is not None else None
            lib_b.mg_batched_leaf_topo_bfs_i32(
                int(tree.levels[0].n_boxes), int(en_ip.size) - 1,
                int(nec is not None), int(cidc is not None), int(sf32 is not None),
                _mg_arr_i64(tree.leaf_starts), _mg_arr_i64(tree.leaf_ends),
                _mg_arr_i64(tree.perm), _mg_arr_i32(en_ip), _mg_arr_i32(en_ix),
                _mg_arr_i64(nec), _mg_arr_i64(cidc), _mg_arr_i32(sf32),
                _mg_arr_i32(bfs_sh), _mg_arr_i32(bfs_ns), _mg_arr_i32(bfs_bd),
            )

    t_b0, l0t = time.perf_counter(), tree.levels[0]
    nl, h0 = l0t.n_boxes, float(l0t.box_extent)
    h0h, torig, n_cor = 0.5 * h0, tree.root_center - 0.5 * tree.root_extent, 1 << dim
    need_pc = do_ss and sh_mode == "topology" and not has_ma
    lq, lq_sc, cur_sh = [], [], []
    lrk, lscrk = np.zeros(nl, np.int64), np.zeros(nl, np.int64)
    eye_c, n_lsp, lmax_k, lk_cnt = np.eye(nc), 0, 0, {}

    def _mk_meta(
        c0: int, c1: int, mp_: np.ndarray, gi: np.ndarray, eg: frozenset[int],
        bg: frozenset[int] | None, cg: int, spg: float, capg: float,
        s0: int, wb: np.ndarray, nbl: np.ndarray | None,
    ) -> _LocalSheetMeta:
        return _LocalSheetMeta(
            col_start=c0, col_end=c1, m_poly=mp_,
            mean_nrm=_weighted_mean_normal(nbl, wb, gi, dim),
            w_sum=float(np.sum(wb[gi])), elem_ids=eg,
            boundary_elem_ids=(
                bg if bg is not None
                else _compute_boundary_entities(eg, enbrs, strad)
            ),
            comp_id=cg, node_idx=(s0 + gi).astype(np.int64) if need_pc else None,
            spacing=spg, dn_cap=capg,
        )

    for b in range(nl):
        s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
        nloc, xb, swb, wb = s1 - s0, pts_p[s0:s1], sw_p[s0:s1], wts_p[s0:s1]
        nbl, ob = (None if nrms_p is None else nrms_p[s0:s1]), tree.perm[s0:s1]
        specs: list[tuple[np.ndarray, frozenset[int], frozenset[int] | None,
                          int, float, float]] = []
        if do_ss and nloc >= 2:
            if sh_mode == "normal":
                assert nbl is not None
                specs = [
                    (g, frozenset(), None, -1, 0.0, math.inf)
                    for g in _partition_normal_sheets(
                        nbl, threshold=cfg.sheet_normal_threshold,
                        max_splits=cfg.max_sheet_splits,
                    )
                ]
            elif (has_ma and bfs_sh is not None and bfs_ns is not None
                  and bfs_bd is not None):
                sib, bdb, nsb = bfs_sh[s0:s1], bfs_bd[s0:s1], int(bfs_ns[b])
                unb = None if nbl is None else _unit_normals(nbl)
                eof = (
                    st.node_elem[ob]
                    if (has_ea and st.node_elem is not None) else ob
                )
                for sid in range(nsb):
                    pa = (
                        np.arange(nloc, dtype=np.int64) if nsb == 1
                        else np.nonzero(sib == sid)[0].astype(np.int64)
                    )
                    if pa.size == 0:
                        continue
                    cs = (
                        int(st.surface_component_ids[ob[int(pa[0])]])
                        if has_cid else -1
                    )
                    sg_l = _refine_component_normal_wrap(
                        pa, unb, normal_threshold=cfg.sheet_normal_threshold,
                        max_splits=cfg.max_sheet_splits,
                    )
                    if len(sg_l) == 1:
                        specs.append((
                            pa, frozenset(eof[pa].tolist()),
                            frozenset(eof[pa[bdb[pa] != 0]].tolist()),
                            cs, 0.0, math.inf,
                        ))
                    else:
                        specs.extend(
                            (sg, frozenset(eof[sg].tolist()), None, cs, 0.0,
                             math.inf)
                            for sg in sg_l
                        )
                if len(specs) > 1:
                    specs.sort(
                        key=lambda it: int(it[0][0]) if it[0].size > 0 else -1,
                    )
            elif has_ma or has_cid:
                tgrps = _partition_mesh_topology_sheets(
                    ob, nbl, node_elem=st.node_elem,
                    element_neighbors=enbrs if has_ea else None, elem_normals=None,
                    node_neighbors=enbrs if has_na else None,
                    surface_component_ids=st.surface_component_ids,
                    crease_cos=cfg.sheet_crease_cos,
                    normal_threshold=cfg.sheet_normal_threshold,
                    max_splits=cfg.max_sheet_splits,
                )
                if (not has_ma) and (nbl is not None):
                    for gc, ec, cc in tgrps:
                        sgl, spc, capc = _partition_point_cloud_6d_sheets(
                            xb[gc], nbl[gc], h0, cos_tol=cfg.sheet_crease_cos,
                            normal_threshold=cfg.sheet_normal_threshold,
                            max_splits=cfg.max_sheet_splits,
                        )
                        specs.extend((gc[sg], ec, None, cc, spc, capc) for sg in sgl)
                else:
                    specs = [
                        (gc, ec, None, cc, 0.0, math.inf) for gc, ec, cc in tgrps
                    ]
            else:
                assert nbl is not None
                pcg, spb, capb = _partition_point_cloud_6d_sheets(
                    xb, nbl, h0, cos_tol=cfg.sheet_crease_cos,
                    normal_threshold=cfg.sheet_normal_threshold,
                    max_splits=cfg.max_sheet_splits,
                )
                specs = [(g, frozenset(), None, -1, spb, capb) for g in pcg]
        else:
            ea = (
                frozenset(int(st.node_elem[i]) for i in ob)
                if (has_ea and st.node_elem is not None)
                else (frozenset(int(i) for i in ob) if has_na else frozenset())
            )
            ca = (
                int(st.surface_component_ids[ob[0]])
                if (has_cid and nloc > 0) else -1
            )
            specs = [
                (np.arange(nloc, dtype=np.int64), ea, None, ca, 0.25 * h0, math.inf)
            ]

        if use_hat:
            blo = torig + l0t.grid_coords[b].astype(np.float64) * h0
            qt = _eval_trilinear_local_basis((xb - blo[None, :]) / h0, dim)
            qt = swb[:, None] * qt if cfg.use_weight_scaling else qt
            kb = len(specs)
            n_lsp += int(kb > 1)
            qb_sc, bsh = np.zeros((nloc, kb * n_cor)), []
            for si, (gi, eg, bg, cg, spg, capg) in enumerate(specs):
                c0, c1 = si * n_cor, (si + 1) * n_cor
                qb_sc[gi, c0:c1] = qt[gi]
                bsh.append(_mk_meta(
                    c0, c1, np.zeros((0, 0)), gi, eg, bg, cg, spg, capg, s0, wb, nbl,
                ))
        else:
            wvb = swb[:, None] * _eval_legendre_poly_basis(
                (xb - l0t.centers[b][None, :]) / h0h, m_idx, deg,
            )
            mul = len(specs) > 1
            n_lsp += int(mul)
            qp, bsh, cc_ = [], [], 0
            for gi, eg, bg, cg, spg, capg in specs:
                wvg = wvb[gi] if mul else wvb
                qg = _rank_revealing_orthonormal_basis(wvg, tol=cfg.basis_tol)
                rg = int(qg.shape[1])
                if mul and rg == 0:
                    continue
                qp.append((gi, qg))
                bsh.append(_mk_meta(
                    cc_, cc_ + rg, qg.T @ wvg, gi, eg, bg, cg, spg, capg,
                    s0, wb, nbl,
                ))
                cc_ += rg
            qb_sc = _assemble_block_q(nloc, qp, mul, cc_)
            kb = len(bsh)
        cur_sh.append(bsh)
        qb = qb_sc if nc == 1 else as_f64(np.kron(qb_sc, eye_c))
        lmax_k, lk_cnt[kb] = max(lmax_k, kb), lk_cnt.get(kb, 0) + 1
        lq.append(qb)
        lq_sc.append(qb_sc)
        lrk[b], lscrk[b] = int(qb.shape[1]), int(qb_sc.shape[1])

    max_sk_e, l_skc = 0.0, np.zeros(nl, np.int64)
    l_sc, l_m, l_ms, l_d = [], [], [], []
    if st.leaf_hypersingular_curl_builder is None:
        lpb = [
            pts_p[int(tree.leaf_starts[b]) : int(tree.leaf_ends[b])]
            for b in range(nl)
        ]
        sk0, ip0, me0 = _batched_bounded_skeleton_id(
            lpb, s_idx, s_deg, tol=sk_tol, max_entry=2.0, max_rank=n_sp,
            use_compiled_c=cfg.use_compiled_c, n_threads=cfg.n_threads,
        )
        max_sk_e = max(max_sk_e, me0)
        for b in range(nl):
            s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
            swb, wb, qbs, ipb = sw_p[s0:s1], wts_p[s0:s1], lq_sc[b], ip0[b]
            sb = int(sk0[b].size)
            l_skc[b] = sb
            l_sc.append(lpb[b][sk0[b]])
            qwt = (qbs.T * swb[None, :]) if cfg.use_weight_scaling else qbs.T
            mb = qwt @ ipb
            l_m.append(mb)
            if st.r_rcip_leaf_blocks is not None:
                qsw = (
                    (st.r_rcip_leaf_blocks[b] @ (isw_p[s0:s1, None] * qbs)).T
                    * wb[None, :]
                )
                msb = qsw @ ipb
            else:
                qsw = qwt if cfg.use_weight_scaling else (qbs.T * wb[None, :])
                msb = (
                    mb if cfg.use_weight_scaling else (qsw @ ipb)
                ).astype(dt, copy=False)
            l_ms.append(msb)
            db = np.zeros((dim, int(qbs.shape[1]), sb), dtype=dt)
            if nrms_p is not None:
                nb_ = nrms_p[s0:s1]
                for a in range(dim):
                    db[a] = (qsw * nb_[:, a][None, :]) @ ipb
            l_d.append(db)

    rp0, rscp0 = max(1, int(np.max(lrk))), max(1, int(np.max(lscrk)))
    sp0 = max(1, int(np.max(l_skc))) if l_skc.size > 0 else 1
    sc0 = np.zeros((nl, sp0, dim))
    m0, ms0 = np.zeros((nl, rscp0, sp0)), np.zeros((nl, rscp0, sp0), dtype=dt)
    d0 = np.zeros((nl, dim, rscp0, sp0), dtype=dt)
    vm_l = vms_l = curl_l = None
    if st.leaf_hypersingular_curl_builder is None:
        if is_vec and use_eo:
            vm0, vms0 = np.zeros((nl, nc, rp0, sp0)), np.zeros((nl, nc, rp0, sp0))
            for b in range(nl):
                rb, sb = int(lscrk[b]), int(l_skc[b])
                for ci in range(nc):
                    vm0[b, ci, ci : nc * rb : nc, :sb] = l_m[b]
                    vms0[b, ci, ci : nc * rb : nc, :sb] = l_ms[b]
            vm_l, vms_l = [vm0], [vms0]
        for b in range(nl):
            rb, sb = int(lscrk[b]), int(l_skc[b])
            sc0[b, :sb, :], m0[b, :rb, :sb] = l_sc[b], l_m[b]
            ms0[b, :rb, :sb], d0[b, :, :rb, :sb] = l_ms[b], l_d[b]
    else:
        c0_, cscl, mcip = st.leaf_hypersingular_curl_builder(
            tree, lq, s_idx, s_deg, sk_tol,
        )
        curl_l = [c0_]
        l_skc = np.array([int(s.shape[0]) for s in cscl], np.int64)
        sp0 = max(1, int(np.max(l_skc)))
        sc0 = np.zeros((nl, sp0, dim))
        for b in range(nl):
            if int(l_skc[b]) > 0:
                sc0[b, : int(l_skc[b]), :] = cscl[b]
        m0, ms0 = np.zeros((nl, rscp0, sp0)), np.zeros((nl, rscp0, sp0), dtype=dt)
        d0, max_sk_e = np.zeros((nl, dim, rscp0, sp0), dtype=dt), float(mcip)

    r1_l, r1n, r1vp = None, 0, None
    if st.rank1_stab_vec is not None and abs(st.rank1_stab_alpha) > 0.0:
        va = np.atleast_2d(as_f64(st.rank1_stab_vec))
        r1n, r1vp = int(va.shape[0]), va[:, dp]
        r10 = np.zeros((nl, r1n, rp0))
        for b in range(nl):
            a0, a1, rb = int(dls[b]), int(dle[b]), int(lrk[b])
            if rb > 0:
                vb = (
                    r1vp[:, a0:a1] * dsw[None, a0:a1]
                    if cfg.use_weight_scaling else r1vp[:, a0:a1]
                )
                r10[b, :, :rb] = vb @ lq[b]
        r1_l = [r10]

    st.__dict__.update(
        all_level_sheets=[cur_sh], child_to_parent_sheet=[], cur_sheets=cur_sh,
        curl_levels=curl_l, dim=dim, dip_levels=[d0], do_sheet_split=do_ss,
        dof_leaf_ends=dle, dof_leaf_starts=dls, dof_sqrt_w_p=dsw, dt=dt,
        eff_bot_cap=int(
            cfg.max_bottom_dofs if st.eff_max_bottom_dofs is None
            else st.eff_max_bottom_dofs
        ),
        entity_neighbors=enbrs, entity_normals=None, eye_comp=eye_c,
        has_comp_ids=has_cid, has_mesh_adj=has_ma, inv_sqrt_w_p=isw_p,
        is_vec=is_vec, leaf_q_list=lq, max_sheets_per_level=[lmax_k],
        max_skel_interp_entry=max_sk_e, mono_levels=[m0], mono_src_levels=[ms0],
        n_comp=nc, n_corners=n_cor, n_fine_dofs_tot=nn * nc, n_leaves=nl,
        n_poly=n_poly, n_skel_poly=n_sp, n_split_per_level=[n_lsp], nrms=nrms,
        nrms_p=nrms_p, pts=pts, pts_p=pts_p, r1_levels=r1_l, r1_n_comp=r1n,
        r1_vecs_p=r1vp, r_pad_list=[rp0], r_sc_pad_list=[rscp0], ranks_list=[lrk],
        s_deg=s_deg, s_idx=s_idx, s_pad_list=[sp0], sc_ranks_list=[lscrk],
        sheet_counts_per_level=[dict(sorted(lk_cnt.items()))],
        sheet_mode=sh_mode, sheet_mode_used=ss_used, shifts=shifts,
        skel_coords_levels=[sc0], skel_counts_list=[l_skc], skel_j_levels=[None],
        skel_tol_eff=sk_tol, sqrt_w_p=sw_p, straddling_entities=strad,
        sym_enforce=bool((cfg.symmetrize_operator or use_eo) and not st.is_complex),
        t_basis0=t_b0, transfer_levels=[None], use_energy_ortho=use_eo,
        use_hat=use_hat, vec_mono_levels=vm_l, vec_mono_src_levels=vms_l,
        wts=wts, wts_p=wts_p,
    )


def _stage1b(st: SimpleNamespace) -> None:
    cfg, tree, dim, dt = st.config, st.tree, st.dim, st.dt
    nc, n_cor, use_hat, cur_sh = st.n_comp, st.n_corners, st.use_hat, st.cur_sheets
    for lev in range(1, tree.n_levels):
        tl, cl = tree.levels[lev], tree.levels[lev - 1]
        np_, nc_ = tl.n_boxes, cl.n_boxes
        cptr, cids, corth = tl.children_ptr, tl.children_ids, cl.child_orthants
        crk, cscrk = st.ranks_list[lev - 1], st.sc_ranks_list[lev - 1]
        psc, pskc = st.skel_coords_levels[lev - 1], st.skel_counts_list[lev - 1]
        pm, pms, pd = (
            st.mono_levels[lev - 1], st.mono_src_levels[lev - 1],
            st.dip_levels[lev - 1],
        )
        pvm = None if st.vec_mono_levels is None else st.vec_mono_levels[lev - 1]
        pvms = (
            None if st.vec_mono_src_levels is None
            else st.vec_mono_src_levels[lev - 1]
        )
        pcr = None if st.curl_levels is None else st.curl_levels[lev - 1]
        pr1 = None if st.r1_levels is None else st.r1_levels[lev - 1]
        pc_pts = [
            np.vstack(kp) if kp else np.zeros((0, dim))
            for ps in range(np_)
            for kp in [[psc[int(ci), : int(pskc[ci]), :]
                        for ci in cids[int(cptr[ps]) : int(cptr[ps + 1])]
                        if int(pskc[ci]) > 0]]
        ]
        psk, pja, pme = _batched_bounded_skeleton_id(
            pc_pts, st.s_idx, st.s_deg, tol=st.skel_tol_eff, max_entry=2.0,
            max_rank=st.n_skel_poly, use_compiled_c=cfg.use_compiled_c,
            n_threads=cfg.n_threads,
        )
        st.max_skel_interp_entry = max(st.max_skel_interp_entry, pme)
        prk, pscrk = np.zeros(np_, np.int64), np.zeros(np_, np.int64)
        psk_c = np.zeros(np_, np.int64)
        nxt_sh, c2p = [], {}
        pqb, pjb, pscl, pml, pmsl, pdl, pvml, pvmsl, pcrl, pr1l = (
            [], [], [], [], [], [], [], [], [], [],
        )
        npsp, pmk, pkc = 0, 0, {}
        for p in range(np_):
            kids = cids[int(cptr[p]) : int(cptr[p + 1])]
            koffs, ents, osc = [], [], 0
            for c in kids:
                ci, rc = int(c), int(cscrk[int(c)])
                sm = st.shifts[tuple(int(v) for v in corth[ci])]
                for sci, sh in enumerate(cur_sh[ci]):
                    ents.append((
                        ci, sci, osc + sh.col_start, osc + sh.col_end,
                        sm.T if use_hat else (sh.m_poly @ sm), sh,
                    ))
                koffs.append((ci, osc, osc + rc))
                osc += rc
            if st.do_sheet_split and len(ents) >= 2:
                if st.sheet_mode == "normal":
                    pgrps = _partition_normal_sheets(
                        np.vstack([e[5].mean_nrm for e in ents]),
                        threshold=cfg.sheet_normal_threshold,
                        max_splits=cfg.max_sheet_splits,
                    )
                else:
                    pgrps = _group_child_sheets_topology(
                        [(e[0], e[5]) for e in ents],
                        child_grid_coords=cl.grid_coords, child_centers=cl.centers,
                        child_box_extent=float(cl.box_extent), pts_p=st.pts_p,
                        nrms_p=st.nrms_p, has_mesh_adj=st.has_mesh_adj,
                        entity_neighbors=st.entity_neighbors,
                        entity_normals=st.entity_normals,
                        has_comp_ids=st.has_comp_ids,
                        crease_cos=cfg.sheet_crease_cos,
                        normal_threshold=cfg.sheet_normal_threshold,
                        max_splits=cfg.max_sheet_splits,
                    )
            else:
                pgrps = [np.arange(len(ents), dtype=np.int64)]
            if use_hat:
                kp = len(pgrps)
                npsp += int(kp > 1)
                qpsc, pshl = np.zeros((osc, kp * n_cor)), []
                for spi, grp in enumerate(pgrps):
                    c0p, c1p = spi * n_cor, (spi + 1) * n_cor
                    for ei in grp:
                        cie, scie, r0e, r1e, me_, _ = ents[int(ei)]
                        qpsc[r0e:r1e, c0p:c1p] = me_
                        c2p[(cie, scie)] = spi
                    pshl.append(_merge_child_sheet_meta(
                        ents, grp, c0p, c1p, np.zeros((0, 0)), dim,
                        st.entity_neighbors, st.straddling_entities,
                    ))
            else:
                mul = len(pgrps) > 1
                npsp += int(mul)
                pshl, qpp, cc_ = [], [], 0
                for spi, grp in enumerate(pgrps):
                    rl, hb = [], []
                    for ei in grp:
                        cie, scie, r0e, r1e, me_, _ = ents[int(ei)]
                        c2p[(cie, scie)] = spi
                        rl.extend(range(r0e, r1e))
                        hb.append(me_)
                    hg = np.vstack(hb) if hb else np.zeros((0, st.n_poly))
                    qg = _rank_revealing_orthonormal_basis(hg, tol=cfg.basis_tol)
                    rg = int(qg.shape[1])
                    if mul and rg == 0:
                        continue
                    qpp.append((rl, qg))
                    pshl.append(_merge_child_sheet_meta(
                        ents, grp, cc_, cc_ + rg, qg.T @ hg, dim,
                        st.entity_neighbors, st.straddling_entities,
                    ))
                    cc_ += rg
                qpsc, kp = _assemble_block_q(osc, qpp, mul, cc_), len(pshl)
            nxt_sh.append(pshl)
            pmk, pkc[kp] = max(pmk, kp), pkc.get(kp, 0) + 1
            rpsc = int(qpsc.shape[1])
            rp = rpsc * nc
            pscrk[p], prk[p] = rpsc, rp
            pqb.append((kids, qpsc))
            ski, ja = psk[p], pja[p]
            sp = int(ski.size)
            psk_c[p] = sp
            pscl.append(pc_pts[p][ski] if sp > 0 else np.zeros((0, dim)))
            mp_, msp_ = np.zeros((rpsc, sp)), np.zeros((rpsc, sp), dtype=dt)
            dp_ = np.zeros((dim, rpsc, sp), dtype=dt)
            vmp_ = np.zeros((nc, rp, sp)) if pvm is not None else None
            vmsp_ = np.zeros((nc, rp, sp)) if pvms is not None else None
            crp_ = np.zeros((dim, rp, sp), dtype=dt) if pcr is not None else None
            r1p_ = np.zeros((st.r1_n_comp, rp)) if pr1 is not None else None
            soff, kjl = 0, []
            for c, r0, r1 in koffs:
                sc_, rc = int(pskc[c]), r1 - r0
                qpc, jc = qpsc[r0:r1, :], ja[soff : soff + sc_, :]
                kjl.append((c, jc))
                mp_ += qpc.T @ pm[c, :rc, :sc_] @ jc
                msp_ += qpc.T @ pms[c, :rc, :sc_] @ jc
                for a in range(dim):
                    dp_[a] += qpc.T @ pd[c, a, :rc, :sc_] @ jc
                    if crp_ is not None and pcr is not None:
                        crp_[a] += qpc.T @ pcr[c, a, :rc, :sc_] @ jc
                if (
                    vmp_ is not None and vmsp_ is not None
                    and pvm is not None and pvms is not None
                ):
                    qpcv, rcv = np.kron(qpc, st.eye_comp), rc * nc
                    for ci in range(nc):
                        vmp_[ci] += qpcv.T @ pvm[c, ci, :rcv, :sc_] @ jc
                        vmsp_[ci] += qpcv.T @ pvms[c, ci, :rcv, :sc_] @ jc
                if r1p_ is not None and pr1 is not None:
                    r1p_ += pr1[c, :, : rc * nc] @ (
                        qpc if nc == 1 else np.kron(qpc, st.eye_comp)
                    )
                soff += sc_
            pjb.append(kjl)
            pml.append(mp_)
            pmsl.append(msp_)
            pdl.append(dp_)
            if vmp_ is not None and vmsp_ is not None:
                pvml.append(vmp_)
                pvmsl.append(vmsp_)
            if crp_ is not None:
                pcrl.append(crp_)
            if r1p_ is not None:
                pr1l.append(r1p_)
        st.all_level_sheets.append(nxt_sh)
        st.child_to_parent_sheet.append(c2p)
        st.n_split_per_level.append(npsp)
        st.max_sheets_per_level.append(pmk)
        st.sheet_counts_per_level.append(dict(sorted(pkc.items())))
        rpp, rscpp, spp = (
            max(1, int(np.max(prk))), max(1, int(np.max(pscrk))),
            max(1, int(np.max(psk_c))),
        )
        t_m = np.zeros((nc_, rpp, st.r_pad_list[lev - 1]))
        j_m = np.zeros((nc_, spp, st.s_pad_list[lev - 1]))
        scp, mpa = np.zeros((np_, spp, dim)), np.zeros((np_, rscpp, spp))
        mpsa, dpa = (
            np.zeros((np_, rscpp, spp), dt),
            np.zeros((np_, dim, rscpp, spp), dt),
        )
        vmp = (
            np.zeros((np_, nc, rpp, spp))
            if st.vec_mono_levels is not None else None
        )
        vmsp = (
            np.zeros((np_, nc, rpp, spp))
            if st.vec_mono_src_levels is not None else None
        )
        cpa = (
            np.zeros((np_, dim, rpp, spp), dt)
            if st.curl_levels is not None else None
        )
        r1pa = (
            np.zeros((np_, st.r1_n_comp, rpp)) if st.r1_levels is not None else None
        )
        for p in range(np_):
            kids, qpsc = pqb[p]
            rp, rpsc, sp, osc = int(prk[p]), int(pscrk[p]), int(psk_c[p]), 0
            for c in kids:
                ci, rcsc, rc = int(c), int(cscrk[int(c)]), int(crk[int(c)])
                qb_ = qpsc[osc : osc + rcsc, :]
                t_m[ci, :rp, :rc] = qb_.T if nc == 1 else np.kron(qb_.T, st.eye_comp)
                osc += rcsc
            for cid, jc in pjb[p]:
                j_m[cid, :sp, : int(jc.shape[0])] = jc.T
            scp[p, :sp, :], mpa[p, :rpsc, :sp] = pscl[p], pml[p]
            mpsa[p, :rpsc, :sp], dpa[p, :, :rpsc, :sp] = pmsl[p], pdl[p]
            if vmp is not None and vmsp is not None:
                vmp[p, :, :rp, :sp], vmsp[p, :, :rp, :sp] = pvml[p], pvmsl[p]
            if cpa is not None:
                cpa[p, :, :rp, :sp] = pcrl[p]
            if r1pa is not None:
                r1pa[p, :, :rp] = pr1l[p]
        for lst, val in (
            (st.r_pad_list, rpp), (st.r_sc_pad_list, rscpp), (st.s_pad_list, spp),
            (st.ranks_list, prk), (st.sc_ranks_list, pscrk),
            (st.skel_counts_list, psk_c), (st.skel_coords_levels, scp),
            (st.mono_levels, mpa), (st.mono_src_levels, mpsa), (st.dip_levels, dpa),
            (st.transfer_levels, t_m), (st.skel_j_levels, j_m),
        ):
            lst.append(val)
        for lst, val in (
            (st.vec_mono_levels, vmp), (st.vec_mono_src_levels, vmsp),
            (st.curl_levels, cpa), (st.r1_levels, r1pa),
        ):
            if lst is not None and val is not None:
                lst.append(val)
        cur_sh = nxt_sh

    n_eff = tree.n_levels
    cd = _trilinear_corner_offsets(dim) if use_hat else None
    for lev in range(tree.n_levels):
        if use_hat:
            assert cd is not None
            tlv = tree.levels[lev]
            va = (tlv.grid_coords[:, None, :] + cd[None, :, :]).reshape(-1, dim)
            dl = int(np.unique(
                _unique_grid_vertex_keys(va, int(1 << (tlv.tree_depth + 1)) + 2)
            ).size)
        else:
            dl = int(np.sum(st.ranks_list[lev]))
        if dl <= st.eff_bot_cap and (lev + 1) >= cfg.min_coarse_levels:
            n_eff = lev + 1
            break
    if n_eff < tree.n_levels:
        elv = list(tree.levels[:n_eff])
        last = elv[-1]
        nm: dict[int, set[int]] = {b: set() for b in range(last.n_boxes)}
        for ti, si in zip(last.list1_tgt, last.list1_src, strict=True):
            nm[int(ti)].add(int(si))
        l2_p = [
            (b, nb) for b in range(last.n_boxes)
            for nb in range(last.n_boxes) if nb not in nm[b]
        ]
        elv[-1] = BoxTreeLevel(
            level=last.level, tree_depth=last.tree_depth, box_extent=last.box_extent,
            grid_coords=last.grid_coords, centers=last.centers, parent_of=None,
            child_orthants=None, children_ptr=last.children_ptr,
            children_ids=last.children_ids, list1_tgt=last.list1_tgt,
            list1_src=last.list1_src,
            list2_tgt=np.asarray([p[0] for p in l2_p], np.int64),
            list2_src=np.asarray([p[1] for p in l2_p], np.int64),
        )
        tree = OccupiedBoxTree(
            dim=tree.dim, root_center=tree.root_center, root_extent=tree.root_extent,
            n_nodes=tree.n_nodes, leaf_depth=tree.leaf_depth, perm=tree.perm,
            inv_perm=tree.inv_perm, leaf_starts=tree.leaf_starts,
            leaf_ends=tree.leaf_ends, levels=tuple(elv),
        )

    hvc, hbv, hem, hemt, hpv, hrv = [], [], [], [], [], []
    hp0 = hr0 = None
    if use_hat:
        pfr, pfc, pfv = [], [], []
        if st.do_sheet_split:
            hvc, hbv, hem, hemt, hpv, hrv, hv0 = (
                _build_sheet_split_trilinear_hat_topology(
                    tree, n_eff, level_sheets=st.all_level_sheets[:n_eff],
                    child_to_parent_sheet=(
                        st.child_to_parent_sheet[: max(n_eff - 1, 0)]
                    ),
                    r_pad_list=st.r_pad_list[:n_eff], sheet_mode=st.sheet_mode,
                    pts_p=st.pts_p, nrms_p=st.nrms_p, has_mesh_adj=st.has_mesh_adj,
                    entity_neighbors=st.entity_neighbors,
                    entity_normals=st.entity_normals, has_comp_ids=st.has_comp_ids,
                    crease_cos=cfg.sheet_crease_cos,
                    normal_threshold=cfg.sheet_normal_threshold,
                )
            )
            for b in range(st.n_leaves):
                s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
                if s1 <= s0:
                    continue
                for si in range(len(st.all_level_sheets[0][b])):
                    sq = st.leaf_q_list[b][:, si * n_cor : (si + 1) * n_cor]
                    nz = np.nonzero(np.any(sq != 0.0, axis=1))[0]
                    if nz.size == 0:
                        continue
                    vs = np.array(
                        [hv0[(b, si, ci)] for ci in range(n_cor)], np.int32,
                    )
                    pfr.append(np.repeat((s0 + nz).astype(np.int32), n_cor))
                    pfc.append(np.tile(vs, int(nz.size)))
                    pfv.append(sq[nz].ravel())
        else:
            hvc, hbv, hem, hemt, hpv, hrv = _build_trilinear_hat_topology(
                tree, n_eff,
            )
            for b in range(st.n_leaves):
                s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
                if s1 > s0:
                    pfr.append(np.repeat(np.arange(s0, s1, dtype=np.int32), n_cor))
                    pfc.append(np.tile(hbv[0][b].astype(np.int32), s1 - s0))
                    pfv.append(st.leaf_q_list[b].ravel())
        hp0 = sps.csr_matrix(
            (np.concatenate(pfv), (np.concatenate(pfr), np.concatenate(pfc))),
            shape=(int(st.pts.shape[0]), int(hvc[0].shape[0])),
        )
        hr0 = hp0.T.tocsr()
    st.__dict__.update(
        basis_ms=(time.perf_counter() - st.t_basis0) * 1e3, cur_sheets=cur_sh,
        hat_box_vids=hbv, hat_e_mats=hem, hat_e_mats_t=hemt, hat_p_fine_0=hp0,
        hat_prolong_v=hpv, hat_r_0_fine=hr0, hat_restrict_v=hrv,
        hat_vert_coords=hvc, n_eff_levels=n_eff, tree=tree,
    )


def _stage2_and_3(st: SimpleNamespace) -> None:
    cfg, tree, dt, nc = st.config, st.tree, st.dt, st.n_comp
    tn0 = time.perf_counter()
    l10, ld0, ll1f, c_used = st.leaf_near_builder(
        tree, st.leaf_q_list, st.sqrt_w_p, st.inv_sqrt_w_p, st.r_pad_list[0], dt,
    )
    if st.sym_enforce:
        l10 = _symmetrize_box_pair_blocks(
            tree.levels[0].list1_tgt, tree.levels[0].list1_src, l10,
            in_place=True, use_compiled_c=cfg.use_compiled_c,
            n_threads=cfg.n_threads,
        )
        ld0 = [0.5 * (b + b.T) for b in ld0]
        if ll1f is not None:
            sf: dict[tuple[int, int], np.ndarray] = {}
            for (bt, bs), blk in ll1f.items():
                if bt == bs:
                    sf[(bt, bs)] = 0.5 * (blk + blk.T)
                elif (bs, bt) in ll1f:
                    if bt < bs:
                        avg = 0.5 * (blk + ll1f[(bs, bt)].T)
                        sf[(bt, bs)], sf[(bs, bt)] = avg, avg.T
                else:
                    sf[(bt, bs)] = blk
            ll1f = sf
    if st.use_energy_ortho:
        l10 = _energy_orthonormalize_level(st, 0, l10)
    near_ms, tl20 = (time.perf_counter() - tn0) * 1e3, time.perf_counter()
    l1_lvls, l2_lvls, mf_flags = [l10], [], []
    atp: np.ndarray | None = None
    if st.exact_galerkin_matrix is not None and cfg.list2_mode == "exact_galerkin":
        dp = _dof_perm(tree, nc)
        ap = st.exact_galerkin_matrix[np.ix_(dp, dp)].astype(dt, copy=False)
        swd = st.sqrt_w_p if nc == 1 else np.repeat(st.sqrt_w_p, nc)
        iswd = st.inv_sqrt_w_p if nc == 1 else np.repeat(st.inv_sqrt_w_p, nc)
        am = (swd[:, None] * ap) * iswd[None, :] if cfg.use_weight_scaling else ap
        atp = 0.5 * (am + am.T) if st.sym_enforce else am
    f2q: list[list[np.ndarray]] | None = None
    bni: list[list[np.ndarray]] = st.box_node_idx
    if atp is not None:
        f2q = [st.leaf_q_list]
        bni = [[
            np.arange(nc * int(tree.leaf_starts[b]), nc * int(tree.leaf_ends[b]))
            for b in range(st.n_leaves)
        ]]
    lib_u = _get_mg_compiled_lib() if cfg.use_compiled_c else None
    for lev in range(st.n_eff_levels):
        tl = tree.levels[lev]
        if lev > 0:
            cl, tm = tree.levels[lev - 1], st.transfer_levels[lev]
            pof = cl.parent_of
            rp, npb = st.r_pad_list[lev], int(tl.n_boxes)
            pl1 = np.zeros((tl.n_list1_pairs, rp, rp), dtype=dt)
            pk = tl.list1_tgt.astype(np.int64) * npb + tl.list1_src.astype(np.int64)
            po = np.argsort(pk)
            ps = pk[po]

            def _acc(
                cti: np.ndarray, csi: np.ndarray, cbi: np.ndarray, *,
                _pof: np.ndarray = pof, _nb: int = npb, _po: np.ndarray = po,
                _ps: np.ndarray = ps, _nl1: int = int(tl.n_list1_pairs),
                _tm: np.ndarray = tm, _pl1: np.ndarray = pl1,
            ) -> None:
                if cti.size == 0:
                    return
                cpk = _pof[cti].astype(np.int64) * _nb + _pof[csi].astype(np.int64)
                pi = _po[np.searchsorted(_ps, cpk)]
                if lib_u is not None:
                    _galerkin_upward_compiled(
                        cti, csi, cbi, pi, _tm, _pl1, _nl1, int(cfg.n_threads),
                    )
                else:
                    np.add.at(
                        _pl1, pi,
                        np.matmul(
                            np.matmul(_tm[cti], cbi), np.swapaxes(_tm[csi], -1, -2),
                        ),
                    )

            _acc(cl.list1_tgt, cl.list1_src, l1_lvls[lev - 1])
            if mf_flags[lev - 1]:
                rcm = int(st.r_pad_list[lev - 1])
                chp = max(1, 8_000_000 // max(1, rcm * rcm * 8))
                for k0 in range(0, int(cl.list2_tgt.size), chp):
                    ct_ = cl.list2_tgt[k0 : k0 + chp]
                    cs_ = cl.list2_src[k0 : k0 + chp]
                    _acc(ct_, cs_, _eval_vec_l2_at_level(st, lev - 1, ct_, cs_))
            else:
                _acc(cl.list2_tgt, cl.list2_src, l2_lvls[lev - 1])
            if st.sym_enforce:
                pl1 = _symmetrize_box_pair_blocks(
                    tl.list1_tgt, tl.list1_src, pl1, in_place=True,
                    use_compiled_c=cfg.use_compiled_c, n_threads=cfg.n_threads,
                )
            if st.use_energy_ortho:
                pl1 = _energy_orthonormalize_level(st, lev, pl1)
                tm = st.transfer_levels[lev]
            l1_lvls.append(pl1)
            if f2q is not None:
                pq, pi_ = f2q[lev - 1], bni[lev - 1]
                cp_, ci_ = tl.children_ptr, tl.children_ids
                cql, cil = [], []
                for p in range(tl.n_boxes):
                    kids = ci_[int(cp_[p]) : int(cp_[p + 1])]
                    rp_ = int(st.ranks_list[lev][p])
                    cil.append(np.concatenate([pi_[int(c)] for c in kids]))
                    cql.append(np.vstack([
                        pq[int(c)] @ tm[
                            int(c), :rp_, : int(st.ranks_list[lev - 1][int(c)])
                        ].T
                        for c in kids
                    ]))
                f2q.append(cql)
                bni.append(cil)
        mf = False
        if atp is not None and f2q is not None:
            rc_ = st.r_pad_list[lev]
            l2b = np.zeros((tl.n_list2_pairs, rc_, rc_), dtype=dt)
            cq, ci_ = f2q[lev], bni[lev]
            for kp in range(tl.n_list2_pairs):
                bt, bs = int(tl.list2_tgt[kp]), int(tl.list2_src[kp])
                qt, qs = cq[bt], cq[bs]
                l2b[kp, : qt.shape[1], : qs.shape[1]] = (
                    qt.T @ atp[np.ix_(ci_[bt], ci_[bs])] @ qs
                )
        elif st.is_vec:
            rcv = st.r_pad_list[lev]
            if (lev < st.n_eff_levels - 1
                    and int(tl.n_list2_pairs) * rcv * rcv * 8 > 8_000_000
                    and tl.n_list2_pairs > 0):
                l2b, mf = np.zeros((0, rcv, rcv), dtype=dt), True
            else:
                l2b = _eval_vec_l2_at_level(st, lev, tl.list2_tgt, tl.list2_src)
        else:
            l2b = _eval_list2_blocks_batched(
                st.skel_coords_levels[lev], st.mono_levels[lev],
                st.mono_src_levels[lev], st.dip_levels[lev], tl.list2_tgt,
                tl.list2_src, st.spec, complex(st.beta), complex(st.gamma), dt,
                hypersingular_curl_m=(
                    None if st.curl_levels is None else st.curl_levels[lev]
                ),
                rank1_vec_levels=(
                    None if st.r1_levels is None else st.r1_levels[lev]
                ),
                rank1_alpha=st.rank1_stab_alpha,
                use_compiled_c=cfg.use_compiled_c, n_threads=cfg.n_threads,
            )
        if st.sym_enforce and not mf:
            l2b = _symmetrize_box_pair_blocks(
                tl.list2_tgt, tl.list2_src, l2b, in_place=True,
                use_compiled_c=cfg.use_compiled_c, n_threads=cfg.n_threads,
            )
        l2_lvls.append(l2b)
        mf_flags.append(mf)
    st.__dict__.update(
        a_tilde_perm=atp, box_node_idx=bni, compiled_c_used=c_used,
        fine_to_lev_q=f2q, leaf_d0_blocks=ld0, leaf_l1_fine=ll1f,
        list1_blocks_0=l10, list1_blocks_levels=l1_lvls,
        list2_blocks_levels=l2_lvls, list2_ms=(time.perf_counter() - tl20) * 1e3,
        mf_vec_l2_flags=mf_flags, near_ms=near_ms, t_sm0=time.perf_counter(),
    )


