# SPDX-License-Identifier: MIT
"""Unified scalar, matrix, vector, and hypersingular OctreeBIEMultigrid factories."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np
from scipy import sparse as sps

from volumential.fmm._bie_common.dispatch import as_f64, as_i32, as_i64
from volumential.fmm._omg_bie_kernels import (
    load_omg_bie_aot_helpers as _get_mg_compiled_lib,
)
from volumential.fmm.compressed_bbq import CompressedBBQOperator, CompressedBlock
from volumential.fmm.octree_bie_multigrid.kernels import (
    _SCALAR_FAMILY_CODES,
    _aniso_inv_and_pref,
    _batched_bounded_skeleton_id,
    _build_reverse_pair_map,
    build_occupied_box_tree,
    eval_multigrid_dl_kernel,
    eval_multigrid_sl_kernel,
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
    _slender_bottom_box_guard,
)
from volumential.kernels.special_functions import (
    total_degree_multi_indices as _total_degree_multi_indices,
)
from volumential.tree.occupied import OccupiedBoxTree


def _cumsum_offs(sizes: np.ndarray) -> np.ndarray:
    offs = np.zeros(int(sizes.size), dtype=np.int64)
    if sizes.size > 1:
        np.cumsum(sizes[:-1], out=offs[1:])
    return offs


def _perm_csr(mat: Any, perm: np.ndarray) -> sps.csr_matrix:
    out: Any = mat.tocsr()[perm][:, perm].tocsr()
    out.sort_indices()
    return out


def _build_sized_tree(
    pts: np.ndarray, spec: MultigridKernelSpec, cfg: OctreeMultigridConfig, *,
    n_comp: int = 1, slender_guard: bool = True,
) -> tuple[OccupiedBoxTree, float, int]:
    dim = spec.dim
    mp = len(_total_degree_multi_indices(dim, cfg.poly_degree))
    if cfg.basis == "trilinear_hat" and n_comp == 1:
        er = 1 << dim
    else:
        se = (
            cfg.poly_degree + 1 if dim == 2
            else (cfg.poly_degree + 1) * (cfg.poly_degree + 2) // 2
        )
        er = n_comp * max(2 if dim == 2 else 3, min(mp, se))
    bc = max(4, (cfg.max_bottom_dofs * n_comp) // er)
    mb, eb = (
        _slender_bottom_box_guard(pts, cfg, bc)
        if slender_guard else (bc, int(cfg.max_bottom_dofs))
    )
    if n_comp > 1:
        eb = max(eb, n_comp * int(cfg.max_bottom_dofs))
    t0 = time.perf_counter()
    tr = build_occupied_box_tree(
        pts, spec, max_leaf_nodes=cfg.max_leaf_nodes, max_bottom_boxes=mb,
        max_tree_depth=cfg.max_tree_depth, leaf_depth=cfg.leaf_depth,
        min_coarse_levels=cfg.min_coarse_levels,
    )
    return tr, (time.perf_counter() - t0) * 1e3, eb


def _elem_node_maps(
    element_offsets: np.ndarray, n_nodes: int,
) -> tuple[np.ndarray, np.ndarray]:
    eo = np.asarray(element_offsets, dtype=np.int64)
    ne, nl = np.empty(n_nodes, np.int64), np.empty(n_nodes, np.int64)
    for e in range(int(eo.size - 1)):
        e0, e1 = int(eo[e]), int(eo[e + 1])
        ne[e0:e1], nl[e0:e1] = e, np.arange(e1 - e0, dtype=np.int64)
    return ne, nl


def _pack_leaf_q_flat(
    q_list: Sequence[np.ndarray], *, stride: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nl = len(q_list)
    qo, lr = np.zeros(nl, np.int64), np.zeros(nl, np.int64)
    parts, pos = [], 0
    for b, qb in enumerate(q_list):
        qs = as_f64(qb[0::stride, 0::stride] if stride > 1 else qb)
        qo[b], lr[b] = pos, int(qb.shape[1])
        parts.append(qs.ravel())
        pos += int(qs.size)
    return (np.concatenate(parts) if parts else np.zeros(1)), qo, lr


def _alloc_diag_and_fine(
    l0: Any, lns: np.ndarray, dtu: np.dtype[Any], nfl1: bool, *,
    stream_limit: int = 0,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, bool, np.ndarray,
]:
    do = _cumsum_offs(lns * lns)
    df = np.zeros(max(1, int(np.sum(lns * lns))), dtype=dtu)
    psz = (lns[l0.list1_tgt] * lns[l0.list1_src]).astype(np.int64)
    fo = ff = None
    stream = False
    if nfl1:
        if stream_limit > 0 and int(np.sum(psz)) * 8 > stream_limit:
            stream = True
        else:
            fo, ff = _cumsum_offs(psz), np.zeros(max(1, int(np.sum(psz))), dtu)
    return do, df, fo, ff, stream, psz


def _unpack_leaf_diag_and_fine(
    df: np.ndarray, do: np.ndarray, lns: np.ndarray,
    ff: np.ndarray | None, fo: np.ndarray | None,
    lt: np.ndarray, ls: np.ndarray,
) -> tuple[list[np.ndarray], dict[tuple[int, int], np.ndarray] | None]:
    d0 = [
        df[int(do[b]) : int(do[b]) + int(lns[b]) ** 2].reshape(
            int(lns[b]), int(lns[b]),
        ).copy()
        for b in range(int(lns.size))
    ]
    if ff is None or fo is None:
        return d0, None
    fl1 = {
        (int(lt[k]), int(ls[k])): ff[
            int(fo[k]) : int(fo[k]) + int(lns[int(lt[k])]) * int(lns[int(ls[k])])
        ].reshape(int(lns[int(lt[k])]), int(lns[int(ls[k])]))
        for k in range(int(lt.size))
    }
    return d0, fl1


def _need_fine_l1(cfg: OctreeMultigridConfig, *, is_vec: bool = False) -> bool:
    return (is_vec or cfg.basis != "trilinear_hat") and cfg.smoother in (
        "overlapping_schwarz", "list1_strong_coupling", "sym_gauss_seidel",
    )


def _cast_coeff(c: complex, dt: np.dtype[Any]) -> Any:
    return c if np.issubdtype(dt, np.complexfloating) else float(c.real)


def _eval_smooth_scalar_pair(
    xt: np.ndarray, xs: np.ndarray, ns: np.ndarray, ws: np.ndarray,
    spec: MultigridKernelSpec, beta_c: complex, gamma_c: complex,
    dt_use: np.dtype[Any],
) -> np.ndarray:
    mat = np.zeros((xt.shape[0], xs.shape[0]), dtype=dt_use)
    if abs(beta_c) > 0.0:
        mat += _cast_coeff(beta_c, dt_use) * (
            eval_multigrid_dl_kernel(xt, xs, ns, spec) * ws[None, :]
        )
    if abs(gamma_c) > 0.0:
        mat += _cast_coeff(gamma_c, dt_use) * (
            eval_multigrid_sl_kernel(xt, xs, spec) * ws[None, :]
        )
    return mat


def _project_leaf_list1_python(
    tr: OccupiedBoxTree, q_list: list[np.ndarray], r_pad: int,
    dt_use: np.dtype[Any], need_fl1: bool,
    eval_pair: Callable[[int, int], np.ndarray],
) -> tuple[
    np.ndarray, list[np.ndarray], dict[tuple[int, int], np.ndarray] | None, bool,
]:
    l0 = tr.levels[0]
    l1 = np.zeros((l0.n_list1_pairs, r_pad, r_pad), dtype=dt_use)
    d0 = [np.zeros((0, 0), dtype=dt_use) for _ in range(l0.n_boxes)]
    fl1: dict[tuple[int, int], np.ndarray] | None = {} if need_fl1 else None
    for kp in range(l0.n_list1_pairs):
        bt, bs = int(l0.list1_tgt[kp]), int(l0.list1_src[kp])
        ms = eval_pair(bt, bs)
        if bt == bs:
            d0[bt] = ms
        if fl1 is not None:
            fl1[(bt, bs)] = ms
        qt, qs = q_list[bt], q_list[bs]
        l1[kp, : qt.shape[1], : qs.shape[1]] = qt.T @ ms @ qs
    return l1, d0, fl1, False


def _build_delta_csr_from_elements(
    pts: np.ndarray, nrms: np.ndarray, wts: np.ndarray, spec: MultigridKernelSpec,
    beta_c: complex, gamma_c: complex, eo: np.ndarray,
    self_blocks: Sequence[np.ndarray],
    near_blocks: dict[tuple[int, int], np.ndarray],
    perm: np.ndarray, dt_use: np.dtype[Any],
) -> sps.csr_matrix | None:
    ne = int(eo.size - 1)
    if ne <= 0:
        return None
    dr, dc, dv = [], [], []
    pairs = [(et, et, self_blocks[et]) for et in range(ne)] + [
        (et, es, blk) for (et, es), blk in near_blocks.items()
    ]
    for et, es, blk in pairs:
        a0, a1, b0, b1 = int(eo[et]), int(eo[et + 1]), int(eo[es]), int(eo[es + 1])
        diff = np.asarray(blk, dtype=dt_use) - _eval_smooth_scalar_pair(
            pts[a0:a1], pts[b0:b1], nrms[b0:b1], wts[b0:b1], spec,
            beta_c, gamma_c, dt_use,
        )
        rr, cc = np.meshgrid(
            np.arange(a0, a1, dtype=np.int32), np.arange(b0, b1, dtype=np.int32),
            indexing="ij",
        )
        dr.append(rr.ravel())
        dc.append(cc.ravel())
        dv.append(diff.ravel())
    return _perm_csr(
        sps.coo_matrix(
            (np.concatenate(dv), (np.concatenate(dr), np.concatenate(dc))),
            shape=(pts.shape[0], pts.shape[0]), dtype=dt_use,
        ),
        perm,
    )


def build_from_compressed_bbq(
    cls: Any, *, alpha: complex | float = -0.5,
    op_dl: CompressedBBQOperator | None = None, beta: complex | float = 1.0,
    op_sl: CompressedBBQOperator | None = None, gamma: complex | float = 0.0,
    config: OctreeMultigridConfig | None = None,
    fine_matvec: Callable[[np.ndarray], np.ndarray] | None = None,
    surface_component_ids: np.ndarray | None = None,
) -> Any:
    """Build :class:`OctreeBIEMultigrid` from a compressed BBQ operator."""
    ref = op_dl if op_dl is not None else op_sl
    if ref is None:
        raise ValueError("At least one of op_dl or op_sl must be provided")
    if ref.config.windowed_dmk:
        raise ValueError(
            "OctreeBIEMultigrid requires direct-G_full mode (windowed_dmk=False)"
        )
    if ref.spec.is_stokeslet:
        raise ValueError("OctreeBIEMultigrid supports scalar kernels only for BBQ")
    cfg, surf = OctreeMultigridConfig() if config is None else config, ref.surface
    fam: Any = ref.spec.family
    spec = MultigridKernelSpec(family=fam, dim=3, param=float(ref.spec.param))
    ac = complex(alpha)
    bc = complex(beta) if op_dl is not None else 0.0j
    gc = complex(gamma) if op_sl is not None else 0.0j
    ic = bool(spec.is_complex or ac.imag or bc.imag or gc.imag)
    tr, t_ms, eb = _build_sized_tree(surf.nodes, spec, cfg)
    ops_c: list[tuple[Any, complex]] = [
        (oc, c) for oc, c in ((op_dl, bc), (op_sl, gc))
        if oc is not None and abs(c) > 0
    ]
    nmaps: list[dict[tuple[int, int], list[CompressedBlock]]] = []
    for oc, _ in ops_c:
        g: dict[tuple[int, int], list[CompressedBlock]] = {}
        for blk in oc.near_blocks:
            if blk.rank > 0:
                g.setdefault(
                    (int(blk.target_patch), int(blk.source_patch)), [],
                ).append(blk)
        nmaps.append(g)
    nb, pts, nrms, wts, nfl1 = (
        surf.n_b, surf.nodes, surf.normals, surf.quad_weights, _need_fine_l1(cfg),
    )

    def _bln(
        tr_: OccupiedBoxTree, q_list: list[np.ndarray], sw_p: np.ndarray,
        isw_p: np.ndarray, r_pad: int, dt_u: np.dtype[Any],
    ) -> tuple[
        np.ndarray, list[np.ndarray], dict[tuple[int, int], np.ndarray] | None, bool,
    ]:
        bgrps = [
            [(int(p), np.nonzero(pi == p)[0], li[pi == p]) for p in np.unique(pi)]
            for b in range(tr_.levels[0].n_boxes)
            for oi in [tr_.perm[int(tr_.leaf_starts[b]) : int(tr_.leaf_ends[b])]]
            for pi, li in [(oi // nb, oi % nb)]
        ]
        cache: dict[tuple[int, int, int], np.ndarray] = {}

        def _gn(
            oi: int, blks: Sequence[CompressedBlock], pt: int, ps: int,
        ) -> np.ndarray:
            if (oi, pt, ps) not in cache:
                arr = np.zeros((nb, nb), dtype=dt_u)
                for blk in blks:
                    u = blk.u_factor.astype(dt_u, copy=False)
                    if blk.is_dense_active or blk.v_factor is None:
                        arr[np.ix_(blk.row_idx, blk.col_idx)] += u
                    else:
                        v = blk.v_factor.astype(dt_u, copy=False)
                        if blk.skel_rows is not None and blk.rest_rows is not None:
                            arr[np.ix_(blk.skel_rows, blk.col_idx)] += v
                            if len(blk.rest_rows) > 0:
                                arr[np.ix_(blk.rest_rows, blk.col_idx)] += u @ v
                        else:
                            arr[np.ix_(blk.row_idx, blk.col_idx)] += u @ v
                cache[(oi, pt, ps)] = arr
            return cache[(oi, pt, ps)]

        def _ep(bt: int, bs: int) -> np.ndarray:
            a0, a1 = int(tr_.leaf_starts[bt]), int(tr_.leaf_ends[bt])
            b0, b1 = int(tr_.leaf_starts[bs]), int(tr_.leaf_ends[bs])
            ot, os_, gt, gs = tr_.perm[a0:a1], tr_.perm[b0:b1], bgrps[bt], bgrps[bs]
            hs = any(
                pt != ps and all((pt, ps) not in nm for nm in nmaps)
                for pt, _, _ in gt for ps, _, _ in gs
            )
            mat = (
                _eval_smooth_scalar_pair(
                    pts[ot], pts[os_], nrms[os_], wts[os_], spec, bc, gc, dt_u,
                )
                if hs else np.zeros((ot.size, os_.size), dtype=dt_u)
            )
            for pt, bp, pl in gt:
                for ps, sp_, sl in gs:
                    if pt == ps:
                        mat[np.ix_(bp, sp_)] = sum(
                            (_cast_coeff(c, dt_u) * oc.self_blocks[pt][
                                np.ix_(pl, sl)].astype(dt_u, copy=False)
                             for oc, c in ops_c),
                            np.zeros((bp.size, sp_.size), dtype=dt_u),
                        )
                    else:
                        isn, sub = False, np.zeros((bp.size, sp_.size), dtype=dt_u)
                        for oi, ((_, c), nm) in enumerate(
                            zip(ops_c, nmaps, strict=True),
                        ):
                            bks = nm.get((pt, ps))
                            if bks:
                                isn = True
                                sub += _cast_coeff(c, dt_u) * _gn(
                                    oi, bks, pt, ps,
                                )[np.ix_(pl, sl)]
                        if isn:
                            mat[np.ix_(bp, sp_)] = sub
            if bt == bs:
                np.fill_diagonal(mat, mat.diagonal() + _cast_coeff(ac, dt_u))
            return (sw_p[a0:a1, None] * mat) * isw_p[None, b0:b1] if (
                cfg.use_weight_scaling
            ) else mat

        return _project_leaf_list1_python(tr_, q_list, r_pad, dt_u, nfl1, _ep)

    return cls._assemble_from_leaf_near_blocks(
        nodes=pts, normals=nrms, weights=wts, spec=spec, alpha=ac, beta=bc, gamma=gc,
        config=cfg, tree=tr, t_tree_ms=t_ms, leaf_near_builder=_bln, is_complex=ic,
        fine_matvec=fine_matvec, eff_max_bottom_dofs=eb,
        node_elem=np.arange(pts.shape[0], dtype=np.int64) // nb,
        element_neighbors=surf.touching_neighbors,
        surface_component_ids=surface_component_ids,
    )


def build_from_element_operator(
    cls: Any, *, nodes: np.ndarray, normals: np.ndarray, weights: np.ndarray,
    spec: MultigridKernelSpec, alpha: complex | float, beta: complex | float,
    gamma: complex | float, element_offsets: np.ndarray,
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
    ac, bc, gc = complex(alpha), complex(beta), complex(gamma)
    ic = bool(spec.is_complex or ac.imag or bc.imag or gc.imag)
    pts, nrms, wts = as_f64(nodes), as_f64(normals), as_f64(weights)
    eo = np.asarray(element_offsets, dtype=np.int64)
    ne, nl = _elem_node_maps(eo, pts.shape[0])
    tr, t_ms, eb = _build_sized_tree(pts, spec, cfg)
    nfl1, st = _need_fine_l1(cfg), {}

    def _ep(bt: int, bs: int) -> np.ndarray:
        a0, a1 = int(tr.leaf_starts[bt]), int(tr.leaf_ends[bt])
        b0, b1 = int(tr.leaf_starts[bs]), int(tr.leaf_ends[bs])
        ot, os_, dtu = tr.perm[a0:a1], tr.perm[b0:b1], st["dt"]
        mat = _eval_smooth_scalar_pair(
            pts[ot], pts[os_], nrms[os_], wts[os_], spec, bc, gc, dtu,
        )
        dp = st.get("dp")
        if dp is not None:
            mat += dp[a0:a1, b0:b1].toarray().astype(dtu, copy=False)
        else:
            for et, bp, el in st["bg"][bt]:
                for es, sp_, sl in st["bg"][bs]:
                    be = self_blocks[et] if et == es else near_blocks.get((et, es))
                    if be is not None:
                        mat[np.ix_(bp, sp_)] = be[np.ix_(el, sl)].astype(
                            dtu, copy=False,
                        )
        if bt == bs:
            np.fill_diagonal(mat, mat.diagonal() + _cast_coeff(ac, dtu))
        return (st["sw"][a0:a1, None] * mat) * st["isw"][None, b0:b1] if (
            cfg.use_weight_scaling
        ) else mat

    def _bln(
        tr_: OccupiedBoxTree, q_list: list[np.ndarray], sw_p: np.ndarray,
        isw_p: np.ndarray, r_pad: int, dtu: np.dtype[Any],
    ) -> tuple[
        np.ndarray, list[np.ndarray], dict[tuple[int, int], np.ndarray] | None, bool,
    ]:
        l0 = tr_.levels[0]
        dp = (
            _perm_csr(delta_near_bsr, tr_.perm)
            if delta_near_bsr is not None else None
        )
        st.update(dp=dp, sw=sw_p, isw=isw_p, dt=dtu)
        lib = (
            _get_mg_compiled_lib()
            if (cfg.use_compiled_c and spec.family in _SCALAR_FAMILY_CODES)
            else None
        )
        if lib is not None:
            if dp is None:
                dp = _build_delta_csr_from_elements(
                    pts, nrms, wts, spec, bc, gc, eo, self_blocks, near_blocks,
                    tr_.perm, dtu,
                )
                st["dp"] = dp
            qf, qo, lr = _pack_leaf_q_flat(q_list)
            lns = tr_.leaf_ends - tr_.leaf_starts
            do, df, fo, ff, _, _ = _alloc_diag_and_fine(l0, lns, dtu, nfl1)
            ai, ap = (
                _aniso_inv_and_pref(spec)
                if spec.family == "anisotropic_diffusion" else (None, 0.0)
            )
            l1 = np.zeros((l0.n_list1_pairs, r_pad, r_pad), dtype=dtu)
            rc = lib.mg_project_leaf_list1(
                int(spec.dim), int(_SCALAR_FAMILY_CODES[spec.family]),
                float(spec.param), _cast_coeff(ac, dtu), _cast_coeff(bc, dtu),
                _cast_coeff(gc, dtu), int(cfg.use_weight_scaling),
                _mg_arr_f64(None if ai is None else ai.ravel()), float(ap),
                int(l0.n_list1_pairs), int(r_pad), _mg_arr_i64(l0.list1_tgt),
                _mg_arr_i64(l0.list1_src), _mg_arr_i64(tr_.leaf_starts),
                _mg_arr_i64(tr_.leaf_ends), as_f64(pts[tr_.perm]), 1,
                as_f64(nrms[tr_.perm]), _mg_arr_f64(wts[tr_.perm]),
                _mg_arr_f64(sw_p), _mg_arr_f64(isw_p), qf, qo, lr,
                int(dp is not None), _mg_arr_i32(None if dp is None else dp.indptr),
                _mg_arr_i32(None if dp is None else dp.indices),
                np.ascontiguousarray(dp.data, dtu) if dp is not None
                else np.zeros(1, dtu),
                1, do, df, int(nfl1), _mg_arr_i64(fo),
                ff if ff is not None else np.zeros(1, dtu), l1, int(cfg.n_threads),
            )
            if rc == 0:
                d0c, f1c = _unpack_leaf_diag_and_fine(
                    df, do, lns, ff, fo, l0.list1_tgt, l0.list1_src,
                )
                return l1, d0c, f1c, True
        if dp is None:
            st["bg"] = [
                [(int(e), np.nonzero(ei == e)[0], li[ei == e])
                 for e in np.unique(ei)]
                for b in range(l0.n_boxes)
                for oi in [tr_.perm[int(tr_.leaf_starts[b]) : int(tr_.leaf_ends[b])]]
                for ei, li in [(ne[oi], nl[oi])]
            ]
        return _project_leaf_list1_python(tr_, q_list, r_pad, dtu, nfl1, _ep)

    return cls._assemble_from_leaf_near_blocks(
        nodes=pts, normals=nrms, weights=wts, spec=spec, alpha=ac, beta=bc, gamma=gc,
        config=cfg, tree=tr, t_tree_ms=t_ms, leaf_near_builder=_bln, is_complex=ic,
        fine_matvec=fine_matvec, leaf_far_pair_eval=_ep, eff_max_bottom_dofs=eb,
        node_elem=ne if element_neighbors is not None else None,
        element_neighbors=element_neighbors,
        surface_component_ids=surface_component_ids,
    )


def build_from_matrix(
    cls: Any, matrix: np.ndarray, *, nodes: np.ndarray,
    normals: np.ndarray | None = None, weights: np.ndarray | None = None,
    spec: MultigridKernelSpec | None = None, alpha: complex | float = 1.0,
    beta: complex | float = 1.0, gamma: complex | float = 0.0,
    config: OctreeMultigridConfig | None = None,
    r_rcip_blocks: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
    element_offsets: np.ndarray | None = None,
    element_neighbors: Sequence[Sequence[int]] | None = None,
    node_neighbors: Sequence[Sequence[int]] | None = None,
    surface_component_ids: np.ndarray | None = None,
) -> Any:
    """Build :class:`OctreeBIEMultigrid` from an explicit 2D/3D BIE matrix."""
    mat, pts = np.asarray(matrix), as_f64(nodes)
    n = int(pts.shape[0])
    dim: Literal[2, 3] = 2 if pts.shape[1] == 2 else 3
    ks = MultigridKernelSpec(family="laplace", dim=dim) if spec is None else spec
    nc = ks.n_components
    if mat.shape != (nc * n, nc * n):
        raise ValueError(f"matrix shape {mat.shape} != ({nc * n}, {nc * n})")
    wts = np.ones(n) if weights is None else as_f64(weights)
    cfg = OctreeMultigridConfig() if config is None else config
    ic = bool(np.iscomplexobj(mat) or ks.is_complex)
    tr, t_ms, eb = _build_sized_tree(pts, ks, cfg, n_comp=nc, slender_guard=False)
    rlb, rc_x = None, False
    if r_rcip_blocks is not None:
        if nc > 1:
            raise ValueError("r_rcip_blocks is supported for scalar PDEs only")
        n2l = np.empty(n, dtype=np.int64)
        for b in range(tr.levels[0].n_boxes):
            n2l[tr.perm[int(tr.leaf_starts[b]) : int(tr.leaf_ends[b])]] = b
        rc_x = any(np.unique(n2l[ix]).size > 1 for ix, _ in r_rcip_blocks)
        if not rc_x:
            rf = np.eye(n, dtype=np.complex128 if ic else np.float64)
            for ix, br in r_rcip_blocks:
                rf[np.ix_(ix, ix)] = br
            rlb = [
                rf[np.ix_(ib, ib)]
                for b in range(tr.levels[0].n_boxes)
                for ib in [tr.perm[int(tr.leaf_starts[b]) : int(tr.leaf_ends[b])]]
            ]
    ex_l2 = cfg.list2_mode == "exact_galerkin" or rc_x
    nfl1 = _need_fine_l1(cfg, is_vec=(nc > 1))

    def _bln(
        tr_: OccupiedBoxTree, q_list: list[np.ndarray], sw_p: np.ndarray,
        isw_p: np.ndarray, r_pad: int, dtu: np.dtype[Any],
    ) -> tuple[
        np.ndarray, list[np.ndarray], dict[tuple[int, int], np.ndarray] | None, bool,
    ]:
        dp = (
            tr_.perm if nc == 1
            else (nc * tr_.perm[:, None] + np.arange(nc, dtype=np.int64)).ravel()
        )
        swd, iswd = (
            (sw_p, isw_p) if nc == 1 else (np.repeat(sw_p, nc), np.repeat(isw_p, nc))
        )

        def _ep(bt: int, bs: int) -> np.ndarray:
            a0, a1 = nc * int(tr_.leaf_starts[bt]), nc * int(tr_.leaf_ends[bt])
            b0, b1 = nc * int(tr_.leaf_starts[bs]), nc * int(tr_.leaf_ends[bs])
            sub = mat[np.ix_(dp[a0:a1], dp[b0:b1])].astype(dtu, copy=False)
            return (swd[a0:a1, None] * sub) * iswd[None, b0:b1] if (
                cfg.use_weight_scaling
            ) else sub

        return _project_leaf_list1_python(tr_, q_list, r_pad, dtu, nfl1, _ep)

    return cls._assemble_from_leaf_near_blocks(
        nodes=pts, normals=normals, weights=wts, spec=ks, alpha=alpha, beta=beta,
        gamma=gamma, config=cfg, tree=tr, t_tree_ms=t_ms, leaf_near_builder=_bln,
        is_complex=ic, r_rcip_leaf_blocks=rlb,
        exact_galerkin_matrix=mat if ex_l2 else None, fine_matvec=lambda v: mat @ v,
        eff_max_bottom_dofs=eb if nc > 1 else None,
        node_elem=(
            _elem_node_maps(element_offsets, n)[0]
            if (element_offsets is not None and element_neighbors is not None)
            else None
        ),
        element_neighbors=element_neighbors, node_neighbors=node_neighbors,
        surface_component_ids=surface_component_ids,
    )


def _stream_vec_pair_norms(
    lib_c: Any, tr: OccupiedBoxTree, dp_csr: sps.csr_matrix,
    pts_p: np.ndarray, nrms_p: np.ndarray, wts_p: np.ndarray,
    sw_p: np.ndarray, isw_p: np.ndarray, lns_d: np.ndarray, psz: np.ndarray, *,
    d: int, vfc: int, mu: float, nu: float, alpha: float, beta: float,
    gamma: float, cfg: OctreeMultigridConfig,
) -> np.ndarray:
    l0 = tr.levels[0]
    nl1, pn = l0.n_list1_pairs, np.zeros(l0.n_list1_pairs, np.float64)
    nm = 0 if cfg.strong_coupling_norm == "frobenius" else 1
    swd, iswd, ks = np.repeat(sw_p, d), np.repeat(isw_p, d), 0
    while ks < nl1:
        ke, acc = ks, 0
        while ke < nl1:
            sk = int(psz[ke])
            if acc > 0 and (acc + sk) * 8 > 16 * 1024 * 1024:
                break
            acc, ke = acc + sk, ke + 1
        nch = ke - ks
        ct, cs, csz = (
            as_i64(l0.list1_tgt[ks:ke]), as_i64(l0.list1_src[ks:ke]), psz[ks:ke],
        )
        co, cf = _cumsum_offs(csz), np.empty(max(1, int(np.sum(csz))), np.float64)
        lib_c.mg_eval_vec_leaf_pairs_f64(
            vfc, mu, nu, float(beta), float(gamma), int(cfg.use_weight_scaling),
            0, 0.0, nch, ct, cs, _mg_arr_i64(tr.leaf_starts),
            _mg_arr_i64(tr.leaf_ends), pts_p, nrms_p, wts_p, _mg_arr_f64(sw_p),
            _mg_arr_f64(isw_p), _mg_arr_f64(None), d * int(pts_p.shape[0]), co, cf,
            int(cfg.n_threads), dim=d,
        )
        for ci in range(nch):
            bt, bs = int(ct[ci]), int(cs[ci])
            nt, ns, o0 = int(lns_d[bt]), int(lns_d[bs]), int(co[ci])
            bv = cf[o0 : o0 + nt * ns].reshape(nt, ns)
            a0, a1 = d * int(tr.leaf_starts[bt]), d * int(tr.leaf_ends[bt])
            b0, b1 = d * int(tr.leaf_starts[bs]), d * int(tr.leaf_ends[bs])
            ds = dp_csr[a0:a1, b0:b1]
            if ds.nnz > 0:
                da = ds.toarray()
                bv += (
                    swd[a0:a1, None] * da * iswd[None, b0:b1]
                    if cfg.use_weight_scaling else da
                )
            if bt == bs and abs(alpha) > 0.0:
                np.fill_diagonal(bv, bv.diagonal() + float(alpha))
        cn = np.zeros(nch, np.float64)
        lib_c.mg_compute_block_norms_f64(
            nch, as_i64(lns_d[ct]), as_i64(lns_d[cs]), co, cf, nm, cn,
            int(cfg.n_threads),
        )
        pn[ks:ke], ks = cn, ke
    return pn


def build_from_vector_element_operator(
    cls: Any, *, nodes: np.ndarray, normals: np.ndarray, weights: np.ndarray,
    spec: MultigridKernelSpec, alpha: float, beta: float, gamma: float,
    element_offsets: np.ndarray, self_blocks: Sequence[np.ndarray],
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
    pts, nrms, wts = as_f64(nodes), as_f64(normals), as_f64(weights)
    nn, d = int(pts.shape[0]), spec.dim
    ne, _ = _elem_node_maps(element_offsets, nn)
    tr, t_ms, eb = _build_sized_tree(pts, spec, cfg, n_comp=d)
    nfl1 = _need_fine_l1(cfg, is_vec=True)
    vfc = 0 if spec.family == "stokes" else 1
    mu = float(spec.viscosity if spec.family == "stokes" else spec.shear_modulus)
    nu, r1a = float(spec.poisson_ratio), float(rank1_normal_alpha)
    r1u = (
        np.atleast_2d(as_f64(rank1_normal_vecs))
        if (rank1_normal_vecs is not None and abs(r1a) > 0.0)
        else ((nrms * wts[:, None]).reshape(1, d * nn) if abs(r1a) > 0.0 else None)
    )
    ucr1 = r1u is not None and r1u.shape[0] == 1 and rank1_normal_vecs is None
    r1_unw = (
        r1u / np.repeat(np.maximum(wts, 1e-30), d)[None, :]
        if (r1u is not None and abs(r1a) > 0.0) else None
    )
    vpst: dict[str, Any] = {}

    def _evp(bt: int, bs: int) -> np.ndarray:
        a0, a1 = int(tr.leaf_starts[bt]), int(tr.leaf_ends[bt])
        b0, b1 = int(tr.leaf_starts[bs]), int(tr.leaf_ends[bs])
        ot, os_ = tr.perm[a0:a1], tr.perm[b0:b1]
        st_ = np.zeros((ot.size, os_.size, d, d))
        if abs(beta) > 0.0:
            st_ += float(beta) * eval_multigrid_vec_dl_kernel(
                pts[ot], pts[os_], nrms[os_], spec,
            ) * wts[None, os_, None, None]
        if abs(gamma) > 0.0:
            st_ += float(gamma) * eval_multigrid_vec_sl_kernel(
                pts[ot], pts[os_], spec,
            ) * wts[None, os_, None, None]
        mat = st_.transpose(0, 2, 1, 3).reshape(d * ot.size, d * os_.size)
        dc, r1p = vpst.get("dp"), vpst.get("r1p")
        if dc is not None:
            mat += dc[d * a0 : d * a1, d * b0 : d * b1].toarray()
        if r1p is not None and abs(r1a) > 0.0:
            vt = r1p[:, d * a0 : d * a1] / np.maximum(
                np.repeat(wts[ot], d)[None, :], 1e-30,
            )
            mat += r1a * (vt.T @ r1p[:, d * b0 : d * b1])
        if bt == bs:
            np.fill_diagonal(mat, mat.diagonal() + float(alpha))
        if cfg.use_weight_scaling:
            mat = (
                np.repeat(vpst["sw"][a0:a1], d)[:, None] * mat
                * np.repeat(vpst["isw"][b0:b1], d)[None, :]
            )
        return mat

    def _bln(
        tr_: OccupiedBoxTree, q_list: list[np.ndarray], sw_p: np.ndarray,
        isw_p: np.ndarray, r_pad: int, dtu: np.dtype[Any],
    ) -> tuple[
        np.ndarray, list[np.ndarray], dict[tuple[int, int], np.ndarray] | None, bool,
    ]:
        l0 = tr_.levels[0]
        dp_idx = as_i64(
            (d * tr_.perm[:, None] + np.arange(d, dtype=np.int64)).ravel()
        )
        dp = (
            _perm_csr(delta_near_bsr, dp_idx)
            if delta_near_bsr is not None else None
        )
        vpst.update(
            dp=dp, sw=sw_p, isw=isw_p,
            r1p=None if r1u is None else r1u[:, dp_idx], pn=None,
        )
        lib = (
            _get_mg_compiled_lib() if (cfg.use_compiled_c and dp is not None)
            else None
        )
        if lib is not None and dp is not None:
            pp, np_, wp = (
                as_f64(pts[tr_.perm]), as_f64(nrms[tr_.perm]), as_f64(wts[tr_.perm]),
            )
            qf, qo, lr = _pack_leaf_q_flat(q_list, stride=d)
            lnsd = d * (tr_.leaf_ends - tr_.leaf_starts)
            sl = (
                16 * 1024 * 1024 if cfg.smoother == "list1_strong_coupling" else 0
            )
            do, df, fo, ff, stream, psz = _alloc_diag_and_fine(
                l0, lnsd, np.dtype(np.float64), nfl1, stream_limit=sl,
            )
            l1 = np.zeros((l0.n_list1_pairs, r_pad, r_pad))
            rc = lib.mg_project_vec_leaf_list1_f64(
                vfc, mu, nu, float(alpha), float(beta), float(gamma),
                float(r1a if ucr1 else 0.0), int(cfg.use_weight_scaling),
                int(l0.n_list1_pairs), int(r_pad), _mg_arr_i64(l0.list1_tgt),
                _mg_arr_i64(l0.list1_src), _mg_arr_i64(tr_.leaf_starts),
                _mg_arr_i64(tr_.leaf_ends), pp, np_, wp, _mg_arr_f64(sw_p),
                _mg_arr_f64(isw_p), qf, qo, lr, 1, _mg_arr_i32(dp.indptr),
                _mg_arr_i32(dp.indices), _mg_arr_f64(dp.data), 1, do, df,
                int(nfl1 and not stream), _mg_arr_i64(fo), _mg_arr_f64(ff), l1,
                int(cfg.n_threads), dim=d,
            )
            if rc == 0:
                d0c, f1c = _unpack_leaf_diag_and_fine(
                    df, do, lnsd, ff, fo, l0.list1_tgt, l0.list1_src,
                )
                if stream:
                    vpst["pn"] = _stream_vec_pair_norms(
                        lib, tr_, dp, pp, np_, wp, sw_p, isw_p, lnsd, psz, d=d,
                        vfc=vfc, mu=mu, nu=nu, alpha=alpha, beta=beta, gamma=gamma,
                        cfg=cfg,
                    )
                if r1_unw is not None and not ucr1 and abs(r1a) > 0.0:
                    swd, wd = np.repeat(sw_p, d), np.repeat(wts[tr_.perm], d)
                    r1up = r1_unw[:, dp_idx]
                    rt_l, rs_l, rqt, rqs = [], [], [], []
                    for b in range(l0.n_boxes):
                        a0, a1 = (
                            d * int(tr_.leaf_starts[b]), d * int(tr_.leaf_ends[b]),
                        )
                        vt = (
                            r1up[:, a0:a1] * swd[None, a0:a1]
                            if cfg.use_weight_scaling else r1up[:, a0:a1]
                        )
                        vs = (
                            vt if cfg.use_weight_scaling
                            else r1up[:, a0:a1] * wd[None, a0:a1]
                        )
                        rt_l.append(vt)
                        rs_l.append(vs)
                        rqt.append(vt @ q_list[b])
                        rqs.append(vs @ q_list[b])
                        d0c[b] = d0c[b] + r1a * (vt.T @ vs)
                    for kp in range(l0.n_list1_pairs):
                        bt, bs = int(l0.list1_tgt[kp]), int(l0.list1_src[kp])
                        l1[kp, : q_list[bt].shape[1], : q_list[bs].shape[1]] += (
                            r1a * (rqt[bt].T @ rqs[bs])
                        )
                        if f1c is not None:
                            f1c[(bt, bs)] = f1c[(bt, bs)] + r1a * (
                                rt_l[bt].T @ rs_l[bs]
                            )
                return l1, d0c, f1c, True
        return _project_leaf_list1_python(tr_, q_list, r_pad, dtu, nfl1, _evp)

    return cls._assemble_from_leaf_near_blocks(
        nodes=pts, normals=nrms, weights=wts, spec=spec, alpha=float(alpha),
        beta=float(beta), gamma=float(gamma), config=cfg, tree=tr, t_tree_ms=t_ms,
        leaf_near_builder=_bln, is_complex=False, fine_matvec=fine_matvec,
        rank1_stab_vec=r1_unw, rank1_stab_alpha=r1a, leaf_far_pair_eval=_evp,
        leaf_pair_norms_getter=lambda: vpst.get("pn"), eff_max_bottom_dofs=eb,
        node_elem=ne if element_neighbors is not None else None,
        element_neighbors=element_neighbors,
        surface_component_ids=surface_component_ids,
    )


def _pack_stab_blocks(
    nl: int, s_vecs: np.ndarray, tr: OccupiedBoxTree,
    q_list: list[np.ndarray] | None,
) -> tuple[np.ndarray | None, np.ndarray]:
    offs, parts, pos = np.zeros(nl, np.int64), [], 0
    for b in range(nl):
        offs[b] = pos
        sl = tr.perm[int(tr.leaf_starts[b]) : int(tr.leaf_ends[b])]
        arr = as_f64(
            s_vecs[:, sl] if q_list is None else (s_vecs[:, sl] @ q_list[b])
        )
        parts.append(arr.ravel())
        pos += int(arr.size)
    return (np.concatenate(parts) if parts else None), offs


def build_hypersingular_multigrid(
    self: Any, config: OctreeMultigridConfig | None = None,
) -> Any:
    """Build an :class:`OctreeBIEMultigrid` preconditioner for :math:`N`."""
    from volumential.fmm.octree_bie_multigrid.multigrid import OctreeBIEMultigrid

    base_cfg = OctreeMultigridConfig() if config is None else config
    cfg = OctreeMultigridConfig(
        **{**base_cfg.__dict__, "use_weight_scaling": False,
           "symmetrize_operator": True}
    )
    tr, t_ms, _ = _build_sized_tree(
        self.dof_nodes, self.spec, cfg, slender_guard=False,
    )
    c_csc, qn, d_csr, s_vecs, stab_a = (
        self._curl_csc, self.quad_nodes, self.delta_near_csr,
        self.stab_vecs, self.stab_alpha,
    )
    nfl1, nl_t = _need_fine_l1(cfg), int(tr.levels[0].n_boxes)
    lib_h = (
        _get_mg_compiled_lib()
        if (cfg.use_compiled_c and not nfl1 and nl_t > 0) else None
    )
    leaf_q_idx: list[np.ndarray] = []
    leaf_c_sub: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    c_pack: tuple[np.ndarray, ...] | None = None
    if lib_h is not None:
        c_ips = [as_i32(c_csc[a].indptr) for a in range(3)]
        c_ixs = [as_i32(c_csc[a].indices) for a in range(3)]
        c_dts = [as_f64(c_csc[a].data) for a in range(3)]
        same = int(
            np.array_equal(c_ips[0], c_ips[1]) and np.array_equal(c_ips[0], c_ips[2])
            and np.array_equal(c_ixs[0], c_ixs[1])
            and np.array_equal(c_ixs[0], c_ixs[2])
        )
        aqc, nzc = np.zeros(nl_t, np.int64), np.zeros(nl_t, np.int64)
        d64, d32, df64 = np.zeros(1, np.int64), np.zeros(1, np.int32), np.zeros(1)
        ca = (
            same, nl_t, _mg_arr_i64(tr.leaf_starts), _mg_arr_i64(tr.leaf_ends),
            _mg_arr_i64(tr.perm), _mg_arr_i32(c_ips[0]), _mg_arr_i32(c_ixs[0]),
            _mg_arr_f64(c_dts[0]), _mg_arr_i32(c_ips[1]), _mg_arr_i32(c_ixs[1]),
            _mg_arr_f64(c_dts[1]), _mg_arr_i32(c_ips[2]), _mg_arr_i32(c_ixs[2]),
            _mg_arr_f64(c_dts[2]),
        )
        lib_h.mg_extract_leaf_curl_csr_f64(
            0, *ca, aqc, d64, nzc, d64, d64, d64, d32, df64, df64, df64,
            int(cfg.n_threads),
        )
        aqe, nze = np.cumsum(aqc, dtype=np.int64), np.cumsum(nzc, dtype=np.int64)
        aqs, nzs, taq, tnz = aqe - aqc, nze - nzc, int(aqe[-1]), int(nze[-1])
        aqg, crc = np.empty(max(1, taq), np.int64), np.zeros(max(1, taq), np.int64)
        cci, cvs = np.empty(max(1, tnz), np.int32), [
            np.empty(max(1, tnz)) for _ in range(3)
        ]
        if tnz > 0:
            lib_h.mg_extract_leaf_curl_csr_f64(
                1, *ca, aqs, aqe, nzs, nze, aqg, crc, cci, cvs[0], cvs[1], cvs[2],
                int(cfg.n_threads),
            )
        crp = np.zeros(taq + 1, np.int64)
        if taq > 0:
            np.cumsum(crc[:taq], out=crp[1:])
        aqx = as_f64(qn[aqg[:taq]]) if taq > 0 else np.zeros((1, 3))
        c_pack = (aqs, aqe, aqx, crp, cci, cvs[0], cvs[1], cvs[2])
        leaf_q_idx = [aqg[int(aqs[b]) : int(aqe[b])] for b in range(nl_t)]
    else:
        for b in range(nl_t):
            ob = tr.perm[int(tr.leaf_starts[b]) : int(tr.leaf_ends[b])]
            subs = [c_csc[a][:, ob].tocsc() for a in range(3)]
            aq = np.unique(np.concatenate([s.indices for s in subs]))
            leaf_q_idx.append(aq)
            leaf_c_sub.append((
                subs[0][aq, :].toarray() if aq.size > 0 else np.zeros((0, ob.size)),
                subs[1][aq, :].toarray() if aq.size > 0 else np.zeros((0, ob.size)),
                subs[2][aq, :].toarray() if aq.size > 0 else np.zeros((0, ob.size)),
            ))

    cp_cache: dict[str, tuple[Any, ...]] = {}

    def _cproj(q_list: list[np.ndarray]) -> tuple[np.ndarray, ...]:
        assert lib_h is not None and c_pack is not None
        qt, hit = tuple(q_list), cp_cache.get("cur")
        if hit is not None and len(hit[0]) == len(qt) and all(
            a is b for a, b in zip(hit[0], qt, strict=True)
        ):
            return hit[1:]
        aqs, aqe, _, crp, cci, cv0, cv1, cv2 = c_pack
        qf, qo, lr = _pack_leaf_q_flat(q_list)
        cpsz = (aqe - aqs) * lr
        cpo, tot = _cumsum_offs(cpsz), max(1, int(np.sum(cpsz)))
        cp0, cp1, cp2 = np.empty(tot), np.empty(tot), np.empty(tot)
        lib_h.mg_leaf_curl_spmm_f64(
            len(q_list), aqs, aqe, crp, cci, cv0, cv1, cv2, lr, qo, qf, cpo,
            cp0, cp1, cp2, int(cfg.n_threads),
        )
        res = (lr, qo, qf, cpo, cp0, cp1, cp2)
        cp_cache["cur"] = (qt, *res)
        return res

    def _bcurl(
        tr_: OccupiedBoxTree, q_list: list[np.ndarray],
        s_idx_i: tuple[tuple[int, ...], ...], s_deg_i: int, sk_tol: float,
    ) -> tuple[np.ndarray, list[np.ndarray], float]:
        nb_ = tr_.levels[0].n_boxes
        rp = max(1, max((int(q.shape[1]) for q in q_list), default=1))
        if c_pack is not None:
            aqs, aqe, aqx = c_pack[:3]
            xb = [
                aqx[int(aqs[b]) : int(aqe[b])] if int(aqe[b]) > int(aqs[b])
                else np.zeros((0, 3)) for b in range(nb_)
            ]
        else:
            xb = [
                qn[leaf_q_idx[b]] if leaf_q_idx[b].size > 0 else np.zeros((0, 3))
                for b in range(nb_)
            ]
        skq, cjl, mj = _batched_bounded_skeleton_id(
            xb, s_idx_i, s_deg_i, tol=sk_tol, max_entry=2.0,
            max_rank=len(s_idx_i), use_compiled_c=cfg.use_compiled_c,
            n_threads=cfg.n_threads,
        )
        csc = [
            as_f64(xb[b][skq[b]]) if skq[b].size > 0 else np.zeros((0, 3))
            for b in range(nb_)
        ]
        sp = max(1, max((int(s.shape[0]) for s in csc), default=1))
        c0 = np.zeros((nb_, 3, rp, sp))
        if c_pack is not None and lib_h is not None:
            lr, _, _, cpo, cp0, cp1, cp2 = _cproj(q_list)
            aqs, aqe = c_pack[0], c_pack[1]
            for b in range(nb_):
                jq = cjl[b]
                sb, rb, naq = int(jq.shape[1]), int(lr[b]), int(aqe[b] - aqs[b])
                if sb > 0 and rb > 0 and naq > 0:
                    o0 = int(cpo[b])
                    for a, cpf in enumerate((cp0, cp1, cp2)):
                        c0[b, a, :rb, :sb] = (
                            cpf[o0 : o0 + naq * rb].reshape(naq, rb).T @ jq
                        )
        else:
            for b in range(nb_):
                jq = cjl[b]
                sb = int(jq.shape[1])
                if sb > 0:
                    qb = q_list[b]
                    for a, cas in enumerate(leaf_c_sub[b]):
                        c0[b, a, : qb.shape[1], :sb] = (cas @ qb).T @ jq
        return c0, csc, mj

    def _eval_hyp_pair(
        tr_: OccupiedBoxTree, bt: int, bs: int, dp_csr: sps.csr_matrix | None,
    ) -> np.ndarray:
        a0, a1 = int(tr_.leaf_starts[bt]), int(tr_.leaf_ends[bt])
        b0, b1 = int(tr_.leaf_starts[bs]), int(tr_.leaf_ends[bs])
        mat = (
            dp_csr[a0:a1, b0:b1].toarray() if dp_csr is not None
            else np.zeros((a1 - a0, b1 - b0))
        )
        at, as_ = leaf_q_idx[bt], leaf_q_idx[bs]
        if at.size > 0 and as_.size > 0:
            g = eval_multigrid_sl_kernel(qn[at], qn[as_], self.spec)
            if leaf_c_sub:
                for a in range(3):
                    mat += leaf_c_sub[bt][a].T @ g @ leaf_c_sub[bs][a]
            else:
                assert c_pack is not None
                aqs, aqe, _, crp, cci, cv0, cv1, cv2 = c_pack

                def _lc(b: int) -> tuple[sps.csr_matrix, ...]:
                    q0, q1 = int(aqs[b]), int(aqe[b])
                    p0, p1 = int(crp[q0]), int(crp[q1])
                    ipl = (crp[q0 : q1 + 1] - p0).astype(np.int32)
                    sh = (q1 - q0, int(tr_.leaf_ends[b] - tr_.leaf_starts[b]))
                    return tuple(
                        sps.csr_matrix((cv[p0:p1], cci[p0:p1], ipl), shape=sh)
                        for cv in (cv0, cv1, cv2)
                    )

                ct, cs = _lc(bt), _lc(bs)
                for a in range(3):
                    mat += ct[a].T @ (g @ cs[a].toarray())
        if stab_a != 0.0:
            mat += stab_a * (
                s_vecs[:, tr_.perm[a0:a1]].T @ s_vecs[:, tr_.perm[b0:b1]]
            )
        return 0.5 * (mat + mat.T) if (dp_csr is not None and bt == bs) else mat

    def _bln(
        tr_: OccupiedBoxTree, q_list: list[np.ndarray], _sw: np.ndarray,
        _isw: np.ndarray, r_pad: int, dtu: np.dtype[Any],
    ) -> tuple[
        np.ndarray, list[np.ndarray], dict[tuple[int, int], np.ndarray] | None, bool,
    ]:
        l0, dp = tr_.levels[0], _perm_csr(d_csr, tr_.perm)
        nl_ = l0.n_boxes
        if lib_h is not None and c_pack is not None and nl_ > 0:
            aqs, aqe, aqx, crp, cci, cv0, cv1, cv2 = c_pack
            lr, qo, qf, cpo, cp0, cp1, cp2 = _cproj(q_list)
            r1n = int(s_vecs.shape[0]) if stab_a != 0.0 else 0
            svpf, svpo = (
                _pack_stab_blocks(nl_, s_vecs, tr_, q_list)
                if r1n > 0 else (None, np.zeros(nl_, np.int64))
            )
            dip, dix, ddt = as_i32(dp.indptr), as_i32(dp.indices), as_f64(dp.data)
            l1 = np.zeros((l0.n_list1_pairs, r_pad, r_pad))
            l1t, l1s = as_i64(l0.list1_tgt), as_i64(l0.list1_src)
            rev = _build_reverse_pair_map(l1t, l1s)
            lib_h.mg_project_maue_leaf_list1_f64(
                int(l0.n_list1_pairs), int(r_pad), l1t, l1s, int(rev is not None),
                _mg_arr_i64(rev), lr, _mg_arr_i64(tr_.leaf_starts),
                _mg_arr_i64(tr_.leaf_ends), aqs, aqe, aqx, cpo, cp0, cp1, cp2,
                int(dp.nnz > 0), dip, dix, ddt, qf, qo, r1n, float(stab_a),
                _mg_arr_f64(svpf), svpo, l1, int(cfg.n_threads),
            )
            if cfg.basis == "trilinear_hat" and cfg.smoother in (
                "damped_jacobi", "sym_gauss_seidel",
            ):
                d0c = [np.zeros((0, 0)) for _ in range(nl_)]
            else:
                lns = tr_.leaf_ends - tr_.leaf_starts
                do, df, _, _, _, _ = _alloc_diag_and_fine(
                    l0, lns, np.dtype(np.float64), False,
                )
                svlf, svlo = (
                    _pack_stab_blocks(nl_, s_vecs, tr_, None)
                    if r1n > 0 else (None, np.zeros(nl_, np.int64))
                )
                lib_h.mg_project_maue_leaf_diag_sparse_f64(
                    nl_, _mg_arr_i64(tr_.leaf_starts), _mg_arr_i64(tr_.leaf_ends),
                    aqs, aqe, aqx, crp, cci, cv0, cv1, cv2, int(dp.nnz > 0),
                    dip, dix, ddt, r1n, float(stab_a), _mg_arr_f64(svlf), svlo,
                    do, df, int(cfg.n_threads),
                )
                d0c = _unpack_leaf_diag_and_fine(
                    df, do, lns, None, None, l1t, l1s,
                )[0]
            return l1, d0c, None, True
        return _project_leaf_list1_python(
            tr_, q_list, r_pad, dtu, nfl1,
            lambda bt, bs: _eval_hyp_pair(tr_, bt, bs, dp),
        )

    npc = (
        _perm_csr(self.near_exact_csr, tr.perm)
        if (cfg.basis == "trilinear_hat"
            and cfg.smoother in ("sym_gauss_seidel", "damped_jacobi"))
        else None
    )
    rr = np.repeat(self.elem_dofs, self.n_loc, axis=1).ravel()
    cc = np.tile(self.elem_dofs, (1, self.n_loc)).ravel()
    od = rr != cc
    adj = sps.csr_matrix(
        (np.ones(int(np.count_nonzero(od)), np.int8), (rr[od], cc[od])),
        shape=(self.n_dofs, self.n_dofs),
    )
    adj.sum_duplicates()
    adj.sort_indices()
    dnbrs = tuple(
        tuple(adj.indices[int(adj.indptr[i]) : int(adj.indptr[i + 1])].tolist())
        for i in range(self.n_dofs)
    )
    return OctreeBIEMultigrid._assemble_from_leaf_near_blocks(
        nodes=self.dof_nodes, normals=self.dof_normals,
        weights=np.maximum(self.mass_vec, 1e-30), spec=self.spec, alpha=0.0,
        beta=0.0, gamma=0.0, config=cfg, tree=tr, t_tree_ms=t_ms,
        leaf_near_builder=_bln, is_complex=False, fine_matvec=self.matvec,
        leaf_hypersingular_curl_builder=_bcurl, rank1_stab_vec=self.stab_vecs,
        rank1_stab_alpha=self.stab_alpha,
        leaf_far_pair_eval=lambda bt, bs: _eval_hyp_pair(tr, bt, bs, None),
        fine_near_csr=npc, node_neighbors=dnbrs,
        surface_component_ids=self.component_labels,
    )
