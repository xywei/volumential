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
from volumential.fmm.octree_bie_multigrid._assembly_basis import (
    _dof_perm,
    _dof_scale,
)
from volumential.fmm.octree_bie_multigrid.kernels import (
    _SCALAR_FAMILY_CODES,
    _aniso_inv_and_pref,
    _batched_bounded_skeleton_id,
    _build_reverse_pair_map,
    _cumsum_offs,
    _eval_smooth_pair,
    _sym,
    build_occupied_box_tree,
    eval_multigrid_sl_kernel,
)
from volumential.fmm.octree_bie_multigrid.types import (
    _VECTOR_MG_FAMILIES,
    MultigridKernelSpec,
    OctreeMultigridConfig,
    _mg_arr_f64,
    _mg_arr_i32,
    _slender_bottom_box_guard,
)
from volumential.kernels.special_functions import (
    total_degree_multi_indices as _total_degree_multi_indices,
)
from volumential.tree.occupied import OccupiedBoxTree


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
    qo, lr, parts, pos = np.zeros(nl, np.int64), np.zeros(nl, np.int64), [], 0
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
        ).copy() for b in range(int(lns.size))
    ]
    if ff is None or fo is None:
        return d0, None
    return d0, {
        (int(lt[k]), int(ls[k])): ff[
            int(fo[k]) : int(fo[k]) + int(lns[int(lt[k])]) * int(lns[int(ls[k])])
        ].reshape(int(lns[int(lt[k])]), int(lns[int(ls[k])]))
        for k in range(int(lt.size))
    }


def _need_fine_l1(cfg: OctreeMultigridConfig, *, is_vec: bool = False) -> bool:
    return (is_vec or cfg.basis != "trilinear_hat") and cfg.smoother in (
        "overlapping_schwarz", "list1_strong_coupling", "sym_gauss_seidel",
    )


def _cast_coeff(c: complex, dt: np.dtype[Any]) -> Any:
    return c if np.issubdtype(dt, np.complexfloating) else float(c.real)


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
    for et, es, blk in (
        *((e, e, self_blocks[e]) for e in range(ne)),
        *((et, es, blk) for (et, es), blk in near_blocks.items()),
    ):
        a0, a1, b0, b1 = int(eo[et]), int(eo[et + 1]), int(eo[es]), int(eo[es + 1])
        diff = np.asarray(blk, dtype=dt_use) - _eval_smooth_pair(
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
                _eval_smooth_pair(
                    pts[ot], pts[os_], nrms[os_], wts[os_], spec, bc, gc, dt_u,
                ) if hs else np.zeros((ot.size, os_.size), dtype=dt_u)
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
        lib_c.call(
            "eval_vec_leaf_pairs", n_threads=cfg.n_threads, dim=d, vec_family=vfc,
            mu=mu, nu=nu, beta=float(beta), gamma=float(gamma),
            use_weight_scaling=int(cfg.use_weight_scaling), r1_n_comp=0,
            r1_alpha=0.0, pair_tgt=ct, pair_src=cs,
            leaf_starts=as_i64(tr.leaf_starts), leaf_ends=as_i64(tr.leaf_ends),
            xyz_p=pts_p, nrm_p=nrms_p, w_p=wts_p, sw_p=as_f64(sw_p),
            isw_p=as_f64(isw_p), r1_vecs_p=_mg_arr_f64(None),
            n_fine_dofs=d * int(pts_p.shape[0]), out_offsets=co, out_flat=cf,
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
        lib_c.norms(
            as_i64(lns_d[ct]), as_i64(lns_d[cs]), co, cf, nm, cn, int(cfg.n_threads),
        )
        pn[ks:ke], ks = cn, ke
    return pn


def _apply_multi_r1_c(
    tr_: OccupiedBoxTree, q_list: list[np.ndarray], r1_unw: np.ndarray,
    dp_idx: np.ndarray, sw_p: np.ndarray, wp: np.ndarray, nc: int, r1a: float,
    use_ws: bool, d0c: list[np.ndarray], l1: np.ndarray,
    f1c: dict[tuple[int, int], np.ndarray] | None,
) -> None:
    l0 = tr_.levels[0]
    swd, wd, r1up = np.repeat(sw_p, nc), np.repeat(wp, nc), r1_unw[:, dp_idx]
    rt_l, rs_l, rqt, rqs = [], [], [], []
    for b in range(l0.n_boxes):
        a0, a1 = nc * int(tr_.leaf_starts[b]), nc * int(tr_.leaf_ends[b])
        vt = r1up[:, a0:a1] * swd[None, a0:a1] if use_ws else r1up[:, a0:a1]
        vs = vt if use_ws else r1up[:, a0:a1] * wd[None, a0:a1]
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
            f1c[(bt, bs)] = f1c[(bt, bs)] + r1a * (rt_l[bt].T @ rs_l[bs])


def _build_element_mg(
    cls: Any, *, is_vec: bool, nodes: np.ndarray, normals: np.ndarray,
    weights: np.ndarray, spec: MultigridKernelSpec, alpha: complex | float,
    beta: complex | float, gamma: complex | float, element_offsets: np.ndarray,
    self_blocks: Sequence[np.ndarray],
    near_blocks: dict[tuple[int, int], np.ndarray],
    config: OctreeMultigridConfig | None,
    fine_matvec: Callable[[np.ndarray], np.ndarray] | None,
    delta_near_bsr: sps.bsr_matrix | None,
    element_neighbors: Sequence[Sequence[int]] | None,
    surface_component_ids: np.ndarray | None,
    rank1_normal_alpha: float = 0.0,
    rank1_normal_vecs: np.ndarray | None = None,
) -> Any:
    cfg = OctreeMultigridConfig() if config is None else config
    ac, bc, gc = complex(alpha), complex(beta), complex(gamma)
    ic = (not is_vec) and bool(spec.is_complex or ac.imag or bc.imag or gc.imag)
    pts, nrms, wts = as_f64(nodes), as_f64(normals), as_f64(weights)
    nn, d = int(pts.shape[0]), spec.dim
    nc = d if is_vec else 1
    eo = np.asarray(element_offsets, dtype=np.int64)
    ne, nl = _elem_node_maps(eo, nn)
    tr, t_ms, eb = _build_sized_tree(pts, spec, cfg, n_comp=nc)
    nfl1, r1a = _need_fine_l1(cfg, is_vec=is_vec), (
        float(rank1_normal_alpha) if is_vec else 0.0
    )
    r1u = (
        np.atleast_2d(as_f64(rank1_normal_vecs))
        if (is_vec and rank1_normal_vecs is not None and abs(r1a) > 0.0)
        else ((nrms * wts[:, None]).reshape(1, nc * nn)
              if (is_vec and abs(r1a) > 0.0) else None)
    )
    ucr1 = r1u is not None and r1u.shape[0] == 1 and rank1_normal_vecs is None
    r1_unw = (
        r1u / np.repeat(np.maximum(wts, 1e-30), nc)[None, :]
        if (r1u is not None and abs(r1a) > 0.0) else None
    )
    vfc = (0 if spec.family == "stokes" else 1) if is_vec else 0
    mu = float(
        spec.viscosity if spec.family == "stokes" else spec.shear_modulus
    ) if is_vec else 1.0
    nu = float(spec.poisson_ratio) if is_vec else 0.0
    st: dict[str, Any] = {}

    def _ep(bt: int, bs: int) -> np.ndarray:
        a0, a1 = int(tr.leaf_starts[bt]), int(tr.leaf_ends[bt])
        b0, b1 = int(tr.leaf_starts[bs]), int(tr.leaf_ends[bs])
        ot, os_, dtu = tr.perm[a0:a1], tr.perm[b0:b1], st["dt"]
        mat = _eval_smooth_pair(
            pts[ot], pts[os_], nrms[os_], wts[os_], spec, bc, gc, dtu,
        )
        dp, r1p = st.get("dp"), st.get("r1p")
        if dp is not None:
            mat += dp[nc * a0 : nc * a1, nc * b0 : nc * b1].toarray().astype(
                dtu, copy=False,
            )
        elif not is_vec:
            for et, bp, el in st["bg"][bt]:
                for es, sp_, sl in st["bg"][bs]:
                    be = self_blocks[et] if et == es else near_blocks.get((et, es))
                    if be is not None:
                        mat[np.ix_(bp, sp_)] = be[np.ix_(el, sl)].astype(
                            dtu, copy=False,
                        )
        if r1p is not None and abs(r1a) > 0.0:
            vt = r1p[:, nc * a0 : nc * a1] / np.maximum(
                np.repeat(wts[ot], nc)[None, :], 1e-30,
            )
            mat += r1a * (vt.T @ r1p[:, nc * b0 : nc * b1])
        if bt == bs:
            np.fill_diagonal(mat, mat.diagonal() + _cast_coeff(ac, dtu))
        if cfg.use_weight_scaling:
            mat = (
                _dof_scale(st["sw"][a0:a1], nc)[:, None] * mat
                * _dof_scale(st["isw"][b0:b1], nc)[None, :]
            )
        return mat

    def _bln(
        tr_: OccupiedBoxTree, q_list: list[np.ndarray], sw_p: np.ndarray,
        isw_p: np.ndarray, r_pad: int, dtu: np.dtype[Any],
    ) -> tuple[
        np.ndarray, list[np.ndarray], dict[tuple[int, int], np.ndarray] | None, bool,
    ]:
        l0, dp_idx = tr_.levels[0], _dof_perm(tr_, nc)
        dp = (
            _perm_csr(delta_near_bsr, dp_idx)
            if delta_near_bsr is not None else None
        )
        st.update(
            dp=dp, sw=sw_p, isw=isw_p, dt=dtu,
            r1p=None if r1u is None else r1u[:, dp_idx], pn=None,
        )
        can_c = cfg.use_compiled_c and (
            (dp is not None) if is_vec else (spec.family in _SCALAR_FAMILY_CODES)
        )
        lib = _get_mg_compiled_lib() if can_c else None
        if lib is not None:
            if (not is_vec) and dp is None:
                dp = _build_delta_csr_from_elements(
                    pts, nrms, wts, spec, bc, gc, eo, self_blocks, near_blocks,
                    tr_.perm, dtu,
                )
                st["dp"] = dp
            pp, np_, wp = (
                as_f64(pts[tr_.perm]), as_f64(nrms[tr_.perm]), as_f64(wts[tr_.perm]),
            )
            qf, qo, lr = _pack_leaf_q_flat(q_list, stride=nc)
            lnsd = nc * (tr_.leaf_ends - tr_.leaf_starts)
            sl = (
                16 * 1024 * 1024
                if (is_vec and cfg.smoother == "list1_strong_coupling") else 0
            )
            do, df, fo, ff, stream, psz = _alloc_diag_and_fine(
                l0, lnsd, dtu, nfl1, stream_limit=sl,
            )
            ai, ap = (
                _aniso_inv_and_pref(spec)
                if (not is_vec and spec.family == "anisotropic_diffusion")
                else (None, 0.0)
            )
            l1 = np.zeros((l0.n_list1_pairs, r_pad, r_pad), dtype=dtu)
            lib.proj_l1(
                is_vec=is_vec, dim=d,
                family_code=vfc if is_vec else _SCALAR_FAMILY_CODES[spec.family],
                param=float(spec.param), mu=mu, nu=nu,
                alpha=_cast_coeff(ac, dtu), beta=_cast_coeff(bc, dtu),
                gamma=_cast_coeff(gc, dtu), rank1_alpha=r1a if ucr1 else 0.0,
                use_weight_scaling=cfg.use_weight_scaling, a_inv=ai, aniso_pref=ap,
                list1_tgt=as_i64(l0.list1_tgt), list1_src=as_i64(l0.list1_src),
                leaf_starts=as_i64(tr_.leaf_starts), leaf_ends=as_i64(tr_.leaf_ends),
                xyz_p=pp, nrm_p=np_, w_p=wp, sw_p=as_f64(sw_p), isw_p=as_f64(isw_p),
                q_flat=qf, q_offsets=qo, leaf_ranks=lr,
                d_indptr=_mg_arr_i32(None if dp is None else dp.indptr),
                d_indices=_mg_arr_i32(None if dp is None else dp.indices),
                d_data=(
                    np.ascontiguousarray(dp.data, dtu)
                    if dp is not None else np.zeros(1, dtu)
                ),
                has_delta=(dp is not None), diag_offsets=do, diag_out=df,
                store_fine_l1=(nfl1 and not stream), fine_l1_offsets=fo,
                fine_l1_out=ff, list1_out=l1, n_threads=int(cfg.n_threads),
            )
            d0c, f1c = _unpack_leaf_diag_and_fine(
                df, do, lnsd, ff, fo, l0.list1_tgt, l0.list1_src,
            )
            if stream and dp is not None:
                st["pn"] = _stream_vec_pair_norms(
                    lib, tr_, dp, pp, np_, wp, sw_p, isw_p, lnsd, psz, d=d,
                    vfc=vfc, mu=mu, nu=nu, alpha=float(ac.real), beta=float(bc.real),
                    gamma=float(gc.real), cfg=cfg,
                )
            if r1_unw is not None and not ucr1 and abs(r1a) > 0.0:
                _apply_multi_r1_c(
                    tr_, q_list, r1_unw, dp_idx, sw_p, wp, nc, r1a,
                    cfg.use_weight_scaling, d0c, l1, f1c,
                )
            return l1, d0c, f1c, True
        if (not is_vec) and dp is None:
            st["bg"] = [
                [(int(e), np.nonzero(ei == e)[0], li[ei == e])
                 for e in np.unique(ei)]
                for b in range(l0.n_boxes)
                for oi in [tr_.perm[int(tr_.leaf_starts[b]) : int(tr_.leaf_ends[b])]]
                for ei, li in [(ne[oi], nl[oi])]
            ]
        return _project_leaf_list1_python(tr_, q_list, r_pad, dtu, nfl1, _ep)

    return cls._assemble_from_leaf_near_blocks(
        nodes=pts, normals=nrms, weights=wts, spec=spec,
        alpha=float(ac.real) if is_vec else ac,
        beta=float(bc.real) if is_vec else bc,
        gamma=float(gc.real) if is_vec else gc,
        config=cfg, tree=tr, t_tree_ms=t_ms, leaf_near_builder=_bln, is_complex=ic,
        fine_matvec=fine_matvec, rank1_stab_vec=r1_unw, rank1_stab_alpha=r1a,
        leaf_far_pair_eval=_ep,
        leaf_pair_norms_getter=(lambda: st.get("pn")) if is_vec else None,
        eff_max_bottom_dofs=eb,
        node_elem=ne if element_neighbors is not None else None,
        element_neighbors=element_neighbors,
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
    return _build_element_mg(is_vec=False, **locals())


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
    return _build_element_mg(is_vec=True, **locals())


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
    nfl1 = _need_fine_l1(cfg, is_vec=(nc > 1))

    def _bln(
        tr_: OccupiedBoxTree, q_list: list[np.ndarray], sw_p: np.ndarray,
        isw_p: np.ndarray, r_pad: int, dtu: np.dtype[Any],
    ) -> tuple[
        np.ndarray, list[np.ndarray], dict[tuple[int, int], np.ndarray] | None, bool,
    ]:
        dp, swd, iswd = (
            _dof_perm(tr_, nc), _dof_scale(sw_p, nc), _dof_scale(isw_p, nc),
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
        exact_galerkin_matrix=mat if (cfg.list2_mode == "exact_galerkin" or rc_x) else None,  # noqa: E501
        fine_matvec=lambda v: mat @ v, eff_max_bottom_dofs=eb if nc > 1 else None,
        node_elem=(
            _elem_node_maps(element_offsets, n)[0]
            if (element_offsets is not None and element_neighbors is not None)
            else None
        ),
        element_neighbors=element_neighbors, node_neighbors=node_neighbors,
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


def _extract_leaf_curl_pack(
    lib_h: Any, nl_t: int, tr: OccupiedBoxTree, c_csc: Sequence[Any],
    qn: np.ndarray, n_threads: int,
) -> tuple[tuple[np.ndarray, ...], list[np.ndarray]]:
    c_ips = [as_i32(c_csc[a].indptr) for a in range(3)]
    c_ixs = [_mg_arr_i32(c_csc[a].indices) for a in range(3)]
    c_dts = [_mg_arr_f64(c_csc[a].data) for a in range(3)]
    same = int(
        np.array_equal(c_ips[0], c_ips[1]) and np.array_equal(c_ips[0], c_ips[2])
        and np.array_equal(c_ixs[0], c_ixs[1]) and np.array_equal(c_ixs[0], c_ixs[2])
    )
    cnnz = (c_ips[0][1:] - c_ips[0][:-1]).astype(np.int64)
    if not same:
        cnnz += (c_ips[1][1:] - c_ips[1][:-1]) + (c_ips[2][1:] - c_ips[2][:-1])
    csum = np.zeros(tr.perm.size + 1, np.int64)
    np.cumsum(cnnz[tr.perm], out=csum[1:])
    rcnt = csum[tr.leaf_ends] - csum[tr.leaf_starts]
    roffs, traw = _cumsum_offs(rcnt), max(1, int(np.sum(rcnt)))
    ws = {
        "same_pattern": same, "leaf_starts": as_i64(tr.leaf_starts),
        "leaf_ends": as_i64(tr.leaf_ends), "perm": as_i64(tr.perm),
        "c0_ip": c_ips[0], "c0_ix": c_ixs[0], "c0_dt": c_dts[0],
        "c1_ip": c_ips[1], "c1_ix": c_ixs[1], "c1_dt": c_dts[1],
        "c2_ip": c_ips[2], "c2_ix": c_ixs[2], "c2_dt": c_dts[2],
        "raw_offsets": roffs, "ws_row": np.empty(traw, np.int64),
        "ws_col": np.empty(traw, np.int32), "ws_v0": np.empty(traw),
        "ws_v1": np.empty(traw), "ws_v2": np.empty(traw),
    }
    aqc, nzc = np.zeros(nl_t, np.int64), np.zeros(nl_t, np.int64)
    lib_h.call(
        "extract_leaf_curl_csr", n_threads=n_threads, phase=0, **ws,
        aq_starts=aqc, nnz_starts=nzc, out_aq_idx=np.zeros(1, np.int64),
        out_row_counts=np.zeros(1, np.int64), out_col_idx=np.zeros(1, np.int32),
        out_v0=np.zeros(1), out_v1=np.zeros(1), out_v2=np.zeros(1),
    )
    aqe, nze = np.cumsum(aqc, dtype=np.int64), np.cumsum(nzc, dtype=np.int64)
    aqs, nzs, taq, tnz = aqe - aqc, nze - nzc, int(aqe[-1]), int(nze[-1])
    aqg, crc = np.empty(max(1, taq), np.int64), np.zeros(max(1, taq), np.int64)
    cci, cvs = np.empty(max(1, tnz), np.int32), [np.empty(max(1, tnz)) for _ in range(3)]  # noqa: E501
    if tnz > 0:
        lib_h.call(
            "extract_leaf_curl_csr", n_threads=n_threads, phase=1, **ws,
            aq_starts=aqs, nnz_starts=nzs, out_aq_idx=aqg, out_row_counts=crc,
            out_col_idx=cci, out_v0=cvs[0], out_v1=cvs[1], out_v2=cvs[2],
        )
    crp = np.zeros(taq + 1, np.int64)
    if taq > 0:
        np.cumsum(crc[:taq], out=crp[1:])
    aqx = as_f64(qn[aqg[:taq]]) if taq > 0 else np.zeros((1, 3))
    return (
        (aqs, aqe, aqx, crp, cci, cvs[0], cvs[1], cvs[2]),
        [aqg[int(aqs[b]) : int(aqe[b])] for b in range(nl_t)],
    )


def build_hypersingular_multigrid(
    self: Any, config: OctreeMultigridConfig | None = None,
) -> Any:
    """Build an :class:`OctreeBIEMultigrid` preconditioner for :math:`N`."""
    from volumential.fmm.octree_bie_multigrid.multigrid import OctreeBIEMultigrid

    base_cfg = OctreeMultigridConfig() if config is None else config
    cfg = OctreeMultigridConfig(**{
        **base_cfg.__dict__, "use_weight_scaling": False,
        "symmetrize_operator": True,
    })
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
    leaf_c_sub: list[tuple[np.ndarray, ...]] = []
    c_pack: tuple[np.ndarray, ...] | None = None
    if lib_h is not None:
        c_pack, leaf_q_idx = _extract_leaf_curl_pack(
            lib_h, nl_t, tr, c_csc, qn, int(cfg.n_threads),
        )
    else:
        for b in range(nl_t):
            ob = tr.perm[int(tr.leaf_starts[b]) : int(tr.leaf_ends[b])]
            subs = [c_csc[a][:, ob].tocsc() for a in range(3)]
            aq = np.unique(np.concatenate([s.indices for s in subs]))
            leaf_q_idx.append(aq)
            leaf_c_sub.append(tuple(
                subs[a][aq, :].toarray() if aq.size > 0 else np.zeros((0, ob.size))
                for a in range(3)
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
        lib_h.call(
            "leaf_curl_spmm_batched", n_threads=cfg.n_threads,
            aq_starts=aqs, aq_ends=aqe, c_row_ptr=crp, c_col_idx=cci,
            c_v0=cv0, c_v1=cv1, c_v2=cv2, leaf_ranks=lr, q_offsets=qo, q_flat=qf,
            cproj_offsets=cpo, cp0_out=cp0, cp1_out=cp1, cp2_out=cp2,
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
        xb = [
            (c_pack[2][int(c_pack[0][b]) : int(c_pack[1][b])]
             if int(c_pack[1][b]) > int(c_pack[0][b]) else np.zeros((0, 3)))
            if c_pack is not None else (
                qn[leaf_q_idx[b]] if leaf_q_idx[b].size > 0 else np.zeros((0, 3))
            ) for b in range(nb_)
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
        c0 = np.zeros((nb_, 3, rp, max(1, max((int(s.shape[0]) for s in csc), default=1))))  # noqa: E501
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
                jq, sb = cjl[b], int(cjl[b].shape[1])
                if sb > 0:
                    for a, cas in enumerate(leaf_c_sub[b]):
                        c0[b, a, : q_list[b].shape[1], :sb] = (
                            (cas @ q_list[b]).T @ jq
                        )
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
        return _sym(mat) if (dp_csr is not None and bt == bs) else mat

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
            dip, dix = _mg_arr_i32(dp.indptr), _mg_arr_i32(dp.indices)
            ddt = _mg_arr_f64(dp.data)
            l1 = np.zeros((l0.n_list1_pairs, r_pad, r_pad))
            l1t, l1s = as_i64(l0.list1_tgt), as_i64(l0.list1_src)
            rev, np_l1 = _build_reverse_pair_map(l1t, l1s), int(l0.n_list1_pairs)
            ch_p = min(np_l1, 64) if np_l1 > 0 else 1
            if np_l1 > 0:
                lib_h.run_chunks(
                    "project_maue_leaf_list1", np_l1, ch_p, int(cfg.n_threads),
                    "pair_start", has_rev_pair=int(rev.size > 0),
                    has_delta_csr=int(dp.nnz > 0), r1_n_comp=r1n,
                    stab_alpha=float(stab_a), list1_tgt=l1t, list1_src=l1s,
                    rev_pair_idx=rev if rev.size > 0 else l1t, leaf_ranks=lr,
                    leaf_starts=as_i64(tr_.leaf_starts),
                    leaf_ends=as_i64(tr_.leaf_ends), aq_starts=aqs, aq_ends=aqe,
                    aq_xyz=aqx, cproj_offsets=cpo, cproj0=cp0, cproj1=cp1,
                    cproj2=cp2, d_indptr=dip, d_indices=dix, d_data=ddt,
                    q_flat=qf, q_offsets=qo, sv_proj_flat=_mg_arr_f64(svpf),
                    sv_proj_offsets=svpo, tr_ws=np.empty(max(1, ch_p * 3 * r_pad)),
                    list1_out=l1,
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
                mnb, ch_b = max(1, int(np.max(lns))), min(nl_, 64)
                lib_h.run_chunks(
                    "project_maue_leaf_diag_sparse", nl_, ch_b, int(cfg.n_threads),
                    "leaf_start", has_delta_csr=int(dp.nnz > 0), r1_n_comp=r1n,
                    stab_alpha=float(stab_a), max_nb=mnb,
                    leaf_starts=as_i64(tr_.leaf_starts),
                    leaf_ends=as_i64(tr_.leaf_ends), aq_starts=aqs, aq_ends=aqe,
                    aq_xyz=aqx, c_row_ptr=crp, c_col_idx=cci, c_v0=cv0, c_v1=cv1,
                    c_v2=cv2, d_indptr=dip, d_indices=dix, d_data=ddt,
                    sv_leaf_flat=_mg_arr_f64(svlf), sv_leaf_offsets=svlo,
                    diag_offsets=do, acc_ws=np.empty(max(1, ch_b * 3 * mnb)),
                    diag_out=df,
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
