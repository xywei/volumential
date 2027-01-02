# SPDX-License-Identifier: MIT
"""Sheet-splitting and C^0 trilinear octree hat topology utilities."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse as sps

from volumential.fmm._bie_common.dispatch import as_f64, as_i32, as_i64
from volumential.tree.occupied import OccupiedBoxTree


def _unit_normals(nrms: np.ndarray) -> np.ndarray:
    return nrms / np.maximum(np.linalg.norm(nrms, axis=1, keepdims=True), 1e-30)


def _unique_grid_vertex_keys(coords: np.ndarray, base: int) -> np.ndarray:
    keys = coords[:, 0].copy()
    for a in range(1, int(coords.shape[1])):
        keys = keys * base + coords[:, a]
    return keys


def _pair_6d_coplanarity(
    pi: np.ndarray, ni: np.ndarray, pj: np.ndarray, nj: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    diff = pj[None, :, :] - pi[:, None, :]
    dist = np.linalg.norm(diff, axis=-1)
    cdot = np.clip(ni @ nj.T, -1.0, 1.0)
    nsum = ni[:, None, :] + nj[None, :, :]
    nmid = nsum / np.maximum(np.linalg.norm(nsum, axis=-1, keepdims=True), 1e-12)
    dn = np.abs(np.sum(diff * nmid, axis=-1))
    return dist, cdot, dn, dn / np.maximum(dist, 1e-30)


def _pairs_coplanar_6d(
    pts_p: np.ndarray, nrms_p: np.ndarray, si: np.ndarray, sj: np.ndarray,
    rm: float, crease_cos: float, cap: float, *,
    max_pts: int = 96, refine_cap: bool = False,
) -> bool:
    if si.size > max_pts:
        si = si[np.linspace(0, si.size - 1, max_pts, dtype=np.int64)]
    if sj.size > max_pts:
        sj = sj[np.linspace(0, sj.size - 1, max_pts, dtype=np.int64)]
    dist, cdot, dn, emid = _pair_6d_coplanarity(
        pts_p[si], _unit_normals(nrms_p[si]), pts_p[sj], _unit_normals(nrms_p[sj]),
    )
    close = dist <= rm
    if not np.any(close):
        return False
    if refine_cap:
        st = close & (cdot > crease_cos) & (emid > 0.65) & (dist > 1e-12)
        if np.any(st):
            cap = min(cap, 0.45 * float(np.percentile(dn[st], 25)))
    ok = close & (cdot > crease_cos) & (emid <= 0.45)
    return bool(np.any(ok & (dn <= cap) if math.isfinite(cap) else ok))


def _connected_components_from_adj(
    n_items: int, adj_fn: Sequence[Sequence[int] | set[int]],
) -> list[list[int]]:
    vis, comps = [False] * n_items, []
    for s in range(n_items):
        if vis[s]:
            continue
        vis[s], stack, comp = True, [s], []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj_fn[u]:
                if not vis[v]:
                    vis[v] = True
                    stack.append(v)
        comp.sort()
        comps.append(comp)
    return comps


def _partition_normal_sheets(
    normals_arr: np.ndarray, *, threshold: float = -0.3, max_splits: int = 2,
) -> list[np.ndarray]:
    m = int(normals_arr.shape[0])
    if m <= 1:
        return [np.arange(m, dtype=np.int64)]
    u_nrm = _unit_normals(normals_arr)
    cos_cap = math.sqrt(max(0.0, 0.5 * (1.0 + float(threshold)))) + 1e-12
    groups = [np.arange(m, dtype=np.int64)]
    for _ in range(int(max_splits)):
        nxt, changed = [], False
        for g in groups:
            if g.size < 2:
                nxt.append(g)
                continue
            ng = u_nrm[g]
            mn = np.sum(ng, axis=0)
            mn_n = float(np.linalg.norm(mn))
            if mn_n > 1e-14 and float(np.min(ng @ (mn / mn_n))) >= cos_cap:
                nxt.append(g)
                continue
            dots = ng @ ng.T
            i0, j0 = divmod(int(np.argmin(dots)), int(g.size))
            if float(dots[i0, j0]) >= float(threshold):
                nxt.append(g)
                continue
            c0, c1, mask = ng[i0].copy(), ng[j0].copy(), np.ones(g.size, bool)
            for it in range(6):
                nm = (ng @ c0) >= (ng @ c1)
                if (
                    not np.any(nm) or np.all(nm)
                    or (it > 0 and np.array_equal(nm, mask))
                ):
                    break
                mask = nm
                m0, m1 = np.sum(ng[mask], axis=0), np.sum(ng[~mask], axis=0)
                n0, n1 = float(np.linalg.norm(m0)), float(np.linalg.norm(m1))
                c0 = m0 / n0 if n0 > 1e-14 else c0
                c1 = m1 / n1 if n1 > 1e-14 else c1
            if not np.any(mask) or np.all(mask):
                nxt.append(g)
                continue
            g0, g1, dc = g[mask], g[~mask], c0 - c1
            if float(dc[int(np.argmax(np.abs(dc)))]) < 0.0:
                g0, g1 = g1, g0
            nxt.extend((g0, g1))
            changed = True
        groups = nxt
        if not changed:
            break
    return groups


@dataclass
class _LocalSheetMeta:
    """Per-sheet modal slice, Legendre moments, and connectivity state."""

    col_start: int
    col_end: int
    m_poly: np.ndarray
    mean_nrm: np.ndarray
    w_sum: float
    elem_ids: frozenset[int] = frozenset()
    boundary_elem_ids: frozenset[int] = frozenset()
    comp_id: int = -1
    node_idx: np.ndarray | None = None
    spacing: float = 0.0
    dn_cap: float = math.inf


def _prefilter_entity_neighbors_csr(
    entity_neighbors: Sequence[Sequence[int]],
    entity_normals: np.ndarray | None, crease_cos: float,
) -> tuple[Sequence[Sequence[int]], np.ndarray, np.ndarray]:
    n_ent = len(entity_neighbors)
    deg = np.fromiter((len(r) for r in entity_neighbors), np.int64, count=n_ent)
    tot = int(np.sum(deg))
    if tot == 0:
        return (
            tuple(() for _ in range(n_ent)),
            np.zeros(n_ent + 1, np.int32), np.zeros(0, np.int32),
        )
    dst_e = np.fromiter(
        (int(nb) for r in entity_neighbors for nb in r), np.int32, count=tot,
    )
    keep = None
    if entity_normals is not None:
        src_e = np.repeat(np.arange(n_ent, dtype=np.int64), deg)
        k = np.einsum(
            "ij,ij->i", entity_normals[src_e], entity_normals[dst_e],
        ) >= float(crease_cos)
        if not bool(np.all(k)):
            keep = (src_e, k)
    if keep is None:
        ip = np.zeros(n_ent + 1, np.int32)
        np.cumsum(deg, out=ip[1:])
        nt = (
            entity_neighbors
            if (isinstance(entity_neighbors, tuple)
                and isinstance(entity_neighbors[0], tuple))
            else tuple(tuple(int(nb) for nb in r) for r in entity_neighbors)
        )
        return nt, ip, as_i32(dst_e)
    src_e, k = keep
    kdst = as_i32(dst_e[k])
    ip = np.zeros(n_ent + 1, np.int32)
    np.cumsum(np.bincount(src_e[k], minlength=n_ent), out=ip[1:])
    dl, ipl = kdst.tolist(), ip.tolist()
    return tuple(tuple(dl[ipl[i] : ipl[i + 1]]) for i in range(n_ent)), ip, kdst


def _compute_boundary_entities(
    elem_ids: frozenset[int],
    filtered_neighbors: Sequence[Sequence[int]] | None,
    straddling_entities: frozenset[int] = frozenset(),
) -> frozenset[int]:
    if not elem_ids or filtered_neighbors is None:
        return elem_ids
    return frozenset(
        eid for eid in elem_ids
        if eid in straddling_entities
        or any(nb not in elem_ids for nb in filtered_neighbors[eid])
    )


def _compute_element_normals(
    node_elem: np.ndarray, normals: np.ndarray, weights: np.ndarray, n_elems: int,
) -> np.ndarray:
    acc = np.zeros((n_elems, int(normals.shape[1])), dtype=np.float64)
    np.add.at(acc, node_elem, normals * weights[:, None])
    norms = np.linalg.norm(acc, axis=1, keepdims=True)
    if np.any(norms[:, 0] <= 1e-30):
        np.add.at(acc, node_elem, normals)
        norms = np.linalg.norm(acc, axis=1, keepdims=True)
    return acc / np.maximum(norms, 1e-30)


def _refine_component_normal_wrap(
    g_idx: np.ndarray, normals_loc: np.ndarray | None, *, normal_threshold: float,
    max_splits: int,
) -> list[np.ndarray]:
    if normals_loc is None or g_idx.size < 2:
        return [g_idx]
    sub = _partition_normal_sheets(
        normals_loc[g_idx], threshold=normal_threshold, max_splits=max_splits,
    )
    return [g_idx] if len(sub) <= 1 else [g_idx[sg] for sg in sub]


def _partition_mesh_topology_sheets(
    orig_idx: np.ndarray, normals_loc: np.ndarray | None, *,
    node_elem: np.ndarray | None,
    element_neighbors: Sequence[Sequence[int]] | None,
    elem_normals: np.ndarray | None,
    node_neighbors: Sequence[Sequence[int]] | None,
    surface_component_ids: np.ndarray | None,
    crease_cos: float, normal_threshold: float, max_splits: int,
) -> list[tuple[np.ndarray, frozenset[int], int]]:
    m = int(orig_idx.size)
    if m == 0:
        return []
    u_nrm = None if normals_loc is None else _unit_normals(normals_loc)
    raw: list[tuple[np.ndarray, frozenset[int], int]] = []
    use_elem = node_elem is not None and element_neighbors is not None
    if use_elem or node_neighbors is not None:
        ents = (
            node_elem[orig_idx]
            if (use_elem and node_elem is not None) else orig_idx
        )
        nbrs = element_neighbors if use_elem else node_neighbors
        assert nbrs is not None
        e2p: dict[int, list[int]] = {}
        for pos in range(m):
            e2p.setdefault(int(ents[pos]), []).append(pos)
        loc_e = sorted(e2p)
        loc_s = set(loc_e)
        c_of = (
            {e: int(surface_component_ids[orig_idx[pl[0]]])
             for e, pl in e2p.items()}
            if surface_component_ids is not None else {}
        )
        vis: set[int] = set()
        for e0 in loc_e:
            if e0 in vis:
                continue
            vis.add(e0)
            st, ce, c0 = [e0], [], c_of.get(e0, -1)
            while st:
                ec = st.pop()
                ce.append(ec)
                na = (
                    elem_normals[ec] if (use_elem and elem_normals is not None)
                    else (u_nrm[e2p[ec][0]]
                          if (not use_elem and u_nrm is not None) else None)
                )
                for en in nbrs[ec]:
                    ei = int(en)
                    if ei in vis or ei not in loc_s:
                        continue
                    if (surface_component_ids is not None
                            and c_of.get(ei, -1) != c0):
                        continue
                    nb_ = (
                        elem_normals[ei] if (use_elem and elem_normals is not None)
                        else (u_nrm[e2p[ei][0]]
                              if (not use_elem and u_nrm is not None) else None)
                    )
                    if na is not None and nb_ is not None and (
                        float(np.dot(na, nb_)) < crease_cos
                    ):
                        continue
                    vis.add(ei)
                    st.append(ei)
            raw.append((
                np.asarray(sorted(p for ec in ce for p in e2p[ec]), np.int64),
                frozenset(ce), c0,
            ))
    elif surface_component_ids is not None:
        cl = surface_component_ids[orig_idx]
        raw = [
            (np.nonzero(cl == cid)[0].astype(np.int64), frozenset(), int(cid))
            for cid in np.unique(cl)
        ]
    else:
        raw = [(np.arange(m, dtype=np.int64), frozenset(), -1)]
    out: list[tuple[np.ndarray, frozenset[int], int]] = []
    for pa, es, cid in raw:
        sub_g = _refine_component_normal_wrap(
            pa, u_nrm, normal_threshold=normal_threshold, max_splits=max_splits,
        )
        if len(sub_g) == 1:
            out.append((pa, es, cid))
        else:
            for sg in sub_g:
                sg_e = (
                    frozenset(int(node_elem[orig_idx[i]]) for i in sg)
                    if (use_elem and node_elem is not None)
                    else (frozenset(int(orig_idx[i]) for i in sg)
                          if node_neighbors is not None else es)
                )
                out.append((sg, sg_e, cid))
    out.sort(key=lambda it: int(it[0][0]) if it[0].size > 0 else -1)
    return out


def _partition_point_cloud_6d_sheets(
    coords_loc: np.ndarray, normals_loc: np.ndarray, box_extent: float, *,
    cos_tol: float = 0.5, normal_threshold: float = -0.3, max_splits: int = 2,
) -> tuple[list[np.ndarray], float, float]:
    m = int(coords_loc.shape[0])
    if m <= 1:
        return [np.arange(m, dtype=np.int64)], float(box_extent), math.inf
    u_nrm = _unit_normals(normals_loc)
    dist, cdot, dn, emid = _pair_6d_coplanarity(coords_loc, u_nrm, coords_loc, u_nrm)
    aligned = (cdot > float(cos_tol)) & (~np.eye(m, dtype=bool))
    stacked = aligned & (emid > 0.65) & (dist > 1e-12)
    dn_cap = math.inf
    if np.any(stacked):
        mg = np.min(np.where(stacked, dn, np.inf), axis=1)
        vg = mg[np.isfinite(mg)]
        if vg.size > 0:
            dn_cap = 0.45 * float(np.percentile(vg, 25))
    valid = aligned & (emid <= 0.45) & (
        (dn <= dn_cap) if math.isfinite(dn_cap) else True
    )
    fin = np.min(np.where(valid, dist, np.inf), axis=1)
    fin = fin[np.isfinite(fin)]
    if fin.size > 0:
        sp = float(np.percentile(fin, 90))
        r_loc = min(0.75 * float(box_extent), max(3.0 * sp, 1e-12))
    else:
        sp, r_loc = 0.25 * float(box_extent), 0.5 * float(box_extent)
    adj = valid & (dist <= r_loc)
    adj |= adj.T
    groups = [
        sg
        for comp in _connected_components_from_adj(
            m, [np.nonzero(adj[u])[0].tolist() for u in range(m)],
        )
        for sg in _refine_component_normal_wrap(
            np.asarray(comp, np.int64), u_nrm,
            normal_threshold=normal_threshold, max_splits=max_splits,
        )
    ]
    groups.sort(key=lambda a: int(a[0]) if a.size > 0 else -1)
    return groups, sp, dn_cap


def _group_child_sheets_topology(
    child_entries: list[tuple[int, _LocalSheetMeta]], *,
    child_grid_coords: np.ndarray, child_centers: np.ndarray,
    child_box_extent: float, pts_p: np.ndarray, nrms_p: np.ndarray | None,
    has_mesh_adj: bool, entity_neighbors: Sequence[Sequence[int]] | None,
    entity_normals: np.ndarray | None, has_comp_ids: bool, crease_cos: float,
    normal_threshold: float, max_splits: int,
) -> list[np.ndarray]:
    n_ent = len(child_entries)
    if n_ent <= 1:
        return [np.arange(n_ent, dtype=np.int64)]
    adj: list[set[int]] = [set() for _ in range(n_ent)]

    def _link(ei: int, ej: int) -> None:
        ci, mi = child_entries[ei]
        cj, mj = child_entries[ej]
        if cj != ci and not (has_comp_ids and mi.comp_id != mj.comp_id):
            adj[ei].add(ej)
            adj[ej].add(ei)

    if has_mesh_adj and entity_neighbors is not None:
        e2s: dict[int, list[int]] = {}
        b_sets = [m.boundary_elem_ids or m.elem_ids for _, m in child_entries]
        for ei, be in enumerate(b_sets):
            for eid in be:
                e2s.setdefault(eid, []).append(ei)
        for ei, be in enumerate(b_sets):
            for eid in be:
                for ej in e2s.get(eid, ()):
                    if ej > ei:
                        _link(ei, ej)
                for nb in entity_neighbors[eid]:
                    tgts = e2s.get(nb)
                    if not tgts or (
                        entity_normals is not None
                        and float(np.dot(entity_normals[eid], entity_normals[nb]))
                        < crease_cos
                    ):
                        continue
                    for ej in tgts:
                        if ej != ei:
                            _link(ei, ej)
    elif nrms_p is not None:
        p_cap = min((m.dn_cap for _, m in child_entries), default=math.inf)
        dim = int(pts_p.shape[1])
        for ei in range(n_ent):
            ci, mi = child_entries[ei]
            ii = mi.node_idx
            if ii is None or ii.size == 0:
                continue
            for ej in range(ei + 1, n_ent):
                cj, mj = child_entries[ej]
                ij = mj.node_idx
                if (cj == ci or (has_comp_ids and mi.comp_id != mj.comp_id)
                        or ij is None or ij.size == 0):
                    continue
                rm = min(
                    0.75 * float(child_box_extent),
                    3.0 * max(mi.spacing, mj.spacing, 1e-12),
                )
                gd = child_grid_coords[ci] != child_grid_coords[cj]
                xi, xj = pts_p[ii], pts_p[ij]
                mi_m, mj_m = np.ones(ii.size, bool), np.ones(ij.size, bool)
                for ax in range(dim):
                    if gd[ax]:
                        mid = 0.5 * float(
                            child_centers[ci, ax] + child_centers[cj, ax]
                        )
                        mi_m &= np.abs(xi[:, ax] - mid) <= rm
                        mj_m &= np.abs(xj[:, ax] - mid) <= rm
                if np.any(mi_m) and np.any(mj_m) and _pairs_coplanar_6d(
                    pts_p, nrms_p, ii[mi_m], ij[mj_m], rm, crease_cos,
                    min(mi.dn_cap, mj.dn_cap, p_cap), max_pts=128, refine_cap=True,
                ):
                    adj[ei].add(ej)
                    adj[ej].add(ei)
    elif has_comp_ids:
        for ei in range(n_ent):
            for ej in range(ei + 1, n_ent):
                _link(ei, ej)
    cs_n = (
        np.vstack([m.mean_nrm for _, m in child_entries])
        if nrms_p is not None else None
    )
    groups = [
        sg
        for comp in _connected_components_from_adj(n_ent, adj)
        for sg in _refine_component_normal_wrap(
            np.asarray(comp, np.int64), cs_n,
            normal_threshold=normal_threshold, max_splits=max_splits,
        )
    ]
    groups.sort(key=lambda a: int(a[0]) if a.size > 0 else -1)
    return groups


def _trilinear_corner_offsets(dim: int) -> np.ndarray:
    return np.array(list(itertools.product((0, 1), repeat=int(dim))), np.int64)


def _dyadic_parent_stencil(
    vt: Sequence[int], dim: int,
) -> list[tuple[tuple[int, ...], float]]:
    terms = [
        [(int(vt[a]) >> 1, 1.0)] if (int(vt[a]) & 1) == 0
        else [(int(vt[a]) >> 1, 0.5), ((int(vt[a]) >> 1) + 1, 0.5)]
        for a in range(dim)
    ]
    return [
        (tuple(c for c, _ in cb), math.prod(w for _, w in cb))
        for cb in itertools.product(*terms)
    ]


def _eval_trilinear_local_basis(xi: np.ndarray, dim: int) -> np.ndarray:
    x = np.clip(np.asarray(xi, dtype=np.float64), 0.0, 1.0)
    cs = _trilinear_corner_offsets(dim)
    out = np.ones((int(x.shape[0]), int(cs.shape[0])), dtype=np.float64)
    for c in range(cs.shape[0]):
        for a in range(dim):
            out[:, c] *= x[:, a] if cs[c, a] == 1 else (1.0 - x[:, a])
    return out


def _build_trilinear_child_to_parent_shifts(
    dim: int,
) -> dict[tuple[int, ...], np.ndarray]:
    cs = _trilinear_corner_offsets(dim)
    return {
        tuple(int(v) for v in o): as_f64(
            _eval_trilinear_local_basis(0.5 * (o[None, :] + cs), dim).T
        )
        for o in cs
    }


def _csr_from_coo(
    vals: np.ndarray | list[float], rows: np.ndarray | list[int],
    cols: np.ndarray | list[int], shape: tuple[int, int],
) -> sps.csr_matrix:
    return sps.csr_matrix((as_f64(vals), (as_i32(rows), as_i32(cols))), shape=shape)


def _build_trilinear_hat_topology(
    tree: OccupiedBoxTree, n_eff_levels: int,
) -> tuple[
    list[np.ndarray], list[np.ndarray], list[sps.csr_matrix],
    list[sps.csr_matrix], list[sps.csr_matrix | None], list[sps.csr_matrix | None],
]:
    dim, cs = tree.dim, _trilinear_corner_offsets(tree.dim)
    n_c = int(cs.shape[0])
    v_coords, b_vids_l, e_mats, e_mats_t, v_maps = [], [], [], [], []
    for lev in range(n_eff_levels):
        tl = tree.levels[lev]
        va = (tl.grid_coords[:, None, :] + cs[None, :, :]).reshape(-1, dim)
        keys = _unique_grid_vertex_keys(va, int(1 << (tl.tree_depth + 1)) + 2)
        _, fi, inv = np.unique(keys, return_index=True, return_inverse=True)
        vu = as_i64(va[fi])
        nv = int(vu.shape[0])
        bv = as_i64(inv.reshape(tl.n_boxes, n_c))
        ec = _csr_from_coo(
            np.ones(tl.n_boxes * n_c), np.arange(tl.n_boxes * n_c), bv.ravel(),
            (tl.n_boxes * n_c, nv),
        )
        v_coords.append(vu)
        b_vids_l.append(bv)
        e_mats.append(ec)
        e_mats_t.append(ec.T.tocsr())
        v_maps.append({tuple(int(c) for c in vu[i]): i for i in range(nv)})
    p_l: list[sps.csr_matrix | None] = []
    r_l: list[sps.csr_matrix | None] = []
    for lev in range(n_eff_levels):
        if lev == n_eff_levels - 1:
            p_l.append(None)
            r_l.append(None)
            continue
        vc, pm, pr, pc, pv = v_coords[lev], v_maps[lev + 1], [], [], []
        for vi in range(int(vc.shape[0])):
            for p_c, wv in _dyadic_parent_stencil(vc[vi], dim):
                pr.append(vi)
                pc.append(pm[p_c])
                pv.append(wv)
        p_csr = _csr_from_coo(
            pv, pr, pc, (int(vc.shape[0]), int(v_coords[lev + 1].shape[0])),
        )
        p_l.append(p_csr)
        r_l.append(p_csr.T.tocsr())
    return v_coords, b_vids_l, e_mats, e_mats_t, p_l, r_l


def _sheets_connected_at_vertex(
    mi: _LocalSheetMeta, mj: _LocalSheetMeta, *, sheet_mode: str,
    box_extent: float, pts_p: np.ndarray, nrms_p: np.ndarray | None,
    has_mesh_adj: bool, entity_neighbors: Sequence[Sequence[int]] | None,
    entity_normals: np.ndarray | None, has_comp_ids: bool, crease_cos: float,
    normal_threshold: float,
) -> bool:
    if has_comp_ids and mi.comp_id != mj.comp_id:
        return False
    if nrms_p is not None and float(
        np.dot(mi.mean_nrm, mj.mean_nrm)
    ) < float(normal_threshold):
        return False
    if sheet_mode == "normal":
        return True
    if has_mesh_adj and entity_neighbors is not None:
        bi = mi.boundary_elem_ids or mi.elem_ids
        bj = mj.boundary_elem_ids or mj.elem_ids
        if not bi or not bj:
            return False
        if not bi.isdisjoint(bj):
            return True
        sm, ot = (bi, bj) if len(bi) <= len(bj) else (bj, bi)
        return any(
            nb in ot and (
                entity_normals is None
                or float(np.dot(entity_normals[eid], entity_normals[nb]))
                >= crease_cos
            )
            for eid in sm for nb in entity_neighbors[eid]
        )
    if nrms_p is not None:
        ii, ij = mi.node_idx, mj.node_idx
        if ii is None or ij is None or ii.size == 0 or ij.size == 0:
            return False
        rm = min(
            0.75 * float(box_extent), 3.0 * max(mi.spacing, mj.spacing, 1e-12),
        )
        return _pairs_coplanar_6d(
            pts_p, nrms_p, ii, ij, rm, crease_cos, min(mi.dn_cap, mj.dn_cap),
        )
    return (mi.comp_id == mj.comp_id) if has_comp_ids else True


def _build_sheet_split_trilinear_hat_topology(
    tree: OccupiedBoxTree, n_eff_levels: int, *,
    level_sheets: list[list[list[_LocalSheetMeta]]],
    child_to_parent_sheet: list[dict[tuple[int, int], int]],
    r_pad_list: list[int], sheet_mode: str, pts_p: np.ndarray,
    nrms_p: np.ndarray | None, has_mesh_adj: bool,
    entity_neighbors: Sequence[Sequence[int]] | None,
    entity_normals: np.ndarray | None, has_comp_ids: bool,
    crease_cos: float, normal_threshold: float,
) -> tuple[
    list[np.ndarray], list[np.ndarray], list[sps.csr_matrix],
    list[sps.csr_matrix], list[sps.csr_matrix | None],
    list[sps.csr_matrix | None], dict[tuple[int, int, int], int],
]:
    dim, cs = tree.dim, _trilinear_corner_offsets(tree.dim)
    n_c = int(cs.shape[0])
    lv_inc: list[dict[tuple[int, ...], list[tuple[int, int, int]]]] = []
    lv_nat: list[dict[tuple[int, int, int], int]] = []
    for lev in range(n_eff_levels):
        tl, sh_l = tree.levels[lev], level_sheets[lev]
        v_inc: dict[tuple[int, ...], list[tuple[int, int, int]]] = {}
        for b in range(tl.n_boxes):
            gc, kb = tl.grid_coords[b], len(sh_l[b])
            for c_i in range(n_c):
                vt = tuple(int(gc[a] + cs[c_i, a]) for a in range(dim))
                v_inc.setdefault(vt, []).extend((b, s_i, c_i) for s_i in range(kb))
        nat: dict[tuple[int, int, int], int] = {}
        pcache: dict[tuple[int, int, int, int], bool] = {}
        for inc in v_inc.values():
            m = len(inc)
            if m == 1:
                nat[inc[0]] = 0
                continue
            adj: list[list[int]] = [[] for _ in range(m)]
            for i in range(m):
                bi, si, _ = inc[i]
                for j in range(i + 1, m):
                    bj, sj, _ = inc[j]
                    if bi == bj:
                        continue
                    pk = (
                        (bi, si, bj, sj) if (bi, si) < (bj, sj)
                        else (bj, sj, bi, si)
                    )
                    conn = pcache.get(pk)
                    if conn is None:
                        conn = _sheets_connected_at_vertex(
                            sh_l[bi][si], sh_l[bj][sj], sheet_mode=sheet_mode,
                            box_extent=float(tl.box_extent), pts_p=pts_p,
                            nrms_p=nrms_p, has_mesh_adj=has_mesh_adj,
                            entity_neighbors=entity_neighbors,
                            entity_normals=entity_normals,
                            has_comp_ids=has_comp_ids, crease_cos=crease_cos,
                            normal_threshold=normal_threshold,
                        )
                        pcache[pk] = conn
                    if conn:
                        adj[i].append(j)
                        adj[j].append(i)
            for cid, comp in enumerate(_connected_components_from_adj(m, adj)):
                for ic in comp:
                    nat[inc[ic]] = cid
        lv_inc.append(v_inc)
        lv_nat.append(nat)

    v_coords = [np.zeros((0, dim), np.int64) for _ in range(n_eff_levels)]
    bs_vid: list[dict[tuple[int, int, int], int]] = [{} for _ in range(n_eff_levels)]
    p_l: list[sps.csr_matrix | None] = [None] * n_eff_levels
    r_l: list[sps.csr_matrix | None] = [None] * n_eff_levels
    top, top_vc = n_eff_levels - 1, []
    for vt in sorted(lv_inc[top]):
        gt: dict[int, list[tuple[int, int, int]]] = {}
        for it in lv_inc[top][vt]:
            gt.setdefault(lv_nat[top][it], []).append(it)
        for cid in sorted(gt):
            vid = len(top_vc)
            top_vc.append(vt)
            for it in gt[cid]:
                bs_vid[top][it] = vid
    v_coords[top] = np.asarray(top_vc, np.int64).reshape(-1, dim)

    for lev in range(top - 1, -1, -1):
        p_of = tree.levels[lev].parent_of
        assert p_of is not None
        pg_, c2p = tree.levels[lev + 1].grid_coords, child_to_parent_sheet[lev]
        pmap, cmap, cnat = bs_vid[lev + 1], bs_vid[lev], lv_nat[lev]
        cur_vc, pr, pc, pv = [], [], [], []
        for vt in sorted(lv_inc[lev]):
            supp = _dyadic_parent_stencil(vt, dim)
            ref: dict[tuple[int, tuple[int, ...]], list[tuple[int, int, int]]] = {}
            for b, si, ci in lv_inc[lev][vt]:
                pb, ps = int(p_of[b]), c2p[(b, si)]
                pg = pg_[pb]
                sig = tuple(
                    pmap[(pb, ps, sum(
                        (pvt[a] - int(pg[a])) << (dim - 1 - a) for a in range(dim)
                    ))]
                    for pvt, _ in supp
                )
                ref.setdefault((cnat[(b, si, ci)], sig), []).append((b, si, ci))
            for gkey in sorted(ref):
                vid = len(cur_vc)
                cur_vc.append(vt)
                for it in ref[gkey]:
                    cmap[it] = vid
                for p_vid, (_, wv) in zip(gkey[1], supp, strict=True):
                    pr.append(vid)
                    pc.append(p_vid)
                    pv.append(wv)
        v_coords[lev] = np.asarray(cur_vc, np.int64).reshape(-1, dim)
        p_csr = _csr_from_coo(
            pv, pr, pc, (len(cur_vc), int(v_coords[lev + 1].shape[0])),
        )
        p_l[lev], r_l[lev] = p_csr, p_csr.T.tocsr()

    b_vids_l, e_mats, e_mats_t = [], [], []
    for lev in range(n_eff_levels):
        nb, rp = tree.levels[lev].n_boxes, int(r_pad_list[lev])
        vmap, sh_l = bs_vid[lev], level_sheets[lev]
        bv, er, ec = np.full((nb, rp), -1, np.int64), [], []
        for b in range(nb):
            br = b * rp
            for si in range(len(sh_l[b])):
                for ci in range(n_c):
                    vid = vmap[(b, si, ci)]
                    bv[b, si * n_c + ci] = vid
                    er.append(br + si * n_c + ci)
                    ec.append(vid)
        e_csr = _csr_from_coo(
            np.ones(len(er)), er, ec, (nb * rp, int(v_coords[lev].shape[0])),
        )
        b_vids_l.append(bv)
        e_mats.append(e_csr)
        e_mats_t.append(e_csr.T.tocsr())
    return v_coords, b_vids_l, e_mats, e_mats_t, p_l, r_l, bs_vid[0]
