# SPDX-License-Identifier: MIT
"""Topology- and normal-aware local surface-sheet partitioning utilities."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def _unit_normals(nrms: np.ndarray) -> np.ndarray:
    """Normalize rows of *nrms* safely to unit length."""
    return nrms / np.maximum(np.linalg.norm(nrms, axis=1, keepdims=True), 1e-30)


def _pair_6d_coplanarity(
    pi: np.ndarray, ni: np.ndarray, pj: np.ndarray, nj: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute pairwise ``(dist, cdot, dn, emid)`` for 6D point-cloud sheets."""
    diff = pj[None, :, :] - pi[:, None, :]
    dist = np.linalg.norm(diff, axis=-1)
    cdot = np.clip(ni @ nj.T, -1.0, 1.0)
    nsum = ni[:, None, :] + nj[None, :, :]
    nmid = nsum / np.maximum(np.linalg.norm(nsum, axis=-1, keepdims=True), 1e-12)
    dn = np.abs(np.sum(diff * nmid, axis=-1))
    return dist, cdot, dn, dn / np.maximum(dist, 1e-30)


def _connected_components_from_adj(
    n_items: int, adj_fn: Sequence[Sequence[int] | set[int]]
) -> list[list[int]]:
    """Return sorted connected components of an undirected graph on ``0..n-1``."""
    vis, comps = [False] * n_items, []
    for start in range(n_items):
        if vis[start]:
            continue
        vis[start] = True
        stack, comp = [start], []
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
    normals_arr: np.ndarray, *, threshold: float = -0.3, max_splits: int = 2
) -> list[np.ndarray]:
    """Partition unit normal vectors into coherent hemisphere/quadrant sheets."""
    m = int(normals_arr.shape[0])
    if m <= 1:
        return [np.arange(m, dtype=np.int64)]
    u_nrm = _unit_normals(normals_arr)
    cos_cap = math.sqrt(max(0.0, 0.5 * (1.0 + float(threshold)))) + 1e-12
    groups = [np.arange(m, dtype=np.int64)]
    for _ in range(int(max_splits)):
        next_groups, changed = [], False
        for g in groups:
            if g.size < 2:
                next_groups.append(g)
                continue
            ng = u_nrm[g]
            mean_n = np.sum(ng, axis=0)
            mean_norm = float(np.linalg.norm(mean_n))
            if mean_norm > 1e-14 and float(np.min(ng @ (mean_n
                / mean_norm))) >= cos_cap:
                next_groups.append(g)
                continue
            dots = ng @ ng.T
            i0, j0 = divmod(int(np.argmin(dots)), int(g.size))
            if float(dots[i0, j0]) >= float(threshold):
                next_groups.append(g)
                continue
            c0, c1, mask = ng[i0].copy(), ng[j0].copy(), np.ones(g.size, dtype=bool)
            for it in range(6):
                new_mask = (ng @ c0) >= (ng @ c1)
                if not np.any(new_mask) or np.all(new_mask) or (it > 0
                    and np.array_equal(new_mask, mask)):
                    break
                mask = new_mask
                m0, m1 = np.sum(ng[mask], axis=0), np.sum(ng[~mask], axis=0)
                if float(np.linalg.norm(m0)) > 1e-14:
                    c0 = m0 / float(np.linalg.norm(m0))
                if float(np.linalg.norm(m1)) > 1e-14:
                    c1 = m1 / float(np.linalg.norm(m1))
            if not np.any(mask) or np.all(mask):
                next_groups.append(g)
                continue
            g0, g1, diff_c = g[mask], g[~mask], c0 - c1
            if float(diff_c[int(np.argmax(np.abs(diff_c)))]) < 0.0:
                g0, g1 = g1, g0
            next_groups.extend((g0, g1))
            changed = True
        groups = next_groups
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
    entity_normals: np.ndarray | None,
    crease_cos: float,
) -> tuple[Sequence[Sequence[int]], np.ndarray, np.ndarray]:
    """Pre-filter mesh entity adjacency by crease alignment into tuple + CSR."""
    n_ent = len(entity_neighbors)
    deg = np.fromiter((len(nbrs) for nbrs in entity_neighbors), dtype=np.int64,
        count=n_ent)
    tot_e = int(np.sum(deg))
    if tot_e == 0:
        return tuple(() for _ in range(n_ent)), np.zeros(n_ent + 1,
            dtype=np.int32), np.zeros(0, dtype=np.int32)
    dst_e = np.fromiter((int(nb) for nbrs in entity_neighbors for nb in nbrs),
        dtype=np.int32, count=tot_e)

    def _keep_all() -> tuple[Sequence[Sequence[int]], np.ndarray, np.ndarray]:
        indptr = np.zeros(n_ent + 1, dtype=np.int32)
        np.cumsum(deg, out=indptr[1:])
        nbrs_t = (
            entity_neighbors
            if (isinstance(entity_neighbors,
            tuple) and (n_ent == 0 or isinstance(entity_neighbors[0], tuple)))
            else tuple(tuple(int(nb) for nb in r) for r in entity_neighbors)
        )
        return nbrs_t, indptr, np.ascontiguousarray(dst_e, dtype=np.int32)

    if entity_normals is None:
        return _keep_all()
    src_e = np.repeat(np.arange(n_ent, dtype=np.int64), deg)
    keep = np.einsum("ij,ij->i", entity_normals[src_e],
        entity_normals[dst_e]) >= float(crease_cos)
    if bool(np.all(keep)):
        return _keep_all()
    kept_dst = np.ascontiguousarray(dst_e[keep], dtype=np.int32)
    indptr = np.zeros(n_ent + 1, dtype=np.int32)
    np.cumsum(np.bincount(src_e[keep], minlength=n_ent), out=indptr[1:])
    dst_list, ip_list = kept_dst.tolist(), indptr.tolist()
    return tuple(tuple(dst_list[ip_list[i] : ip_list[i
        + 1]]) for i in range(n_ent)), indptr, kept_dst


def _prefilter_entity_neighbors(
    entity_neighbors: Sequence[Sequence[int]], entity_normals: np.ndarray | None,
    crease_cos: float
) -> Sequence[Sequence[int]]:
    """Pre-filter mesh entity adjacency by crease normal alignment once."""
    return _prefilter_entity_neighbors_csr(entity_neighbors, entity_normals,
        crease_cos)[0]


def _compute_boundary_entities(
    elem_ids: frozenset[int],
    filtered_neighbors: Sequence[Sequence[int]] | None,
    straddling_entities: frozenset[int] = frozenset(),
) -> frozenset[int]:
    """Return subset of ``elem_ids`` adjacent to entities outside the sheet."""
    if not elem_ids or filtered_neighbors is None:
        return elem_ids
    return frozenset(
        e_id for e_id in elem_ids
        if e_id in straddling_entities
        or any(nb not in elem_ids for nb in filtered_neighbors[e_id])
    )


def _compute_element_normals(
    node_elem: np.ndarray, normals: np.ndarray, weights: np.ndarray, n_elems: int
) -> np.ndarray:
    """Compute area-weighted unit normal vector for each mesh element."""
    acc = np.zeros((n_elems, int(normals.shape[1])), dtype=np.float64)
    np.add.at(acc, node_elem, normals * weights[:, None])
    norms = np.linalg.norm(acc, axis=1, keepdims=True)
    if np.any(norms[:, 0] <= 1e-30):
        np.add.at(acc, node_elem, normals)
        norms = np.linalg.norm(acc, axis=1, keepdims=True)
    return acc / np.maximum(norms, 1e-30)


def _refine_component_normal_wrap(
    g_idx: np.ndarray, normals_loc: np.ndarray | None, *, normal_threshold: float,
    max_splits: int
) -> list[np.ndarray]:
    """Split a connected sheet only when it wraps around opposite normals."""
    if normals_loc is None or g_idx.size < 2:
        return [g_idx]
    sub = _partition_normal_sheets(normals_loc[g_idx], threshold=normal_threshold,
        max_splits=max_splits)
    return [g_idx] if len(sub) <= 1 else [g_idx[sg] for sg in sub]


def _partition_mesh_topology_sheets(
    orig_idx: np.ndarray,
    normals_loc: np.ndarray | None,
    *,
    node_elem: np.ndarray | None,
    element_neighbors: Sequence[Sequence[int]] | None,
    elem_normals: np.ndarray | None,
    node_neighbors: Sequence[Sequence[int]] | None,
    surface_component_ids: np.ndarray | None,
    crease_cos: float,
    normal_threshold: float,
    max_splits: int,
) -> list[tuple[np.ndarray, frozenset[int], int]]:
    """Partition leaf-box nodes into topological surface sheets via box-local BFS."""
    m = int(orig_idx.size)
    if m == 0:
        return []
    u_nrm = None if normals_loc is None else _unit_normals(normals_loc)
    raw_components: list[tuple[np.ndarray, frozenset[int], int]] = []

    if node_elem is not None and element_neighbors is not None:
        e_loc = node_elem[orig_idx]
        elem_to_pos: dict[int, list[int]] = {}
        for pos in range(m):
            elem_to_pos.setdefault(int(e_loc[pos]), []).append(pos)
        local_elems = sorted(elem_to_pos)
        local_set = set(local_elems)
        comp_of = (
            {eid: int(surface_component_ids[orig_idx[pl[0]]]) for eid,
            pl in elem_to_pos.items()}
            if surface_component_ids is not None
            else {}
        )
        visited_e: set[int] = set()
        for e0 in local_elems:
            if e0 in visited_e:
                continue
            visited_e.add(e0)
            stack, comp_e, c0 = [e0], [], comp_of.get(e0, -1)
            while stack:
                ec = stack.pop()
                comp_e.append(ec)
                for en in element_neighbors[ec]:
                    en_i = int(en)
                    if (
                        en_i in visited_e or en_i not in local_set
                        or (surface_component_ids is not None and comp_of.get(en_i,
                        -1) != c0)
                        or (elem_normals is not None
                        and float(np.dot(elem_normals[ec],
                        elem_normals[en_i])) < crease_cos)
                    ):
                        continue
                    visited_e.add(en_i)
                    stack.append(en_i)
            raw_components.append(
                (np.asarray(sorted(p for ec in comp_e for p in elem_to_pos[ec]),
                dtype=np.int64), frozenset(comp_e), c0))
    elif node_neighbors is not None:
        orig_to_pos = {int(orig_idx[pos]): pos for pos in range(m)}
        visited_n = [False] * m
        for p0 in range(m):
            if visited_n[p0]:
                continue
            visited_n[p0] = True
            stack, comp_pos = [p0], []
            c0 = int(
                surface_component_ids[
                    orig_idx[p0]]) if surface_component_ids is not None else -1
            while stack:
                pc = stack.pop()
                comp_pos.append(pc)
                for gn in node_neighbors[int(orig_idx[pc])]:
                    pn = orig_to_pos.get(int(gn))
                    if (
                        pn is None or visited_n[pn]
                        or (surface_component_ids is not None
                        and int(surface_component_ids[int(gn)]) != c0)
                        or (u_nrm is not None and float(np.dot(u_nrm[pc],
                        u_nrm[pn])) < crease_cos)
                    ):
                        continue
                    visited_n[pn] = True
                    stack.append(pn)
            comp_pos.sort()
            raw_components.append((np.asarray(comp_pos, dtype=np.int64),
                frozenset(int(orig_idx[i]) for i in comp_pos), c0))
    elif surface_component_ids is not None:
        c_loc = surface_component_ids[orig_idx]
        raw_components = [(np.nonzero(c_loc == cid)[0].astype(np.int64), frozenset(),
            int(cid)) for cid in np.unique(c_loc)]
    else:
        raw_components = [(np.arange(m, dtype=np.int64), frozenset(), -1)]

    out: list[tuple[np.ndarray, frozenset[int], int]] = []
    for pos_arr, ent_set, cid in raw_components:
        sub_g = _refine_component_normal_wrap(pos_arr, u_nrm,
            normal_threshold=normal_threshold, max_splits=max_splits)
        if len(sub_g) == 1:
            out.append((pos_arr, ent_set, cid))
        else:
            for sg in sub_g:
                sg_ent = (
                    frozenset(int(node_elem[orig_idx[i]]) for i in sg)
                    if (node_elem is not None and element_neighbors is not None)
                    else (frozenset(int(orig_idx[i]) for i in sg)
                    if node_neighbors is not None else ent_set)
                )
                out.append((sg, sg_ent, cid))
    out.sort(key=lambda item: int(item[0][0]) if item[0].size > 0 else -1)
    return out


def _partition_point_cloud_6d_sheets(
    coords_loc: np.ndarray,
    normals_loc: np.ndarray,
    box_extent: float,
    *,
    cos_tol: float = 0.5,
    normal_threshold: float = -0.3,
    max_splits: int = 2,
) -> tuple[list[np.ndarray], float, float]:
    """Partition leaf-box point cloud into local sheets via a 6D ``(x, n)`` graph."""
    m = int(coords_loc.shape[0])
    if m <= 1:
        return [np.arange(m, dtype=np.int64)], float(box_extent), math.inf
    u_nrm = _unit_normals(normals_loc)
    dist, cdot, dn, emid = _pair_6d_coplanarity(coords_loc, u_nrm, coords_loc, u_nrm)
    aligned = (cdot > float(cos_tol)) & (~np.eye(m, dtype=bool))
    stacked = aligned & (emid > 0.65) & (dist > 1e-12)
    dn_cap = math.inf
    if np.any(stacked):
        min_gap = np.min(np.where(stacked, dn, np.inf), axis=1)
        valid_gaps = min_gap[np.isfinite(min_gap)]
        if valid_gaps.size > 0:
            dn_cap = 0.45 * float(np.percentile(valid_gaps, 25))
    valid = aligned & (emid <= 0.45) & ((dn <= dn_cap) if math.isfinite(dn_cap)
        else True)
    fin = np.min(np.where(valid, dist, np.inf), axis=1)
    fin = fin[np.isfinite(fin)]
    if fin.size > 0:
        est_spacing = float(np.percentile(fin, 90))
        r_loc = min(0.75 * float(box_extent), max(3.0 * est_spacing, 1e-12))
    else:
        est_spacing, r_loc = 0.25 * float(box_extent), 0.5 * float(box_extent)
    adj = valid & (dist <= r_loc)
    adj |= adj.T
    groups = [
        sg
        for comp in _connected_components_from_adj(m,
        [np.nonzero(adj[u])[0].tolist() for u in range(m)])
        for sg in _refine_component_normal_wrap(np.asarray(comp, dtype=np.int64),
        u_nrm, normal_threshold=normal_threshold, max_splits=max_splits)
    ]
    groups.sort(key=lambda arr: int(arr[0]) if arr.size > 0 else -1)
    return groups, est_spacing, dn_cap


def _group_child_sheets_topology(
    child_entries: list[tuple[int, _LocalSheetMeta]],
    *,
    child_grid_coords: np.ndarray,
    child_centers: np.ndarray,
    child_box_extent: float,
    pts_p: np.ndarray,
    nrms_p: np.ndarray | None,
    has_mesh_adj: bool,
    entity_neighbors: Sequence[Sequence[int]] | None,
    entity_normals: np.ndarray | None,
    has_comp_ids: bool,
    crease_cos: float,
    normal_threshold: float,
    max_splits: int,
) -> list[np.ndarray]:
    """Merge sibling child sheets into connected parent sheets."""
    n_ent = len(child_entries)
    if n_ent <= 1:
        return [np.arange(n_ent, dtype=np.int64)]
    adj_list: list[set[int]] = [set() for _ in range(n_ent)]

    def _link(ei: int, ej: int) -> None:
        ci, mi = child_entries[ei]
        cj, mj = child_entries[ej]
        if cj != ci and not (has_comp_ids and mi.comp_id != mj.comp_id):
            adj_list[ei].add(ej)
            adj_list[ej].add(ei)

    if has_mesh_adj and entity_neighbors is not None:
        ent_to_sheets: dict[int, list[int]] = {}
        b_sets = [meta.boundary_elem_ids or meta.elem_ids for _,
            meta in child_entries]
        for ei, be in enumerate(b_sets):
            for ent_id in be:
                ent_to_sheets.setdefault(ent_id, []).append(ei)
        for ei, be in enumerate(b_sets):
            for ent_id in be:
                for ej in ent_to_sheets.get(ent_id, ()):
                    if ej > ei:
                        _link(ei, ej)
                for nb_ent in entity_neighbors[ent_id]:
                    targets = ent_to_sheets.get(nb_ent)
                    if not targets or (entity_normals is not None
                        and float(np.dot(entity_normals[ent_id],
                        entity_normals[nb_ent])) < crease_cos):
                        continue
                    for ej in targets:
                        if ej != ei:
                            _link(ei, ej)
    elif nrms_p is not None:
        parent_dn_cap, dim = min((m.dn_cap for _, m in child_entries),
            default=math.inf), int(pts_p.shape[1])
        for ei in range(n_ent):
            ci, mi = child_entries[ei]
            idx_i = mi.node_idx
            if idx_i is None or idx_i.size == 0:
                continue
            for ej in range(ei + 1, n_ent):
                cj, mj = child_entries[ej]
                idx_j = mj.node_idx
                if (
                    cj == ci or (has_comp_ids and mi.comp_id != mj.comp_id)
                    or idx_j is None or idx_j.size == 0
                ):
                    continue
                r_merge = min(0.75 * float(child_box_extent),
                    3.0 * max(mi.spacing, mj.spacing, 1e-12))
                g_diff = child_grid_coords[ci] != child_grid_coords[cj]
                xi, xj = pts_p[idx_i], pts_p[idx_j]
                mask_i, mask_j = np.ones(idx_i.size, dtype=bool), np.ones(idx_j.size,
                    dtype=bool)
                for ax in range(dim):
                    if g_diff[ax]:
                        mid = 0.5 * (float(child_centers[ci,
                            ax]) + float(child_centers[cj, ax]))
                        mask_i &= np.abs(xi[:, ax] - mid) <= r_merge
                        mask_j &= np.abs(xj[:, ax] - mid) <= r_merge
                if not np.any(mask_i) or not np.any(mask_j):
                    continue
                si, sj = idx_i[mask_i], idx_j[mask_j]
                if si.size > 128:
                    si = si[np.linspace(0, si.size - 1, 128, dtype=np.int64)]
                if sj.size > 128:
                    sj = sj[np.linspace(0, sj.size - 1, 128, dtype=np.int64)]
                dist, cdot, dn, emid = _pair_6d_coplanarity(pts_p[si],
                    _unit_normals(nrms_p[si]), pts_p[sj], _unit_normals(nrms_p[sj]))
                close = dist <= r_merge
                if not np.any(close):
                    continue
                pair_cap = min(mi.dn_cap, mj.dn_cap, parent_dn_cap)
                stacked = close & (cdot > crease_cos) & (emid > 0.65) & (
                    dist > 1e-12)
                if np.any(stacked):
                    pair_cap = min(pair_cap,
                        0.45 * float(np.percentile(dn[stacked], 25)))
                if np.any(
                    close & (cdot > crease_cos) & (emid <= 0.45) & ((dn <= pair_cap)
                    if math.isfinite(pair_cap) else True)):
                    adj_list[ei].add(ej)
                    adj_list[ej].add(ei)
    elif has_comp_ids:
        for ei in range(n_ent):
            for ej in range(ei + 1, n_ent):
                _link(ei, ej)

    cs_nrms = np.vstack([m.mean_nrm for _,
        m in child_entries]) if nrms_p is not None else None
    groups = [
        sg
        for comp in _connected_components_from_adj(n_ent, adj_list)
        for sg in _refine_component_normal_wrap(np.asarray(comp, dtype=np.int64),
        cs_nrms, normal_threshold=normal_threshold, max_splits=max_splits)
    ]
    groups.sort(key=lambda arr: int(arr[0]) if arr.size > 0 else -1)
    return groups
