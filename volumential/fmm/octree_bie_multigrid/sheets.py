# SPDX-License-Identifier: MIT
"""Topology- and normal-aware local surface-sheet partitioning utilities."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def _partition_normal_sheets(
    normals_arr: np.ndarray,
    *,
    threshold: float = -0.3,
    max_splits: int = 2,
) -> list[np.ndarray]:
    """Partition unit normal vectors into coherent hemisphere/quadrant sheets.

    Whenever a group contains opposite-facing normals
    (``min(n_i . n_j) < threshold``), splits the group via deterministic
    spherical 2-means seeded by the most anti-parallel normal pair. Repeats up
    to ``max_splits`` rounds so parallel gaps and flat ribbons split into 2
    sheets while circular thin cross-sections split into up to 4 quadrants.
    """
    m = int(normals_arr.shape[0])
    if m <= 1:
        return [np.arange(m, dtype=np.int64)]
    norms = np.linalg.norm(normals_arr, axis=1, keepdims=True)
    u_nrm = normals_arr / np.maximum(norms, 1e-30)

    groups: list[np.ndarray] = [np.arange(m, dtype=np.int64)]
    for _ in range(int(max_splits)):
        next_groups: list[np.ndarray] = []
        changed = False
        for g in groups:
            if g.size < 2:
                next_groups.append(g)
                continue
            ng = u_nrm[g]
            mean_n = np.sum(ng, axis=0)
            mean_norm = float(np.linalg.norm(mean_n))
            if mean_norm > 1e-14:
                cos_cap = (
                    math.sqrt(max(0.0, 0.5 * (1.0 + float(threshold)))) + 1e-12
                )
                if float(np.min(ng @ (mean_n / mean_norm))) >= cos_cap:
                    next_groups.append(g)
                    continue
            dots = ng @ ng.T
            flat_min = int(np.argmin(dots))
            i0, j0 = divmod(flat_min, int(g.size))
            if float(dots[i0, j0]) >= float(threshold):
                next_groups.append(g)
                continue

            c0 = ng[i0].copy()
            c1 = ng[j0].copy()
            mask = np.ones(g.size, dtype=bool)
            for _it in range(6):
                d0 = ng @ c0
                d1 = ng @ c1
                new_mask = d0 >= d1
                if not np.any(new_mask) or np.all(new_mask):
                    break
                if _it > 0 and np.array_equal(new_mask, mask):
                    break
                mask = new_mask
                m0 = np.sum(ng[mask], axis=0)
                m1 = np.sum(ng[~mask], axis=0)
                n0 = float(np.linalg.norm(m0))
                n1 = float(np.linalg.norm(m1))
                if n0 > 1e-14:
                    c0 = m0 / n0
                if n1 > 1e-14:
                    c1 = m1 / n1

            if not np.any(mask) or np.all(mask):
                next_groups.append(g)
                continue

            g0 = g[mask]
            g1 = g[~mask]
            # Canonical deterministic ordering
            diff_c = c0 - c1
            lead = int(np.argmax(np.abs(diff_c)))
            if float(diff_c[lead]) < 0.0:
                g0, g1 = g1, g0
            next_groups.append(g0)
            next_groups.append(g1)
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
    """Pre-filter mesh entity adjacency by crease alignment into tuple + CSR.

    Returns ``(filtered_neighbors, indptr_i32, indices_i32)`` while avoiding
    per-edge Python loops on large meshes.
    """
    n_ent = len(entity_neighbors)
    deg = np.fromiter(
        (len(nbrs) for nbrs in entity_neighbors), dtype=np.int64, count=n_ent
    )
    tot_e = int(np.sum(deg))
    if tot_e == 0:
        empty_t = tuple(() for _ in range(n_ent))
        return (
            empty_t,
            np.zeros(n_ent + 1, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
        )
    dst_e = np.fromiter(
        (int(nb) for nbrs in entity_neighbors for nb in nbrs),
        dtype=np.int32,
        count=tot_e,
    )
    if entity_normals is None:
        indptr = np.zeros(n_ent + 1, dtype=np.int32)
        np.cumsum(deg, out=indptr[1:])
        nbrs_t = (
            entity_neighbors
            if (
                isinstance(entity_neighbors, tuple)
                and (n_ent == 0 or isinstance(entity_neighbors[0], tuple))
            )
            else tuple(tuple(int(nb) for nb in r) for r in entity_neighbors)
        )
        return nbrs_t, indptr, np.ascontiguousarray(dst_e, dtype=np.int32)
    src_e = np.repeat(np.arange(n_ent, dtype=np.int64), deg)
    dots = np.einsum("ij,ij->i", entity_normals[src_e], entity_normals[dst_e])
    keep = dots >= float(crease_cos)
    if bool(np.all(keep)):
        indptr = np.zeros(n_ent + 1, dtype=np.int32)
        np.cumsum(deg, out=indptr[1:])
        nbrs_t = (
            entity_neighbors
            if (
                isinstance(entity_neighbors, tuple)
                and (n_ent == 0 or isinstance(entity_neighbors[0], tuple))
            )
            else tuple(tuple(int(nb) for nb in r) for r in entity_neighbors)
        )
        return nbrs_t, indptr, np.ascontiguousarray(dst_e, dtype=np.int32)
    kept_src = src_e[keep]
    kept_dst = np.ascontiguousarray(dst_e[keep], dtype=np.int32)
    counts = np.bincount(kept_src, minlength=n_ent)
    indptr = np.zeros(n_ent + 1, dtype=np.int32)
    np.cumsum(counts, out=indptr[1:])
    dst_list = kept_dst.tolist()
    ip_list = indptr.tolist()
    nbrs_out = tuple(
        tuple(dst_list[ip_list[i] : ip_list[i + 1]]) for i in range(n_ent)
    )
    return nbrs_out, indptr, kept_dst


def _prefilter_entity_neighbors(
    entity_neighbors: Sequence[Sequence[int]],
    entity_normals: np.ndarray | None,
    crease_cos: float,
) -> Sequence[Sequence[int]]:
    """Pre-filter mesh entity adjacency by crease normal alignment once.

    Eliminates millions of repeated Python ``np.dot`` calls during leaf sheet
    BFS, upward child-sheet merging, and sheet-split vertex connectivity.
    """
    return _prefilter_entity_neighbors_csr(
        entity_neighbors, entity_normals, crease_cos
    )[0]


def _compute_boundary_entities(
    elem_ids: frozenset[int],
    filtered_neighbors: Sequence[Sequence[int]] | None,
    straddling_entities: frozenset[int] = frozenset(),
) -> frozenset[int]:
    """Return subset of ``elem_ids`` adjacent to entities outside the sheet."""
    if not elem_ids or filtered_neighbors is None:
        return elem_ids
    b_ids: list[int] = []
    for e_id in elem_ids:
        if e_id in straddling_entities:
            b_ids.append(e_id)
            continue
        for nb in filtered_neighbors[e_id]:
            if nb not in elem_ids:
                b_ids.append(e_id)
                break
    return frozenset(b_ids)


def _compute_element_normals(
    node_elem: np.ndarray,
    normals: np.ndarray,
    weights: np.ndarray,
    n_elems: int,
) -> np.ndarray:
    """Compute area-weighted unit normal vector for each mesh element."""
    dim = int(normals.shape[1])
    acc = np.zeros((n_elems, dim), dtype=np.float64)
    wn = normals * weights[:, None]
    np.add.at(acc, node_elem, wn)
    norms = np.linalg.norm(acc, axis=1, keepdims=True)
    # Fallback for any zero-weight element
    zero_mask = norms[:, 0] <= 1e-30
    if np.any(zero_mask):
        np.add.at(acc, node_elem, normals)
        norms = np.linalg.norm(acc, axis=1, keepdims=True)
    return acc / np.maximum(norms, 1e-30)


def _refine_component_normal_wrap(
    g_idx: np.ndarray,
    normals_loc: np.ndarray | None,
    *,
    normal_threshold: float,
    max_splits: int,
) -> list[np.ndarray]:
    """Split a connected sheet only when it wraps around opposite normals."""
    if normals_loc is None or g_idx.size < 2:
        return [g_idx]
    sub = _partition_normal_sheets(
        normals_loc[g_idx], threshold=normal_threshold, max_splits=max_splits
    )
    if len(sub) <= 1:
        return [g_idx]
    return [g_idx[sg] for sg in sub]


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
    """Partition leaf-box nodes into topological surface sheets via box-local BFS.

    Uses element-level adjacency (when ``node_elem`` and ``element_neighbors``
    are provided) or direct node-level adjacency (``node_neighbors``),
    respecting optional ``surface_component_ids`` and crease angle threshold
    ``crease_cos``. Any connected sheet that still wraps around opposite
    normals (``n_i . n_j < normal_threshold``) is further split so thin
    closed tubes and ribbons separate cleanly.

    Returns a list of ``(local_node_indices, entity_id_set, comp_id)``.
    """
    m = int(orig_idx.size)
    if m == 0:
        return []
    u_nrm: np.ndarray | None = None
    if normals_loc is not None:
        norms = np.linalg.norm(normals_loc, axis=1, keepdims=True)
        u_nrm = normals_loc / np.maximum(norms, 1e-30)

    raw_components: list[tuple[np.ndarray, frozenset[int], int]] = []

    if node_elem is not None and element_neighbors is not None:
        e_loc = node_elem[orig_idx]
        elem_to_pos: dict[int, list[int]] = {}
        for pos in range(m):
            elem_to_pos.setdefault(int(e_loc[pos]), []).append(pos)
        local_elems = sorted(elem_to_pos.keys())
        local_set = set(local_elems)

        comp_of_elem: dict[int, int] = {}
        if surface_component_ids is not None:
            for e_id, pos_l in elem_to_pos.items():
                comp_of_elem[e_id] = int(surface_component_ids[orig_idx[pos_l[0]]])

        visited_e: set[int] = set()
        for e0 in local_elems:
            if e0 in visited_e:
                continue
            visited_e.add(e0)
            queue = [e0]
            comp_elems: list[int] = []
            c0 = comp_of_elem.get(e0, -1)
            while queue:
                ec = queue.pop()
                comp_elems.append(ec)
                for en in element_neighbors[ec]:
                    en_i = int(en)
                    if en_i in visited_e or en_i not in local_set:
                        continue
                    if surface_component_ids is not None and (
                        comp_of_elem.get(en_i, -1) != c0
                    ):
                        continue
                    if elem_normals is not None:
                        dot_e = float(np.dot(elem_normals[ec], elem_normals[en_i]))
                        if dot_e < crease_cos:
                            continue
                    visited_e.add(en_i)
                    queue.append(en_i)
            pos_all: list[int] = []
            for ec in comp_elems:
                pos_all.extend(elem_to_pos[ec])
            pos_all.sort()
            raw_components.append(
                (np.asarray(pos_all, dtype=np.int64), frozenset(comp_elems), c0)
            )
    elif node_neighbors is not None:
        orig_to_pos: dict[int, int] = {
            int(orig_idx[pos]): pos for pos in range(m)
        }
        visited_n = np.zeros(m, dtype=bool)
        for p0 in range(m):
            if visited_n[p0]:
                continue
            visited_n[p0] = True
            queue = [p0]
            comp_pos: list[int] = []
            c0 = (
                int(surface_component_ids[orig_idx[p0]])
                if surface_component_ids is not None
                else -1
            )
            while queue:
                pc = queue.pop()
                comp_pos.append(pc)
                gc = int(orig_idx[pc])
                for gn in node_neighbors[gc]:
                    pn = orig_to_pos.get(int(gn))
                    if pn is None or visited_n[pn]:
                        continue
                    if surface_component_ids is not None and (
                        int(surface_component_ids[int(gn)]) != c0
                    ):
                        continue
                    if (
                        u_nrm is not None
                        and float(np.dot(u_nrm[pc], u_nrm[pn])) < crease_cos
                    ):
                        continue
                    visited_n[pn] = True
                    queue.append(pn)
            comp_pos.sort()
            pos_arr = np.asarray(comp_pos, dtype=np.int64)
            ent_set = frozenset(int(orig_idx[i]) for i in comp_pos)
            raw_components.append((pos_arr, ent_set, c0))
    elif surface_component_ids is not None:
        c_loc = surface_component_ids[orig_idx]
        for cid in np.unique(c_loc):
            pos_arr = np.nonzero(c_loc == cid)[0].astype(np.int64)
            raw_components.append((pos_arr, frozenset(), int(cid)))
    else:
        raw_components.append((np.arange(m, dtype=np.int64), frozenset(), -1))

    # Refine any single topological component that wraps around opposite normals
    out: list[tuple[np.ndarray, frozenset[int], int]] = []
    for pos_arr, ent_set, cid in raw_components:
        sub_groups = _refine_component_normal_wrap(
            pos_arr,
            u_nrm,
            normal_threshold=normal_threshold,
            max_splits=max_splits,
        )
        if len(sub_groups) == 1:
            out.append((pos_arr, ent_set, cid))
        else:
            for sg in sub_groups:
                if node_elem is not None and element_neighbors is not None:
                    sg_ent = frozenset(int(node_elem[orig_idx[i]]) for i in sg)
                elif node_neighbors is not None:
                    sg_ent = frozenset(int(orig_idx[i]) for i in sg)
                else:
                    sg_ent = ent_set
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
    """Partition leaf-box point cloud into local sheets via a 6D ``(x, n)`` graph.

    Connects nodes ``(i, j)`` inside a leaf box iff they are spatially local,
    normal-aligned (``n_i . n_j > cos_tol``), and midpoint-normal coplanar
    (automatically detecting stacked parallel or concentric sheets with
    identical outward normals via steep normal-aligned pairs).

    Returns ``(sheet_groups, est_local_spacing, est_dn_cap)``.
    """
    m = int(coords_loc.shape[0])
    if m <= 1:
        return [np.arange(m, dtype=np.int64)], float(box_extent), math.inf

    norms = np.linalg.norm(normals_loc, axis=1, keepdims=True)
    u_nrm = normals_loc / np.maximum(norms, 1e-30)

    diff = coords_loc[None, :, :] - coords_loc[:, None, :]
    dist = np.linalg.norm(diff, axis=-1)
    cdot = np.clip(u_nrm @ u_nrm.T, -1.0, 1.0)
    nsum = u_nrm[:, None, :] + u_nrm[None, :, :]
    nnorm = np.linalg.norm(nsum, axis=-1, keepdims=True)
    nmid = nsum / np.maximum(nnorm, 1e-12)
    dn = np.abs(np.sum(diff * nmid, axis=-1))
    emid = dn / np.maximum(dist, 1e-30)

    eye_mask = ~np.eye(m, dtype=bool)
    aligned = (cdot > float(cos_tol)) & eye_mask

    # Detect normal-stacked sheets (parallel/concentric shells with n_i . n_j ~ +1)
    stacked = aligned & (emid > 0.65) & (dist > 1e-12)
    dn_cap = math.inf
    if np.any(stacked):
        stacked_dn = np.where(stacked, dn, np.inf)
        min_per_node = np.min(stacked_dn, axis=1)
        valid_gaps = min_per_node[np.isfinite(min_per_node)]
        if valid_gaps.size > 0:
            delta_est = float(np.percentile(valid_gaps, 25))
            dn_cap = 0.45 * delta_est

    # Tangent-plane coplanar & normal-aligned candidate edges
    valid = aligned & (emid <= 0.45)
    if math.isfinite(dn_cap):
        valid = valid & (dn <= dn_cap)

    valid_dist = np.where(valid, dist, np.inf)
    nn1 = np.min(valid_dist, axis=1)
    fin = nn1[np.isfinite(nn1)]
    if fin.size > 0:
        est_spacing = float(np.percentile(fin, 90))
        r_loc = min(0.75 * float(box_extent), max(3.0 * est_spacing, 1e-12))
    else:
        est_spacing = 0.25 * float(box_extent)
        r_loc = 0.5 * float(box_extent)

    adj = valid & (dist <= r_loc)
    adj = adj | adj.T

    visited = np.zeros(m, dtype=bool)
    groups: list[np.ndarray] = []
    for start in range(m):
        if visited[start]:
            continue
        visited[start] = True
        stack = [start]
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            nbrs = np.nonzero(adj[u] & (~visited))[0]
            for v in nbrs:
                vi = int(v)
                visited[vi] = True
                stack.append(vi)
        comp.sort()
        g = np.asarray(comp, dtype=np.int64)
        groups.extend(
            _refine_component_normal_wrap(
                g,
                u_nrm,
                normal_threshold=normal_threshold,
                max_splits=max_splits,
            )
        )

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
    """Merge sibling child sheets into connected parent sheets.

    Two child sheets merge inside a parent box ONLY when they lie in distinct
    child boxes and connect across the shared child-box boundary via mesh
    adjacency (or 6D boundary proximity + aligned-normal coplanarity for point
    clouds). Sheets that were already disconnected inside a child box or belong
    to disjoint surface components are never fused.
    """
    n_ent = len(child_entries)
    if n_ent <= 1:
        return [np.arange(n_ent, dtype=np.int64)]

    adj_list: list[set[int]] = [set() for _ in range(n_ent)]

    if has_mesh_adj and entity_neighbors is not None:
        # O(sum |dE_c| * deg) cross-child-face mesh adjacency on boundary entities
        ent_to_sheets: dict[int, list[int]] = {}
        b_sets: list[frozenset[int]] = []
        for ei, (_, meta) in enumerate(child_entries):
            be = meta.boundary_elem_ids if meta.boundary_elem_ids else meta.elem_ids
            b_sets.append(be)
            for ent_id in be:
                ent_to_sheets.setdefault(ent_id, []).append(ei)

        for ei, (ci, meta_i) in enumerate(child_entries):
            for ent_id in b_sets[ei]:
                # Shared straddling element across child-box boundary
                for ej in ent_to_sheets.get(ent_id, ()):
                    if ej <= ei:
                        continue
                    cj, meta_j = child_entries[ej]
                    if cj == ci:
                        continue
                    if has_comp_ids and meta_i.comp_id != meta_j.comp_id:
                        continue
                    adj_list[ei].add(ej)
                    adj_list[ej].add(ei)
                # Touching neighbor elements across child-box boundary
                for nb_ent in entity_neighbors[ent_id]:
                    targets = ent_to_sheets.get(nb_ent)
                    if not targets:
                        continue
                    if entity_normals is not None:
                        dot_e = float(
                            np.dot(entity_normals[ent_id], entity_normals[nb_ent])
                        )
                        if dot_e < crease_cos:
                            continue
                    for ej in targets:
                        if ej == ei:
                            continue
                        cj, meta_j = child_entries[ej]
                        if cj == ci:
                            continue
                        if has_comp_ids and meta_i.comp_id != meta_j.comp_id:
                            continue
                        adj_list[ei].add(ej)
                        adj_list[ej].add(ei)
    elif nrms_p is not None:
        # Point-cloud 6D boundary-strip continuity check across sibling faces
        parent_dn_cap = min((m.dn_cap for _, m in child_entries), default=math.inf)
        # Also detect newly visible normal-stacked sheets across child boundaries
        # if no finite dn_cap was inherited yet
        dim = int(pts_p.shape[1])
        for ei in range(n_ent):
            ci, meta_i = child_entries[ei]
            idx_i = meta_i.node_idx
            if idx_i is None or idx_i.size == 0:
                continue
            for ej in range(ei + 1, n_ent):
                cj, meta_j = child_entries[ej]
                if cj == ci:
                    continue
                if has_comp_ids and meta_i.comp_id != meta_j.comp_id:
                    continue
                idx_j = meta_j.node_idx
                if idx_j is None or idx_j.size == 0:
                    continue

                sp_max = max(meta_i.spacing, meta_j.spacing, 1e-12)
                r_merge = min(0.75 * float(child_box_extent), 3.0 * sp_max)

                # Filter to boundary strip along shared child-box planes
                g_diff = child_grid_coords[ci] != child_grid_coords[cj]
                xi = pts_p[idx_i]
                xj = pts_p[idx_j]
                mask_i = np.ones(idx_i.size, dtype=bool)
                mask_j = np.ones(idx_j.size, dtype=bool)
                for ax in range(dim):
                    if g_diff[ax]:
                        mid_ax = 0.5 * (
                            float(child_centers[ci, ax])
                            + float(child_centers[cj, ax])
                        )
                        mask_i &= np.abs(xi[:, ax] - mid_ax) <= r_merge
                        mask_j &= np.abs(xj[:, ax] - mid_ax) <= r_merge
                if not np.any(mask_i) or not np.any(mask_j):
                    continue

                si = idx_i[mask_i]
                sj = idx_j[mask_j]
                # Cap extreme strip sizes deterministically for O(1) cost
                if si.size > 128:
                    si = si[np.linspace(0, si.size - 1, 128, dtype=np.int64)]
                if sj.size > 128:
                    sj = sj[np.linspace(0, sj.size - 1, 128, dtype=np.int64)]

                pi = pts_p[si]
                pj = pts_p[sj]
                ni_raw = nrms_p[si]
                nj_raw = nrms_p[sj]
                ni = ni_raw / np.maximum(
                    np.linalg.norm(ni_raw, axis=1, keepdims=True), 1e-30
                )
                nj = nj_raw / np.maximum(
                    np.linalg.norm(nj_raw, axis=1, keepdims=True), 1e-30
                )

                diff = pj[None, :, :] - pi[:, None, :]
                dist = np.linalg.norm(diff, axis=-1)
                close = dist <= r_merge
                if not np.any(close):
                    continue
                cdot = np.clip(ni @ nj.T, -1.0, 1.0)
                nsum = ni[:, None, :] + nj[None, :, :]
                nnorm = np.linalg.norm(nsum, axis=-1, keepdims=True)
                nmid = nsum / np.maximum(nnorm, 1e-12)
                dn = np.abs(np.sum(diff * nmid, axis=-1))
                emid = dn / np.maximum(dist, 1e-30)

                pair_cap = min(meta_i.dn_cap, meta_j.dn_cap, parent_dn_cap)
                stacked_pair = close & (cdot > crease_cos) & (emid > 0.65) & (
                    dist > 1e-12
                )
                if np.any(stacked_pair):
                    pair_stack_cap = 0.45 * float(
                        np.percentile(dn[stacked_pair], 25)
                    )
                    pair_cap = min(pair_cap, pair_stack_cap)
                ok = close & (cdot > crease_cos) & (emid <= 0.45)
                if math.isfinite(pair_cap):
                    ok = ok & (dn <= pair_cap)
                if np.any(ok):
                    adj_list[ei].add(ej)
                    adj_list[ej].add(ei)
    elif has_comp_ids:
        # Component IDs only (without normals or mesh adjacency): merge matching IDs
        for ei in range(n_ent):
            ci, meta_i = child_entries[ei]
            for ej in range(ei + 1, n_ent):
                cj, meta_j = child_entries[ej]
                if cj != ci and meta_i.comp_id == meta_j.comp_id:
                    adj_list[ei].add(ej)
                    adj_list[ej].add(ei)

    # BFS connected components of child sheets
    visited = np.zeros(n_ent, dtype=bool)
    groups: list[np.ndarray] = []
    cs_nrms = (
        np.vstack([m.mean_nrm for _, m in child_entries])
        if nrms_p is not None
        else None
    )
    for start in range(n_ent):
        if visited[start]:
            continue
        visited[start] = True
        stack = [start]
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj_list[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        comp.sort()
        g = np.asarray(comp, dtype=np.int64)
        # Never allow a merged coarse sheet to wrap around opposite normals
        if cs_nrms is not None and g.size >= 2:
            sub_g = _partition_normal_sheets(
                cs_nrms[g], threshold=normal_threshold, max_splits=max_splits
            )
            for sg in sub_g:
                groups.append(g[sg])
        else:
            groups.append(g)

    groups.sort(key=lambda arr: int(arr[0]) if arr.size > 0 else -1)
    return groups
