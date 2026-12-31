# SPDX-License-Identifier: MIT
"""C^0 trilinear octree hat basis and sheet-split vertex topology."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np
from scipy import sparse as sps

from volumential.fmm.octree_bie_multigrid.sheets import (
    _connected_components_from_adj,
    _LocalSheetMeta,
    _pair_6d_coplanarity,
    _unit_normals,
)
from volumential.tree.occupied import OccupiedBoxTree


def _trilinear_corner_offsets(dim: int) -> np.ndarray:
    """Return canonical ``(2^dim, dim)`` binary corner offsets in ``{0, 1}^dim``."""
    return np.array(
        list(itertools.product((0, 1), repeat=int(dim))), dtype=np.int64
    )


def _dyadic_parent_stencil(
    vt: Sequence[int], dim: int
) -> list[tuple[tuple[int, ...], float]]:
    """Return exact dyadic parent support ``[(parent_coord, weight), ...]``."""
    axis_terms = [
        [(int(vt[a]) >> 1, 1.0)]
        if (int(vt[a]) & 1) == 0
        else [(int(vt[a]) >> 1, 0.5), ((int(vt[a]) >> 1) + 1, 0.5)]
        for a in range(dim)
    ]
    out: list[tuple[tuple[int, ...], float]] = []
    for combo in itertools.product(*axis_terms):
        coord = tuple(c for c, _ in combo)
        w = 1.0
        for _, wa in combo:
            w *= wa
        out.append((coord, w))
    return out


def _eval_trilinear_local_basis(xi: np.ndarray, dim: int) -> np.ndarray:
    """Evaluate local ``2^dim`` multilinear corner hats on ``[0, 1]^dim``."""
    x = np.clip(np.asarray(xi, dtype=np.float64), 0.0, 1.0)
    corners = _trilinear_corner_offsets(dim)
    out = np.ones((int(x.shape[0]), int(corners.shape[0])), dtype=np.float64)
    for c in range(corners.shape[0]):
        for a in range(dim):
            out[:, c] *= x[:, a] if corners[c, a] == 1 else (1.0 - x[:, a])
    return out


def _build_trilinear_child_to_parent_shifts(
    dim: int,
) -> dict[tuple[int, ...], np.ndarray]:
    """Build exact ``2^dim x 2^dim`` box-local multilinear shift matrices."""
    corners = _trilinear_corner_offsets(dim)
    return {
        tuple(int(v) for v in o_row): np.ascontiguousarray(
            _eval_trilinear_local_basis(
                0.5 * (o_row[None,
                :].astype(np.float64) + corners.astype(np.float64)),
                dim,
            ).T,
            dtype=np.float64,
        )
        for o_row in corners
    }


def _build_trilinear_hat_topology(
    tree: OccupiedBoxTree, n_eff_levels: int
) -> tuple[
    list[np.ndarray],
    list[np.ndarray],
    list[sps.csr_matrix],
    list[sps.csr_matrix],
    list[sps.csr_matrix | None],
    list[sps.csr_matrix | None],
]:
    """Build vertex grids, box-to-vertex maps, and exact dyadic prolongations."""
    dim = tree.dim
    corners = _trilinear_corner_offsets(dim)
    n_c = int(corners.shape[0])
    vert_coords_l: list[np.ndarray] = []
    box_vert_ids_l: list[np.ndarray] = []
    e_mats: list[sps.csr_matrix] = []
    e_mats_t: list[sps.csr_matrix] = []
    vert_maps: list[dict[tuple[int, ...], int]] = []

    for lev in range(n_eff_levels):
        t_lev = tree.levels[lev]
        n_b = t_lev.n_boxes
        v_all = (t_lev.grid_coords[:, None, :] + corners[None, :, :]).reshape(
            -1, dim
        )
        base = int(1 << (t_lev.tree_depth + 1)) + 2
        keys = v_all[:, 0].copy()
        for a in range(1, dim):
            keys = keys * base + v_all[:, a]
        _, first_idx, inv = np.unique(
            keys, return_index=True, return_inverse=True
        )
        v_uniq = np.ascontiguousarray(v_all[first_idx], dtype=np.int64)
        n_v = int(v_uniq.shape[0])
        b_vids = np.ascontiguousarray(inv.reshape(n_b, n_c), dtype=np.int64)
        e_csr = sps.csr_matrix(
            (
                np.ones(n_b * n_c, dtype=np.float64),
                (np.arange(n_b * n_c, dtype=np.int32),
                b_vids.ravel().astype(np.int32)),
            ),
            shape=(n_b * n_c, n_v),
        )
        vert_coords_l.append(v_uniq)
        box_vert_ids_l.append(b_vids)
        e_mats.append(e_csr)
        e_mats_t.append(e_csr.T.tocsr())
        vert_maps.append({tuple(int(c) for c in v_uniq[i]): i for i in range(n_v)})

    prolong_v_l: list[sps.csr_matrix | None] = []
    restrict_v_l: list[sps.csr_matrix | None] = []
    for lev in range(n_eff_levels):
        if lev == n_eff_levels - 1:
            prolong_v_l.append(None)
            restrict_v_l.append(None)
            continue
        vc, pmap = vert_coords_l[lev], vert_maps[lev + 1]
        p_rows: list[int] = []
        p_cols: list[int] = []
        p_vals: list[float] = []
        for vi in range(int(vc.shape[0])):
            for p_coord, w_val in _dyadic_parent_stencil(vc[vi], dim):
                p_rows.append(vi)
                p_cols.append(pmap[p_coord])
                p_vals.append(w_val)
        p_csr = sps.csr_matrix(
            (
                np.asarray(p_vals, dtype=np.float64),
                (np.asarray(p_rows, dtype=np.int32),
                np.asarray(p_cols, dtype=np.int32)),
            ),
            shape=(int(vc.shape[0]), int(vert_coords_l[lev + 1].shape[0])),
        )
        prolong_v_l.append(p_csr)
        restrict_v_l.append(p_csr.T.tocsr())

    return vert_coords_l, box_vert_ids_l, e_mats, e_mats_t, prolong_v_l, restrict_v_l


def _sheets_connected_at_vertex(
    meta_i: _LocalSheetMeta,
    meta_j: _LocalSheetMeta,
    *,
    sheet_mode: str,
    box_extent: float,
    pts_p: np.ndarray,
    nrms_p: np.ndarray | None,
    has_mesh_adj: bool,
    entity_neighbors: Sequence[Sequence[int]] | None,
    entity_normals: np.ndarray | None,
    has_comp_ids: bool,
    crease_cos: float,
    normal_threshold: float,
) -> bool:
    """Return True if two incident box-sheets belong to the same surface sheet."""
    if has_comp_ids and meta_i.comp_id != meta_j.comp_id:
        return False
    if (
        nrms_p is not None
        and float(np.dot(meta_i.mean_nrm, meta_j.mean_nrm)) < float(normal_threshold)
    ):
        return False
    if sheet_mode == "normal":
        return True
    if has_mesh_adj and entity_neighbors is not None:
        bi_e = meta_i.boundary_elem_ids or meta_i.elem_ids
        bj_e = meta_j.boundary_elem_ids or meta_j.elem_ids
        if not bi_e or not bj_e:
            return False
        if not bi_e.isdisjoint(bj_e):
            return True
        small_e, other_e = (bi_e, bj_e) if len(bi_e) <= len(bj_e) else (bj_e, bi_e)
        for ent_id in small_e:
            for nb_ent in entity_neighbors[ent_id]:
                if nb_ent not in other_e:
                    continue
                if (
                    entity_normals is not None
                    and float(
                        np.dot(entity_normals[ent_id], entity_normals[nb_ent])
                    )
                    < crease_cos
                ):
                    continue
                return True
        return False
    if nrms_p is not None:
        idx_i, idx_j = meta_i.node_idx, meta_j.node_idx
        if idx_i is None or idx_j is None or idx_i.size == 0 or idx_j.size == 0:
            return False
        si = (
            idx_i[np.linspace(0, idx_i.size - 1, 96, dtype=np.int64)]
            if idx_i.size > 96
            else idx_i
        )
        sj = (
            idx_j[np.linspace(0, idx_j.size - 1, 96, dtype=np.int64)]
            if idx_j.size > 96
            else idx_j
        )
        r_merge = min(
            0.75 * float(box_extent),
            3.0 * max(meta_i.spacing, meta_j.spacing, 1e-12),
        )
        dist, cdot, dn, emid = _pair_6d_coplanarity(
            pts_p[si], _unit_normals(nrms_p[si]), pts_p[sj],
            _unit_normals(nrms_p[sj])
        )
        close = dist <= r_merge
        if not np.any(close):
            return False
        pair_cap = min(meta_i.dn_cap, meta_j.dn_cap)
        ok = close & (cdot > crease_cos) & (emid <= 0.45)
        if math.isfinite(pair_cap):
            ok &= dn <= pair_cap
        return bool(np.any(ok))
    return (meta_i.comp_id == meta_j.comp_id) if has_comp_ids else True


def _build_sheet_split_trilinear_hat_topology(
    tree: OccupiedBoxTree,
    n_eff_levels: int,
    *,
    level_sheets: list[list[list[_LocalSheetMeta]]],
    child_to_parent_sheet: list[dict[tuple[int, int], int]],
    r_pad_list: list[int],
    sheet_mode: str,
    pts_p: np.ndarray,
    nrms_p: np.ndarray | None,
    has_mesh_adj: bool,
    entity_neighbors: Sequence[Sequence[int]] | None,
    entity_normals: np.ndarray | None,
    has_comp_ids: bool,
    crease_cos: float,
    normal_threshold: float,
) -> tuple[
    list[np.ndarray],
    list[np.ndarray],
    list[sps.csr_matrix],
    list[sps.csr_matrix],
    list[sps.csr_matrix | None],
    list[sps.csr_matrix | None],
    dict[tuple[int, int, int], int],
]:
    """Build sheet-split :math:`C^0` trilinear-hat topology and dyadic transfers."""
    dim = tree.dim
    corners = _trilinear_corner_offsets(dim)
    n_c = int(corners.shape[0])

    # Pass 1: Connected sheet components per geometric vertex at each level
    level_vcoord_inc: list[dict[tuple[int, ...], list[tuple[int, int, int]]]] = []
    level_nat_comp: list[dict[tuple[int, int, int], int]] = []
    for lev in range(n_eff_levels):
        t_lev = tree.levels[lev]
        box_ext = float(t_lev.box_extent)
        sheets_l = level_sheets[lev]
        v_inc: dict[tuple[int, ...], list[tuple[int, int, int]]] = {}
        for b in range(t_lev.n_boxes):
            gc, k_b = t_lev.grid_coords[b], len(sheets_l[b])
            for c_i in range(n_c):
                vt = tuple(int(gc[a] + corners[c_i, a]) for a in range(dim))
                lst = v_inc.setdefault(vt, [])
                lst.extend((b, s_i, c_i) for s_i in range(k_b))
        nat_map: dict[tuple[int, int, int], int] = {}
        pair_cache: dict[tuple[int, int, int, int], bool] = {}
        for inc in v_inc.values():
            m_inc = len(inc)
            if m_inc == 1:
                nat_map[inc[0]] = 0
                continue
            adj: list[list[int]] = [[] for _ in range(m_inc)]
            for i in range(m_inc):
                bi, si, _ = inc[i]
                mi = sheets_l[bi][si]
                for j in range(i + 1, m_inc):
                    bj, sj, _ = inc[j]
                    if bi == bj:
                        continue
                    pk = (bi, si, bj, sj) if (bi, si) < (bj, sj) else (bj, sj, bi,
                        si)
                    conn = pair_cache.get(pk)
                    if conn is None:
                        conn = _sheets_connected_at_vertex(
                            mi,
                            sheets_l[bj][sj],
                            sheet_mode=sheet_mode,
                            box_extent=box_ext,
                            pts_p=pts_p,
                            nrms_p=nrms_p,
                            has_mesh_adj=has_mesh_adj,
                            entity_neighbors=entity_neighbors,
                            entity_normals=entity_normals,
                            has_comp_ids=has_comp_ids,
                            crease_cos=crease_cos,
                            normal_threshold=normal_threshold,
                        )
                        pair_cache[pk] = conn
                    if conn:
                        adj[i].append(j)
                        adj[j].append(i)
            for cid_cur, comp in enumerate(_connected_components_from_adj(m_inc,
                adj)):
                for idx_c in comp:
                    nat_map[inc[idx_c]] = cid_cur
        level_vcoord_inc.append(v_inc)
        level_nat_comp.append(nat_map)

    # Pass 2: Top-down compatibility refinement for exact P_box E_{l+1} = E_l P_l^v
    vert_coords_l = [np.zeros((0, dim), dtype=np.int64) for _ in range(n_eff_levels)]
    box_sheet_vid: list[dict[tuple[int, int, int], int]] = [
        {} for _ in range(n_eff_levels)
    ]
    prolong_v_l: list[sps.csr_matrix | None] = [None] * n_eff_levels
    restrict_v_l: list[sps.csr_matrix | None] = [None] * n_eff_levels

    top_lev = n_eff_levels - 1
    top_vcoords: list[tuple[int, ...]] = []
    for vt in sorted(level_vcoord_inc[top_lev]):
        groups_t: dict[int, list[tuple[int, int, int]]] = {}
        for item in level_vcoord_inc[top_lev][vt]:
            groups_t.setdefault(level_nat_comp[top_lev][item], []).append(item)
        for cid in sorted(groups_t):
            vid = len(top_vcoords)
            top_vcoords.append(vt)
            for item in groups_t[cid]:
                box_sheet_vid[top_lev][item] = vid
    vert_coords_l[top_lev] = np.asarray(top_vcoords, dtype=np.int64).reshape(-1, dim)

    for lev in range(top_lev - 1, -1, -1):
        p_of = tree.levels[lev].parent_of
        assert p_of is not None
        p_grid = tree.levels[lev + 1].grid_coords
        c2p_s = child_to_parent_sheet[lev]
        p_vid_map, c_vid_map, c_nat = (
            box_sheet_vid[lev + 1],
            box_sheet_vid[lev],
            level_nat_comp[lev],
        )
        cur_vcoords: list[tuple[int, ...]] = []
        p_rows: list[int] = []
        p_cols: list[int] = []
        p_vals: list[float] = []
        for vt in sorted(level_vcoord_inc[lev]):
            supp = _dyadic_parent_stencil(vt, dim)
            refined: dict[tuple[int, tuple[int, ...]],
                list[tuple[int, int, int]]] = {}
            for b, s_i, c_i in level_vcoord_inc[lev][vt]:
                pb, ps = int(p_of[b]), c2p_s[(b, s_i)]
                pg = p_grid[pb]
                sig = tuple(
                    p_vid_map[
                        (
                            pb,
                            ps,
                            sum(
                                (pvt[a] - int(pg[a])) << (dim - 1 - a)
                                for a in range(dim)
                            ),
                        )
                    ]
                    for pvt, _ in supp
                )
                refined.setdefault((c_nat[(b, s_i, c_i)], sig), []).append(
                    (b, s_i, c_i)
                )
            for gkey in sorted(refined):
                vid = len(cur_vcoords)
                cur_vcoords.append(vt)
                for item in refined[gkey]:
                    c_vid_map[item] = vid
                for p_vid, (_, w_val) in zip(gkey[1], supp, strict=True):
                    p_rows.append(vid)
                    p_cols.append(p_vid)
                    p_vals.append(w_val)
        vert_coords_l[lev] = np.asarray(cur_vcoords, dtype=np.int64).reshape(-1, dim)
        p_csr = sps.csr_matrix(
            (
                np.asarray(p_vals, dtype=np.float64),
                (np.asarray(p_rows, dtype=np.int32),
                np.asarray(p_cols, dtype=np.int32)),
            ),
            shape=(len(cur_vcoords), int(vert_coords_l[lev + 1].shape[0])),
        )
        prolong_v_l[lev], restrict_v_l[lev] = p_csr, p_csr.T.tocsr()

    # Pass 3: Build box-to-vertex matrices E_l of shape (n_b * r_pad, n_verts)
    box_vert_ids_l: list[np.ndarray] = []
    e_mats: list[sps.csr_matrix] = []
    e_mats_t: list[sps.csr_matrix] = []
    for lev in range(n_eff_levels):
        n_b, r_p = tree.levels[lev].n_boxes, int(r_pad_list[lev])
        vid_map, sheets_l = box_sheet_vid[lev], level_sheets[lev]
        b_vids = np.full((n_b, r_p), -1, dtype=np.int64)
        e_rows: list[int] = []
        e_cols: list[int] = []
        for b in range(n_b):
            base_row = b * r_p
            for s_i in range(len(sheets_l[b])):
                s_off = s_i * n_c
                for c_i in range(n_c):
                    vid = vid_map[(b, s_i, c_i)]
                    b_vids[b, s_off + c_i] = vid
                    e_rows.append(base_row + s_off + c_i)
                    e_cols.append(vid)
        e_csr = sps.csr_matrix(
            (
                np.ones(len(e_rows), dtype=np.float64),
                (np.asarray(e_rows, dtype=np.int32),
                np.asarray(e_cols, dtype=np.int32)),
            ),
            shape=(n_b * r_p, int(vert_coords_l[lev].shape[0])),
        )
        box_vert_ids_l.append(b_vids)
        e_mats.append(e_csr)
        e_mats_t.append(e_csr.T.tocsr())

    return (
        vert_coords_l,
        box_vert_ids_l,
        e_mats,
        e_mats_t,
        prolong_v_l,
        restrict_v_l,
        box_sheet_vid[0],
    )
