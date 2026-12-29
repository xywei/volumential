# SPDX-License-Identifier: MIT
"""C^0 trilinear octree hat basis and sheet-split vertex topology."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy import sparse as sps

from volumential.fmm.octree_bie_multigrid.sheets import _LocalSheetMeta
from volumential.tree.occupied import OccupiedBoxTree


def _trilinear_corner_offsets(dim: int) -> np.ndarray:
    """Return canonical ``(2^dim, dim)`` binary corner offsets in ``{0, 1}^dim``."""
    if dim == 2:
        return np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int64)
    return np.array(
        [
            [0, 0, 0],
            [0, 0, 1],
            [0, 1, 0],
            [0, 1, 1],
            [1, 0, 0],
            [1, 0, 1],
            [1, 1, 0],
            [1, 1, 1],
        ],
        dtype=np.int64,
    )


def _eval_trilinear_local_basis(
    xi: np.ndarray, dim: int
) -> np.ndarray:
    """Evaluate local ``2^dim`` multilinear corner hats on ``[0, 1]^dim``."""
    x = np.clip(np.asarray(xi, dtype=np.float64), 0.0, 1.0)
    corners = _trilinear_corner_offsets(dim)
    n_pts = int(x.shape[0])
    n_c = int(corners.shape[0])
    out = np.ones((n_pts, n_c), dtype=np.float64)
    for c in range(n_c):
        for a in range(dim):
            out[:, c] *= x[:, a] if corners[c, a] == 1 else (1.0 - x[:, a])
    return out


def _build_trilinear_child_to_parent_shifts(
    dim: int,
) -> dict[tuple[int, ...], np.ndarray]:
    """Build exact ``2^dim x 2^dim`` box-local multilinear shift matrices.

    Entry ``S[orth][c_p, c_c]`` equals the value of parent corner hat ``c_p``
    at child corner ``c_c`` inside orthant ``orth``, with exact dyadic weights
    in ``{1, 1/2, 1/4, 1/8, 0}``.
    """
    corners = _trilinear_corner_offsets(dim)
    n_c = int(corners.shape[0])
    shifts: dict[tuple[int, ...], np.ndarray] = {}
    for o_row in corners:
        orth = tuple(int(v) for v in o_row)
        u_child = 0.5 * (
            o_row[None, :].astype(np.float64) + corners.astype(np.float64)
        )
        # Parent corner hats evaluated at child corners: (n_c_child, n_c_parent)
        vals = _eval_trilinear_local_basis(u_child, dim)
        shifts[orth] = np.ascontiguousarray(vals.T, dtype=np.float64)
        assert shifts[orth].shape == (n_c, n_c)
    return shifts


def _build_trilinear_hat_topology(
    tree: OccupiedBoxTree,
    n_eff_levels: int,
) -> tuple[
    list[np.ndarray],
    list[np.ndarray],
    list[sps.csr_matrix],
    list[sps.csr_matrix],
    list[sps.csr_matrix | None],
    list[sps.csr_matrix | None],
]:
    """Build vertex grids, box-to-vertex maps, and exact dyadic prolongations.

    Returns ``(vert_coords, box_vert_ids, e_mats, e_mats_t, prolong_v, restrict_v)``
    for ``lev = 0 .. n_eff_levels - 1``.
    """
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
        v_all = (
            t_lev.grid_coords[:, None, :] + corners[None, :, :]
        ).reshape(-1, dim)
        # Lexicographic unique vertex coordinates
        base = int(1 << (t_lev.tree_depth + 1)) + 2
        if dim == 2:
            keys = v_all[:, 0] * base + v_all[:, 1]
        else:
            keys = (v_all[:, 0] * base + v_all[:, 1]) * base + v_all[:, 2]
        _, first_idx, inv = np.unique(
            keys, return_index=True, return_inverse=True
        )
        v_uniq = np.ascontiguousarray(v_all[first_idx], dtype=np.int64)
        n_v = int(v_uniq.shape[0])
        b_vids = np.ascontiguousarray(inv.reshape(n_b, n_c), dtype=np.int64)

        rows_e = np.arange(n_b * n_c, dtype=np.int32)
        cols_e = b_vids.ravel().astype(np.int32)
        data_e = np.ones(n_b * n_c, dtype=np.float64)
        e_csr = sps.csr_matrix(
            (data_e, (rows_e, cols_e)), shape=(n_b * n_c, n_v)
        )
        vert_coords_l.append(v_uniq)
        box_vert_ids_l.append(b_vids)
        e_mats.append(e_csr)
        e_mats_t.append(e_csr.T.tocsr())
        vert_maps.append(
            {tuple(int(c) for c in v_uniq[i]): i for i in range(n_v)}
        )

    prolong_v_l: list[sps.csr_matrix | None] = []
    restrict_v_l: list[sps.csr_matrix | None] = []
    for lev in range(n_eff_levels):
        if lev == n_eff_levels - 1:
            prolong_v_l.append(None)
            restrict_v_l.append(None)
            continue
        vc = vert_coords_l[lev]
        n_vc = int(vc.shape[0])
        n_vp = int(vert_coords_l[lev + 1].shape[0])
        pmap = vert_maps[lev + 1]
        p_rows: list[int] = []
        p_cols: list[int] = []
        p_vals: list[float] = []
        for vi in range(n_vc):
            axis_terms: list[list[tuple[int, float]]] = []
            for a in range(dim):
                ka = int(vc[vi, a])
                if (ka & 1) == 0:
                    axis_terms.append([(ka >> 1, 1.0)])
                else:
                    axis_terms.append([(ka >> 1, 0.5), ((ka >> 1) + 1, 0.5)])
            if dim == 2:
                for p0, w0 in axis_terms[0]:
                    for p1, w1 in axis_terms[1]:
                        pid = pmap[(p0, p1)]
                        p_rows.append(vi)
                        p_cols.append(pid)
                        p_vals.append(w0 * w1)
            else:
                for p0, w0 in axis_terms[0]:
                    for p1, w1 in axis_terms[1]:
                        for p2, w2 in axis_terms[2]:
                            pid = pmap[(p0, p1, p2)]
                            p_rows.append(vi)
                            p_cols.append(pid)
                            p_vals.append(w0 * w1 * w2)
        p_csr = sps.csr_matrix(
            (
                np.asarray(p_vals, dtype=np.float64),
                (
                    np.asarray(p_rows, dtype=np.int32),
                    np.asarray(p_cols, dtype=np.int32),
                ),
            ),
            shape=(n_vc, n_vp),
        )
        prolong_v_l.append(p_csr)
        restrict_v_l.append(p_csr.T.tocsr())

    return (
        vert_coords_l,
        box_vert_ids_l,
        e_mats,
        e_mats_t,
        prolong_v_l,
        restrict_v_l,
    )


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
        and float(np.dot(meta_i.mean_nrm, meta_j.mean_nrm))
        < float(normal_threshold)
    ):
        return False
    if sheet_mode == "normal":
        return True
    if has_mesh_adj and entity_neighbors is not None:
        bi_e = (
            meta_i.boundary_elem_ids
            if meta_i.boundary_elem_ids
            else meta_i.elem_ids
        )
        bj_e = (
            meta_j.boundary_elem_ids
            if meta_j.boundary_elem_ids
            else meta_j.elem_ids
        )
        if not bi_e or not bj_e:
            return False
        # Fast overlap check (shared straddling entity)
        if not bi_e.isdisjoint(bj_e):
            return True
        # Iterate over the smaller boundary entity set for O(min(|dE|) * deg)
        if len(bi_e) <= len(bj_e):
            small_e, other_e = bi_e, bj_e
        else:
            small_e, other_e = bj_e, bi_e
        for ent_id in small_e:
            for nb_ent in entity_neighbors[ent_id]:
                if nb_ent not in other_e:
                    continue
                if entity_normals is not None:
                    dot_e = float(
                        np.dot(entity_normals[ent_id], entity_normals[nb_ent])
                    )
                    if dot_e < crease_cos:
                        continue
                return True
        return False
    if nrms_p is not None:
        idx_i = meta_i.node_idx
        idx_j = meta_j.node_idx
        if (
            idx_i is None
            or idx_j is None
            or idx_i.size == 0
            or idx_j.size == 0
        ):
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
        sp_max = max(meta_i.spacing, meta_j.spacing, 1e-12)
        r_merge = min(0.75 * float(box_extent), 3.0 * sp_max)
        diff = pj[None, :, :] - pi[:, None, :]
        dist = np.linalg.norm(diff, axis=-1)
        close = dist <= r_merge
        if not np.any(close):
            return False
        cdot = np.clip(ni @ nj.T, -1.0, 1.0)
        nsum = ni[:, None, :] + nj[None, :, :]
        nnorm = np.linalg.norm(nsum, axis=-1, keepdims=True)
        nmid = nsum / np.maximum(nnorm, 1e-12)
        dn = np.abs(np.sum(diff * nmid, axis=-1))
        emid = dn / np.maximum(dist, 1e-30)
        pair_cap = min(meta_i.dn_cap, meta_j.dn_cap)
        ok = close & (cdot > crease_cos) & (emid <= 0.45)
        if math.isfinite(pair_cap):
            ok = ok & (dn <= pair_cap)
        return bool(np.any(ok))
    if has_comp_ids:
        return meta_i.comp_id == meta_j.comp_id
    return True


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
    """Build sheet-split :math:`C^0` trilinear-hat topology and dyadic transfers.

    Splits any geometric octree vertex :math:`v` touched by :math:`k_v > 1`
    disconnected local surface sheets into :math:`k_v` independent sheet-tagged
    vertex DOFs :math:`(v, s)` and applies top-down parent-stencil compatibility
    refinement so that:

    - every prolongation weight lies strictly in ``{1, 1/2, 1/4, 1/8}``,
    - every row of ``prolong_v`` sums to ``1.0`` (exact partition of unity),
    - exact commuting nesting :math:`P_{\\mathrm{box}} E_{\\ell+1} =
      E_\\ell P_\\ell^v` holds to machine precision, guaranteeing
      :math:`A_{\\ell+1}^{\\mathrm{hat}} = (P_\\ell^v)^T A_\\ell^{\\mathrm{hat}}
      P_\\ell^v` to :math:`\\le 10^{-14}` with zero cross-gap leakage.
    """
    dim = tree.dim
    corners = _trilinear_corner_offsets(dim)
    n_c = int(corners.shape[0])

    # Pass 1: At each level, find natural connected sheet components at each vertex
    level_vcoord_inc: list[dict[tuple[int, ...], list[tuple[int, int, int]]]] = []
    level_nat_comp: list[dict[tuple[int, int, int], int]] = []
    for lev in range(n_eff_levels):
        t_lev = tree.levels[lev]
        n_b = t_lev.n_boxes
        box_ext = float(t_lev.box_extent)
        sheets_l = level_sheets[lev]
        v_inc: dict[tuple[int, ...], list[tuple[int, int, int]]] = {}
        for b in range(n_b):
            gc = t_lev.grid_coords[b]
            k_b = len(sheets_l[b])
            for c_i in range(n_c):
                if dim == 2:
                    vt: tuple[int, ...] = (
                        int(gc[0] + corners[c_i, 0]),
                        int(gc[1] + corners[c_i, 1]),
                    )
                else:
                    vt = (
                        int(gc[0] + corners[c_i, 0]),
                        int(gc[1] + corners[c_i, 1]),
                        int(gc[2] + corners[c_i, 2]),
                    )
                lst = v_inc.setdefault(vt, [])
                for s_i in range(k_b):
                    lst.append((b, s_i, c_i))

        nat_map: dict[tuple[int, int, int], int] = {}
        pair_conn_cache: dict[tuple[int, int, int, int], bool] = {}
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
                        # Distinct sheets inside the same box never glue
                        continue
                    pk = (
                        (bi, si, bj, sj)
                        if (bi, si) < (bj, sj)
                        else (bj, sj, bi, si)
                    )
                    conn = pair_conn_cache.get(pk)
                    if conn is None:
                        mj = sheets_l[bj][sj]
                        conn = _sheets_connected_at_vertex(
                            mi,
                            mj,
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
                        pair_conn_cache[pk] = conn
                    if conn:
                        adj[i].append(j)
                        adj[j].append(i)
            comp_id_cur = 0
            vis = [-1] * m_inc
            for start in range(m_inc):
                if vis[start] != -1:
                    continue
                vis[start] = comp_id_cur
                stack = [start]
                while stack:
                    u = stack.pop()
                    for w in adj[u]:
                        if vis[w] == -1:
                            vis[w] = comp_id_cur
                            stack.append(w)
                comp_id_cur += 1
            for i, key in enumerate(inc):
                nat_map[key] = vis[i]

        level_vcoord_inc.append(v_inc)
        level_nat_comp.append(nat_map)

    # Pass 2: Top-down compatibility refinement for exact P_box E_{l+1} = E_l P_l^v
    vert_coords_l: list[np.ndarray] = [
        np.zeros((0, dim), dtype=np.int64) for _ in range(n_eff_levels)
    ]
    box_sheet_vid: list[dict[tuple[int, int, int], int]] = [
        {} for _ in range(n_eff_levels)
    ]
    prolong_v_l: list[sps.csr_matrix | None] = [None] * n_eff_levels
    restrict_v_l: list[sps.csr_matrix | None] = [None] * n_eff_levels

    # Coarsest level (n_eff_levels - 1): direct assignment from natural components
    top_lev = n_eff_levels - 1
    top_vcoords: list[tuple[int, ...]] = []
    top_vid_map = box_sheet_vid[top_lev]
    top_nat = level_nat_comp[top_lev]
    for vt in sorted(level_vcoord_inc[top_lev].keys()):
        inc = level_vcoord_inc[top_lev][vt]
        groups_t: dict[int, list[tuple[int, int, int]]] = {}
        for item in inc:
            groups_t.setdefault(top_nat[item], []).append(item)
        for cid in sorted(groups_t.keys()):
            vid = len(top_vcoords)
            top_vcoords.append(vt)
            for item in groups_t[cid]:
                top_vid_map[item] = vid
    vert_coords_l[top_lev] = np.asarray(top_vcoords, dtype=np.int64).reshape(-1, dim)

    # Descend from top_lev - 1 down to 0
    for lev in range(top_lev - 1, -1, -1):
        t_lev = tree.levels[lev]
        p_lev = tree.levels[lev + 1]
        p_of = t_lev.parent_of
        assert p_of is not None
        p_grid = p_lev.grid_coords
        c2p_s = child_to_parent_sheet[lev]
        p_vid_map = box_sheet_vid[lev + 1]
        c_vid_map = box_sheet_vid[lev]
        c_nat = level_nat_comp[lev]

        cur_vcoords: list[tuple[int, ...]] = []
        p_rows: list[int] = []
        p_cols: list[int] = []
        p_vals: list[float] = []

        for vt in sorted(level_vcoord_inc[lev].keys()):
            inc = level_vcoord_inc[lev][vt]
            # Exact dyadic parent stencil support for geometric vertex vt
            axis_terms: list[list[tuple[int, float]]] = []
            for a in range(dim):
                ka = vt[a]
                if (ka & 1) == 0:
                    axis_terms.append([(ka >> 1, 1.0)])
                else:
                    axis_terms.append([(ka >> 1, 0.5), ((ka >> 1) + 1, 0.5)])
            supp: list[tuple[tuple[int, ...], float]] = []
            if dim == 2:
                for p0, w0 in axis_terms[0]:
                    for p1, w1 in axis_terms[1]:
                        supp.append(((p0, p1), w0 * w1))
            else:
                for p0, w0 in axis_terms[0]:
                    for p1, w1 in axis_terms[1]:
                        for p2, w2 in axis_terms[2]:
                            supp.append(((p0, p1, p2), w0 * w1 * w2))

            # Group incident box-sheets by (natural_component, parent_sig)
            refined_groups: dict[
                tuple[int, tuple[int, ...]], list[tuple[int, int, int]]
            ] = {}
            for b, s_i, c_i in inc:
                pb = int(p_of[b])
                ps = c2p_s[(b, s_i)]
                pg = p_grid[pb]
                sig_list: list[int] = []
                for pvt, _ in supp:
                    if dim == 2:
                        pc_idx = ((pvt[0] - int(pg[0])) << 1) | (
                            pvt[1] - int(pg[1])
                        )
                    else:
                        pc_idx = (
                            ((pvt[0] - int(pg[0])) << 2)
                            | ((pvt[1] - int(pg[1])) << 1)
                            | (pvt[2] - int(pg[2]))
                        )
                    sig_list.append(p_vid_map[(pb, ps, pc_idx)])
                sig = tuple(sig_list)
                gkey = (c_nat[(b, s_i, c_i)], sig)
                refined_groups.setdefault(gkey, []).append((b, s_i, c_i))

            for gkey in sorted(refined_groups.keys()):
                _, sig = gkey
                vid = len(cur_vcoords)
                cur_vcoords.append(vt)
                for item in refined_groups[gkey]:
                    c_vid_map[item] = vid
                for p_vid, (_, w_val) in zip(sig, supp, strict=True):
                    p_rows.append(vid)
                    p_cols.append(p_vid)
                    p_vals.append(w_val)

        n_vc = len(cur_vcoords)
        n_vp = int(vert_coords_l[lev + 1].shape[0])
        vert_coords_l[lev] = np.asarray(cur_vcoords, dtype=np.int64).reshape(
            -1, dim
        )
        p_csr = sps.csr_matrix(
            (
                np.asarray(p_vals, dtype=np.float64),
                (
                    np.asarray(p_rows, dtype=np.int32),
                    np.asarray(p_cols, dtype=np.int32),
                ),
            ),
            shape=(n_vc, n_vp),
        )
        prolong_v_l[lev] = p_csr
        restrict_v_l[lev] = p_csr.T.tocsr()

    # Pass 3: Build box-to-vertex matrices E_l of shape (n_b * r_pad, n_verts)
    box_vert_ids_l: list[np.ndarray] = []
    e_mats: list[sps.csr_matrix] = []
    e_mats_t: list[sps.csr_matrix] = []
    for lev in range(n_eff_levels):
        t_lev = tree.levels[lev]
        n_b = t_lev.n_boxes
        r_p = int(r_pad_list[lev])
        n_v = int(vert_coords_l[lev].shape[0])
        vid_map = box_sheet_vid[lev]
        sheets_l = level_sheets[lev]
        b_vids = np.full((n_b, r_p), -1, dtype=np.int64)
        e_rows: list[int] = []
        e_cols: list[int] = []
        for b in range(n_b):
            k_b = len(sheets_l[b])
            base_row = b * r_p
            for s_i in range(k_b):
                s_off = s_i * n_c
                for c_i in range(n_c):
                    vid = vid_map[(b, s_i, c_i)]
                    b_vids[b, s_off + c_i] = vid
                    e_rows.append(base_row + s_off + c_i)
                    e_cols.append(vid)
        e_csr = sps.csr_matrix(
            (
                np.ones(len(e_rows), dtype=np.float64),
                (
                    np.asarray(e_rows, dtype=np.int32),
                    np.asarray(e_cols, dtype=np.int32),
                ),
            ),
            shape=(n_b * r_p, n_v),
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
