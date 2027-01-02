# SPDX-License-Identifier: MIT
"""Sparse occupied 2D/3D Cartesian box-tree hierarchy and List-1/2 builders."""

from __future__ import annotations

from dataclasses import make_dataclass
from typing import Literal

import numpy as np

from volumential.tree.geometry import (
    _csr_bin_indices,
    _inv_perm,
    compute_bounding_cube,
    encode_lexicographic_grid_keys,
)


BoxTreeLevel = make_dataclass(
    "BoxTreeLevel",
    ["level", "tree_depth", "box_extent", "grid_coords", "centers", "parent_of",
     "child_orthants", "children_ptr", "children_ids", "list1_tgt", "list1_src",
     "list2_tgt", "list2_src"],
    frozen=True, module=__name__,
    namespace={
        "__doc__": "One level of a sparse occupied Cartesian box tree (2D or 3D).",
        "n_boxes": property(lambda s: int(s.grid_coords.shape[0])),
        "n_list1_pairs": property(lambda s: int(s.list1_tgt.size)),
        "n_list2_pairs": property(lambda s: int(s.list2_tgt.size)),
    },
)
OccupiedBoxTree = make_dataclass(
    "OccupiedBoxTree",
    ["dim", "root_center", "root_extent", "n_nodes", "leaf_depth", "perm",
     "inv_perm", "leaf_starts", "leaf_ends", "levels"],
    frozen=True, module=__name__,
    namespace={"__doc__": "Sparse occupied 2D quadtree or 3D octree.",
               "n_levels": property(lambda s: len(s.levels))},
)

def _grid_ijk(pts, origin, rext: float, depth: int):
    ns = 1 << depth
    return np.clip(np.floor((pts - origin[None]) / (rext / ns)).astype(np.int64),
                   0, ns - 1), ns

def choose_occupied_leaf_depth(
    pts: np.ndarray, origin: np.ndarray, root_extent: float, *,
    max_leaf_nodes: int, max_tree_depth: int, min_leaf_depth: int = 1,
) -> int:
    """Choose the coarsest uniform depth whose average leaf occupancy fits target."""
    best = min_leaf_depth
    for depth in range(min_leaf_depth, max_tree_depth + 1):
        ijk, ns = _grid_ijk(pts, origin, root_extent, depth)
        n_occ = int(np.unique(encode_lexicographic_grid_keys(ijk, ns)).size)
        best = depth
        if n_occ > 0 and pts.shape[0] <= max_leaf_nodes * n_occ:
            break
    return best

def _build_l1(g, depth: int, noffs):
    nb, ns = int(g.shape[0]), 1 << depth
    keys, cand = encode_lexicographic_grid_keys(g, ns), g[:, None] + noffs[None]
    bi, ki = np.nonzero(np.all((cand >= 0) & (cand < ns), axis=2))
    if bi.size == 0:
        e = np.empty(0, np.int64)
        return e, e, [set() for _ in range(nb)]
    ck = encode_lexicographic_grid_keys(cand[bi, ki], ns)
    pos = np.searchsorted(keys, ck)
    hit = (pos < nb) & (keys[np.minimum(pos, nb - 1)] == ck)
    tgts, srcs = (np.ascontiguousarray(a[hit], np.int64) for a in (bi, pos))
    nsets: list[set[int]] = [set() for _ in range(nb)]
    for t, s in zip(tgts.tolist(), srcs.tolist(), strict=True):
        nsets[t].add(s)
    return tgts, srcs, nsets

def build_occupied_box_tree_from_offsets(
    nodes: np.ndarray, *, dim: Literal[2, 3], near_offsets: np.ndarray,
    max_leaf_nodes: int = 64, max_bottom_boxes: int = 64,
    max_tree_depth: int = 8, leaf_depth: int | None = None,
    min_coarse_levels: int = 1,
) -> OccupiedBoxTree:
    """Build a sparse occupied 2D quadtree or 3D octree over *nodes*."""
    pts = np.ascontiguousarray(nodes, np.float64)
    if pts.ndim != 2 or pts.shape[1] != dim or (n_nodes := pts.shape[0]) == 0:
        raise ValueError(f"nodes must be non-empty (N, {dim}), got {pts.shape}")
    rcen, rext = compute_bounding_cube(pts, pad_rel=1e-5, min_extent=1e-12, axis=0)
    origin, max_safe = rcen - 0.5 * rext, 30 if dim == 2 else 20
    if int(max_tree_depth) > max_safe:
        raise ValueError(
            f"max_tree_depth={max_tree_depth} exceeds int64 key limit "
            f"({max_safe}) for dim={dim}"
        )
    d_leaf = (choose_occupied_leaf_depth(
        pts, origin, rext, max_leaf_nodes=max(4, int(max_leaf_nodes)),
        max_tree_depth=max(1, int(max_tree_depth)),
        min_leaf_depth=max(1, int(min_coarse_levels)),
    ) if leaf_depth is None else int(leaf_depth))
    if not 0 <= d_leaf <= max_safe:
        raise ValueError(f"leaf_depth={leaf_depth} outside [0, {max_safe}]")
    ijk, ns = _grid_ijk(pts, origin, rext, d_leaf)
    lkeys = encode_lexicographic_grid_keys(ijk, ns)
    perm = np.argsort(lkeys, kind="stable").astype(np.int64)
    _, first, cnts = np.unique(lkeys[perm], return_index=True, return_counts=True)
    gcur = np.ascontiguousarray(ijk[perm[first]], np.int64)
    grids, depths, links, d_cur = [gcur], [d_leaf], [], d_leaf
    while d_cur > 0 and (
        gcur.shape[0] > max_bottom_boxes or len(grids) < min_coarse_levels
    ):
        pr = gcur >> 1
        up, fp, inv_p = np.unique(
            encode_lexicographic_grid_keys(pr, 1 << (d_cur - 1)),
            return_index=True, return_inverse=True,
        )
        p_of = np.ascontiguousarray(inv_p, np.int64)
        c_ptr, c_ids = _csr_bin_indices(
            p_of, int(up.size), ptr_dtype=np.int64, idx_dtype=np.int64
        )
        links.append((p_of, (gcur & 1).astype(np.int64), c_ptr, c_ids))
        gcur, d_cur = np.ascontiguousarray(pr[fp], np.int64), d_cur - 1
        grids.append(gcur)
        depths.append(d_cur)
    noffs, nlev = np.asarray(near_offsets, np.int64), len(grids)
    l1 = [_build_l1(grids[i], depths[i], noffs) for i in range(nlev)]
    levels_out = []
    for lv in range(nlev):
        g, d_lv, (l1t, l1s, l1sets) = grids[lv], depths[lv], l1[lv]
        h_lv, nb = rext / float(1 << d_lv), int(g.shape[0])
        p_of, c_orth, c_ptr, c_ids = (
            links[lv] if lv < nlev - 1 else (None, None, None, None)
        )
        ps = [(b, x) for b in range(nb) for x in (
            [y for pn in l1[lv + 1][2][int(p_of[b])]
             for y in c_ids[int(c_ptr[pn]) : int(c_ptr[pn + 1])].tolist()]
            if p_of is not None else range(nb)
        ) if x not in l1sets[b]]
        l2 = (tuple(np.asarray(col, np.int64) for col in zip(*ps, strict=True))
              if ps else (np.empty(0, np.int64), np.empty(0, np.int64)))
        levels_out.append(BoxTreeLevel(
            lv, d_lv, h_lv, g,
            np.ascontiguousarray(origin[None] + (g + 0.5) * h_lv, np.float64),
            p_of, c_orth, links[lv - 1][2] if lv > 0 else None,
            links[lv - 1][3] if lv > 0 else None, l1t, l1s, l2[0], l2[1],
        ))
    return OccupiedBoxTree(
        dim, rcen, rext, n_nodes, d_leaf, perm, _inv_perm(perm),
        np.ascontiguousarray(first, np.int64),
        np.ascontiguousarray(first + cnts, np.int64), tuple(levels_out),
    )
