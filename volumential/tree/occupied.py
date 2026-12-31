# SPDX-License-Identifier: MIT
"""Sparse occupied 2D/3D Cartesian box-tree hierarchy and List-1/2 builders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from volumential.tree.geometry import (
    compute_bounding_cube,
    encode_lexicographic_grid_keys,
)


@dataclass(frozen=True)
class BoxTreeLevel:
    """One level of a sparse occupied Cartesian box tree (2D or 3D)."""

    level: int
    tree_depth: int
    box_extent: float
    grid_coords: np.ndarray
    centers: np.ndarray
    parent_of: np.ndarray | None
    child_orthants: np.ndarray | None
    children_ptr: np.ndarray | None
    children_ids: np.ndarray | None
    list1_tgt: np.ndarray
    list1_src: np.ndarray
    list2_tgt: np.ndarray
    list2_src: np.ndarray

    @property
    def n_boxes(self) -> int:
        """Number of occupied boxes at this level."""
        return int(self.grid_coords.shape[0])

    @property
    def n_list1_pairs(self) -> int:
        """Number of near-neighbor (List-1) ordered box pairs."""
        return int(self.list1_tgt.size)

    @property
    def n_list2_pairs(self) -> int:
        """Number of well-separated interaction (List-2) ordered box pairs."""
        return int(self.list2_tgt.size)


@dataclass(frozen=True)
class OccupiedBoxTree:
    """Sparse occupied 2D quadtree or 3D octree over surface quadrature nodes."""

    dim: Literal[2, 3]
    root_center: np.ndarray
    root_extent: float
    n_nodes: int
    leaf_depth: int
    perm: np.ndarray
    inv_perm: np.ndarray
    leaf_starts: np.ndarray
    leaf_ends: np.ndarray
    levels: tuple[BoxTreeLevel, ...]

    @property
    def n_levels(self) -> int:
        """Number of box-tree levels (from finest leaf level ``0`` to coarsest)."""
        return len(self.levels)


def _grid_ijk(
    pts: np.ndarray, origin: np.ndarray, rext: float, depth: int
) -> tuple[np.ndarray, int]:
    ns = 1 << depth
    ijk = np.clip(
        np.floor((pts - origin[None, :]) / (rext / ns)).astype(np.int64), 0, ns - 1
    )
    return ijk, ns


def choose_occupied_leaf_depth(
    pts: np.ndarray, origin: np.ndarray, root_extent: float, *,
    max_leaf_nodes: int, max_tree_depth: int, min_leaf_depth: int = 1,
) -> int:
    """Choose the coarsest uniform depth whose average leaf occupancy fits target."""
    n_pts, best = pts.shape[0], min_leaf_depth
    for depth in range(min_leaf_depth, max_tree_depth + 1):
        ijk, ns = _grid_ijk(pts, origin, root_extent, depth)
        n_occ = int(np.unique(encode_lexicographic_grid_keys(ijk, ns)).size)
        best = depth
        if n_occ > 0 and (float(n_pts) / float(n_occ)) <= float(max_leaf_nodes):
            break
    return best


def _build_level_list1(
    g: np.ndarray, depth: int, near_offs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[set[int]]]:
    n_b, ns = int(g.shape[0]), 1 << depth
    keys = encode_lexicographic_grid_keys(g, ns)
    cand = g[:, None, :] + near_offs[None, :, :]
    b_i, k_i = np.nonzero(np.all((cand >= 0) & (cand < ns), axis=2))
    if b_i.size == 0:
        e = np.empty(0, dtype=np.int64)
        return e, e, [set() for _ in range(n_b)]
    ck = encode_lexicographic_grid_keys(cand[b_i, k_i], ns)
    pos = np.searchsorted(keys, ck)
    hit = (pos < n_b) & (keys[np.minimum(pos, n_b - 1)] == ck)
    tgts = np.ascontiguousarray(b_i[hit], dtype=np.int64)
    srcs = np.ascontiguousarray(pos[hit], dtype=np.int64)
    nsets: list[set[int]] = [set() for _ in range(n_b)]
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
    pts = np.ascontiguousarray(nodes, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != dim:
        raise ValueError(f"nodes must have shape (N, {dim}), got {pts.shape}")
    if (n_nodes := int(pts.shape[0])) == 0:
        raise ValueError("nodes must be non-empty")
    rcen, rext = compute_bounding_cube(
        pts, pad_rel=1.0e-5, min_extent=1.0e-12, axis=0
    )
    origin, max_safe = rcen - 0.5 * rext, 30 if dim == 2 else 20
    if int(max_tree_depth) > max_safe:
        raise ValueError(
            f"max_tree_depth={max_tree_depth} exceeds int64 key limit "
            f"({max_safe}) for dim={dim}"
        )
    if leaf_depth is None:
        d_leaf = choose_occupied_leaf_depth(
            pts, origin, rext, max_leaf_nodes=max(4, int(max_leaf_nodes)),
            max_tree_depth=max(1, int(max_tree_depth)),
            min_leaf_depth=max(1, int(min_coarse_levels)),
        )
    else:
        d_leaf = int(leaf_depth)
        if not 0 <= d_leaf <= max_safe:
            raise ValueError(
                f"leaf_depth={leaf_depth} out of supported range "
                f"[0, {max_safe}] for dim={dim}"
            )
    ijk, ns = _grid_ijk(pts, origin, rext, d_leaf)
    lkeys = encode_lexicographic_grid_keys(ijk, ns)
    perm = np.argsort(lkeys, kind="stable").astype(np.int64)
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(n_nodes, dtype=np.int64)
    _, first, counts = np.unique(
        lkeys[perm], return_index=True, return_counts=True
    )
    gcur = np.ascontiguousarray(ijk[perm[first]], dtype=np.int64)
    grids, depths, links, d_cur = [gcur], [d_leaf], [], d_leaf
    while d_cur > 0 and (
        gcur.shape[0] > max_bottom_boxes or len(grids) < min_coarse_levels
    ):
        p_raw = gcur >> 1
        up, fp, inv_p = np.unique(
            encode_lexicographic_grid_keys(p_raw, 1 << (d_cur - 1)),
            return_index=True, return_inverse=True,
        )
        p_of = np.ascontiguousarray(inv_p, dtype=np.int64)
        c_ptr = np.zeros(int(up.size) + 1, dtype=np.int64)
        np.cumsum(np.bincount(p_of, minlength=int(up.size)), out=c_ptr[1:])
        links.append((
            p_of, (gcur & 1).astype(np.int64), c_ptr,
            np.argsort(p_of, kind="stable").astype(np.int64),
        ))
        gcur, d_cur = np.ascontiguousarray(p_raw[fp], dtype=np.int64), d_cur - 1
        grids.append(gcur)
        depths.append(d_cur)
    noffs, n_levs = np.asarray(near_offsets, dtype=np.int64), len(grids)
    l1 = [_build_level_list1(grids[i], depths[i], noffs) for i in range(n_levs)]
    levels_out: list[BoxTreeLevel] = []
    for lv in range(n_levs):
        g, d_lv, (l1t, l1s, l1sets) = grids[lv], depths[lv], l1[lv]
        h_lv, n_b = rext / float(1 << d_lv), int(g.shape[0])
        p_of, c_orth, c_ptr, c_ids = (
            links[lv] if lv < n_levs - 1 else (None, None, None, None)
        )
        l2t, l2s = [], []
        for b in range(n_b):
            nb_s = l1sets[b]
            cands = (
                [nb for pn in l1[lv + 1][2][int(p_of[b])]
                 for nb in c_ids[int(c_ptr[pn]) : int(c_ptr[pn + 1])].tolist()]
                if p_of is not None and c_ptr is not None and c_ids is not None
                else range(n_b)
            )
            for nb in cands:
                if nb not in nb_s:
                    l2t.append(b)
                    l2s.append(nb)
        levels_out.append(BoxTreeLevel(
            level=lv, tree_depth=d_lv, box_extent=h_lv, grid_coords=g,
            centers=np.ascontiguousarray(
                origin[None, :] + (g.astype(np.float64) + 0.5) * h_lv, np.float64
            ),
            parent_of=p_of, child_orthants=c_orth,
            children_ptr=links[lv - 1][2] if lv > 0 else None,
            children_ids=links[lv - 1][3] if lv > 0 else None,
            list1_tgt=l1t, list1_src=l1s,
            list2_tgt=np.asarray(l2t, np.int64), list2_src=np.asarray(l2s, np.int64),
        ))
    return OccupiedBoxTree(
        dim=dim, root_center=rcen, root_extent=rext, n_nodes=n_nodes,
        leaf_depth=d_leaf, perm=perm, inv_perm=inv_perm,
        leaf_starts=np.ascontiguousarray(first, np.int64),
        leaf_ends=np.ascontiguousarray(first + counts, np.int64),
        levels=tuple(levels_out),
    )
