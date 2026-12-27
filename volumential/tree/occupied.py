# SPDX-License-Identifier: MIT
"""Sparse occupied 2D/3D Cartesian box-tree hierarchy and List-1/2 builders.

Provides bottom-up occupied box-tree coarsening from a finest uniform leaf
level, CSR parent/child maps, and exact List-1 / List-2 pair construction for
arbitrary integer near-neighbor admissibility stencils.
"""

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
    """One level of a sparse occupied Cartesian box tree (2D or 3D).

    Level ``0`` is the finest leaf-box level; increasing level index moves
    coarser toward the root.
    """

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


def choose_occupied_leaf_depth(
    pts: np.ndarray,
    origin: np.ndarray,
    root_extent: float,
    *,
    max_leaf_nodes: int,
    max_tree_depth: int,
    min_leaf_depth: int = 1,
) -> int:
    """Choose the coarsest uniform depth whose average leaf occupancy fits target."""
    n_pts = pts.shape[0]
    best_depth = min_leaf_depth
    for depth in range(min_leaf_depth, max_tree_depth + 1):
        n_side = 1 << depth
        h = root_extent / float(n_side)
        ijk = np.clip(
            np.floor((pts - origin[None, :]) / h).astype(np.int64),
            0,
            n_side - 1,
        )
        keys = encode_lexicographic_grid_keys(ijk, n_side)
        n_occ = int(np.unique(keys).size)
        best_depth = depth
        if n_occ > 0 and (float(n_pts) / float(n_occ)) <= float(max_leaf_nodes):
            break
    return best_depth


def build_occupied_box_tree_from_offsets(
    nodes: np.ndarray,
    *,
    dim: Literal[2, 3],
    near_offsets: np.ndarray,
    max_leaf_nodes: int = 64,
    max_bottom_boxes: int = 64,
    max_tree_depth: int = 8,
    leaf_depth: int | None = None,
    min_coarse_levels: int = 1,
) -> OccupiedBoxTree:
    """Build a sparse occupied 2D quadtree or 3D octree over *nodes*.

    Parameters
    ----------
    nodes:
        Node coordinates of shape ``(N, dim)``.
    dim:
        Spatial dimension (``2`` or ``3``).
    near_offsets:
        Integer array of shape ``(K, dim)`` enumerating List-1 near-neighbor
        grid offsets (typically ``{-1, 0, 1}^dim`` or anisotropic stencils).
    max_leaf_nodes:
        Target maximum average number of nodes per occupied leaf box.
    max_bottom_boxes:
        Stop coarsening once the number of occupied boxes is at most this cap.
    max_tree_depth:
        Upper bound on uniform octree/quadtree leaf depth.
    leaf_depth:
        Optional explicit leaf depth override.
    min_coarse_levels:
        Minimum number of box-tree levels (``>= 1``).

    Returns
    -------
    OccupiedBoxTree
        Sparse occupied tree with exact List-1 and List-2 box pairs per level.
    """
    pts = np.ascontiguousarray(nodes, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != dim:
        raise ValueError(f"nodes must have shape (N, {dim}), got {pts.shape}")
    n_nodes = int(pts.shape[0])
    if n_nodes == 0:
        raise ValueError("nodes must be non-empty")

    root_center, root_extent = compute_bounding_cube(
        pts, pad_rel=1.0e-5, min_extent=1.0e-12, axis=0
    )
    origin = root_center - 0.5 * root_extent

    max_safe_depth = 30 if dim == 2 else 20
    if int(max_tree_depth) > max_safe_depth:
        raise ValueError(
            f"max_tree_depth={max_tree_depth} exceeds int64 key limit "
            f"({max_safe_depth}) for dim={dim}"
        )
    if leaf_depth is None:
        d_leaf = choose_occupied_leaf_depth(
            pts,
            origin,
            root_extent,
            max_leaf_nodes=max(4, int(max_leaf_nodes)),
            max_tree_depth=max(1, int(max_tree_depth)),
            min_leaf_depth=max(1, int(min_coarse_levels)),
        )
    else:
        d_leaf = int(leaf_depth)
        if d_leaf < 0 or d_leaf > max_safe_depth:
            raise ValueError(
                f"leaf_depth={leaf_depth} out of supported range "
                f"[0, {max_safe_depth}] for dim={dim}"
            )

    n_side = 1 << d_leaf
    h_leaf = root_extent / float(n_side)
    ijk_leaf = np.clip(
        np.floor((pts - origin[None, :]) / h_leaf).astype(np.int64),
        0,
        n_side - 1,
    )
    leaf_keys = encode_lexicographic_grid_keys(ijk_leaf, n_side)

    perm = np.argsort(leaf_keys, kind="stable").astype(np.int64)
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(n_nodes, dtype=np.int64)
    keys_sorted = leaf_keys[perm]
    _, first_idx, counts = np.unique(
        keys_sorted, return_index=True, return_counts=True
    )
    leaf_starts = np.ascontiguousarray(first_idx, dtype=np.int64)
    leaf_ends = np.ascontiguousarray(first_idx + counts, dtype=np.int64)
    grid_cur = np.ascontiguousarray(ijk_leaf[perm[first_idx]], dtype=np.int64)

    level_grids: list[np.ndarray] = [grid_cur]
    level_depths: list[int] = [d_leaf]
    parent_maps: list[np.ndarray] = []
    orthant_maps: list[np.ndarray] = []
    children_ptrs: list[np.ndarray] = []
    children_id_lists: list[np.ndarray] = []

    depth_cur = d_leaf
    while depth_cur > 0 and (
        grid_cur.shape[0] > max_bottom_boxes
        or len(level_grids) < min_coarse_levels
    ):
        parent_grid_raw = grid_cur >> 1
        child_orth = (grid_cur & 1).astype(np.int64)
        p_side = 1 << (depth_cur - 1)
        p_keys = encode_lexicographic_grid_keys(parent_grid_raw, p_side)
        uniq_p, first_p, inv_p = np.unique(
            p_keys, return_index=True, return_inverse=True
        )
        n_parents = int(uniq_p.size)
        parent_of = np.ascontiguousarray(inv_p, dtype=np.int64)

        order_c = np.argsort(parent_of, kind="stable").astype(np.int64)
        c_counts = np.bincount(parent_of, minlength=n_parents)
        c_ptr = np.zeros(n_parents + 1, dtype=np.int64)
        np.cumsum(c_counts, out=c_ptr[1:])

        parent_maps.append(parent_of)
        orthant_maps.append(child_orth)
        children_ptrs.append(c_ptr)
        children_id_lists.append(order_c)

        grid_cur = np.ascontiguousarray(
            parent_grid_raw[first_p], dtype=np.int64
        )
        depth_cur -= 1
        level_grids.append(grid_cur)
        level_depths.append(depth_cur)

    n_levs = len(level_grids)
    near_offs = np.asarray(near_offsets, dtype=np.int64)

    list1_sets: list[list[set[int]]] = []
    list1_arrays: list[tuple[np.ndarray, np.ndarray]] = []
    for lev in range(n_levs):
        g = level_grids[lev]
        n_b = int(g.shape[0])
        coord_to_id: dict[tuple[int, ...], int] = {
            tuple(int(v) for v in g[b]): b for b in range(n_b)
        }
        tgts: list[int] = []
        srcs: list[int] = []
        neigh_sets: list[set[int]] = []
        for b in range(n_b):
            gb = g[b]
            nset: set[int] = set()
            for off in near_offs:
                key = tuple(int(gb[a] + off[a]) for a in range(dim))
                nb = coord_to_id.get(key)
                if nb is not None:
                    nset.add(nb)
                    tgts.append(b)
                    srcs.append(nb)
            neigh_sets.append(nset)
        list1_sets.append(neigh_sets)
        list1_arrays.append(
            (np.asarray(tgts, dtype=np.int64), np.asarray(srcs, dtype=np.int64))
        )

    levels_out: list[BoxTreeLevel] = []
    for lev in range(n_levs):
        g = level_grids[lev]
        d_cur = level_depths[lev]
        h_cur = root_extent / float(1 << d_cur)
        centers = np.ascontiguousarray(
            origin[None, :] + (g.astype(np.float64) + 0.5) * h_cur,
            dtype=np.float64,
        )
        l1_t, l1_s = list1_arrays[lev]

        if lev < n_levs - 1:
            p_of: np.ndarray | None = parent_maps[lev]
            c_orth: np.ndarray | None = orthant_maps[lev]
            assert p_of is not None
            p_list1 = list1_sets[lev + 1]
            c_ptr = children_ptrs[lev]
            c_ids = children_id_lists[lev]
            l2_t_list: list[int] = []
            l2_s_list: list[int] = []
            for b in range(g.shape[0]):
                pb = int(p_of[b])
                near_b = list1_sets[lev][b]
                for p_nb in p_list1[pb]:
                    for idx_c in range(int(c_ptr[p_nb]), int(c_ptr[p_nb + 1])):
                        nb = int(c_ids[idx_c])
                        if nb not in near_b:
                            l2_t_list.append(b)
                            l2_s_list.append(nb)
            l2_t = np.asarray(l2_t_list, dtype=np.int64)
            l2_s = np.asarray(l2_s_list, dtype=np.int64)
        else:
            p_of = None
            c_orth = None
            n_b = int(g.shape[0])
            l2_t_list = []
            l2_s_list = []
            for b in range(n_b):
                near_b = list1_sets[lev][b]
                for nb in range(n_b):
                    if nb not in near_b:
                        l2_t_list.append(b)
                        l2_s_list.append(nb)
            l2_t = np.asarray(l2_t_list, dtype=np.int64)
            l2_s = np.asarray(l2_s_list, dtype=np.int64)

        levels_out.append(
            BoxTreeLevel(
                level=lev,
                tree_depth=d_cur,
                box_extent=h_cur,
                grid_coords=g,
                centers=centers,
                parent_of=p_of,
                child_orthants=c_orth,
                children_ptr=children_ptrs[lev - 1] if lev > 0 else None,
                children_ids=children_id_lists[lev - 1] if lev > 0 else None,
                list1_tgt=l1_t,
                list1_src=l1_s,
                list2_tgt=l2_t,
                list2_src=l2_s,
            )
        )

    return OccupiedBoxTree(
        dim=dim,
        root_center=root_center,
        root_extent=root_extent,
        n_nodes=n_nodes,
        leaf_depth=d_leaf,
        perm=perm,
        inv_perm=inv_perm,
        leaf_starts=leaf_starts,
        leaf_ends=leaf_ends,
        levels=tuple(levels_out),
    )
