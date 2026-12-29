# SPDX-License-Identifier: MIT
"""Core tree geometry dataclass and pure-NumPy uniform/adaptive tree builders."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from volumential._runtime.device import to_host
from volumential._runtime.traversal._constants import (
    _MAX_LEVEL_2D,
    _MAX_LEVEL_3D,
    _check_dim,
    _encode_morton_np,
)


@dataclass
class NativeTreeGeometry:
    """Zero-``boxtree`` geometric representation of an FMM quadtree or octree.

    Only raw arrays ``(dim, box_centers, box_levels, level_start_box_nrs,
    root_origin, root_extent)`` are required. Optional ``child_box_ids``,
    ``parent_box_ids``, and ``leaf_box_ids`` are reconstructed automatically
    from integer grid coordinates when omitted.
    """

    dim: int
    box_centers: np.ndarray
    box_levels: np.ndarray
    level_start_box_nrs: np.ndarray
    root_origin: np.ndarray
    root_extent: float
    leaf_box_ids: np.ndarray | None = None
    child_box_ids: np.ndarray | None = None
    parent_box_ids: np.ndarray | None = None
    _box_coords: np.ndarray = field(init=False, repr=False)
    _is_leaf_mask: np.ndarray = field(init=False, repr=False)
    _leaf_level_bounds: tuple[int, int] = field(init=False, repr=False)
    _packed_children: np.ndarray | None = field(
        default=None, init=False, repr=False
    )
    _child_counts: np.ndarray | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate shapes, canonicalize dtypes, and derive integer coordinates."""
        self.dim = _check_dim(self.dim)
        centers = np.asarray(self.box_centers, dtype=np.float64)
        if centers.ndim != 2:
            raise ValueError(
                f"box_centers must be 2D, got shape {centers.shape!r}"
            )
        if centers.shape[0] != self.dim and centers.shape[1] == self.dim:
            centers = centers.T
        if centers.shape[0] != self.dim:
            raise ValueError(
                f"box_centers shape {centers.shape!r} incompatible with "
                f"dim={self.dim}"
            )
        self.box_centers = np.ascontiguousarray(centers, dtype=np.float64)
        n_boxes = int(self.box_centers.shape[1])
        if n_boxes < 1:
            raise ValueError("tree must contain at least one box (root)")

        self.box_levels = np.ascontiguousarray(
            np.asarray(self.box_levels, dtype=np.int32)[:n_boxes]
        )
        max_allowed = _MAX_LEVEL_2D if self.dim == 2 else _MAX_LEVEL_3D
        max_lev = int(np.max(self.box_levels))
        if max_lev > max_allowed:
            raise ValueError(
                f"max box level {max_lev} exceeds {self.dim}D int64 Morton "
                f"limit {max_allowed}"
            )

        self.level_start_box_nrs = np.ascontiguousarray(
            np.asarray(self.level_start_box_nrs, dtype=np.int32)
        )
        self.root_origin = np.ascontiguousarray(
            np.asarray(self.root_origin, dtype=np.float64).reshape(self.dim)
        )
        self.root_extent = float(self.root_extent)
        if self.root_extent <= 0.0:
            raise ValueError(f"root_extent must be > 0, got {self.root_extent!r}")

        scales_i = np.int64(1) << self.box_levels.astype(np.int64)
        rel = (
            (self.box_centers - self.root_origin[:, None]) / self.root_extent
        ) * scales_i.astype(np.float64)[None, :]
        coords = np.floor(rel).astype(np.int64).T
        self._box_coords = np.ascontiguousarray(
            np.clip(coords, 0, scales_i[:, None] - 1), dtype=np.int64
        )

        n_ch = 1 << self.dim
        if self.child_box_ids is not None:
            ch = np.asarray(self.child_box_ids, dtype=np.int32)
            if ch.shape[0] != n_ch and ch.shape[1] == n_ch:
                ch = ch.T
            self.child_box_ids = np.ascontiguousarray(ch[:, :n_boxes])
        if self.parent_box_ids is not None:
            self.parent_box_ids = np.ascontiguousarray(
                np.asarray(self.parent_box_ids, dtype=np.int32)[:n_boxes]
            )

        if self.leaf_box_ids is not None:
            leaves = np.ascontiguousarray(
                np.asarray(self.leaf_box_ids, dtype=np.int32)
            )
            mask = np.zeros(n_boxes, dtype=np.int32)
            mask[leaves] = 1
            self.leaf_box_ids = leaves
            self._is_leaf_mask = mask
        else:
            if self.child_box_ids is None:
                self.ensure_hierarchy()
            assert self.child_box_ids is not None
            self._is_leaf_mask = (~np.any(self.child_box_ids != 0, axis=0)).astype(
                np.int32
            )
            self.leaf_box_ids = np.flatnonzero(self._is_leaf_mask).astype(np.int32)

        if self.leaf_box_ids.size > 0:
            ll = self.box_levels[self.leaf_box_ids]
            self._leaf_level_bounds = (int(ll.min()), int(ll.max()))
        else:
            self._leaf_level_bounds = (0, 0)

    @property
    def n_boxes(self) -> int:
        """Return total number of boxes in the tree."""
        return int(self.box_centers.shape[1])

    @property
    def n_levels(self) -> int:
        """Return number of levels (``max_level + 1``)."""
        return int(np.max(self.box_levels)) + 1

    @property
    def n_leaves(self) -> int:
        """Return number of leaf boxes in the tree."""
        assert self.leaf_box_ids is not None
        return int(self.leaf_box_ids.shape[0])

    @property
    def box_coords(self) -> np.ndarray:
        """Return int64 integer grid coordinates of shape ``(n_boxes, dim)``."""
        return self._box_coords

    @property
    def is_leaf_mask(self) -> np.ndarray:
        """Return int32 mask of shape ``(n_boxes,)`` (``1`` for leaf)."""
        return self._is_leaf_mask

    def ensure_hierarchy(self) -> tuple[np.ndarray, np.ndarray]:
        """Ensure ``child_box_ids`` and ``parent_box_ids`` exist, rebuilding if None.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(packed_children, child_counts)`` where ``packed_children`` has
            shape ``(n_boxes, 2**dim)`` with valid children packed in
            ``[0 : child_counts[b])``.
        """
        if self._packed_children is not None and self._child_counts is not None:
            return self._packed_children, self._child_counts

        n_boxes = self.n_boxes
        n_ch = 1 << self.dim
        if self.child_box_ids is None or self.parent_box_ids is None:
            keys = _encode_morton_np(self._box_coords, self.box_levels, self.dim)
            order = np.argsort(keys)
            sorted_keys = keys[order]
            parents = np.zeros(n_boxes, dtype=np.int32)
            children = np.zeros((n_ch, n_boxes), dtype=np.int32)
            nr_ids = np.flatnonzero(self.box_levels > 0)
            if nr_ids.size > 0:
                nr_coords = self._box_coords[nr_ids]
                p_keys = _encode_morton_np(
                    nr_coords >> 1, self.box_levels[nr_ids] - 1, self.dim
                )
                pos = np.searchsorted(sorted_keys, p_keys)
                p_ids = order[pos].astype(np.int32, copy=False)
                parents[nr_ids] = p_ids
                slots = nr_coords[:, 0] & 1
                for axis in range(1, self.dim):
                    slots = slots | ((nr_coords[:, axis] & 1) << axis)
                children[slots, p_ids] = nr_ids.astype(np.int32, copy=False)
            if self.child_box_ids is None:
                self.child_box_ids = children
            if self.parent_box_ids is None:
                self.parent_box_ids = parents

        assert self.child_box_ids is not None
        packed = np.zeros((n_boxes, n_ch), dtype=np.int32)
        counts = np.zeros(n_boxes, dtype=np.int32)
        ch_t = self.child_box_ids.T
        for slot in range(n_ch):
            cid = ch_t[:, slot]
            rows = np.flatnonzero(cid != 0)
            if rows.size > 0:
                packed[rows, counts[rows]] = cid[rows]
                counts[rows] += 1
        self._packed_children = packed
        self._child_counts = counts
        return packed, counts

    @classmethod
    def from_boxtree(
        cls,
        tree: Any,
        *,
        queue: Any | None = None,
    ) -> NativeTreeGeometry:
        """Construct ``NativeTreeGeometry`` lazily from a ``boxtree.Tree`` object.

        Uses duck-typing without importing ``boxtree`` so Layer-0 stays
        completely decoupled. Accepts both host trees and PyOpenCL device trees.
        """
        n_boxes = int(tree.nboxes)
        dim = int(tree.dimensions)

        def _get(arr: Any) -> np.ndarray:
            if queue is not None:
                return to_host(queue, arr)
            return np.asarray(arr.get() if hasattr(arr, "get") else arr)

        return cls(
            dim=dim,
            box_centers=_get(tree.box_centers)[:, :n_boxes],
            box_levels=_get(tree.box_levels)[:n_boxes],
            level_start_box_nrs=_get(tree.level_start_box_nrs),
            root_origin=np.asarray(tree.bounding_box[0], dtype=np.float64).reshape(
                dim
            ),
            root_extent=float(tree.root_extent),
            child_box_ids=_get(tree.box_child_ids)[:, :n_boxes],
            parent_box_ids=_get(tree.box_parent_ids)[:n_boxes],
        )


def _normalize_origin(
    dim: int, origin: np.ndarray | tuple[float, ...] | None
) -> np.ndarray:
    """Return a float64 origin vector of shape ``(dim,)``."""
    return (
        np.zeros(dim, dtype=np.float64)
        if origin is None
        else np.asarray(origin, dtype=np.float64).reshape(dim)
    )


def _morton_sorted_level_centers(
    coords: np.ndarray, lev: int, d: int, orig: np.ndarray, ext: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return Morton-sorted box centers ``(d, n)`` and levels ``(n,)`` for *lev*."""
    lv_arr = np.full(coords.shape[0], lev, dtype=np.int32)
    order = np.argsort(_encode_morton_np(coords, lv_arr, d), kind="stable")
    h = ext / float(1 << lev)
    centers = orig[:, None] + (coords[order].T.astype(np.float64) + 0.5) * h
    return centers, lv_arr


def build_uniform_tree_geometry(
    dim: int,
    n_levels: int,
    *,
    origin: np.ndarray | tuple[float, ...] | None = None,
    extent: float = 1.0,
) -> NativeTreeGeometry:
    """Build a full uniform quadtree (2D) or octree (3D) purely in NumPy.

    Boxes are ordered level-by-level, and in Morton order within each level.
    """
    d = _check_dim(dim)
    if n_levels < 1:
        raise ValueError(f"n_levels must be >= 1, got {n_levels!r}")
    orig, ext, n_ch = _normalize_origin(d, origin), float(extent), 1 << d

    centers_list: list[np.ndarray] = []
    levels_list: list[np.ndarray] = []
    level_starts = [0]
    for lev in range(n_levels):
        axis_range = np.arange(1 << lev, dtype=np.int64)
        grids = np.meshgrid(*([axis_range] * d), indexing="ij")
        coords = np.stack([g.ravel() for g in grids], axis=1)
        ctrs, lv_arr = _morton_sorted_level_centers(coords, lev, d, orig, ext)
        centers_list.append(ctrs)
        levels_list.append(lv_arr)
        level_starts.append(level_starts[-1] + coords.shape[0])

    box_centers = np.concatenate(centers_list, axis=1)
    box_levels = np.concatenate(levels_list, axis=0)
    n_boxes = box_centers.shape[1]
    child_ids = np.zeros((n_ch, n_boxes), dtype=np.int32)
    parent_ids = np.zeros(n_boxes, dtype=np.int32)

    for lev in range(n_levels - 1):
        p0, c0 = level_starts[lev], level_starts[lev + 1]
        n_parent = c0 - p0
        pids = np.arange(p0, c0, dtype=np.int32)
        cids = c0 + np.arange(n_parent * n_ch, dtype=np.int32).reshape(
            n_parent, n_ch
        )
        child_ids[:, p0:c0] = cids.T
        parent_ids[c0 : c0 + n_parent * n_ch] = np.repeat(pids, n_ch)

    return NativeTreeGeometry(
        dim=d,
        box_centers=box_centers,
        box_levels=box_levels,
        level_start_box_nrs=np.asarray(level_starts, dtype=np.int32),
        root_origin=orig,
        root_extent=ext,
        child_box_ids=child_ids,
        parent_box_ids=parent_ids,
    )


def build_adaptive_tree_geometry(
    dim: int,
    *,
    max_level: int = 5,
    balanced: bool = True,
    refine_centers: np.ndarray | None = None,
    refine_radius: float = 0.14,
    origin: np.ndarray | tuple[float, ...] | None = None,
    extent: float = 1.0,
) -> NativeTreeGeometry:
    """Build an adaptive quadtree/octree in pure NumPy (balanced or unbalanced).

    Parameters
    ----------
    dim:
        Spatial dimension (2 or 3).
    max_level:
        Maximum refinement depth (>= 2).
    balanced:
        If ``True``, enforce strict 2:1 balance (``max_level_jump <= 1``).
        If ``False``, leave deeply unbalanced transitions
        (``max_level_jump >= 2``) intact.
    refine_centers:
        Optional array of shape ``(n_pts, dim)`` attracting refinement.
    refine_radius:
        Base refinement influence radius around each center.
    origin:
        Root box origin (defaults to zeros).
    extent:
        Root box side length.
    """
    d = _check_dim(dim)
    if max_level < 2:
        raise ValueError(f"max_level must be >= 2, got {max_level!r}")
    orig = _normalize_origin(d, origin)
    ext = float(extent)
    if refine_centers is None:
        pts = orig[None, :] + ext * np.array(
            [[0.08] * d, [0.12 if ax == 0 else 0.08 for ax in range(d)]],
            dtype=np.float64,
        )
    else:
        pts = np.asarray(refine_centers, dtype=np.float64).reshape(-1, d)

    boxes_by_level: dict[int, set[tuple[int, ...]]] = {0: {(0,) * d}}
    refined_nodes: set[tuple[int, tuple[int, ...]]] = set()
    child_offsets = tuple(itertools.product((0, 1), repeat=d))

    def _subdivide(lev: int, coord: tuple[int, ...]) -> None:
        if (lev, coord) in refined_nodes or lev >= max_level:
            return
        refined_nodes.add((lev, coord))
        nxt = boxes_by_level.setdefault(lev + 1, set())
        for off in child_offsets:
            nxt.add(tuple(2 * coord[a] + off[a] for a in range(d)))

    _subdivide(0, (0,) * d)
    for lev in range(1, max_level):
        h = ext / float(1 << lev)
        thresh = max(refine_radius * ext / float(1 << max(0, lev - 1)), 0.75 * h)
        for coord in list(boxes_by_level.get(lev, ())):
            center = orig + (np.asarray(coord, dtype=np.float64) + 0.5) * h
            if float(np.min(np.linalg.norm(pts - center[None, :], axis=1))) <= (
                thresh
            ):
                _subdivide(lev, coord)

    if balanced:
        col_offs = tuple(itertools.product((-1, 0, 1), repeat=d))
        changed = True
        while changed:
            changed = False
            for lev in range(max_level, 1, -1):
                side_p = 1 << (lev - 1)
                for coord in list(boxes_by_level.get(lev, ())):
                    p_coord = tuple(c >> 1 for c in coord)
                    for d_off in col_offs:
                        nbr_p = tuple(p_coord[a] + d_off[a] for a in range(d))
                        if all(0 <= nbr_p[a] < side_p for a in range(d)):
                            ancestor_chain = []
                            cur_l, cur_c = lev - 1, nbr_p
                            while cur_c not in boxes_by_level.get(cur_l, set()):
                                cur_c = tuple(c >> 1 for c in cur_c)
                                cur_l -= 1
                                ancestor_chain.append((cur_l, cur_c))
                            for al, ac in reversed(ancestor_chain):
                                if (al, ac) not in refined_nodes:
                                    _subdivide(al, ac)
                                    changed = True

    n_levels = max(boxes_by_level) + 1
    centers_list: list[np.ndarray] = []
    levels_list: list[np.ndarray] = []
    level_starts = [0]
    for lev in range(n_levels):
        coords_set = boxes_by_level.get(lev, set())
        if not coords_set:
            level_starts.append(level_starts[-1])
            continue
        coords = np.asarray(sorted(coords_set), dtype=np.int64)
        ctrs, lv_arr = _morton_sorted_level_centers(coords, lev, d, orig, ext)
        centers_list.append(ctrs)
        levels_list.append(lv_arr)
        level_starts.append(level_starts[-1] + coords.shape[0])

    geom = NativeTreeGeometry(
        dim=d,
        box_centers=np.concatenate(centers_list, axis=1),
        box_levels=np.concatenate(levels_list, axis=0),
        level_start_box_nrs=np.asarray(level_starts, dtype=np.int32),
        root_origin=orig,
        root_extent=ext,
    )
    geom.ensure_hierarchy()
    return geom
