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
    """Zero-``boxtree`` geometric representation of an FMM quadtree or octree."""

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
    _packed_children: np.ndarray | None = field(default=None, init=False, repr=False)
    _child_counts: np.ndarray | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate shapes, canonicalize dtypes, and derive integer coordinates."""
        self.dim = _check_dim(self.dim)
        centers = np.asarray(self.box_centers, dtype=np.float64)
        if centers.ndim != 2:
            raise ValueError(f"box_centers must be 2D, got shape {centers.shape!r}")
        if centers.shape[0] != self.dim and centers.shape[1] == self.dim:
            centers = centers.T
        if centers.shape[0] != self.dim:
            raise ValueError(f"centers shape {centers.shape!r} != dim={self.dim}")
        self.box_centers = np.ascontiguousarray(centers, dtype=np.float64)
        if (n_boxes := int(self.box_centers.shape[1])) < 1:
            raise ValueError("tree must contain at least one box (root)")

        self.box_levels = np.ascontiguousarray(
            np.asarray(self.box_levels, dtype=np.int32)[:n_boxes]
        )
        max_ok = _MAX_LEVEL_2D if self.dim == 2 else _MAX_LEVEL_3D
        if (max_lev := int(np.max(self.box_levels))) > max_ok:
            raise ValueError(f"max level {max_lev} > {self.dim}D limit {max_ok}")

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
        rel = ((self.box_centers - self.root_origin[:, None]) / self.root_extent) * (
            scales_i.astype(np.float64)[None, :]
        )
        self._box_coords = np.ascontiguousarray(
            np.clip(np.floor(rel).astype(np.int64).T, 0, scales_i[:, None] - 1),
            dtype=np.int64,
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
            leaves = np.ascontiguousarray(self.leaf_box_ids, dtype=np.int32)
            mask = np.zeros(n_boxes, dtype=np.int32)
            mask[leaves] = 1
            self.leaf_box_ids, self._is_leaf_mask = leaves, mask
        else:
            if self.child_box_ids is None:
                self.ensure_hierarchy()
            assert self.child_box_ids is not None
            self._is_leaf_mask = (~np.any(self.child_box_ids != 0, axis=0)).astype(
                np.int32
            )
            self.leaf_box_ids = np.flatnonzero(self._is_leaf_mask).astype(np.int32)

        ll = self.box_levels[self.leaf_box_ids] if self.leaf_box_ids.size else None
        self._leaf_level_bounds = (
            (int(ll.min()), int(ll.max())) if ll is not None else (0, 0)
        )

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
        """Ensure child/parent box arrays exist and return packed children."""
        if self._packed_children is not None and self._child_counts is not None:
            return self._packed_children, self._child_counts
        n_boxes, n_ch = self.n_boxes, 1 << self.dim
        if self.child_box_ids is None or self.parent_box_ids is None:
            keys = _encode_morton_np(self._box_coords, self.box_levels, self.dim)
            order = np.argsort(keys)
            sorted_keys = keys[order]
            parents = np.zeros(n_boxes, dtype=np.int32)
            children = np.zeros((n_ch, n_boxes), dtype=np.int32)
            if (nr := np.flatnonzero(self.box_levels > 0)).size > 0:
                nrc = self._box_coords[nr]
                p_keys = _encode_morton_np(
                    nrc >> 1, self.box_levels[nr] - 1, self.dim
                )
                p_ids = order[np.searchsorted(sorted_keys, p_keys)].astype(np.int32)
                parents[nr] = p_ids
                slots = nrc[:, 0] & 1
                for ax in range(1, self.dim):
                    slots = slots | ((nrc[:, ax] & 1) << ax)
                children[slots, p_ids] = nr.astype(np.int32, copy=False)
            if self.child_box_ids is None:
                self.child_box_ids = children
            if self.parent_box_ids is None:
                self.parent_box_ids = parents
        assert self.child_box_ids is not None
        packed = np.zeros((n_boxes, n_ch), dtype=np.int32)
        counts = np.zeros(n_boxes, dtype=np.int32)
        ch_t = self.child_box_ids.T
        for slot in range(n_ch):
            if (rows := np.flatnonzero(ch_t[:, slot] != 0)).size > 0:
                packed[rows, counts[rows]] = ch_t[rows, slot]
                counts[rows] += 1
        self._packed_children, self._child_counts = packed, counts
        return packed, counts

    @classmethod
    def from_boxtree(
        cls, tree: Any, *, queue: Any | None = None
    ) -> NativeTreeGeometry:
        """Construct ``NativeTreeGeometry`` lazily from a ``boxtree.Tree`` object."""
        n_boxes, dim = int(tree.nboxes), int(tree.dimensions)

        def _get(arr: Any) -> np.ndarray:
            if queue is not None:
                return to_host(queue, arr)
            return np.asarray(arr.get() if hasattr(arr, "get") else arr)

        return cls(
            dim=dim, box_centers=_get(tree.box_centers)[:, :n_boxes],
            box_levels=_get(tree.box_levels)[:n_boxes],
            level_start_box_nrs=_get(tree.level_start_box_nrs),
            root_origin=np.asarray(tree.bounding_box[0], np.float64).reshape(dim),
            root_extent=float(tree.root_extent),
            child_box_ids=_get(tree.box_child_ids)[:, :n_boxes],
            parent_box_ids=_get(tree.box_parent_ids)[:n_boxes],
        )


def _normalize_origin(
    dim: int, origin: np.ndarray | tuple[float, ...] | None
) -> np.ndarray:
    """Return a float64 origin vector of shape ``(dim,)``."""
    return (
        np.zeros(dim, np.float64)
        if origin is None
        else np.asarray(origin, np.float64).reshape(dim)
    )


def _morton_sorted_level_centers(
    coords: np.ndarray, lev: int, d: int, orig: np.ndarray, ext: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return Morton-sorted box centers ``(d, n)`` and levels ``(n,)`` for *lev*."""
    lv_arr = np.full(coords.shape[0], lev, dtype=np.int32)
    order = np.argsort(_encode_morton_np(coords, lv_arr, d), kind="stable")
    h = ext / float(1 << lev)
    return orig[:, None] + (coords[order].T.astype(np.float64) + 0.5) * h, lv_arr


def build_uniform_tree_geometry(
    dim: int,
    n_levels: int,
    *,
    origin: np.ndarray | tuple[float, ...] | None = None,
    extent: float = 1.0,
) -> NativeTreeGeometry:
    """Build a full uniform quadtree (2D) or octree (3D) purely in NumPy."""
    d = _check_dim(dim)
    if n_levels < 1:
        raise ValueError(f"n_levels must be >= 1, got {n_levels!r}")
    orig, ext, n_ch = _normalize_origin(d, origin), float(extent), 1 << d
    centers_list, levels_list, level_starts = [], [], [0]
    for lev in range(n_levels):
        ax_r = np.arange(1 << lev, dtype=np.int64)
        grids = np.meshgrid(*([ax_r] * d), indexing="ij")
        coords = np.stack([g.ravel() for g in grids], axis=1)
        ctrs, lv_arr = _morton_sorted_level_centers(coords, lev, d, orig, ext)
        centers_list.append(ctrs)
        levels_list.append(lv_arr)
        level_starts.append(level_starts[-1] + coords.shape[0])

    box_centers = np.concatenate(centers_list, axis=1)
    n_boxes = box_centers.shape[1]
    child_ids = np.zeros((n_ch, n_boxes), dtype=np.int32)
    parent_ids = np.zeros(n_boxes, dtype=np.int32)
    for lev in range(n_levels - 1):
        p0, c0 = level_starts[lev], level_starts[lev + 1]
        n_p = c0 - p0
        child_ids[:, p0:c0] = (
            c0 + np.arange(n_p * n_ch, dtype=np.int32).reshape(n_p, n_ch)
        ).T
        p_ids = np.arange(p0, c0, dtype=np.int32)
        parent_ids[c0 : c0 + n_p * n_ch] = np.repeat(p_ids, n_ch)
    return NativeTreeGeometry(
        dim=d, box_centers=box_centers,
        box_levels=np.concatenate(levels_list, axis=0),
        level_start_box_nrs=np.asarray(level_starts, dtype=np.int32),
        root_origin=orig, root_extent=ext,
        child_box_ids=child_ids, parent_box_ids=parent_ids,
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
    """Build an adaptive quadtree/octree in pure NumPy (balanced or unbalanced)."""
    d = _check_dim(dim)
    if max_level < 2:
        raise ValueError(f"max_level must be >= 2, got {max_level!r}")
    orig, ext = _normalize_origin(d, origin), float(extent)
    pts = (
        orig[None, :]
        + ext * np.array([[0.08] * d, [0.12 if a == 0 else 0.08 for a in range(d)]])
        if refine_centers is None
        else np.asarray(refine_centers, dtype=np.float64).reshape(-1, d)
    )
    boxes: dict[int, set[tuple[int, ...]]] = {0: {(0,) * d}}
    refined: set[tuple[int, tuple[int, ...]]] = set()
    ch_offs = tuple(itertools.product((0, 1), repeat=d))

    def _sub(lev: int, coord: tuple[int, ...]) -> None:
        if (lev, coord) in refined or lev >= max_level:
            return
        refined.add((lev, coord))
        nxt = boxes.setdefault(lev + 1, set())
        for off in ch_offs:
            nxt.add(tuple(2 * coord[a] + off[a] for a in range(d)))

    _sub(0, (0,) * d)
    for lev in range(1, max_level):
        h = ext / float(1 << lev)
        thresh = max(refine_radius * ext / float(1 << max(0, lev - 1)), 0.75 * h)
        for coord in list(boxes.get(lev, ())):
            ctr = orig + (np.asarray(coord, dtype=np.float64) + 0.5) * h
            if float(np.min(np.linalg.norm(pts - ctr[None, :], axis=1))) <= thresh:
                _sub(lev, coord)

    if balanced:
        col_offs = tuple(itertools.product((-1, 0, 1), repeat=d))
        changed = True
        while changed:
            changed = False
            for lev in range(max_level, 1, -1):
                side_p = 1 << (lev - 1)
                for coord in list(boxes.get(lev, ())):
                    pc = tuple(c >> 1 for c in coord)
                    for d_off in col_offs:
                        nbr_p = tuple(pc[a] + d_off[a] for a in range(d))
                        if all(0 <= nbr_p[a] < side_p for a in range(d)):
                            chain, cur_l, cur_c = [], lev - 1, nbr_p
                            while cur_c not in boxes.get(cur_l, set()):
                                cur_c = tuple(c >> 1 for c in cur_c)
                                cur_l -= 1
                                chain.append((cur_l, cur_c))
                            for al, ac in reversed(chain):
                                if (al, ac) not in refined:
                                    _sub(al, ac)
                                    changed = True

    centers_list, levels_list, level_starts = [], [], [0]
    for lev in range(max(boxes) + 1):
        if not (cset := boxes.get(lev, set())):
            level_starts.append(level_starts[-1])
            continue
        coords = np.asarray(sorted(cset), dtype=np.int64)
        ctrs, lv_arr = _morton_sorted_level_centers(coords, lev, d, orig, ext)
        centers_list.append(ctrs)
        levels_list.append(lv_arr)
        level_starts.append(level_starts[-1] + coords.shape[0])

    geom = NativeTreeGeometry(
        dim=d, box_centers=np.concatenate(centers_list, axis=1),
        box_levels=np.concatenate(levels_list, axis=0),
        level_start_box_nrs=np.asarray(level_starts, dtype=np.int32),
        root_origin=orig, root_extent=ext,
    )
    geom.ensure_hierarchy()
    return geom
