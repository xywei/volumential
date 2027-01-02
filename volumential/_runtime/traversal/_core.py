# SPDX-License-Identifier: MIT
"""Layer-0 Morton codecs, tree geometry, Morton hash table, DTT, CSR, and halos."""

from __future__ import annotations

import contextlib
import itertools
import math
import weakref
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from loopty import Rows

from volumential._runtime.device import to_device, to_host
from volumential._runtime.schedule import select_1d_schedule, specialize_schedule
from volumential._runtime.traversal._kernels import (
    _dtt_action_schedule,
    _dtt_expand_pairs_schedule,
    _dtt_gap_schedule,
    _morton_encode_schedules,
    _morton_hash_lookup_schedule,
    _morton_hash_slot_schedule,
)


TraversalMode = Literal[
    "colleague", "cooperative_dual_tree", "implicit_morton",
    "dual_tree", "explicit_csr", "auto",
]
ResolvedTraversalMode = Literal[
    "colleague", "cooperative_dual_tree", "implicit_morton",
    "dual_tree", "explicit_csr",
]
_MAX_LEVEL_2D, _MAX_LEVEL_3D = 28, 19
MAX_MORTON_LEVEL_2D, MAX_MORTON_LEVEL_3D = 31, 21
_LEVEL_MULTIPLIER, _POW2_TABLE_LEN = 32, 32
_POW2_DIFF_OFFSET, _POW2_DIFF_LEN = 32, 64
_ALL_HALO_SCOPE_NAMES = ("list1", "list2", "list3", "list4")


def _i32(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.int32)


def _empty_pair_arrays() -> tuple[np.ndarray, np.ndarray]:
    e = np.empty(0, dtype=np.int32)
    return e, e


def _concat_i32(parts: Sequence[np.ndarray]) -> np.ndarray:
    if not parts:
        return np.empty(0, dtype=np.int32)
    return _i32(parts[0] if len(parts) == 1 else np.concatenate(parts))


def _concat_pairs(
    t_parts: Sequence[np.ndarray], s_parts: Sequence[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    if not t_parts:
        return _empty_pair_arrays()
    return _concat_i32(t_parts), _concat_i32(s_parts)


def _unique_ext_halo(arr: np.ndarray, omask: np.ndarray) -> np.ndarray:
    if arr.size == 0 or (ext := arr[~omask[arr]]).size == 0:
        return np.empty(0, dtype=np.int32)
    return np.unique(ext).astype(np.int32, copy=False)


def _cached_device_bufs(
    cache: weakref.WeakKeyDictionary[Any, dict[str, Any]],
    queue: Any,
    host_arrays_fn: Any,
) -> dict[str, Any]:
    ctx = queue.context
    with contextlib.suppress(TypeError):
        if (cached := cache.get(ctx)) is not None:
            return cached
    bufs = {k: to_device(queue, v) for k, v in host_arrays_fn().items()}
    with contextlib.suppress(TypeError):
        cache[ctx] = bufs
    return bufs


def _compute_level_starts(levels: np.ndarray) -> tuple[np.ndarray, int]:
    n_levels = (int(np.max(levels)) if levels.size else 0) + 1
    starts = np.zeros(n_levels + 1, dtype=np.int32)
    np.cumsum(np.bincount(levels, minlength=n_levels), out=starts[1:])
    return starts, n_levels


def _coords_to_octant(
    coords: np.ndarray, dim: int, levels: np.ndarray | None = None
) -> np.ndarray:
    coct = sum(((coords[:, a] & 1).astype(np.int32)) << a for a in range(dim))
    if levels is not None:
        coct[levels == 0] = 0
    return coct


def _build_children_from_parents(
    parents: np.ndarray, octants: np.ndarray, levels: np.ndarray, dim: int
) -> np.ndarray:
    children = np.zeros((1 << dim, int(levels.shape[0])), dtype=np.int32)
    if (nr := np.flatnonzero(levels > 0)).size > 0:
        children[octants[nr], parents[nr]] = nr.astype(np.int32, copy=False)
    return children


def _pack_children(children: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_ch, n_boxes = int(children.shape[0]), int(children.shape[1])
    packed, counts = np.zeros((n_boxes, n_ch), np.int32), np.zeros(n_boxes, np.int32)
    ch_t = children.T
    for slot in range(n_ch):
        if (rows := np.flatnonzero(ch_t[:, slot] > 0)).size > 0:
            packed[rows, counts[rows]] = ch_t[rows, slot]
            counts[rows] += 1
    return packed, counts


def _check_dim(dim: int) -> int:
    if (d := int(dim)) not in (2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")
    return d


@lru_cache(maxsize=2)
def _col_offsets(
    dim: int,
) -> tuple[int, int, tuple[tuple[int, ...], ...], dict[tuple[int, ...], int]]:
    d = _check_dim(dim)
    offs = tuple(itertools.product((-1, 0, 1), repeat=d))
    return d, 1 << d, offs, {o: i for i, o in enumerate(offs)}


@lru_cache(maxsize=2)
def _morton_dilation_lut(dim: int) -> np.ndarray:
    d = _check_dim(dim)
    return np.asarray(
        [sum((1 << (d * b)) for b in range(8) if (v >> b) & 1) for v in range(256)],
        dtype=np.int64,
    )


@lru_cache(maxsize=2)
def _morton_compact_lut_u64(dim: int) -> np.ndarray:
    d = _check_dim(dim)
    bits, n_out = (8, 4) if d == 2 else (9, 3)
    return np.asarray(
        [
            sum((1 << b) for b in range(n_out) if (v >> (d * b)) & 1)
            for v in range(1 << bits)
        ],
        dtype=np.uint64,
    )


def _check_dim_level(dim: int, level: int | None) -> tuple[int, int]:
    d = _check_dim(dim)
    max_lev = MAX_MORTON_LEVEL_2D if d == 2 else MAX_MORTON_LEVEL_3D
    if level is not None and not (0 <= int(level) <= max_lev):
        raise ValueError(f"level={level} out of int64 Morton range [0, {max_lev}]")
    return d, max_lev if level is None else int(level)


def encode_morton_level_i64(
    coords: np.ndarray, dim: int, level: int | None = None
) -> np.ndarray:
    """Encode ``(N, dim)`` grid coordinates into signed ``int64`` Morton keys."""
    d, eff_lev = _check_dim_level(dim, level)
    arr = np.asarray(coords, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != d:
        raise ValueError(f"coords must have shape (N, {d}), got {arr.shape!r}")
    if arr.shape[0] == 0:
        return np.empty(0, dtype=np.int64)
    if int(arr.min()) < 0:
        raise ValueError("Morton coordinates must be non-negative")
    if (max_c := int(arr.max())) >= (1 << eff_lev):
        raise OverflowError(f"coord exceeds {(1 << eff_lev) - 1} for {d}D Morton")
    lut = _morton_dilation_lut(d).astype(np.uint64, copy=False)
    u, code = arr.astype(np.uint64, copy=False), np.zeros(arr.shape[0], np.uint64)
    for b in range(max(1, (max(1, max_c.bit_length()) + 7) // 8)):
        sh = np.uint64(8 * b)
        chunk = lut[(u[:, 0] >> sh) & np.uint64(255)]
        for ax in range(1, d):
            chunk |= lut[(u[:, ax] >> sh) & np.uint64(255)] << np.uint64(ax)
        code |= chunk << np.uint64(8 * d * b)
    return np.ascontiguousarray(code.astype(np.int64, copy=False))


def decode_morton_level_i64(
    keys: np.ndarray, dim: int, level: int | None = None
) -> np.ndarray:
    """Decode signed ``int64`` Morton keys back to ``(N, dim)`` coords."""
    d, eff_lev = _check_dim_level(dim, level)
    c = np.asarray(keys, dtype=np.int64)
    if c.ndim != 1:
        raise ValueError(f"keys must be 1D, got shape {c.shape!r}")
    if c.size == 0:
        return np.empty((0, d), dtype=np.int64)
    if int(c.min()) < 0:
        raise ValueError("Morton keys must be non-negative")
    u, lut = c.astype(np.uint64, copy=False), _morton_compact_lut_u64(d)
    bits, step = (8, 4) if d == 2 else (9, 3)
    mask, out = np.uint64((1 << bits) - 1), np.zeros((c.size, d), dtype=np.uint64)
    for k in range(max(1, (eff_lev + step - 1) // step)):
        sh_in, sh_out = np.uint64(bits * k), np.uint64(step * k)
        for ax in range(d):
            out[:, ax] |= lut[(u >> (sh_in + np.uint64(ax))) & mask] << sh_out
    return np.ascontiguousarray(out.astype(np.int64, copy=False))


def morton_superbox_leaf_range_i64(
    super_idx: int, *, level: int, l_cut: int, dim: int
) -> tuple[int, int]:
    """Return ``(leaf_start_i64, leaf_end_i64)`` for Morton super-box *super_idx*."""
    d = _check_dim(dim)
    if not (0 <= int(l_cut) <= int(level)):
        raise ValueError(f"require 0 <= l_cut <= level, got {l_cut}, {level}")
    n_super, s = 1 << (d * int(l_cut)), int(super_idx)
    if not (0 <= s < n_super):
        raise ValueError(f"super_idx={s} out of range [0, {n_super})")
    lps = 1 << (d * (int(level) - int(l_cut)))
    return s * lps, (s + 1) * lps


@lru_cache(maxsize=1)
def _pow2_table() -> np.ndarray:
    return np.int64(1) << np.arange(_POW2_TABLE_LEN, dtype=np.int64)


@lru_cache(maxsize=1)
def _pow2_diff_table() -> np.ndarray:
    ks = np.abs(np.arange(_POW2_DIFF_LEN, dtype=np.int64) - _POW2_DIFF_OFFSET)
    return np.int64(1) << np.minimum(ks, 29)


@lru_cache(maxsize=2)
def _div_mod_luts(dim: int) -> tuple[np.ndarray, np.ndarray]:
    mc = 1 << _check_dim(dim)
    ks = np.arange(mc * mc, dtype=np.int32)
    div_l, mod_l = np.zeros((mc + 1, mc * mc), np.int32), np.zeros(
        (mc + 1, mc * mc), np.int32
    )
    for cs in range(1, mc + 1):
        div_l[cs], mod_l[cs] = np.minimum(ks // cs, mc - 1), ks % cs
    return div_l, mod_l


@lru_cache(maxsize=2)
def list1_case_specs_for_dim(dim: int) -> tuple[tuple[int, tuple[int, ...]], ...]:
    """Return ordered ``(dlev, offset)`` case specifications for 2:1 List 1."""
    d, _, col, _ = _col_offsets(dim)
    return (
        tuple((0, o) for o in col)
        + tuple((-1, o) for o in col if any(o))
        + tuple(
            (1, o) for o in itertools.product((-1, 0, 1, 2), repeat=d)
            if not all(0 <= v <= 1 for v in o)
        )
    )


@lru_cache(maxsize=2)
def _list2_offset_table(dim: int) -> np.ndarray:
    d, n_ch, dp_all, _ = _col_offsets(dim)
    tbl = np.zeros((n_ch, (6**d) - (3**d), d), dtype=np.int32)
    q_all = tuple(itertools.product((0, 1), repeat=d))
    for p in q_all:
        tbl[sum(p[a] << a for a in range(d))] = [
            tuple(2 * dp[a] + q[a] - p[a] for a in range(d))
            for dp in dp_all for q in q_all
            if max(abs(2 * dp[a] + q[a] - p[a]) for a in range(d)) >= 2
        ]
    return tbl


@lru_cache(maxsize=2)
def _list3_fine_offsets(dim: int) -> np.ndarray:
    d = _check_dim(dim)
    return np.asarray(
        [
            o for o in itertools.product(range(-2, 4), repeat=d)
            if not all(-1 <= v <= 2 for v in o)
        ],
        dtype=np.int64,
    )


@lru_cache(maxsize=2)
def _list4_parent_offsets(dim: int) -> np.ndarray:
    _, _, col, _ = _col_offsets(dim)
    return np.asarray([o for o in col if any(o)], dtype=np.int64)


def _hash_key_np(keys: np.ndarray, capacity: int) -> np.ndarray:
    k = np.asarray(keys, dtype=np.int64)
    mixed = (
        (k & np.int64(0xFFFF)) * np.int64(40503)
        + ((k >> np.int64(16)) & np.int64(0xFFFF)) * np.int64(25013)
        + ((k >> np.int64(32)) & np.int64(0xFFFF)) * np.int64(15731)
    )
    cap = int(capacity)
    return (
        mixed & np.int64(cap - 1) if cap > 0 and (cap & (cap - 1)) == 0
        else mixed % np.int64(cap)
    )


def _encode_morton_np(
    coords: np.ndarray, levels: np.ndarray, dim: int
) -> np.ndarray:
    if coords.shape[0] == 0:
        return np.empty(0, dtype=np.int64)
    return (encode_morton_level_i64(coords, dim) << np.int64(5)) | np.asarray(
        levels, dtype=np.int64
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
        self.dim = _check_dim(self.dim)
        ctrs = np.asarray(self.box_centers, dtype=np.float64)
        if ctrs.ndim != 2:
            raise ValueError(f"box_centers must be 2D, got shape {ctrs.shape!r}")
        if ctrs.shape[0] != self.dim and ctrs.shape[1] == self.dim:
            ctrs = ctrs.T
        if ctrs.shape[0] != self.dim:
            raise ValueError(f"centers shape {ctrs.shape!r} != dim={self.dim}")
        self.box_centers = np.ascontiguousarray(ctrs, dtype=np.float64)
        if (n_boxes := int(self.box_centers.shape[1])) < 1:
            raise ValueError("tree must contain at least one box (root)")
        self.box_levels = _i32(np.asarray(self.box_levels)[:n_boxes])
        max_ok = _MAX_LEVEL_2D if self.dim == 2 else _MAX_LEVEL_3D
        if (max_lev := int(np.max(self.box_levels))) > max_ok:
            raise ValueError(f"max level {max_lev} > {self.dim}D limit {max_ok}")
        self.level_start_box_nrs = _i32(self.level_start_box_nrs)
        self.root_origin = np.ascontiguousarray(
            np.asarray(self.root_origin, np.float64).reshape(self.dim)
        )
        self.root_extent = float(self.root_extent)
        if self.root_extent <= 0.0:
            raise ValueError(f"root_extent must be > 0, got {self.root_extent!r}")
        sc_i = np.int64(1) << self.box_levels.astype(np.int64)
        rel = ((self.box_centers - self.root_origin[:, None]) / self.root_extent) * (
            sc_i.astype(np.float64)[None, :]
        )
        self._box_coords = np.ascontiguousarray(
            np.clip(np.floor(rel).astype(np.int64).T, 0, sc_i[:, None] - 1), np.int64
        )
        n_ch = 1 << self.dim
        if self.child_box_ids is not None:
            ch = np.asarray(self.child_box_ids, dtype=np.int32)
            ch_t = ch.T if ch.shape[0] != n_ch and ch.shape[1] == n_ch else ch
            self.child_box_ids = _i32(ch_t[:, :n_boxes])
        if self.parent_box_ids is not None:
            self.parent_box_ids = _i32(np.asarray(self.parent_box_ids)[:n_boxes])
        if self.leaf_box_ids is not None:
            self.leaf_box_ids = _i32(self.leaf_box_ids)
            self._is_leaf_mask = np.zeros(n_boxes, dtype=np.int32)
            self._is_leaf_mask[self.leaf_box_ids] = 1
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
        n_boxes = self.n_boxes
        if self.child_box_ids is None or self.parent_box_ids is None:
            keys = _encode_morton_np(self._box_coords, self.box_levels, self.dim)
            order = np.argsort(keys)
            skeys = keys[order]
            parents = np.zeros(n_boxes, dtype=np.int32)
            if (nr := np.flatnonzero(self.box_levels > 0)).size > 0:
                pkeys = _encode_morton_np(
                    self._box_coords[nr] >> 1, self.box_levels[nr] - 1, self.dim
                )
                parents[nr] = order[np.searchsorted(skeys, pkeys)].astype(np.int32)
            if self.child_box_ids is None:
                coct = _coords_to_octant(self._box_coords, self.dim, self.box_levels)
                self.child_box_ids = _build_children_from_parents(
                    parents, coct, self.box_levels, self.dim
                )
            if self.parent_box_ids is None:
                self.parent_box_ids = parents
        assert self.child_box_ids is not None
        self._packed_children, self._child_counts = _pack_children(
            self.child_box_ids
        )
        return self._packed_children, self._child_counts

    @classmethod
    def from_boxtree(
        cls, tree: Any, *, queue: Any | None = None
    ) -> NativeTreeGeometry:
        """Construct ``NativeTreeGeometry`` lazily from a ``boxtree.Tree`` object."""
        n_boxes, dim = int(tree.nboxes), int(tree.dimensions)

        def _get(arr: Any) -> np.ndarray:
            return (
                to_host(queue, arr) if queue is not None
                else np.asarray(arr.get() if hasattr(arr, "get") else arr)
            )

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
    return (
        np.zeros(dim, np.float64) if origin is None
        else np.asarray(origin, np.float64).reshape(dim)
    )


def _assemble_level_coords(
    level_coords: Sequence[np.ndarray], d: int, orig: np.ndarray, ext: float
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    ctrs_l, lv_l, starts = [], [], [0]
    for lev, coords in enumerate(level_coords):
        if coords.shape[0] == 0:
            starts.append(starts[-1])
            continue
        lv_arr = np.full(coords.shape[0], lev, dtype=np.int32)
        order = np.argsort(_encode_morton_np(coords, lv_arr, d), kind="stable")
        h = ext / float(1 << lev)
        ctrs_l.append(orig[:, None] + (coords[order].T.astype(np.float64) + 0.5) * h)
        lv_l.append(lv_arr)
        starts.append(starts[-1] + coords.shape[0])
    return np.concatenate(ctrs_l, axis=1), np.concatenate(lv_l, axis=0), starts


def build_uniform_tree_geometry(
    dim: int, n_levels: int, *,
    origin: np.ndarray | tuple[float, ...] | None = None, extent: float = 1.0,
) -> NativeTreeGeometry:
    """Build a full uniform quadtree (2D) or octree (3D) purely in NumPy."""
    d = _check_dim(dim)
    if n_levels < 1:
        raise ValueError(f"n_levels must be >= 1, got {n_levels!r}")
    orig, ext, n_ch = _normalize_origin(d, origin), float(extent), 1 << d
    lcoords = [
        np.stack(
            [
                g.ravel() for g in np.meshgrid(
                    *([np.arange(1 << lv, dtype=np.int64)] * d), indexing="ij"
                )
            ],
            axis=1,
        )
        for lv in range(n_levels)
    ]
    ctrs, levels, starts = _assemble_level_coords(lcoords, d, orig, ext)
    nb = ctrs.shape[1]
    child_ids, parent_ids = np.zeros((n_ch, nb), np.int32), np.zeros(nb, np.int32)
    for lv in range(n_levels - 1):
        p0, c0 = starts[lv], starts[lv + 1]
        np_l = c0 - p0
        child_ids[:, p0:c0] = (
            c0 + np.arange(np_l * n_ch, dtype=np.int32).reshape(np_l, n_ch)
        ).T
        parent_ids[c0 : c0 + np_l * n_ch] = np.repeat(
            np.arange(p0, c0, dtype=np.int32), n_ch
        )
    return NativeTreeGeometry(
        dim=d, box_centers=ctrs, box_levels=levels,
        level_start_box_nrs=np.asarray(starts, dtype=np.int32),
        root_origin=orig, root_extent=ext,
        child_box_ids=child_ids, parent_box_ids=parent_ids,
    )


def build_adaptive_tree_geometry(
    dim: int, *, max_level: int = 5, balanced: bool = True,
    refine_centers: np.ndarray | None = None, refine_radius: float = 0.14,
    origin: np.ndarray | tuple[float, ...] | None = None, extent: float = 1.0,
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
        if (lev, coord) not in refined and lev < max_level:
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
        col_offs, changed = _col_offsets(d)[2], True
        while changed:
            changed = False
            for lev in range(max_level, 1, -1):
                side_p = 1 << (lev - 1)
                for coord in list(boxes.get(lev, ())):
                    pc = tuple(c >> 1 for c in coord)
                    for do in col_offs:
                        np_c = tuple(pc[a] + do[a] for a in range(d))
                        if all(0 <= np_c[a] < side_p for a in range(d)):
                            chain, cl, cc = [], lev - 1, np_c
                            while cc not in boxes.get(cl, set()):
                                cc, cl = tuple(c >> 1 for c in cc), cl - 1
                                chain.append((cl, cc))
                            for al, ac in reversed(chain):
                                if (al, ac) not in refined:
                                    _sub(al, ac)
                                    changed = True
    lcoords = [
        np.asarray(sorted(boxes.get(lv, ())), dtype=np.int64).reshape(-1, d)
        for lv in range(max(boxes) + 1)
    ]
    ctrs, levels, starts = _assemble_level_coords(lcoords, d, orig, ext)
    geom = NativeTreeGeometry(
        dim=d, box_centers=ctrs, box_levels=levels,
        level_start_box_nrs=np.asarray(starts, dtype=np.int32),
        root_origin=orig, root_extent=ext,
    )
    geom.ensure_hierarchy()
    return geom


@dataclass
class MortonHashTable:
    """Compact open-addressing linear-probing Morton hash table."""

    dim: int
    capacity: int
    max_probe_len: int
    ht_keys: np.ndarray
    ht_vals: np.ndarray
    box_keys: np.ndarray
    morton_order: np.ndarray
    _dev_cache: weakref.WeakKeyDictionary[Any, dict[str, Any]] = field(
        default_factory=weakref.WeakKeyDictionary, init=False, repr=False
    )

    @property
    def nbytes(self) -> int:
        """Return total byte footprint of the hash table arrays."""
        return int(self.ht_keys.nbytes + self.ht_vals.nbytes)

    def _device_buffers(
        self, geom: NativeTreeGeometry, queue: Any
    ) -> dict[str, Any]:
        def _host() -> dict[str, np.ndarray]:
            l2_sh = np.ascontiguousarray(
                np.transpose(_list2_offset_table(self.dim) + 4, (0, 2, 1)), np.int32
            )
            return {
                "ht_keys": self.ht_keys, "ht_vals": self.ht_vals,
                "lut": _morton_dilation_lut(self.dim), "pow2": _pow2_table(),
                "pow2_diff": _pow2_diff_table(),
                "box_coords": np.ascontiguousarray(geom.box_coords, np.int32),
                "box_levels": geom.box_levels, "leaf_ids": geom.leaf_box_ids,
                "list2_offsets_shifted": l2_sh,
            }

        return _cached_device_bufs(self._dev_cache, queue, _host)

    def _lookup_keys_dev(
        self, query_keys_dev: Any, n_items_val: int, queue: Any, *,
        transform: str = "auto", leaf_only: bool = False,
        ht_keys_dev: Any | None = None, ht_vals_dev: Any | None = None,
    ) -> Any:
        if ht_keys_dev is None or ht_vals_dev is None:
            cached = None
            with contextlib.suppress(TypeError):
                cached = self._dev_cache.get(queue.context)
            ht_keys_dev, ht_vals_dev = (
                (cached["ht_keys"], cached["ht_vals"]) if cached is not None
                else (to_device(queue, self.ht_keys), to_device(queue, self.ht_vals))
            )
        h0_dev = to_device(queue, np.zeros(n_items_val, dtype=np.int64))
        select_1d_schedule(_morton_hash_slot_schedule, queue, transform).launch(
            queue, query_keys=query_keys_dev,
            out_h0=h0_dev, cap_val=int(self.capacity),
        )
        out_dev = to_device(queue, np.full(n_items_val, -1, dtype=np.int32))
        base = select_1d_schedule(_morton_hash_lookup_schedule, queue, transform)
        specialize_schedule(
            base, ("cap", self.capacity), ("leaf_only", bool(leaf_only))
        ).launch(
            queue, query_keys=query_keys_dev,
            query_h0=h0_dev.astype(np.int32, queue=queue),
            ht_keys=ht_keys_dev, ht_vals=ht_vals_dev,
            out_ids=out_dev, max_probe=self.max_probe_len,
        )
        return out_dev

    def lookup_keys(
        self, query_keys: np.ndarray, *, leaf_only: bool = False,
        queue: Any | None = None, transform: str = "auto",
    ) -> np.ndarray:
        """Look up packed int64 Morton keys and return int32 box IDs."""
        q = np.ascontiguousarray(query_keys, dtype=np.int64)
        if (n := int(q.shape[0])) == 0:
            return np.empty(0, dtype=np.int32)
        if queue is not None:
            out_d = self._lookup_keys_dev(
                to_device(queue, q), n, queue,
                transform=transform, leaf_only=leaf_only,
            )
            return to_host(queue, out_d).astype(np.int32, copy=False)
        out = np.full(n, -1, dtype=np.int32)
        if not np.any(valid := q >= 0):
            return out
        all_v = bool(np.all(valid))
        vq = q if all_v else q[valid]
        res = out if all_v else np.full(vq.shape[0], -1, dtype=np.int32)
        cap = int(self.capacity)
        is_pow2, mask = cap > 0 and (cap & (cap - 1)) == 0, np.int64(cap - 1)
        ht_k, ht_v, ak, ah0 = self.ht_keys, self.ht_vals, vq, _hash_key_np(vq, cap)
        active: np.ndarray | None = None
        for p in range(self.max_probe_len):
            slots = ah0 if p == 0 else (
                (ah0 + p) & mask if is_pow2 else (ah0 + p) % cap
            )
            sk = ht_k[slots]
            if np.any(hit := sk == ak):
                fv = ht_v[slots[hit]]
                hidx = np.flatnonzero(hit) if active is None else active[hit]
                if leaf_only:
                    if np.any(lf := (fv & 1) == 1):
                        res[hidx[lf]] = fv[lf] >> 1
                else:
                    res[hidx] = fv >> 1
            if not np.any(keep := (~hit) & (sk != -1)):
                break
            active = np.flatnonzero(keep) if active is None else active[keep]
            ak, ah0 = ak[keep], ah0[keep]
        if not all_v:
            out[valid] = res
        return out


def build_morton_hash_table(
    geom: NativeTreeGeometry, *, queue: Any | None = None,
    transform: str = "auto", load_factor: float = 0.5,
) -> MortonHashTable:
    """Build a compact open-addressing Morton hash table for *geom*."""
    n_boxes, coords = geom.n_boxes, geom.box_coords
    if queue is not None:
        out_dev = to_device(queue, np.empty(n_boxes, dtype=np.int64))
        select_1d_schedule(
            _morton_encode_schedules[geom.dim], queue, transform
        ).launch(
            queue, coords=to_device(queue, np.ascontiguousarray(coords, np.int64)),
            levels=to_device(queue, geom.box_levels),
            lut=to_device(queue, _morton_dilation_lut(geom.dim)), out_keys=out_dev,
        )
        box_keys = to_host(queue, out_dev).astype(np.int64, copy=False)
    else:
        box_keys = _encode_morton_np(coords, geom.box_levels, geom.dim)
    if n_boxes >= (1 << 30):
        raise OverflowError(
            f"n_boxes={n_boxes} exceeds int32 Morton hash capacity (2**30)"
        )
    min_cap = max(8, math.ceil(n_boxes / max(0.25, min(0.75, load_factor))))
    cap = 1 << (min_cap - 1).bit_length()
    ht_k, ht_v, max_probe, mask = [-1] * cap, [-1] * cap, 1, cap - 1
    for b, (h0, key, lf) in enumerate(
        zip(_hash_key_np(box_keys, cap).tolist(), box_keys.tolist(),
            geom.is_leaf_mask.tolist(), strict=True)
    ):
        slot, probe = h0, 1
        while ht_k[slot] != -1:
            slot, probe = (slot + 1) & mask, probe + 1
        ht_k[slot], ht_v[slot] = key, (b << 1) | lf
        max_probe = max(max_probe, probe)
    shifts = ((geom.n_levels - 1) - geom.box_levels.astype(np.int64)) * geom.dim
    dfs = ((box_keys >> np.int64(5)) << shifts) * _LEVEL_MULTIPLIER + geom.box_levels
    return MortonHashTable(
        geom.dim, cap, max_probe, np.asarray(ht_k, np.int64),
        np.asarray(ht_v, np.int32), box_keys,
        np.argsort(dfs, kind="stable").astype(np.int32),
    )


def _check_balance_and_max_jump(
    geom: NativeTreeGeometry, morton_table: MortonHashTable
) -> tuple[bool, int]:
    assert geom.leaf_box_ids is not None
    min_ll, max_ll = geom._leaf_level_bounds
    if geom.leaf_box_ids.size == 0 or min_ll == max_ll:
        return True, 0
    coords, levels, is_leaf = geom.box_coords, geom.box_levels, geom.is_leaf_mask
    cands = geom.leaf_box_ids[levels[geom.leaf_box_ids] < max_ll]
    two_c, sl = coords[cands] << 1, levels[cands] + 1
    lim = (np.int64(1) << sl.astype(np.int64))[:, None]
    max_jump, violations = 0, []
    for dlev, off in list1_case_specs_for_dim(geom.dim):
        if dlev != 1:
            continue
        cand = two_c + np.asarray(off, np.int64)[None, :]
        if not np.any(in_b := np.all((cand >= 0) & (cand < lim), axis=1)):
            continue
        idxs = np.flatnonzero(in_b)
        found = morton_table.lookup_keys(
            _encode_morton_np(cand[idxs], sl[idxs], geom.dim)
        )
        if not np.any(hits := found >= 0):
            continue
        hs, ht = found[hits], cands[idxs[hits]]
        if np.any(is_leaf[hs] == 1):
            max_jump = max(max_jump, 1)
        if np.any(nl := is_leaf[hs] == 0):
            violations.extend(zip(ht[nl].tolist(), hs[nl].tolist(), strict=True))
    if not violations:
        return True, max_jump
    packed_ch, ch_counts = geom.ensure_hierarchy()
    while violations:
        tb, sb = violations.pop()
        lt, ls = int(levels[tb]), int(levels[sb])
        if is_leaf[sb] == 1:
            max_jump = max(max_jump, ls - lt)
            continue
        sh = (ls + 1) - lt
        lo, hi = coords[tb] << sh, (coords[tb] + 1) << sh
        for k in range(int(ch_counts[sb])):
            cc = coords[child := int(packed_ch[sb, k])]
            if int(np.max(np.maximum(cc - hi, lo - (cc + 1)))) < 1:
                violations.append((tb, child))
    return False, max_jump


@dataclass(frozen=True)
class CaseInteractionPairs:
    """Dense contiguous ``(target_boxes, source_boxes)`` pairs for one case."""

    case_id: int
    dlev: int
    offset: tuple[int, ...]
    target_boxes: np.ndarray
    source_boxes: np.ndarray

    @property
    def n_pairs(self) -> int:
        """Return number of active interaction pairs in this case."""
        return int(self.target_boxes.shape[0])

    @property
    def nbytes(self) -> int:
        """Return memory footprint of this case's dense pair arrays in bytes."""
        return int(self.target_boxes.nbytes + self.source_boxes.nbytes)


def _empty_case_pairs(
    case_id: int, dlev: int, offset: tuple[int, ...]
) -> CaseInteractionPairs:
    return CaseInteractionPairs(case_id, dlev, offset, *_empty_pair_arrays())


def _segmented_offsets(counts: np.ndarray) -> np.ndarray:
    c64 = counts.astype(np.int64, copy=False)
    tot = int(c64.sum())
    if tot == 0:
        return np.empty(0, dtype=np.int64)
    return np.arange(tot, dtype=np.int64) - np.repeat(np.cumsum(c64) - c64, c64)


@dataclass(frozen=True)
class ExplicitCSRLists:
    """Case-grouped explicit CSR interaction lists built without ``boxtree``."""

    list1_targets: np.ndarray
    list1_starts: np.ndarray
    list1_lists: np.ndarray
    list1_case_pairs: tuple[CaseInteractionPairs, ...]
    list2_targets: np.ndarray
    list2_starts: np.ndarray
    list2_lists: np.ndarray
    list3_targets: np.ndarray
    list3_starts: np.ndarray
    list3_lists: np.ndarray
    list4_targets: np.ndarray
    list4_starts: np.ndarray
    list4_lists: np.ndarray

    @property
    def nbytes(self) -> int:
        """Return total byte footprint of all explicit CSR arrays."""
        return int(
            sum(
                getattr(self, f"list{k}_{s}").nbytes
                for k in (1, 2, 3, 4) for s in ("targets", "starts", "lists")
            )
        )


@dataclass(frozen=True)
class TraversalMemoryReport:
    """Memory and mode-selection report comparing Morton hash vs explicit CSR."""

    n_boxes: int
    n_leaves: int
    dim: int
    is_2to1_balanced: bool
    max_level_jump: int
    selected_mode: ResolvedTraversalMode
    selection_reason: str
    morton_hash_bytes: int
    per_case_compactor_peak_bytes: int
    explicit_list1_csr_bytes: int
    explicit_list2_csr_bytes: int
    explicit_total_csr_bytes: int
    vram_reduction_ratio: float
    leaf_level_span: int = 0
    spatial_occupancy: float = 1.0
    mode_cost_estimates: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class SubtreeHaloSpec:
    """Out-of-core surface halo specification for one Morton subtree chunk."""

    chunk_index: int
    start_box: int
    end_box: int
    owned_boxes: np.ndarray
    owned_leaves: np.ndarray
    list1_halo_boxes: np.ndarray
    list2_halo_boxes: np.ndarray
    list3_halo_boxes: np.ndarray
    list4_halo_boxes: np.ndarray
    all_halo_boxes: np.ndarray
    halo_ratio: float


def _pairs_to_csr(
    target_boxes: np.ndarray, t_ids: np.ndarray, s_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    targets = _i32(target_boxes)
    n_t = int(targets.shape[0])
    if t_ids.size == 0 or n_t == 0:
        return targets, np.zeros(n_t + 1, np.int32), np.empty(0, np.int32)
    row_of = np.full(max(int(targets.max()), int(t_ids.max())) + 1, -1, np.int32)
    row_of[targets] = np.arange(n_t, dtype=np.int32)
    v = (rows := row_of[t_ids]) >= 0
    packed = (rows[v].astype(np.int64) << np.int64(32)) | s_ids[v].astype(np.int64)
    packed.sort()
    counts = np.bincount((packed >> np.int64(32)).astype(np.int32), minlength=n_t)
    dt = np.int32 if int(counts.sum()) <= np.iinfo(np.int32).max else np.int64
    starts = np.zeros(n_t + 1, dtype=dt)
    np.cumsum(counts, out=starts[1:])
    return targets, starts, _i32(packed & np.int64(0xFFFFFFFF))


def _csr_to_pairs(
    targets: np.ndarray, starts: np.ndarray, lists: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if lists.size == 0:
        return _empty_pair_arrays()
    return (
        np.repeat(targets, np.diff(starts)).astype(np.int32, copy=False),
        _i32(lists),
    )


def _run_dual_tree_traversal(
    geom: NativeTreeGeometry, *, n_away: int = 1,
    queue: Any | None = None, transform: str = "auto",
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    packed_ch, ch_counts = geom.ensure_hierarchy()
    coords, levels = geom.box_coords, geom.box_levels
    pow2, pow2_diff = _pow2_table(), _pow2_diff_table()
    div_lut, mod_lut = _div_mod_luts(geom.dim)
    list_t: list[list[np.ndarray]] = [[], [], [], []]
    list_s: list[list[np.ndarray]] = [[], [], [], []]
    ft, fs = np.array([0], np.int32), np.array([0], np.int32)
    if queue is not None:
        c_d, lv_d = to_device(queue, coords), to_device(queue, levels)
        cc_d = to_device(queue, ch_counts)
        pch_d = to_device(queue, packed_ch.astype(np.int64, copy=False))
        p2d_d = to_device(queue, pow2_diff)
        dl_d, ml_d = to_device(queue, div_lut), to_device(queue, mod_lut)
        gap_s = select_1d_schedule(_dtt_gap_schedule, queue, transform)
        act_s = select_1d_schedule(_dtt_action_schedule, queue, transform)
        exp_s = select_1d_schedule(_dtt_expand_pairs_schedule, queue, transform)
    while (m := int(ft.size)) > 0:
        if queue is not None:
            ft_d, fs_d = to_device(queue, ft), to_device(queue, fs)
            g_d = to_device(queue, np.empty(m, np.int64))
            a_d = to_device(queue, np.empty(m, np.int32))
            cn_d = to_device(queue, np.empty(m, np.int64))
            gap_s.launch(
                queue, pair_t=ft_d, pair_s=fs_d, box_coords=c_d, box_levels=lv_d,
                pow2_diff=p2d_d, out_gap=g_d,
                checking_once=("box_coords", "box_levels", "pow2_diff"),
            )
            act_s.launch(
                queue, pair_t=ft_d, pair_s=fs_d, box_levels=lv_d,
                child_counts=cc_d, pair_gap=g_d, out_action=a_d,
                out_child_pairs=cn_d, n_away=int(n_away),
                checking_once=("box_levels", "child_counts"),
            )
            actions, cp = to_host(queue, a_d), to_host(queue, cn_d)
        else:
            lt, ls = levels[ft], levels[fs]
            ct, cs, c_t, c_s = ch_counts[ft], ch_counts[fs], coords[ft], coords[fs]
            actions, cp = np.zeros(m, np.int32), np.zeros(m, np.int32)
            if np.any(eq := lt == ls):
                idx = np.flatnonzero(eq)
                sep = (np.max(np.abs(c_t[idx] - c_s[idx]), axis=1) - 1) >= n_away
                actions[idx[sep]] = 2
                if (adj := idx[~sep]).size > 0:
                    cta, csa = ct[adj], cs[adj]
                    actions[adj[(cta == 0) & (csa == 0)]] = 1
                    for ma, ca, cnt in (
                        ((cta > 0) & (csa > 0), 7, cta * csa),
                        ((cta > 0) & (csa == 0), 5, cta),
                        ((cta == 0) & (csa > 0), 6, csa),
                    ):
                        actions[adj[ma]], cp[adj[ma]] = ca, cnt[ma]
            for cond, cc, fc, ld, fcnt, sa, da in (
                (lt < ls, c_t, c_s, ls - lt, cs, 3, 6),
                (lt > ls, c_s, c_t, lt - ls, ct, 4, 5),
            ):
                if np.any(cond):
                    idx = np.flatnonzero(cond)
                    sc = pow2[ld[idx]][:, None]
                    gap = np.maximum(
                        fc[idx] - (cc[idx] + 1) * sc, cc[idx] * sc - (fc[idx] + 1)
                    )
                    sep = np.max(gap, axis=1) >= n_away
                    actions[idx[sep]] = sa
                    if (adj := idx[~sep]).size > 0:
                        cnt_a = fcnt[adj]
                        lm = cnt_a == 0
                        actions[adj[lm]] = 1
                        actions[adj[~lm]], cp[adj[~lm]] = da, cnt_a[~lm]
        for code in range(1, 5):
            if np.any(mask := actions == code):
                list_t[code - 1].append(ft[mask])
                list_s[code - 1].append(fs[mask])
        if not np.any(desc := actions >= 5):
            break
        dt, ds, da = _i32(ft[desc]), _i32(fs[desc]), _i32(actions[desc])
        rl = np.ascontiguousarray(cp[desc], dtype=np.int64)
        offs_i64 = np.zeros(dt.shape[0] + 1, dtype=np.int64)
        np.cumsum(rl, out=offs_i64[1:])
        if (n_out := int(offs_i64[-1])) == 0:
            break
        if queue is not None:
            offs = (
                offs_i64.astype(np.int32, copy=False)
                if n_out <= np.iinfo(np.int32).max else offs_i64
            )
            out_t_d = to_device(queue, np.empty(n_out, np.int64))
            out_s_d = to_device(queue, np.empty(n_out, np.int64))
            off_d = to_device(queue, offs)
            exp_s.launch(
                queue, desc_t=to_device(queue, dt), desc_s=to_device(queue, ds),
                desc_action=to_device(queue, da), packed_children=pch_d,
                child_counts=cc_d, div_lut=dl_d, mod_lut=ml_d,
                row_lens_d=to_device(queue, rl),
                out_t=Rows(out_t_d, offsets=off_d),
                out_s=Rows(out_s_d, offsets=off_d),
                checking_once=("child_counts", "div_lut", "mod_lut"),
            )
            ft = _i32(to_host(queue, out_t_d))
            fs = _i32(to_host(queue, out_s_d))
        else:
            tp, sp = [], []
            for cd in (5, 6, 7):
                if not np.any(md := da == cd):
                    continue
                td, sd = dt[md], ds[md]
                if cd == 5 and (pos := _segmented_offsets(c := ch_counts[td])).size:
                    tp.append(packed_ch[np.repeat(td, c), pos])
                    sp.append(np.repeat(sd, c))
                elif cd == 6 and (
                    pos := _segmented_offsets(c := ch_counts[sd])
                ).size:
                    tp.append(np.repeat(td, c))
                    sp.append(packed_ch[np.repeat(sd, c), pos])
                elif cd == 7:
                    csd = ch_counts[sd]
                    cnt = ch_counts[td].astype(np.int64) * csd.astype(np.int64)
                    if (k7 := _segmented_offsets(cnt)).size:
                        cs_rep = np.repeat(csd, cnt)
                        tp.append(packed_ch[np.repeat(td, cnt), div_lut[cs_rep, k7]])
                        sp.append(packed_ch[np.repeat(sd, cnt), mod_lut[cs_rep, k7]])
            ft, fs = _concat_i32(tp), _concat_i32(sp)
    return tuple(_concat_pairs(list_t[k], list_s[k]) for k in range(4))


def _normalize_chunks(chunks: Iterable[Any], n_boxes: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for ch in chunks:
        if isinstance(ch, slice):
            s, e, _ = ch.indices(n_boxes)
        elif hasattr(ch, "start") and hasattr(ch, "stop"):
            s, e = int(ch.start), int(ch.stop)
        elif hasattr(ch, "begin") and hasattr(ch, "end"):
            s, e = int(ch.begin), int(ch.end)
        elif hasattr(ch, "start") and hasattr(ch, "end"):
            s, e = int(ch.start), int(ch.end)
        else:
            s, e = int(ch[0]), int(ch[1])
        if s < 0 or e > n_boxes or s > e:
            raise ValueError(f"bad chunk ({s}, {e}) for n_boxes={n_boxes}")
        out.append((s, e))
    return out


def _csr_slice_sources(
    starts: np.ndarray, lists: np.ndarray, rows: np.ndarray
) -> np.ndarray:
    if rows.size == 0 or lists.size == 0:
        return np.empty(0, dtype=np.int32)
    r_st, r_cnt = starts[rows], starts[rows + 1] - starts[rows]
    if not np.any(nz := r_cnt > 0):
        return np.empty(0, dtype=np.int32)
    r_st, r_cnt = r_st[nz], r_cnt[nz]
    return lists[np.repeat(r_st, r_cnt) + _segmented_offsets(r_cnt)]


def _extract_disjoint_halos_from_pairs(
    t_ids: np.ndarray, s_ids: np.ndarray,
    chunk_of_box: np.ndarray, n_chunks: int, n_boxes: int,
) -> list[np.ndarray]:
    empty = np.empty(0, dtype=np.int32)
    if t_ids.size == 0 or n_chunks == 0:
        return [empty] * n_chunks
    tc, sc = chunk_of_box[t_ids], chunk_of_box[s_ids]
    if not np.any(ext := (tc >= 0) & (tc != sc)):
        return [empty] * n_chunks
    nb64 = np.int64(n_boxes)
    uk = np.unique(tc[ext].astype(np.int64) * nb64 + s_ids[ext].astype(np.int64))
    u_src, offs = _i32(uk % nb64), np.zeros(n_chunks + 1, dtype=np.intp)
    np.cumsum(
        np.bincount((uk // nb64).astype(np.intp, copy=False), minlength=n_chunks),
        out=offs[1:],
    )
    return [
        np.ascontiguousarray(u_src[int(offs[c]) : int(offs[c + 1])])
        if offs[c + 1] > offs[c] else empty
        for c in range(n_chunks)
    ]


def _validate_halo_options(
    ordering: Literal["morton", "raw"], scopes: Iterable[str] | None
) -> frozenset[str]:
    if ordering not in ("morton", "raw"):
        raise ValueError(f"unsupported ordering={ordering!r}; expected morton/raw")
    if scopes is None:
        return frozenset(_ALL_HALO_SCOPE_NAMES)
    active = frozenset(scopes)
    if unknown := active - frozenset(_ALL_HALO_SCOPE_NAMES):
        raise ValueError(f"unsupported halo scopes {sorted(unknown)}")
    return active


def _extract_subtree_halos_for_plan(
    geom: NativeTreeGeometry, chunks: Iterable[Any], active_plan: Any, *,
    ordering: Literal["morton", "raw"] = "morton", queue: Any | None = None,
    active_scopes: frozenset[str],
    precomputed_pairs: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> list[SubtreeHaloSpec]:
    box_order = (
        active_plan.morton_table.morton_order if ordering == "morton"
        else np.arange(geom.n_boxes, dtype=np.int32)
    )
    norm_chunks = _normalize_chunks(chunks, geom.n_boxes)
    n_chunks, is_leaf = len(norm_chunks), geom.is_leaf_mask
    is_bal, csr, e32 = (
        active_plan.memory_report.is_2to1_balanced, active_plan.explicit_csr,
        np.empty(0, dtype=np.int32),
    )
    owned_list = [
        np.sort(box_order[s:e]).astype(np.int32, copy=False)
        for s, e in norm_chunks
    ]
    chunk_of, disjoint = np.full(geom.n_boxes, -1, dtype=np.int32), True
    for cid, owned in enumerate(owned_list):
        if owned.size:
            if np.any(chunk_of[owned] != -1):
                disjoint = False
                break
            chunk_of[owned] = cid
    pre_halos = {
        sc: _extract_disjoint_halos_from_pairs(
            precomputed_pairs[sc][0], precomputed_pairs[sc][1],
            chunk_of, n_chunks, geom.n_boxes,
        )
        for sc in _ALL_HALO_SCOPE_NAMES
        if (
            disjoint and precomputed_pairs and sc in active_scopes
            and sc in precomputed_pairs
        )
    }
    need = active_scopes - frozenset(pre_halos)
    leaf_row: np.ndarray | None = None
    if csr is not None and (need & {"list1", "list3"}):
        leaf_row = np.full(geom.n_boxes, -1, dtype=np.int32)
        leaf_row[csr.list1_targets] = np.arange(
            csr.list1_targets.shape[0], dtype=np.int32
        )
    dtt = (
        None
        if (csr is not None or is_bal or not (need & {"list1", "list3", "list4"}))
        else active_plan._get_dtt_lists(queue=queue)
    )
    specs, n_cases = [], len(list1_case_specs_for_dim(geom.dim))
    for ci, ((s_b, e_b), owned) in enumerate(
        zip(norm_chunks, owned_list, strict=True)
    ):
        owned_leaves = owned[is_leaf[owned] == 1]
        if not need:
            halos = tuple(
                pre_halos[s][ci] if s in pre_halos else e32
                for s in _ALL_HALO_SCOPE_NAMES
            )
        else:
            omask = np.zeros(geom.n_boxes, dtype=bool)
            omask[owned] = True
            raw_s = dict.fromkeys(_ALL_HALO_SCOPE_NAMES, e32)
            if csr is not None:
                lrows = (
                    (lr := leaf_row[owned_leaves])[lr >= 0]
                    if leaf_row is not None else e32
                )
                for k, rs in ((1, lrows), (2, owned), (3, lrows), (4, owned)):
                    if (sn := f"list{k}") in need:
                        raw_s[sn] = _csr_slice_sources(
                            getattr(csr, f"{sn}_starts"),
                            getattr(csr, f"{sn}_lists"), rs,
                        )
            else:
                if "list2" in need:
                    raw_s["list2"] = active_plan._query_list2_morton_for_boxes(
                        owned, queue=queue
                    )[1]
                if is_bal:
                    if "list1" in need:
                        parts = [
                            cp.source_boxes for k in range(n_cases)
                            if (cp := active_plan._probe_list1_case_morton(
                                k, owned_leaves, queue=queue
                            )).n_pairs
                        ]
                        raw_s["list1"] = np.concatenate(parts) if parts else e32
                    if "list3" in need:
                        raw_s["list3"] = active_plan._query_list34_morton(
                            owned_leaves, is_list3=True
                        )[1]
                    if "list4" in need:
                        raw_s["list4"] = active_plan._query_list34_morton(
                            owned, is_list3=False
                        )[1]
                elif dtt is not None:
                    for sn, i_d in (("list1", 0), ("list3", 2), ("list4", 3)):
                        if sn in need:
                            raw_s[sn] = dtt[i_d][1][omask[dtt[i_d][0]]]
            halos = tuple(
                e32 if s not in active_scopes else (
                    pre_halos[s][ci] if s in pre_halos
                    else _unique_ext_halo(raw_s[s], omask)
                )
                for s in _ALL_HALO_SCOPE_NAMES
            )
        ne = [h for h in halos if h.size]
        all_h = (
            ne[0] if len(ne) == 1 else (
                np.unique(np.concatenate(ne)).astype(np.int32, copy=False)
                if ne else e32
            )
        )
        specs.append(SubtreeHaloSpec(
            ci, s_b, e_b, owned, owned_leaves, halos[0], halos[1], halos[2],
            halos[3], all_h, float(all_h.size) / float(max(1, owned.size)),
        ))
    return specs
