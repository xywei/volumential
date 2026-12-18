# SPDX-License-Identifier: MIT
"""Interactive box-tree construction for adaptive volume FMM meshes.

Provides :class:`BoxTree` (mutable 2:1-balanced box tree),
:class:`QuadratureOnBoxTree` (tensor-product leaf quadrature), and
:func:`build_particle_tree_from_box_tree` (conversion to :class:`boxtree.Tree`).
"""

from __future__ import annotations

import logging
import os
import warnings
from collections import deque
from collections.abc import Callable
from itertools import product
from typing import NamedTuple

import numpy as np

import pyopencl as cl
import pyopencl.array
from pytools.obj_array import new_1d as obj_array_1d

from boxtree import (
    Tree,
    box_flags_enum,
    make_tree_of_boxes_root,
    refine_and_coarsen_tree_of_boxes,
)

from volumential.mesh._tree_kernels import build_particle_tree_arrays_device

logger = logging.getLogger(__name__)


def _leaf_boxes_numpy(tob) -> np.ndarray:
    return np.where(np.all(tob.box_child_ids == 0, axis=0))[0]


def _child_slot_bits(dim: int) -> np.ndarray:
    """Return the ``(2**dim, dim)`` array of per-child grid-index offsets."""
    nchildren = 2**dim
    slots = np.arange(nchildren, dtype=np.int64)[:, None]
    shifts = np.arange(dim - 1, -1, -1, dtype=np.int64)[None, :]
    return (slots >> shifts) & 1


def _in_bounds_grid_index(level: int, grid_index) -> bool:
    upper = 1 << int(level)
    return all(0 <= int(v) < upper for v in grid_index)


def _covering_leaf_key(leaf_keys, query_level: int, query_index):
    query_level = int(query_level)
    query_index = tuple(int(v) for v in query_index)
    for level in range(query_level, -1, -1):
        shift = query_level - level
        key = (level, tuple(v >> shift for v in query_index))
        if key in leaf_keys:
            return key
    return None


class _GeometryGrid(NamedTuple):
    """Integer grid description of a tree-of-boxes, derived from its geometry."""

    centers: np.ndarray
    levels: np.ndarray
    root_extent: float
    root_min: np.ndarray
    grid_indices: np.ndarray


def _geometry_grid_indices(tob) -> _GeometryGrid:
    centers = np.asarray(tob.box_centers)
    levels = np.asarray(tob.box_levels, dtype=np.int32)
    root_candidates = np.where(levels == 0)[0]
    if len(root_candidates) != 1:
        raise ValueError("expected exactly one root box at level 0")

    root_center = centers[:, int(root_candidates[0])]
    root_extent = float(tob.root_extent)
    root_min = root_center - 0.5 * root_extent

    box_sizes = root_extent * np.exp2(-levels.astype(np.float64))
    grid_indices = np.rint(
        (centers.T - root_min[None, :]) / box_sizes[:, None] - 0.5
    ).astype(np.int64)
    return _GeometryGrid(centers, levels, root_extent, root_min, grid_indices)


def _box_keys_from_geometry(tob) -> list[tuple[int, tuple[int, ...]]]:
    geo = _geometry_grid_indices(tob)
    return [
        (int(geo.levels[i]), tuple(int(v) for v in geo.grid_indices[i]))
        for i in range(tob.nboxes)
    ]


def _leaf_keys_from_tob(tob) -> set[tuple[int, tuple[int, ...]]]:
    geo = _geometry_grid_indices(tob)
    return {
        (int(geo.levels[i]), tuple(int(v) for v in geo.grid_indices[i]))
        for i in _leaf_boxes_numpy(tob)
    }


def _compute_box_flags(box_child_ids):
    box_flags = np.full(
        box_child_ids.shape[1],
        box_flags_enum.IS_SOURCE_BOX | box_flags_enum.IS_TARGET_BOX,
        dtype=box_flags_enum.dtype,
    )
    has_children = np.any(box_child_ids != 0, axis=0)
    box_flags[has_children] |= (
        box_flags_enum.HAS_SOURCE_CHILD_BOXES | box_flags_enum.HAS_TARGET_CHILD_BOXES
    )
    box_flags[~has_children] |= box_flags_enum.IS_LEAF_BOX
    return box_flags


def _make_tree_of_boxes(
    template_tob,
    *,
    box_centers,
    box_parent_ids,
    box_child_ids,
    box_levels,
    level_start_box_nrs,
):
    """Build a :class:`boxtree.tree.TreeOfBoxes` inheriting metadata from *template_tob*."""
    from boxtree.tree import TreeOfBoxes

    return TreeOfBoxes(
        box_centers=box_centers,
        root_extent=template_tob.root_extent,
        box_parent_ids=box_parent_ids,
        box_child_ids=box_child_ids,
        box_levels=box_levels,
        box_flags=np.asarray(
            _compute_box_flags(box_child_ids), dtype=box_flags_enum.dtype
        ),
        level_start_box_nrs=level_start_box_nrs,
        box_id_dtype=template_tob.box_id_dtype,
        box_level_dtype=template_tob.box_level_dtype,
        coord_dtype=template_tob.coord_dtype,
        sources_have_extent=template_tob.sources_have_extent,
        targets_have_extent=template_tob.targets_have_extent,
        extent_norm=template_tob.extent_norm,
        stick_out_factor=template_tob.stick_out_factor,
        _is_pruned=template_tob._is_pruned,
    )


def _build_tob_from_keys(template_tob, ordered_keys, root_extent: float, root_min: np.ndarray):
    """Build a canonical level-ordered ``TreeOfBoxes`` from sorted ``(level, grid_idx)`` keys."""
    dim = int(template_tob.dimensions)
    child_slot_bits = _child_slot_bits(dim)
    nchildren = int(child_slot_bits.shape[0])
    nboxes = len(ordered_keys)

    key_to_id = {key: ibox for ibox, key in enumerate(ordered_keys)}
    if len(key_to_id) != nboxes:
        raise ValueError("duplicate level/grid-index keys in tree-of-boxes")

    box_levels = np.asarray(
        [level for level, _ in ordered_keys], dtype=template_tob.box_level_dtype
    )
    box_grid_indices = np.asarray([idx for _, idx in ordered_keys], dtype=np.int64)
    box_sizes = root_extent * np.exp2(-box_levels.astype(np.float64))
    box_centers = (
        root_min.reshape(dim, 1)
        + (box_grid_indices.T.astype(np.float64) + 0.5) * box_sizes
    )

    box_parent_ids = np.full(nboxes, -1, dtype=template_tob.box_id_dtype)
    box_child_ids = np.zeros((nchildren, nboxes), dtype=template_tob.box_id_dtype)

    for ibox, (level, idx) in enumerate(ordered_keys):
        idx_arr = np.asarray(idx, dtype=np.int64)
        if level > 0:
            parent_id = key_to_id.get((level - 1, tuple((idx_arr // 2).tolist())))
            if parent_id is None:
                raise ValueError("missing parent while rebuilding tree-of-boxes")
            box_parent_ids[ibox] = parent_id
        for child_slot, bits in enumerate(child_slot_bits):
            child_id = key_to_id.get((level + 1, tuple((2 * idx_arr + bits).tolist())))
            if child_id is not None:
                box_child_ids[child_slot, ibox] = child_id

    max_level = int(np.max(box_levels)) if box_levels.size else 0
    level_counts = np.bincount(box_levels.astype(np.int64), minlength=max_level + 1)
    level_start_box_nrs = np.zeros(max_level + 2, dtype=template_tob.box_id_dtype)
    level_start_box_nrs[1:] = np.cumsum(level_counts).astype(template_tob.box_id_dtype)

    return _make_tree_of_boxes(
        template_tob,
        box_centers=np.asarray(box_centers, dtype=template_tob.coord_dtype),
        box_parent_ids=box_parent_ids,
        box_child_ids=box_child_ids,
        box_levels=box_levels,
        level_start_box_nrs=level_start_box_nrs,
    )


def _tree_of_boxes_from_leaf_keys(template_tob, leaf_keys):
    dim = int(template_tob.dimensions)
    geo = _geometry_grid_indices(template_tob)
    all_keys = {(0, (0,) * dim)}
    for raw_level, raw_idx in leaf_keys:
        level = int(raw_level)
        idx = tuple(int(v) for v in raw_idx)
        while True:
            all_keys.add((level, idx))
            if level == 0:
                break
            idx = tuple(v // 2 for v in idx)
            level -= 1

    ordered_keys = sorted(all_keys, key=lambda key: (key[0],) + key[1])
    return _build_tob_from_keys(template_tob, ordered_keys, geo.root_extent, geo.root_min)


def _get_level_restriction_max_nboxes() -> int | None:
    """Parse optional ``VOLUMENTIAL_LEVEL_RESTRICTION_MAX_NBOXES`` limit."""
    raw_max_nboxes = os.environ.get(
        "VOLUMENTIAL_LEVEL_RESTRICTION_MAX_NBOXES", ""
    ).strip()
    if not raw_max_nboxes:
        return None
    try:
        parsed_max_nboxes = int(raw_max_nboxes)
    except ValueError:
        logger.warning(
            "Invalid integer for VOLUMENTIAL_LEVEL_RESTRICTION_MAX_NBOXES=%r; ignoring.",
            raw_max_nboxes,
        )
        return None
    return parsed_max_nboxes if parsed_max_nboxes > 0 else None


def _enforce_level_restriction(tob, *, _already_rebuilt: bool = False):
    """Refine leaves until adjacent leaves differ by at most one level (2:1)."""
    if not _already_rebuilt:
        tob = _rebuild_tob_from_geometry(tob)

    max_nboxes = _get_level_restriction_max_nboxes()
    if max_nboxes is not None and tob.nboxes > max_nboxes:
        raise RuntimeError(
            f"level-restriction nboxes limit exceeded (nboxes={tob.nboxes}, max_nboxes={max_nboxes})"
        )

    leaf_keys = _leaf_keys_from_tob(tob)
    if not leaf_keys:
        return tob

    original_leaf_keys = set(leaf_keys)
    dim = int(tob.dimensions)
    nchildren = 2**dim
    child_slot_bits = _child_slot_bits(dim)
    neighbor_offsets = tuple(product((-1, 0, 1), repeat=dim))

    split_count = 0
    worklist: deque[tuple[int, tuple[int, ...]]] = deque()
    required_level_by_cell: dict[tuple[int, tuple[int, ...]], int] = {}

    def add_requirement(cell_level: int, cell_index, min_level: int) -> None:
        if min_level <= 0 or not _in_bounds_grid_index(cell_level, cell_index):
            return
        key = (int(cell_level), tuple(int(v) for v in cell_index))
        old = required_level_by_cell.get(key)
        if old is None or min_level > old:
            required_level_by_cell[key] = int(min_level)
            worklist.append(key)

    for leaf_level, leaf_index in leaf_keys:
        if leaf_level > 1:
            for offset in neighbor_offsets:
                add_requirement(
                    leaf_level,
                    tuple(leaf_index[ax] + offset[ax] for ax in range(dim)),
                    leaf_level - 1,
                )

    while worklist:
        cell_level, cell_index = worklist.popleft()
        required_level = required_level_by_cell[(cell_level, cell_index)]
        covering_leaf = _covering_leaf_key(leaf_keys, cell_level, cell_index)
        if covering_leaf is None:
            continue

        leaf_level, leaf_index = covering_leaf
        if leaf_level >= required_level:
            continue

        child_level = leaf_level + 1
        leaf_keys.remove(covering_leaf)
        leaf_index_arr = np.asarray(leaf_index, dtype=np.int64)
        new_children = []
        for child_bits in child_slot_bits:
            child_key = (child_level, tuple((2 * leaf_index_arr + child_bits).tolist()))
            leaf_keys.add(child_key)
            new_children.append(child_key)

        split_count += 1
        if max_nboxes is not None and tob.nboxes + split_count * nchildren > max_nboxes:
            raise RuntimeError(
                f"level-restriction nboxes limit exceeded (max_nboxes={max_nboxes})"
            )

        worklist.append((cell_level, cell_index))
        if child_level > 1:
            for new_level, new_index in new_children:
                for offset in neighbor_offsets:
                    add_requirement(
                        new_level,
                        tuple(new_index[ax] + offset[ax] for ax in range(dim)),
                        new_level - 1,
                    )

    if leaf_keys == original_leaf_keys:
        return tob

    balanced_tob = _tree_of_boxes_from_leaf_keys(tob, leaf_keys)
    if max_nboxes is not None and balanced_tob.nboxes > max_nboxes:
        raise RuntimeError(
            f"level-restriction nboxes limit exceeded (nboxes={balanced_tob.nboxes}, max_nboxes={max_nboxes})"
        )
    return balanced_tob


def _resize_bool_flags(flags, new_size: int) -> np.ndarray:
    flags = np.asarray(flags, dtype=bool).ravel()
    if flags.size == new_size:
        return flags
    if flags.size > new_size:
        raise ValueError(
            "flag arrays longer than the current number of boxes must be remapped"
        )
    resized = np.zeros(new_size, dtype=bool)
    if flags.size:
        resized[: flags.size] = flags
    return resized


def _find_root_id(tob) -> int:
    parent_ids = np.asarray(tob.box_parent_ids, dtype=np.int64)
    levels = np.asarray(tob.box_levels, dtype=np.int64)
    roots = np.where(parent_ids < 0)[0]
    if len(roots) != 1:
        level_roots = np.where(levels == 0)[0]
        if len(level_roots) == 1:
            roots = level_roots
    if len(roots) != 1:
        raise ValueError("expected exactly one root box (parent id < 0 or level == 0)")
    return int(roots[0])


def _box_paths_from_topology(tob, *, require_connected: bool = True):
    child_ids = np.asarray(tob.box_child_ids, dtype=np.int64)
    nboxes = int(tob.nboxes)
    root_id = _find_root_id(tob)

    box_paths: list[tuple[int, ...] | None] = [None] * nboxes
    box_paths[root_id] = ()
    stack = [root_id]
    while stack:
        parent_id = stack.pop()
        parent_path = box_paths[parent_id]
        assert parent_path is not None
        for child_slot, raw_child_id in enumerate(child_ids[:, parent_id]):
            child_id = int(raw_child_id)
            if child_id == 0:
                continue
            if child_id < 0 or child_id >= nboxes:
                raise ValueError("tree-of-boxes contains invalid child id")
            child_path = (*parent_path, child_slot)
            prev_path = box_paths[child_id]
            if prev_path is None:
                box_paths[child_id] = child_path
                stack.append(child_id)
            elif prev_path != child_path:
                raise ValueError("child box has multiple parent paths")

    if require_connected and any(path is None for path in box_paths):
        raise ValueError("tree-of-boxes contains unreachable boxes")
    return box_paths


def _remap_bool_flags_by_box_key(
    flags, old_tob, new_tob, *, prefer_descendant_leaf: bool = False
) -> np.ndarray:
    flags = _resize_bool_flags(flags, old_tob.nboxes)
    remapped = np.zeros(new_tob.nboxes, dtype=bool)
    if not np.any(flags):
        return remapped

    old_paths = _box_paths_from_topology(old_tob)
    path_to_new = {p: i for i, p in enumerate(_box_paths_from_topology(new_tob))}
    new_is_leaf = np.all(new_tob.box_child_ids == 0, axis=0) if prefer_descendant_leaf else None
    new_child_ids = np.asarray(new_tob.box_child_ids, dtype=np.int64) if prefer_descendant_leaf else None

    for old_id in np.flatnonzero(flags):
        new_id = path_to_new.get(old_paths[int(old_id)])
        if new_id is None:
            continue
        if prefer_descendant_leaf and new_is_leaf is not None and not bool(new_is_leaf[new_id]):
            stack = [int(new_id)]
            found = False
            while stack:
                cur = stack.pop()
                if bool(new_is_leaf[cur]):
                    remapped[cur] = True
                    found = True
                else:
                    assert new_child_ids is not None
                    stack.extend(reversed([int(c) for c in new_child_ids[:, cur] if int(c) != 0]))
            if found:
                continue
        else:
            remapped[new_id] = True
    return remapped


def _coarsen_parent_paths_from_leaf_flags(tob, coarsen_flags):
    coarsen_flags = _resize_bool_flags(coarsen_flags, tob.nboxes)
    if not np.any(coarsen_flags):
        return set(), 0
    if np.any(coarsen_flags[~np.all(tob.box_child_ids == 0, axis=0)]):
        raise ValueError("attempting to coarsen non-leaf")

    parent_ids = np.asarray(tob.box_parent_ids, dtype=np.int64)
    box_paths = _box_paths_from_topology(tob)
    parent_paths = set()
    ignored = 0
    for leaf_id in np.flatnonzero(coarsen_flags):
        pid = int(parent_ids[int(leaf_id)])
        if pid < 0:
            ignored += 1
        elif box_paths[pid] is not None:
            parent_paths.add(box_paths[pid])
    return parent_paths, ignored


def _coarsen_flags_from_parent_paths(tob, parent_paths):
    coarsen_flags = np.zeros(tob.nboxes, dtype=bool)
    if not parent_paths:
        return coarsen_flags, 0
    path_to_box = {p: i for i, p in enumerate(_box_paths_from_topology(tob))}
    child_ids = np.asarray(tob.box_child_ids, dtype=np.int64)
    is_leaf = np.all(child_ids == 0, axis=0)
    ignored = 0
    for parent_path in parent_paths:
        pid = path_to_box.get(parent_path)
        if pid is None:
            ignored += 1
            continue
        children = child_ids[:, pid]
        if np.any(children == 0) or not np.all(is_leaf[children]):
            ignored += 1
            continue
        coarsen_flags[int(children[0])] = True
    return coarsen_flags, ignored


def _coarsen_tree_of_boxes_compat(tob, coarsen_flags, *, error_on_ignored_flags: bool = True):
    coarsen_flags = np.asarray(coarsen_flags, dtype=bool)
    if coarsen_flags.size != tob.nboxes:
        raise ValueError("coarsen_flags must match the number of boxes")
    box_is_leaf = np.all(tob.box_child_ids == 0, axis=0)
    if np.any(coarsen_flags[~box_is_leaf]):
        raise ValueError("attempting to coarsen non-leaf")

    (coarsen_sources,) = np.where(coarsen_flags)
    if coarsen_sources.size == 0:
        return tob

    source_parents = np.asarray(tob.box_parent_ids, dtype=np.int64)[coarsen_sources]
    valid = source_parents >= 0
    executable = np.zeros(coarsen_sources.size, dtype=bool)
    if np.any(valid):
        peers = np.asarray(tob.box_child_ids, dtype=np.int64)[:, source_parents[valid]]
        nonzero = peers != 0
        leaf_flags = np.ones(peers.shape, dtype=bool)
        leaf_flags[nonzero] = box_is_leaf[peers[nonzero]]
        executable[valid] = np.all(nonzero, axis=0) & np.all(leaf_flags, axis=0)

    ignored_count = int(np.count_nonzero(~executable))
    if ignored_count:
        msg = (
            f"{ignored_count} out of {int(np.sum(coarsen_flags))} coarsening "
            "flags ignored to prevent removing non-leaf boxes"
        )
        if error_on_ignored_flags:
            raise RuntimeError(msg)
        warnings.warn(msg, stacklevel=3)

    executable_parents = np.unique(source_parents[executable])
    if executable_parents.size == 0:
        return tob

    box_parent_ids = np.asarray(tob.box_parent_ids).copy()
    box_child_ids = np.asarray(tob.box_child_ids).copy()
    for pid in executable_parents:
        peers = box_child_ids[:, pid]
        box_parent_ids[peers[peers != 0]] = -1
        box_child_ids[:, pid] = 0

    return _prune_unreachable_boxes(
        _make_tree_of_boxes(
            tob,
            box_centers=tob.box_centers,
            box_parent_ids=box_parent_ids,
            box_child_ids=box_child_ids,
            box_levels=tob.box_levels,
            level_start_box_nrs=None,
        )
    )


def _build_uniform_tree_of_boxes(
    root_vertex: np.ndarray,
    root_extent,
    nlevels: int,
    *,
    coord_dtype,
):
    """Build a canonical level-ordered uniform ``TreeOfBoxes`` in O(N) vectorized NumPy."""
    root_vertex = np.asarray(root_vertex, dtype=coord_dtype)
    dim = int(root_vertex.size)
    nlevels = max(1, int(nlevels))
    nchildren = 1 << dim
    template = make_tree_of_boxes_root(
        (root_vertex, root_vertex + coord_dtype(root_extent))
    )

    level_counts = np.array([1 << (dim * lv) for lv in range(nlevels)], dtype=np.int64)
    level_starts = np.zeros(nlevels + 1, dtype=np.int64)
    level_starts[1:] = np.cumsum(level_counts)
    nboxes = int(level_starts[-1])

    max_nboxes = _get_level_restriction_max_nboxes()
    if max_nboxes is not None and nboxes > max_nboxes:
        raise RuntimeError(
            f"level-restriction nboxes limit exceeded (nboxes={nboxes}, max_nboxes={max_nboxes})"
        )

    box_levels = np.repeat(
        np.arange(nlevels, dtype=template.box_level_dtype), level_counts
    )
    box_centers = np.empty((dim, nboxes), dtype=template.coord_dtype)
    box_parent_ids = np.full(nboxes, -1, dtype=template.box_id_dtype)
    box_child_ids = np.zeros((nchildren, nboxes), dtype=template.box_id_dtype)

    slot_bits = _child_slot_bits(dim)
    root_ext_f = float(template.root_extent)
    root_min = (
        np.asarray(template.box_centers[:, 0], dtype=np.float64) - 0.5 * root_ext_f
    )

    for lv in range(nlevels):
        s0, s1 = int(level_starts[lv]), int(level_starts[lv + 1])
        n_lv = s1 - s0
        side = 1 << lv
        b_size = root_ext_f * (0.5**lv)
        flat = np.arange(n_lv, dtype=np.int64)
        coords = np.empty((dim, n_lv), dtype=np.int64)
        rem = flat
        for ax in range(dim - 1, -1, -1):
            coords[ax] = rem & (side - 1)
            rem = rem >> lv
        box_centers[:, s0:s1] = (root_min[:, None] + (coords + 0.5) * b_size).astype(
            template.coord_dtype
        )

        if lv > 0:
            p_side = 1 << (lv - 1)
            p_start = int(level_starts[lv - 1])
            p_flat = np.zeros(n_lv, dtype=np.int64)
            for ax in range(dim):
                p_flat = p_flat * p_side + (coords[ax] >> 1)
            box_parent_ids[s0:s1] = (p_start + p_flat).astype(template.box_id_dtype)

        if lv + 1 < nlevels:
            c_side = 1 << (lv + 1)
            c_start = int(level_starts[lv + 1])
            base_c = np.zeros(n_lv, dtype=np.int64)
            for ax in range(dim):
                base_c = base_c * c_side + (coords[ax] << 1)
            slot_offsets = np.zeros(nchildren, dtype=np.int64)
            for ax in range(dim):
                slot_offsets = slot_offsets * c_side + slot_bits[:, ax]
            box_child_ids[:, s0:s1] = (
                c_start + base_c[None, :] + slot_offsets[:, None]
            ).astype(template.box_id_dtype)

    return _make_tree_of_boxes(
        template,
        box_centers=box_centers,
        box_parent_ids=box_parent_ids,
        box_child_ids=box_child_ids,
        box_levels=box_levels,
        level_start_box_nrs=level_starts.astype(template.box_id_dtype),
    )


class BoxTree:
    """Mutable 2:1-balanced box tree backed by ``boxtree.tree_of_boxes``."""

    def __init__(self) -> None:
        self.queue: cl.CommandQueue | None = None
        self.root_vertex = None
        self.root_extent = None
        self.box_id_dtype = np.int32
        self.box_level_dtype = np.int32
        self.coord_dtype = np.float64
        self._tree = None

    def generate_uniform_boxtree(
        self,
        queue,
        root_vertex=np.zeros(2),  # noqa: B008
        root_extent=1,
        nlevels: int = 1,
        box_id_dtype=np.int32,
        box_level_dtype=np.int32,
        coord_dtype=np.float64,
    ) -> None:
        """Build a uniformly refined box tree of *nlevels* levels."""
        self.queue = queue
        self.root_vertex = np.asarray(root_vertex, dtype=coord_dtype)
        self.root_extent = coord_dtype(root_extent)
        self.box_id_dtype = box_id_dtype
        self.box_level_dtype = box_level_dtype
        self.coord_dtype = coord_dtype

        self._tree = _build_uniform_tree_of_boxes(
            self.root_vertex,
            self.root_extent,
            nlevels,
            coord_dtype=coord_dtype,
        )
        self._upload_device_views()

    def refine_and_coarsen(
        self, refine_flags, coarsen_flags, error_on_ignored_flags: bool = False
    ) -> None:
        """Refine and coarsen the tree in place, then restore 2:1 level restriction."""
        if isinstance(refine_flags, cl.array.Array):
            refine_flags = refine_flags.get()
        if isinstance(coarsen_flags, cl.array.Array):
            coarsen_flags = coarsen_flags.get()

        tree = self._require_tree()
        refine_flags = _resize_bool_flags(refine_flags, tree.nboxes)
        coarsen_flags = _resize_bool_flags(coarsen_flags, tree.nboxes)
        if np.any(refine_flags & coarsen_flags):
            raise ValueError("some boxes are simultaneously marked to refine and coarsen")

        if np.any(refine_flags):
            tree_before = tree
            coarsen_parent_paths = None
            ignored_parentless = 0
            if not error_on_ignored_flags:
                coarsen_parent_paths, ignored_parentless = _coarsen_parent_paths_from_leaf_flags(
                    tree_before, coarsen_flags
                )

            tree = refine_and_coarsen_tree_of_boxes(
                tree,
                refine_flags=refine_flags,
                coarsen_flags=None,
                error_on_ignored_flags=error_on_ignored_flags,
            )

            if coarsen_parent_paths is not None:
                if ignored_parentless:
                    warnings.warn(
                        f"{ignored_parentless} coarsening flags ignored before refinement "
                        "because they have no parent box",
                        stacklevel=3,
                    )
                coarsen_flags, ignored_paths = _coarsen_flags_from_parent_paths(
                    tree, coarsen_parent_paths
                )
                if ignored_paths:
                    warnings.warn(
                        f"{ignored_paths} coarsening parent intents ignored after refinement "
                        "because sibling leaf groups no longer exist",
                        stacklevel=3,
                    )
            else:
                coarsen_flags = _remap_bool_flags_by_box_key(
                    coarsen_flags, tree_before, tree, prefer_descendant_leaf=False
                )
                leaf_mask = np.all(tree.box_child_ids == 0, axis=0)
                remapped_nonleaf = coarsen_flags & ~leaf_mask
                if np.any(remapped_nonleaf):
                    msg = (
                        f"{int(np.count_nonzero(remapped_nonleaf))} coarsening flags ignored "
                        "after refinement because they now target non-leaf boxes"
                    )
                    coarsen_flags[remapped_nonleaf] = False
                    if error_on_ignored_flags:
                        raise RuntimeError(msg)
                    warnings.warn(msg, stacklevel=3)

        if np.any(coarsen_flags):
            tree = _coarsen_tree_of_boxes_compat(
                tree, coarsen_flags, error_on_ignored_flags=error_on_ignored_flags
            )
        self._commit_tree(tree)

    def _build_device_views(self, tob):
        assert self.queue is not None
        box_levels = np.asarray(tob.box_levels, dtype=self.box_level_dtype)
        box_centers = np.asarray(tob.box_centers, dtype=self.coord_dtype)
        active_boxes = np.asarray(tob.leaf_boxes, dtype=self.box_id_dtype)

        box_levels_dev = cl.array.to_device(self.queue, box_levels)
        box_centers_dev = cl.array.to_device(self.queue, box_centers)
        active_boxes_dev = cl.array.to_device(self.queue, active_boxes)

        nlevels = int(box_levels.max()) + 1 if box_levels.size else 0
        level_boxes_dev = obj_array_1d(
            [
                cl.array.to_device(
                    self.queue, np.where(box_levels == lv)[0].astype(self.box_id_dtype)
                )
                for lv in range(nlevels)
            ]
        )
        return box_levels_dev, box_centers_dev, active_boxes_dev, level_boxes_dev

    def _upload_device_views(self) -> None:
        assert self.queue is not None and self._tree is not None
        (
            self.box_levels,
            self.box_centers,
            self.active_boxes,
            self.level_boxes,
        ) = self._build_device_views(self._tree)

    def _commit_tree(self, tree) -> None:
        assert self.queue is not None
        # Single canonical rebuild followed by level restriction (which already
        # produces a canonical, connected, level-ordered tree when it splits).
        rebuilt = _rebuild_tob_from_geometry(tree)
        balanced = _enforce_level_restriction(rebuilt, _already_rebuilt=True)
        views = self._build_device_views(balanced)
        self._tree = balanced
        self.box_levels, self.box_centers, self.active_boxes, self.level_boxes = views

    def _sync_device_views(self) -> None:
        assert self.queue is not None and self._tree is not None
        self._commit_tree(self._tree)

    def _require_tree(self):
        if self._tree is None:
            raise RuntimeError(
                "BoxTree has not been initialized; call generate_uniform_boxtree() first"
            )
        return self._tree

    @property
    def dimensions(self) -> int:
        """Spatial dimension of the tree."""
        return self._require_tree().dimensions

    @property
    def nboxes(self) -> int:
        """Total number of boxes, leaf and non-leaf."""
        return self._require_tree().nboxes

    @property
    def nlevels(self) -> int:
        """Number of levels present in the tree."""
        return int(np.max(self._require_tree().box_levels)) + 1

    @property
    def n_active_boxes(self) -> int:
        """Number of leaf boxes."""
        return len(self._require_tree().leaf_boxes)

    @property
    def leaf_boxes(self) -> np.ndarray:
        """1D integer array of leaf box IDs."""
        return np.asarray(self._require_tree().leaf_boxes, dtype=np.intp).copy()

    @property
    def leaf_levels(self) -> np.ndarray:
        """1D integer array of refinement levels for each leaf box."""
        tob = self._require_tree()
        return np.asarray(tob.box_levels[tob.leaf_boxes], dtype=np.intp).copy()

    @property
    def leaf_centers(self) -> np.ndarray:
        """``(dim, n_leaves)`` float64 array of leaf box centers."""
        tob = self._require_tree()
        return np.asarray(
            tob.box_centers[:, tob.leaf_boxes], dtype=np.float64
        ).copy()

    @property
    def leaf_extents(self) -> np.ndarray:
        """1D float64 array of side lengths for each leaf box."""
        return (
            float(self.root_extent)
            * np.exp2(-self.leaf_levels.astype(np.float64))
        ).astype(np.float64, copy=False)

    def copy(self) -> BoxTree:
        """Return an independent deep copy of this :class:`BoxTree`."""
        cloned = BoxTree()
        cloned.queue = self.queue
        cloned.root_vertex = (
            None if self.root_vertex is None else self.root_vertex.copy()
        )
        cloned.root_extent = self.root_extent
        cloned.box_id_dtype = self.box_id_dtype
        cloned.box_level_dtype = self.box_level_dtype
        cloned.coord_dtype = self.coord_dtype
        if self._tree is not None:
            tob = self._tree
            lstart = getattr(tob, "level_start_box_nrs", None)
            cloned._tree = _make_tree_of_boxes(
                tob,
                box_centers=np.asarray(tob.box_centers).copy(),
                box_parent_ids=np.asarray(tob.box_parent_ids).copy(),
                box_child_ids=np.asarray(tob.box_child_ids).copy(),
                box_levels=np.asarray(tob.box_levels).copy(),
                level_start_box_nrs=(
                    None if lstart is None else np.asarray(lstart).copy()
                ),
            )
            if self.queue is not None:
                cloned._upload_device_views()
        return cloned

    def refine_leaves(
        self,
        refine_mask: np.ndarray,
        *,
        coarsen_mask: np.ndarray | None = None,
        error_on_ignored_flags: bool = False,
    ) -> None:
        """Refine (and optionally coarsen) leaves marked by leaf-indexed boolean masks.

        Parameters
        ----------
        refine_mask:
            1D boolean mask of length ``len(self.leaf_boxes)`` marking leaves
            to split.
        coarsen_mask:
            Optional 1D boolean mask of length ``len(self.leaf_boxes)`` marking
            leaves to coarsen.
        error_on_ignored_flags:
            Forwarded to :meth:`refine_and_coarsen`.
        """
        leaf_boxes = self.leaf_boxes
        n_leaves = len(leaf_boxes)

        if isinstance(refine_mask, cl.array.Array):
            refine_mask = refine_mask.get()
        refine_arr = np.asarray(refine_mask, dtype=bool)
        if refine_arr.ndim != 1 or refine_arr.shape[0] != n_leaves:
            raise ValueError(
                f"refine_mask must be a 1D array of length {n_leaves}, "
                f"got shape {refine_arr.shape}"
            )

        refine_flags = np.zeros(self.nboxes, dtype=bool)
        refine_flags[leaf_boxes[refine_arr]] = True

        coarsen_flags = np.zeros(self.nboxes, dtype=bool)
        if coarsen_mask is not None:
            if isinstance(coarsen_mask, cl.array.Array):
                coarsen_mask = coarsen_mask.get()
            coarsen_arr = np.asarray(coarsen_mask, dtype=bool)
            if coarsen_arr.ndim != 1 or coarsen_arr.shape[0] != n_leaves:
                raise ValueError(
                    f"coarsen_mask must be a 1D array of length {n_leaves}, "
                    f"got shape {coarsen_arr.shape}"
                )
            coarsen_flags[leaf_boxes[coarsen_arr]] = True

        if not np.any(refine_flags) and not np.any(coarsen_flags):
            return

        self.refine_and_coarsen(
            refine_flags,
            coarsen_flags,
            error_on_ignored_flags=error_on_ignored_flags,
        )

    def get_box_extent(self, ibox) -> tuple[np.ndarray, np.ndarray]:
        """Return the (low, high) corners of box *ibox*."""
        if isinstance(ibox, cl.array.Array):
            ibox = int(ibox.get())
        tob = self._require_tree()
        half = 0.5 * (self.root_extent / (2 ** int(tob.box_levels[ibox])))
        center = tob.box_centers[:, ibox]
        return (center - half).astype(self.coord_dtype), (center + half).astype(self.coord_dtype)


def adapt_boxtree(
    boxtree: BoxTree,
    marker: Callable[[BoxTree], np.ndarray],
    *,
    max_leaves: int | None = None,
    max_level: int | None = None,
    max_passes: int = 32,
) -> tuple[BoxTree, int]:
    """Iteratively adapt a :class:`BoxTree` using a leaf-marking callback.

    Starts from an independent copy of *boxtree* and repeatedly queries
    ``marker(tree)`` for a boolean mask of length ``len(tree.leaf_boxes)``.
    Each pass refines marked leaves (restoring 2:1 level restriction) until
    no leaves are marked, *max_level* prevents further refinement, *max_passes*
    is reached, or the next pass would exceed *max_leaves* (in which case the
    pass is rolled back via :meth:`BoxTree.copy`).

    Parameters
    ----------
    boxtree:
        Initial :class:`BoxTree` (not modified in place).
    marker:
        Callable taking the current :class:`BoxTree` and returning a 1D boolean
        mask of length ``len(tree.leaf_boxes)``.
    max_leaves:
        Optional upper bound on the number of leaf boxes after each pass.
    max_level:
        Optional maximum leaf level; leaves already at ``>= max_level`` are
        never refined.
    max_passes:
        Maximum number of refinement passes (default ``32``).

    Returns
    -------
    tuple[BoxTree, int]
        ``(adapted_tree, n_passes)`` where *n_passes* is the number of
        completed refinement passes.
    """
    if max_passes < 0:
        raise ValueError(f"max_passes must be non-negative, got {max_passes}")
    if max_leaves is not None and max_leaves < 1:
        raise ValueError(f"max_leaves must be >= 1, got {max_leaves}")
    if max_level is not None and max_level < 0:
        raise ValueError(f"max_level must be >= 0, got {max_level}")

    tree = boxtree.copy()
    n_passes = 0
    for _ in range(max_passes):
        mask = np.asarray(marker(tree), dtype=bool)
        if mask.ndim != 1 or mask.shape[0] != tree.n_active_boxes:
            raise ValueError(
                f"marker must return a 1D mask of length {tree.n_active_boxes}, "
                f"got shape {mask.shape}"
            )
        if max_level is not None:
            mask = mask & (tree.leaf_levels < max_level)
        if not np.any(mask):
            break

        if max_leaves is not None:
            min_next_leaves = tree.n_active_boxes + int(
                np.count_nonzero(mask)
            ) * (2**tree.dimensions - 1)
            if min_next_leaves > max_leaves:
                break

        prev_tree = tree.copy() if max_leaves is not None else None
        tree.refine_leaves(mask)
        if max_leaves is not None and tree.n_active_boxes > max_leaves:
            assert prev_tree is not None
            tree = prev_tree
            break
        n_passes += 1

    return tree, n_passes


class QuadratureOnBoxTree:
    """Tensor-product quadrature on the leaf boxes of a :class:`BoxTree`."""

    def __init__(self, boxtree: BoxTree, quadrature_formula=None) -> None:
        self.boxtree = boxtree
        if quadrature_formula is None:
            from modepy import LegendreGaussQuadrature

            quadrature_formula = LegendreGaussQuadrature(0, force_dim_axis=True)
        self.quadrature_formula = quadrature_formula

    def _leaf_geometry(self):
        leaves = np.asarray(self.boxtree._tree.leaf_boxes)
        levels = np.asarray(self.boxtree._tree.box_levels[leaves])
        centers = np.asarray(self.boxtree._tree.box_centers[:, leaves])
        side_lengths = self.boxtree.root_extent * np.exp2(-levels.astype(np.float64))
        return centers, side_lengths

    def get_q_points_host(self) -> np.ndarray:
        """Return quadrature nodes on the host with shape ``(nnodes, dim)``."""
        q_nodes = np.asarray(self.quadrature_formula.nodes)
        dim = self.boxtree.dimensions
        centers, side_lengths = self._leaf_geometry()
        grids = [q_nodes[:, None]] if dim == 1 else np.meshgrid(*([q_nodes] * dim), indexing="ij")
        ref_points = np.vstack([g.ravel() for g in grids]).T
        q_points = centers.T[:, None, :] + 0.5 * side_lengths[:, None, None] * ref_points[None, :, :]
        return np.ascontiguousarray(q_points.reshape(-1, dim), dtype=self.boxtree.coord_dtype)

    def get_q_points(self, queue):
        """Return the quadrature nodes as device arrays, one per axis."""
        pts_t = self.get_q_points_host().T
        return obj_array_1d([cl.array.to_device(queue, np.ascontiguousarray(c)) for c in pts_t])

    def get_q_weights_host(self) -> np.ndarray:
        """Return leaf-scaled quadrature weights on the host."""
        dim = self.boxtree.dimensions
        w1d = np.asarray(self.quadrature_formula.weights)
        ref_weights = np.prod(np.array(np.meshgrid(*([w1d] * dim), indexing="ij")), axis=0).ravel()
        _, side_lengths = self._leaf_geometry()
        return (((0.5 * side_lengths) ** dim)[:, None] * ref_weights[None, :]).ravel().astype(
            self.boxtree.coord_dtype
        )

    def get_q_weights(self, queue):
        """Return the quadrature weights, scaled by each leaf box measure."""
        return cl.array.to_device(queue, self.get_q_weights_host())

    def get_cell_centers_host(self) -> np.ndarray:
        """Return leaf box centers on the host with shape ``(ncells, dim)``."""
        centers, _ = self._leaf_geometry()
        return np.ascontiguousarray(centers.T, dtype=self.boxtree.coord_dtype)

    def get_cell_centers(self, queue):
        """Return the leaf box centers as device arrays, one per axis."""
        centers, _ = self._leaf_geometry()
        return obj_array_1d([cl.array.to_device(queue, np.ascontiguousarray(c)) for c in centers])

    def get_cell_measures_host(self) -> np.ndarray:
        """Return leaf box volumes on the host."""
        _, side_lengths = self._leaf_geometry()
        return (side_lengths ** self.boxtree.dimensions).astype(self.boxtree.coord_dtype)

    def get_cell_measures(self, queue):
        """Return the leaf box measures (volumes) as a device array."""
        return cl.array.to_device(queue, self.get_cell_measures_host())


def _leaf_dfs_order(box_child_ids, ibox: int = 0) -> list[int]:
    children = [int(ch) for ch in box_child_ids[:, ibox] if int(ch) != 0]
    if not children:
        return [ibox]
    result = []
    for child in children:
        result.extend(_leaf_dfs_order(box_child_ids, child))
    return result


def _level_order_boxes_with_parents(
    box_child_ids, *, root_id: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(order, bfs_level_starts, edge_children, edge_parents)`` via vectorized BFS."""
    child_ids = np.asarray(box_child_ids)
    nchildren, nboxes = int(child_ids.shape[0]), int(child_ids.shape[1])
    root_id = int(root_id)
    if root_id < 0 or root_id >= nboxes:
        raise ValueError("tree-of-boxes contains invalid box id")

    visited = np.zeros(nboxes, dtype=bool)
    visited[root_id] = True
    frontier = np.array([root_id], dtype=np.int64)
    order_chunks: list[np.ndarray] = [frontier]
    level_starts: list[int] = [0, 1]
    parent_chunks: list[np.ndarray] = []
    cur_start = 0

    while frontier.size:
        n_front = int(frontier.size)
        kids_flat = child_ids[:, frontier].T.ravel()
        mask = kids_flat != 0
        valid_kids = kids_flat[mask].astype(np.int64, copy=False)
        if valid_kids.size == 0:
            break
        if int(valid_kids.min()) < 0 or int(valid_kids.max()) >= nboxes:
            raise ValueError("tree-of-boxes contains invalid child id")
        if np.any(visited[valid_kids]):
            raise ValueError("tree-of-boxes contains cyclic or repeated child links")
        prev_seen = int(np.count_nonzero(visited))
        visited[valid_kids] = True
        if int(np.count_nonzero(visited)) != prev_seen + int(valid_kids.size):
            raise ValueError("tree-of-boxes contains cyclic or repeated child links")

        new_front_ids = np.arange(cur_start, cur_start + n_front, dtype=np.int64)
        parent_chunks.append(np.repeat(new_front_ids, nchildren)[mask])
        order_chunks.append(valid_kids)
        cur_start += n_front
        level_starts.append(cur_start + int(valid_kids.size))
        frontier = valid_kids

    order = np.concatenate(order_chunks)
    bfs_level_starts = np.asarray(level_starts, dtype=np.int64)
    if parent_chunks:
        edge_parents = np.concatenate(parent_chunks)
        edge_children = np.arange(1, int(order.size), dtype=np.int64)
    else:
        edge_parents = np.empty(0, dtype=np.int64)
        edge_children = np.empty(0, dtype=np.int64)
    return order, bfs_level_starts, edge_children, edge_parents


def _level_order_boxes(box_child_ids, *, root_id: int = 0) -> np.ndarray:
    order, _, _, _ = _level_order_boxes_with_parents(box_child_ids, root_id=root_id)
    return order


def _prune_unreachable_boxes(tob):
    reachable = _level_order_boxes(tob.box_child_ids, root_id=_find_root_id(tob))
    if len(reachable) == tob.nboxes:
        return tob
    reachable_arr = np.array(reachable, dtype=np.int32)
    old_to_new = np.full(tob.nboxes, -1, dtype=np.int32)
    old_to_new[reachable_arr] = np.arange(len(reachable_arr), dtype=np.int32)

    old_parents = tob.box_parent_ids[reachable_arr]
    old_children = tob.box_child_ids[:, reachable_arr]
    return _make_tree_of_boxes(
        tob,
        box_centers=tob.box_centers[:, reachable_arr],
        box_parent_ids=np.where(old_parents < 0, -1, old_to_new[old_parents]),
        box_child_ids=np.where(old_children == 0, 0, old_to_new[old_children]),
        box_levels=tob.box_levels[reachable_arr],
        level_start_box_nrs=None,
    )


def _rebuild_tob_from_geometry(tob):
    box_paths = _box_paths_from_topology(tob, require_connected=False)
    geo = _geometry_grid_indices(tob)
    nboxes = int(geo.centers.shape[1])
    dim = int(tob.dimensions)
    child_slot_bits = _child_slot_bits(dim)

    def has_missing_parent(keys) -> bool:
        key_set = set(keys)
        return any(
            lv > 0 and (lv - 1, tuple(v // 2 for v in idx)) not in key_set
            for lv, idx in keys
        )

    geo_keys = [
        (int(geo.levels[i]), tuple(int(v) for v in geo.grid_indices[i]))
        for i in range(nboxes)
    ]
    if len(set(geo_keys)) != nboxes or has_missing_parent(geo_keys):
        keys = []
        for ibox, path in enumerate(box_paths):
            if path is None:
                keys.append(geo_keys[ibox])
            else:
                gidx = np.zeros(dim, dtype=np.int64)
                for slot in path:
                    gidx = 2 * gidx + child_slot_bits[int(slot)]
                keys.append((len(path), tuple(int(v) for v in gidx)))
    else:
        keys = geo_keys

    has_dups = len(set(keys)) != nboxes
    has_gaps = has_missing_parent(keys)
    if has_dups or has_gaps:
        pruned = _prune_unreachable_boxes(tob)
        if pruned.nboxes < tob.nboxes:
            return _rebuild_tob_from_geometry(pruned)
        if has_dups:
            raise ValueError("duplicate level/grid-index keys in tree-of-boxes")
        raise ValueError("missing parent while rebuilding tree-of-boxes")

    roots = [i for i, (lv, _) in enumerate(keys) if lv == 0]
    if len(roots) != 1:
        raise ValueError("expected exactly one root box at level 0")
    root_center = np.asarray(geo.centers[:, roots[0]], dtype=np.float64)
    if not np.all(np.isfinite(root_center)):
        raise ValueError("non-finite root center while rebuilding tree-of-boxes")

    ordered_keys = sorted(keys, key=lambda k: (k[0],) + k[1])
    return _build_tob_from_keys(
        tob, ordered_keys, geo.root_extent, root_center - 0.5 * geo.root_extent
    )


def build_particle_tree_from_box_tree(
    actx, box_tree, q_points_host, *, target_extent_factor: float = 0.0
):
    """Convert a :class:`BoxTree` and its quadrature nodes into a :class:`boxtree.Tree`."""
    if not np.isfinite(target_extent_factor) or target_extent_factor < 0:
        raise ValueError("target_extent_factor must be finite and nonnegative")
    tob = box_tree._tree
    dim = int(tob.dimensions)
    box_level_dtype = np.dtype(np.uint8)
    box_id_dtype = np.dtype(tob.box_id_dtype)
    coord_dtype = np.dtype(box_tree.coord_dtype)
    n_pts = int(np.asarray(q_points_host).shape[0])
    max_pid = int(np.iinfo(box_id_dtype).max)
    if n_pts > max_pid:
        raise OverflowError(
            f"particle count {n_pts} exceeds boxtree {box_id_dtype} limit ({max_pid}); "
            "reduce refinement level or quadrature order"
        )

    box_order_old, bfs_level_starts, edge_children, edge_parents = (
        _level_order_boxes_with_parents(tob.box_child_ids)
    )
    old_to_new = np.empty(tob.nboxes, dtype=box_id_dtype)
    old_to_new[box_order_old] = np.arange(tob.nboxes, dtype=box_id_dtype)

    level_counts = np.bincount(
        np.asarray(tob.box_levels, dtype=np.int32),
        minlength=int(np.max(tob.box_levels)) + 1,
    )
    level_start_box_nrs = np.zeros(len(level_counts) + 1, dtype=box_id_dtype)
    level_start_box_nrs[1:] = np.cumsum(level_counts)

    leaf_flag = int(box_flags_enum.IS_SOURCE_BOX | box_flags_enum.IS_TARGET_BOX)
    parent_flag = int(
        box_flags_enum.HAS_SOURCE_CHILD_BOXES | box_flags_enum.HAS_TARGET_CHILD_BOXES
    )

    dev = build_particle_tree_arrays_device(
        actx.queue,
        old_child_ids_host=np.asarray(tob.box_child_ids),
        old_centers_host=np.asarray(tob.box_centers),
        old_levels_host=np.asarray(tob.box_levels, dtype=box_level_dtype),
        box_order_old_host=box_order_old,
        old_to_new_host=old_to_new,
        edge_children_host=edge_children,
        edge_parents_host=edge_parents,
        bfs_level_starts_host=bfs_level_starts,
        old_leaf_boxes_host=np.asarray(tob.leaf_boxes, dtype=np.int64),
        q_points_host=np.asarray(q_points_host, dtype=coord_dtype),
        root_extent=float(box_tree.root_extent),
        box_id_dtype=box_id_dtype,
        box_level_dtype=box_level_dtype,
        coord_dtype=coord_dtype,
        flag_dtype=np.dtype(box_flags_enum.dtype),
        leaf_flag=leaf_flag,
        parent_flag=parent_flag,
        target_extent_factor=float(target_extent_factor),
    )

    aligned_nboxes = int(dev["aligned_nboxes"])
    zeros_bbox = obj_array_1d(
        [
            cl.array.zeros(actx.queue, (aligned_nboxes,), dtype=coord_dtype)
            for _ in range(dim)
        ]
    )
    sources = obj_array_1d(dev["sources"])
    target_radii = dev["target_radii"]
    target_min = dev["target_min"] if target_extent_factor else zeros_bbox
    target_max = dev["target_max"] if target_extent_factor else zeros_bbox

    starts_dev = dev["box_starts"]
    nonchild_dev = dev["box_nonchild"]
    cumul_dev = dev["box_cumul"]

    return actx.freeze(
        Tree(
            root_extent=box_tree.root_extent,
            box_centers=dev["box_centers"],
            box_parent_ids=dev["box_parent_ids"],
            box_child_ids=dev["box_child_ids"],
            box_levels=dev["box_levels"],
            box_flags=dev["box_flags"],
            level_start_box_nrs=actx.from_numpy(level_start_box_nrs),
            box_id_dtype=box_id_dtype,
            box_level_dtype=box_level_dtype,
            coord_dtype=coord_dtype,
            sources_have_extent=False,
            targets_have_extent=bool(target_extent_factor),
            extent_norm="linf" if target_extent_factor else None,
            stick_out_factor=2 * target_extent_factor,
            sources_are_targets=True,
            particle_id_dtype=box_id_dtype,
            sources=sources,
            source_radii=None,
            targets=sources,
            target_radii=target_radii,
            bounding_box=(
                np.asarray(box_tree.root_vertex, dtype=coord_dtype),
                np.asarray(box_tree.root_vertex + box_tree.root_extent, dtype=coord_dtype),
            ),
            user_source_ids=dev["user_source_ids"],
            sorted_target_ids=dev["sorted_target_ids"],
            box_source_starts=starts_dev,
            box_source_counts_nonchild=nonchild_dev,
            box_source_counts_cumul=cumul_dev,
            box_target_starts=starts_dev,
            box_target_counts_nonchild=nonchild_dev,
            box_target_counts_cumul=cumul_dev,
            box_source_bounding_box_min=zeros_bbox,
            box_source_bounding_box_max=zeros_bbox,
            box_target_bounding_box_min=target_min,
            box_target_bounding_box_max=target_max,
            _is_pruned=tob._is_pruned,
        )
    )
