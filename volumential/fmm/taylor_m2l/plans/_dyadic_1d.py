# SPDX-License-Identifier: MIT
"""Lightweight 1D dyadic box tree, traversal adapter, and 2-cone native plan."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.polynomial.legendre import leggauss


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array
    import pyopencl.array as cla
else:
    try:
        import pyopencl as cl
        import pyopencl.array as cla
    except ImportError:  # pragma: no cover - optional GPU/OpenCL extra
        cl = None
        cla = None


@dataclass
class DyadicTreeGeometry1D:
    """Lightweight 1D dyadic tree geometry matching ``NativeTreeGeometry``."""

    dim: int
    box_centers: np.ndarray
    box_levels: np.ndarray
    level_start_box_nrs: np.ndarray
    root_origin: np.ndarray
    root_extent: float
    box_coords: np.ndarray
    leaf_box_ids: np.ndarray
    parent_box_ids: np.ndarray

    @property
    def n_boxes(self) -> int:
        """Total number of boxes in the 1D dyadic tree."""
        return int(self.box_levels.size)

    @property
    def n_leaves(self) -> int:
        """Number of leaf boxes in the 1D dyadic tree."""
        return int(self.leaf_box_ids.size)

    @property
    def _leaf_level_bounds(self) -> tuple[int, int]:
        """Minimum and maximum tree levels across leaf boxes."""
        if self.leaf_box_ids.size == 0:
            return (0, 0)
        ll = self.box_levels[self.leaf_box_ids]
        return (int(ll.min()), int(ll.max()))

    def ensure_hierarchy(self) -> None:
        """No-op hook matching ``NativeTreeGeometry``."""


class DyadicTraversalPlan1D:
    """Lightweight 1D List-1/2/3/4 interaction-pair container."""

    def __init__(
        self,
        list1_pairs: tuple[np.ndarray, np.ndarray],
        list2_pairs: tuple[np.ndarray, np.ndarray],
        list3_pairs: tuple[np.ndarray, np.ndarray],
        list4_pairs: tuple[np.ndarray, np.ndarray],
        *,
        n_boxes: int = 0,
        n_leaves: int = 0,
        leaf_level_span: int = 0,
    ) -> None:
        """Store precomputed 1D List-1/2/3/4 ``(tgt_ids, src_ids)`` arrays."""
        self.requested_mode = "dual_tree"
        self.resolved_mode = "dual_tree"
        self._l1 = list1_pairs
        self._l2 = list2_pairs
        self._l3 = list3_pairs
        self._l4 = list4_pairs
        self._n_boxes = int(n_boxes)
        self._n_leaves = int(n_leaves)
        self._leaf_level_span = int(leaf_level_span)

    @property
    def memory_report(self) -> Any:
        """Return a ``TraversalMemoryReport`` for this 1D dyadic plan."""
        from volumential._runtime.traversal import TraversalMemoryReport

        l1_b = int(self._l1[0].nbytes + self._l1[1].nbytes)
        l2_b = int(self._l2[0].nbytes + self._l2[1].nbytes)
        l3_b = int(self._l3[0].nbytes + self._l3[1].nbytes)
        l4_b = int(self._l4[0].nbytes + self._l4[1].nbytes)
        tot_b = l1_b + l2_b + l3_b + l4_b
        return TraversalMemoryReport(
            n_boxes=self._n_boxes,
            n_leaves=self._n_leaves,
            dim=1,
            is_2to1_balanced=True,
            max_level_jump=min(1, self._leaf_level_span),
            selected_mode="dual_tree",
            selection_reason="1D dyadic tree interaction-pair plan",
            morton_hash_bytes=0,
            per_case_compactor_peak_bytes=0,
            explicit_list1_csr_bytes=l1_b,
            explicit_list2_csr_bytes=l2_b,
            explicit_total_csr_bytes=tot_b,
            vram_reduction_ratio=1.0,
            leaf_level_span=self._leaf_level_span,
            spatial_occupancy=1.0,
        )

    def query_list1_pairs(self, queue: Any = None) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(tgt_box_ids, src_box_ids)`` for all 1D List-1 pairs."""
        _ = queue
        return self._l1

    def query_list2_pairs(self, queue: Any = None) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(tgt_box_ids, src_box_ids)`` for all 1D List-2 pairs."""
        _ = queue
        return self._l2

    def query_list3_pairs(self, queue: Any = None) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(tgt_box_ids, src_box_ids)`` for all 1D List-3 pairs."""
        _ = queue
        return self._l3

    def query_list4_pairs(self, queue: Any = None) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(tgt_box_ids, src_box_ids)`` for all 1D List-4 pairs."""
        _ = queue
        return self._l4


@dataclass
class DyadicTree1D:
    """Device-backed 1D dyadic box tree matching ``boxtree`` particle-tree fields."""

    dimensions: int
    sources_are_targets: bool
    root_extent: float
    nboxes: int
    nlevels: int
    nsources: int
    ntargets: int
    level_start_box_nrs: pyopencl.array.Array
    box_centers: pyopencl.array.Array
    box_levels: pyopencl.array.Array
    box_source_starts: pyopencl.array.Array
    box_source_counts_nonchild: pyopencl.array.Array
    box_target_starts: pyopencl.array.Array
    box_target_counts_nonchild: pyopencl.array.Array
    sources: tuple[pyopencl.array.Array, ...]
    targets: tuple[pyopencl.array.Array, ...]
    user_source_ids: pyopencl.array.Array
    sorted_target_ids: pyopencl.array.Array


@dataclass
class DyadicTraversalAdapter1D:
    """Lightweight 1D traversal adapter for Taylor M2L far-field evaluation."""

    tree: DyadicTree1D
    queue: cl.CommandQueue
    nlevels: int
    level_start_source_box_nrs: pyopencl.array.Array
    source_boxes: pyopencl.array.Array
    level_start_source_parent_box_nrs: pyopencl.array.Array
    source_parent_boxes: pyopencl.array.Array
    level_start_target_or_target_parent_box_nrs: pyopencl.array.Array
    target_or_target_parent_boxes: pyopencl.array.Array
    level_start_target_box_nrs: pyopencl.array.Array
    target_boxes: pyopencl.array.Array
    _structural_host: dict[str, np.ndarray]

    @property
    def resident_interaction_list_bytes(self) -> int:
        """Resident device bytes for interaction-list metadata (zero for 1D)."""
        return 0

    @property
    def materialized_csr_bytes(self) -> int:
        """Total materialized CSR bytes on device (zero for 1D dyadic plan)."""
        return 0


def build_1d_dyadic_plan(
    queue: cl.CommandQueue,
    *,
    quad_order: int = 8,
    level: int = 4,
    a: float = -1.0,
    b: float = 1.0,
    refine_predicate: Callable[[float, float, int], bool] | None = None,
    max_refine_steps: int = 4,
) -> tuple[Any, np.ndarray, np.ndarray]:
    """Build a uniform or 2:1-balanced adaptive 1D dyadic FMM plan.

    Parameters
    ----------
    queue:
        OpenCL command queue.
    quad_order:
        Number of Gauss--Legendre quadrature nodes per 1D leaf cell.
    level:
        Initial uniform dyadic refinement level (``>= 2``).
    a, b:
        Interval endpoints with ``b > a``.
    refine_predicate:
        Optional callback ``(center, extent, box_level) -> bool`` marking leaf
        intervals for adaptive refinement (2:1 balance is enforced
        automatically).
    max_refine_steps:
        Maximum adaptive refinement passes when *refine_predicate* is given.

    Returns
    -------
    tuple[NativeFMMPlan, np.ndarray, np.ndarray]
        ``(plan_1d, q_points, q_weights)`` where ``q_points`` and ``q_weights``
        are 1D FP64 arrays of length ``n_leaves * quad_order``.
    """
    from volumential.fmm.native_driver import NativeFMMPlan

    q = int(quad_order)
    base_lev = int(level)
    if base_lev < 2:
        raise ValueError(f"1D dyadic plan requires level >= 2, got {level!r}")
    root_ext = float(b) - float(a)
    if root_ext <= 0.0:
        raise ValueError(f"interval must satisfy b > a, got [{a}, {b}]")

    # Represent active leaves as a set of (lev, coord) tuples.
    leaves: set[tuple[int, int]] = {(base_lev, c) for c in range(1 << base_lev)}
    if refine_predicate is not None:
        for _ in range(int(max_refine_steps)):
            to_split = []
            for lv, c in sorted(leaves):
                ext = root_ext * (0.5**lv)
                ctr = float(a) + (c + 0.5) * ext
                if refine_predicate(ctr, ext, lv):
                    to_split.append((lv, c))
            if not to_split:
                break
            for lv, c in to_split:
                leaves.remove((lv, c))
                leaves.add((lv + 1, 2 * c))
                leaves.add((lv + 1, 2 * c + 1))
            # Enforce strict 2:1 balance across adjacent 1D intervals
            changed = True
            while changed:
                changed = False
                leaf_list = sorted(leaves, key=lambda x: x[0])
                for lv, c in leaf_list:
                    if (lv, c) not in leaves:
                        continue
                    x0 = float(a) + c * root_ext * (0.5**lv)
                    x1 = float(a) + (c + 1) * root_ext * (0.5**lv)
                    need_split = False
                    for lv2, c2 in leaves:
                        if lv2 <= lv + 1:
                            continue
                        ext2 = root_ext * (0.5**lv2)
                        y0 = float(a) + c2 * ext2
                        y1 = float(a) + (c2 + 1) * ext2
                        if (
                            abs(y0 - x1) < 1e-12 * ext2
                            or abs(y1 - x0) < 1e-12 * ext2
                        ):
                            need_split = True
                            break
                    if need_split:
                        leaves.remove((lv, c))
                        leaves.add((lv + 1, 2 * c))
                        leaves.add((lv + 1, 2 * c + 1))
                        changed = True

    # Collect all ancestor boxes up to root (0, 0)
    all_boxes_set: set[tuple[int, int]] = set(leaves)
    for lv, c in list(leaves):
        cl, cc = lv, c
        while cl > 0:
            cl -= 1
            cc >>= 1
            all_boxes_set.add((cl, cc))

    max_lev = max(lv for lv, _ in all_boxes_set)
    nlevels = max_lev + 1
    boxes_by_lev: list[list[int]] = [[] for _ in range(nlevels)]
    for lv, c in all_boxes_set:
        boxes_by_lev[lv].append(c)
    for lv in range(nlevels):
        boxes_by_lev[lv].sort()

    box_id_of: dict[tuple[int, int], int] = {}
    level_starts = np.zeros(nlevels + 1, dtype=np.int32)
    coords_list: list[int] = []
    levels_list: list[int] = []
    centers_list: list[float] = []
    is_leaf_list: list[bool] = []

    for lv in range(nlevels):
        ext = root_ext * (0.5**lv)
        for c in boxes_by_lev[lv]:
            bid = len(coords_list)
            box_id_of[(lv, c)] = bid
            coords_list.append(c)
            levels_list.append(lv)
            centers_list.append(float(a) + (c + 0.5) * ext)
            is_leaf_list.append((lv, c) in leaves)
        level_starts[lv + 1] = len(coords_list)

    nboxes = len(coords_list)
    box_coords = np.asarray(coords_list, dtype=np.int32)[:, None]
    box_levels = np.asarray(levels_list, dtype=np.int32)
    box_centers = np.asarray(centers_list, dtype=np.float64)[None, :]
    parent_box_ids = np.full(nboxes, -1, dtype=np.int32)
    for lv in range(1, nlevels):
        for c in boxes_by_lev[lv]:
            parent_box_ids[box_id_of[(lv, c)]] = box_id_of[(lv - 1, c >> 1)]

    leaf_ids = np.asarray(
        [i for i, flag in enumerate(is_leaf_list) if flag], dtype=np.int32
    )
    nonleaf_ids = np.asarray(
        [i for i, flag in enumerate(is_leaf_list) if not flag], dtype=np.int32
    )
    all_ids = np.arange(nboxes, dtype=np.int32)

    # Place q Gauss-Legendre points in each leaf box
    xi_1d, wi_1d = leggauss(q)
    xi_u = 0.5 * xi_1d
    wi_u = 0.5 * wi_1d
    n_pts = int(leaf_ids.size) * q
    q_pts = np.empty(n_pts, dtype=np.float64)
    q_wts = np.empty(n_pts, dtype=np.float64)
    box_starts = np.zeros(nboxes, dtype=np.int32)
    box_counts = np.zeros(nboxes, dtype=np.int32)

    cursor = 0
    for bid in leaf_ids.tolist():
        ext = root_ext * (0.5 ** int(box_levels[bid]))
        ctr = float(box_centers[0, bid])
        q_pts[cursor : cursor + q] = ctr + ext * xi_u
        q_wts[cursor : cursor + q] = ext * wi_u
        box_starts[bid] = cursor
        box_counts[bid] = q
        cursor += q

    def _level_starts_for(ids_arr: np.ndarray) -> np.ndarray:
        ls = np.zeros(nlevels + 1, dtype=np.int32)
        if ids_arr.size > 0:
            cnts = np.bincount(box_levels[ids_arr], minlength=nlevels)
            np.cumsum(cnts, out=ls[1:])
        return ls

    # Build exact 1D List-1, List-2, List-3, List-4 interaction pairs
    def _touches(b1: int, b2: int) -> bool:
        h1 = root_ext * (0.5 ** int(box_levels[b1]))
        h2 = root_ext * (0.5 ** int(box_levels[b2]))
        c1 = float(box_centers[0, b1])
        c2 = float(box_centers[0, b2])
        return abs(c1 - c2) <= 0.5 * (h1 + h2) + 1e-12 * min(h1, h2)

    l1_t, l1_s = [], []
    for tb in leaf_ids.tolist():
        for sb in leaf_ids.tolist():
            if _touches(tb, sb):
                l1_t.append(tb)
                l1_s.append(sb)

    l2_t, l2_s = [], []
    for lv in range(2, nlevels):
        for ct in boxes_by_lev[lv]:
            tb = box_id_of[(lv, ct)]
            pt = ct >> 1
            for off in (-3, -2, 2, 3):
                cs = ct + off
                if abs((cs >> 1) - pt) <= 1 and (lv, cs) in box_id_of:
                    l2_t.append(tb)
                    l2_s.append(box_id_of[(lv, cs)])

    l3_t, l3_s = [], []
    for tb in leaf_ids.tolist():
        lt = int(box_levels[tb])
        for sb in range(nboxes):
            ls_b = int(box_levels[sb])
            if ls_b <= lt:
                continue
            ps = int(parent_box_ids[sb])
            if not _touches(tb, sb) and _touches(tb, ps):
                l3_t.append(tb)
                l3_s.append(sb)

    l4_t, l4_s = [], []
    for tb in range(1, nboxes):
        lt = int(box_levels[tb])
        pt = int(parent_box_ids[tb])
        for sb in leaf_ids.tolist():
            ls_b = int(box_levels[sb])
            if ls_b >= lt:
                continue
            if not _touches(tb, sb) and _touches(pt, sb):
                l4_t.append(tb)
                l4_s.append(sb)

    def _pair_arrs(ts: list[int], ss: list[int]) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.asarray(ts, dtype=np.int32),
            np.asarray(ss, dtype=np.int32),
        )

    geom = DyadicTreeGeometry1D(
        dim=1,
        box_centers=box_centers,
        box_levels=box_levels,
        level_start_box_nrs=level_starts,
        root_origin=np.array([float(a)], dtype=np.float64),
        root_extent=root_ext,
        box_coords=box_coords,
        leaf_box_ids=leaf_ids,
        parent_box_ids=parent_box_ids,
    )
    leaf_lvs = box_levels[leaf_ids]
    leaf_span = int(np.max(leaf_lvs) - np.min(leaf_lvs)) if leaf_lvs.size > 0 else 0
    tplan = DyadicTraversalPlan1D(
        _pair_arrs(l1_t, l1_s),
        _pair_arrs(l2_t, l2_s),
        _pair_arrs(l3_t, l3_s),
        _pair_arrs(l4_t, l4_s),
        n_boxes=nboxes,
        n_leaves=int(leaf_ids.size),
        leaf_level_span=leaf_span,
    )

    pts_dev = cla.to_device(queue, np.ascontiguousarray(q_pts))
    ident_ids = cla.to_device(queue, np.arange(n_pts, dtype=np.int32))
    tree = DyadicTree1D(
        dimensions=1,
        sources_are_targets=True,
        root_extent=root_ext,
        nboxes=nboxes,
        nlevels=nlevels,
        nsources=n_pts,
        ntargets=n_pts,
        level_start_box_nrs=cla.to_device(queue, level_starts),
        box_centers=cla.to_device(queue, np.ascontiguousarray(box_centers)),
        box_levels=cla.to_device(queue, box_levels),
        box_source_starts=cla.to_device(queue, box_starts),
        box_source_counts_nonchild=cla.to_device(queue, box_counts),
        box_target_starts=cla.to_device(queue, box_starts),
        box_target_counts_nonchild=cla.to_device(queue, box_counts),
        sources=(pts_dev,),
        targets=(pts_dev,),
        user_source_ids=ident_ids,
        sorted_target_ids=ident_ids,
    )

    ls_leaf = _level_starts_for(leaf_ids)
    ls_nonleaf = _level_starts_for(nonleaf_ids)
    ls_all = _level_starts_for(all_ids)
    adapter = DyadicTraversalAdapter1D(
        tree=tree,
        queue=queue,
        nlevels=nlevels,
        level_start_source_box_nrs=cla.to_device(queue, ls_leaf),
        source_boxes=cla.to_device(queue, leaf_ids),
        level_start_source_parent_box_nrs=cla.to_device(queue, ls_nonleaf),
        source_parent_boxes=cla.to_device(queue, nonleaf_ids),
        level_start_target_or_target_parent_box_nrs=cla.to_device(queue, ls_all),
        target_or_target_parent_boxes=cla.to_device(queue, all_ids),
        level_start_target_box_nrs=cla.to_device(queue, ls_leaf),
        target_boxes=cla.to_device(queue, leaf_ids),
        _structural_host={
            "level_start_source_box_nrs": ls_leaf,
            "source_boxes": leaf_ids,
            "level_start_source_parent_box_nrs": ls_nonleaf,
            "source_parent_boxes": nonleaf_ids,
            "level_start_target_or_target_parent_box_nrs": ls_all,
            "target_or_target_parent_boxes": all_ids,
            "level_start_target_box_nrs": ls_leaf,
            "target_boxes": leaf_ids,
        },
    )
    plan = NativeFMMPlan(
        traversal=adapter,  # type: ignore[arg-type]
        traversal_plan=tplan,  # type: ignore[arg-type]
        geometry=geom,  # type: ignore[arg-type]
        out_of_core=False,
    )
    return plan, q_pts, q_wts
