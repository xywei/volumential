# SPDX-License-Identifier: MIT
"""Lightweight 1D dyadic box tree, traversal adapter, and 2-cone native plan."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.polynomial.legendre import leggauss


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array as cla
else:
    try:
        import pyopencl.array as cla
    except ImportError:  # pragma: no cover - optional GPU/OpenCL extra
        cla = None


class DyadicTreeGeometry1D(SimpleNamespace):
    """Lightweight 1D dyadic tree geometry matching ``NativeTreeGeometry``."""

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
        self, list1_pairs: tuple[np.ndarray, np.ndarray],
        list2_pairs: tuple[np.ndarray, np.ndarray],
        list3_pairs: tuple[np.ndarray, np.ndarray],
        list4_pairs: tuple[np.ndarray, np.ndarray], *,
        n_boxes: int = 0, n_leaves: int = 0, leaf_level_span: int = 0,
    ) -> None:
        """Store precomputed 1D List-1/2/3/4 ``(tgt_ids, src_ids)`` arrays."""
        self.requested_mode = self.resolved_mode = "dual_tree"
        self._lists = (list1_pairs, list2_pairs, list3_pairs, list4_pairs)
        self._n_boxes, self._n_leaves = int(n_boxes), int(n_leaves)
        self._leaf_level_span = int(leaf_level_span)

    @property
    def memory_report(self) -> Any:
        """Return a ``TraversalMemoryReport`` for this 1D dyadic plan."""
        from volumential._runtime.traversal import TraversalMemoryReport

        bs = [int(p[0].nbytes + p[1].nbytes) for p in self._lists]
        return TraversalMemoryReport(
            n_boxes=self._n_boxes, n_leaves=self._n_leaves, dim=1,
            is_2to1_balanced=True, max_level_jump=min(1, self._leaf_level_span),
            selected_mode="dual_tree",
            selection_reason="1D dyadic tree interaction-pair plan",
            morton_hash_bytes=0, per_case_compactor_peak_bytes=0,
            explicit_list1_csr_bytes=bs[0], explicit_list2_csr_bytes=bs[1],
            explicit_total_csr_bytes=sum(bs), vram_reduction_ratio=1.0,
            leaf_level_span=self._leaf_level_span, spatial_occupancy=1.0,
        )

    def query_list1_pairs(self, queue: Any = None) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(tgt_box_ids, src_box_ids)`` for all 1D List-1 pairs."""
        return self._lists[0]

    def query_list2_pairs(self, queue: Any = None) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(tgt_box_ids, src_box_ids)`` for all 1D List-2 pairs."""
        return self._lists[1]

    def query_list3_pairs(self, queue: Any = None) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(tgt_box_ids, src_box_ids)`` for all 1D List-3 pairs."""
        return self._lists[2]

    def query_list4_pairs(self, queue: Any = None) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(tgt_box_ids, src_box_ids)`` for all 1D List-4 pairs."""
        return self._lists[3]


class DyadicTree1D(SimpleNamespace):
    """Device-backed 1D dyadic box tree matching ``boxtree`` particle-tree fields."""


class DyadicTraversalAdapter1D(SimpleNamespace):
    """Lightweight 1D traversal adapter for Taylor M2L far-field evaluation."""

    @property
    def resident_interaction_list_bytes(self) -> int:
        """Resident device bytes for interaction-list metadata (zero for 1D)."""
        return 0

    @property
    def materialized_csr_bytes(self) -> int:
        """Total materialized CSR bytes on device (zero for 1D dyadic plan)."""
        return 0


def _refine_1d_leaves(
    leaves: set[tuple[int, int]], a_f: float, root_ext: float,
    pred: Callable[[float, float, int], bool], max_steps: int,
) -> None:
    """Adaptively refine *leaves* under *pred* while maintaining 2:1 balance."""
    def _split(items: list[tuple[int, int]]) -> None:
        for lv, c in items:
            if (lv, c) in leaves:
                leaves.remove((lv, c))
                leaves.update(((lv + 1, 2 * c), (lv + 1, 2 * c + 1)))

    for _ in range(max_steps):
        splits = [
            (lv, c) for lv, c in sorted(leaves)
            if pred(a_f + (c + 0.5) * root_ext * (0.5**lv), root_ext * (0.5**lv), lv)
        ]
        if not splits:
            break
        _split(splits)
        while bal := [
            (lv, c) for lv, c in sorted(leaves)
            if any(
                lv2 > lv + 1
                and (c2 == ((c + 1) << (lv2 - lv)) or c2 + 1 == (c << (lv2 - lv)))
                for lv2, c2 in leaves
            )
        ]:
            _split(bal)


def build_1d_dyadic_plan(
    queue: cl.CommandQueue, *, quad_order: int = 8, level: int = 4,
    a: float = -1.0, b: float = 1.0,
    refine_predicate: Callable[[float, float, int], bool] | None = None,
    max_refine_steps: int = 4,
) -> tuple[Any, np.ndarray, np.ndarray]:
    """Build a uniform or 2:1-balanced adaptive 1D dyadic FMM plan."""
    from volumential.fmm.native_driver import NativeFMMPlan

    q, base_lev = int(quad_order), int(level)
    if base_lev < 2:
        raise ValueError(f"1D dyadic plan requires level >= 2, got {level!r}")
    a_f, root_ext = float(a), float(b) - float(a)
    if root_ext <= 0.0:
        raise ValueError(f"interval must satisfy b > a, got [{a}, {b}]")

    leaves: set[tuple[int, int]] = {(base_lev, c) for c in range(1 << base_lev)}
    if refine_predicate is not None:
        _refine_1d_leaves(
            leaves, a_f, root_ext, refine_predicate, int(max_refine_steps)
        )
    all_boxes: set[tuple[int, int]] = set(leaves)
    for lv0, c0 in list(leaves):
        lv, c = lv0, c0
        while lv > 0:
            lv, c = lv - 1, c >> 1
            all_boxes.add((lv, c))
    ordered = sorted(all_boxes)
    nlevels, nboxes = ordered[-1][0] + 1, len(ordered)
    bid_of = {k: i for i, k in enumerate(ordered)}
    b_lev = np.asarray([lv for lv, _ in ordered], np.int32)
    b_crd = np.asarray([c for _, c in ordered], np.int32)[:, None]
    b_ext = root_ext * (0.5 ** b_lev.astype(np.float64))
    b_ctr = (a_f + (b_crd[:, 0] + 0.5) * b_ext)[None, :]
    p_ids = np.asarray(
        [-1 if lv == 0 else bid_of[(lv - 1, c >> 1)] for lv, c in ordered], np.int32
    )
    is_leaf = np.asarray([k in leaves for k in ordered], dtype=bool)
    l_ids = np.flatnonzero(is_leaf).astype(np.int32)
    nl_ids = np.flatnonzero(~is_leaf).astype(np.int32)
    all_ids = np.arange(nboxes, dtype=np.int32)

    def _ls(ids: np.ndarray) -> np.ndarray:
        ls = np.zeros(nlevels + 1, dtype=np.int32)
        if ids.size > 0:
            np.cumsum(np.bincount(b_lev[ids], minlength=nlevels), out=ls[1:])
        return ls

    l_starts = _ls(all_ids)
    xi_1d, wi_1d = leggauss(q)
    q_pts = (b_ctr[0, l_ids, None] + b_ext[l_ids, None] * (0.5 * xi_1d)).ravel()
    q_wts = (b_ext[l_ids, None] * (0.5 * wi_1d)).ravel()
    n_pts = int(q_pts.size)
    b_st, b_cnt = np.zeros(nboxes, np.int32), np.zeros(nboxes, np.int32)
    b_st[l_ids], b_cnt[l_ids] = np.arange(l_ids.size, dtype=np.int32) * q, q
    ctrs = b_ctr[0]
    touch = (
        np.abs(ctrs[:, None] - ctrs[None, :])
        <= 0.5 * (b_ext[:, None] + b_ext[None, :])
        + 1e-12 * np.minimum(b_ext[:, None], b_ext[None, :])
    )
    t1, s1 = np.nonzero(touch[np.ix_(l_ids, l_ids)])
    l2 = [
        (bid_of[(lv, ct)], bid_of[(lv, ct + off)])
        for lv, ct in ordered if lv >= 2 for off in (-3, -2, 2, 3)
        if abs(((ct + off) >> 1) - (ct >> 1)) <= 1 and (lv, ct + off) in bid_of
    ]
    ts2, ss2 = zip(*l2, strict=True) if l2 else ((), ())
    t3, s3 = np.nonzero(
        (b_lev[None, :] > b_lev[l_ids, None]) & ~touch[l_ids]
        & touch[l_ids[:, None], np.maximum(p_ids, 0)[None, :]]
    )
    nz = all_ids[1:]
    t4, s4 = np.nonzero(
        (b_lev[None, l_ids] < b_lev[nz, None]) & ~touch[np.ix_(nz, l_ids)]
        & touch[np.ix_(p_ids[nz], l_ids)]
    )
    geom = DyadicTreeGeometry1D(
        dim=1, box_centers=b_ctr, box_levels=b_lev, level_start_box_nrs=l_starts,
        root_origin=np.array([a_f]), root_extent=root_ext, box_coords=b_crd,
        leaf_box_ids=l_ids, parent_box_ids=p_ids,
    )
    ll = b_lev[l_ids]
    tplan = DyadicTraversalPlan1D(
        (l_ids[t1], l_ids[s1]),
        (np.asarray(ts2, np.int32), np.asarray(ss2, np.int32)),
        (l_ids[t3], s3.astype(np.int32)), (nz[t4], l_ids[s4]),
        n_boxes=nboxes, n_leaves=int(l_ids.size),
        leaf_level_span=int(ll.max() - ll.min()) if ll.size > 0 else 0,
    )

    def _up(arr: np.ndarray) -> Any:
        return cla.to_device(queue, np.ascontiguousarray(arr))

    pts_d, id_d = _up(q_pts), _up(np.arange(n_pts, dtype=np.int32))
    st_d, cnt_d = _up(b_st), _up(b_cnt)
    tree = DyadicTree1D(
        dimensions=1, sources_are_targets=True, root_extent=root_ext, nboxes=nboxes,
        nlevels=nlevels, nsources=n_pts, ntargets=n_pts,
        level_start_box_nrs=_up(l_starts), box_centers=_up(b_ctr),
        box_levels=_up(b_lev), box_source_starts=st_d,
        box_source_counts_nonchild=cnt_d, box_target_starts=st_d,
        box_target_counts_nonchild=cnt_d, sources=(pts_d,), targets=(pts_d,),
        user_source_ids=id_d, sorted_target_ids=id_d,
    )
    ls_l, ls_nl = _ls(l_ids), _ls(nl_ids)
    struct = {
        "level_start_source_box_nrs": ls_l, "source_boxes": l_ids,
        "level_start_source_parent_box_nrs": ls_nl, "source_parent_boxes": nl_ids,
        "level_start_target_or_target_parent_box_nrs": l_starts,
        "target_or_target_parent_boxes": all_ids,
        "level_start_target_box_nrs": ls_l, "target_boxes": l_ids,
    }
    adapter = DyadicTraversalAdapter1D(
        tree=tree, queue=queue, nlevels=nlevels, _structural_host=struct,
        **{k: _up(v) for k, v in struct.items()},
    )
    plan = NativeFMMPlan(
        traversal=adapter,  # type: ignore[arg-type]
        traversal_plan=tplan,  # type: ignore[arg-type]
        geometry=geom,  # type: ignore[arg-type]
        out_of_core=False,
    )
    return plan, q_pts, q_wts
