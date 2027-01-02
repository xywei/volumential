# SPDX-License-Identifier: MIT
"""Lightweight 1D dyadic box tree, traversal adapter, and 2-cone native plan."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.taylor_m2l.plans._upload import _up


if TYPE_CHECKING:
    import pyopencl as cl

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
        if not self.leaf_box_ids.size:
            return (0, 0)
        ll = self.box_levels[self.leaf_box_ids]
        return (int(ll.min()), int(ll.max()))
    def ensure_hierarchy(self) -> None:
        """No-op hook matching ``NativeTreeGeometry``."""

class DyadicTraversalPlan1D:
    """Lightweight 1D List-1/2/3/4 interaction-pair container."""

    def __init__(
        self, l1: tuple[np.ndarray, np.ndarray], l2: tuple[np.ndarray, np.ndarray],
        l3: tuple[np.ndarray, np.ndarray], l4: tuple[np.ndarray, np.ndarray], *,
        n_boxes: int = 0, n_leaves: int = 0, leaf_level_span: int = 0,
    ) -> None:
        """Store precomputed 1D List-1/2/3/4 ``(tgt_ids, src_ids)`` arrays."""
        self.requested_mode = self.resolved_mode = "dual_tree"
        self._lists = (l1, l2, l3, l4)
        self._nb, self._nl = int(n_boxes), int(n_leaves)
        self._span = int(leaf_level_span)
    @property
    def memory_report(self) -> Any:
        """Return a ``TraversalMemoryReport`` for this 1D dyadic plan."""
        from volumential._runtime.traversal import TraversalMemoryReport

        bs = [int(p[0].nbytes + p[1].nbytes) for p in self._lists]
        return TraversalMemoryReport(
            n_boxes=self._nb, n_leaves=self._nl, dim=1, is_2to1_balanced=True,
            max_level_jump=min(1, self._span), selected_mode="dual_tree",
            selection_reason="1D dyadic tree interaction-pair plan",
            morton_hash_bytes=0, per_case_compactor_peak_bytes=0,
            explicit_list1_csr_bytes=bs[0], explicit_list2_csr_bytes=bs[1],
            explicit_total_csr_bytes=sum(bs), vram_reduction_ratio=1.0,
            leaf_level_span=self._span, spatial_occupancy=1.0,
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
    """Device-backed 1D dyadic box tree matching ``boxtree`` fields."""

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
    leaves: set[tuple[int, int]], a_f: float, rext: float,
    pred: Callable[[float, float, int], bool], max_steps: int,
) -> None:
    def _sp(items: list[tuple[int, int]]) -> None:
        for lv, c in items:
            if (lv, c) in leaves:
                leaves.remove((lv, c))
                leaves.update(((lv + 1, 2 * c), (lv + 1, 2 * c + 1)))

    for _ in range(max_steps):
        sp = [
            (lv, c) for lv, c in sorted(leaves)
            if pred(a_f + (c + 0.5) * rext * (0.5**lv), rext * (0.5**lv), lv)
        ]
        if not sp:
            break
        _sp(sp)
        while bal := [
            (lv, c) for lv, c in sorted(leaves) if any(
                l2 > lv + 1
                and (c2 == ((c + 1) << (l2 - lv)) or c2 + 1 == (c << (l2 - lv)))
                for l2, c2 in leaves
            )
        ]:
            _sp(bal)

def build_1d_dyadic_plan(
    queue: cl.CommandQueue, *, quad_order: int = 8, level: int = 4,
    a: float = -1.0, b: float = 1.0,
    refine_predicate: Callable[[float, float, int], bool] | None = None,
    max_refine_steps: int = 4,
) -> tuple[Any, np.ndarray, np.ndarray]:
    """Build a uniform or 2:1-balanced adaptive 1D dyadic FMM plan."""
    from volumential.fmm.native_driver import NativeFMMPlan

    q, bl, a_f, rext = int(quad_order), int(level), float(a), float(b) - float(a)
    if bl < 2 or rext <= 0.0:
        raise ValueError(f"invalid 1D dyadic plan: level={level!r}, [{a}, {b}]")
    leaves: set[tuple[int, int]] = {(bl, c) for c in range(1 << bl)}
    if refine_predicate is not None:
        _refine_1d_leaves(leaves, a_f, rext, refine_predicate, int(max_refine_steps))
    boxes = set(leaves)
    for lv0, c0 in list(leaves):
        lv, c = lv0, c0
        while lv > 0:
            lv, c = lv - 1, c >> 1
            boxes.add((lv, c))
    ord_b = sorted(boxes)
    nlev, nb, bid = ord_b[-1][0] + 1, len(ord_b), {k: i for i, k in enumerate(ord_b)}
    blev = np.asarray([lv for lv, _ in ord_b], np.int32)
    bcrd = np.asarray([c for _, c in ord_b], np.int32)[:, None]
    bext = rext * (0.5 ** blev.astype(float))
    bctr = (a_f + (bcrd[:, 0] + 0.5) * bext)[None, :]
    pids = np.asarray(
        [-1 if lv == 0 else bid[(lv - 1, c >> 1)] for lv, c in ord_b], np.int32
    )
    isl = np.asarray([k in leaves for k in ord_b], bool)
    lids, nlids = np.flatnonzero(isl).astype(np.int32), np.flatnonzero(~isl).astype(
        np.int32
    )
    aids = np.arange(nb, dtype=np.int32)

    def _ls(ids: np.ndarray) -> np.ndarray:
        ls = np.zeros(nlev + 1, np.int32)
        if ids.size:
            np.cumsum(np.bincount(blev[ids], minlength=nlev), out=ls[1:])
        return ls

    l_st, (xi, wi) = _ls(aids), leggauss(q)
    qpts = (bctr[0, lids, None] + bext[lids, None] * (0.5 * xi)).ravel()
    qwts = (bext[lids, None] * (0.5 * wi)).ravel()
    bst, bcnt = np.zeros(nb, np.int32), np.zeros(nb, np.int32)
    bst[lids], bcnt[lids] = np.arange(lids.size, dtype=np.int32) * q, q
    ct = bctr[0]
    tch = np.abs(ct[:, None] - ct[None]) <= (
        0.5 * (bext[:, None] + bext[None])
        + 1e-12 * np.minimum(bext[:, None], bext[None])
    )
    t1, s1 = np.nonzero(tch[np.ix_(lids, lids)])
    l2 = [
        (bid[(lv, c)], bid[(lv, c + o)]) for lv, c in ord_b if lv >= 2
        for o in (-3, -2, 2, 3)
        if abs(((c + o) >> 1) - (c >> 1)) <= 1 and (lv, c + o) in bid
    ]
    ts2, ss2 = zip(*l2, strict=True) if l2 else ((), ())
    t3, s3 = np.nonzero(
        (blev[None] > blev[lids, None]) & ~tch[lids]
        & tch[lids[:, None], np.maximum(pids, 0)[None]]
    )
    nz = aids[1:]
    t4, s4 = np.nonzero(
        (blev[None, lids] < blev[nz, None]) & ~tch[np.ix_(nz, lids)]
        & tch[np.ix_(pids[nz], lids)]
    )
    ll, lsl, lsnl = blev[lids], _ls(lids), _ls(nlids)
    geom = DyadicTreeGeometry1D(
        dim=1, box_centers=bctr, box_levels=blev, level_start_box_nrs=l_st,
        root_origin=np.array([a_f]), root_extent=rext, box_coords=bcrd,
        leaf_box_ids=lids, parent_box_ids=pids,
    )
    tplan = DyadicTraversalPlan1D(
        (lids[t1], lids[s1]), (np.asarray(ts2, np.int32), np.asarray(ss2, np.int32)),
        (lids[t3], s3.astype(np.int32)), (nz[t4], lids[s4]), n_boxes=nb,
        n_leaves=int(lids.size),
        leaf_level_span=int(ll.max() - ll.min()) if ll.size else 0,
    )
    pd, idd = _up(queue, qpts), _up(queue, np.arange(int(qpts.size), dtype=np.int32))
    sd, cd = _up(queue, bst), _up(queue, bcnt)
    tree = DyadicTree1D(
        dimensions=1, sources_are_targets=True, root_extent=rext, nboxes=nb,
        nlevels=nlev, nsources=int(qpts.size), ntargets=int(qpts.size),
        level_start_box_nrs=_up(queue, l_st), box_centers=_up(queue, bctr),
        box_levels=_up(queue, blev), box_source_starts=sd,
        box_source_counts_nonchild=cd, box_target_starts=sd,
        box_target_counts_nonchild=cd, sources=(pd,), targets=(pd,),
        user_source_ids=idd, sorted_target_ids=idd,
    )
    st_h = {
        "level_start_source_box_nrs": lsl, "source_boxes": lids,
        "level_start_source_parent_box_nrs": lsnl, "source_parent_boxes": nlids,
        "level_start_target_or_target_parent_box_nrs": l_st,
        "target_or_target_parent_boxes": aids,
        "level_start_target_box_nrs": lsl, "target_boxes": lids,
    }
    ad = DyadicTraversalAdapter1D(
        tree=tree, queue=queue, nlevels=nlev, _structural_host=st_h,
        **{k: _up(queue, v) for k, v in st_h.items()},
    )
    return NativeFMMPlan(
        traversal=ad, traversal_plan=tplan, geometry=geom, out_of_core=False,  # type: ignore[arg-type]
    ), qpts, qwts
