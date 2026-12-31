# SPDX-License-Identifier: MIT
"""Symmetric collar plans, cross-rank schedules, and verification."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from loopty.pipeline.mpi import compute_csr_halo_plan

from volumential.fmm.distributed_mpi._octree import (
    DistributedOctreeGeometry,
    _canonical_list2_cone_tables_3d,
)
from volumential.fmm.distributed_mpi._partition import (
    MortonBrickPartition,
    _query_rank_list1_pairs,
    _query_rank_list2_pairs,
)


@dataclass(frozen=True)
class ConeCSR:
    """Compact ``int32`` CSR of List-2 pairs for one directional cone."""

    starts: np.ndarray
    sbox: np.ndarray
    cid: np.ndarray
    n_pairs: int

@dataclass(frozen=True)
class PeerCollarSchedule:
    """Deterministic symmetric send/recv schedule for a rank's remote collar."""

    rank: int
    send_peers: tuple[int, ...]
    recv_peers: tuple[int, ...]
    send_counts: Mapping[int, int]
    recv_counts: Mapping[int, int]
    send_global_indices: Mapping[int, np.ndarray]
    send_local_indices: Mapping[int, np.ndarray]
    recv_global_indices: Mapping[int, np.ndarray]
    recv_ghost_slots: Mapping[int, np.ndarray]
    tags_send: Mapping[int, int]
    tags_recv: Mapping[int, int]

    @property
    def total_send_items(self) -> int:
        """Total number of items sent across all peers."""
        return sum(int(v) for v in self.send_counts.values())

    @property
    def total_recv_items(self) -> int:
        """Total number of ghost items received across all peers."""
        return sum(int(v) for v in self.recv_counts.values())

@dataclass(frozen=True)
class LevelCollarPlan:
    """Per-level rank-local M2L plan with interior/boundary overlap split."""

    level: int
    rank: int
    owned_start: int
    owned_end: int
    collar_global_indices: np.ndarray
    collar_schedule: PeerCollarSchedule
    interior_cone_csrs: tuple[ConeCSR, ...]
    boundary_cone_csrs: tuple[ConeCSR, ...]
    interior_target_boxes: np.ndarray
    boundary_target_boxes: np.ndarray
    n_interior_pairs: int
    n_boundary_pairs: int
    loopty_csr_plan: Any | None = None

    @property
    def n_owned(self) -> int:
        """Number of owned boxes at this level."""
        return self.owned_end - self.owned_start

    @property
    def n_collar(self) -> int:
        """Number of remote ghost collar boxes received at this level."""
        return int(self.collar_global_indices.size)

@dataclass(frozen=True)
class CrossRankHierarchySchedule:
    """Cross-rank parent-child M2M/L2L boundary exchange schedule for a level."""

    child_level: int
    parent_level: int
    rank: int
    remote_parent_peers: tuple[int, ...]
    remote_parent_global_ids: Mapping[int, np.ndarray]
    remote_parent_child_local: Mapping[int, np.ndarray]
    remote_parent_child_octant: Mapping[int, np.ndarray]
    remote_child_peers: tuple[int, ...]
    remote_child_parent_global_ids: Mapping[int, np.ndarray]
    remote_child_parent_local_ids: Mapping[int, np.ndarray]
    tags_m2m_send: Mapping[int, int]
    tags_m2m_recv: Mapping[int, int]
    tags_l2l_send: Mapping[int, int]
    tags_l2l_recv: Mapping[int, int]

    @property
    def has_cross_rank_traffic(self) -> bool:
        """Return ``True`` if any parent-child edge crosses a rank boundary."""
        return bool(self.remote_parent_peers or self.remote_child_peers)

@dataclass(frozen=True)
class List1CollarPlan:
    """Per-rank List-1 near-field leaf collar schedule and pair split."""

    rank: int
    owned_leaf_start: int
    owned_leaf_end: int
    collar_global_leaves: np.ndarray
    collar_schedule: PeerCollarSchedule
    interior_target_local: np.ndarray
    interior_source_local: np.ndarray
    boundary_target_local: np.ndarray
    boundary_source_ghost: np.ndarray

    @property
    def n_interior_pairs(self) -> int:
        """Number of local ``owned -> owned`` List-1 leaf pairs."""
        return int(self.interior_target_local.size)

    @property
    def n_boundary_pairs(self) -> int:
        """Number of remote ``collar -> owned`` List-1 leaf pairs."""
        return int(self.boundary_target_local.size)

def _build_cone_csrs_from_pairs(
    n_tgt: int, t_local: np.ndarray, s_local: np.ndarray,
    tgt_coords: np.ndarray, src_coords: np.ndarray,
) -> tuple[ConeCSR, ...]:
    """Classify ``(t_local, s_local)`` List-2 pairs into 6 directional ConeCSRs."""
    n_t = int(n_tgt)
    est, ei = np.zeros(n_t + 1, np.int32), np.empty(0, np.int32)
    if t_local.size == 0 or n_t == 0:
        return tuple(ConeCSR(est, ei, ei, 0) for _ in range(6))
    _, cone_lut, cid_lut = _canonical_list2_cone_tables_3d()
    d = tgt_coords[t_local] - src_coords[s_local]
    pk = ((d[:, 0] + 3) * 7 + (d[:, 1] + 3)) * 7 + (d[:, 2] + 3)
    cones, cids, csrs = cone_lut[pk], cid_lut[pk], []
    for cid_c in range(6):
        if not np.any(m := cones == cid_c):
            csrs.append(ConeCSR(est.copy(), ei, ei, 0))
            continue
        ct = t_local[m]
        ot = np.argsort(ct, kind="stable")
        cs_s = np.ascontiguousarray(s_local[m][ot], np.int32)
        cc_s = np.ascontiguousarray(cids[m][ot], np.int32)
        st = np.zeros(n_t + 1, np.int32)
        np.cumsum(np.bincount(ct[ot], minlength=n_t), out=st[1:])
        csrs.append(ConeCSR(st, cs_s, cc_s, int(cs_s.size)))
    return tuple(csrs)

def _build_symmetric_peer_schedule(
    rank: int, owned_start: int, t_local: np.ndarray, s_global: np.ndarray,
    owner_lookup: Callable[[int], int], tag_prefix: int,
) -> tuple[np.ndarray, PeerCollarSchedule]:
    """Build deterministic symmetric send/recv collar schedules from remote pairs."""
    r = int(rank)
    if not s_global.size:
        return np.empty(0, np.int32), PeerCollarSchedule(
            r, (), (), {}, {}, {}, {}, {}, {}, {}, {}
        )
    col_g = np.unique(s_global).astype(np.int32)
    smap = {int(g): i for i, g in enumerate(col_g.tolist())}
    pof = {int(g): owner_lookup(int(g)) for g in col_g.tolist()}
    rby: dict[int, set[int]] = {}
    sby: dict[int, set[int]] = {}
    for tl, sg in zip(t_local.tolist(), s_global.tolist(), strict=True):
        rby.setdefault(pof[sg], set()).add(sg)
        sby.setdefault(pof[sg], set()).add(owned_start + tl)
    sp, rp = tuple(sorted(sby)), tuple(sorted(rby))
    sg_m = {p: np.asarray(sorted(sby[p]), np.int32) for p in sp}
    rg_m = {p: np.asarray(sorted(rby[p]), np.int32) for p in rp}
    return col_g, PeerCollarSchedule(
        r, sp, rp, {p: int(sg_m[p].size) for p in sp},
        {p: int(rg_m[p].size) for p in rp}, sg_m,
        {p: (sg_m[p] - owned_start).astype(np.int32) for p in sp}, rg_m,
        {p: np.asarray([smap[int(g)] for g in rg_m[p].tolist()], np.int32)
         for p in rp},
        {p: tag_prefix + r * 1024 + p for p in sp},
        {p: tag_prefix + p * 1024 + r for p in rp},
    )

def _build_cross_rank_hierarchy_schedule(
    partition: MortonBrickPartition, child_level: int, rank: int
) -> CrossRankHierarchySchedule:
    """Build cross-rank parent-child schedule between *child_level* and parent."""
    geom = partition.geometry
    cl, pl, r = int(child_level), int(child_level) - 1, int(rank)
    clo, chi = partition.owned_range(cl, r)
    plo, phi = partition.owned_range(pl, r)
    par_c, oct_c = geom.level_parent_pos[cl], geom.level_child_octant[cl]
    rp_m: dict[int, list[tuple[int, int, int]]] = {}
    for li, gc in enumerate(range(clo, chi)):
        pg = int(par_c[gc])
        if (po := partition.owner_of(pl, pg)) != r:
            rp_m.setdefault(po, []).append((pg, li, int(oct_c[gc])))
    rc_m: dict[int, set[int]] = {}
    if plo < phi and par_c.size:
        for gc in range(int(np.searchsorted(par_c, plo, "left")),
                        int(np.searchsorted(par_c, phi, "left"))):
            if not (clo <= gc < chi):
                rc_m.setdefault(partition.owner_of(cl, gc), set()).add(
                    int(par_c[gc])
                )
    rpp, rcp = tuple(sorted(rp_m)), tuple(sorted(rc_m))
    mb, lb = 10_000 + cl * 2048, 20_000 + cl * 2048
    rc_g = {p: np.asarray(sorted(rc_m[p]), np.int32) for p in rcp}
    return CrossRankHierarchySchedule(
        cl, pl, r, rpp,
        {p: np.asarray(sorted({e[0] for e in rp_m[p]}), np.int32) for p in rpp},
        {p: np.asarray([e[1] for e in rp_m[p]], np.int32) for p in rpp},
        {p: np.asarray([e[2] for e in rp_m[p]], np.int8) for p in rpp},
        rcp, rc_g, {p: (rc_g[p] - plo).astype(np.int32) for p in rcp},
        {p: mb + r * 64 + p for p in rpp}, {p: mb + p * 64 + r for p in rcp},
        {p: lb + r * 64 + p for p in rcp}, {p: lb + p * 64 + r for p in rpp},
    )

def _maybe_build_loopty_csr_halo(
    partition: MortonBrickPartition, level: int
) -> Any | None:
    """Build an ISL-verified ``loopty.pipeline.mpi.CSRHaloPlan`` for *level*."""
    if level < 2 or not (n_l := partition.geometry.n_boxes_at_level(level)):
        return None
    row_ptr, col_idx = [0], []
    for r in range(partition.comm_size):
        lo, hi = partition.owned_range(level, r)
        if lo >= hi:
            continue
        it, is_, bs, bt = _query_rank_list2_pairs(partition, level, r)
        rows: list[list[int]] = [[] for _ in range(hi - lo)]
        for ts, ss in ((it, lo + is_), (bt, bs)):
            for ti, si in zip(ts.tolist(), ss.tolist(), strict=True):
                rows[ti].append(si)
        for row in rows:
            col_idx.extend(sorted(row))
            row_ptr.append(len(col_idx))
    return compute_csr_halo_plan(
        n_l, partition.comm_size, row_ptr, col_idx,
        rank_splits=partition.rank_box_ranges[level],
        owner=f"volumential_fmm_L{level}",
    )

@dataclass(frozen=True)
class DistributedFMMPlan:
    """Rank-local distributed 3D FMM communication and execution plan."""

    partition: MortonBrickPartition
    rank: int
    level_plans: Mapping[int, LevelCollarPlan]
    hierarchy_schedules: Mapping[int, CrossRankHierarchySchedule]
    list1_plan: List1CollarPlan | None

    @property
    def comm_size(self) -> int:
        """Total number of MPI ranks."""
        return self.partition.comm_size

    @property
    def geometry(self) -> DistributedOctreeGeometry:
        """Underlying 3D octree geometry."""
        return self.partition.geometry

    @classmethod
    def build_for_rank(
        cls, partition: MortonBrickPartition, rank: int, *,
        include_list1: bool = True, verify_with_loopty_isl: bool = False,
    ) -> DistributedFMMPlan:
        """Construct the distributed FMM plan for a single *rank*."""
        r = int(rank)
        if not (0 <= r < partition.comm_size):
            raise ValueError(f"rank={r} out of range [0, {partition.comm_size})")
        geom, ei = partition.geometry, np.empty(0, np.int32)
        lplans: dict[int, LevelCollarPlan] = {}
        for lv in range(2, geom.nlevels):
            lo, hi = partition.owned_range(lv, r)
            n_own = hi - lo
            it, is_, bs, bt = _query_rank_list2_pairs(partition, lv, r)
            col_g, sched = _build_symmetric_peer_schedule(
                r, lo, bt, bs, lambda g, lev=lv: partition.owner_of(lev, g),
                40_000 + lv * 4096,
            )
            cl = geom.level_coords[lv]
            oc = cl[lo:hi]
            ics = _build_cone_csrs_from_pairs(n_own, it, is_, oc, oc)
            hrem = np.zeros(n_own, bool)
            if col_g.size and bt.size:
                sl = np.searchsorted(col_g, bs).astype(np.int32)
                bcs = _build_cone_csrs_from_pairs(n_own, bt, sl, oc, cl[col_g])
                hrem[bt] = True
            else:
                bcs = _build_cone_csrs_from_pairs(n_own, ei, ei, oc, oc)
            csr_p = (_maybe_build_loopty_csr_halo(partition, lv)
                     if verify_with_loopty_isl else None)
            lplans[lv] = LevelCollarPlan(
                lv, r, lo, hi, col_g, sched, ics, bcs,
                np.flatnonzero(~hrem).astype(np.int32),
                np.flatnonzero(hrem).astype(np.int32),
                sum(c.n_pairs for c in ics), sum(c.n_pairs for c in bcs), csr_p,
            )
        hier = {lv: _build_cross_rank_hierarchy_schedule(partition, lv, r)
                for lv in range(1, geom.nlevels)}
        l1: List1CollarPlan | None = None
        if include_list1:
            llo, lhi = partition.owned_leaf_range(r)
            it, is_, bt, bs = _query_rank_list1_pairs(partition, r)
            col, sc = _build_symmetric_peer_schedule(
                r, llo, bt, bs, partition.leaf_owner_of, 90_000
            )
            sl = (np.searchsorted(col, bs).astype(np.int32)
                  if col.size and bs.size else ei)
            l1 = List1CollarPlan(r, llo, lhi, col, sc, it, is_, bt, sl)
        return cls(partition, r, lplans, hier, l1)

    @classmethod
    def build_all_ranks(
        cls, partition: MortonBrickPartition, *,
        include_list1: bool = True, verify_with_loopty_isl: bool = False,
    ) -> tuple[DistributedFMMPlan, ...]:
        """Construct plans for all ranks ``0..comm_size-1`` (for testing/audit)."""
        plans = tuple(cls.build_for_rank(
            partition, r, include_list1=include_list1,
            verify_with_loopty_isl=verify_with_loopty_isl,
        ) for r in range(partition.comm_size))
        verify_symmetric_collars(plans)
        return plans

def verify_symmetric_collars(plans: Sequence[DistributedFMMPlan]) -> None:
    """Verify exact 1-to-1 send/recv index and count symmetry across all ranks."""
    if not plans or len(plans) != plans[0].comm_size:
        raise ValueError("plans must be non-empty and match comm_size")

    def _check(scheds: Sequence[PeerCollarSchedule], label: str) -> None:
        for src, s in enumerate(scheds):
            for dst in s.send_peers:
                d = scheds[dst]
                if not (src in d.recv_counts
                        and s.send_counts[dst] == d.recv_counts[src]
                        and np.array_equal(s.send_global_indices[dst],
                                           d.recv_global_indices[src])
                        and s.tags_send[dst] == d.tags_recv[src]):
                    raise ValueError(f"{label}: mismatch on {src}->{dst}")
            for peer in s.recv_peers:
                if src not in scheds[peer].send_counts:
                    raise ValueError(f"{label}: {src}<-{peer} missing send")

    for lv in sorted(plans[0].level_plans):
        _check([pl.level_plans[lv].collar_schedule for pl in plans], f"L2 L={lv}")
    if all(pl.list1_plan is not None for pl in plans):
        _check([pl.list1_plan.collar_schedule for pl in plans if pl.list1_plan],
               "L1")
    for clv in sorted(plans[0].hierarchy_schedules):
        for src, pl in enumerate(plans):
            hs = pl.hierarchy_schedules[clv]
            for dst in hs.remote_parent_peers:
                hd = plans[dst].hierarchy_schedules[clv]
                if not (src in hd.remote_child_parent_global_ids and np.array_equal(
                    hs.remote_parent_global_ids[dst],
                    hd.remote_child_parent_global_ids[src],
                )):
                    raise ValueError(f"Hierarchy L={clv}: mismatch {src}->{dst}")
