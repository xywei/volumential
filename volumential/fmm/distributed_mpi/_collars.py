# SPDX-License-Identifier: MIT
"""Symmetric collar plans, cross-rank schedules, and verification."""

from __future__ import annotations

from collections.abc import (
    Callable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from typing import Any

import numpy as np

from volumential.fmm.distributed_mpi._comm import _load_loopty_mpi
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

    starts: np.ndarray  # int32, (n_tgt + 1,)
    sbox: np.ndarray  # int32, (n_pairs,)
    cid: np.ndarray  # int32, (n_pairs,)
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
    """Cross-rank parent-child M2M/L2L boundary exchange schedule for a level.

    Empty for power-of-2 uniform trees (where every subtree below the coarse
    split is rank-local), and exact for arbitrary :math:`P` or adaptive trees.
    """

    child_level: int
    parent_level: int
    rank: int
    # Local children whose parent is owned by a remote rank
    remote_parent_peers: tuple[int, ...]
    remote_parent_global_ids: Mapping[int, np.ndarray]
    remote_parent_child_local: Mapping[int, np.ndarray]
    remote_parent_child_octant: Mapping[int, np.ndarray]
    # Owned parents that receive partial M2M from a remote child peer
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
    n_tgt: int,
    t_local: np.ndarray,
    s_local: np.ndarray,
    tgt_coords: np.ndarray,
    src_coords: np.ndarray,
) -> tuple[ConeCSR, ...]:
    """Classify ``(t_local, s_local)`` List-2 pairs into 6 directional ConeCSRs."""
    n_t = int(n_tgt)
    empty_st = np.zeros(n_t + 1, dtype=np.int32)
    empty_i = np.empty(0, dtype=np.int32)
    if t_local.size == 0 or n_t == 0:
        return tuple(ConeCSR(empty_st, empty_i, empty_i, 0) for _ in range(6))

    _, cone_lut, cid_lut = _canonical_list2_cone_tables_3d()
    diff = tgt_coords[t_local] - src_coords[s_local]
    packed = ((diff[:, 0] + 3) * 7 + (diff[:, 1] + 3)) * 7 + (diff[:, 2] + 3)
    cones = cone_lut[packed]
    cids = cid_lut[packed]

    csrs: list[ConeCSR] = []
    for cone_id in range(6):
        mask = cones == cone_id
        if not bool(np.any(mask)):
            csrs.append(ConeCSR(empty_st.copy(), empty_i, empty_i, 0))
            continue
        ct = t_local[mask]
        cs = s_local[mask]
        cc = cids[mask]
        ord_t = np.argsort(ct, kind="stable")
        ct_s = ct[ord_t]
        cs_s = np.ascontiguousarray(cs[ord_t], dtype=np.int32)
        cc_s = np.ascontiguousarray(cc[ord_t], dtype=np.int32)
        cnts = np.bincount(ct_s, minlength=n_t)
        starts = np.zeros(n_t + 1, dtype=np.int32)
        np.cumsum(cnts, out=starts[1:])
        csrs.append(
            ConeCSR(starts=starts, sbox=cs_s, cid=cc_s, n_pairs=int(cs_s.size))
        )
    return tuple(csrs)

def _build_symmetric_peer_schedule(
    *,
    rank: int,
    owned_start: int,
    remote_pairs_t_local: np.ndarray,
    remote_pairs_s_global: np.ndarray,
    owner_lookup: Callable[[int], int],
    tag_prefix: int,
) -> tuple[np.ndarray, PeerCollarSchedule]:
    """Build deterministic symmetric send/recv collar schedules from remote pairs.

    Exploits the exact symmetry of both List-2 and List-1 interaction graphs
    (``(t, s) in E <=> (s, t) in E``): every remote pair ``(t_local, s_global)``
    simultaneously identifies:

    - ``s_global`` as an item *rank* must receive from ``peer = owner(s_global)``,
    - ``owned_start + t_local`` as an item *rank* must send to ``peer``.

    Sorting both per-peer index lists in ascending global index guarantees
    exact 1-to-1 buffer alignment across ranks with zero all-to-all metadata
    exchange.
    """
    r = int(rank)
    if remote_pairs_s_global.size == 0:
        empty_i = np.empty(0, dtype=np.int32)
        sched = PeerCollarSchedule(
            rank=r,
            send_peers=(),
            recv_peers=(),
            send_counts={},
            recv_counts={},
            send_global_indices={},
            send_local_indices={},
            recv_global_indices={},
            recv_ghost_slots={},
            tags_send={},
            tags_recv={},
        )
        return empty_i, sched

    collar_globals = np.unique(remote_pairs_s_global).astype(np.int32)
    slot_map = {int(g): idx for idx, g in enumerate(collar_globals.tolist())}

    recv_by_peer: dict[int, set[int]] = {}
    send_by_peer: dict[int, set[int]] = {}
    # Cache peer lookup per unique remote box
    peer_of_box: dict[int, int] = {
        int(g): owner_lookup(int(g)) for g in collar_globals.tolist()
    }
    for t_loc, s_glob in zip(
        remote_pairs_t_local.tolist(), remote_pairs_s_global.tolist(), strict=True
    ):
        peer = peer_of_box[s_glob]
        recv_by_peer.setdefault(peer, set()).add(s_glob)
        send_by_peer.setdefault(peer, set()).add(owned_start + t_loc)

    send_peers = tuple(sorted(send_by_peer))
    recv_peers = tuple(sorted(recv_by_peer))

    send_counts: dict[int, int] = {}
    recv_counts: dict[int, int] = {}
    send_globals: dict[int, np.ndarray] = {}
    send_locals: dict[int, np.ndarray] = {}
    recv_globals: dict[int, np.ndarray] = {}
    recv_slots: dict[int, np.ndarray] = {}
    tags_send: dict[int, int] = {}
    tags_recv: dict[int, int] = {}

    for peer in send_peers:
        arr_g = np.asarray(sorted(send_by_peer[peer]), dtype=np.int32)
        send_globals[peer] = arr_g
        send_locals[peer] = (arr_g - owned_start).astype(np.int32)
        send_counts[peer] = int(arr_g.size)
        # Unique deterministic tag per (tag_prefix, src_rank, dst_rank)
        tags_send[peer] = tag_prefix + r * 1024 + peer

    for peer in recv_peers:
        arr_g = np.asarray(sorted(recv_by_peer[peer]), dtype=np.int32)
        recv_globals[peer] = arr_g
        recv_slots[peer] = np.asarray(
            [slot_map[int(g)] for g in arr_g.tolist()], dtype=np.int32
        )
        recv_counts[peer] = int(arr_g.size)
        tags_recv[peer] = tag_prefix + peer * 1024 + r

    sched = PeerCollarSchedule(
        rank=r,
        send_peers=send_peers,
        recv_peers=recv_peers,
        send_counts=send_counts,
        recv_counts=recv_counts,
        send_global_indices=send_globals,
        send_local_indices=send_locals,
        recv_global_indices=recv_globals,
        recv_ghost_slots=recv_slots,
        tags_send=tags_send,
        tags_recv=tags_recv,
    )
    return collar_globals, sched

def _build_cross_rank_hierarchy_schedule(
    partition: MortonBrickPartition, child_level: int, rank: int
) -> CrossRankHierarchySchedule:
    """Build cross-rank parent-child schedule between *child_level* and parent."""
    geom = partition.geometry
    c_lev = int(child_level)
    p_lev = c_lev - 1
    r = int(rank)

    c_lo, c_hi = partition.owned_range(c_lev, r)
    p_lo, p_hi = partition.owned_range(p_lev, r)
    parents_c = geom.level_parent_pos[c_lev]
    octs_c = geom.level_child_octant[c_lev]

    # 1. Owned children on rank r whose parent is owned by a remote peer q != r
    rp_map: dict[int, list[tuple[int, int, int]]] = {}
    for loc_i, g_c in enumerate(range(c_lo, c_hi)):
        p_glob = int(parents_c[g_c])
        p_owner = partition.owner_of(p_lev, p_glob)
        if p_owner != r:
            rp_map.setdefault(p_owner, []).append(
                (p_glob, loc_i, int(octs_c[g_c]))
            )

    remote_parent_peers = tuple(sorted(rp_map))
    rp_p_gids: dict[int, np.ndarray] = {}
    rp_c_loc: dict[int, np.ndarray] = {}
    rp_c_oct: dict[int, np.ndarray] = {}
    tags_m2m_send: dict[int, int] = {}
    tags_l2l_recv: dict[int, int] = {}
    m2m_base = 10_000 + c_lev * 2048
    l2l_base = 20_000 + c_lev * 2048

    for peer in remote_parent_peers:
        entries = rp_map[peer]
        unique_ps = sorted({e[0] for e in entries})
        rp_p_gids[peer] = np.asarray(unique_ps, dtype=np.int32)
        rp_c_loc[peer] = np.asarray([e[1] for e in entries], dtype=np.int32)
        rp_c_oct[peer] = np.asarray([e[2] for e in entries], dtype=np.int8)
        tags_m2m_send[peer] = m2m_base + r * 64 + peer
        tags_l2l_recv[peer] = l2l_base + peer * 64 + r

    # 2. Owned parents on rank r that have remote children on some peer q != r
    #    Because child ranges are contiguous and parents_c is monotone, only
    #    children whose parent lies in [p_lo, p_hi) can contribute!
    rc_map: dict[int, set[int]] = {}
    if p_lo < p_hi and parents_c.size > 0:
        c_start = int(np.searchsorted(parents_c, p_lo, side="left"))
        c_end = int(np.searchsorted(parents_c, p_hi, side="left"))
        for g_c in range(c_start, c_end):
            if c_lo <= g_c < c_hi:
                continue
            c_owner = partition.owner_of(c_lev, g_c)
            rc_map.setdefault(c_owner, set()).add(int(parents_c[g_c]))

    remote_child_peers = tuple(sorted(rc_map))
    rc_p_gids: dict[int, np.ndarray] = {}
    rc_p_lids: dict[int, np.ndarray] = {}
    tags_m2m_recv: dict[int, int] = {}
    tags_l2l_send: dict[int, int] = {}

    for peer in remote_child_peers:
        p_arr = np.asarray(sorted(rc_map[peer]), dtype=np.int32)
        rc_p_gids[peer] = p_arr
        rc_p_lids[peer] = (p_arr - p_lo).astype(np.int32)
        tags_m2m_recv[peer] = m2m_base + peer * 64 + r
        tags_l2l_send[peer] = l2l_base + r * 64 + peer

    return CrossRankHierarchySchedule(
        child_level=c_lev,
        parent_level=p_lev,
        rank=r,
        remote_parent_peers=remote_parent_peers,
        remote_parent_global_ids=rp_p_gids,
        remote_parent_child_local=rp_c_loc,
        remote_parent_child_octant=rp_c_oct,
        remote_child_peers=remote_child_peers,
        remote_child_parent_global_ids=rc_p_gids,
        remote_child_parent_local_ids=rc_p_lids,
        tags_m2m_send=tags_m2m_send,
        tags_m2m_recv=tags_m2m_recv,
        tags_l2l_send=tags_l2l_send,
        tags_l2l_recv=tags_l2l_recv,
    )

def _maybe_build_loopty_csr_halo(
    partition: MortonBrickPartition, level: int
) -> Any | None:
    """Optionally build an ISL-verified ``loopty.pipeline.mpi.CSRHaloPlan``."""
    lm = _load_loopty_mpi()
    if lm is None or not hasattr(lm, "compute_csr_halo_plan"):
        return None
    geom = partition.geometry
    n_l = geom.n_boxes_at_level(level)
    if level < 2 or n_l == 0:
        return None
    # Assemble compact global CSR for ISL verification (used for small/medium trees)
    row_ptr = [0]
    col_idx: list[int] = []
    for r in range(partition.comm_size):
        lo, hi = partition.owned_range(level, r)
        n_own = hi - lo
        if n_own == 0:
            continue
        int_t, int_s, bnd_s, bnd_t = _query_rank_list2_pairs(partition, level, r)
        rows: list[list[int]] = [[] for _ in range(n_own)]
        for t_i, s_i in zip(int_t.tolist(), int_s.tolist(), strict=True):
            rows[t_i].append(lo + s_i)
        for t_i, s_g in zip(bnd_t.tolist(), bnd_s.tolist(), strict=True):
            rows[t_i].append(s_g)
        for row in rows:
            row.sort()
            col_idx.extend(row)
            row_ptr.append(len(col_idx))
    return lm.compute_csr_halo_plan(
        n_l,
        partition.comm_size,
        row_ptr,
        col_idx,
        rank_splits=partition.rank_box_ranges[level],
        owner=f"volumential_fmm_L{level}",
    )

@dataclass(frozen=True)
class DistributedFMMPlan:
    """Rank-local distributed 3D FMM communication and execution plan.

    Stores only the local rank's owned ranges, deterministic symmetric
    List-2 and List-1 collar schedules, interior/boundary 6-cone CSR splits,
    and cross-rank hierarchy schedules—never replicating full-tree
    interaction lists across ranks.
    """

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
        cls,
        partition: MortonBrickPartition,
        rank: int,
        *,
        include_list1: bool = True,
        verify_with_loopty_isl: bool = False,
    ) -> DistributedFMMPlan:
        """Construct the distributed FMM plan for a single *rank*."""
        r = int(rank)
        if r < 0 or r >= partition.comm_size:
            raise ValueError(
                f"rank={r} out of valid range [0, {partition.comm_size})"
            )
        geom = partition.geometry
        level_plans: dict[int, LevelCollarPlan] = {}
        hier_scheds: dict[int, CrossRankHierarchySchedule] = {}

        for lev in range(2, geom.nlevels):
            lo, hi = partition.owned_range(lev, r)
            n_own = hi - lo
            int_t, int_s, bnd_s_glob, bnd_t = _query_rank_list2_pairs(
                partition, lev, r
            )
            collar_globals, collar_sched = _build_symmetric_peer_schedule(
                rank=r,
                owned_start=lo,
                remote_pairs_t_local=bnd_t,
                remote_pairs_s_global=bnd_s_glob,
                owner_lookup=lambda g, lv=lev: partition.owner_of(lv, g),
                tag_prefix=40_000 + lev * 4096,
            )

            coords_l = geom.level_coords[lev]
            own_coords = coords_l[lo:hi]
            int_csrs = _build_cone_csrs_from_pairs(
                n_own, int_t, int_s, own_coords, own_coords
            )

            if collar_globals.size > 0 and bnd_t.size > 0:
                slot_idx = np.searchsorted(collar_globals, bnd_s_glob).astype(
                    np.int32
                )
                collar_coords = coords_l[collar_globals]
                bnd_csrs = _build_cone_csrs_from_pairs(
                    n_own, bnd_t, slot_idx, own_coords, collar_coords
                )
                has_remote = np.zeros(n_own, dtype=bool)
                has_remote[bnd_t] = True
            else:
                bnd_csrs = _build_cone_csrs_from_pairs(
                    n_own,
                    np.empty(0, dtype=np.int32),
                    np.empty(0, dtype=np.int32),
                    own_coords,
                    np.empty((0, 3), dtype=np.int64),
                )
                has_remote = np.zeros(n_own, dtype=bool)

            int_targets = np.flatnonzero(~has_remote).astype(np.int32)
            bnd_targets = np.flatnonzero(has_remote).astype(np.int32)

            loopty_csr = (
                _maybe_build_loopty_csr_halo(partition, lev)
                if verify_with_loopty_isl
                else None
            )

            level_plans[lev] = LevelCollarPlan(
                level=lev,
                rank=r,
                owned_start=lo,
                owned_end=hi,
                collar_global_indices=collar_globals,
                collar_schedule=collar_sched,
                interior_cone_csrs=int_csrs,
                boundary_cone_csrs=bnd_csrs,
                interior_target_boxes=int_targets,
                boundary_target_boxes=bnd_targets,
                n_interior_pairs=sum(c.n_pairs for c in int_csrs),
                n_boundary_pairs=sum(c.n_pairs for c in bnd_csrs),
                loopty_csr_plan=loopty_csr,
            )

        for c_lev in range(1, geom.nlevels):
            hier_scheds[c_lev] = _build_cross_rank_hierarchy_schedule(
                partition, c_lev, r
            )

        list1_plan: List1CollarPlan | None = None
        if include_list1:
            lf_lo, lf_hi = partition.owned_leaf_range(r)
            l1_it, l1_is, l1_bt, l1_bs_glob = _query_rank_list1_pairs(
                partition, r
            )
            l1_collar, l1_sched = _build_symmetric_peer_schedule(
                rank=r,
                owned_start=lf_lo,
                remote_pairs_t_local=l1_bt,
                remote_pairs_s_global=l1_bs_glob,
                owner_lookup=partition.leaf_owner_of,
                tag_prefix=90_000,
            )
            if l1_collar.size > 0 and l1_bs_glob.size > 0:
                l1_bs_slot = np.searchsorted(l1_collar, l1_bs_glob).astype(
                    np.int32
                )
            else:
                l1_bs_slot = np.empty(0, dtype=np.int32)
            list1_plan = List1CollarPlan(
                rank=r,
                owned_leaf_start=lf_lo,
                owned_leaf_end=lf_hi,
                collar_global_leaves=l1_collar,
                collar_schedule=l1_sched,
                interior_target_local=l1_it,
                interior_source_local=l1_is,
                boundary_target_local=l1_bt,
                boundary_source_ghost=l1_bs_slot,
            )

        return cls(
            partition=partition,
            rank=r,
            level_plans=level_plans,
            hierarchy_schedules=hier_scheds,
            list1_plan=list1_plan,
        )

    @classmethod
    def build_all_ranks(
        cls,
        partition: MortonBrickPartition,
        *,
        include_list1: bool = True,
        verify_with_loopty_isl: bool = False,
    ) -> tuple[DistributedFMMPlan, ...]:
        """Construct plans for all ranks ``0..comm_size-1`` (for testing/audit)."""
        plans = tuple(
            cls.build_for_rank(
                partition,
                r,
                include_list1=include_list1,
                verify_with_loopty_isl=verify_with_loopty_isl,
            )
            for r in range(partition.comm_size)
        )
        verify_symmetric_collars(plans)
        return plans

def verify_symmetric_collars(plans: Sequence[DistributedFMMPlan]) -> None:
    """Verify exact 1-to-1 send/recv index and count symmetry across all ranks."""
    if not plans:
        raise ValueError("plans must be non-empty")
    p = plans[0].comm_size
    if len(plans) != p:
        raise ValueError(f"expected {p} rank plans, got {len(plans)}")

    def _check_sched(
        scheds: Sequence[PeerCollarSchedule], label: str
    ) -> None:
        for src in range(p):
            s_sc = scheds[src]
            for dst in s_sc.send_peers:
                d_sc = scheds[dst]
                if src not in d_sc.recv_counts:
                    raise ValueError(
                        f"{label}: rank {src} sends to {dst}, but {dst} "
                        "has no matching recv"
                    )
                if s_sc.send_counts[dst] != d_sc.recv_counts[src]:
                    raise ValueError(
                        f"{label}: count mismatch {src}->{dst}: "
                        f"send={s_sc.send_counts[dst]} != "
                        f"recv={d_sc.recv_counts[src]}"
                    )
                if not np.array_equal(
                    s_sc.send_global_indices[dst],
                    d_sc.recv_global_indices[src],
                ):
                    raise ValueError(
                        f"{label}: global index mismatch on {src}->{dst}"
                    )
                if s_sc.tags_send[dst] != d_sc.tags_recv[src]:
                    raise ValueError(
                        f"{label}: MPI tag mismatch on {src}->{dst}"
                    )
            for src_peer in s_sc.recv_peers:
                if src not in scheds[src_peer].send_counts:
                    raise ValueError(
                        f"{label}: rank {src} expects recv from {src_peer}, "
                        "but no matching send exists"
                    )

    for lev in sorted(plans[0].level_plans):
        _check_sched(
            [pl.level_plans[lev].collar_schedule for pl in plans],
            label=f"List-2 L={lev}",
        )

    if all(pl.list1_plan is not None for pl in plans):
        _check_sched(
            [pl.list1_plan.collar_schedule for pl in plans if pl.list1_plan],
            label="List-1",
        )

    for c_lev in sorted(plans[0].hierarchy_schedules):
        for src in range(p):
            hs = plans[src].hierarchy_schedules[c_lev]
            for dst in hs.remote_parent_peers:
                hd = plans[dst].hierarchy_schedules[c_lev]
                if src not in hd.remote_child_parent_global_ids:
                    raise ValueError(
                        f"Hierarchy L={c_lev}: rank {src} sends M2M to {dst}, "
                        "but no matching recv exists"
                    )
                if not np.array_equal(
                    hs.remote_parent_global_ids[dst],
                    hd.remote_child_parent_global_ids[src],
                ):
                    raise ValueError(
                        f"Hierarchy L={c_lev}: parent ID mismatch {src}->{dst}"
                    )
