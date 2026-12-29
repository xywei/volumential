# SPDX-License-Identifier: MIT
"""Overlapped multi-node DistributedFarFieldMPI engine and stats."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from volumential.fmm.distributed_mpi._collars import DistributedFMMPlan
from volumential.fmm.distributed_mpi._comm import (
    DistributedEngineKind,
    DistributedKernelType,
    MPICommAdapter,
    _LooptyCommBridge,
    auto_mpi_comm,
)
from volumential.fmm.distributed_mpi._operators import _DistributedLevelOperators


@dataclass(frozen=True)
class DistributedFMMStats:
    """Per-rank timing, message traffic, and overlap telemetry for 3D MPI FMM."""

    rank: int
    comm_size: int
    engine_kind: str
    kernel_type: str
    overlap_enabled: bool
    used_loopty_mpi: bool
    n_owned_leaves: int
    n_owned_boxes: int
    n_list2_collar_boxes: int
    n_list1_collar_leaves: int
    n_interior_m2l_pairs: int
    n_boundary_m2l_pairs: int
    t_p2m: float
    t_m2m: float
    t_m2l_pack: float
    t_m2l_comm_post: float
    t_m2l_interior: float
    t_m2l_wait: float
    t_m2l_unpack: float
    t_m2l_boundary: float
    t_l2l: float
    t_l2p: float
    t_total: float
    bytes_sent: int
    bytes_recv: int
    overlap_ratio: float

@dataclass(frozen=True)
class DistributedFMMResult:
    """Output potentials and telemetry from one rank of a distributed FMM run."""

    local_potentials: np.ndarray
    stats: DistributedFMMStats

def _compute_overlap_ratio(
    t_interior: float, t_wait: float, bytes_sent: int, bytes_recv: int
) -> float:
    """Fraction of M2L communication window hidden behind interior M2L compute."""
    if bytes_sent + bytes_recv <= 0:
        return 0.0
    denom = float(t_interior) + float(t_wait)
    if denom <= 0.0:
        return 0.0
    return min(1.0, max(0.0, float(t_interior) / denom))

class DistributedFarFieldMPI:
    """Multi-node distributed 3D FMM far-field solver with M2L comm overlap.

    Drives:
      1. Local upward ``P2M`` on owned leaves + bottom-up ``M2M`` on owned
         subtrees (with exact cross-rank parent-child boundary reductions when
         a parent spans ranks).
      2. Per-level non-blocking List-2 multipole collar exchange
         (``irecv`` / ``isend`` via :class:`MPICommAdapter`) **overlapped**
         with interior ``owned -> owned`` 6-cone M2L, followed by ``waitall``
         and boundary ``collar -> owned`` 6-cone M2L.
      3. Top-down ``L2L`` (with cross-rank parent-to-child scatters if needed)
         and local ``L2P`` on owned leaves.

    Note
    ----
    On uniform octrees this evaluates the complete far-field potential. On
    2:1-balanced adaptive octrees this evaluates all same-level List-2 M2L
    and cross-rank M2M/L2L interactions; cross-level List-3 (``M2P``) and
    List-4 (``P2L``) adaptive interactions are handled separately.
    """

    def __init__(
        self,
        plan: DistributedFMMPlan,
        *,
        quad_order: int = 2,
        order: int = 6,
        tol: float = 1e-6,
        kernel_type: DistributedKernelType = "laplace",
        kappa: float = 0.0,
        helmholtz_k: float = 0.0,
        engine_kind: DistributedEngineKind = "auto",
        use_native_c: bool = False,
    ) -> None:
        self.plan = plan
        self.quad_order = int(quad_order)
        self.order = int(order)
        self.tol = float(tol)
        self.kernel_type: DistributedKernelType = str(kernel_type).lower()  # type: ignore[assignment]
        param = (
            float(helmholtz_k)
            if self.kernel_type == "helmholtz"
            else (float(kappa) if self.kernel_type == "yukawa" else 0.0)
        )
        self.param = param
        self._ops = _DistributedLevelOperators(
            engine_kind=engine_kind,
            kernel_type=self.kernel_type,
            param=param,
            order=self.order,
            tol=self.tol,
            root_extent=plan.geometry.root_extent,
            quad_order=self.quad_order,
            use_native_c=use_native_c,
        )

    @property
    def engine_kind(self) -> str:
        """Resolved translation engine identifier."""
        return self._ops.engine_kind

    @property
    def dtype(self) -> np.dtype[Any]:
        """Expansion and potential scalar dtype (``float64`` or ``complex128``)."""
        return self._ops.dtype

    @property
    def n_modes(self) -> int:
        """Number of multipole/local expansion modes per box."""
        return self._ops.n_modes

    def prebuild_operators(self) -> None:
        """Warm all per-level P2M/M2M/M2L/L2L/L2P operator caches before timing."""
        geom = self.plan.geometry
        for lev in range(geom.nlevels):
            if np.any(geom.leaf_levels == lev):
                self._ops.get_p2m_l2p(lev)
            if lev >= 1:
                self._ops._get_m2m_data(lev)
            if lev >= 2:
                if self._ops._ooc_ops is not None:
                    if self._ops.engine_kind == "exp_m2l":
                        self._ops._ooc_ops._get_exp_m2l_host_ops(lev)
                    else:
                        self._ops._ooc_ops._get_taylor_m2l_host_ops(lev)
                else:
                    self._ops._get_svd_bundle(lev)

    def _upward_m2m_level(
        self,
        comm: MPICommAdapter,
        child_level: int,
        mp_child: np.ndarray,
        mp_parent: np.ndarray,
        tag_offset: int,
    ) -> tuple[int, int]:
        """Accumulate M2M from *child_level* into *child_level - 1* across ranks."""
        part = self.plan.partition
        geom = part.geometry
        r = self.plan.rank
        p_lev = child_level - 1
        c_lo, c_hi = part.owned_range(child_level, r)
        p_lo, p_hi = part.owned_range(p_lev, r)
        h_sched = self.plan.hierarchy_schedules[child_level]

        bytes_sent = 0
        bytes_recv = 0

        # Fast path: uniform level with complete 8-child Morton blocks & no splits
        if (
            geom.is_uniform
            and not h_sched.has_cross_rank_traffic
            and (c_hi - c_lo) == 8 * (p_hi - p_lo)
            and (c_lo % 8 == 0)
        ):
            if p_hi > p_lo:
                mp_parent += self._ops.apply_m2m_complete_morton(
                    mp_child, child_level
                )
            return 0, 0

        # General path (adaptive trees or non-power-of-2 rank boundaries)
        parents_c = geom.level_parent_pos[child_level]
        octs_c = geom.level_child_octant[child_level]

        # 1. Local children whose parent is owned locally
        if c_hi > c_lo:
            owned_parents_c = parents_c[c_lo:c_hi]
            is_local_p = (owned_parents_c >= p_lo) & (owned_parents_c < p_hi)
            loc_idx = np.flatnonzero(is_local_p)
            if loc_idx.size > 0:
                contrib = self._ops.apply_m2m_octant_batch(
                    mp_child[loc_idx],
                    octs_c[c_lo + loc_idx],
                    child_level,
                )
                p_dest = owned_parents_c[loc_idx] - p_lo
                np.add.at(mp_parent, p_dest, contrib)

        # 2. Cross-rank boundary parent contributions (non-blocking)
        if not h_sched.has_cross_rank_traffic:
            return 0, 0

        send_map: dict[int, np.ndarray] = {}
        recv_map: dict[int, np.ndarray] = {}
        tag_send: dict[int, int] = {}
        tag_recv: dict[int, int] = {}

        for peer in h_sched.remote_parent_peers:
            p_gids = h_sched.remote_parent_global_ids[peer]
            c_loc = h_sched.remote_parent_child_local[peer]
            c_oct = h_sched.remote_parent_child_octant[peer]
            contrib = self._ops.apply_m2m_octant_batch(
                mp_child[c_loc], c_oct, child_level
            )
            p_of_c = parents_c[c_lo + c_loc]
            slot = np.searchsorted(p_gids, p_of_c)
            sbuf = np.zeros((p_gids.size, self.n_modes), dtype=self.dtype)
            np.add.at(sbuf, slot, contrib)
            send_map[peer] = sbuf
            tag_send[peer] = tag_offset + h_sched.tags_m2m_send[peer]
            bytes_sent += int(sbuf.nbytes)

        for peer in h_sched.remote_child_peers:
            n_p = int(h_sched.remote_child_parent_global_ids[peer].size)
            rbuf = np.empty((n_p, self.n_modes), dtype=self.dtype)
            recv_map[peer] = rbuf
            tag_recv[peer] = tag_offset + h_sched.tags_m2m_recv[peer]
            bytes_recv += int(rbuf.nbytes)

        reqs = comm.neighbor_alltoallv(
            send_map,
            recv_map,
            tag_map_send=tag_send,
            tag_map_recv=tag_recv,
        )
        comm.waitall(reqs)

        for peer in h_sched.remote_child_peers:
            p_lids = h_sched.remote_child_parent_local_ids[peer]
            mp_parent[p_lids] += recv_map[peer]

        return bytes_sent, bytes_recv

    def _downward_l2l_level(
        self,
        comm: MPICommAdapter,
        child_level: int,
        loc_parent: np.ndarray,
        loc_child: np.ndarray,
        tag_offset: int,
    ) -> tuple[int, int]:
        """Propagate L2L from *child_level - 1* into *child_level* across ranks."""
        part = self.plan.partition
        geom = part.geometry
        r = self.plan.rank
        p_lev = child_level - 1
        c_lo, c_hi = part.owned_range(child_level, r)
        p_lo, p_hi = part.owned_range(p_lev, r)
        h_sched = self.plan.hierarchy_schedules[child_level]

        bytes_sent = 0
        bytes_recv = 0

        if (
            geom.is_uniform
            and not h_sched.has_cross_rank_traffic
            and (c_hi - c_lo) == 8 * (p_hi - p_lo)
            and (c_lo % 8 == 0)
        ):
            if p_hi > p_lo:
                loc_child += self._ops.apply_l2l_complete_morton(
                    loc_parent, child_level
                )
            return 0, 0

        parents_c = geom.level_parent_pos[child_level]
        octs_c = geom.level_child_octant[child_level]

        # Post cross-rank parent-local receives/sends before local L2L
        send_map: dict[int, np.ndarray] = {}
        recv_map: dict[int, np.ndarray] = {}
        tag_send: dict[int, int] = {}
        tag_recv: dict[int, int] = {}

        if h_sched.has_cross_rank_traffic:
            for peer in h_sched.remote_child_peers:
                p_lids = h_sched.remote_child_parent_local_ids[peer]
                sbuf = np.ascontiguousarray(loc_parent[p_lids])
                send_map[peer] = sbuf
                tag_send[peer] = tag_offset + h_sched.tags_l2l_send[peer]
                bytes_sent += int(sbuf.nbytes)
            for peer in h_sched.remote_parent_peers:
                n_p = int(h_sched.remote_parent_global_ids[peer].size)
                rbuf = np.empty((n_p, self.n_modes), dtype=self.dtype)
                recv_map[peer] = rbuf
                tag_recv[peer] = tag_offset + h_sched.tags_l2l_recv[peer]
                bytes_recv += int(rbuf.nbytes)
            reqs = comm.neighbor_alltoallv(
                send_map,
                recv_map,
                tag_map_send=tag_send,
                tag_map_recv=tag_recv,
            )
        else:
            reqs = []

        # Local owned children whose parent is owned locally
        if c_hi > c_lo:
            owned_parents_c = parents_c[c_lo:c_hi]
            is_local_p = (owned_parents_c >= p_lo) & (owned_parents_c < p_hi)
            loc_idx = np.flatnonzero(is_local_p)
            if loc_idx.size > 0:
                p_src = owned_parents_c[loc_idx] - p_lo
                loc_child[loc_idx] += self._ops.apply_l2l_octant_batch(
                    loc_parent[p_src],
                    octs_c[c_lo + loc_idx],
                    child_level,
                )

        if reqs:
            comm.waitall(reqs)
            for peer in h_sched.remote_parent_peers:
                p_gids = h_sched.remote_parent_global_ids[peer]
                c_loc = h_sched.remote_parent_child_local[peer]
                c_oct = h_sched.remote_parent_child_octant[peer]
                p_of_c = parents_c[c_lo + c_loc]
                slot = np.searchsorted(p_gids, p_of_c)
                loc_child[c_loc] += self._ops.apply_l2l_octant_batch(
                    recv_map[peer][slot], c_oct, child_level
                )

        return bytes_sent, bytes_recv

    def exchange_list1_collar(
        self,
        comm: Any,
        local_leaf_values: np.ndarray,
        *,
        tag_base: int = 80_000,
    ) -> tuple[np.ndarray, int, int]:
        """Exchange remote List-1 ghost leaf values using non-blocking MPI.

        Returns ``(collar_values, bytes_sent, bytes_recv)`` where
        ``collar_values`` has leading dimension ``len(collar_global_leaves)``
        aligned with ``plan.list1_plan.collar_global_leaves``.
        """
        if self.plan.list1_plan is None:
            raise ValueError(
                "List-1 collar plan not built; pass include_list1=True"
            )
        adapter = auto_mpi_comm(comm)
        l1 = self.plan.list1_plan
        arr = np.ascontiguousarray(local_leaf_values)
        n_own = l1.owned_leaf_end - l1.owned_leaf_start
        if arr.shape[0] != n_own:
            raise ValueError(
                f"rank {self.plan.rank}: local_leaf_values has {arr.shape[0]} "
                f"leaves, expected {n_own}"
            )
        tail = arr.shape[1:]
        sched = l1.collar_schedule
        send_map: dict[int, np.ndarray] = {}
        recv_map: dict[int, np.ndarray] = {}
        tag_send: dict[int, int] = {}
        tag_recv: dict[int, int] = {}
        bytes_sent = 0
        bytes_recv = 0

        for peer in sched.send_peers:
            sbuf = np.ascontiguousarray(arr[sched.send_local_indices[peer]])
            send_map[peer] = sbuf
            tag_send[peer] = tag_base + sched.tags_send[peer]
            bytes_sent += int(sbuf.nbytes)
        for peer in sched.recv_peers:
            rbuf = np.empty((sched.recv_counts[peer], *tail), dtype=arr.dtype)
            recv_map[peer] = rbuf
            tag_recv[peer] = tag_base + sched.tags_recv[peer]
            bytes_recv += int(rbuf.nbytes)

        reqs = adapter.neighbor_alltoallv(
            send_map,
            recv_map,
            tag_map_send=tag_send,
            tag_map_recv=tag_recv,
        )
        adapter.waitall(reqs)

        collar = np.empty((l1.collar_global_leaves.size, *tail), dtype=arr.dtype)
        for peer in sched.recv_peers:
            collar[sched.recv_ghost_slots[peer]] = recv_map[peer]
        return collar, bytes_sent, bytes_recv

    def evaluate(
        self,
        comm: Any,
        local_leaf_weights: np.ndarray,
        *,
        overlap: bool = True,
        tag_base: int = 0,
    ) -> DistributedFMMResult:
        """Evaluate the distributed 3D FMM far-field potential on ``comm.rank``.

        Parameters
        ----------
        comm
            An :class:`MPICommAdapter`, ``loopty.pipeline.mpi.MPICommAdapter``,
            ``mpi4py.MPI.Comm``, or ``None`` (auto-detected).
        local_leaf_weights
            Array of shape ``(n_owned_leaves, quad_order**3)`` containing
            quadrature-weighted source densities on this rank's owned leaves in
            global Morton leaf order.
        overlap
            When ``True`` (default), overlaps local interior M2L computation
            (``owned -> owned``) with non-blocking ``irecv`` / ``isend`` of
            remote List-2 collars. Setting ``False`` waits for collars before
            running interior + boundary M2L (useful for overlap ablation).
        tag_base
            Optional base offset added to deterministic MPI message tags.
        """
        t_total0 = time.perf_counter()
        adapter = auto_mpi_comm(comm)
        part = self.plan.partition
        geom = part.geometry
        r = self.plan.rank
        if adapter.rank != r or adapter.size != part.comm_size:
            raise ValueError(
                f"comm (rank={adapter.rank}, size={adapter.size}) does not match "
                f"plan (rank={r}, size={part.comm_size})"
            )

        lf_lo, lf_hi = part.owned_leaf_range(r)
        n_own_leaves = lf_hi - lf_lo
        n_q = self.quad_order**3
        w_loc = np.ascontiguousarray(local_leaf_weights, dtype=self.dtype)
        if w_loc.shape != (n_own_leaves, n_q):
            raise ValueError(
                f"rank {r}: local_leaf_weights shape {w_loc.shape!r} != "
                f"expected ({n_own_leaves}, {n_q})"
            )

        # Allocate per-level owned multipoles and locals
        mp_by_lev: dict[int, np.ndarray] = {}
        loc_by_lev: dict[int, np.ndarray] = {}
        n_owned_boxes = 0
        for lev in range(geom.nlevels):
            lo, hi = part.owned_range(lev, r)
            n_own = hi - lo
            n_owned_boxes += n_own
            mp_by_lev[lev] = np.zeros((n_own, self.n_modes), dtype=self.dtype)
            loc_by_lev[lev] = np.zeros((n_own, self.n_modes), dtype=self.dtype)

        # ------------------------------------------------------------------
        # Stage 1: Upward P2M on owned leaves
        # ------------------------------------------------------------------
        t_p2m0 = time.perf_counter()
        owned_lf_levs = geom.leaf_levels[lf_lo:lf_hi]
        owned_lf_pos = geom.leaf_pos_in_level[lf_lo:lf_hi]
        for lev in range(geom.nlevels):
            idx = np.flatnonzero(owned_lf_levs == lev)
            if idx.size == 0:
                continue
            lo, _ = part.owned_range(lev, r)
            box_loc = owned_lf_pos[idx] - lo
            mp_by_lev[lev][box_loc] = self._ops.apply_p2m(w_loc[idx], lev)
        t_p2m = time.perf_counter() - t_p2m0

        # ------------------------------------------------------------------
        # Stage 2: Upward M2M (bottom-up max_level -> 2)
        # ------------------------------------------------------------------
        t_m2m0 = time.perf_counter()
        bytes_sent = 0
        bytes_recv = 0
        # No List-2 interactions exist at levels 0 and 1, so upward M2M only
        # needs to reach level 2 (or level 1 if adaptive leaves sit at level 1).
        min_up_lev = 2
        for c_lev in range(geom.max_level, min_up_lev, -1):
            bs, br = self._upward_m2m_level(
                adapter,
                c_lev,
                mp_by_lev[c_lev],
                mp_by_lev[c_lev - 1],
                tag_base,
            )
            bytes_sent += bs
            bytes_recv += br
        t_m2m = time.perf_counter() - t_m2m0

        # ------------------------------------------------------------------
        # Stage 3: Overlapped Per-Level List-2 M2L (levels 2 .. max_level)
        # ------------------------------------------------------------------
        t_pack = 0.0
        t_post = 0.0
        t_int_comp = 0.0
        t_wait = 0.0
        t_unpack = 0.0
        t_bnd_comp = 0.0
        m2l_bytes_sent = 0
        m2l_bytes_recv = 0
        n_collar_boxes = 0
        n_int_pairs = 0
        n_bnd_pairs = 0

        for lev in range(2, geom.nlevels):
            lp = self.plan.level_plans[lev]
            sched = lp.collar_schedule
            mp_own = mp_by_lev[lev]
            loc_own = loc_by_lev[lev]
            n_collar_boxes += lp.n_collar
            n_int_pairs += lp.n_interior_pairs
            n_bnd_pairs += lp.n_boundary_pairs

            # 3a. Pack remote send slabs and allocate recv buffers
            t0 = time.perf_counter()
            send_map: dict[int, np.ndarray] = {}
            recv_map: dict[int, np.ndarray] = {}
            tag_send: dict[int, int] = {}
            tag_recv: dict[int, int] = {}
            for peer in sched.send_peers:
                sbuf = np.ascontiguousarray(
                    mp_own[sched.send_local_indices[peer]]
                )
                send_map[peer] = sbuf
                tag_send[peer] = tag_base + sched.tags_send[peer]
                m2l_bytes_sent += int(sbuf.nbytes)
            for peer in sched.recv_peers:
                rbuf = np.empty(
                    (sched.recv_counts[peer], self.n_modes), dtype=self.dtype
                )
                recv_map[peer] = rbuf
                tag_recv[peer] = tag_base + sched.tags_recv[peer]
                m2l_bytes_recv += int(rbuf.nbytes)
            t_pack += time.perf_counter() - t0

            # 3b. Post non-blocking Irecv + Isend
            t0 = time.perf_counter()
            reqs = adapter.neighbor_alltoallv(
                send_map,
                recv_map,
                tag_map_send=tag_send,
                tag_map_recv=tag_recv,
            )
            t_post += time.perf_counter() - t0

            # 3c. Overlap interior M2L (owned -> owned) while messages fly!
            if overlap and lp.n_interior_pairs > 0:
                t0 = time.perf_counter()
                self._ops.apply_m2l_cones(
                    mp_own, lp.interior_cone_csrs, loc_own, lev
                )
                t_int_comp += time.perf_counter() - t0

            # 3d. Wait for all List-2 collar transfers
            t0 = time.perf_counter()
            adapter.waitall(reqs)
            t_wait += time.perf_counter() - t0

            # 3e. Unpack received remote collar multipoles
            t0 = time.perf_counter()
            mp_collar = np.empty((lp.n_collar, self.n_modes), dtype=self.dtype)
            for peer in sched.recv_peers:
                mp_collar[sched.recv_ghost_slots[peer]] = recv_map[peer]
            t_unpack += time.perf_counter() - t0

            # 3f. Compute boundary M2L (collar -> owned) [and interior if !overlap]
            t0 = time.perf_counter()
            if not overlap and lp.n_interior_pairs > 0:
                self._ops.apply_m2l_cones(
                    mp_own, lp.interior_cone_csrs, loc_own, lev
                )
            if lp.n_boundary_pairs > 0:
                self._ops.apply_m2l_cones(
                    mp_collar, lp.boundary_cone_csrs, loc_own, lev
                )
            t_bnd_comp += time.perf_counter() - t0

        bytes_sent += m2l_bytes_sent
        bytes_recv += m2l_bytes_recv

        # ------------------------------------------------------------------
        # Stage 4: Downward L2L (top-down 2 -> max_level)
        # ------------------------------------------------------------------
        t_l2l0 = time.perf_counter()
        for c_lev in range(min_up_lev + 1, geom.nlevels):
            bs, br = self._downward_l2l_level(
                adapter,
                c_lev,
                loc_by_lev[c_lev - 1],
                loc_by_lev[c_lev],
                tag_base,
            )
            bytes_sent += bs
            bytes_recv += br
        t_l2l = time.perf_counter() - t_l2l0

        # ------------------------------------------------------------------
        # Stage 5: Downward L2P on owned leaves
        # ------------------------------------------------------------------
        t_l2p0 = time.perf_counter()
        pot_loc = np.zeros((n_own_leaves, n_q), dtype=self.dtype)
        for lev in range(geom.nlevels):
            idx = np.flatnonzero(owned_lf_levs == lev)
            if idx.size == 0:
                continue
            lo, _ = part.owned_range(lev, r)
            box_loc = owned_lf_pos[idx] - lo
            pot_loc[idx] = self._ops.apply_l2p(loc_by_lev[lev][box_loc], lev)
        t_l2p = time.perf_counter() - t_l2p0

        t_total = time.perf_counter() - t_total0
        used_loopty = bool(
            getattr(adapter, "uses_loopty_mpi", False)
            or isinstance(adapter, _LooptyCommBridge)
        )
        overlap_ratio = (
            _compute_overlap_ratio(
                t_int_comp, t_wait, m2l_bytes_sent, m2l_bytes_recv
            )
            if overlap
            else 0.0
        )

        n_l1_collar = (
            int(self.plan.list1_plan.collar_global_leaves.size)
            if self.plan.list1_plan is not None
            else 0
        )
        stats = DistributedFMMStats(
            rank=r,
            comm_size=part.comm_size,
            engine_kind=self.engine_kind,
            kernel_type=self.kernel_type,
            overlap_enabled=bool(overlap),
            used_loopty_mpi=used_loopty,
            n_owned_leaves=n_own_leaves,
            n_owned_boxes=n_owned_boxes,
            n_list2_collar_boxes=n_collar_boxes,
            n_list1_collar_leaves=n_l1_collar,
            n_interior_m2l_pairs=n_int_pairs,
            n_boundary_m2l_pairs=n_bnd_pairs,
            t_p2m=t_p2m,
            t_m2m=t_m2m,
            t_m2l_pack=t_pack,
            t_m2l_comm_post=t_post,
            t_m2l_interior=t_int_comp,
            t_m2l_wait=t_wait,
            t_m2l_unpack=t_unpack,
            t_m2l_boundary=t_bnd_comp,
            t_l2l=t_l2l,
            t_l2p=t_l2p,
            t_total=t_total,
            bytes_sent=bytes_sent,
            bytes_recv=bytes_recv,
            overlap_ratio=overlap_ratio,
        )
        return DistributedFMMResult(local_potentials=pot_loc, stats=stats)
