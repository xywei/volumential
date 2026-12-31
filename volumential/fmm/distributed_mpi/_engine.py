# SPDX-License-Identifier: MIT
"""Overlapped multi-node DistributedFarFieldMPI engine and stats."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from volumential.fmm.distributed_mpi._collars import (
    DistributedFMMPlan,
    PeerCollarSchedule,
)
from volumential.fmm.distributed_mpi._comm import (
    DistributedEngineKind,
    DistributedKernelType,
    MPICommAdapter,
    MPIRequest,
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
    return 0.0 if denom <= 0.0 else min(1.0, max(0.0, float(t_interior) / denom))

def _post_collar_exchange(
    adapter: MPICommAdapter, local_arr: np.ndarray,
    sched: PeerCollarSchedule, tag_base: int,
) -> tuple[dict[int, np.ndarray], list[MPIRequest], int, int, float, float]:
    """Pack send slabs, allocate recv slabs, and post non-blocking exchange."""
    t0, tail = time.perf_counter(), local_arr.shape[1:]
    s_map = {p: np.ascontiguousarray(local_arr[sched.send_local_indices[p]])
             for p in sched.send_peers}
    r_map = {p: np.empty((sched.recv_counts[p], *tail), local_arr.dtype)
             for p in sched.recv_peers}
    t_pack, t0 = time.perf_counter() - t0, time.perf_counter()
    reqs = adapter.neighbor_alltoallv(
        s_map, r_map,
        tag_map_send={p: tag_base + sched.tags_send[p] for p in s_map},
        tag_map_recv={p: tag_base + sched.tags_recv[p] for p in r_map},
    )
    bs = sum(b.nbytes for b in s_map.values())
    br = sum(b.nbytes for b in r_map.values())
    return r_map, reqs, int(bs), int(br), t_pack, time.perf_counter() - t0

def _unpack_collar(
    recv_map: dict[int, np.ndarray], sched: PeerCollarSchedule,
    n_collar: int, tail: tuple[int, ...], dtype: np.dtype[Any],
) -> np.ndarray:
    """Scatter received per-peer slabs into dense ghost collar array."""
    collar = np.empty((n_collar, *tail), dtype)
    for peer in sched.recv_peers:
        collar[sched.recv_ghost_slots[peer]] = recv_map[peer]
    return collar

def _post_hierarchy_maps(
    comm: MPICommAdapter, s_map: dict[int, np.ndarray],
    r_counts: Mapping[int, int], n_modes: int, dtype: np.dtype[Any],
    tags_s: Mapping[int, int], tags_r: Mapping[int, int], tag_off: int,
) -> tuple[dict[int, np.ndarray], list[MPIRequest]]:
    """Allocate recv slabs and post non-blocking hierarchy exchange."""
    r_map = {p: np.empty((n, n_modes), dtype) for p, n in r_counts.items()}
    reqs = comm.neighbor_alltoallv(
        s_map, r_map,
        tag_map_send={p: tag_off + tags_s[p] for p in s_map},
        tag_map_recv={p: tag_off + tags_r[p] for p in r_map},
    )
    return r_map, reqs

class DistributedFarFieldMPI:
    """Multi-node distributed 3D FMM far-field solver with M2L comm overlap."""

    def __init__(
        self, plan: DistributedFMMPlan, *, quad_order: int = 2, order: int = 6,
        tol: float = 1e-6, kernel_type: DistributedKernelType = "laplace",
        kappa: float = 0.0, helmholtz_k: float = 0.0,
        engine_kind: DistributedEngineKind = "auto", use_native_c: bool = False,
    ) -> None:
        self.plan, self.tol = plan, float(tol)
        self.quad_order, self.order = int(quad_order), int(order)
        kt = str(kernel_type).lower()
        self.kernel_type: DistributedKernelType = kt  # type: ignore[assignment]
        self.param = (float(helmholtz_k) if kt == "helmholtz"
                      else (float(kappa) if kt == "yukawa" else 0.0))
        self._ops = _DistributedLevelOperators(
            engine_kind=engine_kind, kernel_type=self.kernel_type, param=self.param,
            order=self.order, tol=self.tol, root_extent=plan.geometry.root_extent,
            quad_order=self.quad_order, use_native_c=use_native_c,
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
        geom, ops = self.plan.geometry, self._ops
        for lv in range(geom.nlevels):
            if np.any(geom.leaf_levels == lv):
                ops.get_p2m_l2p(lv)
            if lv >= 1:
                ops._get_m2m_data(lv)
            if lv >= 2:
                if ops._ooc_ops is not None:
                    ooc = ops._ooc_ops
                    (ooc._get_exp_ops if ops.engine_kind == "exp_m2l"
                     else ooc._get_taylor_ops)(lv)
                else:
                    ops._get_svd_bundle(lv)

    def _transfer_hierarchy(
        self, comm: MPICommAdapter, c_lev: int, c_arr: np.ndarray,
        p_arr: np.ndarray, tag_off: int, *, upward: bool,
    ) -> tuple[int, int]:
        """Execute upward M2M (``upward=True``) or downward L2L across ranks."""
        part, r = self.plan.partition, self.plan.rank
        geom, h = part.geometry, self.plan.hierarchy_schedules[c_lev]
        c_lo, c_hi = part.owned_range(c_lev, r)
        p_lo, p_hi = part.owned_range(c_lev - 1, r)
        if (geom.is_uniform and not h.has_cross_rank_traffic
                and (c_hi - c_lo) == 8 * (p_hi - p_lo) and (c_lo % 8 == 0)):
            if p_hi > p_lo:
                res = self._ops.apply_complete_morton(
                    c_arr if upward else p_arr, c_lev, upward=upward
                )
                (p_arr if upward else c_arr).__iadd__(res)
            return 0, 0
        par_c, oct_c = geom.level_parent_pos[c_lev], geom.level_child_octant[c_lev]
        s_map: dict[int, np.ndarray] = {}
        r_map: dict[int, np.ndarray] = {}
        reqs: list[MPIRequest] = []
        if not upward and h.has_cross_rank_traffic:
            lids = h.remote_child_parent_local_ids
            s_map = {p: np.ascontiguousarray(p_arr[lids[p]])
                     for p in h.remote_child_peers}
            rc = {p: int(h.remote_parent_global_ids[p].size)
                  for p in h.remote_parent_peers}
            r_map, reqs = _post_hierarchy_maps(
                comm, s_map, rc, self.n_modes, self.dtype,
                h.tags_l2l_send, h.tags_l2l_recv, tag_off,
            )
        if c_hi > c_lo:
            own_p = par_c[c_lo:c_hi]
            if (loc := np.flatnonzero((own_p >= p_lo) & (own_p < p_hi))).size:
                src = c_arr[loc] if upward else p_arr[own_p[loc] - p_lo]
                val = self._ops.apply_octant_batch(
                    src, oct_c[c_lo + loc], c_lev, upward=upward
                )
                if upward:
                    np.add.at(p_arr, own_p[loc] - p_lo, val)
                else:
                    c_arr[loc] += val
        if not h.has_cross_rank_traffic:
            return 0, 0
        if upward:
            for p in h.remote_parent_peers:
                pg = h.remote_parent_global_ids[p]
                cl = h.remote_parent_child_local[p]
                c = self._ops.apply_octant_batch(
                    c_arr[cl], h.remote_parent_child_octant[p], c_lev, upward=True
                )
                sb = np.zeros((pg.size, self.n_modes), self.dtype)
                np.add.at(sb, np.searchsorted(pg, par_c[c_lo + cl]), c)
                s_map[p] = sb
            rc = {p: int(h.remote_child_parent_global_ids[p].size)
                  for p in h.remote_child_peers}
            r_map, reqs = _post_hierarchy_maps(
                comm, s_map, rc, self.n_modes, self.dtype,
                h.tags_m2m_send, h.tags_m2m_recv, tag_off,
            )
            comm.waitall(reqs)
            for p in h.remote_child_peers:
                p_arr[h.remote_child_parent_local_ids[p]] += r_map[p]
        elif reqs:
            comm.waitall(reqs)
            for p in h.remote_parent_peers:
                cl = h.remote_parent_child_local[p]
                sl = np.searchsorted(h.remote_parent_global_ids[p], par_c[c_lo + cl])
                c_arr[cl] += self._ops.apply_octant_batch(
                    r_map[p][sl], h.remote_parent_child_octant[p],
                    c_lev, upward=False,
                )
        return (sum(int(b.nbytes) for b in s_map.values()),
                sum(int(b.nbytes) for b in r_map.values()))

    def exchange_list1_collar(
        self, comm: Any, local_leaf_values: np.ndarray, *, tag_base: int = 80_000
    ) -> tuple[np.ndarray, int, int]:
        """Exchange remote List-1 ghost leaf values using non-blocking MPI."""
        if (l1 := self.plan.list1_plan) is None:
            raise ValueError("List-1 collar plan not built; pass include_list1=True")
        adapter, arr = auto_mpi_comm(comm), np.ascontiguousarray(local_leaf_values)
        if arr.shape[0] != (n_own := l1.owned_leaf_end - l1.owned_leaf_start):
            raise ValueError(
                f"rank {self.plan.rank}: got {arr.shape[0]}, expected {n_own}"
            )
        rmap, reqs, bs, br, _, _ = _post_collar_exchange(
            adapter, arr, l1.collar_schedule, tag_base
        )
        adapter.waitall(reqs)
        return _unpack_collar(
            rmap, l1.collar_schedule, int(l1.collar_global_leaves.size),
            arr.shape[1:], arr.dtype,
        ), bs, br

    def evaluate(
        self, comm: Any, local_leaf_weights: np.ndarray, *,
        overlap: bool = True, tag_base: int = 0,
    ) -> DistributedFMMResult:
        """Evaluate the distributed 3D FMM far-field potential on ``comm.rank``."""
        t_tot0 = clk = time.perf_counter()
        def _lap() -> float:
            nonlocal clk
            now = time.perf_counter()
            dt, clk = now - clk, now
            return dt
        adapter, part, r = auto_mpi_comm(comm), self.plan.partition, self.plan.rank
        geom = part.geometry
        if adapter.rank != r or adapter.size != part.comm_size:
            raise ValueError(
                f"comm {adapter.rank}/{adapter.size} != plan {r}/{part.comm_size}"
            )
        lf_lo, lf_hi = part.owned_leaf_range(r)
        n_lf, n_q = lf_hi - lf_lo, self.quad_order**3
        w_loc = np.ascontiguousarray(local_leaf_weights, self.dtype)
        if w_loc.shape != (n_lf, n_q):
            raise ValueError(f"rank {r}: shape {w_loc.shape!r} != ({n_lf}, {n_q})")
        mp = {lv: np.zeros((part.owned_range(lv, r)[1] - part.owned_range(lv, r)[0],
                            self.n_modes), self.dtype) for lv in range(geom.nlevels)}
        loc = {lv: np.zeros_like(a) for lv, a in mp.items()}
        lf_levs = geom.leaf_levels[lf_lo:lf_hi]
        lf_pos = geom.leaf_pos_in_level[lf_lo:lf_hi]
        lf_by_lv = [(lv, idx, lf_pos[idx] - part.owned_range(lv, r)[0])
                    for lv in range(geom.nlevels)
                    if (idx := np.flatnonzero(lf_levs == lv)).size]
        _lap()
        for lv, idx, bl in lf_by_lv:
            mp[lv][bl] = self._ops.apply_p2m(w_loc[idx], lv)
        t_p2m, b_s, b_r = _lap(), 0, 0
        for clv in range(geom.max_level, 2, -1):
            bs, br = self._transfer_hierarchy(
                adapter, clv, mp[clv], mp[clv - 1], tag_base, upward=True
            )
            b_s, b_r = b_s + bs, b_r + br
        t_m2m = _lap()
        t_pk = t_po = t_in = t_wt = t_un = t_bd = 0.0
        m2l_bs = m2l_br = n_col = n_ip = n_bp = 0
        for lv in range(2, geom.nlevels):
            lp = self.plan.level_plans[lv]
            n_col, n_ip, n_bp = (n_col + lp.n_collar, n_ip + lp.n_interior_pairs,
                                 n_bp + lp.n_boundary_pairs)
            rmap, reqs, bs, br, tp, tpo = _post_collar_exchange(
                adapter, mp[lv], lp.collar_schedule, tag_base
            )
            m2l_bs += bs
            m2l_br += br
            t_pk += tp
            t_po += tpo
            _lap()
            if overlap and lp.n_interior_pairs:
                self._ops.apply_m2l_cones(mp[lv], lp.interior_cone_csrs, loc[lv], lv)
                t_in += _lap()
            adapter.waitall(reqs)
            t_wt += _lap()
            mp_col = _unpack_collar(
                rmap, lp.collar_schedule, lp.n_collar, (self.n_modes,), self.dtype
            )
            t_un += _lap()
            if not overlap and lp.n_interior_pairs:
                self._ops.apply_m2l_cones(mp[lv], lp.interior_cone_csrs, loc[lv], lv)
            if lp.n_boundary_pairs:
                self._ops.apply_m2l_cones(mp_col, lp.boundary_cone_csrs, loc[lv], lv)
            t_bd += _lap()
        b_s, b_r = b_s + m2l_bs, b_r + m2l_br
        for clv in range(3, geom.nlevels):
            bs, br = self._transfer_hierarchy(
                adapter, clv, loc[clv], loc[clv - 1], tag_base, upward=False
            )
            b_s, b_r = b_s + bs, b_r + br
        t_l2l, pot = _lap(), np.zeros((n_lf, n_q), self.dtype)
        for lv, idx, bl in lf_by_lv:
            pot[idx] = self._ops.apply_l2p(loc[lv][bl], lv)
        t_l2p = _lap()
        used_lm = bool(getattr(adapter, "uses_loopty_mpi", False)
                       or isinstance(adapter, MPICommAdapter))
        n_l1 = (int(self.plan.list1_plan.collar_global_leaves.size)
                if self.plan.list1_plan is not None else 0)
        ov_r = _compute_overlap_ratio(t_in, t_wt, m2l_bs, m2l_br) if overlap else 0.0
        stats = DistributedFMMStats(
            r, part.comm_size, self.engine_kind, self.kernel_type, bool(overlap),
            used_lm, n_lf, sum(int(a.shape[0]) for a in mp.values()), n_col, n_l1,
            n_ip, n_bp, t_p2m, t_m2m, t_pk, t_po, t_in, t_wt, t_un, t_bd, t_l2l,
            t_l2p, time.perf_counter() - t_tot0, b_s, b_r, ov_r,
        )
        return DistributedFMMResult(local_potentials=pot, stats=stats)
