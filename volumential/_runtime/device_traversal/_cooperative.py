# SPDX-License-Identifier: MIT
"""Stage 3 32-lane cooperative fused dual-tree walk and multipoles."""

from __future__ import annotations

import math
import time
from dataclasses import (
    dataclass,
    field,
)
from functools import lru_cache
from typing import Any

import numpy as np

from volumential._runtime.device import (
    resolve_transform_kind,
    to_device,
    to_host,
)
from volumential._runtime.device_traversal._backend import (
    _C_WALK_LEAF_BATCH,
    _COOP_LANES,
    _COOP_STACK_CAP,
    DeviceBackend,
    ResolvedDeviceBackend,
    resolve_device_backend,
)
from volumential._runtime.device_traversal._schedules import (
    _coop_ballot_step_c,
    _coop_ballot_step_ocl,
    _fused_m2p_2d_c,
    _fused_m2p_2d_ocl,
    _fused_m2p_3d_c,
    _fused_m2p_3d_ocl,
    _fused_p2p_2d_c,
    _fused_p2p_2d_ocl,
    _fused_p2p_3d_c,
    _fused_p2p_3d_ocl,
    _launch_ocl_schedule,
)
from volumential._runtime.device_traversal._tree import (
    DeviceTree,
    build_device_tree,
)
from volumential._runtime.schedule import select_1d_schedule


def _pack_children_from_tree(
    children: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack non-zero child IDs contiguously into ``(packed_children, counts)``."""
    n_ch, n_boxes = int(children.shape[0]), int(children.shape[1])
    packed = np.zeros((n_boxes, n_ch), dtype=np.int32)
    counts = np.zeros(n_boxes, dtype=np.int32)
    ch_t = children.T
    for slot in range(n_ch):
        cid = ch_t[:, slot]
        rows = np.flatnonzero(cid > 0)
        if rows.size > 0:
            packed[rows, counts[rows]] = cid[rows]
            counts[rows] += 1
    return packed, counts

def _build_multipoles_3d_solid_harmonics(
    tree: DeviceTree,
    charges_sorted: np.ndarray,
    order_p: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute scale-invariant 3D real solid-harmonic multipoles (P2M + M2M)."""
    n_boxes = tree.n_boxes
    n_coeff = ((order_p + 1) * (order_p + 2)) // 2
    half_widths = (
        0.5
        * tree.root_extent
        / (np.int64(1) << tree.levels.astype(np.int64)).astype(np.float64)
    )
    mp_c = np.zeros((n_boxes, n_coeff), dtype=np.float64)
    mp_s = np.zeros((n_boxes, n_coeff), dtype=np.float64)

    # Vectorized P2M across all leaves (using explicit particle ranges since
    # leaves are in level-Morton order, not strictly increasing box_starts!).
    pts = tree.sorted_points
    leaves = tree.leaf_box_ids
    leaf_starts = tree.box_starts[leaves]
    leaf_counts = (tree.box_ends[leaves] - leaf_starts).astype(np.int64)
    tot_lp = int(leaf_counts.sum())
    if tot_lp > 0:
        cum = np.cumsum(leaf_counts)
        offs = np.arange(tot_lp, dtype=np.int64) - np.repeat(
            cum - leaf_counts, leaf_counts
        )
        pt_ids = np.repeat(leaf_starts, leaf_counts) + offs
        box_of_pt = np.repeat(leaves, leaf_counts)
        c_pts = tree.centers[:, box_of_pt].T
        hw_pts = half_widths[box_of_pt]
        dxyz = (pts[pt_ids] - c_pts) / hw_pts[:, None]
        dx = dxyz[:, 0]
        dy = dxyz[:, 1]
        dz = dxyz[:, 2]
        r2 = dx * dx + dy * dy + dz * dz
        q = charges_sorted[pt_ids]

        n_pts = tot_lp
        # Store R_{n, m} complex for each particle; sum into box_of_pt via bincount!
        rc_diag = np.ones(n_pts, dtype=np.float64)
        rs_diag = np.zeros(n_pts, dtype=np.float64)
        for m in range(order_p + 1):
            if m > 0:
                inv_2m = 0.5 / float(m)
                nc = (dx * rc_diag - dy * rs_diag) * inv_2m
                ns = (dy * rc_diag + dx * rs_diag) * inv_2m
                rc_diag, rs_diag = nc, ns
            w_m = 1.0 if m == 0 else 2.0
            r0c, r0s = rc_diag, rs_diag
            idx_mm = (m * (m + 1)) // 2 + m
            mp_c[:, idx_mm] = np.bincount(
                box_of_pt, weights=w_m * q * r0c, minlength=n_boxes
            )
            if m > 0:
                mp_s[:, idx_mm] = np.bincount(
                    box_of_pt, weights=w_m * q * r0s, minlength=n_boxes
                )
            if m + 1 <= order_p:
                r1c = dz * r0c
                r1s = dz * r0s
                idx_m1 = ((m + 1) * (m + 2)) // 2 + m
                mp_c[:, idx_m1] = np.bincount(
                    box_of_pt, weights=w_m * q * r1c, minlength=n_boxes
                )
                if m > 0:
                    mp_s[:, idx_m1] = np.bincount(
                        box_of_pt, weights=w_m * q * r1s, minlength=n_boxes
                    )
                for n_ord in range(m + 2, order_p + 1):
                    inv_den = 1.0 / float((n_ord + m) * (n_ord - m))
                    a_n = float(2 * n_ord - 1) * dz
                    r2c = (a_n * r1c - r2 * r0c) * inv_den
                    r2s = (a_n * r1s - r2 * r0s) * inv_den
                    r0c, r0s = r1c, r1s
                    r1c, r1s = r2c, r2s
                    idx_nm = (n_ord * (n_ord + 1)) // 2 + m
                    mp_c[:, idx_nm] = np.bincount(
                        box_of_pt, weights=w_m * q * r1c, minlength=n_boxes
                    )
                    if m > 0:
                        mp_s[:, idx_nm] = np.bincount(
                            box_of_pt, weights=w_m * q * r1s, minlength=n_boxes
                        )

    # Bottom-up M2M translation (level by level from n_levels-1 down to 1).
    # Precompute the 8 child-octant shift harmonics R_d for d in {-0.5, +0.5}^3!
    m2m_shifts = _precompute_3d_m2m_shift_harmonics(order_p)
    # Build full complex array M_raw[b, n, m] (without the 2 - delta_m0 factor)
    # for clean M2M convolution, then re-apply (2 - delta_m0).
    idx_n = np.empty(n_coeff, dtype=np.int32)
    idx_m = np.empty(n_coeff, dtype=np.int32)
    pos = 0
    for n_ord in range(order_p + 1):
        for m in range(n_ord + 1):
            idx_n[pos] = n_ord
            idx_m[pos] = m
            pos += 1
    w_arr = np.where(idx_m == 0, 1.0, 2.0)
    mp_raw = (mp_c + 1j * mp_s) / w_arr[None, :]
    scale_half = 0.5 ** idx_n.astype(np.float64)

    # Precompute M2M translation matrices T[oct, out_idx, in_idx] (8, n_c, n_c)
    # separating conj terms: M_p = T_pos @ M_c + T_conj @ conj(M_c).
    t_pos, t_conj = m2m_shifts
    for lev in range(tree.n_levels - 1, 0, -1):
        b0 = int(tree.level_start_box_nrs[lev])
        b1 = int(tree.level_start_box_nrs[lev + 1])
        if b1 <= b0:
            continue
        bids = np.arange(b0, b1, dtype=np.int32)
        octs = tree.child_octant[bids]
        pids = tree.parents[bids]
        for oct_id in range(8):
            mask = octs == oct_id
            if not np.any(mask):
                continue
            c_sub = bids[mask]
            p_sub = pids[mask]
            mc = mp_raw[c_sub] * scale_half[None, :]
            contrib = mc @ t_pos[oct_id].T + np.conj(mc) @ t_conj[oct_id].T
            np.add.at(mp_raw, p_sub, contrib)

    mp_scaled = mp_raw * w_arr[None, :]
    mp_c = np.ascontiguousarray(mp_scaled.real, dtype=np.float64)
    mp_s = np.ascontiguousarray(mp_scaled.imag, dtype=np.float64)
    return mp_c, mp_s, np.ascontiguousarray(half_widths, dtype=np.float64)

@lru_cache(maxsize=8)
def _precompute_3d_m2m_shift_harmonics(
    order_p: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute exact ``(T_pos, T_conj)`` M2M matrices for all 8 3D octants."""
    n_coeff = ((order_p + 1) * (order_p + 2)) // 2
    t_pos = np.zeros((8, n_coeff, n_coeff), dtype=np.complex128)
    t_conj = np.zeros((8, n_coeff, n_coeff), dtype=np.complex128)

    def _idx(n: int, m: int) -> int:
        return (n * (n + 1)) // 2 + m

    for oct_id in range(8):
        sx = 0.5 if (oct_id & 1) else -0.5
        sy = 0.5 if (oct_id & 2) else -0.5
        sz = 0.5 if (oct_id & 4) else -0.5
        r2 = sx * sx + sy * sy + sz * sz
        rd = np.zeros((order_p + 1, order_p + 1), dtype=np.complex128)
        rd[0, 0] = 1.0
        xy = sx + 1j * sy
        for m in range(1, order_p + 1):
            rd[m, m] = (xy / (2.0 * m)) * rd[m - 1, m - 1]
        for m in range(order_p + 1):
            if m + 1 <= order_p:
                rd[m + 1, m] = sz * rd[m, m]
            for n in range(m + 2, order_p + 1):
                rd[n, m] = (
                    (2 * n - 1) * sz * rd[n - 1, m] - r2 * rd[n - 2, m]
                ) / float((n + m) * (n - m))

        def _get_rd(n: int, k: int, _rd: np.ndarray = rd) -> complex:
            if k >= 0:
                return complex(_rd[n, k])
            return ((-1) ** (-k)) * complex(np.conj(_rd[n, -k]))

        for n in range(order_p + 1):
            for m in range(n + 1):
                out_i = _idx(n, m)
                for j in range(n + 1):
                    for k in range(-j, j + 1):
                        if abs(m - k) <= n - j:
                            rd_val = _get_rd(n - j, m - k)
                            if k >= 0:
                                t_pos[oct_id, out_i, _idx(j, k)] += rd_val
                            else:
                                sign = -1.0 if ((-k) & 1) else 1.0
                                t_conj[oct_id, out_i, _idx(j, -k)] += (
                                    sign * rd_val
                                )
    return t_pos, t_conj

def _build_multipoles_2d_laurent(
    tree: DeviceTree,
    charges_sorted: np.ndarray,
    order_p: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute scale-invariant 2D complex Laurent multipoles (P2M + M2M)."""
    n_boxes = tree.n_boxes
    n_coeff = order_p + 1
    half_widths = (
        0.5
        * tree.root_extent
        / (np.int64(1) << tree.levels.astype(np.int64)).astype(np.float64)
    )
    mp = np.zeros((n_boxes, n_coeff), dtype=np.complex128)

    pts = tree.sorted_points
    leaves = tree.leaf_box_ids
    leaf_starts = tree.box_starts[leaves]
    leaf_counts = (tree.box_ends[leaves] - leaf_starts).astype(np.int64)
    tot_lp = int(leaf_counts.sum())
    if tot_lp > 0:
        cum = np.cumsum(leaf_counts)
        offs = np.arange(tot_lp, dtype=np.int64) - np.repeat(
            cum - leaf_counts, leaf_counts
        )
        pt_ids = np.repeat(leaf_starts, leaf_counts) + offs
        box_of_pt = np.repeat(leaves, leaf_counts)
        c_pts = tree.centers[:, box_of_pt].T
        hw_pts = half_widths[box_of_pt]
        pts_sel = pts[pt_ids]
        dz = (
            (pts_sel[:, 0] - c_pts[:, 0]) + 1j * (pts_sel[:, 1] - c_pts[:, 1])
        ) / hw_pts
        q = charges_sorted[pt_ids]
        mp[:, 0] = np.bincount(box_of_pt, weights=q, minlength=n_boxes)
        zk = np.ones_like(dz)
        for k in range(1, order_p + 1):
            zk = zk * dz
            w = -q / float(k)
            mp[:, k] = np.bincount(
                box_of_pt, weights=w * zk.real, minlength=n_boxes
            ) + 1j * np.bincount(
                box_of_pt, weights=w * zk.imag, minlength=n_boxes
            )

    # Precompute 2D M2M matrices for the 4 quadrants (shift s in {+-0.5} + i{+-0.5})
    m2m_2d = _precompute_2d_m2m_matrices(order_p)
    for lev in range(tree.n_levels - 1, 0, -1):
        b0 = int(tree.level_start_box_nrs[lev])
        b1 = int(tree.level_start_box_nrs[lev + 1])
        if b1 <= b0:
            continue
        bids = np.arange(b0, b1, dtype=np.int32)
        octs = tree.child_octant[bids]
        pids = tree.parents[bids]
        for oct_id in range(4):
            mask = octs == oct_id
            if not np.any(mask):
                continue
            c_sub = bids[mask]
            p_sub = pids[mask]
            contrib = mp[c_sub] @ m2m_2d[oct_id].T
            np.add.at(mp, p_sub, contrib)

    return (
        np.ascontiguousarray(mp.real, dtype=np.float64),
        np.ascontiguousarray(mp.imag, dtype=np.float64),
        np.ascontiguousarray(half_widths, dtype=np.float64),
    )

@lru_cache(maxsize=8)
def _precompute_2d_m2m_matrices(order_p: int) -> np.ndarray:
    """Precompute exact 2D Laurent M2M translation matrices for 4 quadrants."""
    n_c = order_p + 1
    mats = np.zeros((4, n_c, n_c), dtype=np.complex128)
    for oct_id in range(4):
        sx = 0.5 if (oct_id & 1) else -0.5
        sy = 0.5 if (oct_id & 2) else -0.5
        z0 = complex(sx, sy)
        mats[oct_id, 0, 0] = 1.0
        for l_ord in range(1, order_p + 1):
            mats[oct_id, l_ord, 0] = -(z0**l_ord) / float(l_ord)
            for k in range(1, l_ord + 1):
                binom = math.comb(l_ord - 1, k - 1)
                mats[oct_id, l_ord, k] = (
                    (0.5**k) * float(binom) * (z0 ** (l_ord - k))
                )
    return mats

@dataclass
class CooperativeEvalResult:
    """Result and diagnostics from Stage-3 32-lane cooperative dual-tree walk."""

    potentials: np.ndarray
    n_waves: int
    total_far_interactions: int
    total_p2p_interactions: int
    peak_stack_depth: int
    stack_capacity: int
    stack_bytes_per_group: int
    order: int
    theta: float
    backend: ResolvedDeviceBackend
    stage_timings: dict[str, float] = field(default_factory=dict)

class DeviceCooperativeDualTree:
    """Stage-3 32-lane cooperative fused dual-tree evaluator (Bonsai++).

    Walks a bounded ``< 1 KiB`` local/L1 stack (``192`` int32 slots = ``768 B``)
    per target leaf box, testing up to 32 candidate source boxes in parallel via
    the multipole acceptance criterion (MAC) with portable 32-lane ballot
    compaction, and firing fused direct P2P and high-order multipole M2P without
    materializing global List-1/2/3/4 CSR arrays.
    """

    def __init__(
        self,
        tree: DeviceTree,
        *,
        order: int | None = None,
        theta: float | None = None,
        backend: DeviceBackend = "auto",
        queue: Any | None = None,
        transform: str = "auto",
    ) -> None:
        """Initialize the cooperative dual-tree evaluator on *tree*."""
        self.tree = tree
        self.dim = tree.dim
        self.order = int(
            (22 if self.dim == 2 else 16) if order is None else order
        )
        self.theta = float(
            (0.24 if self.dim == 2 else 0.22) if theta is None else theta
        )
        if not (0.0 < self.theta < 1.0):
            raise ValueError(f"theta must be in (0, 1), got {self.theta!r}")
        self.backend = backend
        self.queue = queue
        self.transform = transform
        self.packed_children, self.child_counts = _pack_children_from_tree(
            tree.children
        )
        # Bounding sphere radius of each box: sqrt(dim) * half_width.
        half_widths = (
            0.5
            * tree.root_extent
            / (np.int64(1) << tree.levels.astype(np.int64)).astype(np.float64)
        )
        self.box_half_widths = np.ascontiguousarray(half_widths, dtype=np.float64)
        self.box_radii = np.ascontiguousarray(
            math.sqrt(float(self.dim)) * half_widths, dtype=np.float64
        )
        leaf_counts = tree.box_ends[tree.leaf_box_ids] - tree.box_starts[
            tree.leaf_box_ids
        ]
        self.max_leaf_particles = (
            int(leaf_counts.max()) if leaf_counts.size > 0 else 1
        )

    def evaluate(
        self,
        charges: np.ndarray,
        *,
        target_box_ids: np.ndarray | None = None,
        max_waves: int = 2048,
    ) -> CooperativeEvalResult:
        """Evaluate exact-order Laplace potentials for all or brick-local targets.

        Parameters
        ----------
        charges:
            Particle strengths in original (unsorted) particle order.
        target_box_ids:
            Optional subset of leaf box IDs (for Wave-15 OOC brick-local
            evaluation). When ``None``, evaluates all leaf boxes in the tree.
        max_waves:
            Safety upper bound on cooperative walk waves.

        Returns
        -------
        CooperativeEvalResult
            Potentials returned in the original input particle ordering,
            together with wave count, stack bound, and timing metrics.
        """
        q_in = np.ascontiguousarray(charges, dtype=np.float64).reshape(-1)
        if q_in.shape[0] != self.tree.n_particles:
            raise ValueError(
                f"charges length {q_in.shape[0]} != "
                f"n_particles={self.tree.n_particles}"
            )
        q_sorted = np.ascontiguousarray(
            q_in[self.tree.particle_perm], dtype=np.float64
        )
        t_leaves = (
            self.tree.leaf_box_ids
            if target_box_ids is None
            else np.ascontiguousarray(target_box_ids, dtype=np.int32)
        )
        resolved = resolve_device_backend(self.backend, queue=self.queue)
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        if self.dim == 3:
            mp_a, mp_b, hw = _build_multipoles_3d_solid_harmonics(
                self.tree, q_sorted, self.order
            )
        else:
            mp_a, mp_b, hw = _build_multipoles_2d_laurent(
                self.tree, q_sorted, self.order
            )
        timings["upward_p2m_m2m"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        if resolved == "opencl":
            (
                pot_sorted,
                n_waves,
                tot_far,
                tot_p2p,
                peak_stk,
                used_stack_cap,
            ) = self._eval_opencl(
                t_leaves, q_sorted, mp_a, mp_b, hw, max_waves
            )
        elif resolved == "loopty-c":
            (
                pot_sorted,
                n_waves,
                tot_far,
                tot_p2p,
                peak_stk,
                used_stack_cap,
            ) = self._eval_native_c(
                t_leaves, q_sorted, mp_a, mp_b, hw, max_waves
            )
        else:
            (
                pot_sorted,
                n_waves,
                tot_far,
                tot_p2p,
                peak_stk,
                used_stack_cap,
            ) = self._eval_numpy(t_leaves, q_sorted, mp_a, mp_b, hw, max_waves)
        timings["cooperative_fused_walk"] = time.perf_counter() - t0

        pot_orig = np.zeros(self.tree.n_particles, dtype=np.float64)
        pot_orig[self.tree.particle_perm] = pot_sorted
        return CooperativeEvalResult(
            potentials=pot_orig,
            n_waves=n_waves,
            total_far_interactions=tot_far,
            total_p2p_interactions=tot_p2p,
            peak_stack_depth=peak_stk,
            stack_capacity=used_stack_cap,
            stack_bytes_per_group=used_stack_cap * 4,
            order=self.order,
            theta=self.theta,
            backend=resolved,
            stage_timings=timings,
        )

    def _eval_native_c(
        self,
        t_leaves: np.ndarray,
        q_sorted: np.ndarray,
        mp_a: np.ndarray,
        mp_b: np.ndarray,
        hw: np.ndarray,
        max_waves: int,
    ) -> tuple[np.ndarray, int, int, int, int, int]:
        """Run 32-lane cooperative fused walk on Native-C AVX-512 OpenMP."""
        tree = self.tree
        pot = np.zeros(tree.n_particles, dtype=np.float64)
        n_tot_leaves = int(t_leaves.shape[0])
        init_stack_cap = max(_COOP_STACK_CAP, 7 * tree.n_levels + 64)
        if n_tot_leaves == 0:
            return pot, 0, 0, 0, 0, init_stack_cap

        px = np.ascontiguousarray(tree.sorted_points[:, 0], dtype=np.float64)
        py = np.ascontiguousarray(tree.sorted_points[:, 1], dtype=np.float64)
        pz = (
            np.ascontiguousarray(tree.sorted_points[:, 2], dtype=np.float64)
            if self.dim == 3
            else None
        )
        fn_step = _coop_ballot_step_c()
        fn_p2p = _fused_p2p_3d_c() if self.dim == 3 else _fused_p2p_2d_c()
        fn_m2p = _fused_m2p_3d_c() if self.dim == 3 else _fused_m2p_2d_c()
        inv_theta = 1.0 / self.theta

        max_waves_seen = 0
        tot_far = 0
        tot_p2p = 0
        peak_stk = 1
        used_stack_cap = init_stack_cap

        def _build_pt_map(
            leaves_arr: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            l_st = tree.box_starts[leaves_arr]
            l_en = tree.box_ends[leaves_arr]
            cnts = (l_en - l_st).astype(np.int64)
            tot = int(cnts.sum())
            if tot == 0:
                e = np.empty(0, dtype=np.int32)
                return e, e
            cum = np.cumsum(cnts)
            offs = np.arange(tot, dtype=np.int64) - np.repeat(cum - cnts, cnts)
            t_pts = (np.repeat(l_st, cnts) + offs).astype(np.int32)
            t_slots = np.repeat(
                np.arange(leaves_arr.shape[0], dtype=np.int32), cnts
            )
            return np.ascontiguousarray(t_pts), np.ascontiguousarray(t_slots)

        # Process target leaves in cache-resident batches of _C_WALK_LEAF_BATCH
        # so every scratch buffer stays strictly inside L1/L2 cache with 0 VLAs.
        st_cols = 14 if self.dim == 3 else 6
        for b0 in range(0, n_tot_leaves, _C_WALK_LEAF_BATCH):
            orig_batch_leaves = np.ascontiguousarray(
                t_leaves[b0 : b0 + _C_WALK_LEAF_BATCH], dtype=np.int32
            )
            orig_batch_pts, _ = _build_pt_map(orig_batch_leaves)
            batch_stack_cap = init_stack_cap

            while True:
                batch_leaves = orig_batch_leaves
                nb = int(batch_leaves.shape[0])
                stk_a = np.full((nb, batch_stack_cap), -1, dtype=np.int32)
                stk_b = np.full((nb, batch_stack_cap), -1, dtype=np.int32)
                stk_a[:, 0] = 0
                top_a = np.ones(nb, dtype=np.int32)
                top_b = np.zeros(nb, dtype=np.int32)
                out_far = np.full((nb, 32), -1, dtype=np.int32)
                out_n_far = np.zeros(nb, dtype=np.int32)
                out_p2p = np.full((nb, 32), -1, dtype=np.int32)
                out_n_p2p = np.zeros(nb, dtype=np.int32)
                out_overflow = np.zeros(nb, dtype=np.int32)
                batch_pts, batch_pt_slots = _build_pt_map(batch_leaves)
                work_st = np.zeros(
                    (max(1, batch_pts.shape[0]), st_cols), dtype=np.float64
                )

                waves = 0
                batch_far = 0
                batch_p2p = 0
                batch_peak = 1
                overflowed = False
                while waves < max_waves:
                    active = np.flatnonzero(top_a > 0)
                    if active.size == 0:
                        break
                    if active.size < nb:
                        batch_leaves = np.ascontiguousarray(batch_leaves[active])
                        stk_a = np.ascontiguousarray(stk_a[active])
                        stk_b = np.empty_like(stk_a)
                        top_a = np.ascontiguousarray(top_a[active])
                        top_b = np.empty_like(top_a)
                        nb = int(active.size)
                        out_far = np.empty((nb, 32), dtype=np.int32)
                        out_n_far = np.empty(nb, dtype=np.int32)
                        out_p2p = np.empty((nb, 32), dtype=np.int32)
                        out_n_p2p = np.empty(nb, dtype=np.int32)
                        out_overflow = np.empty(nb, dtype=np.int32)
                        batch_pts, batch_pt_slots = _build_pt_map(batch_leaves)
                        work_st = np.zeros(
                            (max(1, batch_pts.shape[0]), st_cols), dtype=np.float64
                        )

                    fn_step(
                        target_leaves=batch_leaves,
                        box_centers=tree.centers,
                        box_radii=self.box_radii,
                        packed_children=self.packed_children,
                        child_counts=self.child_counts,
                        stk_in=stk_a,
                        top_in=top_a,
                        stk_out=stk_b,
                        top_out=top_b,
                        out_far=out_far,
                        out_n_far=out_n_far,
                        out_p2p=out_p2p,
                        out_n_p2p=out_n_p2p,
                        out_overflow=out_overflow,
                        inv_theta=inv_theta,
                        lanes=_COOP_LANES,
                    )
                    if np.any(out_overflow > 0):
                        overflowed = True
                        break
                    n_far_wave = int(out_n_far.sum())
                    n_p2p_wave = int(out_n_p2p.sum())
                    batch_far += n_far_wave
                    batch_p2p += n_p2p_wave
                    cur_peak = int(top_b.max()) if nb > 0 else 0
                    batch_peak = max(batch_peak, cur_peak)

                    if n_p2p_wave > 0 and batch_pts.size > 0:
                        if self.dim == 3:
                            assert pz is not None
                            fn_p2p(
                                target_pts=batch_pts,
                                pt_leaf_slot=batch_pt_slots,
                                p2p_boxes=out_p2p,
                                n_p2p=out_n_p2p,
                                box_starts=tree.box_starts,
                                box_ends=tree.box_ends,
                                pts_x=px,
                                pts_y=py,
                                pts_z=pz,
                                charges=q_sorted,
                                pot=pot,
                                max_ppl=self.max_leaf_particles,
                            )
                        else:
                            fn_p2p(
                                target_pts=batch_pts,
                                pt_leaf_slot=batch_pt_slots,
                                p2p_boxes=out_p2p,
                                n_p2p=out_n_p2p,
                                box_starts=tree.box_starts,
                                box_ends=tree.box_ends,
                                pts_x=px,
                                pts_y=py,
                                charges=q_sorted,
                                pot=pot,
                                max_ppl=self.max_leaf_particles,
                            )
                    if n_far_wave > 0 and batch_pts.size > 0:
                        if self.dim == 3:
                            assert pz is not None
                            fn_m2p(
                                target_pts=batch_pts,
                                pt_leaf_slot=batch_pt_slots,
                                far_boxes=out_far,
                                n_far=out_n_far,
                                box_centers=tree.centers,
                                box_half_widths=hw,
                                mp_c=mp_a,
                                mp_s=mp_b,
                                pts_x=px,
                                pts_y=py,
                                pts_z=pz,
                                work_st=work_st[: batch_pts.shape[0]],
                                pot=pot,
                                order_p=self.order,
                            )
                        else:
                            fn_m2p(
                                target_pts=batch_pts,
                                pt_leaf_slot=batch_pt_slots,
                                far_boxes=out_far,
                                n_far=out_n_far,
                                box_centers=tree.centers,
                                box_half_widths=hw,
                                mp_re=mp_a,
                                mp_im=mp_b,
                                pts_x=px,
                                pts_y=py,
                                work_st=work_st[: batch_pts.shape[0]],
                                pot=pot,
                                order_p=self.order,
                            )

                    stk_a, stk_b = stk_b, stk_a
                    top_a, top_b = top_b, top_a
                    waves += 1

                if overflowed:
                    if orig_batch_pts.size > 0:
                        pot[orig_batch_pts] = 0.0
                    batch_stack_cap *= 2
                    continue
                if np.any(top_a > 0):
                    n_rem = int(np.count_nonzero(top_a > 0))
                    raise RuntimeError(
                        f"Cooperative dual-tree walk did not finish within "
                        f"max_waves={max_waves} ({n_rem} target leaves still "
                        f"have pending source boxes)"
                    )
                tot_far += batch_far
                tot_p2p += batch_p2p
                peak_stk = max(peak_stk, batch_peak)
                max_waves_seen = max(max_waves_seen, waves)
                used_stack_cap = max(used_stack_cap, batch_stack_cap)
                break

        return pot, max_waves_seen, tot_far, tot_p2p, peak_stk, used_stack_cap

    def _eval_opencl(
        self,
        t_leaves: np.ndarray,
        q_sorted: np.ndarray,
        mp_a: np.ndarray,
        mp_b: np.ndarray,
        hw: np.ndarray,
        max_waves: int,
    ) -> tuple[np.ndarray, int, int, int, int, int]:
        """Run 32-lane cooperative fused walk on OpenCL GPU/CPU."""
        import pyopencl.array as cla

        q = self.queue
        assert q is not None
        tree = self.tree
        nb = int(t_leaves.shape[0])
        init_stack_cap = max(_COOP_STACK_CAP, 7 * tree.n_levels + 64)
        if nb == 0:
            return (
                np.zeros(tree.n_particles, dtype=np.float64),
                0,
                0,
                0,
                0,
                init_stack_cap,
            )

        kind, _ = resolve_transform_kind(q, self.transform)
        centers_dev = to_device(q, tree.centers)
        radii_dev = to_device(q, self.box_radii)
        pchild_dev = to_device(q, self.packed_children)
        ccnt_dev = to_device(q, self.child_counts)
        starts_dev = to_device(q, tree.box_starts)
        ends_dev = to_device(q, tree.box_ends)
        px_dev = to_device(
            q, np.ascontiguousarray(tree.sorted_points[:, 0], dtype=np.float64)
        )
        py_dev = to_device(
            q, np.ascontiguousarray(tree.sorted_points[:, 1], dtype=np.float64)
        )
        pz_dev = (
            to_device(
                q,
                np.ascontiguousarray(tree.sorted_points[:, 2], dtype=np.float64),
            )
            if self.dim == 3
            else None
        )
        chg_dev = to_device(q, q_sorted)
        hw_dev = to_device(q, hw)
        mp_a_dev = to_device(q, mp_a)
        mp_b_dev = to_device(q, mp_b)
        tl_dev = to_device(q, t_leaves)

        l_st = tree.box_starts[t_leaves]
        l_en = tree.box_ends[t_leaves]
        cnts = (l_en - l_st).astype(np.int64)
        tot_tpts = int(cnts.sum())
        if tot_tpts == 0:
            return (
                np.zeros(tree.n_particles, dtype=np.float64),
                0,
                0,
                0,
                0,
                init_stack_cap,
            )
        cum = np.cumsum(cnts)
        offs = np.arange(tot_tpts, dtype=np.int64) - np.repeat(cum - cnts, cnts)
        t_pts_h = np.ascontiguousarray(
            (np.repeat(l_st, cnts) + offs).astype(np.int32)
        )
        t_slots_h = np.ascontiguousarray(
            np.repeat(np.arange(nb, dtype=np.int32), cnts)
        )
        t_pts_dev = to_device(q, t_pts_h)
        t_slots_dev = to_device(q, t_slots_h)
        st_cols = 14 if self.dim == 3 else 6
        work_st_dev = cla.zeros(q, (tot_tpts, st_cols), dtype=np.float64)

        out_far = cla.empty(q, (nb, 32), dtype=np.int32)
        out_n_far = cla.empty(q, (nb,), dtype=np.int32)
        out_p2p = cla.empty(q, (nb, 32), dtype=np.int32)
        out_n_p2p = cla.empty(q, (nb,), dtype=np.int32)
        out_overflow = cla.empty(q, (nb,), dtype=np.int32)

        sched_step = _coop_ballot_step_ocl(kind)
        sched_p2p = select_1d_schedule(
            _fused_p2p_3d_ocl if self.dim == 3 else _fused_p2p_2d_ocl,
            q,
            self.transform,
        )
        sched_m2p = select_1d_schedule(
            _fused_m2p_3d_ocl if self.dim == 3 else _fused_m2p_2d_ocl,
            q,
            self.transform,
        )
        inv_theta = 1.0 / self.theta

        cur_stack_cap = init_stack_cap
        while True:
            pot_dev = cla.zeros(q, (tree.n_particles,), dtype=np.float64)
            stk_host = np.full((nb, cur_stack_cap), -1, dtype=np.int32)
            stk_host[:, 0] = 0
            stk_a = to_device(q, stk_host)
            stk_b = cla.empty(q, (nb, cur_stack_cap), dtype=np.int32)
            top_a = to_device(q, np.ones(nb, dtype=np.int32))
            top_b = cla.empty(q, (nb,), dtype=np.int32)

            waves = 0
            tot_far = 0
            tot_p2p = 0
            peak_stk = 1
            cur_peak = 1
            overflowed = False
            while waves < max_waves:
                _launch_ocl_schedule(
                    sched_step,
                    q,
                    n_groups=int(tl_dev.shape[0]),
                    target_leaves=tl_dev,
                    box_centers=centers_dev,
                    box_radii=radii_dev,
                    packed_children=pchild_dev,
                    child_counts=ccnt_dev,
                    stk_in=stk_a,
                    top_in=top_a,
                    stk_out=stk_b,
                    top_out=top_b,
                    out_far=out_far,
                    out_n_far=out_n_far,
                    out_p2p=out_p2p,
                    out_n_p2p=out_n_p2p,
                    out_overflow=out_overflow,
                    inv_theta=inv_theta,
                    lanes=_COOP_LANES,
                )
                ovf_h = to_host(q, out_overflow)
                if int(ovf_h.max()) > 0:
                    overflowed = True
                    break
                nf_h = to_host(q, out_n_far)
                np_h = to_host(q, out_n_p2p)
                tp_h = to_host(q, top_b)
                n_far_w = int(nf_h.sum())
                n_p2p_w = int(np_h.sum())
                tot_far += n_far_w
                tot_p2p += n_p2p_w
                cur_peak = int(tp_h.max())
                peak_stk = max(peak_stk, cur_peak)

                n_tpts = int(t_pts_dev.shape[0])
                if n_p2p_w > 0:
                    if self.dim == 3:
                        assert pz_dev is not None
                        _launch_ocl_schedule(
                            sched_p2p,
                            q,
                            n_items=n_tpts,
                            target_pts=t_pts_dev,
                            pt_leaf_slot=t_slots_dev,
                            p2p_boxes=out_p2p,
                            n_p2p=out_n_p2p,
                            box_starts=starts_dev,
                            box_ends=ends_dev,
                            pts_x=px_dev,
                            pts_y=py_dev,
                            pts_z=pz_dev,
                            charges=chg_dev,
                            pot=pot_dev,
                            max_ppl=self.max_leaf_particles,
                        )
                    else:
                        _launch_ocl_schedule(
                            sched_p2p,
                            q,
                            n_items=n_tpts,
                            target_pts=t_pts_dev,
                            pt_leaf_slot=t_slots_dev,
                            p2p_boxes=out_p2p,
                            n_p2p=out_n_p2p,
                            box_starts=starts_dev,
                            box_ends=ends_dev,
                            pts_x=px_dev,
                            pts_y=py_dev,
                            charges=chg_dev,
                            pot=pot_dev,
                            max_ppl=self.max_leaf_particles,
                        )
                if n_far_w > 0:
                    if self.dim == 3:
                        assert pz_dev is not None
                        _launch_ocl_schedule(
                            sched_m2p,
                            q,
                            n_items=n_tpts,
                            target_pts=t_pts_dev,
                            pt_leaf_slot=t_slots_dev,
                            far_boxes=out_far,
                            n_far=out_n_far,
                            box_centers=centers_dev,
                            box_half_widths=hw_dev,
                            mp_c=mp_a_dev,
                            mp_s=mp_b_dev,
                            pts_x=px_dev,
                            pts_y=py_dev,
                            pts_z=pz_dev,
                            work_st=work_st_dev,
                            pot=pot_dev,
                            order_p=self.order,
                        )
                    else:
                        _launch_ocl_schedule(
                            sched_m2p,
                            q,
                            n_items=n_tpts,
                            target_pts=t_pts_dev,
                            pt_leaf_slot=t_slots_dev,
                            far_boxes=out_far,
                            n_far=out_n_far,
                            box_centers=centers_dev,
                            box_half_widths=hw_dev,
                            mp_re=mp_a_dev,
                            mp_im=mp_b_dev,
                            pts_x=px_dev,
                            pts_y=py_dev,
                            work_st=work_st_dev,
                            pot=pot_dev,
                            order_p=self.order,
                        )

                stk_a, stk_b = stk_b, stk_a
                top_a, top_b = top_b, top_a
                waves += 1
                if cur_peak == 0:
                    break

            if overflowed:
                cur_stack_cap *= 2
                continue
            if cur_peak > 0:
                rem_top = to_host(q, top_a)
                n_rem = int(np.count_nonzero(rem_top > 0))
                raise RuntimeError(
                    f"Cooperative dual-tree walk did not finish within "
                    f"max_waves={max_waves} ({n_rem} target leaves still "
                    f"have pending source boxes)"
                )
            q.finish()
            return (
                to_host(q, pot_dev).astype(np.float64, copy=False),
                waves,
                tot_far,
                tot_p2p,
                peak_stk,
                cur_stack_cap,
            )

    def _eval_numpy(
        self,
        t_leaves: np.ndarray,
        q_sorted: np.ndarray,
        mp_a: np.ndarray,
        mp_b: np.ndarray,
        hw: np.ndarray,
        max_waves: int,
    ) -> tuple[np.ndarray, int, int, int, int, int]:
        """Pure-NumPy reference for the Stage-3 bounded-stack dual-tree walk."""
        tree = self.tree
        pot = np.zeros(tree.n_particles, dtype=np.float64)
        pts = tree.sorted_points
        inv_theta = 1.0 / self.theta
        tot_far = 0
        tot_p2p = 0
        peak_stk = 1
        max_w = 0
        inv_2pi = -0.5 / math.pi
        init_stack_cap = max(_COOP_STACK_CAP, 7 * tree.n_levels + 64)

        for t_raw in t_leaves.tolist():
            t = int(t_raw)
            t0, t1 = int(tree.box_starts[t]), int(tree.box_ends[t])
            if t1 <= t0:
                continue
            ct = tree.centers[:, t]
            rt = float(self.box_radii[t])
            t_pts = pts[t0:t1]
            t_pot = np.zeros(t1 - t0, dtype=np.float64)

            stk = [0]
            waves = 0
            while stk and waves < max_waves:
                peak_stk = max(peak_stk, len(stk))
                pop_cap = 1 if len(stk) > init_stack_cap - 64 else min(4, len(stk))
                parents_pop = [stk.pop() for _ in range(pop_cap)]
                for ps in reversed(parents_pop):
                    nc = int(self.child_counts[ps])
                    cands = (
                        [ps]
                        if nc == 0
                        else [int(self.packed_children[ps, k]) for k in range(nc)]
                    )
                    for sb in cands:
                        diff = ct - tree.centers[:, sb]
                        d2 = float(np.dot(diff, diff))
                        thresh = rt + float(self.box_radii[sb]) * inv_theta
                        if sb != t and d2 >= thresh * thresh:
                            tot_far += 1
                            hw_s = float(hw[sb])
                            if self.dim == 3:
                                t_pot += _eval_3d_m2p_np(
                                    t_pts,
                                    tree.centers[:, sb],
                                    hw_s,
                                    mp_a[sb],
                                    mp_b[sb],
                                    self.order,
                                )
                            else:
                                dz_raw = (t_pts[:, 0] - tree.centers[0, sb]) + 1j * (
                                    t_pts[:, 1] - tree.centers[1, sb]
                                )
                                w = hw_s / dz_raw
                                acc = np.zeros(t1 - t0, dtype=np.complex128)
                                for k in range(self.order, 0, -1):
                                    c_k = mp_a[sb, k] + 1j * mp_b[sb, k]
                                    acc = (acc + c_k) * w
                                t_pot += inv_2pi * (
                                    mp_a[sb, 0] * np.log(np.abs(dz_raw)) + acc.real
                                )
                        elif int(self.child_counts[sb]) == 0:
                            tot_p2p += 1
                            s0, s1 = int(tree.box_starts[sb]), int(tree.box_ends[sb])
                            s_pts = pts[s0:s1]
                            s_q = q_sorted[s0:s1]
                            dd = t_pts[:, None, :] - s_pts[None, :, :]
                            r2 = np.sum(dd * dd, axis=2)
                            if sb == t:
                                np.fill_diagonal(r2, 1.0)
                                mask = ~np.eye(t1 - t0, dtype=bool)
                            else:
                                mask = np.ones((t1 - t0, s1 - s0), dtype=bool)
                            if self.dim == 3:
                                kmat = np.where(mask, 1.0 / np.sqrt(r2), 0.0)
                            else:
                                kmat = np.where(
                                    mask, (-0.25 / math.pi) * np.log(r2), 0.0
                                )
                            t_pot += kmat @ s_q
                        else:
                            stk.append(sb)
                waves += 1
            if stk:
                raise RuntimeError(
                    f"Cooperative dual-tree walk did not finish within "
                    f"max_waves={max_waves} (target leaf {t} still has "
                    f"{len(stk)} pending source boxes)"
                )
            pot[t0:t1] = t_pot
            max_w = max(max_w, waves)

        return (
            pot,
            max_w,
            tot_far,
            tot_p2p,
            peak_stk,
            max(init_stack_cap, peak_stk),
        )

def _eval_3d_m2p_np(
    t_pts: np.ndarray,
    center: np.ndarray,
    hw: float,
    mp_c: np.ndarray,
    mp_s: np.ndarray,
    order_p: int,
) -> np.ndarray:
    """Evaluate 3D real solid-harmonic M2P at *t_pts* from one source box."""
    inv_hw = 1.0 / hw
    dx = (t_pts[:, 0] - center[0]) * inv_hw
    dy = (t_pts[:, 1] - center[1]) * inv_hw
    dz = (t_pts[:, 2] - center[2]) * inv_hw
    r2 = dx * dx + dy * dy + dz * dz
    inv_r = 1.0 / np.sqrt(r2)
    u = 1.0 / r2
    sm_c = inv_r.copy()
    sm_s = np.zeros_like(inv_r)
    acc = np.zeros_like(inv_r)
    for m in range(order_p + 1):
        if m > 0:
            fac_m = float(2 * m - 1) * u
            nc = fac_m * (dx * sm_c - dy * sm_s)
            ns = fac_m * (dy * sm_c + dx * sm_s)
            sm_c, sm_s = nc, ns
        s0c, s0s = sm_c, sm_s
        idx_mm = (m * (m + 1)) // 2 + m
        acc += mp_c[idx_mm] * s0c + mp_s[idx_mm] * s0s
        if m + 1 <= order_p:
            fac_sub = float(2 * m + 1) * u * dz
            s1c = fac_sub * s0c
            s1s = fac_sub * s0s
            idx_m1 = ((m + 1) * (m + 2)) // 2 + m
            acc += mp_c[idx_m1] * s1c + mp_s[idx_m1] * s1s
            for n_ord in range(m + 2, order_p + 1):
                a_n = float(2 * n_ord - 1) * dz
                b_n = float((n_ord - 1 + m) * (n_ord - 1 - m))
                nc = u * (a_n * s1c - b_n * s0c)
                ns = u * (a_n * s1s - b_n * s0s)
                s0c, s0s = s1c, s1s
                s1c, s1s = nc, ns
                idx_nm = (n_ord * (n_ord + 1)) // 2 + m
                acc += mp_c[idx_nm] * nc + mp_s[idx_nm] * ns
    return acc * inv_hw

def cooperative_dual_tree_eval(
    points: np.ndarray,
    charges: np.ndarray,
    *,
    tree: DeviceTree | None = None,
    dim: int | None = None,
    max_particles_per_leaf: int = 16,
    order: int | None = None,
    theta: float | None = None,
    backend: DeviceBackend = "auto",
    queue: Any | None = None,
    transform: str = "auto",
    target_box_ids: np.ndarray | None = None,
) -> CooperativeEvalResult:
    """Evaluate 2D/3D Laplace potentials via Stage-3 32-lane cooperative walk.

    Builds a :class:`DeviceTree` via Stage 1 when *tree* is ``None``, then
    executes the bounded ``< 1 KiB`` stack cooperative walk firing fused P2P
    and high-order M2P directly with zero global CSR interaction lists.
    """
    active_tree = (
        build_device_tree(
            points,
            dim=dim,
            max_particles_per_leaf=max_particles_per_leaf,
            backend=backend,
            queue=queue,
            transform=transform,
        )
        if tree is None
        else tree
    )
    evaluator = DeviceCooperativeDualTree(
        active_tree,
        order=order,
        theta=theta,
        backend=backend,
        queue=queue,
        transform=transform,
    )
    return evaluator.evaluate(charges, target_box_ids=target_box_ids)
