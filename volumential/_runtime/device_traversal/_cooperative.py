# SPDX-License-Identifier: MIT
"""Stage 3 32-lane cooperative fused dual-tree walk and multipoles."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from volumential._runtime.device_traversal._backend import (
    _C_WALK_LEAF_BATCH,
    _COOP_LANES,
    _COOP_STACK_CAP,
    DeviceBackend,
    ResolvedDeviceBackend,
    resolve_device_backend,
)
from volumential._runtime.device_traversal._schedules import _DeviceExec
from volumential._runtime.device_traversal._tree import DeviceTree, build_device_tree
from volumential._runtime.traversal._dtt import _segmented_offsets


def _pack_children_from_tree(children: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack non-zero child IDs contiguously into ``(packed_children, counts)``."""
    n_ch, n_boxes = int(children.shape[0]), int(children.shape[1])
    packed, counts = np.zeros((n_boxes, n_ch), np.int32), np.zeros(n_boxes, np.int32)
    ch_t = children.T
    for slot in range(n_ch):
        if (rows := np.flatnonzero((cid := ch_t[:, slot]) > 0)).size > 0:
            packed[rows, counts[rows]] = cid[rows]
            counts[rows] += 1
    return packed, counts


def _leaf_particle_map(
    tree: DeviceTree, leaves: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(particle_ids, leaf_slot_ids)`` for all particles in *leaves*."""
    l_st = tree.box_starts[leaves]
    cnts = (tree.box_ends[leaves] - l_st).astype(np.int64)
    if (offs := _segmented_offsets(cnts)).size == 0:
        e = np.empty(0, dtype=np.int32)
        return e, e
    return (
        np.ascontiguousarray((np.repeat(l_st, cnts) + offs).astype(np.int32)),
        np.ascontiguousarray(
            np.repeat(np.arange(leaves.shape[0], dtype=np.int32), cnts)
        ),
    )


def _box_half_widths(tree: DeviceTree) -> np.ndarray:
    """Return per-box half-widths ``0.5 * root_extent / 2**level``."""
    scales = (np.int64(1) << tree.levels.astype(np.int64)).astype(np.float64)
    return np.ascontiguousarray(0.5 * tree.root_extent / scales, dtype=np.float64)


def _upward_m2m_pass(tree: DeviceTree, mp: np.ndarray, apply_oct: Any) -> None:
    """Run generic bottom-up M2M accumulation over tree levels and octants."""
    for lev in range(tree.n_levels - 1, 0, -1):
        b0 = int(tree.level_start_box_nrs[lev])
        b1 = int(tree.level_start_box_nrs[lev + 1])
        if b1 <= b0:
            continue
        bids = np.arange(b0, b1, dtype=np.int32)
        octs, pids = tree.child_octant[bids], tree.parents[bids]
        for oct_id in range(1 << tree.dim):
            if np.any(mask := octs == oct_id):
                np.add.at(mp, pids[mask], apply_oct(oct_id, mp[bids[mask]]))


def _build_multipoles_3d_solid_harmonics(
    tree: DeviceTree, charges_sorted: np.ndarray, order_p: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute scale-invariant 3D real solid-harmonic multipoles (P2M + M2M)."""
    n_boxes, n_coeff = tree.n_boxes, ((order_p + 1) * (order_p + 2)) // 2
    hw = _box_half_widths(tree)
    mp_c, mp_s = np.zeros((n_boxes, n_coeff)), np.zeros((n_boxes, n_coeff))

    pt_ids, leaf_slots = _leaf_particle_map(tree, tree.leaf_box_ids)
    if pt_ids.size > 0:
        b_pt = tree.leaf_box_ids[leaf_slots]
        dxyz = (
            tree.sorted_points[pt_ids] - tree.centers[:, b_pt].T
        ) / hw[b_pt, None]
        dx, dy, dz = dxyz[:, 0], dxyz[:, 1], dxyz[:, 2]
        r2, q = dx * dx + dy * dy + dz * dz, charges_sorted[pt_ids]
        rc_d, rs_d = np.ones(pt_ids.size), np.zeros(pt_ids.size)

        def _acc(
            idx: int, w_m: float, rc: np.ndarray, rs: np.ndarray, m: int
        ) -> None:
            mp_c[:, idx] = np.bincount(
                b_pt, weights=w_m * q * rc, minlength=n_boxes
            )
            if m > 0:
                mp_s[:, idx] = np.bincount(
                    b_pt, weights=w_m * q * rs, minlength=n_boxes
                )

        for m in range(order_p + 1):
            if m > 0:
                inv_2m = 0.5 / float(m)
                rc_d, rs_d = (
                    (dx * rc_d - dy * rs_d) * inv_2m,
                    (dy * rc_d + dx * rs_d) * inv_2m,
                )
            w_m, r0c, r0s = (1.0 if m == 0 else 2.0), rc_d, rs_d
            _acc((m * (m + 1)) // 2 + m, w_m, r0c, r0s, m)
            if m + 1 <= order_p:
                r1c, r1s = dz * r0c, dz * r0s
                _acc(((m + 1) * (m + 2)) // 2 + m, w_m, r1c, r1s, m)
                for n_ord in range(m + 2, order_p + 1):
                    inv_den = 1.0 / float((n_ord + m) * (n_ord - m))
                    a_n = float(2 * n_ord - 1) * dz
                    r2c = (a_n * r1c - r2 * r0c) * inv_den
                    r2s = (a_n * r1s - r2 * r0s) * inv_den
                    r0c, r0s, r1c, r1s = r1c, r1s, r2c, r2s
                    _acc((n_ord * (n_ord + 1)) // 2 + m, w_m, r1c, r1s, m)

    idx_n = np.asarray(
        [n for n in range(order_p + 1) for _ in range(n + 1)], np.int32
    )
    idx_m = np.asarray(
        [m for n in range(order_p + 1) for m in range(n + 1)], np.int32
    )
    w_arr, scale_h = np.where(idx_m == 0, 1.0, 2.0), 0.5 ** idx_n.astype(np.float64)
    mp_raw = (mp_c + 1j * mp_s) / w_arr[None, :]
    t_pos, t_conj = _precompute_3d_m2m_shift_harmonics(order_p)
    _upward_m2m_pass(
        tree, mp_raw,
        lambda oid, m_c: (
            (mc := m_c * scale_h[None, :]) @ t_pos[oid].T
            + np.conj(mc) @ t_conj[oid].T
        ),
    )
    mp_sc = mp_raw * w_arr[None, :]
    return np.ascontiguousarray(mp_sc.real), np.ascontiguousarray(mp_sc.imag), hw


@lru_cache(maxsize=8)
def _precompute_3d_m2m_shift_harmonics(
    order_p: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute exact ``(T_pos, T_conj)`` M2M matrices for all 8 3D octants."""
    nc = ((order_p + 1) * (order_p + 2)) // 2
    t_pos = np.zeros((8, nc, nc), np.complex128)
    t_conj = np.zeros((8, nc, nc), np.complex128)
    for oid in range(8):
        sx, sy, sz = (0.5 if (oid & b) else -0.5 for b in (1, 2, 4))
        r2 = sx * sx + sy * sy + sz * sz
        rd = np.zeros((order_p + 1, order_p + 1), np.complex128)
        rd[0, 0] = 1.0
        for m in range(1, order_p + 1):
            rd[m, m] = ((sx + 1j * sy) / (2.0 * m)) * rd[m - 1, m - 1]
        for m in range(order_p + 1):
            if m + 1 <= order_p:
                rd[m + 1, m] = sz * rd[m, m]
            for n in range(m + 2, order_p + 1):
                num = (2 * n - 1) * sz * rd[n - 1, m] - r2 * rd[n - 2, m]
                rd[n, m] = num / float((n + m) * (n - m))
        for n in range(order_p + 1):
            for m in range(n + 1):
                out_i = (n * (n + 1)) // 2 + m
                for j in range(n + 1):
                    j_off = (j * (j + 1)) // 2
                    for k in range(-j, j + 1):
                        if abs(mk := m - k) <= n - j:
                            val = (
                                complex(rd[n - j, mk])
                                if mk >= 0
                                else ((-1) ** (-mk))
                                * complex(np.conj(rd[n - j, -mk]))
                            )
                            if k >= 0:
                                t_pos[oid, out_i, j_off + k] += val
                            else:
                                sgn = -1.0 if ((-k) & 1) else 1.0
                                t_conj[oid, out_i, j_off - k] += sgn * val
    return t_pos, t_conj


def _build_multipoles_2d_laurent(
    tree: DeviceTree, charges_sorted: np.ndarray, order_p: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute scale-invariant 2D complex Laurent multipoles (P2M + M2M)."""
    n_boxes, hw = tree.n_boxes, _box_half_widths(tree)
    mp = np.zeros((n_boxes, order_p + 1), dtype=np.complex128)
    pt_ids, leaf_slots = _leaf_particle_map(tree, tree.leaf_box_ids)
    if pt_ids.size > 0:
        b_pt = tree.leaf_box_ids[leaf_slots]
        ps, cs = tree.sorted_points[pt_ids], tree.centers[:, b_pt].T
        dz = ((ps[:, 0] - cs[:, 0]) + 1j * (ps[:, 1] - cs[:, 1])) / hw[b_pt]
        q = charges_sorted[pt_ids]
        mp[:, 0] = np.bincount(b_pt, weights=q, minlength=n_boxes)
        zk = np.ones_like(dz)
        for k in range(1, order_p + 1):
            zk, w = zk * dz, -q / float(k)
            mr = np.bincount(b_pt, weights=w * zk.real, minlength=n_boxes)
            mi = np.bincount(b_pt, weights=w * zk.imag, minlength=n_boxes)
            mp[:, k] = mr + 1j * mi
    m2m_2d = _precompute_2d_m2m_matrices(order_p)
    _upward_m2m_pass(tree, mp, lambda oid, m_c: m_c @ m2m_2d[oid].T)
    return np.ascontiguousarray(mp.real), np.ascontiguousarray(mp.imag), hw


@lru_cache(maxsize=8)
def _precompute_2d_m2m_matrices(order_p: int) -> np.ndarray:
    """Precompute exact 2D Laurent M2M translation matrices for 4 quadrants."""
    mats = np.zeros((4, order_p + 1, order_p + 1), dtype=np.complex128)
    for oid in range(4):
        z0 = complex(0.5 if (oid & 1) else -0.5, 0.5 if (oid & 2) else -0.5)
        mats[oid, 0, 0] = 1.0
        for lo in range(1, order_p + 1):
            mats[oid, lo, 0] = -(z0**lo) / float(lo)
            for k in range(1, lo + 1):
                c_lk = float(math.comb(lo - 1, k - 1))
                mats[oid, lo, k] = (0.5**k) * c_lk * (z0 ** (lo - k))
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
    """Stage-3 32-lane cooperative fused dual-tree evaluator (Bonsai++)."""

    def __init__(
        self, tree: DeviceTree, *, order: int | None = None,
        theta: float | None = None, backend: DeviceBackend = "auto",
        queue: Any | None = None, transform: str = "auto",
    ) -> None:
        """Initialize the cooperative dual-tree evaluator on *tree*."""
        self.tree, self.dim = tree, tree.dim
        self.order = int((22 if self.dim == 2 else 16) if order is None else order)
        self.theta = float(
            (0.24 if self.dim == 2 else 0.22) if theta is None else theta
        )
        if not (0.0 < self.theta < 1.0):
            raise ValueError(f"theta must be in (0, 1), got {self.theta!r}")
        self.backend: DeviceBackend = backend
        self.queue, self.transform = queue, transform
        self.packed_children, self.child_counts = _pack_children_from_tree(
            tree.children
        )
        self.box_half_widths = _box_half_widths(tree)
        self.box_radii = np.ascontiguousarray(
            math.sqrt(float(self.dim)) * self.box_half_widths
        )
        lcnt = tree.box_ends[tree.leaf_box_ids] - tree.box_starts[tree.leaf_box_ids]
        self.max_leaf_particles = int(lcnt.max()) if lcnt.size > 0 else 1

    def evaluate(
        self, charges: np.ndarray, *, target_box_ids: np.ndarray | None = None,
        max_waves: int = 2048,
    ) -> CooperativeEvalResult:
        """Evaluate exact-order Laplace potentials for all or brick-local targets."""
        q_in = np.ascontiguousarray(charges, dtype=np.float64).reshape(-1)
        if q_in.shape[0] != self.tree.n_particles:
            raise ValueError(
                f"charges len {q_in.shape[0]} != {self.tree.n_particles}"
            )
        q_sorted = np.ascontiguousarray(q_in[self.tree.particle_perm], np.float64)
        t_leaves = (
            self.tree.leaf_box_ids
            if target_box_ids is None
            else np.ascontiguousarray(target_box_ids, dtype=np.int32)
        )
        resolved = resolve_device_backend(self.backend, queue=self.queue)
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        mp_fn = (
            _build_multipoles_3d_solid_harmonics
            if self.dim == 3
            else _build_multipoles_2d_laurent
        )
        mp_a, mp_b, hw = mp_fn(self.tree, q_sorted, self.order)
        timings["upward_p2m_m2m"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        if resolved in ("opencl", "loopty-c"):
            ex = _DeviceExec(resolved, queue=self.queue, transform=self.transform)
            res = self._eval_device(
                ex, t_leaves, q_sorted, mp_a, mp_b, hw, max_waves
            )
        else:
            res = self._eval_numpy(t_leaves, q_sorted, mp_a, mp_b, hw, max_waves)
        pot_sorted, n_waves, tot_far, tot_p2p, peak_stk, used_cap = res
        timings["cooperative_fused_walk"] = time.perf_counter() - t0

        pot_orig = np.zeros(self.tree.n_particles, dtype=np.float64)
        pot_orig[self.tree.particle_perm] = pot_sorted
        return CooperativeEvalResult(
            pot_orig, n_waves, tot_far, tot_p2p, peak_stk, used_cap, used_cap * 4,
            self.order, self.theta, resolved, timings,
        )

    def _alloc_batch_work(
        self, ex: _DeviceExec, leaves: np.ndarray, st_cols: int
    ) -> tuple[Any, Any, Any, Any, Any, np.ndarray, Any, Any, Any]:
        """Allocate per-wave ballot outputs and particle scratch for *leaves*."""
        nb = int(leaves.shape[0])
        b_pts, b_slots = _leaf_particle_map(self.tree, leaves)
        return (
            ex.empty((nb, 32), np.int32), ex.empty(nb, np.int32),
            ex.empty((nb, 32), np.int32), ex.empty(nb, np.int32),
            ex.empty(nb, np.int32), b_pts, ex.to_dev(b_pts), ex.to_dev(b_slots),
            ex.zeros((max(1, b_pts.shape[0]), st_cols), np.float64),
        )

    def _eval_device(
        self, ex: _DeviceExec, t_leaves: np.ndarray, q_sorted: np.ndarray,
        mp_a: np.ndarray, mp_b: np.ndarray, hw: np.ndarray, max_waves: int,
    ) -> tuple[np.ndarray, int, int, int, int, int]:
        """Run 32-lane cooperative fused walk identically on Native-C or OpenCL."""
        tree = self.tree
        init_cap = max(_COOP_STACK_CAP, 7 * tree.n_levels + 64)
        if (n_tot := int(t_leaves.shape[0])) == 0:
            return np.zeros(tree.n_particles), 0, 0, 0, 0, init_cap

        centers_d, radii_d = ex.to_dev(tree.centers), ex.to_dev(self.box_radii)
        pchild_d = ex.to_dev(self.packed_children)
        ccnt_d = ex.to_dev(self.child_counts)
        starts_d, ends_d = ex.to_dev(tree.box_starts), ex.to_dev(tree.box_ends)
        pts_d, chg_d = ex.to_dev(tree.sorted_points, np.float64), ex.to_dev(q_sorted)
        hw_d, mp_a_d, mp_b_d = ex.to_dev(hw), ex.to_dev(mp_a), ex.to_dev(mp_b)
        pot_d = ex.zeros(tree.n_particles, np.float64)

        p2p_name, m2p_name = f"fused_p2p_{self.dim}d", f"fused_m2p_{self.dim}d"
        st_cols, inv_theta = (14 if self.dim == 3 else 6), 1.0 / self.theta
        batch_sz = n_tot if ex.is_opencl else _C_WALK_LEAF_BATCH
        max_w, tot_far, tot_p2p, peak_stk, used_cap = 0, 0, 0, 1, init_cap

        for b0 in range(0, n_tot, batch_sz):
            orig_leaves = np.ascontiguousarray(
                t_leaves[b0 : b0 + batch_sz], np.int32
            )
            orig_pts, _ = _leaf_particle_map(tree, orig_leaves)
            if orig_pts.size == 0:
                continue
            cur_cap = init_cap
            while True:
                if ex.is_opencl:
                    pot_d = ex.zeros(tree.n_particles, np.float64)
                batch_leaves, nb = orig_leaves, int(orig_leaves.shape[0])
                stk_h = np.full((nb, cur_cap), -1, dtype=np.int32)
                stk_h[:, 0] = 0
                stk_a, stk_b = ex.to_dev(stk_h), ex.empty((nb, cur_cap), np.int32)
                top_a = ex.to_dev(np.ones(nb, np.int32))
                top_b = ex.empty(nb, np.int32)
                tl_d = ex.to_dev(batch_leaves)
                (
                    out_far, out_n_far, out_p2p, out_n_p2p, out_ovf,
                    b_pts, b_pts_d, b_slots_d, work_st_d,
                ) = self._alloc_batch_work(ex, batch_leaves, st_cols)

                waves = b_far = b_p2p = 0
                b_peak, cur_peak, ovf = 1, 1, False
                while waves < max_waves:
                    if not ex.is_opencl:
                        if (act := np.flatnonzero(top_a > 0)).size == 0:
                            break
                        if act.size < nb:
                            batch_leaves = np.ascontiguousarray(batch_leaves[act])
                            tl_d, nb = batch_leaves, int(act.size)
                            stk_a = np.ascontiguousarray(stk_a[act])
                            top_a = np.ascontiguousarray(top_a[act])
                            stk_b, top_b = np.empty_like(stk_a), np.empty_like(top_a)
                            (
                                out_far, out_n_far, out_p2p, out_n_p2p, out_ovf,
                                b_pts, b_pts_d, b_slots_d, work_st_d,
                            ) = self._alloc_batch_work(ex, batch_leaves, st_cols)

                    ex.run_coop_step(
                        n_groups=nb, target_leaves=tl_d, box_centers=centers_d,
                        box_radii=radii_d, packed_children=pchild_d,
                        child_counts=ccnt_d, stk_in=stk_a, top_in=top_a,
                        stk_out=stk_b, top_out=top_b, out_far=out_far,
                        out_n_far=out_n_far, out_p2p=out_p2p, out_n_p2p=out_n_p2p,
                        out_overflow=out_ovf, inv_theta=inv_theta, lanes=_COOP_LANES,
                    )
                    if int(ex.to_host(out_ovf).max()) > 0:
                        ovf = True
                        break
                    nf_w = int(ex.to_host(out_n_far).sum())
                    np_w = int(ex.to_host(out_n_p2p).sum())
                    cur_peak = int(ex.to_host(top_b).max()) if nb > 0 else 0
                    b_far, b_p2p = b_far + nf_w, b_p2p + np_w
                    b_peak = max(b_peak, cur_peak)
                    n_tp = int(b_pts.shape[0])
                    if np_w > 0 and n_tp > 0:
                        ex.run(
                            p2p_name, n_items=n_tp, target_pts=b_pts_d,
                            pt_leaf_slot=b_slots_d, p2p_boxes=out_p2p,
                            n_p2p=out_n_p2p, box_starts=starts_d, box_ends=ends_d,
                            pts=pts_d, charges=chg_d, pot=pot_d,
                            max_ppl=self.max_leaf_particles,
                        )
                    if nf_w > 0 and n_tp > 0:
                        ws = work_st_d if ex.is_opencl else work_st_d[:n_tp]
                        ex.run(
                            m2p_name, n_items=n_tp, target_pts=b_pts_d,
                            pt_leaf_slot=b_slots_d, far_boxes=out_far,
                            n_far=out_n_far, box_centers=centers_d,
                            box_half_widths=hw_d, mp_a=mp_a_d, mp_b=mp_b_d,
                            pts=pts_d, work_st=ws, pot=pot_d, order_p=self.order,
                        )
                    stk_a, stk_b, top_a, top_b = stk_b, stk_a, top_b, top_a
                    waves += 1
                    if cur_peak == 0:
                        break

                if ovf:
                    if not ex.is_opencl:
                        pot_d[orig_pts] = 0.0
                    cur_cap *= 2
                    continue
                if cur_peak > 0:
                    n_rem = int(np.count_nonzero(ex.to_host(top_a) > 0))
                    raise RuntimeError(
                        f"walk exceeded max_waves={max_waves} ({n_rem} pending)"
                    )
                tot_far, tot_p2p = tot_far + b_far, tot_p2p + b_p2p
                peak_stk, max_w = max(peak_stk, b_peak), max(max_w, waves)
                used_cap = max(used_cap, cur_cap)
                break

        ex.finish()
        pot_h = ex.to_host(pot_d, np.float64)
        return pot_h, max_w, tot_far, tot_p2p, peak_stk, used_cap

    def _eval_numpy(
        self, t_leaves: np.ndarray, q_sorted: np.ndarray, mp_a: np.ndarray,
        mp_b: np.ndarray, hw: np.ndarray, max_waves: int,
    ) -> tuple[np.ndarray, int, int, int, int, int]:
        """Pure-NumPy reference for the Stage-3 bounded-stack dual-tree walk."""
        tree, pts = self.tree, self.tree.sorted_points
        pot = np.zeros(tree.n_particles, dtype=np.float64)
        inv_theta, inv_2pi = 1.0 / self.theta, -0.5 / math.pi
        init_cap = max(_COOP_STACK_CAP, 7 * tree.n_levels + 64)
        tot_far = tot_p2p = max_w = 0
        peak_stk = 1

        for t_raw in t_leaves.tolist():
            t = int(t_raw)
            t0, t1 = int(tree.box_starts[t]), int(tree.box_ends[t])
            if t1 <= t0:
                continue
            ct, rt = tree.centers[:, t], float(self.box_radii[t])
            t_pts = pts[t0:t1]
            t_pot, stk, waves = np.zeros(t1 - t0), [0], 0
            while stk and waves < max_waves:
                peak_stk = max(peak_stk, len(stk))
                pop_cap = 1 if len(stk) > init_cap - 64 else min(4, len(stk))
                for ps in reversed([stk.pop() for _ in range(pop_cap)]):
                    nc = int(self.child_counts[ps])
                    cands = (
                        [ps]
                        if nc == 0
                        else [int(self.packed_children[ps, k]) for k in range(nc)]
                    )
                    for sb in cands:
                        diff = ct - tree.centers[:, sb]
                        thresh = rt + float(self.box_radii[sb]) * inv_theta
                        if sb != t and float(np.dot(diff, diff)) >= thresh * thresh:
                            tot_far += 1
                            if self.dim == 3:
                                t_pot += _eval_3d_m2p_np(
                                    t_pts, tree.centers[:, sb], float(hw[sb]),
                                    mp_a[sb], mp_b[sb], self.order,
                                )
                            else:
                                c_s = tree.centers[:, sb]
                                dz_r = (t_pts[:, 0] - c_s[0]) + 1j * (
                                    t_pts[:, 1] - c_s[1]
                                )
                                w = float(hw[sb]) / dz_r
                                acc = np.zeros(t1 - t0, np.complex128)
                                for k in range(self.order, 0, -1):
                                    acc = (acc + mp_a[sb, k] + 1j * mp_b[sb, k]) * w
                                t_pot += inv_2pi * (
                                    mp_a[sb, 0] * np.log(np.abs(dz_r)) + acc.real
                                )
                        elif int(self.child_counts[sb]) == 0:
                            tot_p2p += 1
                            s0, s1 = int(tree.box_starts[sb]), int(tree.box_ends[sb])
                            dd = t_pts[:, None, :] - pts[s0:s1][None, :, :]
                            r2 = np.sum(dd * dd, axis=2)
                            if sb == t:
                                np.fill_diagonal(r2, 1.0)
                                mask = ~np.eye(t1 - t0, dtype=bool)
                            else:
                                mask = np.ones((t1 - t0, s1 - s0), dtype=bool)
                            kern_v = (
                                1.0 / np.sqrt(r2)
                                if self.dim == 3
                                else (-0.25 / math.pi) * np.log(r2)
                            )
                            t_pot += np.where(mask, kern_v, 0.0) @ q_sorted[s0:s1]
                        else:
                            stk.append(sb)
                waves += 1
            if stk:
                raise RuntimeError(f"walk exceeded max_waves={max_waves}")
            pot[t0:t1], max_w = t_pot, max(max_w, waves)
        return pot, max_w, tot_far, tot_p2p, peak_stk, max(init_cap, peak_stk)


def _eval_3d_m2p_np(
    t_pts: np.ndarray, center: np.ndarray, hw: float,
    mp_c: np.ndarray, mp_s: np.ndarray, order_p: int,
) -> np.ndarray:
    """Evaluate 3D real solid-harmonic M2P at *t_pts* from one source box."""
    inv_hw = 1.0 / hw
    dx, dy, dz = ((t_pts[:, ax] - center[ax]) * inv_hw for ax in range(3))
    r2 = dx * dx + dy * dy + dz * dz
    inv_r, u = 1.0 / np.sqrt(r2), 1.0 / r2
    sm_c, sm_s, acc = inv_r.copy(), np.zeros_like(inv_r), np.zeros_like(inv_r)
    for m in range(order_p + 1):
        if m > 0:
            fm = float(2 * m - 1) * u
            sm_c, sm_s = fm * (dx * sm_c - dy * sm_s), fm * (dy * sm_c + dx * sm_s)
        s0c, s0s, i0 = sm_c, sm_s, (m * (m + 1)) // 2 + m
        acc += mp_c[i0] * s0c + mp_s[i0] * s0s
        if m + 1 <= order_p:
            fs = float(2 * m + 1) * u * dz
            s1c, s1s, i1 = fs * s0c, fs * s0s, ((m + 1) * (m + 2)) // 2 + m
            acc += mp_c[i1] * s1c + mp_s[i1] * s1s
            for no in range(m + 2, order_p + 1):
                an, bn = float(2 * no - 1) * dz, float((no - 1 + m) * (no - 1 - m))
                nc, ns = u * (an * s1c - bn * s0c), u * (an * s1s - bn * s0s)
                s0c, s0s, s1c, s1s = s1c, s1s, nc, ns
                inm = (no * (no + 1)) // 2 + m
                acc += mp_c[inm] * nc + mp_s[inm] * ns
    return acc * inv_hw


def cooperative_dual_tree_eval(
    points: np.ndarray, charges: np.ndarray, *, tree: DeviceTree | None = None,
    dim: int | None = None, max_particles_per_leaf: int = 16,
    order: int | None = None, theta: float | None = None,
    backend: DeviceBackend = "auto", queue: Any | None = None,
    transform: str = "auto", target_box_ids: np.ndarray | None = None,
) -> CooperativeEvalResult:
    """Evaluate 2D/3D Laplace potentials via Stage-3 32-lane cooperative walk."""
    active_tree = (
        build_device_tree(
            points, dim=dim, max_particles_per_leaf=max_particles_per_leaf,
            backend=backend, queue=queue, transform=transform,
        )
        if tree is None
        else tree
    )
    return DeviceCooperativeDualTree(
        active_tree, order=order, theta=theta,
        backend=backend, queue=queue, transform=transform,
    ).evaluate(charges, target_box_ids=target_box_ids)
