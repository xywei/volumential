# SPDX-License-Identifier: MIT
"""Pure-host uniform and 2:1-graded adaptive 3D volume octree."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.fast_volume_pareto.topology import (
    SparseSweepTopology,
    build_sparse_sweep_topology,
    build_uniform_sweep_topology,
)
from volumential.fmm.fast_volume_pareto.types import _SHIFT_Q4_TO_IDX
from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d_all,
)


@dataclass(frozen=True)
class CrossLevelPairGroup:
    """CSR-grouped cross-level ``Delta ell = +/-1`` leaf-pair list."""

    tgt_leaf_ids: np.ndarray  # (n_groups,) int32
    group_starts: np.ndarray  # (n_groups + 1,) int32
    pair_src_leaf: np.ndarray  # (n_pairs,) int32
    pair_sx: np.ndarray  # (n_pairs,) int32 shift index in 0..5
    pair_sy: np.ndarray  # (n_pairs,) int32
    pair_sz: np.ndarray  # (n_pairs,) int32
    pair_coarse_level: np.ndarray  # (n_pairs,) int32 (level of coarser box)

    @property
    def n_pairs(self) -> int:
        """Total number of pairs in this group."""
        return int(self.pair_src_leaf.size)


@dataclass(frozen=True)
class CSRPairGroup:
    """CSR-grouped generic target-to-source interaction list."""

    tgt_ids: np.ndarray  # (n_groups,) int32
    group_starts: np.ndarray  # (n_groups + 1,) int32
    src_ids: np.ndarray  # (n_pairs,) int32

    @property
    def n_pairs(self) -> int:
        """Total number of pairs in this group."""
        return int(self.src_ids.size)


class VolumeOctree3D:
    """Lightweight pure-host uniform and 2:1-graded adaptive 3D octree.

    Stores level-sorted boxes ``0 .. n_boxes - 1`` on a cubic domain
    ``[a, b]^3``, enforces exact 2:1 level balance across touching leaves,
    and constructs all interaction lists needed by :class:`FastSOGVolumeFMM`
    and :class:`FastNativeBoxDMK`.
    """

    def __init__(
        self,
        *,
        domain: tuple[float, float],
        box_level: np.ndarray,
        box_coords: np.ndarray,
        box_parent: np.ndarray,
        box_children: np.ndarray,
        box_is_leaf: np.ndarray,
    ) -> None:
        a_dom, b_dom = float(domain[0]), float(domain[1])
        self.domain: tuple[float, float] = (a_dom, b_dom)
        self.root_origin: np.ndarray = np.array(
            [a_dom, a_dom, a_dom], dtype=np.float64
        )
        self.root_extent: float = b_dom - a_dom

        self.box_level: np.ndarray = np.ascontiguousarray(box_level, dtype=np.int32)
        self.box_coords: np.ndarray = np.ascontiguousarray(
            box_coords, dtype=np.int64
        )
        self.box_parent: np.ndarray = np.ascontiguousarray(
            box_parent, dtype=np.int32
        )
        self.box_children: np.ndarray = np.ascontiguousarray(
            box_children, dtype=np.int32
        )
        self.box_is_leaf: np.ndarray = np.ascontiguousarray(
            box_is_leaf, dtype=np.int32
        )

        self.n_boxes: int = int(self.box_level.size)
        self.max_level: int = int(np.max(self.box_level)) if self.n_boxes > 0 else 0
        self.n_levels: int = self.max_level + 1

        # Level ranges (boxes are sorted by level)
        counts = np.bincount(self.box_level, minlength=self.n_levels)
        starts = np.zeros(self.n_levels + 1, dtype=np.int32)
        np.cumsum(counts, out=starts[1:])
        self.level_starts: np.ndarray = starts

        self.box_h: np.ndarray = np.ascontiguousarray(
            self.root_extent * (0.5 ** self.box_level.astype(np.float64)),
            dtype=np.float64,
        )
        self.box_centers: np.ndarray = np.ascontiguousarray(
            self.root_origin[None, :]
            + (self.box_coords.astype(np.float64) + 0.5) * self.box_h[:, None],
            dtype=np.float64,
        )

        self.leaf_box_ids: np.ndarray = np.ascontiguousarray(
            np.flatnonzero(self.box_is_leaf == 1), dtype=np.int32
        )
        self.internal_box_ids: np.ndarray = np.ascontiguousarray(
            np.flatnonzero(self.box_is_leaf == 0), dtype=np.int32
        )
        self.n_leaves: int = int(self.leaf_box_ids.size)
        self.n_internal: int = int(self.internal_box_ids.size)
        self.min_leaf_level: int = (
            int(np.min(self.box_level[self.leaf_box_ids]))
            if self.n_leaves > 0
            else 0
        )
        self.is_uniform: bool = (
            self.n_leaves > 0
            and self.min_leaf_level == self.max_level
            and self.n_leaves == (1 << self.max_level) ** 3
        )

        self.box_to_leaf: np.ndarray = np.full(self.n_boxes, -1, dtype=np.int32)
        self.box_to_leaf[self.leaf_box_ids] = np.arange(
            self.n_leaves, dtype=np.int32
        )
        self.box_to_internal: np.ndarray = np.full(self.n_boxes, -1, dtype=np.int32)
        self.box_to_internal[self.internal_box_ids] = np.arange(
            self.n_internal, dtype=np.int32
        )

        self.leaf_levels: np.ndarray = np.ascontiguousarray(
            self.box_level[self.leaf_box_ids], dtype=np.int32
        )
        self.leaf_coords: np.ndarray = np.ascontiguousarray(
            self.box_coords[self.leaf_box_ids], dtype=np.int64
        )
        self.leaf_centers: np.ndarray = np.ascontiguousarray(
            self.box_centers[self.leaf_box_ids], dtype=np.float64
        )
        self.leaf_h: np.ndarray = np.ascontiguousarray(
            self.box_h[self.leaf_box_ids], dtype=np.float64
        )

        # Lookup table per level: (ix, iy, iz) -> box_id
        self._level_lookup: list[dict[tuple[int, int, int], int]] = []
        for lev in range(self.n_levels):
            b0, b1 = int(self.level_starts[lev]), int(self.level_starts[lev + 1])
            lut: dict[tuple[int, int, int], int] = {}
            for bid in range(b0, b1):
                lut[
                    (
                        int(self.box_coords[bid, 0]),
                        int(self.box_coords[bid, 1]),
                        int(self.box_coords[bid, 2]),
                    )
                ] = bid
            self._level_lookup.append(lut)

        # Cached interaction structures (built lazily on first access)
        self._same_level_leaf_topos: (
            dict[int, tuple[np.ndarray, SparseSweepTopology]] | None
        ) = None
        self._all_box_level_topos: dict[int, SparseSweepTopology] | None = None
        self._cross_list1_c2f: CrossLevelPairGroup | None = None
        self._cross_list1_f2c: CrossLevelPairGroup | None = None
        self._cross_list34_c2f: CrossLevelPairGroup | None = None
        self._cross_list34_f2c: CrossLevelPairGroup | None = None
        self._list3_m2p: CSRPairGroup | None = None
        self._list4_p2l: CSRPairGroup | None = None
        self._list34_p2p: CSRPairGroup | None = None

    @classmethod
    def from_leaves(
        cls,
        leaf_levels: np.ndarray,
        leaf_coords: np.ndarray,
        *,
        domain: tuple[float, float] = (-1.0, 1.0),
        enforce_2to1: bool = True,
    ) -> VolumeOctree3D:
        """Construct a level-sorted :class:`VolumeOctree3D` from leaf specs.

        :arg leaf_levels: 1D integer array of leaf levels.
        :arg leaf_coords: 2D integer array ``(n_leaves, 3)`` of leaf integer
            coordinates ``(ix, iy, iz)`` at each leaf's level.
        :arg domain: Cubic domain bounds ``(a, b)``.
        :arg enforce_2to1: If ``True``, subdivide any coarse leaf violating
            2:1 level balance across touching faces, edges, or vertices.
        :returns: Complete level-sorted :class:`VolumeOctree3D`.
        """
        lv_arr = np.asarray(leaf_levels, dtype=np.int32)
        co_arr = np.asarray(leaf_coords, dtype=np.int64)
        leaf_set: set[tuple[int, int, int, int]] = {
            (int(lv_arr[i]), int(co_arr[i, 0]), int(co_arr[i, 1]), int(co_arr[i, 2]))
            for i in range(int(lv_arr.size))
        }

        if enforce_2to1:
            # Bottom-up 2:1 balance: if a leaf exists at level L, every
            # colleague of its parent (at level L-1) must exist (not be
            # covered by an ancestor leaf at level <= L-2).
            max_l = max(k[0] for k in leaf_set)
            # Track by level
            by_lev: dict[int, set[tuple[int, int, int]]] = {
                lv: set() for lv in range(max_l + 1)
            }
            for lv, ix, iy, iz in leaf_set:
                by_lev[lv].add((ix, iy, iz))

            # Collect all active boxes (leaves + ancestors) top-down / bottom-up
            changed = True
            while changed:
                changed = False
                for lv in range(max_l, 1, -1):
                    # Active boxes at lv include leaves at lv and parents of lv+1.
                    # For every leaf at lv, its parent has colleagues at lv-1.
                    # No ancestor at <= lv-2 of any colleague may be a leaf.
                    to_split: list[tuple[int, int, int, int]] = []
                    # Check all boxes at level lv (leaves at lv)
                    for ix, iy, iz in list(by_lev[lv]):
                        px, py, pz = ix >> 1, iy >> 1, iz >> 1
                        nb_p = 1 << (lv - 1)
                        for dx in (-1, 0, 1):
                            nx = px + dx
                            if nx < 0 or nx >= nb_p:
                                continue
                            for dy in (-1, 0, 1):
                                ny = py + dy
                                if ny < 0 or ny >= nb_p:
                                    continue
                                for dz in (-1, 0, 1):
                                    nz = pz + dz
                                    if nz < 0 or nz >= nb_p:
                                        continue
                                    # Check whether an ancestor <= lv-2 is a leaf
                                    ax, ay, az = nx >> 1, ny >> 1, nz >> 1
                                    for a_lv in range(lv - 2, -1, -1):
                                        if (ax, ay, az) in by_lev[a_lv]:
                                            to_split.append((a_lv, ax, ay, az))
                                            break
                                        ax >>= 1
                                        ay >>= 1
                                        az >>= 1
                    if to_split:
                        changed = True
                        for a_lv, ax, ay, az in set(to_split):
                            if (ax, ay, az) in by_lev[a_lv]:
                                by_lev[a_lv].remove((ax, ay, az))
                                for ox in (0, 1):
                                    for oy in (0, 1):
                                        for oz in (0, 1):
                                            by_lev[a_lv + 1].add(
                                                (
                                                    2 * ax + ox,
                                                    2 * ay + oy,
                                                    2 * az + oz,
                                                )
                                            )
            leaf_set = {
                (lv, ix, iy, iz) for lv, s in by_lev.items() for (ix, iy, iz) in s
            }

        # Build complete set of internal ancestors up to root (0, 0, 0, 0)
        max_l = max(k[0] for k in leaf_set)
        all_by_lev: list[set[tuple[int, int, int]]] = [
            set() for _ in range(max_l + 1)
        ]
        leaf_only_by_lev: list[set[tuple[int, int, int]]] = [
            set() for _ in range(max_l + 1)
        ]
        for lv, ix, iy, iz in leaf_set:
            leaf_only_by_lev[lv].add((ix, iy, iz))
            all_by_lev[lv].add((ix, iy, iz))
            cx, cy, cz = ix, iy, iz
            for ancestor_lv in range(lv - 1, -1, -1):
                cx >>= 1
                cy >>= 1
                cz >>= 1
                all_by_lev[ancestor_lv].add((cx, cy, cz))

        # Sort each level lexicographically for deterministic ordering
        levels_list: list[int] = []
        coords_list: list[tuple[int, int, int]] = []
        is_leaf_list: list[int] = []
        key_to_id: dict[tuple[int, int, int, int], int] = {}
        for lv in range(max_l + 1):
            for c in sorted(all_by_lev[lv]):
                bid = len(levels_list)
                key_to_id[(lv, c[0], c[1], c[2])] = bid
                levels_list.append(lv)
                coords_list.append(c)
                is_leaf_list.append(1 if c in leaf_only_by_lev[lv] else 0)

        n_boxes = len(levels_list)
        box_parent = np.full(n_boxes, -1, dtype=np.int32)
        box_children = np.full((n_boxes, 8), -1, dtype=np.int32)
        for bid in range(1, n_boxes):
            lv = levels_list[bid]
            ix, iy, iz = coords_list[bid]
            pid = key_to_id[(lv - 1, ix >> 1, iy >> 1, iz >> 1)]
            box_parent[bid] = pid
            oct_idx = ((ix & 1) << 2) | ((iy & 1) << 1) | (iz & 1)
            box_children[pid, oct_idx] = bid

        return cls(
            domain=domain,
            box_level=np.asarray(levels_list, dtype=np.int32),
            box_coords=np.asarray(coords_list, dtype=np.int64),
            box_parent=box_parent,
            box_children=box_children,
            box_is_leaf=np.asarray(is_leaf_list, dtype=np.int32),
        )

    @classmethod
    def uniform(
        cls, level: int, *, domain: tuple[float, float] = (-1.0, 1.0)
    ) -> VolumeOctree3D:
        """Build an exact uniform ``(2^level)^3`` octree."""
        lv = int(level)
        if lv < 0 or lv > 8:
            raise ValueError(f"Uniform level must be in [0, 8], got {level!r}")
        nb = 1 << lv
        ar = np.arange(nb, dtype=np.int64)
        bx, by, bz = np.meshgrid(ar, ar, ar, indexing="ij")
        coords = np.column_stack((bx.ravel(), by.ravel(), bz.ravel()))
        levels = np.full(coords.shape[0], lv, dtype=np.int32)
        return cls.from_leaves(levels, coords, domain=domain, enforce_2to1=False)

    @classmethod
    def adaptive_from_function(
        cls,
        func: Callable[[np.ndarray], np.ndarray],
        quad_order: int,
        tol: float,
        *,
        domain: tuple[float, float] = (-1.0, 1.0),
        min_level: int = 1,
        max_level: int = 7,
        max_leaves: int = 8192,
    ) -> VolumeOctree3D:
        """Build a 2:1-balanced adaptive octree resolving *func* to *tol*.

        Evaluates *func* on each candidate leaf box's ``q^3`` Gauss--Legendre
        nodes, projects onto 1D Legendre polynomial modes along all 3 axes, and
        subdivides any box whose tail-mode polynomial error (weighted by the
        3D Laplace volume potential scaling ``h^2``) exceeds ``0.25 * tol``
        relative to the global source scale.
        """
        q = int(quad_order)
        xi_raw, w_raw = leggauss(q)
        xi_u = 0.5 * xi_raw
        # Orthonormal 1D Legendre transform on [-1, 1]:
        # V_leg[k, j] = sqrt((2k + 1) / 2) * P_k(xi_j) * w_j
        v_leg = np.zeros((q, q), dtype=np.float64)
        p_prev = np.ones(q, dtype=np.float64)
        v_leg[0] = math.sqrt(0.5) * p_prev * w_raw
        if q > 1:
            p_curr = xi_raw.copy()
            v_leg[1] = math.sqrt(1.5) * p_curr * w_raw
            for k in range(2, q):
                p_next = ((2 * k - 1) * xi_raw * p_curr - (k - 1) * p_prev) / float(
                    k
                )
                v_leg[k] = math.sqrt(k + 0.5) * p_next * w_raw
                p_prev, p_curr = p_curr, p_next

        # Also check on 2x-finer child midpoints / high-order Legendre tail
        gx, gy, gz = np.meshgrid(xi_u, xi_u, xi_u, indexing="ij")
        unit_pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))  # (q^3, 3)

        a_dom, b_dom = float(domain[0]), float(domain[1])
        root_ext = b_dom - a_dom
        nb0 = 1 << int(min_level)
        ar = np.arange(nb0, dtype=np.int64)
        bx, by, bz = np.meshgrid(ar, ar, ar, indexing="ij")
        active: list[tuple[int, int, int, int]] = [
            (int(min_level), int(x), int(y), int(z))
            for x, y, z in zip(bx.ravel(), by.ravel(), bz.ravel(), strict=True)
        ]

        # Estimate global potential scale from initial grid and refine iteratively
        global_scale = 0.0
        tail_mask = np.zeros((q, q, q), dtype=bool)
        for ix in range(q):
            for iy in range(q):
                for iz in range(q):
                    if max(ix, iy, iz) == q - 1:
                        tail_mask[ix, iy, iz] = True

        # Check interpolation error at 8 sub-box centers as an extra safeguard
        sub_offsets = np.array(
            [
                (sx, sy, sz)
                for sx in (-0.25, 0.25)
                for sy in (-0.25, 0.25)
                for sz in (-0.25, 0.25)
            ],
            dtype=np.float64,
        )
        bw = barycentric_lagrange_weights(xi_u)
        interp_sub = evaluate_lagrange_basis_1d_all(
            xi_u, np.array([-0.25, 0.25], dtype=np.float64), weights=bw
        ).T  # (2, q)

        for _pass in range(int(max_level) - int(min_level) + 1):
            if not active:
                break
            n_act = len(active)
            lvs = np.array([a[0] for a in active], dtype=np.int32)
            cs = np.array([(a[1], a[2], a[3]) for a in active], dtype=np.int64)
            hs = root_ext * (0.5 ** lvs.astype(np.float64))
            ctrs = a_dom + (cs.astype(np.float64) + 0.5) * hs[:, None]
            pts = (
                ctrs[:, None, :] + hs[:, None, None] * unit_pts[None, :, :]
            ).reshape(-1, 3)
            f_vals = np.asarray(func(pts.T), dtype=np.float64).reshape(
                n_act, q, q, q
            )

            # Evaluate true values at 8 sub-box centers vs polynomial interpolant
            pts_sub = (
                ctrs[:, None, :] + hs[:, None, None] * sub_offsets[None, :, :]
            ).reshape(-1, 3)
            f_sub_true = np.asarray(func(pts_sub.T), dtype=np.float64).reshape(
                n_act, 2, 2, 2
            )
            f_sub_interp = np.einsum(
                "ai,bj,ck,nijk->nabc", interp_sub, interp_sub, interp_sub, f_vals
            )
            sub_err = np.max(np.abs(f_sub_true - f_sub_interp), axis=(1, 2, 3))

            # Top-degree Legendre tail norm (scaled by 1/sqrt(8) on [-1, 1]^3)
            c1 = np.einsum("ai,nijk->najk", v_leg, f_vals)
            c2 = np.einsum("bj,najk->nabk", v_leg, c1)
            coeffs = np.einsum("ck,nabk->nabc", v_leg, c2)
            tail_norm = np.sqrt(
                np.sum(coeffs[:, tail_mask] ** 2, axis=1)
            ) / math.sqrt(8.0)
            # Physical 3D Laplace potential scale ~ max_b (0.19 h_b^2 ||f_b||)
            box_max = np.max(np.abs(f_vals), axis=(1, 2, 3))
            pot_scale = float(np.max(0.2 * (hs * hs) * box_max))
            global_scale = max(global_scale, pot_scale, 1.0e-30)

            err_est = 0.2 * (hs * hs) * np.maximum(tail_norm, sub_err)
            thresh_scale = 0.15 if float(tol) >= 5.0e-4 else 1.0
            thresh = thresh_scale * float(tol) * global_scale

            next_active: list[tuple[int, int, int, int]] = []
            split_any = False
            for idx, item in enumerate(active):
                lv, ix, iy, iz = item
                if (
                    lv < int(max_level)
                    and err_est[idx] > thresh
                    and (len(next_active) + (n_act - idx) + 7) <= int(max_leaves)
                ):
                    split_any = True
                    for ox in (0, 1):
                        for oy in (0, 1):
                            for oz in (0, 1):
                                next_active.append(
                                    (lv + 1, 2 * ix + ox, 2 * iy + oy, 2 * iz + oz)
                                )
                else:
                    next_active.append(item)
            active = next_active
            if not split_any:
                break

        lvs_out = np.array([a[0] for a in active], dtype=np.int32)
        cs_out = np.array([(a[1], a[2], a[3]) for a in active], dtype=np.int64)
        return cls.from_leaves(lvs_out, cs_out, domain=domain, enforce_2to1=True)

    def leaf_points_and_weights(
        self, quad_order: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return leaf GL coordinates ``(3, N)`` and quadrature weights ``(N,)``."""
        q = int(quad_order)
        xi_raw, w_raw = leggauss(q)
        xi_u = 0.5 * xi_raw
        w_u = 0.5 * w_raw
        gx, gy, gz = np.meshgrid(xi_u, xi_u, xi_u, indexing="ij")
        unit_pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
        unit_w = np.einsum("i,j,k->ijk", w_u, w_u, w_u).ravel()
        pts = (
            self.leaf_centers[:, None, :]
            + self.leaf_h[:, None, None] * unit_pts[None, :, :]
        )
        w = (self.leaf_h**3)[:, None] * unit_w[None, :]
        return (
            np.ascontiguousarray(pts.reshape(-1, 3).T, dtype=np.float64),
            np.ascontiguousarray(w.ravel(), dtype=np.float64),
        )

    def same_level_leaf_topologies(
        self,
    ) -> dict[int, tuple[np.ndarray, SparseSweepTopology]]:
        """Return ``{level: (leaf_ids, SparseSweepTopology)}`` per leaf level."""
        if self._same_level_leaf_topos is not None:
            return self._same_level_leaf_topos
        result: dict[int, tuple[np.ndarray, SparseSweepTopology]] = {}
        for lev in range(self.n_levels):
            mask = self.leaf_levels == lev
            if not np.any(mask):
                continue
            lids = np.ascontiguousarray(np.flatnonzero(mask), dtype=np.int32)
            nb = 1 << lev
            if lids.size == nb * nb * nb:
                topo = build_uniform_sweep_topology(nb, nb, nb, periodic=False)
            else:
                topo = build_sparse_sweep_topology(self.leaf_coords[lids])
            result[lev] = (lids, topo)
        self._same_level_leaf_topos = result
        return result

    def all_box_level_topologies(self) -> dict[int, SparseSweepTopology]:
        """Return ``{level: SparseSweepTopology}`` over ALL boxes at each level."""
        if self._all_box_level_topos is not None:
            return self._all_box_level_topos
        result: dict[int, SparseSweepTopology] = {}
        for lev in range(self.n_levels):
            b0, b1 = int(self.level_starts[lev]), int(self.level_starts[lev + 1])
            n_b = b1 - b0
            if n_b == 0:
                continue
            nb = 1 << lev
            if n_b == nb * nb * nb:
                result[lev] = build_uniform_sweep_topology(
                    nb, nb, nb, periodic=False
                )
            else:
                result[lev] = build_sparse_sweep_topology(self.box_coords[b0:b1])
        self._all_box_level_topos = result
        return result

    def _build_adaptive_lists(self, mac_rho: float = 0.36) -> None:
        """Build exact cross-level List-1 and MAC-safe adaptive List-3/List-4."""
        if self._cross_list1_c2f is not None:
            return

        c2f_l1: list[tuple[int, int, int, int, int, int]] = []
        f2c_l1: list[tuple[int, int, int, int, int, int]] = []
        c2f_l34: list[tuple[int, int, int, int, int, int]] = []
        f2c_l34: list[tuple[int, int, int, int, int, int]] = []
        m2p_pairs: list[tuple[int, int]] = []  # (tgt_leaf, src_box)
        p2l_pairs: list[tuple[int, int]] = []  # (tgt_box, src_leaf)
        p2p_pairs: list[tuple[int, int]] = []  # (tgt_leaf, src_leaf)

        def _min_dist_box_to_pt(
            b_ctr: np.ndarray, b_h: float, pt: np.ndarray
        ) -> float:
            half = 0.5 * b_h
            dx = max(0.0, abs(float(pt[0] - b_ctr[0])) - half)
            dy = max(0.0, abs(float(pt[1] - b_ctr[1])) - half)
            dz = max(0.0, abs(float(pt[2] - b_ctr[2])) - half)
            return math.sqrt(dx * dx + dy * dy + dz * dz)

        def _descend_list3(tgt_leaf: int, tgt_box: int, src_box: int) -> None:
            """Assign non-touching finer *src_box* -> coarse *tgt_leaf*."""
            r_s = 0.5 * math.sqrt(3.0) * float(self.box_h[src_box])
            d_min = _min_dist_box_to_pt(
                self.box_centers[tgt_box],
                float(self.box_h[tgt_box]),
                self.box_centers[src_box],
            )
            if d_min > 0.0 and (r_s / d_min) <= mac_rho:
                m2p_pairs.append((tgt_leaf, src_box))
                return
            if self.box_is_leaf[src_box] == 1:
                src_leaf = int(self.box_to_leaf[src_box])
                if int(self.box_level[src_box]) == int(self.box_level[tgt_box]) + 1:
                    h_c = float(self.box_h[tgt_box])
                    q4 = np.round(
                        4.0
                        * (self.box_centers[tgt_box] - self.box_centers[src_box])
                        / h_c
                    ).astype(int)
                    f2c_l34.append(
                        (
                            tgt_leaf,
                            src_leaf,
                            _SHIFT_Q4_TO_IDX[int(q4[0])],
                            _SHIFT_Q4_TO_IDX[int(q4[1])],
                            _SHIFT_Q4_TO_IDX[int(q4[2])],
                            int(self.box_level[tgt_box]),
                        )
                    )
                else:
                    p2p_pairs.append((tgt_leaf, src_leaf))
                return
            for ch in self.box_children[src_box]:
                if ch >= 0:
                    _descend_list3(tgt_leaf, tgt_box, int(ch))

        def _descend_list4(src_leaf: int, src_box: int, tgt_box: int) -> None:
            """Assign coarse *src_leaf* -> non-touching finer *tgt_box*."""
            r_t = 0.5 * math.sqrt(3.0) * float(self.box_h[tgt_box])
            d_min = _min_dist_box_to_pt(
                self.box_centers[src_box],
                float(self.box_h[src_box]),
                self.box_centers[tgt_box],
            )
            if d_min > 0.0 and (r_t / d_min) <= mac_rho:
                p2l_pairs.append((tgt_box, src_leaf))
                return
            if self.box_is_leaf[tgt_box] == 1:
                tgt_leaf = int(self.box_to_leaf[tgt_box])
                if int(self.box_level[tgt_box]) == int(self.box_level[src_box]) + 1:
                    h_c = float(self.box_h[src_box])
                    q4 = np.round(
                        4.0
                        * (self.box_centers[tgt_box] - self.box_centers[src_box])
                        / h_c
                    ).astype(int)
                    c2f_l34.append(
                        (
                            tgt_leaf,
                            src_leaf,
                            _SHIFT_Q4_TO_IDX[int(q4[0])],
                            _SHIFT_Q4_TO_IDX[int(q4[1])],
                            _SHIFT_Q4_TO_IDX[int(q4[2])],
                            int(self.box_level[src_box]),
                        )
                    )
                else:
                    p2p_pairs.append((tgt_leaf, src_leaf))
                return
            for ch in self.box_children[tgt_box]:
                if ch >= 0:
                    _descend_list4(src_leaf, src_box, int(ch))

        if not self.is_uniform:
            for c_leaf in range(self.n_leaves):
                c_box = int(self.leaf_box_ids[c_leaf])
                c_lev = int(self.box_level[c_box])
                if c_lev >= self.max_level:
                    continue
                cx, cy, cz = (
                    int(self.box_coords[c_box, 0]),
                    int(self.box_coords[c_box, 1]),
                    int(self.box_coords[c_box, 2]),
                )
                lut = self._level_lookup[c_lev]
                h_c = float(self.box_h[c_box])
                # Visit all 26 same-level colleagues of coarse leaf c_box
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            if dx == 0 and dy == 0 and dz == 0:
                                continue
                            col_box = lut.get((cx + dx, cy + dy, cz + dz))
                            if col_box is None or self.box_is_leaf[col_box] == 1:
                                continue
                            # col_box is subdivided -> inspect children at c_lev + 1
                            for ch in self.box_children[col_box]:
                                if ch < 0:
                                    continue
                                ch_i = int(ch)
                                # Shift = (ctr_ch - ctr_c) / h_c
                                # in {-1.25, -0.75, -0.25, 0.25, 0.75, 1.25}
                                q4_c2f = np.round(
                                    4.0
                                    * (
                                        self.box_centers[ch_i]
                                        - self.box_centers[c_box]
                                    )
                                    / h_c
                                ).astype(int)
                                max_q4 = int(np.max(np.abs(q4_c2f)))
                                if max_q4 <= 3:
                                    # Touching cross-level List-1 pair
                                    # (2:1 balance guarantees ch_i is a leaf)
                                    ch_leaf = int(self.box_to_leaf[ch_i])
                                    if ch_leaf < 0:
                                        raise RuntimeError(
                                            "2:1 balance violated: touching "
                                            "child is not a leaf"
                                        )
                                    c2f_l1.append(
                                        (
                                            ch_leaf,
                                            c_leaf,
                                            _SHIFT_Q4_TO_IDX[int(q4_c2f[0])],
                                            _SHIFT_Q4_TO_IDX[int(q4_c2f[1])],
                                            _SHIFT_Q4_TO_IDX[int(q4_c2f[2])],
                                            c_lev,
                                        )
                                    )
                                    f2c_l1.append(
                                        (
                                            c_leaf,
                                            ch_leaf,
                                            _SHIFT_Q4_TO_IDX[int(-q4_c2f[0])],
                                            _SHIFT_Q4_TO_IDX[int(-q4_c2f[1])],
                                            _SHIFT_Q4_TO_IDX[int(-q4_c2f[2])],
                                            c_lev,
                                        )
                                    )
                                elif self.box_is_leaf[ch_i] == 1:
                                    # Non-touching leaf child -> List-3 / List-4
                                    ch_leaf = int(self.box_to_leaf[ch_i])
                                    c2f_l34.append(
                                        (
                                            ch_leaf,
                                            c_leaf,
                                            _SHIFT_Q4_TO_IDX[int(q4_c2f[0])],
                                            _SHIFT_Q4_TO_IDX[int(q4_c2f[1])],
                                            _SHIFT_Q4_TO_IDX[int(q4_c2f[2])],
                                            c_lev,
                                        )
                                    )
                                    f2c_l34.append(
                                        (
                                            c_leaf,
                                            ch_leaf,
                                            _SHIFT_Q4_TO_IDX[int(-q4_c2f[0])],
                                            _SHIFT_Q4_TO_IDX[int(-q4_c2f[1])],
                                            _SHIFT_Q4_TO_IDX[int(-q4_c2f[2])],
                                            c_lev,
                                        )
                                    )
                                else:
                                    _descend_list3(c_leaf, c_box, ch_i)
                                    _descend_list4(c_leaf, c_box, ch_i)

        def _pack_cross(
            rows: list[tuple[int, int, int, int, int, int]],
        ) -> CrossLevelPairGroup:
            if not rows:
                z = np.zeros(0, dtype=np.int32)
                return CrossLevelPairGroup(
                    z, np.zeros(1, dtype=np.int32), z, z, z, z, z
                )
            rows.sort(key=lambda r: r[0])
            tgts: list[int] = []
            starts: list[int] = [0]
            srcs: list[int] = []
            sxs: list[int] = []
            sys_: list[int] = []
            szs: list[int] = []
            clevs: list[int] = []
            prev_t = -1
            for t, s, sx, sy, sz, cl in rows:
                if t != prev_t:
                    if prev_t >= 0:
                        starts.append(len(srcs))
                    tgts.append(t)
                    prev_t = t
                srcs.append(s)
                sxs.append(sx)
                sys_.append(sy)
                szs.append(sz)
                clevs.append(cl)
            starts.append(len(srcs))
            return CrossLevelPairGroup(
                tgt_leaf_ids=np.ascontiguousarray(tgts, dtype=np.int32),
                group_starts=np.ascontiguousarray(starts, dtype=np.int32),
                pair_src_leaf=np.ascontiguousarray(srcs, dtype=np.int32),
                pair_sx=np.ascontiguousarray(sxs, dtype=np.int32),
                pair_sy=np.ascontiguousarray(sys_, dtype=np.int32),
                pair_sz=np.ascontiguousarray(szs, dtype=np.int32),
                pair_coarse_level=np.ascontiguousarray(clevs, dtype=np.int32),
            )

        def _pack_csr(rows: list[tuple[int, int]]) -> CSRPairGroup:
            if not rows:
                z = np.zeros(0, dtype=np.int32)
                return CSRPairGroup(z, np.zeros(1, dtype=np.int32), z)
            rows.sort(key=lambda r: r[0])
            tgts: list[int] = []
            starts: list[int] = [0]
            srcs: list[int] = []
            prev_t = -1
            for t, s in rows:
                if t != prev_t:
                    if prev_t >= 0:
                        starts.append(len(srcs))
                    tgts.append(t)
                    prev_t = t
                srcs.append(s)
            starts.append(len(srcs))
            return CSRPairGroup(
                tgt_ids=np.ascontiguousarray(tgts, dtype=np.int32),
                group_starts=np.ascontiguousarray(starts, dtype=np.int32),
                src_ids=np.ascontiguousarray(srcs, dtype=np.int32),
            )

        self._cross_list1_c2f = _pack_cross(c2f_l1)
        self._cross_list1_f2c = _pack_cross(f2c_l1)
        self._cross_list34_c2f = _pack_cross(c2f_l34)
        self._cross_list34_f2c = _pack_cross(f2c_l34)
        self._list3_m2p = _pack_csr(m2p_pairs)
        self._list4_p2l = _pack_csr(p2l_pairs)
        self._list34_p2p = _pack_csr(p2p_pairs)

    @property
    def cross_list1_c2f(self) -> CrossLevelPairGroup:
        """Touching coarse-to-fine List-1 pairs."""
        self._build_adaptive_lists()
        assert self._cross_list1_c2f is not None
        return self._cross_list1_c2f

    @property
    def cross_list1_f2c(self) -> CrossLevelPairGroup:
        """Touching fine-to-coarse List-1 pairs."""
        self._build_adaptive_lists()
        assert self._cross_list1_f2c is not None
        return self._cross_list1_f2c

    @property
    def cross_list34_c2f(self) -> CrossLevelPairGroup:
        """Leaf-to-leaf List-4 coarse-to-fine pairs (1D separable SOG)."""
        self._build_adaptive_lists()
        assert self._cross_list34_c2f is not None
        return self._cross_list34_c2f

    @property
    def cross_list34_f2c(self) -> CrossLevelPairGroup:
        """Leaf-to-leaf List-3 fine-to-coarse pairs (1D separable SOG)."""
        self._build_adaptive_lists()
        assert self._cross_list34_f2c is not None
        return self._cross_list34_f2c

    @property
    def list3_m2p(self) -> CSRPairGroup:
        """MAC-safe non-leaf List-3 M2P pairs."""
        self._build_adaptive_lists()
        assert self._list3_m2p is not None
        return self._list3_m2p

    @property
    def list4_p2l(self) -> CSRPairGroup:
        """MAC-safe non-leaf List-4 P2L pairs."""
        self._build_adaptive_lists()
        assert self._list4_p2l is not None
        return self._list4_p2l

    @property
    def list34_p2p(self) -> CSRPairGroup:
        """Smooth GL P2P fallback pairs (if any) for deep non-touching leaves."""
        self._build_adaptive_lists()
        assert self._list34_p2p is not None
        return self._list34_p2p
