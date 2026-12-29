# SPDX-License-Identifier: MIT
"""64-bit 3D Morton coding, List-2 cone tables, and octree geometry."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.distributed_mpi._comm import MAX_MORTON_LEVEL_3D


@lru_cache(maxsize=1)
def _morton3d_dilate_lut() -> np.ndarray:
    """Return a 256-entry ``uint64`` 3D bit-dilation lookup table."""
    lut = np.zeros(256, dtype=np.uint64)
    for val in range(256):
        acc = 0
        for bit in range(8):
            if (val >> bit) & 1:
                acc |= 1 << (3 * bit)
        lut[val] = np.uint64(acc)
    return lut

@lru_cache(maxsize=1)
def _morton3d_compact_lut() -> np.ndarray:
    """Return a 512-entry ``uint64`` inverse 3D bit-compaction lookup table."""
    lut = np.zeros(512, dtype=np.uint64)
    for val in range(512):
        acc = 0
        for bit in range(3):
            if (val >> (3 * bit)) & 1:
                acc |= 1 << bit
        lut[val] = np.uint64(acc)
    return lut

def encode_morton_3d(coords: np.ndarray) -> np.ndarray:
    """Encode ``(N, 3)`` nonnegative integer coordinates to ``int64`` Morton keys.

    Supports coordinates in ``[0, 2**21)`` (up to uniform level ``21``).
    """
    pts = np.asarray(coords, dtype=np.int64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"coords must have shape (N, 3), got {pts.shape!r}")
    if pts.shape[0] == 0:
        return np.empty(0, dtype=np.int64)
    if int(np.min(pts)) < 0 or int(np.max(pts)) >= (1 << MAX_MORTON_LEVEL_3D):
        raise OverflowError(
            f"3D coordinates must lie in [0, 2**{MAX_MORTON_LEVEL_3D})"
        )
    lut = _morton3d_dilate_lut()
    keys = np.zeros(pts.shape[0], dtype=np.uint64)
    for ax in range(3):
        u = pts[:, ax].astype(np.uint64, copy=False)
        dil = (
            lut[u & np.uint64(0xFF)]
            | (lut[(u >> np.uint64(8)) & np.uint64(0xFF)] << np.uint64(24))
            | (lut[(u >> np.uint64(16)) & np.uint64(0x1F)] << np.uint64(48))
        )
        keys |= dil << np.uint64(ax)
    return keys.astype(np.int64)

def decode_morton_3d(keys: np.ndarray, level: int) -> np.ndarray:
    """Decode ``int64`` 3D Morton keys at *level* into ``(N, 3)`` coordinates."""
    lev = int(level)
    if lev < 0 or lev > MAX_MORTON_LEVEL_3D:
        raise ValueError(f"level must be in [0, {MAX_MORTON_LEVEL_3D}], got {lev}")
    k = np.asarray(keys, dtype=np.int64)
    if k.ndim != 1:
        raise ValueError(f"keys must be 1D, got shape {k.shape!r}")
    if k.size == 0:
        return np.empty((0, 3), dtype=np.int64)
    if int(np.min(k)) < 0 or int(np.max(k)) >= (1 << (3 * lev)):
        raise ValueError(f"Morton key out of range [0, 8**{lev})")
    lut = _morton3d_compact_lut()
    ku = k.astype(np.uint64, copy=False)
    coords = np.zeros((k.size, 3), dtype=np.int64)
    n_chunks = max(1, (lev + 2) // 3)
    for ax in range(3):
        shifted = ku >> np.uint64(ax)
        acc = np.zeros(k.size, dtype=np.uint64)
        for ch in range(n_chunks):
            chunk_bits = (shifted >> np.uint64(9 * ch)) & np.uint64(0x1FF)
            acc |= lut[chunk_bits] << np.uint64(3 * ch)
        coords[:, ax] = acc.astype(np.int64)
    return coords

@lru_cache(maxsize=1)
def _list2_offsets_by_parity_3d() -> np.ndarray:
    """Return ``(8, 189, 3)`` exact same-level List-2 integer offsets per parity."""
    out = np.empty((8, 189, 3), dtype=np.int64)
    for pidx in range(8):
        px = pidx & 1
        py = (pidx >> 1) & 1
        pz = (pidx >> 2) & 1
        rows: list[tuple[int, int, int]] = []
        for dx in range(-2 - px, 4 - px):
            for dy in range(-2 - py, 4 - py):
                for dz in range(-2 - pz, 4 - pz):
                    if max(abs(dx), abs(dy), abs(dz)) >= 2:
                        rows.append((dx, dy, dz))
        out[pidx] = np.asarray(rows, dtype=np.int64)
    return out

@lru_cache(maxsize=1)
def _canonical_list2_cone_tables_3d() -> tuple[
    tuple[np.ndarray, ...], np.ndarray, np.ndarray
]:
    """Return 3D 6-cone local offset tables and packed ``7^3`` cone/cid LUTs.

    Matches ``volumential.fmm.exp_m2l.canonical_list2_cone_tables`` and
    ``volumential.fmm.taylor_m2l.operators.canonical_list2_cone_tables(3)``
    bit-for-bit without importing OpenCL or Loopty.
    """
    cone_lists: list[list[tuple[int, int, int]]] = [[] for _ in range(6)]
    cone_lut = np.full(343, -1, dtype=np.int32)
    cid_lut = np.full(343, -1, dtype=np.int32)

    for dx in range(-3, 4):
        for dy in range(-3, 4):
            for dz in range(-3, 4):
                if max(abs(dx), abs(dy), abs(dz)) < 2:
                    continue
                if abs(dz) >= 2:
                    if dz > 0:
                        cone = 0
                        loc = (dx, dy, dz)
                    else:
                        cone = 1
                        loc = (dx, dy, -dz)
                elif abs(dy) >= 2:
                    if dy > 0:
                        cone = 2
                        loc = (dz, dx, dy)
                    else:
                        cone = 3
                        loc = (dz, dx, -dy)
                elif dx > 0:
                    cone = 4
                    loc = (dy, dz, dx)
                else:
                    cone = 5
                    loc = (dy, dz, -dx)
                packed = ((dx + 3) * 7 + (dy + 3)) * 7 + (dz + 3)
                cone_lut[packed] = cone
                cid_lut[packed] = len(cone_lists[cone])
                cone_lists[cone].append(loc)

    cone_offs = tuple(np.asarray(c, dtype=np.int32) for c in cone_lists)
    return cone_offs, cone_lut, cid_lut

@dataclass(frozen=True)
class DistributedOctreeGeometry:
    """Morton-sorted 3D FMM octree geometry supporting uniform and adaptive trees.

    Every level ``l in 0..max_level`` stores its active boxes in strictly
    increasing 3D Morton order. All global leaf arrays are sorted in
    increasing fine-equivalent Morton order ``morton_key << (3 * (max_level - l))``.
    """

    nlevels: int
    root_extent: float
    root_center: tuple[float, float, float]
    level_morton_keys: tuple[np.ndarray, ...]
    level_coords: tuple[np.ndarray, ...]
    level_parent_pos: tuple[np.ndarray, ...]
    level_child_octant: tuple[np.ndarray, ...]
    level_is_leaf: tuple[np.ndarray, ...]
    leaf_levels: np.ndarray
    leaf_pos_in_level: np.ndarray
    leaf_fine_morton_keys: np.ndarray
    is_uniform: bool

    @property
    def dim(self) -> int:
        """Spatial dimension (always ``3``)."""
        return 3

    @property
    def max_level(self) -> int:
        """Deepest octree level ``nlevels - 1``."""
        return self.nlevels - 1

    @property
    def n_leaves(self) -> int:
        """Total number of leaf boxes across all levels."""
        return int(self.leaf_levels.size)

    @property
    def total_boxes(self) -> int:
        """Total number of boxes across all levels ``0..max_level``."""
        return sum(int(k.size) for k in self.level_morton_keys)

    def n_boxes_at_level(self, level: int) -> int:
        """Return the number of boxes at octree *level*."""
        return int(self.level_morton_keys[int(level)].size)

    def box_extent(self, level: int) -> float:
        """Return box side length at *level*."""
        return float(self.root_extent) * (0.5 ** int(level))

    def box_centers_at_level(self, level: int) -> np.ndarray:
        """Return ``(n_boxes_l, 3)`` physical centers for all boxes at *level*."""
        lev = int(level)
        b_l = self.box_extent(lev)
        origin = np.asarray(self.root_center, dtype=np.float64) - 0.5 * float(
            self.root_extent
        )
        return origin[None, :] + (
            self.level_coords[lev].astype(np.float64) + 0.5
        ) * b_l

    def leaf_centers(self) -> np.ndarray:
        """Return ``(n_leaves, 3)`` physical centers in global leaf Morton order."""
        out = np.empty((self.n_leaves, 3), dtype=np.float64)
        for lev in range(self.nlevels):
            mask = self.leaf_levels == lev
            if not bool(np.any(mask)):
                continue
            ctrs_l = self.box_centers_at_level(lev)
            out[mask] = ctrs_l[self.leaf_pos_in_level[mask]]
        return out

    def leaf_quadrature_points_and_weights(
        self, quad_order: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(points (n_leaves, q^3, 3), weights (n_leaves, q^3))``.

        Uses tensor-product Gauss-Legendre volume quadrature on every leaf box
        in global Morton leaf order.
        """
        q = int(quad_order)
        if q < 1:
            raise ValueError(f"quad_order must be >= 1, got {quad_order!r}")
        xi_1d, w_1d = leggauss(q)
        xi_u = 0.5 * xi_1d
        w_u = 0.5 * w_1d
        gx, gy, gz = np.meshgrid(xi_u, xi_u, xi_u, indexing="ij")
        wx, wy, wz = np.meshgrid(w_u, w_u, w_u, indexing="ij")
        ref_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        ref_w = (wx * wy * wz).ravel()
        n_q = q**3

        pts = np.empty((self.n_leaves, n_q, 3), dtype=np.float64)
        wts = np.empty((self.n_leaves, n_q), dtype=np.float64)
        ctrs = self.leaf_centers()
        for lev in range(self.nlevels):
            idx = np.flatnonzero(self.leaf_levels == lev)
            if idx.size == 0:
                continue
            b_l = self.box_extent(lev)
            pts[idx] = ctrs[idx, None, :] + b_l * ref_pts[None, :, :]
            wts[idx] = (b_l**3) * ref_w[None, :]
        return pts, wts

    @classmethod
    def uniform(
        cls,
        nlevels: int,
        *,
        root_extent: float = 2.0,
        root_center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> DistributedOctreeGeometry:
        """Build a uniform 3D octree of depth ``L = nlevels - 1``."""
        nl = int(nlevels)
        if nl < 2:
            raise ValueError(f"nlevels must be >= 2, got {nlevels!r}")
        max_lev = nl - 1
        if max_lev > MAX_MORTON_LEVEL_3D:
            raise OverflowError(
                f"max_level={max_lev} exceeds MAX_MORTON_LEVEL_3D="
                f"{MAX_MORTON_LEVEL_3D}"
            )

        level_keys: list[np.ndarray] = []
        level_coords: list[np.ndarray] = []
        level_parents: list[np.ndarray] = []
        level_octs: list[np.ndarray] = []
        level_leaf: list[np.ndarray] = []

        for lev in range(nl):
            n_b = 1 << (3 * lev)
            keys = np.arange(n_b, dtype=np.int64)
            coords = decode_morton_3d(keys, lev)
            if lev == 0:
                parents = np.array([-1], dtype=np.int32)
                octs = np.array([0], dtype=np.int8)
            else:
                parents = (keys >> 3).astype(np.int32)
                octs = (keys & 7).astype(np.int8)
            is_lf = np.full(n_b, lev == max_lev, dtype=bool)
            level_keys.append(keys)
            level_coords.append(coords)
            level_parents.append(parents)
            level_octs.append(octs)
            level_leaf.append(is_lf)

        n_leaves = 1 << (3 * max_lev)
        return cls(
            nlevels=nl,
            root_extent=float(root_extent),
            root_center=(
                float(root_center[0]),
                float(root_center[1]),
                float(root_center[2]),
            ),
            level_morton_keys=tuple(level_keys),
            level_coords=tuple(level_coords),
            level_parent_pos=tuple(level_parents),
            level_child_octant=tuple(level_octs),
            level_is_leaf=tuple(level_leaf),
            leaf_levels=np.full(n_leaves, max_lev, dtype=np.int32),
            leaf_pos_in_level=np.arange(n_leaves, dtype=np.int32),
            leaf_fine_morton_keys=np.arange(n_leaves, dtype=np.int64),
            is_uniform=True,
        )

    @classmethod
    def adaptive_graded(
        cls,
        base_level: int,
        refined_level: int,
        refine_predicate: Callable[[np.ndarray], np.ndarray] | None = None,
        *,
        root_extent: float = 2.0,
        root_center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> DistributedOctreeGeometry:
        """Build a 2:1-balanced adaptive 3D octree in Morton order.

        Starts from a uniform octree at *base_level*, iteratively refines
        leaves where *refine_predicate(centers)* is ``True`` up to
        *refined_level*, and enforces 2:1 level restriction across all
        colleagues.
        """
        b_lev = int(base_level)
        r_lev = int(refined_level)
        if b_lev < 1 or r_lev < b_lev:
            raise ValueError(
                f"expected 1 <= base_level <= refined_level, got "
                f"({base_level}, {refined_level})"
            )
        if r_lev > MAX_MORTON_LEVEL_3D:
            raise OverflowError(
                f"refined_level={r_lev} exceeds MAX_MORTON_LEVEL_3D="
                f"{MAX_MORTON_LEVEL_3D}"
            )
        rc = (
            float(root_center[0]),
            float(root_center[1]),
            float(root_center[2]),
        )
        if refine_predicate is None:
            # Default: refine one spatial octant near the origin
            def refine_predicate(ctrs: np.ndarray) -> np.ndarray:
                return np.linalg.norm(ctrs - np.asarray(rc), axis=1) < (
                    0.42 * float(root_extent)
                )

        # Active leaves stored as a set of (level, ix, iy, iz)
        leaves: set[tuple[int, int, int, int]] = set()
        n_side0 = 1 << b_lev
        for ix in range(n_side0):
            for iy in range(n_side0):
                for iz in range(n_side0):
                    leaves.add((b_lev, ix, iy, iz))

        origin = np.asarray(rc, dtype=np.float64) - 0.5 * float(root_extent)
        for cur_lev in range(b_lev, r_lev):
            cand = sorted(lf for lf in leaves if lf[0] == cur_lev)
            if not cand:
                break
            b_l = float(root_extent) * (0.5**cur_lev)
            coords_c = np.asarray([c[1:] for c in cand], dtype=np.float64)
            ctrs = origin[None, :] + (coords_c + 0.5) * b_l
            mask = np.asarray(refine_predicate(ctrs), dtype=bool)
            for keep, box in zip(mask, cand, strict=True):
                if not keep:
                    continue
                leaves.remove(box)
                _, ix, iy, iz = box
                for dx in (0, 1):
                    for dy in (0, 1):
                        for dz in (0, 1):
                            leaves.add(
                                (cur_lev + 1, 2 * ix + dx, 2 * iy + dy, 2 * iz + dz)
                            )

        # Enforce 2:1 balance: if a leaf at level l has any touching neighbor
        # at level >= l + 2, refine the coarser leaf.
        changed = True
        while changed:
            changed = False
            by_lev: dict[int, set[tuple[int, int, int]]] = {}
            for lev, ix, iy, iz in leaves:
                by_lev.setdefault(lev, set()).add((ix, iy, iz))
            to_split: list[tuple[int, int, int, int]] = []
            for lev in range(r_lev - 2, -1, -1):
                coarse_set = by_lev.get(lev)
                if not coarse_set:
                    continue
                for f_lev in range(lev + 2, r_lev + 1):
                    fine_set = by_lev.get(f_lev)
                    if not fine_set:
                        continue
                    shift = f_lev - lev
                    # A fine box (fx, fy, fz) at f_lev touches coarse box
                    # (cx, cy, cz) at lev iff its ancestor at lev is a colleague
                    # of (cx, cy, cz) and their bounding cubes intersect.
                    for fx, fy, fz in fine_set:
                        ax = fx >> shift
                        ay = fy >> shift
                        az = fz >> shift
                        # Check 3^3 colleagues around ancestor
                        for dx in (-1, 0, 1):
                            cx = ax + dx
                            if dx == -1 and (fx & ((1 << shift) - 1)) != 0:
                                continue
                            if (
                                dx == 1
                                and (fx & ((1 << shift) - 1))
                                != (1 << shift) - 1
                            ):
                                continue
                            for dy in (-1, 0, 1):
                                cy = ay + dy
                                if dy == -1 and (fy & ((1 << shift) - 1)) != 0:
                                    continue
                                if (
                                    dy == 1
                                    and (fy & ((1 << shift) - 1))
                                    != (1 << shift) - 1
                                ):
                                    continue
                                for dz in (-1, 0, 1):
                                    cz = az + dz
                                    if dz == -1 and (fz & ((1 << shift) - 1)) != 0:
                                        continue
                                    if (
                                        dz == 1
                                        and (fz & ((1 << shift) - 1))
                                        != (1 << shift) - 1
                                    ):
                                        continue
                                    if (cx, cy, cz) in coarse_set:
                                        to_split.append((lev, cx, cy, cz))
            if to_split:
                for box in set(to_split):
                    if box in leaves:
                        leaves.remove(box)
                        lev, ix, iy, iz = box
                        for dx in (0, 1):
                            for dy in (0, 1):
                                for dz in (0, 1):
                                    leaves.add(
                                        (
                                            lev + 1,
                                            2 * ix + dx,
                                            2 * iy + dy,
                                            2 * iz + dz,
                                        )
                                    )
                        changed = True

        return cls._from_leaf_set(
            leaves, root_extent=float(root_extent), root_center=rc
        )

    @classmethod
    def _from_leaf_set(
        cls,
        leaves: set[tuple[int, int, int, int]],
        *,
        root_extent: float,
        root_center: tuple[float, float, float],
    ) -> DistributedOctreeGeometry:
        """Assemble full per-level Morton hierarchy from a set of leaf tuples."""
        if not leaves:
            raise ValueError("octree leaf set must be non-empty")
        max_lev = max(lf[0] for lf in leaves)
        nlevels = max_lev + 1

        # Include all ancestors up to root
        boxes_by_lev: list[set[tuple[int, int, int]]] = [
            set() for _ in range(nlevels)
        ]
        leaf_by_lev: list[set[tuple[int, int, int]]] = [
            set() for _ in range(nlevels)
        ]
        for lev, ix, iy, iz in leaves:
            leaf_by_lev[lev].add((ix, iy, iz))
            cx, cy, cz = ix, iy, iz
            for cur in range(lev, -1, -1):
                boxes_by_lev[cur].add((cx, cy, cz))
                cx >>= 1
                cy >>= 1
                cz >>= 1

        level_keys: list[np.ndarray] = []
        level_coords: list[np.ndarray] = []
        level_parents: list[np.ndarray] = []
        level_octs: list[np.ndarray] = []
        level_leaf: list[np.ndarray] = []

        key_to_pos_prev: dict[int, int] = {}
        for lev in range(nlevels):
            coords_unsorted = np.asarray(
                sorted(boxes_by_lev[lev]), dtype=np.int64
            )
            keys_unsorted = encode_morton_3d(coords_unsorted)
            order = np.argsort(keys_unsorted, kind="stable")
            keys = np.ascontiguousarray(keys_unsorted[order], dtype=np.int64)
            coords = np.ascontiguousarray(coords_unsorted[order], dtype=np.int64)
            if lev == 0:
                parents = np.array([-1], dtype=np.int32)
                octs = np.array([0], dtype=np.int8)
            else:
                p_keys = keys >> 3
                parents = np.asarray(
                    [key_to_pos_prev[int(pk)] for pk in p_keys], dtype=np.int32
                )
                octs = (keys & 7).astype(np.int8)
            lf_set = leaf_by_lev[lev]
            is_lf = np.asarray(
                [tuple(int(v) for v in row) in lf_set for row in coords],
                dtype=bool,
            )
            level_keys.append(keys)
            level_coords.append(coords)
            level_parents.append(parents)
            level_octs.append(octs)
            level_leaf.append(is_lf)
            key_to_pos_prev = {int(k): idx for idx, k in enumerate(keys)}

        # Build global leaf table sorted by fine-equivalent Morton key
        lf_lev_list: list[int] = []
        lf_pos_list: list[int] = []
        lf_fkey_list: list[int] = []
        for lev in range(nlevels):
            shift = 3 * (max_lev - lev)
            pos_arr = np.flatnonzero(level_leaf[lev])
            for pos in pos_arr.tolist():
                lf_lev_list.append(lev)
                lf_pos_list.append(int(pos))
                lf_fkey_list.append(int(level_keys[lev][pos]) << shift)

        fkeys = np.asarray(lf_fkey_list, dtype=np.int64)
        ord_lf = np.argsort(fkeys, kind="stable")
        lf_levels = np.asarray(lf_lev_list, dtype=np.int32)[ord_lf]
        lf_pos = np.asarray(lf_pos_list, dtype=np.int32)[ord_lf]
        lf_fkeys = fkeys[ord_lf]

        is_uniform = bool(
            np.all(lf_levels == max_lev)
            and lf_levels.size == (1 << (3 * max_lev))
        )
        return cls(
            nlevels=nlevels,
            root_extent=float(root_extent),
            root_center=root_center,
            level_morton_keys=tuple(level_keys),
            level_coords=tuple(level_coords),
            level_parent_pos=tuple(level_parents),
            level_child_octant=tuple(level_octs),
            level_is_leaf=tuple(level_leaf),
            leaf_levels=lf_levels,
            leaf_pos_in_level=lf_pos,
            leaf_fine_morton_keys=lf_fkeys,
            is_uniform=is_uniform,
        )

    @classmethod
    def from_native_geometry(cls, geom: Any) -> DistributedOctreeGeometry:
        """Convert a ``NativeTreeGeometry`` (3D) into a Morton octree."""
        if int(geom.dim) != 3:
            raise ValueError(
                f"DistributedOctreeGeometry requires 3D geometry, got dim={geom.dim}"
            )
        leaf_ids = np.asarray(geom.leaf_box_ids, dtype=np.int64)
        box_levels = np.asarray(geom.box_levels, dtype=np.int32)
        box_coords = np.asarray(geom.box_coords, dtype=np.int64)
        leaves = {
            (
                int(box_levels[bid]),
                int(box_coords[bid, 0]),
                int(box_coords[bid, 1]),
                int(box_coords[bid, 2]),
            )
            for bid in leaf_ids.tolist()
        }
        root_ext = float(geom.root_extent)
        if hasattr(geom, "root_origin"):
            ro_arr = np.asarray(geom.root_origin, dtype=np.float64).ravel()
            rc_arr = ro_arr + 0.5 * root_ext
        else:
            rc_arr = np.asarray(geom.root_center, dtype=np.float64).ravel()
        return cls._from_leaf_set(
            leaves,
            root_extent=root_ext,
            root_center=(float(rc_arr[0]), float(rc_arr[1]), float(rc_arr[2])),
        )
