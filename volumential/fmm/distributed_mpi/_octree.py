# SPDX-License-Identifier: MIT
"""64-bit 3D Morton coding, List-2 cone tables, and octree geometry."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential._runtime.traversal import (
    _list2_offset_table,
    decode_morton_level_i64,
    encode_morton_level_i64,
)
from volumential.fmm.distributed_mpi._comm import MAX_MORTON_LEVEL_3D


def encode_morton_3d(coords: np.ndarray) -> np.ndarray:
    """Encode ``(N, 3)`` nonnegative integer coordinates to ``int64`` Morton keys."""
    pts = np.asarray(coords, np.int64)
    if (
        pts.ndim == 2
        and pts.shape[1] == 3
        and pts.shape[0] > 0
        and int(pts.min()) < 0
    ):
        raise OverflowError(f"coords must lie in [0, 2**{MAX_MORTON_LEVEL_3D})")
    return encode_morton_level_i64(pts, 3, MAX_MORTON_LEVEL_3D)


def decode_morton_3d(keys: np.ndarray, level: int) -> np.ndarray:
    """Decode ``int64`` 3D Morton keys at *level* into ``(N, 3)`` coordinates."""
    lev, k = int(level), np.asarray(keys, np.int64)
    if not (0 <= lev <= MAX_MORTON_LEVEL_3D):
        raise ValueError(f"level must be in [0, {MAX_MORTON_LEVEL_3D}], got {lev}")
    if k.ndim == 1 and k.size > 0 and int(np.max(k)) >= (1 << (3 * lev)):
        raise ValueError(f"Morton key out of range [0, 8**{lev})")
    return decode_morton_level_i64(k, 3, lev)


@lru_cache(maxsize=1)
def _list2_offsets_by_parity_3d() -> np.ndarray:
    """Return ``(8, 189, 3)`` exact same-level List-2 integer offsets per parity."""
    return _list2_offset_table(3).astype(np.int64)

@lru_cache(maxsize=1)
def _canonical_list2_cone_tables_3d() -> tuple[
    tuple[np.ndarray, ...], np.ndarray, np.ndarray
]:
    """Return 3D 6-cone local offset tables and packed ``7^3`` cone/cid LUTs."""
    cones: list[list[tuple[int, int, int]]] = [[] for _ in range(6)]
    cone_lut, cid_lut = np.full(343, -1, np.int32), np.full(343, -1, np.int32)
    for dx, dy, dz in itertools.product(range(-3, 4), repeat=3):
        if max(abs(dx), abs(dy), abs(dz)) < 2:
            continue
        if abs(dz) >= 2:
            c, loc = (0, (dx, dy, dz)) if dz > 0 else (1, (dx, dy, -dz))
        elif abs(dy) >= 2:
            c, loc = (2, (dz, dx, dy)) if dy > 0 else (3, (dz, dx, -dy))
        else:
            c, loc = (4, (dy, dz, dx)) if dx > 0 else (5, (dy, dz, -dx))
        pk = ((dx + 3) * 7 + (dy + 3)) * 7 + (dz + 3)
        cone_lut[pk], cid_lut[pk] = c, len(cones[c])
        cones[c].append(loc)
    return tuple(np.asarray(c, np.int32) for c in cones), cone_lut, cid_lut

def _split_box(box: tuple[int, int, int, int]) -> list[tuple[int, int, int, int]]:
    """Return the 8 child ``(level+1, ix, iy, iz)`` tuples of *box*."""
    lv, ix, iy, iz = box
    return [(lv + 1, 2 * ix + dx, 2 * iy + dy, 2 * iz + dz)
            for dx, dy, dz in itertools.product((0, 1), repeat=3)]

def _touch_deltas(coord: int, mask: int) -> tuple[int, ...]:
    """Return coarse-neighbor axis offsets in ``{-1, 0, +1}`` touched by *coord*."""
    rem = coord & mask
    return tuple(d for d in (-1, 0, 1)
                 if d == 0 or (d < 0 and rem == 0) or (d > 0 and rem == mask))

@dataclass(frozen=True)
class DistributedOctreeGeometry:
    """Morton-sorted 3D FMM octree geometry supporting uniform and adaptive trees."""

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
        lv = int(level)
        orig = np.asarray(self.root_center, float) - 0.5 * self.root_extent
        return orig[None, :] + (
            self.level_coords[lv].astype(np.float64) + 0.5
        ) * self.box_extent(lv)

    def leaf_centers(self) -> np.ndarray:
        """Return ``(n_leaves, 3)`` physical centers in global leaf Morton order."""
        out = np.empty((self.n_leaves, 3), np.float64)
        for lv in range(self.nlevels):
            if np.any(m := self.leaf_levels == lv):
                out[m] = self.box_centers_at_level(lv)[self.leaf_pos_in_level[m]]
        return out

    def leaf_quadrature_points_and_weights(
        self, quad_order: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(points (n_leaves, q^3, 3), weights (n_leaves, q^3))``."""
        q = int(quad_order)
        if q < 1:
            raise ValueError(f"quad_order must be >= 1, got {quad_order!r}")
        xi, wi = leggauss(q)
        rpts = np.stack(
            np.meshgrid(*([0.5 * xi] * 3), indexing="ij"), -1
        ).reshape(-1, 3)
        rw = np.prod(np.meshgrid(*([0.5 * wi] * 3), indexing="ij"), 0).ravel()
        ctrs = self.leaf_centers()
        pts = np.empty((self.n_leaves, q**3, 3), np.float64)
        wts = np.empty((self.n_leaves, q**3), np.float64)
        for lv in range(self.nlevels):
            if (idx := np.flatnonzero(self.leaf_levels == lv)).size:
                b_l = self.box_extent(lv)
                pts[idx] = ctrs[idx, None, :] + b_l * rpts[None, :, :]
                wts[idx] = (b_l**3) * rw[None, :]
        return pts, wts

    @classmethod
    def uniform(
        cls, nlevels: int, *, root_extent: float = 2.0,
        root_center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> DistributedOctreeGeometry:
        """Build a uniform 3D octree of depth ``L = nlevels - 1``."""
        nl, ml = int(nlevels), int(nlevels) - 1
        if nl < 2 or ml > MAX_MORTON_LEVEL_3D:
            raise (OverflowError if ml > MAX_MORTON_LEVEL_3D else ValueError)(
                f"invalid nlevels={nlevels!r}"
            )
        ks = tuple(np.arange(1 << (3 * lv), dtype=np.int64) for lv in range(nl))
        nlf = 1 << (3 * ml)
        rc = (float(root_center[0]), float(root_center[1]), float(root_center[2]))
        pars = (np.array([-1], np.int32),
                *((ks[lv] >> 3).astype(np.int32) for lv in range(1, nl)))
        octs = (np.array([0], np.int8),
                *((ks[lv] & 7).astype(np.int8) for lv in range(1, nl)))
        return cls(
            nl, float(root_extent), rc, ks,
            tuple(decode_morton_3d(ks[lv], lv) for lv in range(nl)), pars, octs,
            tuple(np.full(ks[lv].size, lv == ml, bool) for lv in range(nl)),
            np.full(nlf, ml, np.int32), np.arange(nlf, dtype=np.int32),
            np.arange(nlf, dtype=np.int64), True,
        )

    @classmethod
    def adaptive_graded(
        cls, base_level: int, refined_level: int,
        refine_predicate: Callable[[np.ndarray], np.ndarray] | None = None, *,
        root_extent: float = 2.0,
        root_center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> DistributedOctreeGeometry:
        """Build a 2:1-balanced adaptive 3D octree in Morton order."""
        bl, rl = int(base_level), int(refined_level)
        if bl < 1 or rl < bl:
            raise ValueError(f"expected 1 <= base <= refined, got ({bl}, {rl})")
        if rl > MAX_MORTON_LEVEL_3D:
            raise OverflowError(f"refined_level={rl} > {MAX_MORTON_LEVEL_3D}")
        rc = (float(root_center[0]), float(root_center[1]), float(root_center[2]))
        rc_a, ext = np.asarray(rc, np.float64), float(root_extent)
        def _def_pred(c: np.ndarray) -> np.ndarray:
            return np.linalg.norm(c - rc_a, axis=1) < (0.42 * ext)
        pred, orig = refine_predicate or _def_pred, rc_a - 0.5 * ext
        leaves = {(bl, ix, iy, iz)
                  for ix, iy, iz in itertools.product(range(1 << bl), repeat=3)}
        for cur in range(bl, rl):
            if not (cand := sorted(lf for lf in leaves if lf[0] == cur)):
                break
            ctrs = orig[None, :] + (
                np.asarray([c[1:] for c in cand], np.float64) + 0.5
            ) * (ext * (0.5**cur))
            for keep, box in zip(np.asarray(pred(ctrs), bool), cand, strict=True):
                if keep:
                    leaves.remove(box)
                    leaves.update(_split_box(box))
        while True:
            by_lv: dict[int, set[tuple[int, int, int]]] = {}
            for lv, ix, iy, iz in leaves:
                by_lv.setdefault(lv, set()).add((ix, iy, iz))
            to_split = {
                (lv, (fx >> (flv - lv)) + dx, (fy >> (flv - lv)) + dy,
                 (fz >> (flv - lv)) + dz)
                for lv in range(rl - 2, -1, -1) if (c_set := by_lv.get(lv))
                for flv in range(lv + 2, rl + 1)
                for msk in ((1 << (flv - lv)) - 1,)
                for fx, fy, fz in by_lv.get(flv, ())
                for dx, dy, dz in itertools.product(
                    _touch_deltas(fx, msk), _touch_deltas(fy, msk),
                    _touch_deltas(fz, msk),
                )
                if ((fx >> (flv - lv)) + dx, (fy >> (flv - lv)) + dy,
                    (fz >> (flv - lv)) + dz) in c_set
            }
            if not to_split:
                break
            for box in to_split & leaves:
                leaves.remove(box)
                leaves.update(_split_box(box))
        return cls._from_leaf_set(leaves, root_extent=ext, root_center=rc)

    @classmethod
    def _from_leaf_set(
        cls, leaves: set[tuple[int, int, int, int]], *,
        root_extent: float, root_center: tuple[float, float, float],
    ) -> DistributedOctreeGeometry:
        """Assemble full per-level Morton hierarchy from a set of leaf tuples."""
        if not leaves:
            raise ValueError("octree leaf set must be non-empty")
        ml = max(lf[0] for lf in leaves)
        nl = ml + 1
        boxes: list[set[tuple[int, int, int]]] = [set() for _ in range(nl)]
        lf_s: list[set[tuple[int, int, int]]] = [set() for _ in range(nl)]
        for lv, ix, iy, iz in leaves:
            lf_s[lv].add((ix, iy, iz))
            cx, cy, cz = ix, iy, iz
            for cur in range(lv, -1, -1):
                boxes[cur].add((cx, cy, cz))
                cx, cy, cz = cx >> 1, cy >> 1, cz >> 1
        lk, lc, lp, lo, ll = [], [], [], [], []
        for lv in range(nl):
            cu = np.asarray(sorted(boxes[lv]), np.int64)
            ku = encode_morton_3d(cu)
            ok = np.argsort(ku, kind="stable")
            ks = np.ascontiguousarray(ku[ok], np.int64)
            lk.append(ks)
            lc.append(np.ascontiguousarray(cu[ok], np.int64))
            lp.append(np.array([-1], np.int32) if lv == 0
                      else np.searchsorted(lk[-2], ks >> 3).astype(np.int32))
            lo.append(np.array([0], np.int8) if lv == 0
                      else (ks & 7).astype(np.int8))
            ll.append(
                np.isin(ks, encode_morton_3d(np.asarray(sorted(lf_s[lv]), np.int64)))
                if lf_s[lv] else np.zeros(ks.size, bool)
            )
        lpos = [np.flatnonzero(lf).astype(np.int32) for lf in ll]
        fk = np.concatenate([lk[lv][p] << (3 * (ml - lv))
                             for lv, p in enumerate(lpos) if p.size])
        olf = np.argsort(fk, kind="stable")
        llv = np.concatenate([np.full(p.size, lv, np.int32)
                              for lv, p in enumerate(lpos) if p.size])[olf]
        return cls(
            nl, float(root_extent), root_center, tuple(lk), tuple(lc), tuple(lp),
            tuple(lo), tuple(ll), llv,
            np.concatenate([p for p in lpos if p.size])[olf], fk[olf],
            bool(np.all(llv == ml) and llv.size == (1 << (3 * ml))),
        )

    @classmethod
    def from_native_geometry(cls, geom: Any) -> DistributedOctreeGeometry:
        """Convert a ``NativeTreeGeometry`` (3D) into a Morton octree."""
        if int(geom.dim) != 3:
            raise ValueError(f"requires 3D geometry, got dim={geom.dim}")
        bl = np.asarray(geom.box_levels, np.int32)
        bc = np.asarray(geom.box_coords, np.int64)
        leaves = {(int(bl[b]), int(bc[b, 0]), int(bc[b, 1]), int(bc[b, 2]))
                  for b in np.asarray(geom.leaf_box_ids, np.int64).tolist()}
        ext = float(geom.root_extent)
        rc = (np.asarray(geom.root_origin, float).ravel() + 0.5 * ext
              if hasattr(geom, "root_origin")
              else np.asarray(geom.root_center, float).ravel())
        return cls._from_leaf_set(
            leaves, root_extent=ext,
            root_center=(float(rc[0]), float(rc[1]), float(rc[2])),
        )
