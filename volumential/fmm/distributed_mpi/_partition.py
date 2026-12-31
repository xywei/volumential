# SPDX-License-Identifier: MIT
"""Morton brick partitioning and local List-1/List-2 pair queries."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from volumential.fmm.distributed_mpi._octree import (
    DistributedOctreeGeometry,
    _list2_offsets_by_parity_3d,
    encode_morton_3d,
)


_Buckets = tuple[
    list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]
]

def _partition_contiguous_ranges(
    n_items: int, comm_size: int, *, brick_size: int = 1
) -> tuple[tuple[int, int], ...]:
    """Partition ``[0, n_items)`` into *comm_size* balanced contiguous ranges."""
    n, p, bs = int(n_items), int(comm_size), max(1, int(brick_size))
    if p < 1:
        raise ValueError(f"comm_size must be >= 1, got {comm_size!r}")
    if n == 0:
        return tuple((0, 0) for _ in range(p))
    step = bs if (bs > 1 and n % bs == 0 and (n // bs) >= p) else 1
    base, rem = divmod(n // step, p)
    ranges, cur = [], 0
    for r in range(p):
        w = (base + (1 if r < rem else 0)) * step
        ranges.append((cur, cur + w))
        cur += w
    return tuple(ranges)

def _verify_ranges(
    ranges: tuple[tuple[int, int], ...], total: int, comm_size: int, label: str
) -> None:
    """Verify *ranges* partition ``[0, total)`` across *comm_size* ranks."""
    if len(ranges) != comm_size:
        raise ValueError(f"{label} length {len(ranges)} != {comm_size}")
    cur = 0
    for r, (lo, hi) in enumerate(ranges):
        if lo != cur or hi < lo:
            raise ValueError(f"{label} rank {r}: ({lo}, {hi}) != start {cur}")
        cur = hi
    if cur != total:
        raise ValueError(f"{label} ends at {cur} != {total}")

def _find_owner(
    ranges: tuple[tuple[int, int], ...], idx: int, total: int, label: str
) -> int:
    """Return the unique rank owning *idx* in contiguous *ranges*."""
    if not (0 <= idx < total):
        raise IndexError(f"{label} {idx} out of range [0, {total})")
    for r, (lo, hi) in enumerate(ranges):
        if lo <= idx < hi:
            return r
    raise RuntimeError(f"unowned {label} {idx}")

@dataclass(frozen=True)
class MortonBrickPartition:
    """Contiguous Morton-order 3D FMM octree partition across :math:`P` ranks."""

    geometry: DistributedOctreeGeometry
    comm_size: int
    coarse_level: int
    brick_size: int
    rank_leaf_ranges: tuple[tuple[int, int], ...]
    rank_box_ranges: tuple[tuple[tuple[int, int], ...], ...]

    @classmethod
    def from_geometry(
        cls, geometry: DistributedOctreeGeometry, comm_size: int, *,
        brick_size: int = 1, coarse_level: int | None = None,
    ) -> MortonBrickPartition:
        """Build and verify a contiguous Morton brick partition for *geometry*."""
        p, bs, ml = int(comm_size), int(brick_size), geometry.max_level
        if p < 1 or bs < 1:
            raise ValueError(f"comm_size and brick_size must be >= 1: ({p}, {bs})")
        cl = min(1, ml) if coarse_level is None else int(coarse_level)
        if not (0 <= cl <= ml):
            raise ValueError(f"coarse_level={cl} out of range [0, {ml}]")
        lf_r = _partition_contiguous_ranges(geometry.n_leaves, p, brick_size=bs)
        fk = geometry.leaf_fine_morton_keys
        sp = [(int(fk[lo]), r) for r, (lo, hi) in enumerate(lf_r) if lo < hi]
        sk = np.asarray([s[0] for s in sp], np.int64)
        sr = np.asarray([s[1] for s in sp], np.int32)
        lv_r: list[tuple[tuple[int, int], ...]] = []
        for lv in range(geometry.nlevels):
            kl = geometry.level_morton_keys[lv]
            if sk.size == 0 or kl.size == 0:
                lv_r.append(tuple((0, 0) for _ in range(p)))
                continue
            pos = np.searchsorted(sk, kl << (3 * (ml - lv)), "right") - 1
            owners = sr[np.clip(pos, 0, sk.size - 1)]
            rl, cur = [], 0
            for r in range(p):
                end = max(int(np.searchsorted(owners, r, "right")), cur)
                rl.append((cur, end))
                cur = end
            lv_r.append(tuple(rl))
        part = cls(geometry, p, cl, bs, lf_r, tuple(lv_r))
        part.verify()
        return part

    def verify(self) -> None:
        """Verify exact partition coverage and zero duplication across all ranks."""
        g, p = self.geometry, self.comm_size
        _verify_ranges(self.rank_leaf_ranges, g.n_leaves, p, "leaf")
        for lv in range(g.nlevels):
            _verify_ranges(
                self.rank_box_ranges[lv], g.n_boxes_at_level(lv), p, f"L={lv}"
            )

    def owned_range(self, level: int, rank: int) -> tuple[int, int]:
        """Return contiguous ``(start, end)`` level-*level* box range for *rank*."""
        return self.rank_box_ranges[int(level)][int(rank)]

    def owned_leaf_range(self, rank: int) -> tuple[int, int]:
        """Return contiguous ``(start, end)`` global leaf range for *rank*."""
        return self.rank_leaf_ranges[int(rank)]

    def owned_leaf_indices(self, rank: int) -> np.ndarray:
        """Return ``int32`` global leaf indices owned by *rank*."""
        lo, hi = self.owned_leaf_range(rank)
        return np.arange(lo, hi, dtype=np.int32)

    def owner_of(self, level: int, box_pos: int) -> int:
        """Return the unique owner rank of level-*level* box position *box_pos*."""
        lv = int(level)
        return _find_owner(self.rank_box_ranges[lv], int(box_pos),
                           self.geometry.n_boxes_at_level(lv), f"L={lv}")

    def leaf_owner_of(self, leaf_idx: int) -> int:
        """Return the unique owner rank of global leaf index *leaf_idx*."""
        return _find_owner(self.rank_leaf_ranges, int(leaf_idx),
                           self.geometry.n_leaves, "leaf")

    def list2_collar(self, level: int, rank: int) -> np.ndarray:
        """Return sorted remote level-*level* boxes in *rank*'s List-2 collar."""
        lv, r = int(level), int(rank)
        lo, hi = self.owned_range(lv, r)
        if lv < 2 or lo >= hi:
            return np.empty(0, np.int32)
        src = _query_rank_list2_pairs(self, lv, r)[2]
        return np.unique(src).astype(np.int32) if src.size else src

    def list1_collar(self, rank: int) -> np.ndarray:
        """Return sorted remote global leaf indices in *rank*'s List-1 collar."""
        r = int(rank)
        lo, hi = self.owned_leaf_range(r)
        if lo >= hi:
            return np.empty(0, np.int32)
        src = _query_rank_list1_pairs(self, r)[3]
        return np.unique(src).astype(np.int32) if src.size else src

def _lookup_morton_positions(
    sorted_keys: np.ndarray, query_keys: np.ndarray
) -> np.ndarray:
    """Return index in *sorted_keys* for each *query_keys*, or ``-1`` if absent."""
    out = np.full(query_keys.size, -1, np.int32)
    if sorted_keys.size == 0 or query_keys.size == 0:
        return out
    idx = np.searchsorted(sorted_keys, query_keys)
    if (valid := np.flatnonzero(idx < sorted_keys.size)).size:
        cand = idx[valid]
        hit = sorted_keys[cand] == query_keys[valid]
        out[valid[hit]] = cand[hit].astype(np.int32)
    return out

def _append_split(
    t_arr: np.ndarray, s_arr: np.ndarray, lo: int, hi: int, b: _Buckets
) -> None:
    """Split ``(t, s)`` pairs into interior ``[lo, hi)`` and boundary buckets."""
    is_int = (s_arr >= lo) & (s_arr < hi)
    if np.any(is_int):
        b[0].append(t_arr[is_int])
        b[1].append((s_arr[is_int] - lo).astype(np.int32))
    if np.any(~is_int):
        b[2].append(t_arr[~is_int])
        b[3].append(s_arr[~is_int].astype(np.int32))

def _query_rank_list2_pairs(
    partition: MortonBrickPartition, level: int, rank: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Query all same-level List-2 pairs for owned targets on *rank* at *level*."""
    geom, empty = partition.geometry, np.empty(0, np.int32)
    lo, hi = partition.owned_range(level, rank)
    if level < 2 or lo >= hi:
        return empty, empty, empty, empty
    kl, tc = geom.level_morton_keys[level], geom.level_coords[level][lo:hi]
    n_side, off_tbl = 1 << level, _list2_offsets_by_parity_3d()
    t_par = ((tc[:, 0] & 1) | ((tc[:, 1] & 1) << 1)
             | ((tc[:, 2] & 1) << 2)).astype(np.int32)
    is_u = geom.is_uniform or (kl.size == (1 << (3 * level)))
    buckets: _Buckets = ([], [], [], [])
    for pidx in range(8):
        if not (tl := np.flatnonzero(t_par == pidx).astype(np.int32)).size:
            continue
        cand = tc[tl, None, :] + off_tbl[pidx][None, :, :]
        ti, si = np.nonzero(np.all((cand >= 0) & (cand < n_side), axis=2))
        if not ti.size:
            continue
        sk = encode_morton_3d(cand[ti, si])
        if is_u:
            _append_split(tl[ti], sk.astype(np.int32), lo, hi, buckets)
        elif np.any(found := (sp := _lookup_morton_positions(kl, sk)) >= 0):
            _append_split(tl[ti[found]], sp[found], lo, hi, buckets)
    it, is_, bt, bs = (np.concatenate(x) if x else empty for x in buckets)
    return it, is_, bs, bt

def _query_rank_list1_pairs(
    partition: MortonBrickPartition, rank: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Query exact List-1 touching leaf pairs (dlev in {-1, 0, +1}) on *rank*."""
    geom, empty = partition.geometry, np.empty(0, np.int32)
    lo, hi = partition.owned_leaf_range(rank)
    if lo >= hi:
        return empty, empty, empty, empty
    lf_k, lf_g = [], []
    for lv in range(geom.nlevels):
        if (gi := np.flatnonzero(geom.leaf_levels == lv).astype(np.int32)).size:
            kl = geom.level_morton_keys[lv][geom.leaf_pos_in_level[gi]]
            ok = np.argsort(kl, kind="stable")
            lf_k.append(kl[ok])
            lf_g.append(gi[ok])
        else:
            lf_k.append(np.empty(0, np.int64))
            lf_g.append(empty)

    p3 = list(itertools.product((-1, 0, 1), repeat=3))
    same_o = np.asarray(p3, np.int64)
    crs_o = np.asarray([o for o in p3 if any(o)], np.int64)
    fin_o = np.asarray([o for o in itertools.product((-1, 0, 1, 2), repeat=3)
                        if not all(0 <= v <= 1 for v in o)], np.int64)
    buckets: _Buckets = ([], [], [], [])
    own_lv, own_pos = geom.leaf_levels[lo:hi], geom.leaf_pos_in_level[lo:hi]
    def _probe(loc: np.ndarray, c: np.ndarray, v: np.ndarray, tl: int) -> None:
        ti, oi = np.nonzero(v)
        if ti.size:
            hit = _lookup_morton_positions(lf_k[tl], encode_morton_3d(c[ti, oi]))
            if np.any(ok := hit >= 0):
                _append_split(loc[ti[ok]], lf_g[tl][hit[ok]], lo, hi, buckets)
    for lv in range(geom.nlevels):
        if not (loc := np.flatnonzero(own_lv == lv).astype(np.int32)).size:
            continue
        tc = geom.level_coords[lv][own_pos[loc]]
        if lf_k[lv].size:
            c = tc[:, None, :] + same_o[None, :, :]
            _probe(loc, c, np.all((c >= 0) & (c < (1 << lv)), axis=2), lv)
        if lv > 0 and lf_k[lv - 1].size:
            ch, cc = tc & 1, (tc >> 1)[:, None, :] + crs_o[None, :, :]
            in_b = np.all((cc >= 0) & (cc < (1 << (lv - 1))), axis=2)
            touch = ((crs_o[None, :, :] == 0)
                     | ((crs_o[None, :, :] == -1) & (ch[:, None, :] == 0))
                     | ((crs_o[None, :, :] == 1) & (ch[:, None, :] == 1)))
            _probe(loc, cc, in_b & np.all(touch, axis=2), lv - 1)
        if lv + 1 < geom.nlevels and lf_k[lv + 1].size:
            cf = (2 * tc)[:, None, :] + fin_o[None, :, :]
            in_f = np.all((cf >= 0) & (cf < (1 << (lv + 1))), axis=2)
            _probe(loc, cf, in_f, lv + 1)
    res = tuple(np.concatenate(x) if x else empty for x in buckets)
    return res  # type: ignore[return-value]
