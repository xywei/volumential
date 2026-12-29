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


def _partition_contiguous_ranges(
    n_items: int, comm_size: int, *, brick_size: int = 1
) -> tuple[tuple[int, int], ...]:
    """Partition ``[0, n_items)`` into *comm_size* balanced contiguous ranges."""
    n = int(n_items)
    p = int(comm_size)
    bs = max(1, int(brick_size))
    if p < 1:
        raise ValueError(f"comm_size must be >= 1, got {comm_size!r}")
    if n == 0:
        return tuple((0, 0) for _ in range(p))

    if bs > 1 and n % bs == 0 and (n // bs) >= p:
        n_bricks = n // bs
        base, rem = divmod(n_bricks, p)
        ranges: list[tuple[int, int]] = []
        cursor = 0
        for r in range(p):
            width = (base + (1 if r < rem else 0)) * bs
            ranges.append((cursor, cursor + width))
            cursor += width
        return tuple(ranges)

    base, rem = divmod(n, p)
    ranges = []
    cursor = 0
    for r in range(p):
        width = base + (1 if r < rem else 0)
        ranges.append((cursor, cursor + width))
        cursor += width
    return tuple(ranges)

@dataclass(frozen=True)
class MortonBrickPartition:
    """Contiguous Morton-order 3D FMM octree partition across :math:`P` ranks.

    Distributes every octree level and global leaf list into contiguous,
    disjoint Morton ranges ``rank_box_ranges`` with zero duplication and
    computes each rank's exact remote List-2 multipole collar and List-1 leaf
    collar.
    """

    geometry: DistributedOctreeGeometry
    comm_size: int
    coarse_level: int
    brick_size: int
    rank_leaf_ranges: tuple[tuple[int, int], ...]
    rank_box_ranges: tuple[tuple[tuple[int, int], ...], ...]

    @classmethod
    def from_geometry(
        cls,
        geometry: DistributedOctreeGeometry,
        comm_size: int,
        *,
        brick_size: int = 1,
        coarse_level: int | None = None,
    ) -> MortonBrickPartition:
        """Build and verify a contiguous Morton brick partition for *geometry*."""
        p = int(comm_size)
        if p < 1:
            raise ValueError(f"comm_size must be >= 1, got {comm_size!r}")
        bs = int(brick_size)
        if bs < 1:
            raise ValueError(f"brick_size must be >= 1, got {brick_size!r}")

        max_lev = geometry.max_level
        c_lev = min(1, max_lev) if coarse_level is None else int(coarse_level)
        if c_lev < 0 or c_lev > max_lev:
            raise ValueError(
                f"coarse_level={c_lev} out of range [0, {max_lev}]"
            )

        leaf_ranges = _partition_contiguous_ranges(
            geometry.n_leaves, p, brick_size=bs
        )

        # Fine-equivalent Morton key split points induced by leaf ranges.
        # Each box at level l is assigned to the rank owning its lexicographically
        # first fine descendant key (strictly monotone across Morton-sorted boxes!).
        split_keys: list[int] = []
        split_ranks: list[int] = []
        fkeys_leaf = geometry.leaf_fine_morton_keys
        for r, (lo, hi) in enumerate(leaf_ranges):
            if lo < hi:
                split_keys.append(int(fkeys_leaf[lo]))
                split_ranks.append(r)
        split_keys_arr = np.asarray(split_keys, dtype=np.int64)
        split_ranks_arr = np.asarray(split_ranks, dtype=np.int32)

        level_ranges: list[tuple[tuple[int, int], ...]] = []
        for lev in range(geometry.nlevels):
            keys_l = geometry.level_morton_keys[lev]
            n_l = int(keys_l.size)
            shift = 3 * (max_lev - lev)
            fine_l = keys_l << shift
            if split_keys_arr.size == 0 or n_l == 0:
                level_ranges.append(tuple((0, 0) for _ in range(p)))
                continue
            idx_s = np.searchsorted(split_keys_arr, fine_l, side="right") - 1
            idx_s = np.clip(idx_s, 0, split_keys_arr.size - 1)
            owners = split_ranks_arr[idx_s]

            # Convert monotone owner array to exact contiguous (start, end) ranges
            r_list: list[tuple[int, int]] = []
            cursor = 0
            for r in range(p):
                end = int(np.searchsorted(owners, r, side="right"))
                end = max(end, cursor)
                r_list.append((cursor, end))
                cursor = end
            level_ranges.append(tuple(r_list))

        part = cls(
            geometry=geometry,
            comm_size=p,
            coarse_level=c_lev,
            brick_size=bs,
            rank_leaf_ranges=leaf_ranges,
            rank_box_ranges=tuple(level_ranges),
        )
        part.verify()
        return part

    def verify(self) -> None:
        """Verify exact partition coverage and zero duplication across all ranks."""
        p = self.comm_size
        if len(self.rank_leaf_ranges) != p:
            raise ValueError(
                f"rank_leaf_ranges length {len(self.rank_leaf_ranges)} != {p}"
            )
        cursor = 0
        for r, (lo, hi) in enumerate(self.rank_leaf_ranges):
            if lo != cursor or hi < lo:
                raise ValueError(
                    f"non-contiguous leaf range on rank {r}: ({lo}, {hi}) "
                    f"expected start {cursor}"
                )
            cursor = hi
        if cursor != self.geometry.n_leaves:
            raise ValueError(
                f"leaf ranges end at {cursor} != n_leaves {self.geometry.n_leaves}"
            )

        for lev in range(self.geometry.nlevels):
            ranges_l = self.rank_box_ranges[lev]
            if len(ranges_l) != p:
                raise ValueError(
                    f"level {lev}: rank_box_ranges length {len(ranges_l)} != {p}"
                )
            cur = 0
            for r, (lo, hi) in enumerate(ranges_l):
                if lo != cur or hi < lo:
                    raise ValueError(
                        f"level {lev} rank {r}: non-contiguous box range "
                        f"({lo}, {hi}), expected start {cur}"
                    )
                cur = hi
            n_l = self.geometry.n_boxes_at_level(lev)
            if cur != n_l:
                raise ValueError(
                    f"level {lev}: box ranges end at {cur} != n_boxes {n_l}"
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
        lev = int(level)
        pos = int(box_pos)
        n_l = self.geometry.n_boxes_at_level(lev)
        if pos < 0 or pos >= n_l:
            raise IndexError(f"box_pos {pos} out of range [0, {n_l}) at L={lev}")
        for r, (lo, hi) in enumerate(self.rank_box_ranges[lev]):
            if lo <= pos < hi:
                return r
        raise RuntimeError(f"unowned box_pos {pos} at level {lev}")

    def leaf_owner_of(self, leaf_idx: int) -> int:
        """Return the unique owner rank of global leaf index *leaf_idx*."""
        idx = int(leaf_idx)
        if idx < 0 or idx >= self.geometry.n_leaves:
            raise IndexError(
                f"leaf_idx {idx} out of range [0, {self.geometry.n_leaves})"
            )
        for r, (lo, hi) in enumerate(self.rank_leaf_ranges):
            if lo <= idx < hi:
                return r
        raise RuntimeError(f"unowned leaf_idx {idx}")

    def _owners_array_at_level(self, level: int) -> np.ndarray:
        """Return dense ``int32`` owner rank per level-*level* box position."""
        lev = int(level)
        n_l = self.geometry.n_boxes_at_level(lev)
        owners = np.empty(n_l, dtype=np.int32)
        for r, (lo, hi) in enumerate(self.rank_box_ranges[lev]):
            owners[lo:hi] = r
        return owners

    def list2_collar(self, level: int, rank: int) -> np.ndarray:
        """Return sorted remote level-*level* boxes in *rank*'s List-2 collar.

        These are the exact ghost multipoles owned by peers ``q != rank`` that
        interact via List-2 M2L with at least one box owned by *rank*.
        """
        lev = int(level)
        r = int(rank)
        lo, hi = self.owned_range(lev, r)
        if lev < 2 or lo >= hi:
            return np.empty(0, dtype=np.int32)
        _, _, remote_src, _ = _query_rank_list2_pairs(self, lev, r)
        if remote_src.size == 0:
            return np.empty(0, dtype=np.int32)
        return np.unique(remote_src).astype(np.int32)

    def list1_collar(self, rank: int) -> np.ndarray:
        """Return sorted remote global leaf indices in *rank*'s List-1 collar.

        Covers same-level colleagues as well as coarser (``dlev = -1``) and
        finer (``dlev = +1``) touching leaves on 2:1 adaptive octrees.
        """
        r = int(rank)
        lo, hi = self.owned_leaf_range(r)
        if lo >= hi:
            return np.empty(0, dtype=np.int32)
        _, _, _, bnd_s = _query_rank_list1_pairs(self, r)
        if bnd_s.size == 0:
            return np.empty(0, dtype=np.int32)
        return np.unique(bnd_s).astype(np.int32)

def _lookup_morton_positions(
    sorted_keys: np.ndarray, query_keys: np.ndarray
) -> np.ndarray:
    """Return index in *sorted_keys* for each *query_keys*, or ``-1`` if absent."""
    if sorted_keys.size == 0 or query_keys.size == 0:
        return np.full(query_keys.size, -1, dtype=np.int32)
    idx = np.searchsorted(sorted_keys, query_keys)
    in_b = idx < sorted_keys.size
    out = np.full(query_keys.size, -1, dtype=np.int32)
    valid = np.flatnonzero(in_b)
    if valid.size > 0:
        cand = idx[valid]
        hit = sorted_keys[cand] == query_keys[valid]
        out[valid[hit]] = cand[hit].astype(np.int32)
    return out

def _query_rank_list2_pairs(
    partition: MortonBrickPartition, level: int, rank: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Query all same-level List-2 pairs for owned targets on *rank* at *level*.

    Returns ``(int_t_local, int_s_local, bnd_s_global, bnd_t_local)`` plus
    packed cone/cid metadata via vectorized parity lookup in ``O(n_owned)``.
    """
    geom = partition.geometry
    lo, hi = partition.owned_range(level, rank)
    n_owned = hi - lo
    empty = np.empty(0, dtype=np.int32)
    if level < 2 or n_owned == 0:
        return empty, empty, empty, empty

    keys_l = geom.level_morton_keys[level]
    coords_l = geom.level_coords[level]
    tgt_coords = coords_l[lo:hi]
    n_side = 1 << level
    off_tbl = _list2_offsets_by_parity_3d()

    t_par = (
        (tgt_coords[:, 0] & 1)
        | ((tgt_coords[:, 1] & 1) << 1)
        | ((tgt_coords[:, 2] & 1) << 2)
    ).astype(np.int32)

    int_t_list: list[np.ndarray] = []
    int_s_list: list[np.ndarray] = []
    bnd_t_list: list[np.ndarray] = []
    bnd_s_list: list[np.ndarray] = []

    is_uniform_lev = geom.is_uniform or (keys_l.size == (1 << (3 * level)))

    for pidx in range(8):
        t_loc = np.flatnonzero(t_par == pidx).astype(np.int32)
        if t_loc.size == 0:
            continue
        tc = tgt_coords[t_loc]
        cand = tc[:, None, :] + off_tbl[pidx][None, :, :]
        in_b = np.all((cand >= 0) & (cand < n_side), axis=2)
        ti_idx, sl_idx = np.nonzero(in_b)
        if ti_idx.size == 0:
            continue
        c_hit = cand[ti_idx, sl_idx]
        s_keys = encode_morton_3d(c_hit)
        if is_uniform_lev:
            s_pos = s_keys.astype(np.int32)
            found = np.ones(s_pos.size, dtype=bool)
        else:
            s_pos = _lookup_morton_positions(keys_l, s_keys)
            found = s_pos >= 0
        if not bool(np.any(found)):
            continue
        t_f = t_loc[ti_idx[found]]
        s_f = s_pos[found]
        is_int = (s_f >= lo) & (s_f < hi)
        if bool(np.any(is_int)):
            int_t_list.append(t_f[is_int])
            int_s_list.append((s_f[is_int] - lo).astype(np.int32))
        if bool(np.any(~is_int)):
            bnd_t_list.append(t_f[~is_int])
            bnd_s_list.append(s_f[~is_int].astype(np.int32))

    int_t = np.concatenate(int_t_list) if int_t_list else empty
    int_s = np.concatenate(int_s_list) if int_s_list else empty
    bnd_s = np.concatenate(bnd_s_list) if bnd_s_list else empty
    bnd_t = np.concatenate(bnd_t_list) if bnd_t_list else empty
    return int_t, int_s, bnd_s, bnd_t

def _query_rank_list1_pairs(
    partition: MortonBrickPartition, rank: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Query exact List-1 touching leaf pairs for owned leaves on *rank*.

    Handles same-level colleagues (``dlev = 0``), coarser touching leaves
    (``dlev = -1``), and finer touching leaves (``dlev = +1``) on uniform and
    2:1-balanced adaptive octrees.

    Returns ``(int_t_local, int_s_local, bnd_t_local, bnd_s_global_leaf)``.
    """
    geom = partition.geometry
    lo, hi = partition.owned_leaf_range(rank)
    n_owned = hi - lo
    empty = np.empty(0, dtype=np.int32)
    if n_owned == 0:
        return empty, empty, empty, empty

    # Map (level, morton_key) -> global leaf index for fast exact lookup
    leaf_keys_by_lev: list[np.ndarray] = []
    leaf_gidx_by_lev: list[np.ndarray] = []
    for lev in range(geom.nlevels):
        g_idx = np.flatnonzero(geom.leaf_levels == lev).astype(np.int32)
        if g_idx.size == 0:
            leaf_keys_by_lev.append(np.empty(0, dtype=np.int64))
            leaf_gidx_by_lev.append(empty)
        else:
            pos_l = geom.leaf_pos_in_level[g_idx]
            keys_l = geom.level_morton_keys[lev][pos_l]
            ord_k = np.argsort(keys_l, kind="stable")
            leaf_keys_by_lev.append(keys_l[ord_k])
            leaf_gidx_by_lev.append(g_idx[ord_k])

    same_offs = np.asarray(
        list(itertools.product((-1, 0, 1), repeat=3)), dtype=np.int64
    )
    coarser_offs = np.asarray(
        [o for o in itertools.product((-1, 0, 1), repeat=3) if any(o)],
        dtype=np.int64,
    )
    finer_offs = np.asarray(
        [
            o
            for o in itertools.product((-1, 0, 1, 2), repeat=3)
            if not all(0 <= v <= 1 for v in o)
        ],
        dtype=np.int64,
    )

    int_t_l: list[np.ndarray] = []
    int_s_l: list[np.ndarray] = []
    bnd_t_l: list[np.ndarray] = []
    bnd_s_l: list[np.ndarray] = []

    owned_levels = geom.leaf_levels[lo:hi]
    owned_pos = geom.leaf_pos_in_level[lo:hi]

    def _record(t_loc_arr: np.ndarray, s_glob_arr: np.ndarray) -> None:
        if t_loc_arr.size == 0:
            return
        is_int = (s_glob_arr >= lo) & (s_glob_arr < hi)
        if bool(np.any(is_int)):
            int_t_l.append(t_loc_arr[is_int])
            int_s_l.append((s_glob_arr[is_int] - lo).astype(np.int32))
        if bool(np.any(~is_int)):
            bnd_t_l.append(t_loc_arr[~is_int])
            bnd_s_l.append(s_glob_arr[~is_int].astype(np.int32))

    for lev in range(geom.nlevels):
        loc_mask = np.flatnonzero(owned_levels == lev).astype(np.int32)
        if loc_mask.size == 0:
            continue
        tc = geom.level_coords[lev][owned_pos[loc_mask]]
        n_side = 1 << lev

        # 1. Same-level colleagues (dlev = 0)
        if leaf_keys_by_lev[lev].size > 0:
            cand = tc[:, None, :] + same_offs[None, :, :]
            in_b = np.all((cand >= 0) & (cand < n_side), axis=2)
            ti, oi = np.nonzero(in_b)
            if ti.size > 0:
                q_keys = encode_morton_3d(cand[ti, oi])
                hit = _lookup_morton_positions(leaf_keys_by_lev[lev], q_keys)
                ok = hit >= 0
                if bool(np.any(ok)):
                    _record(loc_mask[ti[ok]], leaf_gidx_by_lev[lev][hit[ok]])

        # 2. Coarser touching leaves (dlev = -1): parent's colleagues that touch tc
        if lev > 0 and leaf_keys_by_lev[lev - 1].size > 0:
            p_coord = tc >> 1
            ch_bit = tc & 1  # 0 or 1 per axis
            n_side_c = 1 << (lev - 1)
            # Fine box tc touches coarse colleague p_coord + off iff for every
            # axis a: off[a] == 0 or (off[a] == -1 and ch_bit[a] == 0) or
            # (off[a] == +1 and ch_bit[a] == 1).
            cand_c = p_coord[:, None, :] + coarser_offs[None, :, :]
            in_b = np.all((cand_c >= 0) & (cand_c < n_side_c), axis=2)
            touch_ax = (
                (coarser_offs[None, :, :] == 0)
                | ((coarser_offs[None, :, :] == -1) & (ch_bit[:, None, :] == 0))
                | ((coarser_offs[None, :, :] == 1) & (ch_bit[:, None, :] == 1))
            )
            valid = in_b & np.all(touch_ax, axis=2)
            ti, oi = np.nonzero(valid)
            if ti.size > 0:
                q_keys = encode_morton_3d(cand_c[ti, oi])
                hit = _lookup_morton_positions(leaf_keys_by_lev[lev - 1], q_keys)
                ok = hit >= 0
                if bool(np.any(ok)):
                    _record(
                        loc_mask[ti[ok]], leaf_gidx_by_lev[lev - 1][hit[ok]]
                    )

        # 3. Finer touching leaves (dlev = +1)
        if lev + 1 < geom.nlevels and leaf_keys_by_lev[lev + 1].size > 0:
            n_side_f = 1 << (lev + 1)
            cand_f = (2 * tc)[:, None, :] + finer_offs[None, :, :]
            in_b = np.all((cand_f >= 0) & (cand_f < n_side_f), axis=2)
            ti, oi = np.nonzero(in_b)
            if ti.size > 0:
                q_keys = encode_morton_3d(cand_f[ti, oi])
                hit = _lookup_morton_positions(leaf_keys_by_lev[lev + 1], q_keys)
                ok = hit >= 0
                if bool(np.any(ok)):
                    _record(
                        loc_mask[ti[ok]], leaf_gidx_by_lev[lev + 1][hit[ok]]
                    )

    int_t = np.concatenate(int_t_l) if int_t_l else empty
    int_s = np.concatenate(int_s_l) if int_s_l else empty
    bnd_t = np.concatenate(bnd_t_l) if bnd_t_l else empty
    bnd_s = np.concatenate(bnd_s_l) if bnd_s_l else empty
    return int_t, int_s, bnd_t, bnd_s
