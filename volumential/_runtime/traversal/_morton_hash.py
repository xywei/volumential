# SPDX-License-Identifier: MIT
"""Compact open-addressing Morton hash table and 2:1 balance verification."""

from __future__ import annotations

import contextlib
import math
import weakref
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from volumential._runtime.device import to_device, to_host
from volumential._runtime.schedule import select_1d_schedule, specialize_schedule
from volumential._runtime.traversal._constants import (
    _LEVEL_MULTIPLIER,
    _encode_morton_np,
    _hash_key_np,
    _list2_offset_table,
    _morton_dilation_lut,
    _pow2_diff_table,
    _pow2_table,
    list1_case_specs_for_dim,
)
from volumential._runtime.traversal._geometry import NativeTreeGeometry
from volumential._runtime.traversal._kernels import (
    _morton_encode_2d_schedule,
    _morton_encode_3d_schedule,
    _morton_hash_lookup_schedule,
    _morton_hash_slot_schedule,
)


@dataclass
class MortonHashTable:
    """Compact open-addressing linear-probing Morton hash table.

    Stores ``ht_keys`` (int64, ``-1`` for empty) and ``ht_vals`` (int32,
    ``box_id * 2 + is_leaf`` for occupied, ``-1`` for empty) with power-of-2
    capacity so GPU lookups lower ``% cap`` to a single bitmask.
    """

    dim: int
    capacity: int
    max_probe_len: int
    ht_keys: np.ndarray
    ht_vals: np.ndarray
    box_keys: np.ndarray
    morton_order: np.ndarray
    _dev_cache: weakref.WeakKeyDictionary[Any, dict[str, Any]] = field(
        default_factory=weakref.WeakKeyDictionary, init=False, repr=False
    )

    @property
    def nbytes(self) -> int:
        """Return total byte footprint of the hash table arrays."""
        return int(self.ht_keys.nbytes + self.ht_vals.nbytes)

    def _device_buffers(
        self, geom: NativeTreeGeometry, queue: Any
    ) -> dict[str, Any]:
        """Return cached OpenCL device buffers for this hash table and geometry."""
        ctx = queue.context
        try:
            cached = self._dev_cache.get(ctx)
        except TypeError:
            cached = None
        if cached is not None:
            return cached
        coords = geom.box_coords.astype(np.int32, copy=False)
        bufs: dict[str, Any] = {
            "ht_keys": to_device(queue, self.ht_keys),
            "ht_vals": to_device(queue, self.ht_vals),
            "lut": to_device(queue, _morton_dilation_lut(self.dim)),
            "pow2": to_device(queue, _pow2_table()),
            "pow2_diff": to_device(queue, _pow2_diff_table()),
            "box_cx": to_device(queue, np.ascontiguousarray(coords[:, 0])),
            "box_cy": to_device(queue, np.ascontiguousarray(coords[:, 1])),
            "box_levels": to_device(queue, geom.box_levels),
            "leaf_ids": to_device(queue, geom.leaf_box_ids),
            "list2_offsets_shifted": to_device(
                queue,
                np.ascontiguousarray(
                    np.transpose(_list2_offset_table(self.dim) + 4, (0, 2, 1)),
                    dtype=np.int32,
                ),
            ),
        }
        if self.dim == 3:
            bufs["box_cz"] = to_device(queue, np.ascontiguousarray(coords[:, 2]))
        with contextlib.suppress(TypeError):
            self._dev_cache[ctx] = bufs
        return bufs

    def _lookup_keys_dev(
        self,
        query_keys_dev: Any,
        n_items_val: int,
        queue: Any,
        *,
        transform: str = "auto",
        leaf_only: bool = False,
        ht_keys_dev: Any | None = None,
        ht_vals_dev: Any | None = None,
    ) -> Any:
        """Run ``morton_hash_lookup_kernel`` on device buffers and return output."""
        if ht_keys_dev is None or ht_vals_dev is None:
            try:
                cached = self._dev_cache.get(queue.context)
            except TypeError:
                cached = None
            if cached is not None:
                ht_keys_dev, ht_vals_dev = cached["ht_keys"], cached["ht_vals"]
            else:
                ht_keys_dev = to_device(queue, self.ht_keys)
                ht_vals_dev = to_device(queue, self.ht_vals)
        h0_dev_i64 = to_device(queue, np.zeros(n_items_val, dtype=np.int64))
        select_1d_schedule(_morton_hash_slot_schedule, queue, transform).launch(
            queue,
            query_keys=query_keys_dev,
            out_h0=h0_dev_i64,
            cap_val=int(self.capacity),
        )
        out_dev = to_device(queue, np.full(n_items_val, -1, dtype=np.int32))
        base_sched = select_1d_schedule(
            _morton_hash_lookup_schedule, queue, transform
        )
        specialize_schedule(
            base_sched, ("cap", self.capacity), ("leaf_only", bool(leaf_only))
        ).launch(
            queue,
            query_keys=query_keys_dev,
            query_h0=h0_dev_i64.astype(np.int32, queue=queue),
            ht_keys=ht_keys_dev,
            ht_vals=ht_vals_dev,
            out_ids=out_dev,
            max_probe=self.max_probe_len,
        )
        return out_dev

    def lookup_keys(
        self,
        query_keys: np.ndarray,
        *,
        leaf_only: bool = False,
        queue: Any | None = None,
        transform: str = "auto",
    ) -> np.ndarray:
        """Look up packed int64 Morton keys and return int32 box IDs."""
        q = np.ascontiguousarray(query_keys, dtype=np.int64)
        n = int(q.shape[0])
        if n == 0:
            return np.empty(0, dtype=np.int32)
        if queue is not None:
            out_dev = self._lookup_keys_dev(
                to_device(queue, q),
                n,
                queue,
                transform=transform,
                leaf_only=leaf_only,
            )
            return to_host(queue, out_dev).astype(np.int32, copy=False)

        out = np.full(n, -1, dtype=np.int32)
        valid = q >= 0
        if not np.any(valid):
            return out
        all_valid = bool(np.all(valid))
        vq = q if all_valid else q[valid]
        res = out if all_valid else np.full(vq.shape[0], -1, dtype=np.int32)

        cap = int(self.capacity)
        is_pow2 = cap > 0 and (cap & (cap - 1)) == 0
        mask = np.int64(cap - 1)
        ht_keys, ht_vals = self.ht_keys, self.ht_vals
        h0 = _hash_key_np(vq, cap)

        active: np.ndarray | None = None
        a_keys, a_h0 = vq, h0
        for p in range(self.max_probe_len):
            a_slots = (
                a_h0
                if p == 0
                else ((a_h0 + p) & mask if is_pow2 else (a_h0 + p) % cap)
            )
            a_sk = ht_keys[a_slots]
            a_hit = a_sk == a_keys
            if np.any(a_hit):
                fv = ht_vals[a_slots[a_hit]]
                hit_idx = np.flatnonzero(a_hit) if active is None else active[a_hit]
                if leaf_only:
                    is_lf = (fv & 1) == 1
                    if np.any(is_lf):
                        res[hit_idx[is_lf]] = fv[is_lf] >> 1
                else:
                    res[hit_idx] = fv >> 1
            keep = (~a_hit) & (a_sk != -1)
            if not np.any(keep):
                break
            active = np.flatnonzero(keep) if active is None else active[keep]
            a_keys, a_h0 = a_keys[keep], a_h0[keep]

        if not all_valid:
            out[valid] = res
        return out


def build_morton_hash_table(
    geom: NativeTreeGeometry,
    *,
    queue: Any | None = None,
    transform: str = "auto",
    load_factor: float = 0.5,
) -> MortonHashTable:
    """Build a compact open-addressing Morton hash table for *geom*.

    When *queue* is provided, Morton key encoding runs on the OpenCL device via
    ``morton_encode_2d_kernel`` / ``morton_encode_3d_kernel``.
    """
    n_boxes = geom.n_boxes
    coords = geom.box_coords
    if queue is not None:
        out_dev = to_device(queue, np.empty(n_boxes, dtype=np.int64))
        kw: dict[str, Any] = {
            "ix": to_device(queue, np.ascontiguousarray(coords[:, 0])),
            "iy": to_device(queue, np.ascontiguousarray(coords[:, 1])),
            "levels": to_device(queue, geom.box_levels),
            "out_keys": out_dev,
        }
        lut_dev = to_device(queue, _morton_dilation_lut(geom.dim))
        if geom.dim == 2:
            sched_fn, kw["lut2"] = _morton_encode_2d_schedule, lut_dev
        else:
            sched_fn = _morton_encode_3d_schedule
            kw["iz"] = to_device(queue, np.ascontiguousarray(coords[:, 2]))
            kw["lut3"] = lut_dev
        select_1d_schedule(sched_fn, queue, transform).launch(queue, **kw)
        box_keys = to_host(queue, out_dev).astype(np.int64, copy=False)
    else:
        box_keys = _encode_morton_np(coords, geom.box_levels, geom.dim)

    min_cap = max(8, math.ceil(n_boxes / max(0.25, min(0.75, load_factor))))
    cap = 1 << (min_cap - 1).bit_length()
    if n_boxes >= (1 << 30):
        raise OverflowError(
            f"n_boxes={n_boxes} exceeds int32 Morton hash value capacity (< 2**30)"
        )
    ht_keys_list = [-1] * cap
    ht_vals_list = [-1] * cap
    h0 = _hash_key_np(box_keys, cap).tolist()
    keys_list = box_keys.tolist()
    leaf_list = geom.is_leaf_mask.tolist()

    max_probe = 1
    mask = cap - 1
    for b in range(n_boxes):
        slot = h0[b]
        probe = 1
        while ht_keys_list[slot] != -1:
            slot = (slot + 1) & mask
            probe += 1
        ht_keys_list[slot] = keys_list[b]
        ht_vals_list[slot] = (b << 1) | leaf_list[b]
        max_probe = max(max_probe, probe)
    ht_keys = np.asarray(ht_keys_list, dtype=np.int64)
    ht_vals = np.asarray(ht_vals_list, dtype=np.int32)

    max_lev = geom.n_levels - 1
    shifts = (max_lev - geom.box_levels.astype(np.int64)) * geom.dim
    dfs_keys = (
        ((box_keys >> np.int64(5)) << shifts) * _LEVEL_MULTIPLIER + geom.box_levels
    )
    morton_order = np.argsort(dfs_keys, kind="stable").astype(np.int32)

    return MortonHashTable(
        dim=geom.dim,
        capacity=cap,
        max_probe_len=max_probe,
        ht_keys=ht_keys,
        ht_vals=ht_vals,
        box_keys=box_keys,
        morton_order=morton_order,
    )


def _check_balance_and_max_jump(
    geom: NativeTreeGeometry,
    morton_table: MortonHashTable,
) -> tuple[bool, int]:
    """Detect strict 2:1 balance and exact ``max_level_jump`` via Morton hash.

    A tree is strictly 2:1 balanced iff no box at level ``lt + 1`` touching a
    leaf ``t`` at level ``lt`` has children. When any such box has children,
    its touching descendants are walked to measure the exact maximum level
    jump between touching leaves.
    """
    dim = geom.dim
    assert geom.leaf_box_ids is not None
    min_ll, max_ll = geom._leaf_level_bounds
    if geom.leaf_box_ids.size == 0 or min_ll == max_ll:
        return True, 0

    coords = geom.box_coords
    levels = geom.box_levels
    is_leaf = geom.is_leaf_mask
    # Only leaves strictly coarser than max_ll can touch a finer level box.
    cand_leaves = geom.leaf_box_ids[levels[geom.leaf_box_ids] < max_ll]
    leaf_coords = coords[cand_leaves]
    leaf_levels = levels[cand_leaves]
    sl = leaf_levels + 1
    lim = (np.int64(1) << sl.astype(np.int64))[:, None]
    two_coords = leaf_coords << 1

    max_jump = 0
    violations: list[tuple[int, int]] = []
    for dlev, off in list1_case_specs_for_dim(dim):
        if dlev != 1:
            continue
        cand = two_coords + np.asarray(off, dtype=np.int64)[None, :]
        in_bounds = np.all((cand >= 0) & (cand < lim), axis=1)
        if not np.any(in_bounds):
            continue
        idxs = np.flatnonzero(in_bounds)
        found = morton_table.lookup_keys(
            _encode_morton_np(cand[idxs], sl[idxs], dim)
        )
        hits = found >= 0
        if not np.any(hits):
            continue
        hit_s = found[hits]
        hit_t = cand_leaves[idxs[hits]]
        if np.any(is_leaf[hit_s] == 1):
            max_jump = max(max_jump, 1)
        nonleaf = is_leaf[hit_s] == 0
        if np.any(nonleaf):
            violations.extend(
                zip(hit_t[nonleaf].tolist(), hit_s[nonleaf].tolist(), strict=True)
            )

    if not violations:
        return True, max_jump

    packed_ch, ch_counts = geom.ensure_hierarchy()
    stack = list(violations)
    while stack:
        tb, sb = stack.pop()
        lt, ls = int(levels[tb]), int(levels[sb])
        if is_leaf[sb] == 1:
            max_jump = max(max_jump, ls - lt)
            continue
        ct_box = coords[tb]
        sh = (ls + 1) - lt
        lo, hi = ct_box << sh, (ct_box + 1) << sh
        for k in range(int(ch_counts[sb])):
            child = int(packed_ch[sb, k])
            cc = coords[child]
            if int(np.max(np.maximum(cc - hi, lo - (cc + 1)))) < 1:
                stack.append((tb, child))

    return False, max_jump
