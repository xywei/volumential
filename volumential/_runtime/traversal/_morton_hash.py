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
    _morton_encode_schedules,
    _morton_hash_lookup_schedule,
    _morton_hash_slot_schedule,
)


@dataclass
class MortonHashTable:
    """Compact open-addressing linear-probing Morton hash table."""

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
            if (cached := self._dev_cache.get(ctx)) is not None:
                return cached
        except TypeError:
            pass
        l2_sh = np.ascontiguousarray(
            np.transpose(_list2_offset_table(self.dim) + 4, (0, 2, 1)), np.int32
        )
        bufs: dict[str, Any] = {
            k: to_device(queue, v)
            for k, v in (
                ("ht_keys", self.ht_keys), ("ht_vals", self.ht_vals),
                ("lut", _morton_dilation_lut(self.dim)), ("pow2", _pow2_table()),
                ("pow2_diff", _pow2_diff_table()),
                ("box_coords", np.ascontiguousarray(geom.box_coords, np.int32)),
                ("box_levels", geom.box_levels), ("leaf_ids", geom.leaf_box_ids),
                ("list2_offsets_shifted", l2_sh),
            )
        }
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
            cached = None
            with contextlib.suppress(TypeError):
                cached = self._dev_cache.get(queue.context)
            if cached is not None:
                ht_keys_dev, ht_vals_dev = cached["ht_keys"], cached["ht_vals"]
            else:
                ht_keys_dev = to_device(queue, self.ht_keys)
                ht_vals_dev = to_device(queue, self.ht_vals)
        h0_dev = to_device(queue, np.zeros(n_items_val, dtype=np.int64))
        select_1d_schedule(_morton_hash_slot_schedule, queue, transform).launch(
            queue, query_keys=query_keys_dev,
            out_h0=h0_dev, cap_val=int(self.capacity),
        )
        out_dev = to_device(queue, np.full(n_items_val, -1, dtype=np.int32))
        base = select_1d_schedule(_morton_hash_lookup_schedule, queue, transform)
        specialize_schedule(
            base, ("cap", self.capacity), ("leaf_only", bool(leaf_only))
        ).launch(
            queue, query_keys=query_keys_dev,
            query_h0=h0_dev.astype(np.int32, queue=queue),
            ht_keys=ht_keys_dev, ht_vals=ht_vals_dev,
            out_ids=out_dev, max_probe=self.max_probe_len,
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
        if (n := int(q.shape[0])) == 0:
            return np.empty(0, dtype=np.int32)
        if queue is not None:
            out_d = self._lookup_keys_dev(
                to_device(queue, q), n, queue,
                transform=transform, leaf_only=leaf_only,
            )
            return to_host(queue, out_d).astype(np.int32, copy=False)

        out = np.full(n, -1, dtype=np.int32)
        if not np.any(valid := q >= 0):
            return out
        all_v = bool(np.all(valid))
        vq = q if all_v else q[valid]
        res = out if all_v else np.full(vq.shape[0], -1, dtype=np.int32)

        cap = int(self.capacity)
        is_pow2, mask = cap > 0 and (cap & (cap - 1)) == 0, np.int64(cap - 1)
        ht_k, ht_v = self.ht_keys, self.ht_vals
        ak, ah0 = vq, _hash_key_np(vq, cap)
        active: np.ndarray | None = None
        for p in range(self.max_probe_len):
            next_s = (ah0 + p) & mask if is_pow2 else (ah0 + p) % cap
            slots = ah0 if p == 0 else next_s
            sk = ht_k[slots]
            hit = sk == ak
            if np.any(hit):
                fv = ht_v[slots[hit]]
                hidx = np.flatnonzero(hit) if active is None else active[hit]
                if leaf_only:
                    if np.any(lf := (fv & 1) == 1):
                        res[hidx[lf]] = fv[lf] >> 1
                else:
                    res[hidx] = fv >> 1
            if not np.any(keep := (~hit) & (sk != -1)):
                break
            active = np.flatnonzero(keep) if active is None else active[keep]
            ak, ah0 = ak[keep], ah0[keep]
        if not all_v:
            out[valid] = res
        return out


def build_morton_hash_table(
    geom: NativeTreeGeometry,
    *,
    queue: Any | None = None,
    transform: str = "auto",
    load_factor: float = 0.5,
) -> MortonHashTable:
    """Build a compact open-addressing Morton hash table for *geom*."""
    n_boxes, coords = geom.n_boxes, geom.box_coords
    if queue is not None:
        out_dev = to_device(queue, np.empty(n_boxes, dtype=np.int64))
        select_1d_schedule(
            _morton_encode_schedules[geom.dim], queue, transform
        ).launch(
            queue, coords=to_device(queue, np.ascontiguousarray(coords, np.int64)),
            levels=to_device(queue, geom.box_levels),
            lut=to_device(queue, _morton_dilation_lut(geom.dim)), out_keys=out_dev,
        )
        box_keys = to_host(queue, out_dev).astype(np.int64, copy=False)
    else:
        box_keys = _encode_morton_np(coords, geom.box_levels, geom.dim)

    min_cap = max(8, math.ceil(n_boxes / max(0.25, min(0.75, load_factor))))
    cap = 1 << (min_cap - 1).bit_length()
    if n_boxes >= (1 << 30):
        raise OverflowError(
            f"n_boxes={n_boxes} >= 2**30 exceeds int32 Morton hash capacity"
        )
    ht_k, ht_v = [-1] * cap, [-1] * cap
    h0 = _hash_key_np(box_keys, cap).tolist()
    keys_l, leaf_l = box_keys.tolist(), geom.is_leaf_mask.tolist()
    max_probe, mask = 1, cap - 1
    for b in range(n_boxes):
        slot, probe = h0[b], 1
        while ht_k[slot] != -1:
            slot, probe = (slot + 1) & mask, probe + 1
        ht_k[slot], ht_v[slot] = keys_l[b], (b << 1) | leaf_l[b]
        max_probe = max(max_probe, probe)

    shifts = ((geom.n_levels - 1) - geom.box_levels.astype(np.int64)) * geom.dim
    dfs = ((box_keys >> np.int64(5)) << shifts) * _LEVEL_MULTIPLIER + geom.box_levels
    return MortonHashTable(
        dim=geom.dim, capacity=cap, max_probe_len=max_probe,
        ht_keys=np.asarray(ht_k, dtype=np.int64),
        ht_vals=np.asarray(ht_v, dtype=np.int32), box_keys=box_keys,
        morton_order=np.argsort(dfs, kind="stable").astype(np.int32),
    )


def _check_balance_and_max_jump(
    geom: NativeTreeGeometry, morton_table: MortonHashTable
) -> tuple[bool, int]:
    """Detect strict 2:1 balance and exact ``max_level_jump`` via Morton hash."""
    dim = geom.dim
    assert geom.leaf_box_ids is not None
    min_ll, max_ll = geom._leaf_level_bounds
    if geom.leaf_box_ids.size == 0 or min_ll == max_ll:
        return True, 0

    coords, levels, is_leaf = geom.box_coords, geom.box_levels, geom.is_leaf_mask
    cand_leaves = geom.leaf_box_ids[levels[geom.leaf_box_ids] < max_ll]
    two_c, sl = coords[cand_leaves] << 1, levels[cand_leaves] + 1
    lim = (np.int64(1) << sl.astype(np.int64))[:, None]

    max_jump = 0
    violations: list[tuple[int, int]] = []
    for dlev, off in list1_case_specs_for_dim(dim):
        if dlev != 1:
            continue
        cand = two_c + np.asarray(off, dtype=np.int64)[None, :]
        if not np.any(in_b := np.all((cand >= 0) & (cand < lim), axis=1)):
            continue
        idxs = np.flatnonzero(in_b)
        mkeys = _encode_morton_np(cand[idxs], sl[idxs], dim)
        found = morton_table.lookup_keys(mkeys)
        if not np.any(hits := found >= 0):
            continue
        hit_s, hit_t = found[hits], cand_leaves[idxs[hits]]
        if np.any(is_leaf[hit_s] == 1):
            max_jump = max(max_jump, 1)
        if np.any(nl := is_leaf[hit_s] == 0):
            violations.extend(
                zip(hit_t[nl].tolist(), hit_s[nl].tolist(), strict=True)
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
        sh = (ls + 1) - lt
        lo, hi = coords[tb] << sh, (coords[tb] + 1) << sh
        for k in range(int(ch_counts[sb])):
            cc = coords[child := int(packed_ch[sb, k])]
            if int(np.max(np.maximum(cc - hi, lo - (cc + 1)))) < 1:
                stack.append((tb, child))
    return False, max_jump
