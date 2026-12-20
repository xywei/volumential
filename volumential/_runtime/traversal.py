# SPDX-License-Identifier: MIT
"""Decoupled, multi-mode native FMM tree traversal (Layer 0 runtime module).

Provides a zero-``boxtree`` native traversal stack supporting and blending
three CPU/GPU interaction-list strategies under one unified API:

1. ``"implicit_morton"``: Compact open-addressing Morton hash table with
   on-the-fly :math:`O(1)` List-1/List-2/List-3/List-4 queries and a
   per-case active-pair compactor (one stencil case at a time, avoiding
   whole-tree CSR storage).
2. ``"dual_tree"``: Zero-CSR top-down level-synchronous dual-tree traversal
   (Bonsai / jzfmm style) that handles arbitrary deeply unbalanced non-2:1
   adaptive trees (``max_level_jump >= 2``).
3. ``"explicit_csr"``: Dense case-grouped CSR built directly from the native
   Morton hash table (or dual-tree traversal when non-2:1) for small
   multi-RHS / iterative workloads without ``boxtree.FMMTraversalBuilder``.
4. ``"auto"``: Automatic mode selection and blending based on tree balance,
   box count, multi-RHS reuse hint, and VRAM budget, paired with out-of-core
   Morton subtree halo extraction.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from loopty import (
    Arr,
    Const,
    Fin,
    Int,
    Nat,
    Rows,
    Schedule,
    dims,
    kernel,
    reduce_max,
)

from volumential._runtime.device import to_device, to_host
from volumential._runtime.schedule import (
    parallel_1d,
    parallel_2d,
    select_1d_schedule,
    select_2d_schedule,
    specialize_schedule,
)


TraversalMode = Literal["implicit_morton", "dual_tree", "explicit_csr", "auto"]
ResolvedTraversalMode = Literal["implicit_morton", "dual_tree", "explicit_csr"]

# {{{ Constants & lookup tables for bit-free Morton encoding and stencil offsets

_MAX_LEVEL_2D = 28
_MAX_LEVEL_3D = 19
_LEVEL_MULTIPLIER = 32
_POW2_TABLE_LEN = 32
_POW2_DIFF_OFFSET = 32
_POW2_DIFF_LEN = 64


@lru_cache(maxsize=2)
def _morton_dilation_lut(dim: int) -> np.ndarray:
    """Return a 256-entry int64 bit-dilation lookup table for 2D or 3D Morton."""
    if dim not in (2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")
    lut = np.zeros(256, dtype=np.int64)
    for val in range(256):
        out = 0
        for bit in range(8):
            if (val >> bit) & 1:
                out |= 1 << (dim * bit)
        lut[val] = out
    return lut


@lru_cache(maxsize=1)
def _pow2_table() -> np.ndarray:
    """Return int64 powers of two ``2**k`` for ``k in 0..31``."""
    return (np.int64(1) << np.arange(_POW2_TABLE_LEN, dtype=np.int64)).astype(
        np.int64
    )


@lru_cache(maxsize=1)
def _pow2_diff_table() -> np.ndarray:
    """Return int64 symmetric ``2**abs(k - 32)`` table of length 64.

    Indexing ``pow2_diff[32 + (ls - lt)]`` is unconditionally in bounds for any
    ``ls, lt in Fin[30]`` without branch-dependent bounds reasoning.
    """
    ks = np.abs(np.arange(_POW2_DIFF_LEN, dtype=np.int64) - _POW2_DIFF_OFFSET)
    return (np.int64(1) << np.minimum(ks, 29)).astype(np.int64)


@lru_cache(maxsize=2)
def _div_mod_luts(dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(div_lut, mod_lut)`` of shape ``(max_ch + 1, max_ch**2)``."""
    max_ch = 1 << dim
    max_ch2 = max_ch * max_ch
    div_lut = np.zeros((max_ch + 1, max_ch2), dtype=np.int32)
    mod_lut = np.zeros((max_ch + 1, max_ch2), dtype=np.int32)
    for cs in range(1, max_ch + 1):
        ks = np.arange(max_ch2, dtype=np.int32)
        div_lut[cs] = np.minimum(ks // cs, max_ch - 1)
        mod_lut[cs] = ks % cs
    return div_lut, mod_lut


@lru_cache(maxsize=2)
def list1_case_specs_for_dim(dim: int) -> tuple[tuple[int, tuple[int, ...]], ...]:
    """Return ordered ``(dlev, offset)`` case specifications for 2:1 List 1.

    Order:
    1. Same-level colleagues (``dlev == 0``): ``3**dim`` offsets in
       ``{-1, 0, 1}**dim``.
    2. Coarser touching neighbors (``dlev == -1``): ``3**dim - 1`` non-zero
       parent-colleague offsets in ``{-1, 0, 1}**dim``.
    3. Finer touching neighbors (``dlev == +1``): ``4**dim - 2**dim`` fine
       child offsets in ``{-1, 0, 1, 2}**dim \\ {0, 1}**dim``.
    """
    if dim not in (2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")
    specs: list[tuple[int, tuple[int, ...]]] = []
    if dim == 2:
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                specs.append((0, (dx, dy)))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx != 0 or dy != 0:
                    specs.append((-1, (dx, dy)))
        for dx in (-1, 0, 1, 2):
            for dy in (-1, 0, 1, 2):
                if not (0 <= dx <= 1 and 0 <= dy <= 1):
                    specs.append((1, (dx, dy)))
    else:
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    specs.append((0, (dx, dy, dz)))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx != 0 or dy != 0 or dz != 0:
                        specs.append((-1, (dx, dy, dz)))
        for dx in (-1, 0, 1, 2):
            for dy in (-1, 0, 1, 2):
                for dz in (-1, 0, 1, 2):
                    if not (0 <= dx <= 1 and 0 <= dy <= 1 and 0 <= dz <= 1):
                        specs.append((1, (dx, dy, dz)))
    return tuple(specs)


@lru_cache(maxsize=2)
def _list2_offset_table(dim: int) -> np.ndarray:
    """Return int32 List-2 offset table of shape ``(2**dim, 6**dim - 3**dim, dim)``.

    For a box at integer coordinate ``c_t`` with child parity
    ``p = c_t % 2``, every same-level well-separated cousin (List 2 under
    ``well_sep_is_n_away == 1``) has coordinate
    ``c_s = c_t + table[par_idx, slot]``.
    """
    if dim not in (2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")
    n_par = 1 << dim
    n_slots = (6**dim) - (3**dim)
    table = np.zeros((n_par, n_slots, dim), dtype=np.int32)
    if dim == 2:
        for px in (0, 1):
            for py in (0, 1):
                pidx = px + 2 * py
                offs = []
                for dpx in (-1, 0, 1):
                    for dpy in (-1, 0, 1):
                        for qx in (0, 1):
                            for qy in (0, 1):
                                dx = 2 * dpx + qx - px
                                dy = 2 * dpy + qy - py
                                if max(abs(dx), abs(dy)) >= 2:
                                    offs.append((dx, dy))
                table[pidx] = np.asarray(offs, dtype=np.int32)
    else:
        for px in (0, 1):
            for py in (0, 1):
                for pz in (0, 1):
                    pidx = px + 2 * py + 4 * pz
                    offs = []
                    for dpx in (-1, 0, 1):
                        for dpy in (-1, 0, 1):
                            for dpz in (-1, 0, 1):
                                for qx in (0, 1):
                                    for qy in (0, 1):
                                        for qz in (0, 1):
                                            dx = 2 * dpx + qx - px
                                            dy = 2 * dpy + qy - py
                                            dz = 2 * dpz + qz - pz
                                            if max(abs(dx), abs(dy), abs(dz)) >= 2:
                                                offs.append((dx, dy, dz))
                    table[pidx] = np.asarray(offs, dtype=np.int32)
    return table


@lru_cache(maxsize=2)
def _list3_fine_offsets(dim: int) -> np.ndarray:
    """Return int64 fine-child offsets ``w in {-2..3}**d \\ {-1..2}**d``."""
    if dim == 2:
        offs = [
            (dx, dy)
            for dx in range(-2, 4)
            for dy in range(-2, 4)
            if not (-1 <= dx <= 2 and -1 <= dy <= 2)
        ]
    elif dim == 3:
        offs = [
            (dx, dy, dz)
            for dx in range(-2, 4)
            for dy in range(-2, 4)
            for dz in range(-2, 4)
            if not (-1 <= dx <= 2 and -1 <= dy <= 2 and -1 <= dz <= 2)
        ]
    else:
        raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")
    return np.asarray(offs, dtype=np.int64)


@lru_cache(maxsize=2)
def _list4_parent_offsets(dim: int) -> np.ndarray:
    """Return int64 non-zero parent-colleague offsets in ``{-1, 0, 1}**d``."""
    if dim == 2:
        offs = [
            (dx, dy)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            if dx != 0 or dy != 0
        ]
    elif dim == 3:
        offs = [
            (dx, dy, dz)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
            if dx != 0 or dy != 0 or dz != 0
        ]
    else:
        raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")
    return np.asarray(offs, dtype=np.int64)


def _hash_key_np(keys: np.ndarray, capacity: int) -> np.ndarray:
    """Compute overflow-free Knuth-folded hash slots matching the Loopty kernel."""
    k = np.asarray(keys, dtype=np.int64)
    c0 = k % 65536
    c1 = (k // 65536) % 65536
    c2 = (k // 4294967296) % 65536
    mixed = c0 * 40503 + c1 * 25013 + c2 * 15731
    return (mixed % np.int64(capacity)).astype(np.int64)


def _encode_morton_np(
    coords: np.ndarray,
    levels: np.ndarray,
    dim: int,
) -> np.ndarray:
    """Encode integer grid coordinates and levels into packed int64 Morton keys."""
    lut = _morton_dilation_lut(dim)
    lv = np.asarray(levels, dtype=np.int64)
    if dim == 2:
        x = np.asarray(coords[:, 0], dtype=np.int64)
        y = np.asarray(coords[:, 1], dtype=np.int64)
        code = (
            (lut[x % 256] + 2 * lut[y % 256])
            + 65536 * (lut[(x // 256) % 256] + 2 * lut[(y // 256) % 256])
            + 4294967296 * (lut[(x // 65536) % 256] + 2 * lut[(y // 65536) % 256])
            + 281474976710656
            * (lut[(x // 16777216) % 256] + 2 * lut[(y // 16777216) % 256])
        )
    elif dim == 3:
        x = np.asarray(coords[:, 0], dtype=np.int64)
        y = np.asarray(coords[:, 1], dtype=np.int64)
        z = np.asarray(coords[:, 2], dtype=np.int64)
        code = (
            (lut[x % 256] + 2 * lut[y % 256] + 4 * lut[z % 256])
            + 16777216
            * (
                lut[(x // 256) % 256]
                + 2 * lut[(y // 256) % 256]
                + 4 * lut[(z // 256) % 256]
            )
            + 281474976710656
            * (
                lut[(x // 65536) % 256]
                + 2 * lut[(y // 65536) % 256]
                + 4 * lut[(z // 65536) % 256]
            )
        )
    else:
        raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")
    return (code * _LEVEL_MULTIPLIER + lv).astype(np.int64)


# }}}


# {{{ Top-level Loopty @kernel definitions & checked OpenCL schedules

(
    n_items,
    n_boxes_d,
    n_leaves_d,
    n_hits_d,
    n_query_d,
    n_slots_d,
    n_pairs_d,
    dim_d,
    max_ch_d,
    max_ch_p1_d,
    max_ch2_d,
    row_lens_d,
) = dims(
    "n_items n_boxes_d n_leaves_d n_hits_d n_query_d n_slots_d n_pairs_d "
    "dim_d max_ch_d max_ch_p1_d max_ch2_d row_lens_d"
)


@kernel
def morton_encode_2d_kernel(
    ix: Arr[Fin[n_items], np.int64],
    iy: Arr[Fin[n_items], np.int64],
    levels: Arr[Fin[n_items], np.int32],
    lut2: Arr[Fin[256], np.int64],
    out_keys: Arr[Fin[n_items], np.int64],
):
    """Encode 2D integer grid coordinates and levels into packed Morton keys."""
    for i in ix.dom:
        x = ix[i]
        y = iy[i]
        code = (
            (lut2[x % 256] + 2 * lut2[y % 256])
            + 65536 * (lut2[(x // 256) % 256] + 2 * lut2[(y // 256) % 256])
            + 4294967296 * (lut2[(x // 65536) % 256] + 2 * lut2[(y // 65536) % 256])
            + 281474976710656
            * (lut2[(x // 16777216) % 256] + 2 * lut2[(y // 16777216) % 256])
        )
        out_keys[i] = code * 32 + levels[i]


@kernel
def morton_encode_3d_kernel(
    ix: Arr[Fin[n_items], np.int64],
    iy: Arr[Fin[n_items], np.int64],
    iz: Arr[Fin[n_items], np.int64],
    levels: Arr[Fin[n_items], np.int32],
    lut3: Arr[Fin[256], np.int64],
    out_keys: Arr[Fin[n_items], np.int64],
):
    """Encode 3D integer grid coordinates and levels into packed Morton keys."""
    for i in ix.dom:
        x = ix[i]
        y = iy[i]
        z = iz[i]
        code = (
            (lut3[x % 256] + 2 * lut3[y % 256] + 4 * lut3[z % 256])
            + 16777216
            * (
                lut3[(x // 256) % 256]
                + 2 * lut3[(y // 256) % 256]
                + 4 * lut3[(z // 256) % 256]
            )
            + 281474976710656
            * (
                lut3[(x // 65536) % 256]
                + 2 * lut3[(y // 65536) % 256]
                + 4 * lut3[(z // 65536) % 256]
            )
        )
        out_keys[i] = code * 32 + levels[i]


@kernel
def morton_hash_slot_kernel(
    query_keys: Arr[Fin[n_items], np.int64],
    out_h0: Arr[Fin[n_items], np.int64],
    cap_val: Int,
):
    """Compute overflow-free Knuth-folded starting hash slots for Morton keys."""
    for i in query_keys.dom:
        k = query_keys[i]
        if k >= 0 and cap_val > 0:
            c0 = k % 65536
            c1 = (k // 65536) % 65536
            c2 = (k // 4294967296) % 65536
            out_h0[i] = (c0 * 40503 + c1 * 25013 + c2 * 15731) % cap_val
        else:
            out_h0[i] = 0


@kernel
def morton_hash_lookup_kernel(
    query_keys: Arr[Fin[n_items], np.int64],
    query_h0: Arr[Fin[n_items], np.int32],
    ht_keys: Arr[Fin[cap], np.int64],  # noqa: F821
    ht_vals: Arr[Fin[cap], np.int32],  # noqa: F821
    out_ids: Arr[Fin[n_items], np.int32],
    max_probe: Nat,
    *,
    cap: Const[int] = 64,
    leaf_only: Const[bool] = False,
):
    """Look up packed Morton keys in an open-addressing linear-probing table.

    ``ht_vals`` stores ``box_id * 2 + is_leaf`` for occupied slots and ``-1``
    for empty slots. When ``leaf_only=True``, non-leaf hits return ``-1``
    without an indirect memory fetch.
    """
    for i in query_keys.dom:
        k = query_keys[i]
        h0 = query_h0[i] % cap
        if k >= 0 and max_probe > 0:
            if leaf_only:
                out_ids[i] = reduce_max(
                    (
                        ht_vals[(h0 + p) % cap] // 2
                        if ht_keys[(h0 + p) % cap] == k
                        and ht_vals[(h0 + p) % cap] % 2 == 1
                        else -1
                    )
                    for p in Fin[max_probe]
                )
            else:
                out_ids[i] = reduce_max(
                    (
                        ht_vals[(h0 + p) % cap] // 2
                        if ht_keys[(h0 + p) % cap] == k
                        else -1
                    )
                    for p in Fin[max_probe]
                )
        else:
            out_ids[i] = -1


@kernel
def morton_list1_case_keys_2d_kernel(
    leaf_ids: Arr[Fin[n_leaves_d], Fin[n_boxes_d]],
    box_cx: Arr[Fin[n_boxes_d], np.int32],
    box_cy: Arr[Fin[n_boxes_d], np.int32],
    box_levels: Arr[Fin[n_boxes_d], Fin[30]],
    pow2_diff: Arr[Fin[64], np.int64],
    lut2: Arr[Fin[256], np.int64],
    out_keys: Arr[Fin[n_leaves_d], np.int64],
    case_dlev: Int,
    dx: Int,
    dy: Int,
):
    """Generate candidate 2D List-1 neighbor Morton keys for one stencil case."""
    for i in leaf_ids.dom:
        t = leaf_ids[i]
        cx = box_cx[t]
        cy = box_cy[t]
        lt = box_levels[t]
        sl = lt + case_dlev
        if case_dlev == 0:
            sx = cx + dx
            sy = cy + dy
            lim = pow2_diff[32 + lt]
            if 0 <= sx < lim and 0 <= sy < lim:
                code = (
                    (lut2[sx % 256] + 2 * lut2[sy % 256])
                    + 65536 * (lut2[(sx // 256) % 256] + 2 * lut2[(sy // 256) % 256])
                    + 4294967296
                    * (lut2[(sx // 65536) % 256] + 2 * lut2[(sy // 65536) % 256])
                    + 281474976710656
                    * (
                        lut2[(sx // 16777216) % 256]
                        + 2 * lut2[(sy // 16777216) % 256]
                    )
                )
                out_keys[i] = code * 32 + sl
            else:
                out_keys[i] = -1
        elif case_dlev == -1:
            px = cx % 2
            py = cy % 2
            if lt >= 1 and dx * (2 * px - 1) >= 0 and dy * (2 * py - 1) >= 0:
                sx = (cx // 2) + dx
                sy = (cy // 2) + dy
                lim = pow2_diff[31 + lt]
                if 0 <= sx < lim and 0 <= sy < lim:
                    code = (
                        (lut2[sx % 256] + 2 * lut2[sy % 256])
                        + 65536
                        * (lut2[(sx // 256) % 256] + 2 * lut2[(sy // 256) % 256])
                        + 4294967296
                        * (lut2[(sx // 65536) % 256] + 2 * lut2[(sy // 65536) % 256])
                        + 281474976710656
                        * (
                            lut2[(sx // 16777216) % 256]
                            + 2 * lut2[(sy // 16777216) % 256]
                        )
                    )
                    out_keys[i] = code * 32 + sl
                else:
                    out_keys[i] = -1
            else:
                out_keys[i] = -1
        else:
            sx = (cx + dx) + cx
            sy = (cy + dy) + cy
            lim = pow2_diff[33 + lt]
            if 0 <= sx < lim and 0 <= sy < lim:
                code = (
                    (lut2[sx % 256] + 2 * lut2[sy % 256])
                    + 65536 * (lut2[(sx // 256) % 256] + 2 * lut2[(sy // 256) % 256])
                    + 4294967296
                    * (lut2[(sx // 65536) % 256] + 2 * lut2[(sy // 65536) % 256])
                    + 281474976710656
                    * (
                        lut2[(sx // 16777216) % 256]
                        + 2 * lut2[(sy // 16777216) % 256]
                    )
                )
                out_keys[i] = code * 32 + sl
            else:
                out_keys[i] = -1


@kernel
def morton_list1_case_keys_3d_kernel(
    leaf_ids: Arr[Fin[n_leaves_d], Fin[n_boxes_d]],
    box_cx: Arr[Fin[n_boxes_d], np.int32],
    box_cy: Arr[Fin[n_boxes_d], np.int32],
    box_cz: Arr[Fin[n_boxes_d], np.int32],
    box_levels: Arr[Fin[n_boxes_d], Fin[30]],
    pow2_diff: Arr[Fin[64], np.int64],
    lut3: Arr[Fin[256], np.int64],
    out_keys: Arr[Fin[n_leaves_d], np.int64],
    case_dlev: Int,
    dx: Int,
    dy: Int,
    dz: Int,
):
    """Generate candidate 3D List-1 neighbor Morton keys for one stencil case."""
    for i in leaf_ids.dom:
        t = leaf_ids[i]
        cx = box_cx[t]
        cy = box_cy[t]
        cz = box_cz[t]
        lt = box_levels[t]
        sl = lt + case_dlev
        if case_dlev == 0:
            sx = cx + dx
            sy = cy + dy
            sz = cz + dz
            lim = pow2_diff[32 + lt]
            if 0 <= sx < lim and 0 <= sy < lim and 0 <= sz < lim:
                code = (
                    (lut3[sx % 256] + 2 * lut3[sy % 256] + 4 * lut3[sz % 256])
                    + 16777216
                    * (
                        lut3[(sx // 256) % 256]
                        + 2 * lut3[(sy // 256) % 256]
                        + 4 * lut3[(sz // 256) % 256]
                    )
                    + 281474976710656
                    * (
                        lut3[(sx // 65536) % 256]
                        + 2 * lut3[(sy // 65536) % 256]
                        + 4 * lut3[(sz // 65536) % 256]
                    )
                )
                out_keys[i] = code * 32 + sl
            else:
                out_keys[i] = -1
        elif case_dlev == -1:
            px = cx % 2
            py = cy % 2
            pz = cz % 2
            if (
                lt >= 1
                and dx * (2 * px - 1) >= 0
                and dy * (2 * py - 1) >= 0
                and dz * (2 * pz - 1) >= 0
            ):
                sx = (cx // 2) + dx
                sy = (cy // 2) + dy
                sz = (cz // 2) + dz
                lim = pow2_diff[31 + lt]
                if 0 <= sx < lim and 0 <= sy < lim and 0 <= sz < lim:
                    code = (
                        (lut3[sx % 256] + 2 * lut3[sy % 256] + 4 * lut3[sz % 256])
                        + 16777216
                        * (
                            lut3[(sx // 256) % 256]
                            + 2 * lut3[(sy // 256) % 256]
                            + 4 * lut3[(sz // 256) % 256]
                        )
                        + 281474976710656
                        * (
                            lut3[(sx // 65536) % 256]
                            + 2 * lut3[(sy // 65536) % 256]
                            + 4 * lut3[(sz // 65536) % 256]
                        )
                    )
                    out_keys[i] = code * 32 + sl
                else:
                    out_keys[i] = -1
            else:
                out_keys[i] = -1
        else:
            sx = (cx + dx) + cx
            sy = (cy + dy) + cy
            sz = (cz + dz) + cz
            lim = pow2_diff[33 + lt]
            if 0 <= sx < lim and 0 <= sy < lim and 0 <= sz < lim:
                code = (
                    (lut3[sx % 256] + 2 * lut3[sy % 256] + 4 * lut3[sz % 256])
                    + 16777216
                    * (
                        lut3[(sx // 256) % 256]
                        + 2 * lut3[(sy // 256) % 256]
                        + 4 * lut3[(sz // 256) % 256]
                    )
                    + 281474976710656
                    * (
                        lut3[(sx // 65536) % 256]
                        + 2 * lut3[(sy // 65536) % 256]
                        + 4 * lut3[(sz // 65536) % 256]
                    )
                )
                out_keys[i] = code * 32 + sl
            else:
                out_keys[i] = -1


@kernel
def morton_list2_keys_2d_kernel(
    query_boxes: Arr[Fin[n_query_d], Fin[n_boxes_d]],
    box_cx: Arr[Fin[n_boxes_d], np.int32],
    box_cy: Arr[Fin[n_boxes_d], np.int32],
    box_levels: Arr[Fin[n_boxes_d], Fin[30]],
    list2_offsets_shifted: Arr[Fin[4], Fin[2], Fin[n_slots_d], Fin[9]],
    pow2_table: Arr[Fin[32], np.int64],
    lut2: Arr[Fin[256], np.int64],
    out_keys: Arr[Fin[n_query_d], Fin[n_slots_d], np.int64],
):
    """Generate candidate 2D same-level List-2 cousin Morton keys."""
    for qi in query_boxes.dom:
        b = query_boxes[qi]
        cx = box_cx[b]
        cy = box_cy[b]
        lev = box_levels[b]
        lim = pow2_table[lev]
        par = (cx % 2) + 2 * (cy % 2)
        for slot in out_keys.dom[qi]:
            if lev >= 1:
                sx = cx + (list2_offsets_shifted[par, 0, slot] - 4)
                sy = cy + (list2_offsets_shifted[par, 1, slot] - 4)
                if 0 <= sx < lim and 0 <= sy < lim:
                    code = (
                        (lut2[sx % 256] + 2 * lut2[sy % 256])
                        + 65536
                        * (lut2[(sx // 256) % 256] + 2 * lut2[(sy // 256) % 256])
                        + 4294967296
                        * (lut2[(sx // 65536) % 256] + 2 * lut2[(sy // 65536) % 256])
                        + 281474976710656
                        * (
                            lut2[(sx // 16777216) % 256]
                            + 2 * lut2[(sy // 16777216) % 256]
                        )
                    )
                    out_keys[qi, slot] = code * 32 + lev
                else:
                    out_keys[qi, slot] = -1
            else:
                out_keys[qi, slot] = -1


@kernel
def morton_list2_keys_3d_kernel(
    query_boxes: Arr[Fin[n_query_d], Fin[n_boxes_d]],
    box_cx: Arr[Fin[n_boxes_d], np.int32],
    box_cy: Arr[Fin[n_boxes_d], np.int32],
    box_cz: Arr[Fin[n_boxes_d], np.int32],
    box_levels: Arr[Fin[n_boxes_d], Fin[30]],
    list2_offsets_shifted: Arr[Fin[8], Fin[3], Fin[n_slots_d], Fin[9]],
    pow2_table: Arr[Fin[32], np.int64],
    lut3: Arr[Fin[256], np.int64],
    out_keys: Arr[Fin[n_query_d], Fin[n_slots_d], np.int64],
):
    """Generate candidate 3D same-level List-2 cousin Morton keys."""
    for qi in query_boxes.dom:
        b = query_boxes[qi]
        cx = box_cx[b]
        cy = box_cy[b]
        cz = box_cz[b]
        lev = box_levels[b]
        lim = pow2_table[lev]
        par = (cx % 2) + 2 * (cy % 2) + 4 * (cz % 2)
        for slot in out_keys.dom[qi]:
            if lev >= 1:
                sx = cx + (list2_offsets_shifted[par, 0, slot] - 4)
                sy = cy + (list2_offsets_shifted[par, 1, slot] - 4)
                sz = cz + (list2_offsets_shifted[par, 2, slot] - 4)
                if 0 <= sx < lim and 0 <= sy < lim and 0 <= sz < lim:
                    code = (
                        (lut3[sx % 256] + 2 * lut3[sy % 256] + 4 * lut3[sz % 256])
                        + 16777216
                        * (
                            lut3[(sx // 256) % 256]
                            + 2 * lut3[(sy // 256) % 256]
                            + 4 * lut3[(sz // 256) % 256]
                        )
                        + 281474976710656
                        * (
                            lut3[(sx // 65536) % 256]
                            + 2 * lut3[(sy // 65536) % 256]
                            + 4 * lut3[(sz // 65536) % 256]
                        )
                    )
                    out_keys[qi, slot] = code * 32 + lev
                else:
                    out_keys[qi, slot] = -1
            else:
                out_keys[qi, slot] = -1


@kernel
def compact_case_pairs_kernel(
    leaf_ids: Arr[Fin[n_leaves_d], np.int32],
    hit_sbox: Arr[Fin[n_leaves_d], np.int32],
    active_pos: Arr[Fin[n_hits_d], Fin[n_leaves_d]],
    out_tbox: Arr[Fin[n_hits_d], np.int32],
    out_sbox: Arr[Fin[n_hits_d], np.int32],
):
    """Gather dense contiguous ``(tbox, sbox)`` pairs for one active List-1 case."""
    for k in active_pos.dom:
        idx = active_pos[k]
        out_tbox[k] = leaf_ids[idx]
        out_sbox[k] = hit_sbox[idx]


@kernel
def dtt_gap_kernel(
    pair_t: Arr[Fin[n_pairs_d], Fin[n_boxes_d]],
    pair_s: Arr[Fin[n_pairs_d], Fin[n_boxes_d]],
    box_coords: Arr[Fin[n_boxes_d], Fin[dim_d], Fin[268435456]],
    box_levels: Arr[Fin[n_boxes_d], Fin[30]],
    pow2_diff: Arr[Fin[64], Fin[536870913]],
    out_gap: Arr[Fin[n_pairs_d], np.int64],
):
    """Compute exact fine-grid Chebyshev gap for 2D or 3D dual-tree pairs."""
    for i in pair_t.dom:
        t = pair_t[i]
        s = pair_s[i]
        lt = box_levels[t]
        ls = box_levels[s]
        if dim_d > 0:
            if lt == ls:
                out_gap[i] = (
                    reduce_max(
                        (
                            box_coords[t, a] - box_coords[s, a]
                            if box_coords[t, a] >= box_coords[s, a]
                            else box_coords[s, a] - box_coords[t, a]
                        )
                        for a in Fin[dim_d]
                    )
                    - 1
                )
            elif lt < ls:
                sc = pow2_diff[32 + ls - lt]
                out_gap[i] = reduce_max(
                    (
                        box_coords[s, a] - (box_coords[t, a] + 1) * sc
                        if box_coords[s, a] - (box_coords[t, a] + 1) * sc
                        >= box_coords[t, a] * sc - (box_coords[s, a] + 1)
                        else box_coords[t, a] * sc - (box_coords[s, a] + 1)
                    )
                    for a in Fin[dim_d]
                )
            else:
                sc = pow2_diff[32 + lt - ls]
                out_gap[i] = reduce_max(
                    (
                        box_coords[t, a] - (box_coords[s, a] + 1) * sc
                        if box_coords[t, a] - (box_coords[s, a] + 1) * sc
                        >= box_coords[s, a] * sc - (box_coords[t, a] + 1)
                        else box_coords[s, a] * sc - (box_coords[t, a] + 1)
                    )
                    for a in Fin[dim_d]
                )


@kernel
def dtt_action_kernel(
    pair_t: Arr[Fin[n_pairs_d], Fin[n_boxes_d]],
    pair_s: Arr[Fin[n_pairs_d], Fin[n_boxes_d]],
    box_levels: Arr[Fin[n_boxes_d], Fin[30]],
    child_counts: Arr[Fin[n_boxes_d], Fin[9]],
    pair_gap: Arr[Fin[n_pairs_d], np.int64],
    out_action: Arr[Fin[n_pairs_d], np.int32],
    out_child_pairs: Arr[Fin[n_pairs_d], np.int64],
    n_away: Int,
):
    """Classify dual-tree frontier pairs into List 1-4 or child descent.

    Action codes:
    - ``1``: List 1 (adjacent leaf-leaf direct)
    - ``2``: List 2 (same-level well-separated M2L)
    - ``3``: List 3 (leaf target, finer well-separated source)
    - ``4``: List 4 (finer target, coarser well-separated leaf source)
    - ``5``: descend target only
    - ``6``: descend source only
    - ``7``: descend both target and source
    """
    for i in pair_t.dom:
        t = pair_t[i]
        s = pair_s[i]
        lt = box_levels[t]
        ls = box_levels[s]
        ct = child_counts[t]
        cs = child_counts[s]
        g = pair_gap[i]
        if lt == ls:
            if g >= n_away:
                out_action[i] = 2
                out_child_pairs[i] = 0
            elif ct == 0 and cs == 0:
                out_action[i] = 1
                out_child_pairs[i] = 0
            elif ct > 0 and cs > 0:
                out_action[i] = 7
                out_child_pairs[i] = ct * cs
            elif ct > 0:
                out_action[i] = 5
                out_child_pairs[i] = ct
            else:
                out_action[i] = 6
                out_child_pairs[i] = cs
        elif lt < ls:
            if g >= n_away:
                out_action[i] = 3
                out_child_pairs[i] = 0
            elif cs == 0:
                out_action[i] = 1
                out_child_pairs[i] = 0
            else:
                out_action[i] = 6
                out_child_pairs[i] = cs
        elif g >= n_away:
            out_action[i] = 4
            out_child_pairs[i] = 0
        elif ct == 0:
            out_action[i] = 1
            out_child_pairs[i] = 0
        else:
            out_action[i] = 5
            out_child_pairs[i] = ct


@kernel
def dtt_expand_pairs_kernel(
    desc_t: Arr[Fin[n_pairs_d], Fin[n_boxes_d]],
    desc_s: Arr[Fin[n_pairs_d], Fin[n_boxes_d]],
    desc_action: Arr[Fin[n_pairs_d], np.int32],
    packed_children: Arr[Fin[n_boxes_d], Fin[max_ch_d], np.int64],
    child_counts: Arr[Fin[n_boxes_d], Fin[max_ch_p1_d]],
    div_lut: Arr[Fin[max_ch_p1_d], Fin[max_ch2_d], Fin[max_ch_d]],
    mod_lut: Arr[Fin[max_ch_p1_d], Fin[max_ch2_d], Fin[max_ch_d]],
    row_lens_d: Arr[Fin[n_pairs_d], Nat],
    out_t: Arr[Fin[n_pairs_d], Fin[row_lens_d], np.int64],
    out_s: Arr[Fin[n_pairs_d], Fin[row_lens_d], np.int64],
):
    """Expand descending dual-tree frontier pairs into ragged child pair buffers."""
    for i in desc_t.dom:
        t = desc_t[i]
        s = desc_s[i]
        act = desc_action[i]
        cs = child_counts[s]
        for k in out_t.dom[i]:
            if k < max_ch2_d:
                if act == 5:
                    if k < max_ch_d:
                        out_t[i, k] = packed_children[t, k]
                        out_s[i, k] = s
                elif act == 6:
                    if k < max_ch_d:
                        out_t[i, k] = t
                        out_s[i, k] = packed_children[s, k]
                else:
                    out_t[i, k] = packed_children[t, div_lut[cs, k]]
                    out_s[i, k] = packed_children[s, mod_lut[cs, k]]


@lru_cache(maxsize=32)
def _morton_encode_2d_schedule(
    transform_kind: str = "auto", wg_size: int = 1
) -> Schedule:
    """Build checked OpenCL schedule for ``morton_encode_2d_kernel``."""
    return parallel_1d(
        morton_encode_2d_kernel,
        morton_encode_2d_kernel.i,
        transform_kind,
        wg_size,
    )


@lru_cache(maxsize=32)
def _morton_encode_3d_schedule(
    transform_kind: str = "auto", wg_size: int = 1
) -> Schedule:
    """Build checked OpenCL schedule for ``morton_encode_3d_kernel``."""
    return parallel_1d(
        morton_encode_3d_kernel,
        morton_encode_3d_kernel.i,
        transform_kind,
        wg_size,
    )


@lru_cache(maxsize=32)
def _morton_hash_slot_schedule(
    transform_kind: str = "auto", wg_size: int = 1
) -> Schedule:
    """Build checked OpenCL schedule for ``morton_hash_slot_kernel``."""
    return parallel_1d(
        morton_hash_slot_kernel,
        morton_hash_slot_kernel.i,
        transform_kind,
        wg_size,
    )


@lru_cache(maxsize=32)
def _morton_hash_lookup_schedule(
    transform_kind: str = "auto", wg_size: int = 1
) -> Schedule:
    """Build checked OpenCL schedule for ``morton_hash_lookup_kernel``."""
    return parallel_1d(
        morton_hash_lookup_kernel,
        morton_hash_lookup_kernel.i,
        transform_kind,
        wg_size,
    )


@lru_cache(maxsize=32)
def _morton_list1_case_keys_2d_schedule(
    transform_kind: str = "auto", wg_size: int = 1
) -> Schedule:
    """Build checked OpenCL schedule for ``morton_list1_case_keys_2d_kernel``."""
    return parallel_1d(
        morton_list1_case_keys_2d_kernel,
        morton_list1_case_keys_2d_kernel.i,
        transform_kind,
        wg_size,
    )


@lru_cache(maxsize=32)
def _morton_list1_case_keys_3d_schedule(
    transform_kind: str = "auto", wg_size: int = 1
) -> Schedule:
    """Build checked OpenCL schedule for ``morton_list1_case_keys_3d_kernel``."""
    return parallel_1d(
        morton_list1_case_keys_3d_kernel,
        morton_list1_case_keys_3d_kernel.i,
        transform_kind,
        wg_size,
    )


@lru_cache(maxsize=32)
def _morton_list2_keys_2d_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
) -> Schedule:
    """Build checked OpenCL 2D schedule for ``morton_list2_keys_2d_kernel``."""
    return parallel_2d(
        morton_list2_keys_2d_kernel,
        morton_list2_keys_2d_kernel.qi,
        morton_list2_keys_2d_kernel.slot,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=32)
def _morton_list2_keys_3d_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
) -> Schedule:
    """Build checked OpenCL 2D schedule for ``morton_list2_keys_3d_kernel``."""
    return parallel_2d(
        morton_list2_keys_3d_kernel,
        morton_list2_keys_3d_kernel.qi,
        morton_list2_keys_3d_kernel.slot,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=32)
def _compact_case_pairs_schedule(
    transform_kind: str = "auto", wg_size: int = 1
) -> Schedule:
    """Build checked OpenCL schedule for ``compact_case_pairs_kernel``."""
    return parallel_1d(
        compact_case_pairs_kernel,
        compact_case_pairs_kernel.k,
        transform_kind,
        wg_size,
    )


@lru_cache(maxsize=32)
def _dtt_gap_schedule(
    transform_kind: str = "auto", wg_size: int = 1
) -> Schedule:
    """Build checked OpenCL schedule for ``dtt_gap_kernel``."""
    return parallel_1d(
        dtt_gap_kernel,
        dtt_gap_kernel.i,
        transform_kind,
        wg_size,
    )


@lru_cache(maxsize=32)
def _dtt_action_schedule(
    transform_kind: str = "auto", wg_size: int = 1
) -> Schedule:
    """Build checked OpenCL schedule for ``dtt_action_kernel``."""
    return parallel_1d(
        dtt_action_kernel,
        dtt_action_kernel.i,
        transform_kind,
        wg_size,
    )


@lru_cache(maxsize=32)
def _dtt_expand_pairs_schedule(
    transform_kind: str = "auto", wg_size: int = 1
) -> Schedule:
    """Build checked OpenCL schedule for ``dtt_expand_pairs_kernel``."""
    return parallel_1d(
        dtt_expand_pairs_kernel,
        dtt_expand_pairs_kernel.i,
        transform_kind,
        wg_size,
    )


# }}}


# {{{ Core data structures & pure-NumPy tree builders


@dataclass
class NativeTreeGeometry:
    """Zero-``boxtree`` geometric representation of an FMM quadtree or octree.

    Only raw arrays ``(dim, box_centers, box_levels, level_start_box_nrs,
    root_origin, root_extent)`` are required. Optional ``child_box_ids``,
    ``parent_box_ids``, and ``leaf_box_ids`` are reconstructed automatically
    from integer grid coordinates when omitted.
    """

    dim: int
    box_centers: np.ndarray
    box_levels: np.ndarray
    level_start_box_nrs: np.ndarray
    root_origin: np.ndarray
    root_extent: float
    leaf_box_ids: np.ndarray | None = None
    child_box_ids: np.ndarray | None = None
    parent_box_ids: np.ndarray | None = None
    _box_coords: np.ndarray = field(init=False, repr=False)
    _is_leaf_mask: np.ndarray = field(init=False, repr=False)
    _packed_children: np.ndarray | None = field(
        default=None, init=False, repr=False
    )
    _child_counts: np.ndarray | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate shapes, canonicalize dtypes, and derive integer coordinates."""
        self.dim = int(self.dim)
        if self.dim not in (2, 3):
            raise ValueError(f"unsupported dim={self.dim!r}; expected 2 or 3")

        centers = np.asarray(self.box_centers, dtype=np.float64)
        if centers.ndim != 2:
            raise ValueError(
                f"box_centers must be 2D, got shape {centers.shape!r}"
            )
        if centers.shape[0] != self.dim and centers.shape[1] == self.dim:
            centers = centers.T
        if centers.shape[0] != self.dim:
            raise ValueError(
                f"box_centers shape {centers.shape!r} incompatible with "
                f"dim={self.dim}"
            )
        self.box_centers = np.ascontiguousarray(centers, dtype=np.float64)
        n_boxes = int(self.box_centers.shape[1])
        if n_boxes < 1:
            raise ValueError("tree must contain at least one box (root)")

        self.box_levels = np.ascontiguousarray(
            np.asarray(self.box_levels, dtype=np.int32)[:n_boxes]
        )
        max_allowed = _MAX_LEVEL_2D if self.dim == 2 else _MAX_LEVEL_3D
        max_lev = int(np.max(self.box_levels))
        if max_lev > max_allowed:
            raise ValueError(
                f"max box level {max_lev} exceeds {self.dim}D int64 Morton "
                f"limit {max_allowed}"
            )

        self.level_start_box_nrs = np.ascontiguousarray(
            np.asarray(self.level_start_box_nrs, dtype=np.int32)
        )
        self.root_origin = np.ascontiguousarray(
            np.asarray(self.root_origin, dtype=np.float64).reshape(self.dim)
        )
        self.root_extent = float(self.root_extent)
        if self.root_extent <= 0.0:
            raise ValueError(f"root_extent must be > 0, got {self.root_extent!r}")

        # Derive exact integer grid coordinates (n_boxes, dim).
        scales = (np.int64(1) << self.box_levels.astype(np.int64)).astype(
            np.float64
        )
        rel = (
            (self.box_centers - self.root_origin[:, None]) / self.root_extent
        ) * scales[None, :]
        coords = np.floor(rel).astype(np.int64).T
        max_coord = (np.int64(1) << self.box_levels.astype(np.int64))[:, None] - 1
        self._box_coords = np.ascontiguousarray(
            np.clip(coords, 0, max_coord), dtype=np.int64
        )

        n_ch = 1 << self.dim
        if self.child_box_ids is not None:
            ch = np.asarray(self.child_box_ids, dtype=np.int32)
            if ch.shape[0] != n_ch and ch.shape[1] == n_ch:
                ch = ch.T
            self.child_box_ids = np.ascontiguousarray(ch[:, :n_boxes])
        if self.parent_box_ids is not None:
            self.parent_box_ids = np.ascontiguousarray(
                np.asarray(self.parent_box_ids, dtype=np.int32)[:n_boxes]
            )

        if self.leaf_box_ids is not None:
            leaves = np.ascontiguousarray(
                np.asarray(self.leaf_box_ids, dtype=np.int32)
            )
            mask = np.zeros(n_boxes, dtype=np.int32)
            mask[leaves] = 1
            self.leaf_box_ids = leaves
            self._is_leaf_mask = mask
        elif self.child_box_ids is not None:
            has_children = np.any(self.child_box_ids != 0, axis=0)
            self._is_leaf_mask = (~has_children).astype(np.int32)
            self.leaf_box_ids = np.flatnonzero(self._is_leaf_mask).astype(np.int32)
        else:
            self.ensure_hierarchy()
            assert self.child_box_ids is not None
            has_children = np.any(self.child_box_ids != 0, axis=0)
            self._is_leaf_mask = (~has_children).astype(np.int32)
            self.leaf_box_ids = np.flatnonzero(self._is_leaf_mask).astype(np.int32)

    @property
    def n_boxes(self) -> int:
        """Return total number of boxes in the tree."""
        return int(self.box_centers.shape[1])

    @property
    def n_levels(self) -> int:
        """Return number of levels (``max_level + 1``)."""
        return int(np.max(self.box_levels)) + 1

    @property
    def n_leaves(self) -> int:
        """Return number of leaf boxes in the tree."""
        assert self.leaf_box_ids is not None
        return int(self.leaf_box_ids.shape[0])

    @property
    def box_coords(self) -> np.ndarray:
        """Return int64 integer grid coordinates of shape ``(n_boxes, dim)``."""
        return self._box_coords

    @property
    def is_leaf_mask(self) -> np.ndarray:
        """Return int32 mask of shape ``(n_boxes,)`` (``1`` for leaf)."""
        return self._is_leaf_mask

    def ensure_hierarchy(self) -> tuple[np.ndarray, np.ndarray]:
        """Ensure ``child_box_ids`` and ``parent_box_ids`` exist, rebuilding if None.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(packed_children, child_counts)`` where ``packed_children`` has
            shape ``(n_boxes, 2**dim)`` with valid children packed in
            ``[0 : child_counts[b])``.
        """
        if self._packed_children is not None and self._child_counts is not None:
            return self._packed_children, self._child_counts

        n_boxes = self.n_boxes
        n_ch = 1 << self.dim
        if self.child_box_ids is None or self.parent_box_ids is None:
            keys = _encode_morton_np(self._box_coords, self.box_levels, self.dim)
            key_to_id = {int(k): idx for idx, k in enumerate(keys.tolist())}
            parents = np.zeros(n_boxes, dtype=np.int32)
            children = np.zeros((n_ch, n_boxes), dtype=np.int32)
            for b in range(n_boxes):
                lev = int(self.box_levels[b])
                if lev == 0:
                    parents[b] = 0
                    continue
                coord = self._box_coords[b]
                p_coord = (coord // 2).reshape(1, self.dim)
                p_key = int(
                    _encode_morton_np(
                        p_coord, np.array([lev - 1], dtype=np.int32), self.dim
                    )[0]
                )
                p_id = key_to_id[p_key]
                parents[b] = p_id
                child_slot = 0
                for axis in range(self.dim):
                    child_slot |= int(coord[axis] & 1) << axis
                children[child_slot, p_id] = b
            if self.child_box_ids is None:
                self.child_box_ids = children
            if self.parent_box_ids is None:
                self.parent_box_ids = parents

        assert self.child_box_ids is not None
        packed = np.zeros((n_boxes, n_ch), dtype=np.int32)
        counts = np.zeros(n_boxes, dtype=np.int32)
        ch_t = self.child_box_ids.T
        for slot in range(n_ch):
            cid = ch_t[:, slot]
            valid = cid != 0
            if np.any(valid):
                rows = np.flatnonzero(valid)
                packed[rows, counts[rows]] = cid[rows]
                counts[rows] += 1
        self._packed_children = packed
        self._child_counts = counts
        return packed, counts

    @classmethod
    def from_boxtree(
        cls,
        tree: Any,
        *,
        queue: Any | None = None,
    ) -> NativeTreeGeometry:
        """Construct ``NativeTreeGeometry`` lazily from a ``boxtree.Tree`` object.

        Uses duck-typing without importing ``boxtree`` so Layer-0 stays
        completely decoupled. Accepts both host trees and PyOpenCL device trees.
        """
        n_boxes = int(tree.nboxes)
        dim = int(tree.dimensions)

        def _get(arr: Any) -> np.ndarray:
            if queue is not None:
                return to_host(queue, arr)
            if hasattr(arr, "get"):
                return np.asarray(arr.get())
            return np.asarray(arr)

        centers = _get(tree.box_centers)[:, :n_boxes]
        levels = _get(tree.box_levels)[:n_boxes]
        level_starts = _get(tree.level_start_box_nrs)
        child_ids = _get(tree.box_child_ids)[:, :n_boxes]
        parent_ids = _get(tree.box_parent_ids)[:n_boxes]
        bbox = tree.bounding_box
        root_origin = np.asarray(bbox[0], dtype=np.float64).reshape(dim)
        root_extent = float(tree.root_extent)

        return cls(
            dim=dim,
            box_centers=centers,
            box_levels=levels,
            level_start_box_nrs=level_starts,
            root_origin=root_origin,
            root_extent=root_extent,
            child_box_ids=child_ids,
            parent_box_ids=parent_ids,
        )


def build_uniform_tree_geometry(
    dim: int,
    n_levels: int,
    *,
    origin: np.ndarray | tuple[float, ...] | None = None,
    extent: float = 1.0,
) -> NativeTreeGeometry:
    """Build a full uniform quadtree (2D) or octree (3D) purely in NumPy.

    Boxes are ordered level-by-level, and in Morton order within each level.
    """
    if dim not in (2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")
    if n_levels < 1:
        raise ValueError(f"n_levels must be >= 1, got {n_levels!r}")
    orig = (
        np.zeros(dim, dtype=np.float64)
        if origin is None
        else np.asarray(origin, dtype=np.float64).reshape(dim)
    )
    ext = float(extent)
    n_ch = 1 << dim

    centers_list: list[np.ndarray] = []
    levels_list: list[np.ndarray] = []
    level_starts = [0]

    for lev in range(n_levels):
        side = 1 << lev
        if dim == 2:
            gx, gy = np.meshgrid(
                np.arange(side, dtype=np.int64),
                np.arange(side, dtype=np.int64),
                indexing="ij",
            )
            coords = np.stack([gx.ravel(), gy.ravel()], axis=1)
        else:
            gx, gy, gz = np.meshgrid(
                np.arange(side, dtype=np.int64),
                np.arange(side, dtype=np.int64),
                np.arange(side, dtype=np.int64),
                indexing="ij",
            )
            coords = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        lv_arr = np.full(coords.shape[0], lev, dtype=np.int32)
        mkeys = _encode_morton_np(coords, lv_arr, dim)
        order = np.argsort(mkeys, kind="stable")
        coords = coords[order]
        h = ext / float(side)
        centers = orig[:, None] + (coords.T.astype(np.float64) + 0.5) * h
        centers_list.append(centers)
        levels_list.append(lv_arr)
        level_starts.append(level_starts[-1] + coords.shape[0])

    box_centers = np.concatenate(centers_list, axis=1)
    box_levels = np.concatenate(levels_list, axis=0)
    n_boxes = box_centers.shape[1]
    child_ids = np.zeros((n_ch, n_boxes), dtype=np.int32)
    parent_ids = np.zeros(n_boxes, dtype=np.int32)

    for lev in range(n_levels - 1):
        p0 = level_starts[lev]
        c0 = level_starts[lev + 1]
        n_parent = level_starts[lev + 1] - p0
        for local_p in range(n_parent):
            pid = p0 + local_p
            base_c = c0 + n_ch * local_p
            for slot in range(n_ch):
                cid = base_c + slot
                child_ids[slot, pid] = cid
                parent_ids[cid] = pid

    return NativeTreeGeometry(
        dim=dim,
        box_centers=box_centers,
        box_levels=box_levels,
        level_start_box_nrs=np.asarray(level_starts, dtype=np.int32),
        root_origin=orig,
        root_extent=ext,
        child_box_ids=child_ids,
        parent_box_ids=parent_ids,
    )


def build_adaptive_tree_geometry(
    dim: int,
    *,
    max_level: int = 5,
    balanced: bool = True,
    refine_centers: np.ndarray | None = None,
    refine_radius: float = 0.14,
    origin: np.ndarray | tuple[float, ...] | None = None,
    extent: float = 1.0,
) -> NativeTreeGeometry:
    """Build an adaptive quadtree/octree in pure NumPy (balanced or unbalanced).

    Parameters
    ----------
    dim:
        Spatial dimension (2 or 3).
    max_level:
        Maximum refinement depth (>= 2).
    balanced:
        If ``True``, enforce strict 2:1 balance (``max_level_jump <= 1``).
        If ``False``, leave deeply unbalanced transitions
        (``max_level_jump >= 2``) intact.
    refine_centers:
        Optional array of shape ``(n_pts, dim)`` attracting refinement.
    refine_radius:
        Base refinement influence radius around each center.
    origin:
        Root box origin (defaults to zeros).
    extent:
        Root box side length.
    """
    if dim not in (2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")
    if max_level < 2:
        raise ValueError(f"max_level must be >= 2, got {max_level!r}")
    orig = (
        np.zeros(dim, dtype=np.float64)
        if origin is None
        else np.asarray(origin, dtype=np.float64).reshape(dim)
    )
    ext = float(extent)
    if refine_centers is None:
        pts = np.array(
            [[0.08] * dim, [0.12 if d == 0 else 0.08 for d in range(dim)]],
            dtype=np.float64,
        )
        pts = orig[None, :] + ext * pts
    else:
        pts = np.asarray(refine_centers, dtype=np.float64).reshape(-1, dim)

    boxes_by_level: dict[int, set[tuple[int, ...]]] = {
        0: {tuple(0 for _ in range(dim))}
    }
    refined_nodes: set[tuple[int, tuple[int, ...]]] = set()
    child_offsets = (
        [(qx, qy) for qx in (0, 1) for qy in (0, 1)]
        if dim == 2
        else [
            (qx, qy, qz)
            for qx in (0, 1)
            for qy in (0, 1)
            for qz in (0, 1)
        ]
    )

    def _subdivide(lev: int, coord: tuple[int, ...]) -> None:
        if (lev, coord) in refined_nodes or lev >= max_level:
            return
        refined_nodes.add((lev, coord))
        nxt = boxes_by_level.setdefault(lev + 1, set())
        for off in child_offsets:
            nxt.add(tuple(2 * coord[a] + off[a] for a in range(dim)))

    _subdivide(0, tuple(0 for _ in range(dim)))
    for lev in range(1, max_level):
        h = ext / float(1 << lev)
        thresh = refine_radius * ext / float(1 << max(0, lev - 1))
        for coord in list(boxes_by_level.get(lev, ())):
            center = orig + (np.asarray(coord, dtype=np.float64) + 0.5) * h
            dists = np.linalg.norm(pts - center[None, :], axis=1)
            if float(np.min(dists)) <= max(thresh, 0.75 * h):
                _subdivide(lev, coord)

    if balanced:
        col_offs = (
            [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
            if dim == 2
            else [
                (dx, dy, dz)
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for dz in (-1, 0, 1)
            ]
        )
        changed = True
        while changed:
            changed = False
            for lev in range(max_level, 1, -1):
                side_p = 1 << (lev - 1)
                for coord in list(boxes_by_level.get(lev, ())):
                    p_coord = tuple(coord[a] // 2 for a in range(dim))
                    for d_off in col_offs:
                        nbr_p = tuple(p_coord[a] + d_off[a] for a in range(dim))
                        if all(0 <= nbr_p[a] < side_p for a in range(dim)):
                            ancestor_chain = []
                            cur_l, cur_c = lev - 1, nbr_p
                            while cur_c not in boxes_by_level.get(cur_l, set()):
                                ancestor_chain.append(
                                    (
                                        cur_l - 1,
                                        tuple(
                                            cur_c[a] // 2 for a in range(dim)
                                        ),
                                    )
                                )
                                cur_l -= 1
                                cur_c = ancestor_chain[-1][1]
                            for al, ac in reversed(ancestor_chain):
                                if (al, ac) not in refined_nodes:
                                    _subdivide(al, ac)
                                    changed = True

    n_levels = max(boxes_by_level.keys()) + 1
    centers_list: list[np.ndarray] = []
    levels_list: list[np.ndarray] = []
    level_starts = [0]
    for lev in range(n_levels):
        coords_set = boxes_by_level.get(lev, set())
        if not coords_set:
            level_starts.append(level_starts[-1])
            continue
        coords = np.asarray(sorted(coords_set), dtype=np.int64)
        lv_arr = np.full(coords.shape[0], lev, dtype=np.int32)
        mkeys = _encode_morton_np(coords, lv_arr, dim)
        order = np.argsort(mkeys, kind="stable")
        coords = coords[order]
        h = ext / float(1 << lev)
        centers = orig[:, None] + (coords.T.astype(np.float64) + 0.5) * h
        centers_list.append(centers)
        levels_list.append(lv_arr)
        level_starts.append(level_starts[-1] + coords.shape[0])

    geom = NativeTreeGeometry(
        dim=dim,
        box_centers=np.concatenate(centers_list, axis=1),
        box_levels=np.concatenate(levels_list, axis=0),
        level_start_box_nrs=np.asarray(level_starts, dtype=np.int32),
        root_origin=orig,
        root_extent=ext,
    )
    geom.ensure_hierarchy()
    return geom


# }}}


# {{{ Mode 1: Compact Morton Hash Table & Loopty execution helpers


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
    _dev_cache: dict[int, dict[str, Any]] = field(
        default_factory=dict, init=False, repr=False
    )

    @property
    def nbytes(self) -> int:
        """Return total byte footprint of the hash table arrays."""
        return int(self.ht_keys.nbytes + self.ht_vals.nbytes)

    def _device_buffers(
        self, geom: NativeTreeGeometry, queue: Any
    ) -> dict[str, Any]:
        """Return cached OpenCL device buffers for this hash table and geometry."""
        ctx_id = id(queue.context)
        cached = self._dev_cache.get(ctx_id)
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
        self._dev_cache[ctx_id] = bufs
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
            ctx_id = id(queue.context)
            cached = self._dev_cache.get(ctx_id)
            if cached is not None:
                ht_keys_dev = cached["ht_keys"]
                ht_vals_dev = cached["ht_vals"]
            else:
                ht_keys_dev = to_device(queue, self.ht_keys)
                ht_vals_dev = to_device(queue, self.ht_vals)
        h0_dev_i64 = to_device(queue, np.zeros(n_items_val, dtype=np.int64))
        slot_sched = select_1d_schedule(
            _morton_hash_slot_schedule, queue, transform
        )
        slot_sched.launch(
            queue,
            query_keys=query_keys_dev,
            out_h0=h0_dev_i64,
            cap_val=int(self.capacity),
        )
        h0_dev = h0_dev_i64.astype(np.int32, queue=queue)
        out_dev = to_device(queue, np.full(n_items_val, -1, dtype=np.int32))
        base_sched = select_1d_schedule(
            _morton_hash_lookup_schedule, queue, transform
        )
        sched = specialize_schedule(
            base_sched, ("cap", self.capacity), ("leaf_only", bool(leaf_only))
        )
        sched.launch(
            queue,
            query_keys=query_keys_dev,
            query_h0=h0_dev,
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
            q_dev = to_device(queue, q)
            out_dev = self._lookup_keys_dev(
                q_dev,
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
        vq = q[valid]
        h0 = _hash_key_np(vq, self.capacity)
        res = np.full(vq.shape[0], -1, dtype=np.int32)
        cap = self.capacity
        for p in range(self.max_probe_len):
            slots = (h0 + p) % cap
            hits = self.ht_keys[slots] == vq
            if leaf_only:
                hits &= (self.ht_vals[slots] % 2) == 1
            if np.any(hits):
                res[hits] = self.ht_vals[slots[hits]] // 2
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
        cx_dev = to_device(queue, np.ascontiguousarray(coords[:, 0]))
        cy_dev = to_device(queue, np.ascontiguousarray(coords[:, 1]))
        lv_dev = to_device(queue, geom.box_levels)
        lut_dev = to_device(queue, _morton_dilation_lut(geom.dim))
        out_dev = to_device(queue, np.empty(n_boxes, dtype=np.int64))
        if geom.dim == 2:
            sched = select_1d_schedule(
                _morton_encode_2d_schedule, queue, transform
            )
            sched.launch(
                queue,
                ix=cx_dev,
                iy=cy_dev,
                levels=lv_dev,
                lut2=lut_dev,
                out_keys=out_dev,
            )
        else:
            cz_dev = to_device(queue, np.ascontiguousarray(coords[:, 2]))
            sched = select_1d_schedule(
                _morton_encode_3d_schedule, queue, transform
            )
            sched.launch(
                queue,
                ix=cx_dev,
                iy=cy_dev,
                iz=cz_dev,
                levels=lv_dev,
                lut3=lut_dev,
                out_keys=out_dev,
            )
        box_keys = to_host(queue, out_dev).astype(np.int64, copy=False)
    else:
        box_keys = _encode_morton_np(coords, geom.box_levels, geom.dim)

    min_cap = max(8, math.ceil(n_boxes / max(0.25, min(0.75, load_factor))))
    cap = 1 << (min_cap - 1).bit_length()
    ht_keys = np.full(cap, -1, dtype=np.int64)
    ht_vals = np.full(cap, -1, dtype=np.int32)
    h0 = _hash_key_np(box_keys, cap)
    is_leaf = geom.is_leaf_mask

    max_probe = 1
    mask = cap - 1
    for b in range(n_boxes):
        key = int(box_keys[b])
        val = (b << 1) | int(is_leaf[b])
        slot = int(h0[b])
        probe = 1
        while ht_keys[slot] != -1:
            slot = (slot + 1) & mask
            probe += 1
        ht_keys[slot] = key
        ht_vals[slot] = val
        max_probe = max(max_probe, probe)

    max_lev = geom.n_levels - 1
    morton_codes = box_keys // _LEVEL_MULTIPLIER
    shifts = (max_lev - geom.box_levels.astype(np.int64)) * geom.dim
    dfs_keys = (morton_codes << shifts) * _LEVEL_MULTIPLIER + geom.box_levels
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
    leaf_ids = geom.leaf_box_ids
    if leaf_ids.size == 0:
        return True, 0

    coords = geom.box_coords
    levels = geom.box_levels
    is_leaf = geom.is_leaf_mask
    fine_cases = [off for dlev, off in list1_case_specs_for_dim(dim) if dlev == 1]

    leaf_coords = coords[leaf_ids]
    leaf_levels = levels[leaf_ids]
    max_jump = 0
    violations: list[tuple[int, int]] = []

    for off in fine_cases:
        off_arr = np.asarray(off, dtype=np.int64)
        sl = leaf_levels + 1
        cand = 2 * leaf_coords + off_arr[None, :]
        lim = np.int64(1) << sl.astype(np.int64)
        in_bounds = np.all((cand >= 0) & (cand < lim[:, None]), axis=1)
        if not np.any(in_bounds):
            continue
        idxs = np.flatnonzero(in_bounds)
        qkeys = _encode_morton_np(cand[idxs], sl[idxs], dim)
        found = morton_table.lookup_keys(qkeys)
        hits = found >= 0
        if not np.any(hits):
            continue
        hit_s = found[hits]
        hit_t = leaf_ids[idxs[hits]]
        if np.any(is_leaf[hit_s] == 1):
            max_jump = max(max_jump, 1)
        nonleaf = is_leaf[hit_s] == 0
        if np.any(nonleaf):
            for tb, sb in zip(
                hit_t[nonleaf].tolist(), hit_s[nonleaf].tolist(), strict=True
            ):
                violations.append((tb, sb))

    if not violations:
        return True, max_jump

    packed_ch, ch_counts = geom.ensure_hierarchy()
    stack = list(violations)
    while stack:
        tb, sb = stack.pop()
        lt = int(levels[tb])
        ls = int(levels[sb])
        if is_leaf[sb] == 1:
            max_jump = max(max_jump, ls - lt)
            continue
        ct_box = coords[tb]
        n_c = int(ch_counts[sb])
        sh = (ls + 1) - lt
        lo = ct_box << sh
        hi = (ct_box + 1) << sh
        for k in range(n_c):
            child = int(packed_ch[sb, k])
            cc = coords[child]
            gap = int(np.max(np.maximum(cc - hi, lo - (cc + 1))))
            if gap < 1:
                stack.append((tb, child))

    return False, max_jump


# }}}


# {{{ Mode 1/2/3/4 output structures & unified TraversalPlan


@dataclass(frozen=True)
class CaseInteractionPairs:
    """Dense contiguous ``(target_boxes, source_boxes)`` pairs for one case."""

    case_id: int
    dlev: int
    offset: tuple[int, ...]
    target_boxes: np.ndarray
    source_boxes: np.ndarray

    @property
    def n_pairs(self) -> int:
        """Return number of active interaction pairs in this case."""
        return int(self.target_boxes.shape[0])

    @property
    def nbytes(self) -> int:
        """Return memory footprint of this case's dense pair arrays in bytes."""
        return int(self.target_boxes.nbytes + self.source_boxes.nbytes)


@dataclass(frozen=True)
class ExplicitCSRLists:
    """Case-grouped explicit CSR interaction lists built without ``boxtree``."""

    list1_targets: np.ndarray
    list1_starts: np.ndarray
    list1_lists: np.ndarray
    list1_case_pairs: tuple[CaseInteractionPairs, ...]
    list2_targets: np.ndarray
    list2_starts: np.ndarray
    list2_lists: np.ndarray
    list3_targets: np.ndarray
    list3_starts: np.ndarray
    list3_lists: np.ndarray
    list4_targets: np.ndarray
    list4_starts: np.ndarray
    list4_lists: np.ndarray

    @property
    def nbytes(self) -> int:
        """Return total byte footprint of all explicit CSR arrays."""
        arrays = (
            self.list1_targets,
            self.list1_starts,
            self.list1_lists,
            self.list2_targets,
            self.list2_starts,
            self.list2_lists,
            self.list3_targets,
            self.list3_starts,
            self.list3_lists,
            self.list4_targets,
            self.list4_starts,
            self.list4_lists,
        )
        return int(sum(a.nbytes for a in arrays))


@dataclass(frozen=True)
class TraversalMemoryReport:
    """Memory and mode-selection report comparing Morton hash vs explicit CSR."""

    n_boxes: int
    n_leaves: int
    dim: int
    is_2to1_balanced: bool
    max_level_jump: int
    selected_mode: ResolvedTraversalMode
    selection_reason: str
    morton_hash_bytes: int
    per_case_compactor_peak_bytes: int
    explicit_list1_csr_bytes: int
    explicit_list2_csr_bytes: int
    explicit_total_csr_bytes: int
    vram_reduction_ratio: float


@dataclass(frozen=True)
class SubtreeHaloSpec:
    """Out-of-core surface halo specification for one Morton subtree chunk."""

    chunk_index: int
    start_box: int
    end_box: int
    owned_boxes: np.ndarray
    owned_leaves: np.ndarray
    list1_halo_boxes: np.ndarray
    list2_halo_boxes: np.ndarray
    list3_halo_boxes: np.ndarray
    list4_halo_boxes: np.ndarray
    all_halo_boxes: np.ndarray
    halo_ratio: float


def _pairs_to_csr(
    target_boxes: np.ndarray,
    t_ids: np.ndarray,
    s_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert dense ``(t_ids, s_ids)`` pair arrays to CSR for *target_boxes*."""
    targets = np.ascontiguousarray(target_boxes, dtype=np.int32)
    n_t = int(targets.shape[0])
    if t_ids.size == 0 or n_t == 0:
        return (
            targets,
            np.zeros(n_t + 1, dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )
    max_id = int(max(int(np.max(targets)), int(np.max(t_ids)))) + 1
    row_of_box = np.full(max_id, -1, dtype=np.int32)
    row_of_box[targets] = np.arange(n_t, dtype=np.int32)
    rows = row_of_box[t_ids]
    valid = rows >= 0
    rows = rows[valid]
    s_valid = s_ids[valid]
    order = np.lexsort((s_valid, rows))
    rows_sorted = rows[order]
    lists = np.ascontiguousarray(s_valid[order], dtype=np.int32)
    counts = np.bincount(rows_sorted, minlength=n_t).astype(np.int32)
    starts = np.zeros(n_t + 1, dtype=np.int32)
    np.cumsum(counts, out=starts[1:])
    return targets, starts, lists


def _csr_to_pairs(
    targets: np.ndarray,
    starts: np.ndarray,
    lists: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Expand CSR interaction lists back to dense ``(tboxes, sboxes)`` arrays."""
    if lists.size == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    counts = np.diff(starts)
    t_ids = np.repeat(targets, counts).astype(np.int32, copy=False)
    return t_ids, np.ascontiguousarray(lists, dtype=np.int32)


def _run_dual_tree_traversal(
    geom: NativeTreeGeometry,
    *,
    n_away: int = 1,
    queue: Any | None = None,
    transform: str = "auto",
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    """Run zero-CSR level-synchronous dual-tree traversal from root ``(0, 0)``.

    Uses Loopty ``dtt_gap_kernel``, ``dtt_action_kernel``, and
    ``dtt_expand_pairs_kernel`` on *queue* when provided, and exact NumPy
    vectorized kernels on host otherwise. Handles deeply unbalanced trees with
    arbitrary ``max_level_jump >= 2``.
    """
    packed_ch, ch_counts = geom.ensure_hierarchy()
    dim = geom.dim
    coords = geom.box_coords
    levels = geom.box_levels
    pow2 = _pow2_table()
    pow2_diff = _pow2_diff_table()
    div_lut, mod_lut = _div_mod_luts(dim)

    l1_t: list[np.ndarray] = []
    l1_s: list[np.ndarray] = []
    l2_t: list[np.ndarray] = []
    l2_s: list[np.ndarray] = []
    l3_t: list[np.ndarray] = []
    l3_s: list[np.ndarray] = []
    l4_t: list[np.ndarray] = []
    l4_s: list[np.ndarray] = []

    ft = np.array([0], dtype=np.int32)
    fs = np.array([0], dtype=np.int32)

    if queue is not None:
        coords_dev = to_device(queue, coords)
        lv_dev = to_device(queue, levels)
        ch_counts_dev = to_device(queue, ch_counts)
        packed_ch_dev = to_device(queue, packed_ch.astype(np.int64, copy=False))
        pow2_diff_dev = to_device(queue, pow2_diff)
        div_lut_dev = to_device(queue, div_lut)
        mod_lut_dev = to_device(queue, mod_lut)
        gap_sched = select_1d_schedule(_dtt_gap_schedule, queue, transform)
        action_sched = select_1d_schedule(_dtt_action_schedule, queue, transform)
        expand_sched = select_1d_schedule(
            _dtt_expand_pairs_schedule, queue, transform
        )

    while ft.size > 0:
        m = int(ft.size)
        if queue is not None:
            ft_dev = to_device(queue, ft)
            fs_dev = to_device(queue, fs)
            gap_dev = to_device(queue, np.empty(m, dtype=np.int64))
            act_dev = to_device(queue, np.empty(m, dtype=np.int32))
            cnt_dev = to_device(queue, np.empty(m, dtype=np.int64))
            gap_sched.launch(
                queue,
                pair_t=ft_dev,
                pair_s=fs_dev,
                box_coords=coords_dev,
                box_levels=lv_dev,
                pow2_diff=pow2_diff_dev,
                out_gap=gap_dev,
                checking_once=("box_coords", "box_levels", "pow2_diff"),
            )
            action_sched.launch(
                queue,
                pair_t=ft_dev,
                pair_s=fs_dev,
                box_levels=lv_dev,
                child_counts=ch_counts_dev,
                pair_gap=gap_dev,
                out_action=act_dev,
                out_child_pairs=cnt_dev,
                n_away=int(n_away),
                checking_once=("box_levels", "child_counts"),
            )
            actions = to_host(queue, act_dev)
            child_pairs = to_host(queue, cnt_dev)
        else:
            lt = levels[ft]
            ls = levels[fs]
            ct = ch_counts[ft]
            cs = ch_counts[fs]
            c_t = coords[ft]
            c_s = coords[fs]
            actions = np.zeros(m, dtype=np.int32)
            child_pairs = np.zeros(m, dtype=np.int32)

            eq = lt == ls
            if np.any(eq):
                idx = np.flatnonzero(eq)
                g = np.max(np.abs(c_t[idx] - c_s[idx]), axis=1) - 1
                sep = g >= n_away
                actions[idx[sep]] = 2
                adj = idx[~sep]
                if adj.size > 0:
                    ct_a = ct[adj]
                    cs_a = cs[adj]
                    both_leaf = (ct_a == 0) & (cs_a == 0)
                    both_int = (ct_a > 0) & (cs_a > 0)
                    only_t = (ct_a > 0) & (cs_a == 0)
                    only_s = (ct_a == 0) & (cs_a > 0)
                    actions[adj[both_leaf]] = 1
                    actions[adj[both_int]] = 7
                    child_pairs[adj[both_int]] = (
                        ct_a[both_int] * cs_a[both_int]
                    )
                    actions[adj[only_t]] = 5
                    child_pairs[adj[only_t]] = ct_a[only_t]
                    actions[adj[only_s]] = 6
                    child_pairs[adj[only_s]] = cs_a[only_s]

            lt_less = lt < ls
            if np.any(lt_less):
                idx = np.flatnonzero(lt_less)
                scale = pow2[ls[idx] - lt[idx]][:, None]
                lo = c_t[idx] * scale
                hi = (c_t[idx] + 1) * scale
                cs_v = c_s[idx]
                g = np.max(np.maximum(cs_v - hi, lo - (cs_v + 1)), axis=1)
                sep = g >= n_away
                actions[idx[sep]] = 3
                adj = idx[~sep]
                if adj.size > 0:
                    cs_a = cs[adj]
                    leaf_s = cs_a == 0
                    actions[adj[leaf_s]] = 1
                    actions[adj[~leaf_s]] = 6
                    child_pairs[adj[~leaf_s]] = cs_a[~leaf_s]

            lt_more = lt > ls
            if np.any(lt_more):
                idx = np.flatnonzero(lt_more)
                scale = pow2[lt[idx] - ls[idx]][:, None]
                lo = c_s[idx] * scale
                hi = (c_s[idx] + 1) * scale
                ct_v = c_t[idx]
                g = np.max(np.maximum(ct_v - hi, lo - (ct_v + 1)), axis=1)
                sep = g >= n_away
                actions[idx[sep]] = 4
                adj = idx[~sep]
                if adj.size > 0:
                    ct_a = ct[adj]
                    leaf_t = ct_a == 0
                    actions[adj[leaf_t]] = 1
                    actions[adj[~leaf_t]] = 5
                    child_pairs[adj[~leaf_t]] = ct_a[~leaf_t]

        m1 = actions == 1
        if np.any(m1):
            l1_t.append(ft[m1])
            l1_s.append(fs[m1])
        m2 = actions == 2
        if np.any(m2):
            l2_t.append(ft[m2])
            l2_s.append(fs[m2])
        m3 = actions == 3
        if np.any(m3):
            l3_t.append(ft[m3])
            l3_s.append(fs[m3])
        m4 = actions == 4
        if np.any(m4):
            l4_t.append(ft[m4])
            l4_s.append(fs[m4])

        desc = actions >= 5
        if not np.any(desc):
            break

        desc_t = np.ascontiguousarray(ft[desc], dtype=np.int32)
        desc_s = np.ascontiguousarray(fs[desc], dtype=np.int32)
        desc_act = np.ascontiguousarray(actions[desc], dtype=np.int32)
        row_lens = np.ascontiguousarray(child_pairs[desc], dtype=np.int64)
        offsets = np.zeros(desc_t.shape[0] + 1, dtype=np.int32)
        np.cumsum(row_lens.astype(np.int32, copy=False), out=offsets[1:])
        n_out = int(offsets[-1])
        if n_out == 0:
            break

        if queue is not None:
            out_t_dev = to_device(queue, np.empty(n_out, dtype=np.int64))
            out_s_dev = to_device(queue, np.empty(n_out, dtype=np.int64))
            row_lens_dev = to_device(queue, row_lens)
            offsets_dev = to_device(queue, offsets)
            expand_sched.launch(
                queue,
                desc_t=to_device(queue, desc_t),
                desc_s=to_device(queue, desc_s),
                desc_action=to_device(queue, desc_act),
                packed_children=packed_ch_dev,
                child_counts=ch_counts_dev,
                div_lut=div_lut_dev,
                mod_lut=mod_lut_dev,
                row_lens_d=row_lens_dev,
                out_t=Rows(out_t_dev, offsets=offsets_dev),
                out_s=Rows(out_s_dev, offsets=offsets_dev),
                checking_once=(
                    "child_counts",
                    "div_lut",
                    "mod_lut",
                ),
            )
            ft = to_host(queue, out_t_dev).astype(np.int32, copy=False)
            fs = to_host(queue, out_s_dev).astype(np.int32, copy=False)
        else:
            next_t = np.empty(n_out, dtype=np.int32)
            next_s = np.empty(n_out, dtype=np.int32)
            for idx_p in range(desc_t.shape[0]):
                t_b = int(desc_t[idx_p])
                s_b = int(desc_s[idx_p])
                act_p = int(desc_act[idx_p])
                p0 = int(offsets[idx_p])
                p1 = int(offsets[idx_p + 1])
                if act_p == 5:
                    next_t[p0:p1] = packed_ch[t_b, : p1 - p0]
                    next_s[p0:p1] = s_b
                elif act_p == 6:
                    next_t[p0:p1] = t_b
                    next_s[p0:p1] = packed_ch[s_b, : p1 - p0]
                else:
                    ct_b = int(ch_counts[t_b])
                    cs_b = int(ch_counts[s_b])
                    t_children = packed_ch[t_b, :ct_b]
                    s_children = packed_ch[s_b, :cs_b]
                    next_t[p0:p1] = np.repeat(t_children, cs_b)
                    next_s[p0:p1] = np.tile(s_children, ct_b)
            ft = next_t
            fs = next_s

    def _cat(
        ts: list[np.ndarray], ss: list[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        if not ts:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        return (
            np.concatenate(ts).astype(np.int32, copy=False),
            np.concatenate(ss).astype(np.int32, copy=False),
        )

    return _cat(l1_t, l1_s), _cat(l2_t, l2_s), _cat(l3_t, l3_s), _cat(l4_t, l4_s)


def _normalize_chunks(
    chunks: Iterable[Any],
    n_boxes: int,
) -> list[tuple[int, int]]:
    """Normalize chunk descriptors into validated ``(start, end)`` pairs.

    Accepts ``(start, end)`` tuples, Python ``slice`` objects, or chunk
    descriptors exposing ``.start``/``.stop`` or ``.begin``/``.end``.
    """
    out: list[tuple[int, int]] = []
    for ch in chunks:
        if isinstance(ch, slice):
            start, stop, _ = ch.indices(n_boxes)
        elif hasattr(ch, "start") and hasattr(ch, "stop"):
            start = int(ch.start)
            stop = int(ch.stop)
        elif hasattr(ch, "begin") and hasattr(ch, "end"):
            start = int(ch.begin)
            stop = int(ch.end)
        elif hasattr(ch, "start") and hasattr(ch, "end"):
            start = int(ch.start)
            stop = int(ch.end)
        else:
            start, stop = int(ch[0]), int(ch[1])
        if start < 0 or stop > n_boxes or start > stop:
            raise ValueError(
                f"invalid chunk bounds ({start}, {stop}) for n_boxes={n_boxes}"
            )
        out.append((start, stop))
    return out


class TraversalPlan:
    """Unified multi-mode native FMM traversal plan.

    Exposes the same interaction-list query, per-case compaction, and
    out-of-core halo extraction API regardless of whether the plan resolved to
    ``"implicit_morton"``, ``"dual_tree"``, or ``"explicit_csr"``.
    """

    def __init__(
        self,
        geometry: NativeTreeGeometry,
        requested_mode: TraversalMode,
        resolved_mode: ResolvedTraversalMode,
        morton_table: MortonHashTable,
        memory_report: TraversalMemoryReport,
        *,
        explicit_csr: ExplicitCSRLists | None = None,
        queue: Any | None = None,
        transform: str = "auto",
    ) -> None:
        """Initialize a ``TraversalPlan`` instance."""
        self.geometry = geometry
        self.requested_mode = requested_mode
        self.resolved_mode = resolved_mode
        self.morton_table = morton_table
        self.memory_report = memory_report
        self.explicit_csr = explicit_csr
        self.queue = queue
        self.transform = transform
        self._dtt_cache: (
            tuple[
                tuple[np.ndarray, np.ndarray],
                tuple[np.ndarray, np.ndarray],
                tuple[np.ndarray, np.ndarray],
                tuple[np.ndarray, np.ndarray],
            ]
            | None
        ) = None

    def list1_case_specs(self) -> tuple[tuple[int, tuple[int, ...]], ...]:
        """Return ordered ``(dlev, offset)`` specifications for 2:1 List-1 cases."""
        return list1_case_specs_for_dim(self.geometry.dim)

    def _get_dtt_lists(
        self, queue: Any | None = None
    ) -> tuple[
        tuple[np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray],
    ]:
        """Run or return cached zero-CSR dual-tree traversal lists."""
        if self._dtt_cache is None:
            q = self.queue if queue is None else queue
            self._dtt_cache = _run_dual_tree_traversal(
                self.geometry,
                queue=q,
                transform=self.transform,
            )
        return self._dtt_cache

    def _probe_list1_case_morton(
        self,
        case_id: int,
        leaf_ids: np.ndarray | None = None,
        *,
        queue: Any | None = None,
    ) -> CaseInteractionPairs:
        """Probe and compact a single List-1 stencil case via Morton hash."""
        specs = self.list1_case_specs()
        if not (0 <= case_id < len(specs)):
            raise IndexError(
                f"case_id={case_id} out of range [0, {len(specs)})"
            )
        dlev, offset = specs[case_id]
        geom = self.geometry
        dim = geom.dim
        q = self.queue if queue is None else queue
        assert geom.leaf_box_ids is not None
        l_ids = (
            geom.leaf_box_ids
            if leaf_ids is None
            else np.ascontiguousarray(leaf_ids, dtype=np.int32)
        )
        n_l = int(l_ids.shape[0])
        if n_l == 0:
            return CaseInteractionPairs(
                case_id=case_id,
                dlev=dlev,
                offset=offset,
                target_boxes=np.empty(0, dtype=np.int32),
                source_boxes=np.empty(0, dtype=np.int32),
            )

        if q is not None:
            bufs = self.morton_table._device_buffers(geom, q)
            l_dev = (
                bufs["leaf_ids"]
                if leaf_ids is None
                else to_device(q, l_ids)
            )
            keys_dev = to_device(q, np.full(n_l, -1, dtype=np.int64))
            chk_once = (
                ("leaf_ids", "box_levels")
                if leaf_ids is None
                else ("box_levels",)
            )
            if dim == 2:
                key_sched = select_1d_schedule(
                    _morton_list1_case_keys_2d_schedule, q, self.transform
                )
                key_sched.launch(
                    q,
                    leaf_ids=l_dev,
                    box_cx=bufs["box_cx"],
                    box_cy=bufs["box_cy"],
                    box_levels=bufs["box_levels"],
                    pow2_diff=bufs["pow2_diff"],
                    lut2=bufs["lut"],
                    out_keys=keys_dev,
                    case_dlev=int(dlev),
                    dx=int(offset[0]),
                    dy=int(offset[1]),
                    checking_once=chk_once,
                )
            else:
                key_sched = select_1d_schedule(
                    _morton_list1_case_keys_3d_schedule, q, self.transform
                )
                key_sched.launch(
                    q,
                    leaf_ids=l_dev,
                    box_cx=bufs["box_cx"],
                    box_cy=bufs["box_cy"],
                    box_cz=bufs["box_cz"],
                    box_levels=bufs["box_levels"],
                    pow2_diff=bufs["pow2_diff"],
                    lut3=bufs["lut"],
                    out_keys=keys_dev,
                    case_dlev=int(dlev),
                    dx=int(offset[0]),
                    dy=int(offset[1]),
                    dz=int(offset[2]),
                    checking_once=chk_once,
                )
            hit_dev = self.morton_table._lookup_keys_dev(
                keys_dev,
                n_l,
                q,
                transform=self.transform,
                leaf_only=True,
                ht_keys_dev=bufs["ht_keys"],
                ht_vals_dev=bufs["ht_vals"],
            )
            hit_host = to_host(q, hit_dev)
            active_pos = np.flatnonzero(hit_host >= 0).astype(np.int32)
            n_hits = int(active_pos.shape[0])
            if n_hits == 0:
                return CaseInteractionPairs(
                    case_id=case_id,
                    dlev=dlev,
                    offset=offset,
                    target_boxes=np.empty(0, dtype=np.int32),
                    source_boxes=np.empty(0, dtype=np.int32),
                )
            out_t_dev = to_device(q, np.empty(n_hits, dtype=np.int32))
            out_s_dev = to_device(q, np.empty(n_hits, dtype=np.int32))
            compact_sched = select_1d_schedule(
                _compact_case_pairs_schedule, q, self.transform
            )
            compact_sched.launch(
                q,
                leaf_ids=l_dev,
                hit_sbox=hit_dev,
                active_pos=to_device(q, active_pos),
                out_tbox=out_t_dev,
                out_sbox=out_s_dev,
            )
            return CaseInteractionPairs(
                case_id=case_id,
                dlev=dlev,
                offset=offset,
                target_boxes=to_host(q, out_t_dev).astype(np.int32, copy=False),
                source_boxes=to_host(q, out_s_dev).astype(np.int32, copy=False),
            )

        coords = geom.box_coords[l_ids]
        levels = geom.box_levels[l_ids]
        off_arr = np.asarray(offset, dtype=np.int64)
        if dlev == 0:
            sl = levels
            cand = coords + off_arr[None, :]
            valid = np.ones(n_l, dtype=bool)
        elif dlev == -1:
            sl = levels - 1
            par = coords % 2
            touching = np.all(off_arr[None, :] * (2 * par - 1) >= 0, axis=1)
            valid = (levels >= 1) & touching
            cand = (coords // 2) + off_arr[None, :]
        else:
            sl = levels + 1
            cand = 2 * coords + off_arr[None, :]
            valid = np.ones(n_l, dtype=bool)

        lim = np.int64(1) << np.maximum(sl, 0).astype(np.int64)
        valid &= np.all((cand >= 0) & (cand < lim[:, None]), axis=1)
        if not np.any(valid):
            return CaseInteractionPairs(
                case_id=case_id,
                dlev=dlev,
                offset=offset,
                target_boxes=np.empty(0, dtype=np.int32),
                source_boxes=np.empty(0, dtype=np.int32),
            )
        idxs = np.flatnonzero(valid)
        qkeys = _encode_morton_np(cand[idxs], sl[idxs], dim)
        found = self.morton_table.lookup_keys(qkeys, leaf_only=True)
        hits = found >= 0
        if not np.any(hits):
            return CaseInteractionPairs(
                case_id=case_id,
                dlev=dlev,
                offset=offset,
                target_boxes=np.empty(0, dtype=np.int32),
                source_boxes=np.empty(0, dtype=np.int32),
            )
        return CaseInteractionPairs(
            case_id=case_id,
            dlev=dlev,
            offset=offset,
            target_boxes=np.ascontiguousarray(l_ids[idxs[hits]], dtype=np.int32),
            source_boxes=np.ascontiguousarray(found[hits], dtype=np.int32),
        )

    def compact_list1_case(
        self,
        case_id: int,
        *,
        queue: Any | None = None,
    ) -> CaseInteractionPairs:
        """Return dense contiguous ``(tbox, sbox)`` pairs for one List-1 case.

        In ``"implicit_morton"`` mode this probes and compacts only *case_id*
        on-the-fly, requiring roughly ``1/27``th the VRAM of whole-tree List-1
        CSR while keeping GEMM batches dense and branch-free.
        """
        if self.explicit_csr is not None and self.memory_report.is_2to1_balanced:
            return self.explicit_csr.list1_case_pairs[case_id]
        if not self.memory_report.is_2to1_balanced:
            raise ValueError(
                "per-case 2:1 List-1 compaction is only defined for "
                "2:1-balanced trees; use query_list1_pairs() in dual_tree mode"
            )
        return self._probe_list1_case_morton(case_id, queue=queue)

    def iter_list1_cases(
        self,
        *,
        skip_empty: bool = False,
        queue: Any | None = None,
    ) -> Iterator[CaseInteractionPairs]:
        """Yield ``CaseInteractionPairs`` one List-1 stencil case at a time."""
        n_cases = len(self.list1_case_specs())
        for cid in range(n_cases):
            pairs = self.compact_list1_case(cid, queue=queue)
            if skip_empty and pairs.n_pairs == 0:
                continue
            yield pairs

    def query_list1_pairs(
        self,
        *,
        queue: Any | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all List-1 near-field leaf-leaf pairs as ``(tboxes, sboxes)``."""
        if self.explicit_csr is not None:
            return _csr_to_pairs(
                self.explicit_csr.list1_targets,
                self.explicit_csr.list1_starts,
                self.explicit_csr.list1_lists,
            )
        if self.resolved_mode == "dual_tree":
            return self._get_dtt_lists(queue=queue)[0]
        ts = []
        ss = []
        for cp in self.iter_list1_cases(skip_empty=True, queue=queue):
            ts.append(cp.target_boxes)
            ss.append(cp.source_boxes)
        if not ts:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        return np.concatenate(ts), np.concatenate(ss)

    def _query_list2_morton_for_boxes(
        self,
        query_boxes: np.ndarray,
        *,
        queue: Any | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Query List-2 same-level cousins for *query_boxes* via Morton hash."""
        qb = np.ascontiguousarray(query_boxes, dtype=np.int32)
        n_q = int(qb.shape[0])
        if n_q == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        geom = self.geometry
        dim = geom.dim
        n_slots = 27 if dim == 2 else 189
        q = self.queue if queue is None else queue

        if q is not None:
            bufs = self.morton_table._device_buffers(geom, q)
            qb_dev = to_device(q, qb)
            keys_dev = to_device(
                q, np.full((n_q, n_slots), -1, dtype=np.int64)
            )
            key_sched = select_2d_schedule(
                _morton_list2_keys_2d_schedule
                if dim == 2
                else _morton_list2_keys_3d_schedule,
                q,
                self.transform,
                n_q,
                n_slots,
            )
            if dim == 2:
                key_sched.launch(
                    q,
                    query_boxes=qb_dev,
                    box_cx=bufs["box_cx"],
                    box_cy=bufs["box_cy"],
                    box_levels=bufs["box_levels"],
                    list2_offsets_shifted=bufs["list2_offsets_shifted"],
                    pow2_table=bufs["pow2"],
                    lut2=bufs["lut"],
                    out_keys=keys_dev,
                    checking_once=("box_levels", "list2_offsets_shifted"),
                )
            else:
                key_sched.launch(
                    q,
                    query_boxes=qb_dev,
                    box_cx=bufs["box_cx"],
                    box_cy=bufs["box_cy"],
                    box_cz=bufs["box_cz"],
                    box_levels=bufs["box_levels"],
                    list2_offsets_shifted=bufs["list2_offsets_shifted"],
                    pow2_table=bufs["pow2"],
                    lut3=bufs["lut"],
                    out_keys=keys_dev,
                    checking_once=("box_levels", "list2_offsets_shifted"),
                )
            flat_keys_dev = keys_dev.reshape(n_q * n_slots)
            out_flat_dev = self.morton_table._lookup_keys_dev(
                flat_keys_dev,
                n_q * n_slots,
                q,
                transform=self.transform,
                leaf_only=False,
                ht_keys_dev=bufs["ht_keys"],
                ht_vals_dev=bufs["ht_vals"],
            )
            out_host = to_host(q, out_flat_dev).reshape(n_q, n_slots)
            qi_idx, slot_idx = np.nonzero(out_host >= 0)
            if qi_idx.size == 0:
                return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
            return (
                np.ascontiguousarray(qb[qi_idx], dtype=np.int32),
                np.ascontiguousarray(out_host[qi_idx, slot_idx], dtype=np.int32),
            )

        levels = geom.box_levels[qb]
        active = levels >= 1
        if not np.any(active):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        qb_a = qb[active]
        coords = geom.box_coords[qb_a]
        lev_a = levels[active]
        par = (coords[:, 0] % 2) + 2 * (coords[:, 1] % 2)
        if dim == 3:
            par = par + 4 * (coords[:, 2] % 2)
        offs = _list2_offset_table(dim)[par]
        cand = coords[:, None, :] + offs.astype(np.int64)
        lim = (np.int64(1) << lev_a.astype(np.int64))[:, None, None]
        in_bounds = np.all((cand >= 0) & (cand < lim), axis=2)
        qi_idx, slot_idx = np.nonzero(in_bounds)
        if qi_idx.size == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        flat_cand = cand[qi_idx, slot_idx]
        flat_lev = lev_a[qi_idx]
        qkeys = _encode_morton_np(flat_cand, flat_lev, dim)
        found = self.morton_table.lookup_keys(qkeys)
        hits = found >= 0
        if not np.any(hits):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        return (
            np.ascontiguousarray(qb_a[qi_idx[hits]], dtype=np.int32),
            np.ascontiguousarray(found[hits], dtype=np.int32),
        )

    def query_list2_pairs(
        self,
        *,
        queue: Any | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all List-2 same-level M2L pairs as ``(tboxes, sboxes)``."""
        if self.explicit_csr is not None:
            return _csr_to_pairs(
                self.explicit_csr.list2_targets,
                self.explicit_csr.list2_starts,
                self.explicit_csr.list2_lists,
            )
        if self.resolved_mode == "dual_tree":
            return self._get_dtt_lists(queue=queue)[1]
        all_boxes = np.arange(self.geometry.n_boxes, dtype=np.int32)
        return self._query_list2_morton_for_boxes(all_boxes, queue=queue)

    def _query_list3_morton_for_leaves(
        self,
        leaf_ids: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Query 2:1-balanced List-3 pairs for *leaf_ids* via O(1) Morton hash."""
        l_ids = np.ascontiguousarray(leaf_ids, dtype=np.int32)
        if l_ids.size == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        geom = self.geometry
        dim = geom.dim
        coords = geom.box_coords[l_ids]
        sl = geom.box_levels[l_ids] + 1
        offs = _list3_fine_offsets(dim)
        cand = (2 * coords)[:, None, :] + offs[None, :, :]
        lim = (np.int64(1) << sl.astype(np.int64))[:, None, None]
        in_bounds = np.all((cand >= 0) & (cand < lim), axis=2)
        li_idx, oi_idx = np.nonzero(in_bounds)
        if li_idx.size == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        qkeys = _encode_morton_np(cand[li_idx, oi_idx], sl[li_idx], dim)
        found = self.morton_table.lookup_keys(qkeys)
        hits = found >= 0
        if not np.any(hits):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        return (
            np.ascontiguousarray(l_ids[li_idx[hits]], dtype=np.int32),
            np.ascontiguousarray(found[hits], dtype=np.int32),
        )

    def _query_list4_morton_for_boxes(
        self,
        box_ids: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Query 2:1-balanced List-4 pairs for *box_ids* via O(1) Morton hash."""
        b_ids = np.ascontiguousarray(box_ids, dtype=np.int32)
        if b_ids.size == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        geom = self.geometry
        dim = geom.dim
        levels = geom.box_levels[b_ids]
        active = levels >= 1
        if not np.any(active):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        b_a = b_ids[active]
        coords = geom.box_coords[b_a]
        sl = levels[active] - 1
        par = coords % 2
        offs = _list4_parent_offsets(dim)
        sep_mask = np.any(
            offs[None, :, :] * (2 * par[:, None, :] - 1) < 0, axis=2
        )
        cand = (coords // 2)[:, None, :] + offs[None, :, :]
        lim = (np.int64(1) << sl.astype(np.int64))[:, None, None]
        valid = sep_mask & np.all((cand >= 0) & (cand < lim), axis=2)
        bi_idx, oi_idx = np.nonzero(valid)
        if bi_idx.size == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        qkeys = _encode_morton_np(cand[bi_idx, oi_idx], sl[bi_idx], dim)
        found = self.morton_table.lookup_keys(qkeys, leaf_only=True)
        hits = found >= 0
        if not np.any(hits):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        return (
            np.ascontiguousarray(b_a[bi_idx[hits]], dtype=np.int32),
            np.ascontiguousarray(found[hits], dtype=np.int32),
        )

    def query_list3_pairs(
        self,
        *,
        queue: Any | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all List-3 (leaf target, finer well-separated source) pairs."""
        if self.explicit_csr is not None:
            return _csr_to_pairs(
                self.explicit_csr.list3_targets,
                self.explicit_csr.list3_starts,
                self.explicit_csr.list3_lists,
            )
        if self.resolved_mode == "dual_tree":
            return self._get_dtt_lists(queue=queue)[2]
        assert self.geometry.leaf_box_ids is not None
        return self._query_list3_morton_for_leaves(self.geometry.leaf_box_ids)

    def query_list4_pairs(
        self,
        *,
        queue: Any | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all List-4 (finer target, coarser well-separated leaf) pairs."""
        if self.explicit_csr is not None:
            return _csr_to_pairs(
                self.explicit_csr.list4_targets,
                self.explicit_csr.list4_starts,
                self.explicit_csr.list4_lists,
            )
        if self.resolved_mode == "dual_tree":
            return self._get_dtt_lists(queue=queue)[3]
        all_boxes = np.arange(self.geometry.n_boxes, dtype=np.int32)
        return self._query_list4_morton_for_boxes(all_boxes)

    def extract_subtree_halos(
        self,
        chunks: Iterable[Any],
        *,
        ordering: Literal["morton", "raw"] = "morton",
        queue: Any | None = None,
    ) -> list[SubtreeHaloSpec]:
        """Extract thin List-1/2/3/4 surface halos for out-of-core subtree chunks."""
        return extract_subtree_halos(
            self.geometry,
            chunks,
            plan=self,
            ordering=ordering,
            queue=queue,
        )


def _build_explicit_csr_from_plan(
    geom: NativeTreeGeometry,
    morton_table: MortonHashTable,
    is_balanced: bool,
    *,
    queue: Any | None = None,
    transform: str = "auto",
) -> ExplicitCSRLists:
    """Build case-grouped explicit CSR lists without ``boxtree``."""
    assert geom.leaf_box_ids is not None
    all_boxes = np.arange(geom.n_boxes, dtype=np.int32)
    dummy_report = TraversalMemoryReport(
        n_boxes=geom.n_boxes,
        n_leaves=geom.n_leaves,
        dim=geom.dim,
        is_2to1_balanced=is_balanced,
        max_level_jump=1 if is_balanced else 2,
        selected_mode="implicit_morton" if is_balanced else "dual_tree",
        selection_reason="csr build helper",
        morton_hash_bytes=morton_table.nbytes,
        per_case_compactor_peak_bytes=12 * geom.n_leaves,
        explicit_list1_csr_bytes=0,
        explicit_list2_csr_bytes=0,
        explicit_total_csr_bytes=0,
        vram_reduction_ratio=1.0,
    )
    if is_balanced:
        helper = TraversalPlan(
            geometry=geom,
            requested_mode="implicit_morton",
            resolved_mode="implicit_morton",
            morton_table=morton_table,
            memory_report=dummy_report,
            queue=queue,
            transform=transform,
        )
        case_pairs = tuple(
            helper.compact_list1_case(cid, queue=queue)
            for cid in range(len(list1_case_specs_for_dim(geom.dim)))
        )
        l1_t = (
            np.concatenate([c.target_boxes for c in case_pairs if c.n_pairs > 0])
            if any(c.n_pairs > 0 for c in case_pairs)
            else np.empty(0, dtype=np.int32)
        )
        l1_s = (
            np.concatenate([c.source_boxes for c in case_pairs if c.n_pairs > 0])
            if any(c.n_pairs > 0 for c in case_pairs)
            else np.empty(0, dtype=np.int32)
        )
        l2_t, l2_s = helper.query_list2_pairs(queue=queue)
        l3_t, l3_s = helper.query_list3_pairs(queue=queue)
        l4_t, l4_s = helper.query_list4_pairs(queue=queue)
    else:
        (l1_t, l1_s), (l2_t, l2_s), (l3_t, l3_s), (l4_t, l4_s) = (
            _run_dual_tree_traversal(geom, queue=queue, transform=transform)
        )
        case_pairs = ()

    l1_tgt, l1_st, l1_ls = _pairs_to_csr(geom.leaf_box_ids, l1_t, l1_s)
    l2_tgt, l2_st, l2_ls = _pairs_to_csr(all_boxes, l2_t, l2_s)
    l3_tgt, l3_st, l3_ls = _pairs_to_csr(geom.leaf_box_ids, l3_t, l3_s)
    l4_tgt, l4_st, l4_ls = _pairs_to_csr(all_boxes, l4_t, l4_s)
    return ExplicitCSRLists(
        list1_targets=l1_tgt,
        list1_starts=l1_st,
        list1_lists=l1_ls,
        list1_case_pairs=case_pairs,
        list2_targets=l2_tgt,
        list2_starts=l2_st,
        list2_lists=l2_ls,
        list3_targets=l3_tgt,
        list3_starts=l3_st,
        list3_lists=l3_ls,
        list4_targets=l4_tgt,
        list4_starts=l4_st,
        list4_lists=l4_ls,
    )


def build_traversal_plan(
    geom: NativeTreeGeometry,
    *,
    mode: TraversalMode = "auto",
    queue: Any | None = None,
    transform: str = "auto",
    n_rhs_hint: int = 1,
    max_vram_bytes: int | None = None,
) -> TraversalPlan:
    """Build a unified ``TraversalPlan`` selecting or honoring *mode*.

    Parameters
    ----------
    geom:
        Raw native tree geometry (no ``boxtree`` dependency).
    mode:
        One of ``"implicit_morton"``, ``"dual_tree"``, ``"explicit_csr"``,
        or ``"auto"``.
    queue:
        Optional PyOpenCL ``CommandQueue``; when given, Loopty OpenCL kernels
        run on the device.
    transform:
        Loopty schedule transform hint (``"auto"``, ``"cpu"``, or ``"gpu"``).
    n_rhs_hint:
        Expected number of right-hand sides / matvecs reusing this traversal.
        Small 2:1-balanced trees with ``n_rhs_hint > 4`` select
        ``"explicit_csr"`` in ``"auto"`` mode when within *max_vram_bytes*.
    max_vram_bytes:
        Optional VRAM budget in bytes used by ``"auto"`` mode.
    """
    if mode not in ("implicit_morton", "dual_tree", "explicit_csr", "auto"):
        raise ValueError(f"unknown traversal mode={mode!r}")

    morton_table = build_morton_hash_table(
        geom, queue=queue, transform=transform
    )
    is_balanced, max_jump = _check_balance_and_max_jump(geom, morton_table)

    avg_l1 = 3**geom.dim
    avg_l2 = (6**geom.dim) - (3**geom.dim)
    est_l1_bytes = 4 * (geom.n_leaves * avg_l1 + geom.n_leaves + 1)
    est_l2_bytes = 4 * (geom.n_boxes * avg_l2 + geom.n_boxes + 1)
    est_total_csr = est_l1_bytes + est_l2_bytes
    per_case_peak = 12 * geom.n_leaves

    resolved: ResolvedTraversalMode
    if mode == "implicit_morton":
        if not is_balanced:
            raise ValueError(
                f"mode='implicit_morton' requires a 2:1-balanced tree "
                f"(got max_level_jump={max_jump}); use mode='dual_tree' or "
                f"mode='auto' for deeply unbalanced trees"
            )
        resolved = "implicit_morton"
        reason = "explicitly requested implicit_morton zero-CSR mode"
    elif mode == "dual_tree":
        resolved = "dual_tree"
        reason = "explicitly requested zero-CSR dual_tree mode"
    elif mode == "explicit_csr":
        resolved = "explicit_csr"
        reason = "explicitly requested Morton-built explicit_csr mode"
    elif not is_balanced:
        resolved = "dual_tree"
        reason = (
            f"deeply unbalanced tree (max_level_jump={max_jump} >= 2) "
            f"requires dual_tree traversal"
        )
    elif (
        geom.n_boxes <= 65_536
        and n_rhs_hint > 4
        and (max_vram_bytes is None or est_total_csr <= max_vram_bytes)
    ):
        resolved = "explicit_csr"
        reason = (
            f"small 2:1-balanced tree (n_boxes={geom.n_boxes} <= 65536) "
            f"with multi-RHS reuse (n_rhs_hint={n_rhs_hint} > 4)"
        )
    else:
        resolved = "implicit_morton"
        if max_vram_bytes is not None and est_total_csr > max_vram_bytes:
            reason = (
                f"explicit CSR ({est_total_csr} B) exceeds "
                f"max_vram_bytes ({max_vram_bytes} B); using zero-CSR "
                f"implicit_morton"
            )
        else:
            reason = (
                "2:1-balanced tree using zero-CSR implicit_morton hash "
                "+ per-case compactor"
            )

    explicit_csr: ExplicitCSRLists | None = None
    l1_bytes = est_l1_bytes
    l2_bytes = est_l2_bytes
    total_csr_bytes = est_total_csr
    if resolved == "explicit_csr":
        explicit_csr = _build_explicit_csr_from_plan(
            geom,
            morton_table,
            is_balanced,
            queue=queue,
            transform=transform,
        )
        l1_bytes = int(
            explicit_csr.list1_targets.nbytes
            + explicit_csr.list1_starts.nbytes
            + explicit_csr.list1_lists.nbytes
        )
        l2_bytes = int(
            explicit_csr.list2_targets.nbytes
            + explicit_csr.list2_starts.nbytes
            + explicit_csr.list2_lists.nbytes
        )
        total_csr_bytes = explicit_csr.nbytes

    denom = max(1, morton_table.nbytes + per_case_peak)
    report = TraversalMemoryReport(
        n_boxes=geom.n_boxes,
        n_leaves=geom.n_leaves,
        dim=geom.dim,
        is_2to1_balanced=is_balanced,
        max_level_jump=max_jump,
        selected_mode=resolved,
        selection_reason=reason,
        morton_hash_bytes=morton_table.nbytes,
        per_case_compactor_peak_bytes=per_case_peak,
        explicit_list1_csr_bytes=l1_bytes,
        explicit_list2_csr_bytes=l2_bytes,
        explicit_total_csr_bytes=total_csr_bytes,
        vram_reduction_ratio=float(total_csr_bytes) / float(denom),
    )
    return TraversalPlan(
        geometry=geom,
        requested_mode=mode,
        resolved_mode=resolved,
        morton_table=morton_table,
        memory_report=report,
        explicit_csr=explicit_csr,
        queue=queue,
        transform=transform,
    )


def extract_subtree_halos(
    geom: NativeTreeGeometry,
    chunks: Iterable[Any],
    *,
    plan: TraversalPlan | None = None,
    ordering: Literal["morton", "raw"] = "morton",
    queue: Any | None = None,
) -> list[SubtreeHaloSpec]:
    """Compute thin List-1/2/3/4 surface halos for Morton-ordered subtree chunks.

    Each chunk ``[start_box : end_box)`` owns a contiguous slice of the box
    ordering (depth-first spatial Morton order by default). For 2:1-balanced
    trees, every chunk's thin 1-box List-1 and ``+-3``-box List-2 halos are
    queried directly from the compact Morton hash table without materializing
    whole-tree CSR.
    """
    if ordering not in ("morton", "raw"):
        raise ValueError(
            f"unsupported ordering={ordering!r}; expected 'morton' or 'raw'"
        )
    active_plan = (
        build_traversal_plan(geom, mode="auto", queue=queue)
        if plan is None
        else plan
    )
    box_order = (
        active_plan.morton_table.morton_order
        if ordering == "morton"
        else np.arange(geom.n_boxes, dtype=np.int32)
    )
    norm_chunks = _normalize_chunks(chunks, geom.n_boxes)
    is_balanced = active_plan.memory_report.is_2to1_balanced
    is_leaf = geom.is_leaf_mask

    dtt_lists = (
        None if is_balanced else active_plan._get_dtt_lists(queue=queue)
    )

    specs: list[SubtreeHaloSpec] = []
    n_cases = len(list1_case_specs_for_dim(geom.dim))
    for chunk_idx, (start_b, end_b) in enumerate(norm_chunks):
        owned = np.sort(box_order[start_b:end_b]).astype(np.int32, copy=False)
        owned_mask = np.zeros(geom.n_boxes, dtype=bool)
        owned_mask[owned] = True
        owned_leaves = owned[is_leaf[owned] == 1]

        if is_balanced:
            l1_s_parts = []
            for cid in range(n_cases):
                cp = active_plan._probe_list1_case_morton(
                    cid, owned_leaves, queue=queue
                )
                if cp.n_pairs > 0:
                    l1_s_parts.append(cp.source_boxes)
            l1_s = (
                np.concatenate(l1_s_parts)
                if l1_s_parts
                else np.empty(0, dtype=np.int32)
            )
            _, l2_s = active_plan._query_list2_morton_for_boxes(
                owned, queue=queue
            )
            _, l3_s = active_plan._query_list3_morton_for_leaves(owned_leaves)
            _, l4_s = active_plan._query_list4_morton_for_boxes(owned)
        else:
            assert dtt_lists is not None
            (dl1_t, dl1_s), _, (dl3_t, dl3_s), (dl4_t, dl4_s) = dtt_lists
            l1_s = dl1_s[owned_mask[dl1_t]]
            _, l2_s = active_plan._query_list2_morton_for_boxes(
                owned, queue=queue
            )
            l3_s = dl3_s[owned_mask[dl3_t]]
            l4_s = dl4_s[owned_mask[dl4_t]]

        h1 = np.unique(l1_s[~owned_mask[l1_s]]).astype(np.int32, copy=False)
        h2 = np.unique(l2_s[~owned_mask[l2_s]]).astype(np.int32, copy=False)
        h3 = np.unique(l3_s[~owned_mask[l3_s]]).astype(np.int32, copy=False)
        h4 = np.unique(l4_s[~owned_mask[l4_s]]).astype(np.int32, copy=False)
        non_empty = [h for h in (h1, h2, h3, h4) if h.size > 0]
        all_h = (
            np.unique(np.concatenate(non_empty)).astype(np.int32, copy=False)
            if non_empty
            else np.empty(0, dtype=np.int32)
        )
        halo_ratio = float(all_h.size) / float(max(1, owned.size))
        specs.append(
            SubtreeHaloSpec(
                chunk_index=chunk_idx,
                start_box=start_b,
                end_box=end_b,
                owned_boxes=owned,
                owned_leaves=owned_leaves,
                list1_halo_boxes=h1,
                list2_halo_boxes=h2,
                list3_halo_boxes=h3,
                list4_halo_boxes=h4,
                all_halo_boxes=all_h,
                halo_ratio=halo_ratio,
            )
        )
    return specs


# }}}


__all__ = [
    "CaseInteractionPairs",
    "ExplicitCSRLists",
    "MortonHashTable",
    "NativeTreeGeometry",
    "ResolvedTraversalMode",
    "SubtreeHaloSpec",
    "TraversalMemoryReport",
    "TraversalMode",
    "TraversalPlan",
    "build_adaptive_tree_geometry",
    "build_morton_hash_table",
    "build_traversal_plan",
    "build_uniform_tree_geometry",
    "compact_case_pairs_kernel",
    "dtt_action_kernel",
    "dtt_expand_pairs_kernel",
    "dtt_gap_kernel",
    "extract_subtree_halos",
    "list1_case_specs_for_dim",
    "morton_encode_2d_kernel",
    "morton_encode_3d_kernel",
    "morton_hash_lookup_kernel",
    "morton_hash_slot_kernel",
    "morton_list1_case_keys_2d_kernel",
    "morton_list1_case_keys_3d_kernel",
    "morton_list2_keys_2d_kernel",
    "morton_list2_keys_3d_kernel",
]
